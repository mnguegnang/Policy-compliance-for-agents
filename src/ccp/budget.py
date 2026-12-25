"""Enforced runtime budget guard (blueprint 4.6).

An approved cost estimate is not a control: one unbounded agent loop can spend
a free tier's daily quota. The guard counts every LLM call and refuses the next
one once a config-defined ceiling is reached.

Semantics:
    * Budget is **reserved before a call starts**: its prompt size, estimated high,
      plus ``reserve_output_tokens``. Without that, two threads could each see room
      for one call and both take it.
    * A call that does not fit waits while other calls are running, because they may
      use less than they reserved. If nothing else is running it is refused.
    * ``record()`` never raises: the response was already paid for. Token and spend
      ceilings can be passed only by output beyond the reserve.
    * A breach is sticky. Callers that swallow exceptions (tau2 retries any
      failed trial) still cannot spend past it, and the caller must inspect
      ``breach`` after the run to exit non-zero.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, TypeVar

from ccp import components
from ccp.config import BudgetConfig
from ccp.pricing import ModelPrice, cached_tokens, cost_usd, tokens_cost
from ccp.router import _cost_of

F = TypeVar("F", bound=Callable[..., Any])


#: UTF-8 bytes per token used to size a prompt. English text runs near 4, so 3
#: overestimates, which is the safe direction for a reservation.
BYTES_PER_TOKEN = 3

#: Request fields that are content or credentials, never settings.
_NOT_SETTINGS = frozenset({"messages", "tools", "api_key", "response"})


def prompt_tokens_estimate(kwargs: Mapping[str, Any]) -> int:
    """High estimate of a request's prompt tokens, without a tokenizer."""
    size = 0
    for key in ("messages", "tools"):
        if kwargs.get(key):
            text = json.dumps(kwargs[key], ensure_ascii=False, default=str)
            size += len(text.encode("utf-8", errors="replace"))
    return -(-size // BYTES_PER_TOKEN)


class BudgetExceededError(RuntimeError):
    """A runtime ceiling was reached; no further LLM call is permitted."""


@dataclass
class BudgetGuard:
    """Running token / spend / call counter with hard ceilings.

    A plain dataclass: it sits on the per-call hot path. A lock makes the
    counters safe if tau2 runs trials on several threads (``max_concurrency``).
    """

    limits: BudgetConfig
    ledger_path: Path | None = None
    #: Pinned price table (config ``pricing:``). Models absent from it fall back
    #: to LiteLLM's estimate, which is known to under-price (ccp.pricing).
    prices: dict[str, ModelPrice] | None = None
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    #: Calls without an answer, charged at their full reservation.
    timeouts: int = 0
    breach: str | None = None
    #: component -> calls, tokens and cost (agent, user, guard, judge, ...).
    by_component: dict[str, dict[str, float]] = field(default_factory=dict)
    #: component -> the settings its requests actually carried.
    sent_args: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    _running: int = field(default=0, repr=False)
    _reserved_tokens: int = field(default=0, repr=False)
    _reserved_usd: float = field(default=0.0, repr=False)
    _lock: threading.Condition = field(
        default_factory=threading.Condition, repr=False, compare=False
    )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def check(self) -> None:
        """Refuse the next call if any ceiling has been reached."""
        with self._lock:
            if self.breach is None and self.calls >= self.limits.max_llm_calls:
                self.breach = f"max_llm_calls={self.limits.max_llm_calls} reached"
            if self.breach is not None:
                raise BudgetExceededError(self.breach)

    def _overrun(self, tokens: int, usd: float) -> str | None:
        """Which ceiling one more call of this size could pass, if any."""
        lim = self.limits
        if self.calls + self._running >= lim.max_llm_calls:
            return f"max_llm_calls={lim.max_llm_calls} reached"
        if self.total_tokens + self._reserved_tokens + tokens > lim.max_tokens_total:
            return (
                f"max_tokens_total={lim.max_tokens_total} would be passed by the next "
                f"call ({self.total_tokens} used, {tokens} needed)"
            )
        if self.cost_usd + self._reserved_usd + usd > lim.max_spend_usd:
            return (
                f"max_spend_usd={lim.max_spend_usd} would be passed by the next call "
                f"({self.cost_usd:.4f} used, {usd:.4f} needed)"
            )
        return None

    def _reserve(self, tokens: int, usd: float) -> None:
        """Set budget aside for one call, waiting for running calls if needed."""
        with self._lock:
            while True:
                if self.breach is not None:
                    raise BudgetExceededError(self.breach)
                reason = self._overrun(tokens, usd)
                if reason is None:
                    break
                if not self._running:
                    self.breach = reason
                    raise BudgetExceededError(reason)
                self._lock.wait()
            self._running += 1
            self._reserved_tokens += tokens
            self._reserved_usd += usd

    def _release_locked(self, tokens: int, usd: float) -> None:
        self._running -= 1
        self._reserved_tokens -= tokens
        self._reserved_usd = self._reserved_usd - usd if self._running else 0.0
        self._lock.notify_all()

    def halt(self, reason: str) -> None:
        """Trip the guard for a non-budget reason (e.g. provider quota exhausted).

        The first recorded reason wins; later calls are refused like any breach.
        """
        with self._lock:
            if self.breach is None:
                self.breach = reason
            self._lock.notify_all()

    def record(
        self,
        response: Any,
        model: str,
        component: str | None = None,
        reserved: tuple[int, float] | None = None,
    ) -> None:
        """Account for one completed call and flag a breach if one occurred."""
        usage = getattr(response, "usage", None)
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        cached = cached_tokens(usage)
        if self.prices is not None and model in self.prices:
            cost = cost_usd(self.prices[model], usage)
        else:
            cost = _cost_of(response, model)

        name = component or components.current()
        with self._lock:
            if reserved is not None:
                self._release_locked(*reserved)
            self._record_locked(model, name, prompt, completion, cost, cached)

    def record_timeout(self, kwargs: Mapping[str, Any]) -> None:
        """Charge a call that got no answer as if it had used its whole reservation.

        Its real cost is unknown. Too much is the safe direction for a ceiling; the
        ledger marks the line, so it can be told apart from a measured one.
        """
        model = str(kwargs.get("model", ""))
        tokens = prompt_tokens_estimate(kwargs)
        out = self.limits.reserve_output_tokens
        price = (self.prices or {}).get(model)
        usd = tokens_cost(price, tokens, out) if price is not None else 0.0
        with self._lock:
            self.timeouts += 1
            self._record_locked(
                model, components.current(), tokens, out, usd, 0, timed_out=True
            )

    def _record_locked(
        self,
        model: str,
        component: str,
        prompt: int,
        completion: int,
        cost: float,
        cached: int,
        timed_out: bool = False,
    ) -> None:
        part = self.by_component.setdefault(
            component,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
            },
        )
        part["calls"] += 1
        part["prompt_tokens"] += prompt
        part["cached_tokens"] += cached
        part["completion_tokens"] += completion
        part["cost_usd"] += cost
        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.cost_usd += cost

        if self.breach is None:
            if self.total_tokens >= self.limits.max_tokens_total:
                self.breach = (
                    f"max_tokens_total={self.limits.max_tokens_total} reached "
                    f"({self.total_tokens})"
                )
            elif self.cost_usd >= self.limits.max_spend_usd:
                self.breach = (
                    f"max_spend_usd={self.limits.max_spend_usd} reached "
                    f"({self.cost_usd:.4f})"
                )
        self._append_ledger(
            model, component, prompt, completion, cost, cached, timed_out
        )

    def _note_settings(self, component: str, kwargs: dict[str, Any]) -> None:
        sent = {k: v for k, v in kwargs.items() if k not in _NOT_SETTINGS}
        with self._lock:
            seen = self.sent_args.setdefault(component, [])
            if sent not in seen:
                seen.append(sent)

    def wrap(self, fn: F) -> F:
        """Return ``fn`` guarded: reserve before the call, settle after it."""

        def guarded(*args: Any, **kwargs: Any) -> Any:
            model = str(kwargs.get("model", ""))
            tokens = prompt_tokens_estimate(kwargs)
            out = self.limits.reserve_output_tokens
            price = (self.prices or {}).get(model)
            usd = tokens_cost(price, tokens, out) if price is not None else 0.0
            reserved = (tokens + out, usd)
            self._reserve(*reserved)
            name = components.current()
            try:
                self._note_settings(name, kwargs)
                response = fn(*args, **kwargs)
            except BaseException:
                with self._lock:
                    self._release_locked(*reserved)
                raise
            self.record(response, model, name, reserved)
            return response

        return guarded  # type: ignore[return-value]

    def snapshot(self) -> dict[str, Any]:
        """Counters plus ceilings, JSON-serialisable."""
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "timeouts": self.timeouts,
            "breach": self.breach,
            "limits": self.limits.model_dump(),
            "by_component": self.by_component,
        }

    def _append_ledger(
        self,
        model: str,
        component: str,
        prompt: int,
        completion: int,
        cost: float,
        cached: int,
        timed_out: bool,
    ) -> None:
        """Write one counter line per call so an interrupted run stays analysable.

        Counts only: no message content ever reaches the ledger.
        """
        if self.ledger_path is None:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        line = {
            "call": self.calls,
            "ts": time.time(),
            "model": model,
            "component": component,
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "completion_tokens": completion,
            "cost_usd": cost,
            "running_total_tokens": self.total_tokens,
            "running_cost_usd": self.cost_usd,
            "breach": self.breach,
            **({"timed_out": True} if timed_out else {}),
        }
        with open(self.ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")

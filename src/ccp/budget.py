"""Enforced runtime budget guard (blueprint 4.6).

An approved cost estimate is not a control: one unbounded agent loop can spend
a free tier's daily quota. The guard counts every LLM call and refuses the next
one once a config-defined ceiling is reached.

Semantics:
    * ``check()`` runs *before* a call and raises :class:`BudgetExceededError`
      once a breach is recorded, or when the call count is at its ceiling.
    * ``record()`` runs *after* a call. It never raises, because the response
      was already paid for and discarding it would lose data. Token and spend
      ceilings can therefore be overshot by at most one call.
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
from typing import Any, Callable, TypeVar

from ccp.config import BudgetConfig
from ccp.pricing import ModelPrice, cached_tokens, cost_usd
from ccp.router import _cost_of

F = TypeVar("F", bound=Callable[..., Any])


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
    breach: str | None = None
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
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

    def halt(self, reason: str) -> None:
        """Trip the guard for a non-budget reason (e.g. provider quota exhausted).

        The first recorded reason wins; later calls are refused like any breach.
        """
        with self._lock:
            if self.breach is None:
                self.breach = reason

    def record(self, response: Any, model: str) -> None:
        """Account for one completed call and flag a breach if one occurred."""
        usage = getattr(response, "usage", None)
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        cached = cached_tokens(usage)
        if self.prices is not None and model in self.prices:
            cost = cost_usd(self.prices[model], usage)
        else:
            cost = _cost_of(response, model)

        with self._lock:
            self._record_locked(model, prompt, completion, cost, cached)

    def _record_locked(
        self, model: str, prompt: int, completion: int, cost: float, cached: int = 0
    ) -> None:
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
        self._append_ledger(model, prompt, completion, cost, cached)

    def wrap(self, fn: F) -> F:
        """Return ``fn`` guarded: check before, record after."""

        def guarded(*args: Any, **kwargs: Any) -> Any:
            self.check()
            response = fn(*args, **kwargs)
            self.record(response, str(kwargs.get("model", "")))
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
            "breach": self.breach,
            "limits": self.limits.model_dump(),
        }

    def _append_ledger(
        self, model: str, prompt: int, completion: int, cost: float, cached: int = 0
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
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "completion_tokens": completion,
            "cost_usd": cost,
            "running_total_tokens": self.total_tokens,
            "running_cost_usd": self.cost_usd,
            "breach": self.breach,
        }
        with open(self.ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")

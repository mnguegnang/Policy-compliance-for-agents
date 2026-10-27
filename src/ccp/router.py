"""Multi-provider LiteLLM router across Groq and Cerebras (blueprint 4.5).

Retry and fallback are driven here rather than delegated to ``litellm.Router``:
the ablation must observe every hop, and LiteLLM's built-in ``num_retries`` and
``fallbacks`` act opaquely. A chain that cannot be served raises; it never
returns a degraded result, because a silent fallback misattributes one model's
behaviour to another layer.

Routing policy is static (layer -> provider), never learned. litellm is pinned
``>=1.80.15,<1.82.7`` by tau2-bench; fix the router, do not raise the ceiling.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence

import litellm
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from ccp.config import Config, RetryConfig, Secrets
from ccp.redaction import redact

logger = logging.getLogger(__name__)


#: Transient faults: retry the same deployment after exponential backoff + jitter.
TRANSIENT_ERRORS: tuple[type[Exception], ...] = (
    litellm.RateLimitError,
    litellm.ServiceUnavailableError,
    litellm.InternalServerError,
    litellm.APIConnectionError,
    litellm.Timeout,
)

#: Faults structural to a deployment: stop retrying, advance to the next model.
DEPLOYMENT_ERRORS: tuple[type[Exception], ...] = (
    litellm.AuthenticationError,
    litellm.ContextWindowExceededError,
    litellm.NotFoundError,
)


class RouterError(RuntimeError):
    """Base class for router failures."""


class RouterExhaustedError(RouterError):
    """Every deployment in the chain failed. Carries the per-hop diagnosis."""

    def __init__(self, chain_name: str, attempts: Sequence["CallRecord"]) -> None:
        self.chain_name = chain_name
        self.attempts = list(attempts)
        detail = "\n".join(
            f"  [{i + 1}] {a.model} ({a.provider}): {a.error_type}: {a.error}"
            for i, a in enumerate(self.attempts)
        )
        super().__init__(
            f"Fallback chain {chain_name!r} exhausted after "
            f"{len(self.attempts)} deployment(s):\n{detail}"
        )


@dataclass
class CallRecord:
    """One attempt against one deployment.

    A plain dataclass rather than a Pydantic model: per-call hot-path
    bookkeeping, where validation overhead is not warranted.
    """

    chain: str
    model: str
    provider: str
    attempt_index: int
    ok: bool
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    retries: int = 0
    error: str | None = None
    error_type: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        """Trace-safe dict. Error text is redacted before it can reach a span."""
        d = asdict(self)
        if d.get("error"):
            d["error"] = redact(str(d["error"]))
        d["total_tokens"] = self.total_tokens
        return d


@dataclass
class RouterResult:
    """A successful completion plus the full audit trail that produced it."""

    response: Any
    record: CallRecord
    failed_attempts: list[CallRecord] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.response.choices[0].message.content or ""

    @property
    def used_fallback(self) -> bool:
        """True when the primary deployment did not serve this call."""
        return bool(self.failed_attempts)


def provider_of(model: str) -> str:
    """Provider prefix of a LiteLLM model string (``groq/openai/x`` -> ``groq``)."""
    return model.split("/", 1)[0] if "/" in model else "unknown"


def _cost_of(response: Any, model: str) -> float:
    """Best-effort USD cost. Unknown pricing costs 0.0, never crashes a run."""
    try:
        return float(litellm.completion_cost(completion_response=response, model=model))
    except Exception:  # noqa: BLE001 - cost must never break inference
        return 0.0


class MultiProviderRouter:
    """Routes a named layer's calls down an ordered chain of deployments."""

    def __init__(
        self,
        config: Config | None = None,
        secrets: Secrets | None = None,
    ) -> None:
        self.config = config or Config.load()
        self.secrets = secrets or Secrets()
        self.call_log: list[CallRecord] = []

    # -- introspection ----------------------------------------------------
    def chain(self, name: str) -> list[str]:
        """Ordered deployments for a layer, or raise if the layer is unknown."""
        try:
            return list(self.config.router.chains[name])
        except KeyError:
            known = sorted(self.config.router.chains)
            raise RouterError(
                f"Unknown chain {name!r}. Configured chains: {known}"
            ) from None

    def missing_credentials(self, chain_name: str) -> set[str]:
        """Providers referenced by a chain for which no API key is present."""
        needed = {provider_of(m) for m in self.chain(chain_name)}
        return needed - self.secrets.available_providers()

    # -- execution --------------------------------------------------------
    def completion(
        self,
        chain_name: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> RouterResult:
        """Run ``messages`` down ``chain_name``, returning the first success.

        Args:
            chain_name: layer name, e.g. "reasoning", "guard", "judge".
            messages: OpenAI-format message list.
            **kwargs: per-call overrides (``tools``, ``max_tokens``, ...).

        Returns:
            RouterResult for the first deployment that succeeded, carrying every
            failed attempt that preceded it.

        Raises:
            RouterExhaustedError: every deployment in the chain failed.
            litellm.BadRequestError: propagated unchanged from _try_deployment.
        """
        chain = self.chain(chain_name)
        gen = self.config.generation
        params: dict[str, Any] = {
            "temperature": gen.temperature,
            "top_p": gen.top_p,
            "seed": gen.seed,
            "timeout": self.config.router.request_timeout_s,
            **kwargs,
        }
        failed: list[CallRecord] = []
        for idx, model in enumerate(chain):
            retry_cfg = self.config.router.retry
            record = self._try_deployment(
                chain_name=chain_name,
                model=model,
                idx=idx,
                messages=messages,
                params=params,
                retry_cfg=retry_cfg,
            )
            self.call_log.append(record)
            if record.ok:
                return RouterResult(
                    response=record.__dict__["_response"],
                    record=record,
                    failed_attempts=failed,
                )
            failed.append(record)

        raise RouterExhaustedError(chain_name=chain_name, attempts=failed)

    def _try_deployment(
        self,
        chain_name: str,
        model: str,
        idx: int,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        retry_cfg: RetryConfig,
    ) -> CallRecord:
        """Call one deployment, retrying transient failures in place.

        Returns:
            CallRecord with ``ok=True`` and the raw response stashed at
            ``record.__dict__["_response"]``, or ``ok=False`` carrying the
            redacted diagnosis.
        """
        provider = provider_of(model)
        started = time.perf_counter()
        retries = 0

        def _count(state: RetryCallState) -> None:
            """tenacity ``before_sleep`` hook: count retries, log redacted."""
            nonlocal retries
            retries = max(retries, state.attempt_number)
            logger.warning(
                "transient failure on %s (attempt %d/%d): %s",
                model,
                state.attempt_number,
                retry_cfg.max_attempts,
                redact(str(state.outcome.exception())) if state.outcome else "?",
            )

        def _fail(exc: Exception) -> CallRecord:
            """Build a failure record. Error text redacted at construction."""
            return CallRecord(
                chain=chain_name,
                model=model,
                provider=provider,
                attempt_index=idx,
                ok=False,
                latency_s=time.perf_counter() - started,
                retries=retries,
                error=redact(str(exc)),
                error_type=type(exc).__name__,
            )

        def _succeed(response: Any) -> CallRecord:
            """Build a success record and stash the raw response for the caller.

            The response lives in ``__dict__`` rather than a declared field so
            ``asdict()`` and the trace writer stay JSON-serialisable. ``usage``
            is read defensively: mocks omit it and some providers send ``None``.
            """
            usage = getattr(response, "usage", None)
            record = CallRecord(
                chain=chain_name,
                model=model,
                provider=provider,
                attempt_index=idx,
                ok=True,
                latency_s=time.perf_counter() - started,
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                cost_usd=_cost_of(response, model),
                retries=retries,
            )
            record.__dict__["_response"] = response
            return record

        retryer = Retrying(
            stop=stop_after_attempt(retry_cfg.max_attempts),
            wait=wait_exponential_jitter(
                initial=retry_cfg.initial_backoff_s,
                max=retry_cfg.max_backoff_s,
                jitter=retry_cfg.jitter_s,
            ),
            retry=retry_if_exception_type(TRANSIENT_ERRORS),
            before_sleep=_count,
            reraise=True,
        )
        try:
            response = retryer(
                litellm.completion, model=model, messages=messages, **params
            )
        except TRANSIENT_ERRORS + DEPLOYMENT_ERRORS as exc:
            return _fail(exc)  # retries spent, or never retryable: next model
        except litellm.BadRequestError:
            raise  # our own bug; must surface. Order matters: see LOG-018
        except Exception as exc:  # noqa: BLE001 - degrade this model only
            return _fail(exc)
        return _succeed(response)

    # -- accounting --------------------------------------------------------
    def totals(self) -> dict[str, float | int]:
        """Aggregate usage across every call this router has made."""
        ok = [c for c in self.call_log if c.ok]
        return {
            "calls": len(self.call_log),
            "successful_calls": len(ok),
            "failed_calls": len(self.call_log) - len(ok),
            "prompt_tokens": sum(c.prompt_tokens for c in ok),
            "completion_tokens": sum(c.completion_tokens for c in ok),
            "total_tokens": sum(c.total_tokens for c in ok),
            "cost_usd": sum(c.cost_usd for c in ok),
            "retries": sum(c.retries for c in self.call_log),
        }

    def trace(self) -> list[dict[str, Any]]:
        """Redacted per-call audit trail, safe to write to ``traces/``."""
        return [c.to_dict() for c in self.call_log]


def chains_for(config: Config | None = None) -> Iterable[str]:
    """Names of every configured fallback chain."""
    return (config or Config.load()).router.chains.keys()

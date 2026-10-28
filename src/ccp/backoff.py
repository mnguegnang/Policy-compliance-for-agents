"""Transient-fault retry for calls that bypass the router (tau2's own LiteLLM calls).

tau2 calls ``litellm.completion`` directly, so the router's backoff never runs for
it (LOG-036, LOG-043). This wrapper applies the same ``router.retry`` policy to
the same deployment, with no fallback: switching provider mid-trial would change
the model the ablation measures.

The wait honours the provider's ``Retry-After`` header when one is sent, and is
otherwise exponential with jitter, capped at ``max_backoff_s``.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from ccp.config import RetryConfig
from ccp.redaction import redact
from ccp.router import TRANSIENT_ERRORS

logger = logging.getLogger(__name__)


def retry_after_s(exc: BaseException | None) -> float:
    """Seconds requested by the provider's ``Retry-After`` header, or 0.0.

    Only the delta-seconds form is read; an HTTP-date or a missing header
    falls back to exponential backoff.
    """
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        return 0.0
    try:
        return max(float(headers.get("retry-after", 0) or 0), 0.0)
    except (TypeError, ValueError):
        return 0.0


def with_transient_retry(
    fn: Callable[..., Any],
    cfg: RetryConfig,
    sleep: Callable[[float], None] | None = None,
    on_exhausted: Callable[[BaseException], None] | None = None,
) -> Callable[..., Any]:
    """Wrap ``fn`` to retry ``TRANSIENT_ERRORS`` on the same deployment.

    ``sleep`` defaults to ``time.sleep`` resolved at call time, so tests can patch it.
    ``on_exhausted`` is called with the last transient error once every attempt has
    failed (e.g. a provider daily cap), before the error is re-raised.
    """
    exponential = wait_exponential_jitter(
        initial=cfg.initial_backoff_s, max=cfg.max_backoff_s, jitter=cfg.jitter_s
    )

    def wait(state: RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        return min(max(exponential(state), retry_after_s(exc)), cfg.max_backoff_s)

    def log(state: RetryCallState) -> None:
        exc = state.outcome.exception() if state.outcome else None
        logger.warning(
            "transient failure (attempt %d/%d), retrying: %s",
            state.attempt_number,
            cfg.max_attempts,
            redact(str(exc)),
        )

    def retried(*args: Any, **kwargs: Any) -> Any:
        retryer = Retrying(
            stop=stop_after_attempt(cfg.max_attempts),
            wait=wait,
            retry=retry_if_exception_type(TRANSIENT_ERRORS),
            before_sleep=log,
            sleep=sleep or time.sleep,
            reraise=True,
        )
        try:
            return retryer(fn, *args, **kwargs)
        except TRANSIENT_ERRORS as exc:
            if on_exhausted is not None:
                on_exhausted(exc)
            raise

    return retried

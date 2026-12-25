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

import litellm
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    wait_exponential_jitter,
)

from ccp.budget import BudgetExceededError, BudgetGuard
from ccp.config import RetryConfig
from ccp.redaction import redact
from ccp.router import TRANSIENT_ERRORS

logger = logging.getLogger(__name__)

#: HTTP statuses about our account: bad key, no balance, no access.
ACCOUNT_STATUS = frozenset({401, 402, 403})
#: Note added to such an error. tau2 saves it with the failed trial's traceback.
ACCOUNT_NOTE = "ccp: the host refused our account"


def with_account_stop(
    fn: Callable[..., Any], halt: Callable[[str], None]
) -> Callable[..., Any]:
    """Halt the run when the host refuses the key or the balance is empty.

    Every later call would be refused too, and each refusal would be recorded as a
    failed trial, permanently (``ccp.baseline.record_failures``). The caller still
    gets the original error, with ``ACCOUNT_NOTE`` attached.
    """

    def checked(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status in ACCOUNT_STATUS:
                exc.add_note(ACCOUNT_NOTE)
                halt(f"{ACCOUNT_NOTE} (HTTP {status}): check the key and the balance")
            raise

    return checked


def with_timeout_charge(
    fn: Callable[..., Any], guard: BudgetGuard
) -> Callable[..., Any]:
    """Count a call that got no answer: the host may still bill it.

    It sits inside the retry, so every try is counted. Once a ceiling is passed the
    retries stop too.
    """

    def charged(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except litellm.Timeout as exc:
            guard.record_timeout(kwargs)
            if guard.breach is not None:
                raise BudgetExceededError(guard.breach) from exc
            raise

    return charged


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
    on_exhausted: Callable[[BaseException, int], None] | None = None,
) -> Callable[..., Any]:
    """Wrap ``fn`` to retry ``TRANSIENT_ERRORS`` on the same deployment.

    ``sleep`` defaults to ``time.sleep`` resolved at call time, so tests can patch it.
    ``on_exhausted`` is called with the last transient error and the number of attempts
    once they have all failed (e.g. a provider daily cap), before the error is re-raised.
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
        timeouts = 0

        def stop(state: RetryCallState) -> bool:
            nonlocal timeouts
            exc = state.outcome.exception() if state.outcome else None
            timeouts += isinstance(exc, litellm.Timeout)
            return (
                state.attempt_number >= cfg.max_attempts or timeouts >= cfg.max_timeouts
            )

        retryer = Retrying(
            stop=stop,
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
                on_exhausted(exc, retryer.statistics["attempt_number"])
            raise

    return retried

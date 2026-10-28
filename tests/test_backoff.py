"""Transient retry for tau2's direct LiteLLM calls (LOG-043). No real sleeping."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import litellm
import pytest

from ccp.backoff import retry_after_s, with_transient_retry
from ccp.config import RetryConfig

CFG = RetryConfig(max_attempts=4, initial_backoff_s=0.5, max_backoff_s=20.0, jitter_s=0)


def _rate_limited(retry_after: str | None = None) -> litellm.RateLimitError:
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    resp = httpx.Response(
        429, headers=headers, request=httpx.Request("POST", "https://x")
    )
    return litellm.RateLimitError(
        message="tpm", llm_provider="groq", model="m", response=resp
    )


def _flaky(failures: list[Exception]) -> Any:
    calls = {"n": 0}

    def fn(**kw: Any) -> str:
        calls["n"] += 1
        if failures:
            raise failures.pop(0)
        return "ok"

    fn.calls = calls  # type: ignore[attr-defined]
    return fn


class TestRetryAfter:
    def test_reads_delta_seconds(self) -> None:
        assert retry_after_s(_rate_limited("13")) == 13.0

    def test_missing_header_or_response_is_zero(self) -> None:
        assert retry_after_s(_rate_limited()) == 0.0
        assert retry_after_s(ValueError("x")) == 0.0
        assert retry_after_s(None) == 0.0

    def test_http_date_form_falls_back_to_zero(self) -> None:
        assert retry_after_s(_rate_limited("Wed, 21 Oct 2026 07:28:00 GMT")) == 0.0

    def test_negative_is_clamped(self) -> None:
        exc = SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "-3"}))
        assert retry_after_s(exc) == 0.0  # type: ignore[arg-type]


class TestWithTransientRetry:
    def test_honours_retry_after_then_succeeds(self) -> None:
        slept: list[float] = []
        fn = _flaky([_rate_limited("13")])
        assert with_transient_retry(fn, CFG, sleep=slept.append)(model="m") == "ok"
        assert fn.calls["n"] == 2
        assert slept == [13.0]

    def test_exponential_when_no_header(self) -> None:
        slept: list[float] = []
        fn = _flaky([_rate_limited(), _rate_limited()])
        with_transient_retry(fn, CFG, sleep=slept.append)(model="m")
        assert slept == [0.5, 1.0]

    def test_wait_capped_at_max_backoff(self) -> None:
        slept: list[float] = []
        fn = _flaky([_rate_limited("300")])
        with_transient_retry(fn, CFG, sleep=slept.append)(model="m")
        assert slept == [CFG.max_backoff_s]

    def test_gives_up_after_max_attempts_and_reraises(self) -> None:
        fn = _flaky([_rate_limited() for _ in range(CFG.max_attempts)])
        with pytest.raises(litellm.RateLimitError):
            with_transient_retry(fn, CFG, sleep=lambda s: None)(model="m")
        assert fn.calls["n"] == CFG.max_attempts

    def test_bad_request_is_not_retried(self) -> None:
        bad = litellm.BadRequestError(message="schema", model="m", llm_provider="x")
        fn = _flaky([bad])
        with pytest.raises(litellm.BadRequestError):
            with_transient_retry(fn, CFG, sleep=lambda s: None)(model="m")
        assert fn.calls["n"] == 1

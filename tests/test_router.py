"""Router tests, grouped by exercise step.

Run one step at a time -- the whole point is a tight feedback loop:

    uv run pytest tests/test_router.py -k step1a -v
    uv run pytest tests/test_router.py -k step1b -v
    uv run pytest tests/test_router.py -k step1c -v

All LLM calls are mocked via monkeypatch. Nothing here spends a token.
"""

from __future__ import annotations

import json
from typing import Any

import litellm
import pytest

from ccp.router import (
    DEPLOYMENT_ERRORS,
    TRANSIENT_ERRORS,
    MultiProviderRouter,
    RouterError,
    RouterExhaustedError,
    provider_of,
)
from tests.conftest import (
    CEREBRAS,
    GROQ,
    auth_error,
    bad_request,
    context_error,
    make_response,
    rate_limit,
    server_error,
)


def patch_completion(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]) -> list[str]:
    """Replace ``litellm.completion`` with a scripted sequence of outcomes.

    Each element is either an Exception (raised) or a response (returned).
    Returns a list that accumulates the model string of every call, so a test
    can assert *which deployments were actually tried, and in what order*.
    """
    calls: list[str] = []
    seq = list(outcomes)

    def fake(*_args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["model"])
        outcome = seq.pop(0) if seq else make_response()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(litellm, "completion", fake)
    return calls


# =============================================================================
# STEP 1a -- the failure taxonomy
# =============================================================================
class TestStep1aTaxonomy:
    def test_step1a_transient_covers_429_and_5xx(self) -> None:
        """429 and the 5xx family must retry in place."""
        for exc in (
            litellm.RateLimitError,
            litellm.InternalServerError,
            litellm.ServiceUnavailableError,
        ):
            assert exc in TRANSIENT_ERRORS, f"{exc.__name__} should be transient"

    def test_step1a_transient_covers_network_faults(self) -> None:
        """A dropped connection or timeout is transient, not structural."""
        for exc in (litellm.APIConnectionError, litellm.Timeout):
            assert exc in TRANSIENT_ERRORS, f"{exc.__name__} should be transient"

    def test_step1a_auth_error_advances_chain_not_fatal(self) -> None:
        """The subtle one.

        Chains span providers (cerebras -> groq). A missing CEREBRAS_API_KEY
        must not kill a call Groq could serve, so AuthenticationError is a
        *deployment* fault, not a fatal one.
        """
        assert litellm.AuthenticationError in DEPLOYMENT_ERRORS
        assert litellm.AuthenticationError not in TRANSIENT_ERRORS

    def test_step1a_context_window_advances_chain(self) -> None:
        """llama-guard-4-12b has an 8K window; telecom policy alone is ~5K.

        Retrying an over-long prompt against the same model can never succeed.
        A different model with a bigger window can.
        """
        assert litellm.ContextWindowExceededError in DEPLOYMENT_ERRORS
        assert litellm.ContextWindowExceededError not in TRANSIENT_ERRORS

    def test_step1a_buckets_are_disjoint(self) -> None:
        """An error in both buckets would make control flow ambiguous."""
        assert not set(TRANSIENT_ERRORS) & set(DEPLOYMENT_ERRORS)

    def test_step1a_bad_request_in_neither_bucket(self) -> None:
        """BadRequestError is our bug: neither retried nor fallen back."""
        assert litellm.BadRequestError not in TRANSIENT_ERRORS
        assert litellm.BadRequestError not in DEPLOYMENT_ERRORS


# =============================================================================
# STEP 1b -- retry with exponential backoff + jitter
# =============================================================================
class TestStep1bRetry:
    def test_step1b_retries_transient_then_succeeds(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two 429s then success: same deployment, retries counted."""
        calls = patch_completion(
            monkeypatch, [rate_limit(), rate_limit(), make_response()]
        )
        router = MultiProviderRouter(config=config)
        record = router._try_deployment(
            "reasoning", CEREBRAS, 0, messages, {}, config.router.retry
        )
        assert record.ok
        assert calls == [CEREBRAS, CEREBRAS, CEREBRAS], "must retry in place"
        assert record.retries == 2
        assert record.prompt_tokens == 100
        assert record.completion_tokens == 20
        assert record.total_tokens == 120

    def test_step1b_stops_at_max_attempts(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """max_attempts=3 means 3 calls, then give up -- not 4, not forever."""
        calls = patch_completion(monkeypatch, [server_error()] * 10)
        router = MultiProviderRouter(config=config)
        record = router._try_deployment(
            "reasoning", CEREBRAS, 0, messages, {}, config.router.retry
        )
        assert not record.ok
        assert len(calls) == 3

    def test_step1b_reraise_preserves_original_error_type(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without ``reraise=True`` this says 'RetryError' and the trace is junk."""
        patch_completion(monkeypatch, [server_error()] * 10)
        router = MultiProviderRouter(config=config)
        record = router._try_deployment(
            "reasoning", CEREBRAS, 0, messages, {}, config.router.retry
        )
        assert record.error_type == "InternalServerError"

    def test_step1b_deployment_error_is_not_retried(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An auth failure retried 3 times is 3 wasted requests off your quota."""
        calls = patch_completion(monkeypatch, [auth_error()] * 10)
        router = MultiProviderRouter(config=config)
        record = router._try_deployment(
            "reasoning", CEREBRAS, 0, messages, {}, config.router.retry
        )
        assert not record.ok
        assert len(calls) == 1, "deployment faults must not retry in place"
        assert record.error_type == "AuthenticationError"

    def test_step1b_bad_request_propagates(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Our bug must surface, not be swallowed into a failure record."""
        patch_completion(monkeypatch, [bad_request()])
        router = MultiProviderRouter(config=config)
        with pytest.raises(litellm.BadRequestError):
            router._try_deployment(
                "reasoning", CEREBRAS, 0, messages, {}, config.router.retry
            )

    def test_step1b_context_window_degrades_not_propagates(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ContextWindowExceededError subclasses BadRequestError, so funnel order
        decides whether it advances the chain or aborts the run."""
        calls = patch_completion(monkeypatch, [context_error()] * 10)
        router = MultiProviderRouter(config=config)
        record = router._try_deployment(
            "reasoning", CEREBRAS, 0, messages, {}, config.router.retry
        )
        assert not record.ok
        assert len(calls) == 1
        assert record.error_type == "ContextWindowExceededError"

    def test_step1b_unknown_exception_degrades_deployment(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unrecognised provider fault fails THIS deployment, not the run."""
        patch_completion(monkeypatch, [ValueError("something odd")])
        router = MultiProviderRouter(config=config)
        record = router._try_deployment(
            "reasoning", CEREBRAS, 0, messages, {}, config.router.retry
        )
        assert not record.ok
        assert record.error_type == "ValueError"

    def test_step1b_success_stashes_response(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """STEP 1c depends on this handoff, so pin it down now."""
        patch_completion(monkeypatch, [make_response("hi")])
        router = MultiProviderRouter(config=config)
        record = router._try_deployment(
            "reasoning", CEREBRAS, 0, messages, {}, config.router.retry
        )
        assert "_response" in record.__dict__


# =============================================================================
# STEP 1c -- the fallback loop
# =============================================================================
class TestStep1cFallback:
    def test_step1c_primary_success_no_fallback(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = patch_completion(monkeypatch, [make_response("first try")])
        router = MultiProviderRouter(config=config)
        result = router.completion("reasoning", messages)
        assert result.text == "first try"
        assert calls == [CEREBRAS], "must not touch the fallback on success"
        assert not result.used_fallback
        assert result.failed_attempts == []

    def test_step1c_advances_to_second_provider(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cerebras key missing -> Groq serves it, and the hop is recorded."""
        calls = patch_completion(
            monkeypatch, [auth_error(), make_response("from groq")]
        )
        router = MultiProviderRouter(config=config)
        result = router.completion("reasoning", messages)
        assert result.text == "from groq"
        assert calls == [CEREBRAS, GROQ], "order must follow the configured chain"
        assert result.used_fallback
        assert len(result.failed_attempts) == 1
        assert result.failed_attempts[0].provider == "cerebras"
        assert result.record.provider == "groq"

    def test_step1c_exhausted_chain_raises_loudly(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No silent degradation: total failure is an exception, not a None."""
        patch_completion(monkeypatch, [auth_error(), auth_error()])
        router = MultiProviderRouter(config=config)
        with pytest.raises(RouterExhaustedError) as exc:
            router.completion("reasoning", messages)
        assert len(exc.value.attempts) == 2
        assert "exhausted" in str(exc.value)
        assert CEREBRAS in str(exc.value) and GROQ in str(exc.value)

    def test_step1c_unknown_chain_raises(self, config: Any, messages: Any) -> None:
        router = MultiProviderRouter(config=config)
        with pytest.raises(RouterError, match="Unknown chain"):
            router.completion("no_such_layer", messages)

    def test_step1c_call_log_records_every_attempt(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Spec: after a run where cerebras fails and groq succeeds,
        ``router.call_log`` must hold BOTH records (2 entries), and
        ``router.totals()`` must report calls=2, successful_calls=1,
        failed_calls=1, and total_tokens from the successful call only.

        Why it matters: the ablation's $/task and tokens/task columns come
        straight out of ``totals()``. If failed attempts are missing from the
        log you will under-report the true cost of a layer.
        """
        patch_completion(monkeypatch, [auth_error(), make_response()])
        router = MultiProviderRouter(config=config)

        router.completion("reasoning", messages)
        assert len(router.call_log) == 2
        totals = router.totals()
        assert totals["calls"] == 2
        assert totals["successful_calls"] == 1
        assert totals["failed_calls"] == 1
        assert totals["total_tokens"] == 120

    def test_step1c_trace_is_redacted_and_serialisable(
        self, config: Any, messages: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Spec: make a deployment fail with an error whose message embeds a
        key-shaped string, e.g.
            litellm.AuthenticationError(
                message="bad key gsk_AAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                llm_provider="cerebras", model=CEREBRAS)
        Then assert the raw key does NOT appear anywhere in
        ``json.dumps(router.trace())`` and that "[REDACTED]" does.

        Why it matters: blueprint 2.4. Traces get exported into the Article 12
        evidence pack. A key that reaches a span is a key you have published.
        """
        key = "gsk_" + "A" * 28
        leaky = litellm.AuthenticationError(
            message=f"bad key {key}", llm_provider="cerebras", model=CEREBRAS
        )
        patch_completion(monkeypatch, [leaky, make_response()])
        router = MultiProviderRouter(config=config)

        # run the code
        router.completion("reasoning", messages)
        dumped = json.dumps(router.trace())

        # Check the result
        assert key not in dumped
        assert "[REDACTED]" in dumped


# =============================================================================
# Free-standing helpers (already implemented -- these should pass immediately)
# =============================================================================
def test_provider_of_parses_nested_prefixes() -> None:
    assert provider_of("groq/openai/gpt-oss-120b") == "groq"
    assert provider_of("cerebras/gpt-oss-120b") == "cerebras"
    assert provider_of("bare-model") == "unknown"


def test_cerebras_shaped_key_is_removed_completely() -> None:
    """The generic ``sk-`` pattern alone would leave the leading ``c`` behind."""
    from ccp.redaction import REDACTED, redact

    assert redact("csk-" + "A" * 28) == REDACTED

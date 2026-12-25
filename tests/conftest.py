"""Shared test fixtures.

**No test in this suite may make a network call or spend a token.** Every
LLM interaction is mocked. This is a hard project rule: CI runs on every
commit, and a CI that spends money is a CI you will switch off.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

import ccp.prices
from ccp.config import Config, GenerationConfig, RetryConfig, RouterConfig

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

# Two-provider chain mirroring the real `reasoning` chain, plus a
# single-deployment chain for isolating "no fallback available" behaviour.
CEREBRAS = "cerebras/gpt-oss-120b"
GROQ = "groq/openai/gpt-oss-120b"


@pytest.fixture
def config() -> Config:
    """Config with near-zero backoff so retry tests run fast.

    Real backoff is 1.0s initial / 60s max; at 5 attempts a single test would
    sleep over a minute. Tests assert on *control flow*, not on wall-clock.
    """
    return Config(
        router=RouterConfig(
            retry=RetryConfig(
                max_attempts=3,
                initial_backoff_s=0.001,
                max_backoff_s=0.005,
                jitter_s=0.0,
            ),
            request_timeout_s=30.0,
            chains={"reasoning": [CEREBRAS, GROQ], "solo": [GROQ]},
        ),
        generation=GenerationConfig(temperature=0.0, top_p=1.0, seed=42),
    )


def make_response(
    content: str = "ok",
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
) -> Any:
    """Minimal stand-in for a litellm ModelResponse.

    Only the attributes the router actually reads: ``choices[0].message.content``
    and ``usage.{prompt,completion}_tokens``.
    """
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


def rate_limit(model: str = CEREBRAS) -> litellm.RateLimitError:
    """A 429. Note litellm's arg order varies per exception -- use keywords."""
    return litellm.RateLimitError(
        message="rate limit exceeded", llm_provider="cerebras", model=model
    )


def server_error(model: str = CEREBRAS) -> litellm.InternalServerError:
    """A 500."""
    return litellm.InternalServerError(
        message="internal server error", llm_provider="cerebras", model=model
    )


def auth_error(model: str = CEREBRAS) -> litellm.AuthenticationError:
    """Missing/invalid key for ONE provider -- the other may still work."""
    return litellm.AuthenticationError(
        message="invalid api key", llm_provider="cerebras", model=model
    )


def context_error(model: str = CEREBRAS) -> litellm.ContextWindowExceededError:
    """Prompt too long for THIS model; a larger-window model may accept it."""
    return litellm.ContextWindowExceededError(
        message="context window exceeded", model=model, llm_provider="cerebras"
    )


def bad_request(model: str = CEREBRAS) -> litellm.BadRequestError:
    """Malformed request -- our bug. Note: model first, then llm_provider."""
    return litellm.BadRequestError(
        message="malformed tool schema", model=model, llm_provider="cerebras"
    )


@pytest.fixture(autouse=True)
def _tracking_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may reach a real MLflow server (I6).

    ``Config.load`` returns tracking disabled; tracking tests patch it again with
    a config pointing at a per-test SQLite store.
    """
    original = Config.load.__func__  # type: ignore[attr-defined]

    def load(cls: type[Config], path: Any = None) -> Config:
        cfg = original(cls, path)
        cfg.tracking.enabled = False
        return cfg

    monkeypatch.setattr(Config, "load", classmethod(load))


@pytest.fixture
def messages() -> list[dict[str, Any]]:
    return [{"role": "user", "content": "hello"}]


@pytest.fixture(autouse=True)
def _no_live_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Price hosts are unreachable in tests: runs fall back to configs/prices.json."""

    def offline(url: str, timeout_s: float) -> Any:
        raise ccp.prices.PriceFetchError("offline in tests")

    monkeypatch.setattr(ccp.prices, "fetch_json", offline)

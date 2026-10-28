"""Token pricing from a pinned table, not from LiteLLM's lookup (LOG-048).

LiteLLM 1.82.6 mis-prices both providers we use: a Groq response whose ``model``
is ``openai/gpt-oss-120b`` is looked up as an OpenAI model and priced at $0, and
Cerebras cached tokens are priced at $0 although Cerebras bills them at the full
input rate. A spend ceiling built on those numbers would trip far too late.

Prices live in ``config.yaml`` (``pricing:``), with the date and source they
were read from. Cached tokens come from ``usage.prompt_tokens_details.cached_tokens``;
if a provider does not report them, every input token is billed at the uncached
rate, which errs on the side of stopping early.
"""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import BaseModel, Field

PER_MILLION = 1_000_000


class ModelPrice(BaseModel):
    """USD per 1M tokens for one deployment string."""

    input: float = Field(ge=0)
    cached_input: float = Field(ge=0)
    output: float = Field(ge=0)


class PricingError(KeyError):
    """A model the run needs has no entry in the price table."""


def cached_tokens(usage: Any) -> int:
    """Cached prompt tokens reported by the provider, or 0."""
    details = getattr(usage, "prompt_tokens_details", None)
    if isinstance(details, Mapping):
        value = details.get("cached_tokens")
    else:
        value = getattr(details, "cached_tokens", None)
    return int(value or 0)


def cost_usd(price: ModelPrice, usage: Any) -> float:
    """Cost of one call. Cached tokens are a subset of ``prompt_tokens``."""
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    cached = min(cached_tokens(usage), prompt)
    return (
        (prompt - cached) * price.input
        + cached * price.cached_input
        + completion * price.output
    ) / PER_MILLION


def require_prices(table: Mapping[str, ModelPrice], models: list[str]) -> None:
    """Fail before any call if a model in the run has no price."""
    missing = sorted(m for m in models if m not in table)
    if missing:
        raise PricingError(f"no price in config.yaml `pricing:` for {missing}")

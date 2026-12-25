"""Token pricing from a pinned table, not from LiteLLM's lookup (LOG-048).

LiteLLM 1.82.6 mis-prices both providers we use: a Groq response whose ``model``
is ``openai/gpt-oss-120b`` is looked up as an OpenAI model and priced at $0, and
Cerebras cached tokens are priced at $0 although Cerebras bills them at the full
input rate. A spend ceiling built on those numbers would trip far too late.

Prices are read from the hosts, never typed (``ccp.prices``). The accepted ones
live in ``configs/prices.json`` with their source and read time; replaced ones
stay in its history, so an old run can always be priced as of its own date. Cached tokens come from ``usage.prompt_tokens_details.cached_tokens``;
if a provider does not report them, every input token is billed at the uncached
rate, which errs on the side of stopping early.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from pydantic import BaseModel, Field

PER_MILLION = 1_000_000


class ModelPrice(BaseModel):
    """USD per 1M tokens for one deployment string."""

    input: float = Field(ge=0)
    cached_input: float = Field(ge=0)
    output: float = Field(ge=0)


class PriceQuote(ModelPrice):
    """A price together with where and when it was read."""

    source: str
    read_at: datetime

    def price(self) -> ModelPrice:
        return ModelPrice(**self.model_dump(include=set(ModelPrice.model_fields)))

    def age_days(self, now: datetime | None = None) -> float:
        return ((now or datetime.now(timezone.utc)) - self.read_at).total_seconds() / (
            86_400
        )


class PriceBook(BaseModel):
    """Accepted prices plus every price they replaced, oldest first."""

    quotes: dict[str, PriceQuote] = Field(default_factory=dict)
    history: dict[str, list[PriceQuote]] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "PriceBook":
        if not path.is_file():
            return cls()
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        text = json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text + "\n", encoding="utf-8")
        tmp.replace(path)

    def table(self) -> dict[str, ModelPrice]:
        return {m: q.price() for m, q in self.quotes.items()}

    def accept(self, model: str, quote: PriceQuote) -> None:
        """Make ``quote`` current; keep the one it replaces if the price differs."""
        old = self.quotes.get(model)
        if old is not None and old.price() != quote.price():
            self.history.setdefault(model, []).append(old)
        self.quotes[model] = quote

    def as_of(self, model: str, when: datetime) -> PriceQuote | None:
        """The price in force at ``when`` (the earliest known one before that)."""
        known = [*self.history.get(model, [])]
        if model in self.quotes:
            known.append(self.quotes[model])
        if not known:
            return None
        before = [q for q in known if q.read_at <= when]
        return before[-1] if before else known[0]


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


def cost_breakdown(price: ModelPrice, usage: Any) -> dict[str, float]:
    """Input, output and total cost of one call, in MLflow's ``mlflow.llm.cost`` keys.

    Cached tokens are a subset of ``prompt_tokens``. The guard and the trace span
    both price through here, so they cannot disagree.
    """
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    cached = min(cached_tokens(usage), prompt)
    input_cost = ((prompt - cached) * price.input + cached * price.cached_input) / (
        PER_MILLION
    )
    output_cost = completion * price.output / PER_MILLION
    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


def cost_usd(price: ModelPrice, usage: Any) -> float:
    """Cost of one call (the total of :func:`cost_breakdown`)."""
    return cost_breakdown(price, usage)["total_cost"]


def require_prices(table: Mapping[str, ModelPrice], models: list[str]) -> None:
    """Fail before any call if a model in the run has no price."""
    missing = sorted(m for m in models if m not in table)
    if missing:
        raise PricingError(
            f"no price for {missing}: run `python -m ccp.prices --refresh`"
        )


def tokens_cost(
    price: ModelPrice, prompt: float, completion: float, cached: float = 0.0
) -> float:
    """List-price cost of a token count. ``cached`` is the discounted part of ``prompt``;
    left at 0, no discount is assumed (conservative)."""
    return (
        (prompt - cached) * price.input
        + cached * price.cached_input
        + completion * price.output
    ) / PER_MILLION

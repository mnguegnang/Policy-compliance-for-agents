"""Pinned price table: cached tokens at the cached rate, unknown models refused."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ccp.budget import BudgetGuard
from ccp.config import BudgetConfig, Config
from ccp.pricing import (
    ModelPrice,
    PricingError,
    cached_tokens,
    cost_breakdown,
    cost_usd,
    require_prices,
)

GROQ = ModelPrice(input=0.15, cached_input=0.075, output=0.60)


def usage(prompt: int, completion: int, cached: Any = None) -> Any:
    details = None if cached is None else cached
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=details,
    )


class TestCost:
    def test_no_cache_info_bills_every_input_token_uncached(self) -> None:
        assert cost_usd(GROQ, usage(1_000_000, 0)) == pytest.approx(0.15)

    def test_cached_tokens_billed_at_cached_rate(self) -> None:
        u = usage(1_000_000, 1_000_000, {"cached_tokens": 800_000})
        assert cost_usd(GROQ, u) == pytest.approx(0.2 * 0.15 + 0.8 * 0.075 + 0.60)

    def test_cached_details_as_object(self) -> None:
        u = usage(100, 0, SimpleNamespace(cached_tokens=40))
        assert cached_tokens(u) == 40

    def test_cached_count_is_clamped_to_prompt(self) -> None:
        u = usage(100, 0, {"cached_tokens": 500})
        assert cost_usd(GROQ, u) == pytest.approx(100 * 0.075 / 1e6)

    def test_breakdown_splits_input_and_output_and_totals_to_cost_usd(self) -> None:
        u = usage(10_000, 100, {"cached_tokens": 8_000})
        b = cost_breakdown(GROQ, u)
        assert b["input_cost"] == pytest.approx((2_000 * 0.15 + 8_000 * 0.075) / 1e6)
        assert b["output_cost"] == pytest.approx(100 * 0.60 / 1e6)
        assert b["total_cost"] == b["input_cost"] + b["output_cost"]
        assert cost_usd(GROQ, u) == b["total_cost"]

    def test_missing_usage_costs_zero(self) -> None:
        assert cost_usd(GROQ, None) == 0.0


def test_require_prices_names_the_missing_models() -> None:
    with pytest.raises(PricingError, match="groq/x"):
        require_prices({"a": GROQ}, ["a", "groq/x"])
    require_prices({"a": GROQ}, ["a"])


def test_guard_uses_the_table_not_litellm() -> None:
    """LiteLLM prices this Groq response at $0 (LOG-048); the table must not."""
    guard = BudgetGuard(
        limits=BudgetConfig(max_spend_usd=1e-6),
        prices={"groq/openai/gpt-oss-120b": GROQ},
    )
    resp = SimpleNamespace(usage=usage(10_000, 100, {"cached_tokens": 8_000}))
    guard.record(resp, "groq/openai/gpt-oss-120b")
    expected = (2_000 * 0.15 + 8_000 * 0.075 + 100 * 0.60) / 1e6
    assert guard.cost_usd == pytest.approx(expected)
    assert guard.breach is not None and "max_spend_usd" in guard.breach


def test_every_scored_model_has_a_price() -> None:
    cfg = Config.load()
    chains = cfg.router.chains
    for chain in {
        cfg.dry_run.agent_chain,
        cfg.dry_run.user_chain,
        cfg.baseline.agent_chain,
        cfg.baseline.user_chain,
    }:
        require_prices(cfg.pricing, chains[chain][:1])

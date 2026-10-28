"""Budget guard: ceilings raise, breaches stick, the ledger records counts only.

No network: every "LLM call" is a local fake.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

import ccp.budget as budget_mod
from ccp.budget import BudgetExceededError, BudgetGuard
from ccp.config import BudgetConfig


def _resp(prompt: int = 10, completion: int = 5) -> Any:
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)
    )


@pytest.fixture(autouse=True)
def _zero_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default: calls are free. Spend tests override this."""
    monkeypatch.setattr(budget_mod, "_cost_of", lambda r, m: 0.0)


def _guard(**limits: Any) -> BudgetGuard:
    base = {"max_llm_calls": 100, "max_tokens_total": 10_000, "max_spend_usd": 10.0}
    return BudgetGuard(limits=BudgetConfig(**{**base, **limits}))


class TestCounting:
    def test_record_accumulates_both_token_kinds(self) -> None:
        g = _guard()
        g.record(_resp(10, 5), "m")
        g.record(_resp(7, 3), "m")
        assert (g.calls, g.prompt_tokens, g.completion_tokens) == (2, 17, 8)
        assert g.total_tokens == 25
        assert g.breach is None

    def test_missing_usage_counts_call_with_zero_tokens(self) -> None:
        g = _guard()
        g.record(SimpleNamespace(usage=None), "m")
        assert (g.calls, g.total_tokens) == (1, 0)


class TestCeilings:
    def test_call_ceiling_allows_exactly_max_calls(self) -> None:
        g = _guard(max_llm_calls=3)
        made: list[int] = []
        fn = g.wrap(lambda **kw: made.append(1) or _resp(1, 1))
        for _ in range(3):
            fn(model="m")
        with pytest.raises(BudgetExceededError, match="max_llm_calls"):
            fn(model="m")
        assert len(made) == 3

    def test_token_ceiling_flags_on_record_without_raising(self) -> None:
        g = _guard(max_tokens_total=20)
        g.record(_resp(15, 5), "m")  # reaches 20: response already paid for
        assert g.breach is not None and "max_tokens_total" in g.breach
        with pytest.raises(BudgetExceededError):
            g.check()

    def test_token_ceiling_not_flagged_one_below(self) -> None:
        g = _guard(max_tokens_total=21)
        g.record(_resp(15, 5), "m")
        assert g.breach is None
        g.check()

    def test_spend_ceiling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(budget_mod, "_cost_of", lambda r, m: 0.4)
        g = _guard(max_spend_usd=1.0)
        g.record(_resp(), "m")
        g.record(_resp(), "m")
        assert g.breach is None
        g.record(_resp(), "m")
        assert g.breach is not None and "max_spend_usd" in g.breach

    def test_breach_is_sticky_and_blocks_the_wrapped_call(self) -> None:
        g = _guard(max_tokens_total=5)
        made: list[int] = []
        fn = g.wrap(lambda **kw: made.append(1) or _resp(10, 0))
        fn(model="m")
        for _ in range(3):  # a caller that swallows and retries cannot spend
            with pytest.raises(BudgetExceededError):
                fn(model="m")
        assert len(made) == 1

    def test_wrap_passes_model_to_cost(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[str] = []
        monkeypatch.setattr(budget_mod, "_cost_of", lambda r, m: seen.append(m) or 0.0)
        g = _guard()
        g.wrap(lambda **kw: _resp())(model="groq/x", messages=[])
        assert seen == ["groq/x"]


class TestLedger:
    def test_one_line_per_call_counts_only(self, tmp_path: Any) -> None:
        path = tmp_path / "sub" / "ledger.jsonl"
        g = BudgetGuard(limits=BudgetConfig(max_tokens_total=25), ledger_path=path)
        g.record(_resp(10, 5), "m")
        g.record(_resp(10, 5), "m")
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        assert [x["running_total_tokens"] for x in lines] == [15, 30]
        assert lines[0]["breach"] is None and lines[1]["breach"] is not None
        assert not {"messages", "content"} & set(lines[0])

    def test_snapshot_reports_counters_and_limits(self) -> None:
        g = _guard(max_llm_calls=7)
        g.record(_resp(2, 3), "m")
        snap = g.snapshot()
        assert snap["total_tokens"] == 5 and snap["limits"]["max_llm_calls"] == 7

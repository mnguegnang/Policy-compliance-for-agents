"""Estimate before a run, actual cost after it, and the project total."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from ccp import components, costs
from ccp.budget import BudgetGuard
from ccp.config import BudgetConfig, ComponentUsage, Config
from ccp.pricing import ModelPrice, PriceBook, PriceQuote
from tests.conftest import make_response

PRICE = ModelPrice(input=1.0, cached_input=0.5, output=10.0)
USAGE = {
    "agent": ComponentUsage(calls=2, prompt_tokens=100_000, completion_tokens=1_000),
    "user": ComponentUsage(calls=3, prompt_tokens=50_000, completion_tokens=500),
}
MODELS = {"agent": "m", "user": "m"}


class TestEstimate:
    def test_components_and_total(self) -> None:
        e = costs.estimate({"m": PRICE}, MODELS, USAGE, 10, "test")
        assert e["components"]["agent"]["cost_usd"] == pytest.approx(1.1)
        assert e["components"]["user"]["cost_usd"] == pytest.approx(0.55)
        assert e["total_usd"] == pytest.approx(1.65)
        assert e["not_built"] == ["guard", "judge"]

    def test_a_missing_price_makes_the_total_unknown(self) -> None:
        e = costs.estimate({"m": PRICE}, {"agent": "m", "user": "x"}, USAGE, 1, "t")
        assert e["total_usd"] is None and e["components"]["agent"]["cost_usd"] > 0

    def test_printed_table_names_price_source_and_warnings(self) -> None:
        e = costs.estimate({"m": PRICE}, MODELS, USAGE, 10, "test")
        quote = {"read_at": "2026-12-24T10:00:00Z", "source": "https://host"}
        text = costs.format_estimate(
            e, {"quotes": {"m": quote}, "warnings": ["old"], "blocked": ["up 50%"]}
        )
        for part in ("$1.6500", "https://host", "WARNING old", "STOP", "not built yet"):
            assert part in text

    def test_forecast_matches_the_blueprint_budget(self) -> None:
        """Blueprint v3.1 §2.5.3, Groq column and M0b, at the prices of 2026-12-24."""
        cfg = Config.load()
        groq = ModelPrice(input=0.33, cached_input=0.17, output=0.71)
        table = {
            "groq/openai/gpt-oss-120b": groq,
            "deepinfra/openai/gpt-oss-120b": ModelPrice(
                input=0.037, cached_input=0.0185, output=0.17
            ),
            "deepinfra/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B": ModelPrice(
                input=0.075, cached_input=0.075, output=0.40
            ),
            "deepinfra/deepseek-ai/DeepSeek-V4-Flash-0731": ModelPrice(
                input=0.06, cached_input=0.015, output=0.18
            ),
        }
        got = [round(r["usd"], 2) for r in costs.forecast(cfg, table)]
        assert got == [0.85, 4.53, 35.52, 21.31, 10.66, 44.40, 8.88]


def ledger(path: Path, *lines: dict[str, Any]) -> None:
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def line(**kw: Any) -> dict[str, Any]:
    base = {
        "ts": datetime(2026, 12, 24, tzinfo=timezone.utc).timestamp(),
        "model": "m",
        "component": "agent",
        "prompt_tokens": 1_000,
        "completion_tokens": 100,
        "cost_usd": 0.5,
    }
    return {**base, **kw}


def book() -> PriceBook:
    b = PriceBook()
    for value, month in ((1.0, 10), (4.0, 12)):
        when = datetime(2026, month, 1, tzinfo=timezone.utc)
        b.accept(
            "m",
            PriceQuote(
                input=value, cached_input=value, output=0, source="t", read_at=when
            ),
        )
    return b


class TestProjectTotal:
    def test_totals_by_run_component_model_and_day(self, tmp_path: Path) -> None:
        ledger(
            tmp_path / "l0_pilot_20261224T000000Z.ledger.jsonl",
            line(),
            line(component="user", cost_usd=0.25),
        )
        ledger(tmp_path / "dry_run_20261224T010000Z.ledger.jsonl", line(model="n"))
        calls = costs.all_calls(tmp_path, book())
        by = {
            g: {r[g]: r["usd"] for r in costs.summary(calls, g)} for g in costs.GROUPS
        }
        assert by["component"] == {"agent": 1.0, "user": 0.25}
        assert by["model"] == {"n": 0.5, "m": 0.75}
        assert by["day"] == {"2026-12-24": 1.25}
        assert by["run"]["l0_pilot_20261224T000000Z"] == 0.75

    def test_recorded_cost_is_kept_when_prices_change_later(
        self, tmp_path: Path
    ) -> None:
        ledger(tmp_path / "l0_20261224T000000Z.ledger.jsonl", line())
        assert costs.all_calls(tmp_path, book())[0].usd == 0.5

    def test_old_runs_are_priced_again_as_of_their_own_date(
        self, tmp_path: Path
    ) -> None:
        """Before LOG-048 every Groq call was recorded at $0."""
        old = line(cost_usd=0.0, prompt_tokens=1_000_000)
        del old["ts"], old["component"]
        ledger(tmp_path / "dry_run_20261028T100000Z.ledger.jsonl", old)
        (call,) = costs.all_calls(tmp_path, book())
        assert call.usd == pytest.approx(1.0) and call.repriced
        assert call.component == "not recorded"

    def test_interrupted_run_is_counted_and_marked(self, tmp_path: Path) -> None:
        path = tmp_path / "l0_20261224T000000Z.ledger.jsonl"
        ledger(path, line())
        path.write_text(path.read_text() + '{"ts": 1, "mod')  # killed while writing
        assert len(costs.all_calls(tmp_path, book())) == 1
        assert "interrupted" in costs.run_note(tmp_path, "l0_20261224T000000Z")

    def test_budget_left(self, tmp_path: Path) -> None:
        cfg = Config.load()
        cfg.cost.project_max_usd = 0.75
        ledger(tmp_path / "a_20261224T000000Z.ledger.jsonl", line())
        assert costs.budget_state(cfg, tmp_path)["left_usd"] == pytest.approx(0.25)
        ledger(tmp_path / "b_20261224T000000Z.ledger.jsonl", line())
        assert costs.budget_state(cfg, tmp_path)["left_usd"] == 0.0


class TestComponents:
    def test_calls_are_charged_to_the_part_that_made_them(self, tmp_path: Path) -> None:
        """Agent and simulator share one model: only the label separates them."""
        path = tmp_path / "x_20261224T000000Z.ledger.jsonl"
        guard = BudgetGuard(BudgetConfig(), ledger_path=path, prices={"m": PRICE})
        call = guard.wrap(lambda **kw: make_response(prompt_tokens=1_000))
        for name in ("agent", "user", "user"):
            with components.component(name):
                call(model="m", temperature=0.0)
        call(model="m")
        assert {k: v["calls"] for k, v in guard.by_component.items()} == {
            "agent": 1,
            "user": 2,
            components.UNATTRIBUTED: 1,
        }
        total = sum(v["cost_usd"] for v in guard.by_component.values())
        assert total == pytest.approx(guard.cost_usd)
        assert guard.sent_args["user"] == [{"model": "m", "temperature": 0.0}]
        logged = [c.component for c in costs.read_ledger(path, PriceBook())]
        assert logged == ["agent", "user", "user", "unattributed"]

        e = costs.estimate({"m": PRICE}, MODELS, USAGE, 1, "t")
        settled = costs.settle(e, guard.snapshot())
        assert settled["actual_usd"] == guard.cost_usd
        assert settled["components"]["unattributed"]["estimated_usd"] is None
        text = costs.format_settled(settled, {"spent_usd": 1.0, "max_usd": 25.0})
        assert "$1.0000 of $25.00" in text

    def test_tau2_agent_and_simulator_modules_are_labelled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tau2.agent import llm_agent
        from tau2.user import user_simulator

        seen: list[str] = []
        for module in (llm_agent, user_simulator):
            monkeypatch.setattr(
                module, "generate", lambda **kw: seen.append(components.current())
            )
        original = llm_agent.generate
        with components.installed():
            llm_agent.generate()
            user_simulator.generate()
        assert seen == ["agent", "user"] and llm_agent.generate is original


class TestCli:
    def test_report_and_forecast(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any
    ) -> None:
        results = tmp_path / "results"
        results.mkdir()
        ledger(results / "dry_run_20261224T000000Z.ledger.jsonl", line())
        cfg = Config.load()
        cfg.cost.prices_file = str(costs.REPO_ROOT / cfg.cost.prices_file)
        monkeypatch.setattr(costs.Config, "load", classmethod(lambda c, p=None: cfg))
        monkeypatch.setattr(costs, "REPO_ROOT", tmp_path)
        assert costs.main(["--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["total_usd"] == 0.5 and out["left_usd"] == 24.5
        assert costs.main([]) == 0 and costs.main(["--by", "day"]) == 0
        assert "not an invoice" in capsys.readouterr().out
        assert costs.main(["--forecast"]) == 0
        assert "Budget left: $24.50" in capsys.readouterr().out

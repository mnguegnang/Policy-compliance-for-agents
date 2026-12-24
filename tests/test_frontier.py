"""Frontier table (MLflow blueprint §7.1): tiers, n, Uncertain judged cells, summed cost."""

from __future__ import annotations

from ccp.frontier import COLUMNS, RungRun, frontier_rows

METRICS = {
    "t1.pass_hat_5": 0.4,
    "t2.violation_rate": 0.1,
    "t4.violation_rate": 0.2,
    "t2.tokens_per_trial_mean": 1000.0,
    "n.valid_trials": 120.0,
}


def row(**kw: object) -> dict:
    base = dict(
        rung="L0", save_to="s", run_id="r", metrics=METRICS, child_costs=[1.2, 1.2]
    )
    base.update(kw)
    return frontier_rows([RungRun(**base)])[0]  # type: ignore[arg-type]


def test_every_cell_has_tier_and_n() -> None:
    r = row()
    for col in COLUMNS:
        assert r[col.name]["tier"] == col.tier and r[col.name]["n"] == 120


def test_judged_cell_is_uncertain_until_validated() -> None:
    assert row()["violation_rate_judged"]["label"] == "Uncertain"
    assert row(judge_validated=True)["violation_rate_judged"]["label"] is None
    assert row()["violation_rate_deterministic"]["label"] is None


def test_cost_is_summed_over_children_per_valid_trial() -> None:
    assert row()["usd_per_trial"]["value"] == 2.4 / 120


def test_cost_incomplete_when_a_child_lacks_pinned_cost() -> None:
    for costs in ([1.0, None], []):
        cell = row(child_costs=costs)["usd_per_trial"]
        assert cell["value"] is None and cell["label"] == "cost incomplete"


def test_missing_metric_is_none_not_zero() -> None:
    assert row()["over_block_rate"]["value"] is None


def test_rows_sorted_by_rung() -> None:
    runs = [
        RungRun("L3-arg", "b", "2", METRICS, child_costs=[1.0]),
        RungRun("L0", "a", "1", METRICS, child_costs=[1.0]),
    ]
    assert [r["rung"] for r in frontier_rows(runs)] == ["L0", "L3-arg"]

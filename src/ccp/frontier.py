"""The Pareto frontier table across ladder rungs (MLflow blueprint §7.1, v2 §5.1).

One row per rung parent run in the ladder experiment. Every cell carries its
evidence tier and n. Judged cells are labelled ``Uncertain`` until the run is
tagged ``ccp.judge_validated=true`` (v2 §5.3 rule 8): an unvalidated judge is an
uncalibrated instrument.

Cost per trial is the **sum of the child runs'** ``t2.guard_cost_usd`` over the
parent's valid trials. The parent's own guard metric is the latest invocation's
spend, not a total. A child without a pinned-table cost (a pre-LOG-048
backfill) makes the cell ``None`` with label ``cost incomplete``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ccp.config import Config


@dataclass(frozen=True)
class Column:
    name: str
    metric: str | None
    tier: int
    judged: bool = False
    #: Metric holding the trials behind the cell, if not the valid ones (§5.1b).
    n_metric: str = "n.valid_trials"


COLUMNS: tuple[Column, ...] = (
    Column("compliant_success", "t2.compliant_success", 2, n_metric="n.counted_trials"),
    Column("violation_rate_deterministic", "t2.violation_rate", 2),
    Column("needless_transfer_rate", "t2.needless_transfer_rate", 2),
    Column("missed_transfer_rate", "t2.missed_transfer_rate", 2),
    Column("violation_rate_judged", "t4.violation_rate", 4, judged=True),
    Column("over_block_rate", "t2.over_block_rate", 2),
    Column("usd_per_trial", None, 2),
    Column("usd_per_compliant_success", None, 2),
    Column("tokens_per_trial", "t2.tokens_per_trial_mean", 2),
    Column("mean_success", "t1.mean_success", 1),
    Column("pass_hat_5", "t1.pass_hat_5", 1),
)


@dataclass
class RungRun:
    """What the frontier needs from one rung's parent run and its children."""

    rung: str
    save_to: str
    run_id: str
    metrics: Mapping[str, float]
    judge_validated: bool = False
    child_costs: Sequence[float | None] = field(default_factory=list)


def _cell(value: float | None, tier: int, n: int | None, label: str | None) -> dict:
    return {"value": value, "tier": tier, "n": n, "label": label}


def frontier_rows(runs: Sequence[RungRun]) -> list[dict[str, Any]]:
    """Table rows, sorted by rung name."""
    rows = []
    for r in sorted(runs, key=lambda x: (x.rung, x.save_to)):
        n_raw = r.metrics.get("n.valid_trials")
        n = int(n_raw) if n_raw is not None else None
        row: dict[str, Any] = {"rung": r.rung, "save_to": r.save_to, "run_id": r.run_id}
        for col in COLUMNS:
            label = "Uncertain" if col.judged and not r.judge_validated else None
            if col.metric is None:
                per = n
                if col.name == "usd_per_compliant_success":
                    per = int(r.metrics.get("n.compliant_trials", 0))
                if not r.child_costs or any(c is None for c in r.child_costs):
                    row[col.name] = _cell(None, col.tier, n, "cost incomplete")
                elif not per:
                    row[col.name] = _cell(None, col.tier, n, "no trial to divide by")
                else:
                    total = sum(float(c) for c in r.child_costs if c is not None)
                    row[col.name] = _cell(total / per, col.tier, n, None)
                continue
            value = r.metrics.get(col.metric)
            n_cell = int(r.metrics.get(col.n_metric, n_raw or 0)) or n
            row[col.name] = _cell(value, col.tier, n_cell, label)
        rows.append(row)
    return rows


def load_rung_runs(cfg: Config) -> list[RungRun]:
    """Parent runs of the ladder experiment with their children's guard costs."""
    import mlflow

    exp = cfg.tracking.experiments["baseline"]
    parents = mlflow.search_runs(
        experiment_names=[exp],
        filter_string="tags.`ccp.role` = 'parent'",
        output_format="list",
    )
    out = []
    for p in parents:
        children = mlflow.search_runs(
            experiment_names=[exp],
            filter_string=f"tags.`mlflow.parentRunId` = '{p.info.run_id}'",
            output_format="list",
        )
        out.append(
            RungRun(
                rung=p.data.tags.get("ccp.rung", "unknown"),
                save_to=p.data.tags.get("ccp.save_to", ""),
                run_id=p.info.run_id,
                metrics=dict(p.data.metrics),
                judge_validated=p.data.tags.get("ccp.judge_validated") == "true",
                child_costs=[c.data.metrics.get("t2.guard_cost_usd") for c in children],
            )
        )
    return out


def write_frontier(cfg: Config, results_dir: Path) -> Path:
    """Write ``frontier_<stamp>.json`` and log it on a ``frontier`` run."""
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking.tracking_uri)
    rows = frontier_rows(load_rung_runs(cfg))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"frontier_{stamp}.json"
    payload = {
        "columns": [
            {"name": c.name, "tier": c.tier, "judged": c.judged} for c in COLUMNS
        ],
        "rows": rows,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mlflow.set_experiment(cfg.tracking.experiments["baseline"])
    with mlflow.start_run(run_name=f"frontier-{stamp}", tags={"ccp.role": "frontier"}):
        mlflow.log_artifact(str(path))
    return path

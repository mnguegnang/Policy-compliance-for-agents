"""W13: may 4 trials run in parallel? Compared with 1 at a time, through the real tau2."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import ccp.baseline as bl
import ccp.t0 as t0
from ccp.config import Config
from tests.scripted import AGENT_USAGE, USER_USAGE, Script, is_agent
from tests.test_fitness import cfg as _cfg  # noqa: F401 - a fixture

cfg = _cfg
SIDES = {"agent": AGENT_USAGE, "user": USER_USAGE}


def run(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, root: Path, n: int
) -> dict[str, Any]:
    """One T0 cell to k=2 with ``n`` parallel trials: what happened, and what it cost."""
    root.mkdir()
    (root / "results").mkdir()
    script = Script(meet=min(n, 3)).install(monkeypatch, root)
    monkeypatch.setattr(bl, "REPO_ROOT", root)
    monkeypatch.setattr(
        bl,
        "results_path",
        lambda c: root / "simulations" / c.baseline.save_to / "results.json",
    )
    cfg.t0.max_concurrency, cfg.t0.task_set = n, "M0B-20"  # 20 of the 34 tasks
    cfg.analysis.bootstrap_resamples = 100
    arm = t0.arm_config(cfg, t0.cells(cfg)[3])
    assert arm.baseline.max_concurrency == n
    for phase in bl.PHASES:
        assert bl.run_campaign(arm, phase, True, True, label="t0_x", kind="t0") == 0
    path = bl.results_path(arm)
    reports = [json.loads(p.read_text()) for p in (root / "results").glob("*Z.json")]
    lines = [
        json.loads(line)
        for p in (root / "results").glob("*.ledger.jsonl")
        for line in p.read_text().splitlines()
    ]
    return {
        "script": script,
        "scores": {(o.task_id, o.trial, o.seed): o for o in bl.load_outcomes(path)},
        "ledger": lines,
        "parts": [r["guard"]["by_component"] for r in reports],
        "path": path,
        "reports": reports,
    }


def test_four_in_parallel_give_what_one_at_a_time_gives(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    one = run(cfg, monkeypatch, tmp_path / "one", 1)
    four = run(cfg, monkeypatch, tmp_path / "four", 4)
    # The comparison means something only if trials really overlapped.
    assert one["script"].peak == 1 and four["script"].peak >= 3

    # Same (task, trial, seed) set, and the same score for each of them.
    assert len(one["scores"]) == 40 and one["scores"] == four["scores"]
    kinds = Counter(
        (o.transferred, bool(o.breaches), o.compliant) for o in one["scores"].values()
    )
    assert len(kinds) >= 3, "the script must produce different outcomes"

    for r in (one, four):
        # Every call is in the ledger once, on the side that made it.
        asked = Counter(
            "agent" if is_agent(q) else "user" for q in r["script"].requests
        )
        booked = Counter(line["component"] for line in r["ledger"])
        assert booked == asked and set(booked) == {"agent", "user"}
        for line in r["ledger"]:
            usage = SIDES[line["component"]]
            assert line["prompt_tokens"] == usage["prompt_tokens"]
            assert line["completion_tokens"] == usage["completion_tokens"]
        for side in SIDES:
            total = sum(x["cost_usd"] for x in r["ledger"] if x["component"] == side)
            assert total == pytest.approx(sum(p[side]["cost_usd"] for p in r["parts"]))
    cost = [sum(x["cost_usd"] for x in r["ledger"]) for r in (one, four)]
    assert cost[0] == pytest.approx(cost[1]) and cost[0] > 0
    assert {r["plan"]["max_concurrency"] for r in four["reports"]} == {4}

    _conversations_are_their_own(four)


def _conversations_are_their_own(r: dict[str, Any]) -> None:
    """No message of one trial in another, and the chosen manual in every agent call."""
    from tau2.data_model.simulation import Results

    saved = Results.load(r["path"])
    said = {}
    for s in saved.simulations:
        cases = {
            m.content
            for m in s.messages
            if str(m.role) == "user" and "My case" in str(m.content)
        }
        assert len(cases) == 1
        assert said.setdefault(s.task_id, cases) == cases  # the same in both trials
    agent = [q for q in r["script"].requests if is_agent(q)]
    assert all("You cannot call them yourself" in str(q["messages"][0]) for q in agent)


def test_parallel_traces_stay_apart(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """MLflow keeps its state per thread: one trace per trial, with its own calls only."""
    import mlflow

    cfg.tracking.enabled = True
    cfg.tracking.tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    cfg.t0.num_trials = 1
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    try:
        r = run(cfg, monkeypatch, tmp_path / "four", 4)
        where = [mlflow.get_experiment_by_name("ccp-t0").experiment_id]
        traces = mlflow.search_traces(locations=where, return_type="list")
        assert len(traces) == 20 and r["script"].peak >= 2
        assert len({t.info.tags["ccp.task_id"] for t in traces}) == 20
        rung = "T0-corrected_deepinfra-deepseek-v4-flash-0731"
        assert {t.info.tags["ccp.rung"] for t in traces} == {rung}
        calls = 0
        for t in traces:
            llm = [s for s in t.data.spans if s.span_type == "CHAT_MODEL"]
            text = {str(s.inputs["messages"][0]) for s in llm}
            assert len(text) == 2  # one agent prompt, one customer prompt
            calls += len(llm)
        assert calls == len(r["script"].requests)
    finally:
        while mlflow.active_run():
            mlflow.end_run()
        mlflow.set_tracking_uri(None)

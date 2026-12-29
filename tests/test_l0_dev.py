"""L0-dev (blueprint 3.3): T0's cell with the original manual, from 2 to 3 trials."""

# ruff: noqa: F811 - pytest passes an imported fixture under its own name

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import ccp.baseline as bl
import ccp.l0_dev as l0
import ccp.t0 as t0
from ccp.config import Config
from ccp.fitness import EXIT_STEP_MISSING
from ccp.t0 import Cell
from tests.scripted import Script
from tests.test_fitness import ledger
from tests.test_t0 import GPT, _cfg, cfg, short  # noqa: F401 - fixtures


@pytest.fixture
def arm(cfg: Config, short: list[str], monkeypatch: pytest.MonkeyPatch) -> Config:
    monkeypatch.setattr(l0, "load_frozen", t0.load_frozen)
    return l0.l0_arm(cfg)


def finish_t0(cfg: Config) -> None:
    cell = t0.arm_config(cfg, Cell("original", GPT))
    for phase in ("pilot", "full"):
        assert bl.run_campaign(cell, phase, True, True, label="t0_x", kind="t0") == 0


def test_the_registered_numbers_are_the_blueprints() -> None:
    d = Config.load().l0_dev
    assert (d.num_trials, d.start_check_max) == (3, 0.80)
    assert d.max_tokens_per_trial == 218_000
    # Its files must not be read as T0's, M0b's or the L0 rung's.
    assert not l0.LABEL.startswith(("t0_", "m0b_", "l0_"))


def test_only_the_number_of_trials_differs_from_the_t0_cell(cfg: Config) -> None:
    arm = l0.l0_arm(cfg)
    cell = t0.arm_config(cfg, Cell("original", GPT))
    assert arm.baseline.num_trials == 3 and cell.baseline.num_trials == 2
    arm.baseline.num_trials = 2
    assert arm == cell


def test_a_customer_without_a_cell_is_refused(cfg: Config) -> None:
    cfg.router.chains["user_simulator"] = ["deepinfra/other"]
    with pytest.raises(ValueError, match="no T0 cell"):
        l0.l0_arm(cfg)


def test_it_waits_for_t0(
    cfg: Config, arm: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bl, "run_campaign", lambda *a, **k: pytest.fail("ran"))
    assert l0.main(["--live"]) == EXIT_STEP_MISSING


def test_rehearsal(
    cfg: Config,
    arm: Config,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = Script(lambda request, n: "talk").install(monkeypatch, tmp_path)
    finish_t0(cfg)
    path = bl.results_path(arm)
    first = {(s.task_id, s.trial): s.id for s in bl.load_sims(path)}
    n = len(script.requests)

    assert l0.main([]) == 0 and len(script.requests) == n  # a plan is free
    capsys.readouterr()
    assert l0.main(["--live"]) == 0
    now = {(s.task_id, s.trial): s.id for s in bl.load_sims(path)}
    assert len(first) == 16 and len(now) == 24
    assert first.items() <= now.items()  # T0's trials are kept
    out = capsys.readouterr().out
    assert "L0-dev: 24 trials, 8 tasks" in out
    assert "compliant success   0.0%" in out and "missed transfers    6 of 6" in out
    assert "passed" in out and "'R1': 0" in out

    n = len(script.requests)
    assert l0.main(["--live"]) == 0 and len(script.requests) == n  # nothing left
    # T0's own numbers do not move with the third trial.
    outcomes = bl.load_outcomes(path)
    assert sum(o.trial < cfg.t0.num_trials for o in outcomes) == 16

    cfg.l0_dev.start_check_max = -0.01  # above the line: stop for the user
    assert l0.main([]) == bl.EXIT_PILOT_REVIEW
    assert "FAILED" in capsys.readouterr().out


def test_too_many_tokens_stop_before_any_call(
    cfg: Config, arm: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = Script(lambda request, n: "talk").install(monkeypatch, tmp_path)
    finish_t0(cfg)
    n, mean = len(script.requests), l0.mean_tokens(arm)
    assert mean > 0
    cfg.l0_dev.max_tokens_per_trial = int(mean) - 1
    assert l0.main(["--live"]) == bl.EXIT_PILOT_REVIEW and len(script.requests) == n
    cfg.l0_dev.max_tokens_per_trial = int(mean) + 1
    assert l0.main(["--live"]) == 0 and len(script.requests) > n


def test_the_cap_and_the_number_of_repeats_hold(
    cfg: Config, arm: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[Any] = []

    def campaign(a: Config, phase: str, live: bool, **kw: Any) -> int:
        seen.append((phase, kw["cap_usd"], kw["label"]))
        return bl.EXIT_TRIALS_TO_RETRY

    monkeypatch.setattr(l0, "_missing", lambda a, k: int(k == 3))
    monkeypatch.setattr(bl, "run_campaign", campaign)
    ledger(tmp_path, f"{l0.LABEL}_full", 0.10)
    ledger(tmp_path, "t0_x", 1.0)  # T0's spending has its own cap
    assert l0.main(["--live"]) == bl.EXIT_TRIALS_TO_RETRY
    assert len(seen) == 1 + cfg.t0.max_resumes
    left = pytest.approx(cfg.l0_dev.max_spend_usd - 0.10)
    assert all(s == ("full", left, l0.LABEL) for s in seen)

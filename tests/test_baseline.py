"""L0 baseline runner: phases, resume accounting, pilot review stop. No network."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

import ccp.baseline as bl
from ccp.budget import BudgetGuard
from ccp.config import BudgetConfig, Config
from ccp.subsets import load_frozen

IDS: list[str] = load_frozen("S-24")["task_ids"]


@pytest.fixture
def cfg() -> Config:
    return Config.load()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("network call attempted in a unit test")

    monkeypatch.setattr(litellm, "completion", boom)


def sim(
    task_id: str,
    trial: int = 0,
    reason: str = "user_stop",
    tokens: int = 1000,
    reward: float = 1.0,
) -> Any:
    msgs = (
        [
            SimpleNamespace(
                role="assistant",
                usage={"prompt_tokens": tokens, "completion_tokens": 0},
                cost=0.0,
            )
        ]
        if reason not in bl.INVALID_TERMINATIONS
        else []
    )
    return SimpleNamespace(
        task_id=task_id,
        trial=trial,
        termination_reason=SimpleNamespace(value=reason),
        messages=msgs,
        reward_info=SimpleNamespace(reward=reward),
    )


class TestAccounting:
    def test_remaining_counts_only_valid_trials_below_k(self) -> None:
        sims = [sim(IDS[0], 0), sim(IDS[1], 0, "infrastructure_error"), sim(IDS[2], 3)]
        # k=1: one valid trial-0 run; the infra error and the trial-3 run do not count
        assert bl.remaining_trials(sims, 24, 1) == 23
        assert bl.remaining_trials(sims, 24, 5) == 24 * 5 - 2

    def test_remaining_never_negative(self) -> None:
        sims = [sim(IDS[0], t) for t in range(5)] * 10
        assert bl.remaining_trials(sims, 1, 5) == 0

    def test_pilot_mean_uses_valid_pilot_trials_only(self) -> None:
        sims = [
            sim(IDS[0], 0, tokens=100),
            sim(IDS[1], 0, tokens=300),
            sim(IDS[2], 1, tokens=10_000),  # not a pilot trial
            sim(IDS[3], 0, "infrastructure_error"),
        ]
        assert bl.pilot_mean_tokens(sims, 1) == 200
        assert bl.pilot_mean_tokens([], 1) is None

    def test_phase_budget_scales_with_remaining_and_margin(self, cfg: Config) -> None:
        b = bl.phase_budget(cfg, 10, 1000.0)
        m = cfg.baseline.budget_margin
        assert b.max_tokens_total == int(10 * 1000 * m)
        assert b.max_llm_calls == int(10 * cfg.baseline.reference_calls_per_trial * m)


class TestSummarise:
    def test_pass_k_only_when_every_task_has_k_trials(self) -> None:
        sims = [sim(i, 0) for i in IDS]
        assert bl.summarise(sims, IDS, 1)["pass^1"] == 1.0
        out = bl.summarise(sims, IDS, 5)
        assert out["pass^5"] is None and out["pass^k_note"]

    def test_pass_k_requires_all_k_successes(self) -> None:
        sims = [sim(i, t) for i in IDS for t in range(2)]
        sims[0] = sim(IDS[0], 0, reward=0.0)  # one failure on task 0
        assert bl.summarise(sims, IDS, 2)["pass^2"] == pytest.approx(23 / 24)

    def test_strata_partition_the_valid_trials(self) -> None:
        sims = [sim(i, 0) for i in IDS] + [sim(IDS[0], 0, "infrastructure_error")]
        out = bl.summarise(sims, IDS, 1)
        assert sum(s["n_trials"] for s in out["strata"].values()) == 24
        assert out["n_invalid_trials"] == 1
        assert set(out["strata"]) == {"<=3", "4-6", "7-9", ">=10"}


class TestMain:
    def _disk(self, monkeypatch: pytest.MonkeyPatch, sims: list[Any]) -> None:
        monkeypatch.setattr(bl, "load_sims", lambda p: list(sims))
        monkeypatch.setattr(bl, "results_path", lambda c: Path("/nonexistent"))

    def test_plan_only_makes_no_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._disk(monkeypatch, [])
        monkeypatch.setattr(bl, "run_phase", lambda *a: pytest.fail("ran live"))
        assert bl.main(["--phase", "pilot"]) == bl.EXIT_COMPLETE

    def test_full_refuses_before_pilot(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._disk(monkeypatch, [sim(IDS[0], 0)])
        assert bl.main(["--phase", "full"]) == bl.EXIT_PILOT_INCOMPLETE

    def test_full_stops_for_review_when_pilot_is_expensive(
        self, monkeypatch: pytest.MonkeyPatch, cfg: Config
    ) -> None:
        ref = cfg.baseline.reference_tokens_per_trial
        ratio = cfg.baseline.pilot_review_ratio
        self._disk(monkeypatch, [sim(i, 0, tokens=int(ref * ratio) + 1) for i in IDS])
        assert bl.main(["--phase", "full"]) == bl.EXIT_PILOT_REVIEW
        assert bl.main(["--phase", "full", "--accept-cost"]) == bl.EXIT_COMPLETE

    def test_full_proceeds_at_exactly_the_review_limit(
        self, monkeypatch: pytest.MonkeyPatch, cfg: Config
    ) -> None:
        """Only a mean strictly above the limit stops the run."""
        limit = (
            cfg.baseline.reference_tokens_per_trial * cfg.baseline.pilot_review_ratio
        )
        lo, hi = int(limit), int(limit) + 1  # integer tokens averaging to the limit
        tokens = [lo, hi] * 12 if limit != int(limit) else [int(limit)] * 24
        sims = [sim(i, 0, tokens=t) for i, t in zip(IDS, tokens)]
        assert bl.pilot_mean_tokens(sims, 1) == pytest.approx(limit)
        self._disk(monkeypatch, sims)
        assert bl.main(["--phase", "full"]) == bl.EXIT_COMPLETE

    def _live(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, after: list[Any]
    ) -> list[str]:
        """Live path with tau2 replaced; returns the phases run_phase saw."""
        calls: list[str] = []
        state = {"sims": []}  # empty before the run, ``after`` once it has run

        def fake_run(
            cfg: Config, phase: str, guard: BudgetGuard, p: Any, *_: Any
        ) -> None:
            assert guard.prices == cfg.pricing and guard.prices  # LOG-048
            calls.append(phase)
            state["sims"] = after

        monkeypatch.setattr(bl, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bl, "load_sims", lambda p: list(state["sims"]))
        monkeypatch.setattr(bl, "results_path", lambda c: tmp_path / "none.json")
        monkeypatch.setattr(bl, "run_phase", fake_run)
        monkeypatch.setattr(
            bl,
            "Secrets",
            lambda: SimpleNamespace(
                available_providers=lambda: {"groq", "cerebras"},
                groq_api_key=None,
                cerebras_api_key=None,
            ),
        )
        return calls

    def test_live_pilot_complete_exits_0_and_writes_report(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls = self._live(monkeypatch, tmp_path, [sim(i, 0) for i in IDS])
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_COMPLETE
        assert calls == ["pilot"]
        assert len(list((tmp_path / "results").glob("l0_pilot_*.json"))) == 1

    def test_live_failed_trials_ask_for_rerun(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        after = [sim(i, 0) for i in IDS[:-1]] + [
            sim(IDS[-1], 0, "infrastructure_error")
        ]
        self._live(monkeypatch, tmp_path, after)
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_TRIALS_TO_RETRY

    def test_live_unpriced_model_exits_before_running(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls = self._live(monkeypatch, tmp_path, [])
        cfg = Config.load()
        cfg.pricing = {}
        monkeypatch.setattr(bl.Config, "load", classmethod(lambda c, p=None: cfg))
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_UNPRICED_MODEL
        assert calls == []

    def test_live_missing_keys_exit_before_running(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls = self._live(monkeypatch, tmp_path, [])
        monkeypatch.setattr(
            bl, "Secrets", lambda: SimpleNamespace(available_providers=lambda: set())
        )
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_MISSING_CREDENTIALS
        assert calls == []


class TestRunPhase:
    def test_builds_resumable_config_for_the_frozen_set(
        self, monkeypatch: pytest.MonkeyPatch, cfg: Config
    ) -> None:
        import tau2.runner.batch as batch

        seen: dict[str, Any] = {}
        monkeypatch.setattr(batch, "run_domain", lambda c: seen.setdefault("c", c))
        p = bl.plan(cfg, "full", [])
        bl.run_phase(cfg, "full", BudgetGuard(limits=BudgetConfig()), p)
        c = seen["c"]
        assert c.task_ids == IDS and c.num_trials == cfg.baseline.num_trials
        assert c.auto_resume is True and c.save_to == cfg.baseline.save_to
        assert c.max_retries == 0

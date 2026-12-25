"""Statistical treatment (v2 §5.2): pass^k estimator, IQM, stratified bootstrap, paired effect."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tau2.metrics.agent_metrics import pass_hat_k as tau2_pass_hat_k

from ccp import stats
from ccp.stats import TaskOutcome

RES, LEVEL, SEED = 2_000, 0.95, 7


def outcomes(pattern: dict[str, tuple[str, tuple[float, ...]]]) -> list[TaskOutcome]:
    return [TaskOutcome(t, s, r) for t, (s, r) in pattern.items()]


MIXED = outcomes(
    {
        "a": ("<=3", (1, 1, 1, 1, 1)),
        "b": ("<=3", (1, 0, 1, 1, 1)),
        "c": ("<=3", (0, 0, 0, 0, 0)),
        "d": ("4-6", (1, 1, 1, 1, 1)),
        "e": ("4-6", (0, 1, 0, 1, 0)),
        "f": (">=10", (0, 0, 0, 0, 0)),
        "g": (">=10", (1, 1, 1, 1, 0)),
    }
)


class TestEstimators:
    @given(n=st.integers(1, 8), c=st.integers(0, 8), k=st.integers(1, 8))
    def test_pass_hat_k_matches_tau2(self, n: int, c: int, k: int) -> None:
        c = min(c, n)
        if k > n:
            with pytest.raises(ValueError):
                stats.pass_hat_k(n, c, k)
            return
        assert stats.pass_hat_k(n, c, k) == pytest.approx(tau2_pass_hat_k(n, c, k))

    @given(n=st.integers(1, 8), c=st.integers(0, 7), k=st.integers(1, 8))
    def test_one_more_success_never_lowers_pass_hat_k(
        self, n: int, c: int, k: int
    ) -> None:
        """MR: monotone in successes."""
        if k > n or c + 1 > n:
            return
        assert stats.pass_hat_k(n, c + 1, k) >= stats.pass_hat_k(n, c, k)

    def test_iqm_drops_quartiles(self) -> None:
        assert stats.iqm([0, 1, 2, 3, 4, 5, 6, 7]) == 3.5
        assert stats.iqm([1, 1, 1, 100]) == 1.0
        assert stats.iqm([5]) == 5.0
        with pytest.raises(ValueError):
            stats.iqm([])

    def test_task_outcomes_keep_valid_in_set_ordered_by_trial(self) -> None:
        def sim(t: str, trial: int, r: float, valid: bool = True) -> Any:
            return SimpleNamespace(
                task_id=t, trial=trial, reward_info=SimpleNamespace(reward=r), ok=valid
            )

        sims = [
            sim("a", 1, 0.0),
            sim("a", 0, 1.0),
            sim("a", 2, 1.0, False),
            sim("z", 0, 1),
        ]
        got = stats.task_outcomes(sims, {"a": "<=3"}, lambda s: s.ok)
        assert got == [TaskOutcome("a", "<=3", (1.0, 0.0))]


def test_only_a_full_reward_is_a_success() -> None:
    assert TaskOutcome("a", "<=3", (1.0, 0.5, 0.0)).successes == 1


class TestBootstrap:
    def test_resampling_preserves_stratum_sizes(self) -> None:
        """The mean of a stratum indicator is constant iff resampling is within strata."""
        labels = ["<=3"] * 12 + ["4-6"] * 6 + ["7-9"] * 4 + [">=10"] * 2
        values = np.array([1.0 if s == ">=10" else 0.0 for s in labels])
        boot = stats.stratified_bootstrap(labels, values, 500, np.random.default_rng(0))
        assert np.all(boot == pytest.approx(2 / 24))

    def test_analyse_point_ci_iqm_and_strata(self) -> None:
        a = stats.analyse(MIXED, 5, RES, LEVEL, SEED)
        expected = np.mean([1, 0, 0, 1, 0, 0, 0])
        assert a["pass^5"] == pytest.approx(expected)
        lo, hi = a["ci"]
        assert lo <= a["pass^5"] <= hi and lo < hi
        # rates sorted 0,0,.4,.8,.8,1,1; n=7 drops floor(1.75)=1 from each end
        assert a["iqm_success_rate"] == pytest.approx(np.mean([0, 0.4, 0.8, 0.8, 1]))
        assert a["strata"][">=10"]["n_tasks"] == 2
        assert (a["n_tasks"], a["n_trials"]) == (7, 35)
        assert "agent x task" in a["caveat"]

    def test_analyse_is_reproducible_from_its_seed(self) -> None:
        assert stats.analyse(MIXED, 5, RES, LEVEL, SEED) == stats.analyse(
            MIXED, 5, RES, LEVEL, SEED
        )

    @pytest.mark.parametrize("reward,mirrored", [(0.0, False), (1.0, True)])
    def test_same_score_everywhere_gives_a_one_sided_bound(
        self, reward: float, mirrored: bool
    ) -> None:
        """0 of 40 tasks is not proof of 0: the bound is 7.2% (blueprint v3, W5)."""
        ids = [f"t{i}" for i in range(40)]
        a = stats.analyse(
            outcomes({t: ("<=3", (reward,) * 5) for t in ids}), 5, 100, LEVEL, SEED
        )
        expected = [1 - 0.0722, 1.0] if mirrored else [0.0, 0.0722]
        for block in (a, a["strata"]["<=3"]):
            assert block["ci"] == pytest.approx(expected, abs=1e-4)
            assert block["ci_method"] == stats.CI_ONE_SIDED

    def test_interval_covers_its_stated_level(self) -> None:
        """A 90% interval must not be labelled 95%: compare with exact quantiles."""
        boot = np.linspace(0.0, 1.0, 1001)
        ci, method = stats.interval(np.array([0.0, 1.0]), boot, 0.95)
        assert ci == pytest.approx([0.025, 0.975]) and method == stats.CI_BOOTSTRAP
        assert stats.analyse(MIXED, 5, RES, LEVEL, SEED)["ci_level"] == LEVEL

    def test_bootstrap_spread_is_the_real_spread(self) -> None:
        """2 tasks, one always and one never solved: sd of the mean is 1/sqrt(8)."""
        two = outcomes({"a": ("<=3", (1, 1)), "b": ("<=3", (0, 0))})
        sd = stats.analyse(two, 2, 20_000, LEVEL, SEED)["bootstrap"]["sd"]
        assert sd == pytest.approx(8**-0.5, abs=0.01)

    def test_mean_with_ci_is_a_plain_mean_over_tasks(self) -> None:
        strata = {"a": "x", "b": "x", "c": "y"}
        m = stats.mean_with_ci({"a": 0.0, "b": 0.5, "c": 1.0}, strata, RES, LEVEL, SEED)
        assert m["mean"] == pytest.approx(0.5) and m["n_tasks"] == 3
        assert m["ci"][0] < 0.5 < m["ci"][1]
        with pytest.raises(ValueError):
            stats.mean_with_ci({}, strata, RES, LEVEL, SEED)

    def test_permuting_tasks_keeps_point_estimate_and_iqm(self) -> None:
        """MR: task order carries no information."""
        a = stats.analyse(MIXED, 5, RES, LEVEL, SEED)
        b = stats.analyse(list(reversed(MIXED)), 5, RES, LEVEL, SEED)
        assert (a["pass^5"], a["iqm_success_rate"]) == (
            b["pass^5"],
            b["iqm_success_rate"],
        )

    def test_empty_is_refused(self) -> None:
        with pytest.raises(ValueError):
            stats.analyse([], 5, RES, LEVEL, SEED)


class TestCompare:
    def test_self_comparison_is_zero_and_ties(self) -> None:
        """MR: an arm compared with itself has no effect."""
        c = stats.compare(MIXED, MIXED, 5, RES, LEVEL, SEED)
        assert c["delta"] == 0.0 and c["ci"] == [0.0, 0.0]
        assert {v["verdict"] for v in c["strata"].values()} == {"tie"}

    @settings(max_examples=25, deadline=None)
    @given(st.lists(st.integers(0, 5), min_size=7, max_size=7))
    def test_compare_is_antisymmetric(self, successes: list[int]) -> None:
        """MR: swapping arms negates the effect."""
        arm = [
            TaskOutcome(o.task_id, o.stratum, (1.0,) * s + (0.0,) * (5 - s))
            for o, s in zip(MIXED, successes)
        ]
        ab = stats.compare(MIXED, arm, 5, 200, LEVEL, SEED)
        ba = stats.compare(arm, MIXED, 5, 200, LEVEL, SEED)
        assert ab["delta"] == pytest.approx(-ba["delta"])

    def test_clear_improvement_is_a_win_per_stratum(self) -> None:
        fail = outcomes({f"t{i}": ("<=3", (0, 0, 0)) for i in range(5)})
        win = outcomes({f"t{i}": ("<=3", (1, 1, 1)) for i in range(5)})
        c = stats.compare(fail, win, 3, RES, LEVEL, SEED)
        assert c["delta"] == 1.0 and c["strata"]["<=3"]["verdict"] == "win"
        assert (
            stats.compare(win, fail, 3, RES, LEVEL, SEED)["strata"]["<=3"]["verdict"]
            == "loss"
        )

    def test_different_task_sets_are_void(self) -> None:
        with pytest.raises(ValueError, match="task sets differ"):
            stats.compare(MIXED, MIXED[:-1], 5, RES, LEVEL, SEED)

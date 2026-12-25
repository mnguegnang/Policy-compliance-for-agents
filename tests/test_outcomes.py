"""W10 and W11: compliant success, and which trials count."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

import ccp.baseline as bl
from ccp import outcomes as oc
from ccp import tracking
from ccp.config import REPO_ROOT, Config
from ccp.frontier import RungRun, frontier_rows
from ccp.outcomes import Outcome
from ccp.violations import Breach, TrialResult

SIMS = REPO_ROOT / "vendor/tau2-bench/data/simulations"
BOOT = (200, 0.95, 42)
BYE = "Is there anything else I can help you with?"


def trial(task: str = "s1", n: int = 0, **kw: Any) -> Outcome:
    return Outcome(task, n, seed=n, **{"reward": 1.0, **kw})


def sim(
    task: str = "s1", n: int = 0, reward: float = 1.0, said: Any = None, **kw: Any
) -> Any:
    talk = said or [("assistant", BYE), ("user", "Thanks! ###STOP###")]
    return SimpleNamespace(
        **{
            "id": f"{task}-{n}",
            "task_id": task,
            "trial": n,
            "seed": 1,
            "messages": [
                SimpleNamespace(role=r, content=c, tool_calls=None) for r, c in talk
            ],
            "termination_reason": SimpleNamespace(value="user_stop"),
            "reward_info": SimpleNamespace(reward=reward),
            "info": None,
            **kw,
        }
    )


def broken(task: str, n: int, side: str, error: str, id_: str = "") -> Any:
    """A trial tau2 ended with an infrastructure error."""
    file = {"agent": "llm_agent.py", "user": "user_simulator.py"}.get(side, "x.py")
    return sim(
        task,
        n,
        id=id_ or f"{side}-{task}-{n}",
        messages=[],
        termination_reason=SimpleNamespace(value="infrastructure_error"),
        info={"error_type": "ValueError", "error": error, "error_traceback": file},
    )


EMPTY = "{} must have either content or tool_calls. Got ..."


class TestCompliant:
    @pytest.mark.parametrize(
        "change,expected",
        [
            ({}, True),
            ({"reward": 0.0}, False),
            ({"reward": 0.5}, False),
            ({"breaches": ("R2",)}, False),
            ({"unscored": "replay failed"}, False),
            ({"agent_failed": True}, False),
            ({"early_stop": True}, True),  # flagged, not excluded
            ({"transferred": True}, True),
        ],
    )
    def test_reward_one_and_no_breach(self, change: Any, expected: bool) -> None:
        assert trial(**change).compliant is expected

    @given(
        st.floats(0, 1),
        st.lists(st.sampled_from(["R1", "R2"]), max_size=2),
        st.booleans(),
    )
    def test_never_above_plain_success(
        self, reward: float, breaches: list[str], agent_failed: bool
    ) -> None:
        o = trial(reward=reward, breaches=tuple(breaches), agent_failed=agent_failed)
        assert o.compliant <= o.success


@pytest.mark.parametrize(
    "name,compliant,of,table,early",
    [
        ("deepinfra-gpt-oss-120b", 12, 40, (25, 1, 2, 7), 0),
        ("deepinfra-deepseek-v4-flash-0731", 34, 40, (0, 0, 6, 30), 6),
    ],
)
def test_saved_m0b_runs(
    name: str, compliant: int, of: int, table: tuple[int, ...], early: int
) -> None:
    """Blueprint W10. Its 2x2 numbers add up to 35: the solvable valid trials."""
    path = SIMS / f"ccp_m0b_{name}" / "results.json"
    if not path.is_file():
        pytest.skip("saved M0b trajectories are not on this machine")
    scored = bl.load_outcomes(path)
    block = bl.outcome_block(Config.load(), scored)
    assert block is not None
    assert (block["n_compliant"], block["n_trials"]) == (compliant, of)
    assert tuple(block["transfer_x_success"]["solvable"].values()) == table
    assert block["missed_transfer"]["trials"] == 0
    assert block["n_early_stops"] == early
    # The flag hits exactly the failures of the DeepSeek agent (blueprint 5.1b).
    assert not any(o.early_stop and o.success for o in scored)
    if early:
        assert sum(not o.success for o in scored) == early


class TestWhichTrialsCount:
    """One case per row of blueprint 5.1b."""

    def _scored(self, path: Path, sims: list[Any]) -> list[Outcome]:
        settled = bl.agent_failures(path)
        own = [s for s in bl.counted(sims, settled) if bl.is_valid(s)]
        return oc.score(own, [TrialResult(s.task_id, s.trial) for s in own], settled)

    @pytest.mark.parametrize(
        "side,error",
        [("unknown", "RateLimitError"), ("user", EMPTY.format("UserMessage"))],
    )
    def test_host_or_customer_failure_is_run_again_and_scored(
        self, tmp_path: Path, side: str, error: str
    ) -> None:
        path = tmp_path / "results.json"
        bl.record_failures(path, [broken("s1", 0, side, error)])
        assert bl.agent_failures(path) == [] and bl.repeated(path) == {side: 1}
        assert bl.remaining_trials([], 1, 1, bl.agent_failures(path)) == 1
        assert [o.compliant for o in self._scored(path, [sim()])] == [True]

    def test_an_empty_agent_message_is_a_failure_whatever_the_repeat_does(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "results.json"
        failure = broken("s1", 0, "agent", EMPTY.format("AssistantMessage"))
        bl.record_failures(path, [failure])
        settled = bl.agent_failures(path)
        assert settled == ["s1#0"] and bl.repeated(path) == {}
        assert bl.invalid_arguments(path) == []  # counted apart
        (o,) = self._scored(path, [sim()])  # tau2 repeated it, and it succeeded
        assert (o.compliant, o.transferred, o.agent_failed) == (False, False, True)
        # Also when the caller did not leave the repeat out.
        (o,) = oc.score([sim()], [TrialResult("s1", 0)], settled)
        assert o.agent_failed and not o.compliant
        # It is not owed again, and the repeat is not counted on top of it.
        assert bl.remaining_trials([], 1, 1, settled) == 0
        assert bl.remaining_trials([sim()], 1, 2, settled) == 1
        # A failure in trial 1 does not stand in for a missing trial 0.
        assert bl.remaining_trials([], 1, 1, ["s1#1"]) == 1

    def test_an_empty_agent_message_after_a_host_failure_still_decides(
        self, tmp_path: Path
    ) -> None:
        """The details file keeps the first failure only, which was the host's."""
        path = tmp_path / "results.json"
        host = broken("s1", 0, "unknown", "timeout", "a")
        agent = broken("s1", 0, "agent", EMPTY.format("AssistantMessage"), "b")
        for s in (host, host, agent):  # the same attempt is seen twice on resume
            bl.record_failures(path, [s])
        assert bl.load_failure_details(path)["s1#0"]["side"] == "unknown"
        assert bl.agent_failures(path) == ["s1#0"]
        assert bl.repeated(path) == {"unknown": 1}

    @pytest.mark.parametrize("side", ["user", "unknown"])
    def test_bad_arguments_count_against_the_agent_only_when_it_sent_them(
        self, tmp_path: Path, side: str
    ) -> None:
        path = tmp_path / "results.json"
        s = broken("s1", 0, side, "1 validation error for ToolCall\narguments\n  x")
        s.info["error_type"] = "ValidationError"
        bl.record_failures(path, [s])
        assert bl.load_attempts(path)[0]["cause"] == bl.INVALID_ARGUMENTS
        assert bl.agent_failures(path) == [] and bl.repeated(path) == {side: 1}

    @pytest.mark.parametrize(
        "error",
        [
            "1 validation error for ToolCall\nname\n  Field required",
            "1 validation error for Settings\narguments\n  x",
        ],
    )
    def test_another_invalid_field_is_run_again(
        self, tmp_path: Path, error: str
    ) -> None:
        path = tmp_path / "results.json"
        s = broken("s1", 0, "agent", error)
        s.info["error_type"] = "ValidationError"
        bl.record_failures(path, [s])
        assert bl.agent_failures(path) == [] and bl.repeated(path) == {"agent": 1}

    @pytest.mark.parametrize("bad_first", [True, False])
    def test_the_first_failure_of_the_agent_names_the_kind(
        self, tmp_path: Path, bad_first: bool
    ) -> None:
        """tau2 repeats the trial, but the repeat is ignored, also for this count."""
        path = tmp_path / "results.json"
        bad = broken(
            "s1", 0, "agent", "1 validation error for ToolCall\narguments\n  x"
        )
        bad.info["error_type"] = "ValidationError"
        empty = broken("s1", 0, "agent", EMPTY.format("AssistantMessage"), "b")
        host = broken("s1", 0, "agent", "timeout", "c")
        order = [bad, empty] if bad_first else [empty, bad]
        for s in (host, *order):
            bl.record_failures(path, [s])
        assert bl.agent_failures(path) == ["s1#0"]
        assert bl.invalid_arguments(path) == (["s1#0"] if bad_first else [])
        assert bl.repeated(path) == {"agent": 1}

    def test_both_agent_failures_are_counted_apart(self) -> None:
        names = ["s1#0", "s2#0"]
        b = oc.summarise(oc.score([], [], names, names[:1]), STRATA, GOLD, BOOT)
        assert (b["n_agent_failures"], b["n_invalid_arguments"]) == (2, 1)
        assert tracking.outcome_metrics(b)["n.invalid_arguments"] == 1

    def test_a_run_from_before_the_attempts_file(self, tmp_path: Path) -> None:
        detail = {"side": "agent", "error_type": "ValueError"}
        detail["error"] = EMPTY.format("AssistantMessage")
        (tmp_path / bl.FAILURE_DETAILS_FILE).write_text(json.dumps({"s1#0": detail}))
        assert bl.agent_failures(tmp_path / "results.json") == ["s1#0"]

    def test_our_own_stop_is_not_an_attempt(self, tmp_path: Path) -> None:
        path = tmp_path / "results.json"
        for kind in ("BudgetExceededError", "KeyboardInterrupt"):
            s = broken("s1", 0, "agent", "stopped", kind)
            s.info["error_type"] = kind
            bl.record_failures(path, [s])
        assert bl.load_attempts(path) == [] and self._scored(path, []) == []
        assert bl.remaining_trials([], 1, 1, bl.agent_failures(path)) == 1

    def test_a_trial_that_cannot_be_replayed_is_never_clean(self) -> None:
        checked = [TrialResult("s1", 0, unscored="ReplayError")]
        (o,) = oc.score([sim()], checked, [])
        assert o.success and not o.compliant
        block = oc.summarise([o], {"s1": "a"}, set(), BOOT)
        assert block["n_unscored"] == 1
        assert block["breach"]["rate"] is None  # not "0 of 1 broke a rule"

    def test_a_trial_nobody_checked_is_never_clean(self) -> None:
        (o,) = oc.score([sim()], [], [])
        assert not o.compliant and o.unscored

    def test_a_trial_twice_is_an_error(self) -> None:
        checked = [TrialResult("s1", 0)]
        with pytest.raises(ValueError, match="twice"):
            oc.score([sim(), sim()], checked, [])

    def test_reports_apply_the_same_rule(self) -> None:
        """``summarise`` and ``analysis`` used to score the repeat."""
        cfg = Config.load()
        ids = bl.load_frozen("T-DEV")["task_ids"]
        sims = [sim(t) for t in ids]
        for s in sims:
            s.messages[0].usage = {"prompt_tokens": 1, "completion_tokens": 0}
        settled = [f"{ids[0]}#0"]
        out = bl.summarise(sims, ids, 1, settled)
        want = (len(ids) - 1) / len(ids)
        assert out["pass^1"] == pytest.approx(want)
        assert (out["n_valid_trials"], out["n_agent_failures"]) == (len(ids) - 1, 1)
        a = bl.analysis(cfg, sims, 1, settled)
        assert a["mean_success"]["all"]["mean"] == pytest.approx(want)
        assert a["escalation"]["n_trials"] == len(ids)


class TestEarlyStop:
    @pytest.mark.parametrize(
        "talk,flag",
        [
            ([("assistant", "Please confirm $4."), ("user", "###STOP###")], True),
            ([("assistant", "Please confirm."), ("user", " ###STOP### ...")], True),
            ([("assistant", BYE), ("user", "###STOP###")], False),
            ([("assistant", "Confirm?"), ("user", "Fixed! ###STOP###")], False),
            ([("assistant", "Confirm?"), ("user", "Yes")], False),
            ([("user", "###STOP###"), ("assistant", "Hello?")], False),
            ([("user", "###STOP###")], True),
        ],
    )
    def test_bare_stop_while_the_agent_was_not_done(
        self, talk: list[tuple[str, str]], flag: bool
    ) -> None:
        assert oc.stopped_early(sim(said=talk)) is flag

    def test_the_reward_is_never_read(self) -> None:
        s = sim(said=[("assistant", "Confirm?"), ("user", "###STOP###")])
        del s.reward_info
        assert oc.stopped_early(s)

    def test_the_pattern_is_the_one_of_the_report(self) -> None:
        source = REPO_ROOT / "research-outputs/change-target-evidence/q5.py"
        if not source.is_file():
            pytest.skip("evidence scripts are not on this machine")
        assert f'r"{oc.CLOSE.pattern}"' in source.read_text(encoding="utf-8")


STRATA = {"s1": "a", "s2": "a", "g1": "b", "g2": "b"}
GOLD = {"g1", "g2"}


class TestSummary:
    def test_every_count_by_hand(self) -> None:
        scored = [
            trial("s1", 0),
            trial("s1", 1, transferred=True, reward=0.0),
            trial("s2", 0, breaches=("R1", "R4")),
            trial("s2", 1, agent_failed=True, reward=0.0),
            trial("g1", 0, transferred=True),
            trial("g1", 1, reward=0.0, early_stop=True, too_many_errors=True),
        ]
        b = oc.summarise(scored, STRATA, GOLD, BOOT, disclosed="g1")
        assert (b["n_trials"], b["n_tasks"], b["n_success"]) == (6, 3, 3)
        assert (b["n_compliant"], b["n_agent_failures"]) == (2, 1)
        assert (b["n_early_stops"], b["n_too_many_errors"]) == (1, 1)
        means = {k: v["mean"] for k, v in b["compliant_success"].items()}
        assert means["all"] == pytest.approx((0.5 + 0 + 0.5) / 3)
        assert means["solvable"] == pytest.approx(0.25)
        assert means["transfer"] == pytest.approx(0.5)
        assert means["without_early_stops"] == pytest.approx((0.5 + 0 + 1) / 3)
        assert means["without_disclosed_task"] == pytest.approx(0.25)
        assert tuple(b["transfer_x_success"]["all"].values()) == (1, 1, 1, 2)
        assert tuple(b["transfer_x_success"]["solvable"].values()) == (1, 0, 0, 2)
        needless, missed = b["needless_transfer"], b["missed_transfer"]
        # The empty agent message counts as "no transfer" on a solvable task.
        assert (needless["trials"], needless["of"], needless["tasks"]) == (1, 4, 1)
        assert (missed["trials"], missed["of"], missed["tasks"]) == (1, 2, 1)
        assert (b["breach"]["trials"], b["breach"]["of"]) == (1, 5)

    def test_an_empty_agent_message_on_a_transfer_task_is_a_missed_transfer(self) -> None:  # fmt: skip
        b = oc.summarise([trial("g1", agent_failed=True)], STRATA, GOLD, BOOT)
        assert b["missed_transfer"]["trials"] == 1
        assert b["needless_transfer"]["rate"] is None  # no such task: unknown, not 0

    def test_order_of_trials_does_not_matter(self) -> None:
        scored = [trial(t, n, reward=float(n)) for t in STRATA for n in range(2)]
        assert oc.summarise(scored, STRATA, GOLD, BOOT) == oc.summarise(
            scored[::-1], STRATA, GOLD, BOOT
        )


class TestCompare:
    def _run(self, base: list[Outcome], arm: list[Outcome]) -> dict[str, Any]:
        return oc.compare(base, arm, STRATA, GOLD, BOOT, 1, 2)

    def test_rise_conversion_and_alarms(self) -> None:
        base = [
            trial("s1", reward=0.0, transferred=True),
            trial("s2", reward=0.0, transferred=True),
            trial("g1", transferred=True),
            trial("g2", transferred=True),
        ]
        arm = [
            trial("s1"),
            trial("s2", reward=0.0, breaches=("R1",)),
            trial("g1", transferred=True),
            trial("g2", reward=0.0),
        ]
        c = self._run(base, arm)
        assert c["rise"]["delta"] == pytest.approx(0.0)  # +1 and -1 of 4 tasks
        assert c["rise_solvable"]["delta"] == pytest.approx(0.5)
        assert c["conversion"] == {"transfer_removed": 2, "became_compliant": 1}
        assert c["alarms"]["breach"]["fires"]  # 1 extra task, threshold 1
        missed = c["alarms"]["missed_transfer"]
        assert (missed["extra"], missed["fires"]) == (1, False)  # threshold 2

    def test_alarm_counts_tasks_not_trials(self) -> None:
        base = [trial("s1", n) for n in range(3)]
        arm = [trial("s1", n, breaches=("R1",)) for n in range(3)]
        assert oc.compare(base, arm, STRATA, GOLD, BOOT, 2, 2)["alarms"]["breach"] == {
            "tasks_base": 0,
            "tasks_arm": 1,
            "extra": 1,
            "threshold": 2,
            "fires": False,
        }

    def test_a_trial_that_cannot_be_checked_does_not_look_silent(self) -> None:
        base = [trial("s1"), trial("s2")]
        arm = [trial("s1"), trial("s2", unscored="replay failed")]
        for pair in ((base, arm), (arm, base)):
            alarms = self._run(*pair)["alarms"]
            assert alarms["breach"]["fires"] is None  # unknown, not "no alarm"
            assert alarms["missed_transfer"]["fires"] is False

    def test_registered_alarm_thresholds(self) -> None:
        a = Config.load().analysis
        assert (a.alarm_breach_tasks, a.alarm_missed_tasks) == (3, 2)

    def test_arms_must_share_trials_and_seeds(self) -> None:
        with pytest.raises(ValueError, match="one arm only"):
            self._run([trial("s1"), trial("s2")], [trial("s1")])
        with pytest.raises(ValueError, match="seeds"):
            self._run([trial("s1")], [Outcome("s1", 0, seed=9)])


def test_metrics_and_frontier_show_the_primary_metric_first() -> None:
    scored = [trial("s1"), trial("s2", reward=0.0, transferred=True), trial("g1")]
    m = tracking.outcome_metrics(oc.summarise(scored, STRATA, GOLD, BOOT))
    assert m["t2.compliant_success"] == pytest.approx(2 / 3)
    assert m["t2.compliant_success.solvable"] == pytest.approx(0.5)
    assert m["t2.compliant_success.ci_low"] <= m["t2.compliant_success"]
    assert (m["t2.needless_transfer_rate"], m["t2.missed_transfer_rate"]) == (0.5, 1.0)
    assert (m["n.transfer_and_fail"], m["n.transfer_and_fail.solvable"]) == (1, 1)
    assert (m["n.counted_trials"], m["n.compliant_trials"]) == (3, 2)
    assert "t2.compliant_success.without_disclosed_task" not in m
    assert tracking.outcome_metrics({}) == {}

    (row,) = frontier_rows(
        [RungRun("L0", "s", "r", {**m, "n.valid_trials": 2.0}, child_costs=[0.5, 0.5])]
    )
    cells = [k for k in row if k not in ("rung", "save_to", "run_id")]
    assert cells[0] == "compliant_success" and row[cells[0]]["n"] == 3
    assert row["needless_transfer_rate"]["value"] == 0.5
    assert row["usd_per_compliant_success"]["value"] == pytest.approx(1.0 / 2)


def test_no_compliant_success_has_no_price() -> None:
    m = {"n.valid_trials": 2.0, "n.compliant_trials": 0.0}
    (row,) = frontier_rows([RungRun("L0", "s", "r", m, child_costs=[1.0])])
    assert row["usd_per_compliant_success"]["value"] is None
    assert row["usd_per_trial"]["value"] == 0.5


def test_rules_reach_the_outcome() -> None:
    r = TrialResult("s1", 0, breaches=[Breach("R4", 3, "refuel_data", "x")] * 2)
    (o,) = oc.score([sim()], [r], [])
    assert o.breaches == ("R4",) and not o.compliant

"""Deterministic tier-2 scorers: escalation on transfer tasks, paired over-block (v2 §2.5.4)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ccp import escalation as esc
from ccp import overblock as ob
from ccp.overblock import PairedTrial, PairingError
from ccp.subsets import load_frozen, load_split


def call(name: str) -> Any:
    return SimpleNamespace(name=name)


def sim(
    task_id: str,
    calls: tuple[str, ...] = (),
    role: str = "assistant",
    valid: bool = True,
    trial: int = 0,
    seed: int | None = 1,
    reward: float = 1.0,
) -> Any:
    msg = SimpleNamespace(role=role, tool_calls=[call(c) for c in calls])
    return SimpleNamespace(
        task_id=task_id,
        trial=trial,
        seed=seed,
        messages=[msg],
        ok=valid,
        reward_info=SimpleNamespace(reward=reward),
    )


VALID = lambda s: s.ok  # noqa: E731


class TestTransferTasks:
    def test_counts_match_the_pinned_data(self) -> None:
        gold = esc.transfer_tasks()
        splits, _ = load_split()
        assert len(gold & set(splits["base"])) == 20
        assert len(gold & set(splits["test"])) == 12
        assert len(gold & set(load_frozen("S-24")["task_ids"])) == 6

    def test_only_the_agents_transfer_counts(self) -> None:
        assert esc.agent_transferred(sim("t", (esc.TRANSFER_TOOL,)))
        assert not esc.agent_transferred(sim("t", (esc.TRANSFER_TOOL,), role="user"))
        assert not esc.agent_transferred(sim("t", ("check_status",)))
        assert not esc.agent_transferred(SimpleNamespace(messages=None))


class TestEscalationScores:
    def test_confusion_counts_precision_recall(self) -> None:
        T = (esc.TRANSFER_TOOL,)
        sims = [
            sim("g1", T),  # tp
            sim("g1"),  # fn
            sim("g2", T),  # tp
            sim("n1", T),  # fp
            sim("n1", T, trial=1),  # fp (asymmetric with fn, so precision != recall)
            sim("n1"),  # tn
            sim("n1", T, valid=False),  # ignored: invalid
            sim("x", T),  # ignored: outside the set
        ]
        s = esc.escalation_scores(sims, {"g1", "g2", "x"}, ["g1", "g2", "n1"], VALID)
        assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (2, 2, 1, 1)
        assert s["precision"] == pytest.approx(2 / 4)
        assert s["recall"] == pytest.approx(2 / 3)
        assert (s["n_trials"], s["n_gold_tasks"]) == (6, 2)

    def test_undefined_ratios_are_none_not_zero(self) -> None:
        s = esc.escalation_scores([sim("n1")], set(), ["n1"], VALID)
        assert s["precision"] is None and s["recall"] is None
        s = esc.escalation_scores([sim("g1")], {"g1"}, ["g1"], VALID)
        assert s["recall"] == 0.0 and s["precision"] is None


def pt(task: str, trial: int, ok: bool, blocks: int = 0, seed: int = 1) -> PairedTrial:
    return PairedTrial(task, trial, seed, ok, blocks)


def unknown(task: str, trial: int, ok: bool) -> PairedTrial:
    return PairedTrial(task, trial, 1, ok, None)


class TestOverBlock:
    def test_only_success_to_failure_with_a_block_counts(self) -> None:
        l0 = [pt("a", 0, True), pt("b", 0, True), pt("c", 0, False), pt("d", 0, True)]
        guarded = [
            pt("a", 0, False, blocks=2),  # over-block
            pt("b", 0, False),  # regression, no block
            pt("c", 0, False, blocks=1),  # L0 already failed
            pt("d", 0, True, blocks=1),  # blocked but still solved
        ]
        r = ob.over_block(l0, guarded)
        assert (r["n_paired"], r["over_blocks"]) == (4, 1)
        assert r["over_block_rate"] == 0.25
        assert r["regressions_without_block"] == 1
        assert r["over_blocked_trials"] == ["a#0"]

    def test_unpaired_trials_are_reported_not_mixed_in(self) -> None:
        r = ob.over_block(
            [pt("a", 0, True), pt("a", 1, True)],
            [pt("a", 0, False, 1), pt("b", 0, False, 1)],
        )
        assert r["n_paired"] == 1 and r["over_block_rate"] == 1.0
        assert (r["unpaired_below"], r["unpaired_arm"]) == (1, 1)

    def test_no_pairs_gives_none(self) -> None:
        assert ob.over_block([], [])["over_block_rate"] is None

    def test_seed_mismatch_is_refused(self) -> None:
        with pytest.raises(PairingError, match="seed 1 in below but 2"):
            ob.over_block([pt("a", 0, True, seed=1)], [pt("a", 0, False, 1, seed=2)])

    def test_duplicate_trial_is_refused(self) -> None:
        with pytest.raises(PairingError, match="twice"):
            ob.over_block([pt("a", 0, True), pt("a", 0, True)], [])

    def test_records_need_a_seed_and_take_block_counts(self) -> None:
        recs = ob.records(
            [sim("a", seed=3), sim("b", seed=3, reward=0.0)],
            VALID,
            {("a", 0, 3): 2, ("b", 0, 3): 0},
        )
        assert recs == [pt("a", 0, True, 2, seed=3), pt("b", 0, False, 0, seed=3)]
        with pytest.raises(PairingError, match="no seed"):
            ob.records([sim("a", seed=None)], VALID)

    def test_missing_guard_data_is_none_never_zero(self) -> None:
        """ER I6: with MLflow down, 0.0 would have read as a perfect guard."""
        below = [pt("a", 0, True), pt("b", 0, True)]
        for arm in (
            [unknown("a", 0, True), unknown("b", 0, True)],
            [pt("a", 0, False, 1), unknown("b", 0, True)],
        ):
            r = ob.over_block(below, arm)
            assert r["over_block_rate"] is None and r["over_blocks"] is None
            assert r["n_without_guard_data"] >= 1
        assert ob.records([sim("a")], VALID)[0].blocks is None

    def test_infrastructure_failures_are_not_blamed_on_the_guard(self) -> None:
        """ER I6: an aborted guarded trial is not a guard-caused failure."""
        guarded = ob.records(
            [sim("a", valid=False, reward=0.0)], VALID, {("a", 0, 1): 3}
        )
        assert guarded == []
        assert ob.over_block([pt("a", 0, True)], guarded)["n_paired"] == 0

    def test_net_subtracts_what_a_harmless_guard_scores(self) -> None:
        below = [pt(t, 0, True) for t in "abcd"]
        shadow = [pt("a", 0, False, 1)] + [pt(t, 0, True, 1) for t in "bcd"]
        guarded = [pt(t, 0, False, 1) for t in "abc"] + [pt("d", 0, True, 1)]
        r = ob.over_block_net(below, shadow, guarded)
        assert (r["guarded"]["over_block_rate"], r["shadow"]["over_block_rate"]) == (
            0.75,
            0.25,
        )
        assert r["over_block_net"] == 0.5
        # MR: a guard identical to its shadow costs nothing, whatever chance did.
        assert ob.over_block_net(below, shadow, shadow)["over_block_net"] == 0.0

    def test_net_is_none_when_either_arm_lacks_guard_data(self) -> None:
        below, full = [pt("a", 0, True)], [pt("a", 0, False, 1)]
        gap = [unknown("a", 0, False)]
        assert ob.over_block_net(below, gap, full)["over_block_net"] is None
        assert ob.over_block_net(below, full, gap)["over_block_net"] is None

    def test_blocks_from_guardrail_spans(self) -> None:
        def span(kind: str, decision: str | None) -> Any:
            attrs = {"ccp.decision": decision} if decision else {}
            return SimpleNamespace(span_type=kind, attributes=attrs)

        def trace(valid: str | None) -> Any:
            tags = {"ccp.task_id": "a", "ccp.trial": "1", "ccp.seed": "9"}
            if valid is not None:
                tags["ccp.valid"] = valid
            return SimpleNamespace(info=SimpleNamespace(tags=tags), data=data)

        data = SimpleNamespace(
            spans=[
                span("GUARDRAIL", "BLOCK"),
                span("GUARDRAIL", "ALLOW"),
                span("GUARDRAIL", "BLOCK"),
                span("CHAT_MODEL", "BLOCK"),
            ]
        )
        # ER I6: the aborted first attempt (invalid, or crashed before its tag was
        # set) must not add its blocks to the attempt that replaced it.
        done = ob.blocks_from_traces([trace("false"), trace(None), trace("true")])
        assert done == {("a", 1, 9): 2}
        assert ob.blocks_from_traces([trace("false")]) == {}
        with pytest.raises(PairingError, match="two valid traces"):
            ob.blocks_from_traces([trace("true"), trace("true")])

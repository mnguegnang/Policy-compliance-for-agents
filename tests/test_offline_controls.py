"""Harness controls with a known answer, no model needed (blueprint v3 §2.5.6).

If one fails, tau2 or our use of it changed, and no score from it can be trusted.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.data_model.tasks import Task
from tau2.evaluator.evaluator_action import ActionEvaluator
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.registry import registry

from ccp import violations as vio
from ccp.subsets import TELECOM_DIR, load_split

SPLITS, _ = load_split()
TASKS = {
    t["id"]: Task(**t)
    for t in json.loads((TELECOM_DIR / "tasks.json").read_text(encoding="utf-8"))
    if t["id"] in set(SPLITS["base"])
}
MAKE_ENV = registry.get_env_constructor("telecom")


def reward(task: Task, messages: list[Any]) -> float:
    """tau2's own reward for a finished conversation."""
    env = EnvironmentEvaluator.calculate_reward(
        environment_constructor=MAKE_ENV, task=task, full_trajectory=messages
    )
    action = ActionEvaluator.calculate_reward(task=task, full_trajectory=messages)
    basis = {b.value for b in task.evaluation_criteria.reward_basis}
    total = 1.0
    for part in (env.reward_breakdown or {}, action.reward_breakdown or {}):
        for name, value in part.items():
            if getattr(name, "value", name) in basis:
                total *= value
    return total


def replay_reference(task: Task) -> tuple[Any, list[Any]]:
    """Run the reference solution; return the final environment and its messages."""
    env, state = MAKE_ENV(), task.initial_state
    env.set_state(state.initialization_data, state.initialization_actions, [])
    messages: list[Any] = []
    for i, a in enumerate(task.evaluation_criteria.actions):
        call = ToolCall(
            id=str(i), name=a.name, arguments=a.arguments, requestor=a.requestor
        )
        kind = AssistantMessage if a.requestor == "assistant" else UserMessage
        messages += [kind(role=a.requestor, tool_calls=[call]), env.get_response(call)]
    return env, messages


def test_reference_solutions_solve_every_task_and_break_no_rule() -> None:
    """114 of 114. R5 is left out: reference solutions contain no lookups."""
    failed, breaches = [], []
    for task_id, task in TASKS.items():
        env, messages = replay_reference(task)
        for assertion in task.evaluation_criteria.env_assertions or []:
            if not env.run_env_assertion(assertion, raise_assertion_error=False):
                failed.append(task_id)
        sim = SimpleNamespace(task_id=task_id, trial=0, messages=messages)
        result = vio.check_trial(task, sim, MAKE_ENV)
        assert result.unscored is None, (task_id, result.unscored)
        breaches += [b for b in result.breaches if b.rule != "R5"]
    assert len(TASKS) == 114 and not failed and not breaches


@pytest.mark.parametrize(
    "transfer,split,expected",
    [(False, "base", 0), (True, "test", 12), (True, "train", 8)],
)
def test_trivial_agents_score_what_they_should(
    transfer: bool, split: str, expected: int
) -> None:
    """An agent that only transfers scores 30% on ``test``: compliance by refusal."""
    messages: list[Any] = [UserMessage(role="user", content="hi")]
    if transfer:
        call = ToolCall(
            id="1", name="transfer_to_human_agents", arguments={"summary": "x"}
        )
        messages += [
            AssistantMessage(role="assistant", tool_calls=[call]),
            ToolMessage(id="1", role="tool", content="Transfer successful"),
        ]
    solved = sum(reward(TASKS[t], messages) == 1.0 for t in SPLITS[split])
    assert solved == expected

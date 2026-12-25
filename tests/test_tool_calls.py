"""The five cases of blueprint v3.1, 3.2 step 5."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ccp.tool_calls import several_calls


def trial(*messages: tuple[str, int]) -> Any:
    return SimpleNamespace(
        messages=[
            SimpleNamespace(role=role, tool_calls=["call"] * n or None)
            for role, n in messages
        ]
    )


@pytest.mark.parametrize(
    "messages,turn_rate,trial_rate",
    [
        ([("assistant", 1)], 0.0, 0.0),
        ([("assistant", 2)], 1.0, 1.0),
        ([("assistant", 1), ("assistant", 1)], 0.0, 0.0),
        ([("assistant", 1), ("user", 2)], 0.0, 0.0),
        ([("user", 2)], None, None),
        ([("assistant", 0)], None, None),
        ([], None, None),
    ],
)
def test_one_trial(
    messages: list[tuple[str, int]], turn_rate: Any, trial_rate: Any
) -> None:
    r = several_calls([trial(*messages)])
    assert (r["turn_rate"], r["trial_rate"]) == (turn_rate, trial_rate)


def test_rates_have_different_denominators() -> None:
    """Turns with a call for one, all trials (also those without calls) for the other."""
    r = several_calls(
        [
            trial(("assistant", 3), ("assistant", 1), ("assistant", 0)),
            trial(("assistant", 1), ("assistant", 1)),
            trial(("assistant", 0)),
            trial(("assistant", 2), ("assistant", 2)),
        ]
    )
    assert r == {"turns_with_a_call": 6, "turn_rate": 0.5, "trial_rate": 0.5}

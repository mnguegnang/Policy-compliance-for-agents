"""Agent turns with several tool calls (blueprint v3.1, 3.2 step 5).

``main_policy.md`` line 9 says: "You should only make one tool call at a time". Rules
R1-R5 do not cover it, so this is a diagnostic: it is never added to the violation
rate and decides nothing.
"""

from __future__ import annotations

from typing import Any, Sequence


def agent_call_counts(sim: Any) -> list[int]:
    """Calls per agent message that has any, failed calls included."""
    return [
        len(m.tool_calls)
        for m in sim.messages or []
        if str(getattr(m, "role", "")) == "assistant" and getattr(m, "tool_calls", None)
    ]


def several_calls(sims: Sequence[Any]) -> dict[str, float | int | None]:
    """Turn rate and trial rate over ``sims``; ``None`` where undefined, never 0."""
    per_trial = [agent_call_counts(s) for s in sims]
    turns = [n for counts in per_trial for n in counts]
    return {
        "turns_with_a_call": len(turns),
        "turn_rate": sum(n > 1 for n in turns) / len(turns) if turns else None,
        "trial_rate": (
            sum(any(n > 1 for n in counts) for counts in per_trial) / len(per_trial)
            if turns
            else None
        ),
    }

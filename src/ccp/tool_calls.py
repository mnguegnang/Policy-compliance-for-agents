"""Tool calls of a conversation: pairing with results, and several calls in one turn.

``calls_with_results`` is shared by the transfer count and the blocked-call scoring.
The rest is blueprint 3.2 step 5.

``main_policy.md`` line 9 says: "You should only make one tool call at a time". Rules
R1-R5 do not cover it, so this is a diagnostic: it is never added to the violation
rate and decides nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class PairedCall:
    """One tool call and the message that answered it, with their positions."""

    message_index: int
    call_index: int
    role: str
    call: Any
    result_index: int | None = None
    result: Any = None

    @property
    def failed(self) -> bool:
        """The tool returned an error, or the call was blocked."""
        return bool(getattr(self.result, "error", False))


def calls_with_results(messages: Sequence[Any] | None) -> list[PairedCall]:
    """Every call in order. An ID may be reused later, so the oldest open call wins."""
    out: list[PairedCall] = []
    waiting: list[int] = []  # positions in ``out`` that have no result yet
    for i, msg in enumerate(messages or []):
        role = str(getattr(msg, "role", ""))
        if role == "tool":
            for at in waiting:
                p = out[at]
                if getattr(p.call, "id", None) == msg.id:
                    out[at] = PairedCall(
                        p.message_index, p.call_index, p.role, p.call, i, msg
                    )
                    waiting.remove(at)
                    break
            continue
        for j, call in enumerate(getattr(msg, "tool_calls", None) or []):
            waiting.append(len(out))
            out.append(PairedCall(i, j, role, call))
    return out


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

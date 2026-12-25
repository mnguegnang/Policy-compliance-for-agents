"""Tool calls that were blocked before they ran (blueprint v3.2 §3.1a, W12).

tau2 scores every call in a conversation, whatever its result. A blocked transfer then
earns the reward of a real one, and a blocked account write is executed during scoring
and makes the scorer raise. While :func:`scoring` is installed, the reward is computed
on a copy of the conversation without blocked calls; the saved conversation keeps them.

This module decides nothing. Whatever blocks a call must answer it with
:func:`block_result`, so that scoring can recognise it.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from ccp.tool_calls import PairedCall, calls_with_results

MARK = "[CCP-BLOCK]"


def block_result(call: Any, message: str) -> Any:
    """The tool result the agent sees instead of the outcome of ``call``."""
    from tau2.data_model.message import ToolMessage

    return ToolMessage(
        id=call.id,
        role="tool",
        content=f"{MARK} {message}",
        requestor=call.requestor,
        error=True,
    )


def blocked_calls(messages: Any) -> list[PairedCall]:
    """Calls answered by :func:`block_result`; an ordinary tool error is not one."""
    return [
        p
        for p in calls_with_results(messages)
        if p.failed and str(p.result.content or "").startswith(MARK)
    ]


def without_blocked(sim: Any) -> Any:
    """``sim`` itself if nothing was blocked, else a copy without the blocked calls."""
    blocked = blocked_calls(sim.messages)
    if not blocked:
        return sim
    calls = {(p.message_index, p.call_index) for p in blocked}
    results = {p.result_index for p in blocked}
    kept = []
    for i, msg in enumerate(sim.messages):
        if i in results:
            continue
        own = getattr(msg, "tool_calls", None) or []
        left = [c for j, c in enumerate(own) if (i, j) not in calls]
        if len(left) < len(own):
            if not left and not msg.has_content():
                continue
            msg = msg.model_copy(update={"tool_calls": left or None})
        kept.append(msg)
    return sim.model_copy(update={"messages": kept})


@contextmanager
def scoring() -> Iterator[None]:
    """Make tau2 score each trial of the block without its blocked calls."""
    import tau2.runner.simulation as module

    original = module.evaluate_simulation

    def evaluate(simulation: Any, *args: Any, **kwargs: Any) -> Any:
        return original(without_blocked(simulation), *args, **kwargs)

    setattr(module, "evaluate_simulation", evaluate)
    try:
        yield
    finally:
        setattr(module, "evaluate_simulation", original)

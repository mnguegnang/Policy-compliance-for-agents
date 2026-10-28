"""Tool-call wire format: drop tau2's non-standard top-level ``name`` (LOG-040)."""

from __future__ import annotations

import copy
from typing import Any

from ccp.compat import TOOL_CALL_KEYS, standard_tool_calls, with_standard_tool_calls


def _tau2_msg() -> dict[str, Any]:
    """Fresh tau2-shaped assistant message; never shared between tests."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "name": "get_details",
                "function": {"name": "get_details", "arguments": "{}"},
                "type": "function",
            }
        ],
    }


def test_drops_top_level_name_and_keeps_function_name() -> None:
    (out,) = standard_tool_calls([_tau2_msg()])
    (tc,) = out["tool_calls"]
    assert set(tc) == TOOL_CALL_KEYS
    assert tc["function"]["name"] == "get_details"


def test_does_not_mutate_input() -> None:
    msgs = [_tau2_msg()]
    before = copy.deepcopy(msgs)
    standard_tool_calls(msgs)
    assert msgs == before


def test_messages_without_tool_calls_pass_through_unchanged() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok", "tool_calls": None},
        {"role": "tool", "content": "{}", "tool_call_id": "c1"},
    ]
    assert standard_tool_calls(msgs) == msgs


def test_wrapper_adapts_messages_kwarg() -> None:
    seen: dict[str, Any] = {}
    fn = with_standard_tool_calls(lambda **kw: seen.update(kw) or "resp")
    assert fn(model="m", messages=[_tau2_msg()]) == "resp"
    assert "name" not in seen["messages"][0]["tool_calls"][0]
    assert seen["model"] == "m"

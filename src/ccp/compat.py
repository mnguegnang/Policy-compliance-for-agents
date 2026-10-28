"""Provider wire-format adapters for messages tau2 builds.

tau2 (``tau2.utils.llm_utils.to_litellm_messages``, pinned commit a2c0247)
serialises each assistant tool call with a top-level ``name`` key in addition to
``function.name``. The OpenAI chat format defines a tool call as
``{id, type, function}`` only. OpenAI tolerates the extra key; Cerebras validates
strictly and rejects the request with HTTP 400 (Developer_Log LOG-040).

The adapter drops only that duplicate key, so the request means exactly what tau2
intended: ``function.name`` carries the same value.
"""

from __future__ import annotations

from typing import Any, Callable

#: Keys of an OpenAI chat-format tool call object.
TOOL_CALL_KEYS = frozenset({"id", "type", "function"})


def standard_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ``messages`` with every tool call reduced to ``TOOL_CALL_KEYS``.

    Never mutates the input: tau2 may reuse its message list across calls.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not calls:
            out.append(msg)
            continue
        cleaned = [
            (
                {k: v for k, v in tc.items() if k in TOOL_CALL_KEYS}
                if isinstance(tc, dict)
                else tc
            )
            for tc in calls
        ]
        out.append({**msg, "tool_calls": cleaned})
    return out


def with_standard_tool_calls(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a LiteLLM ``completion`` so its ``messages`` are standard-format."""

    def adapted(*args: Any, **kwargs: Any) -> Any:
        if "messages" in kwargs:
            kwargs["messages"] = standard_tool_calls(kwargs["messages"])
        return fn(*args, **kwargs)

    return adapted

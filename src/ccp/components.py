"""Which part of the system is making the current LLM call.

The agent and the customer simulator use the same model, so the model name alone
cannot say who spent the money. Each tau2 module that generates text gets its
binding wrapped for the duration of a run; the budget guard reads the label.

Independent of MLflow tracing: costs are split even when tracking is off.
"""

from __future__ import annotations

import importlib
import threading
from contextlib import ExitStack, contextmanager
from typing import Any, Callable, Iterator

#: component -> tau2 module holding its ``generate`` binding.
MODULES: dict[str, str] = {
    "agent": "tau2.agent.llm_agent",
    "user": "tau2.user.user_simulator",
    "evaluator": "tau2.evaluator.evaluator_nl_assertions",
}
UNATTRIBUTED = "unattributed"

_state = threading.local()


def current() -> str:
    """Component of the call running on this thread."""
    return str(getattr(_state, "component", UNATTRIBUTED))


@contextmanager
def component(name: str) -> Iterator[None]:
    """Label every LLM call made inside the block (guards and judges use this)."""
    previous = getattr(_state, "component", None)
    _state.component = name
    try:
        yield
    finally:
        if previous is None:
            del _state.component
        else:
            _state.component = previous


def _labelled(fn: Callable[..., Any], name: str) -> Callable[..., Any]:
    def generate(*args: Any, **kwargs: Any) -> Any:
        with component(name):
            return fn(*args, **kwargs)

    return generate


@contextmanager
def _patched(module_name: str, name: str) -> Iterator[None]:
    module = importlib.import_module(module_name)
    original = module.generate
    setattr(module, "generate", _labelled(original, name))
    try:
        yield
    finally:
        setattr(module, "generate", original)


@contextmanager
def installed() -> Iterator[None]:
    """Label tau2's agent, simulator and evaluator calls for the block."""
    with ExitStack() as stack:
        for name, module_name in MODULES.items():
            stack.enter_context(_patched(module_name, name))
        yield

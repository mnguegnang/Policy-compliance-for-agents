"""A scripted customer and agent behind the real tau2, for rehearsals without a model.

What happens in a trial depends on the task only, so a run can be repeated exactly.
Replies take a random few milliseconds, so parallel trials really interleave.
"""

from __future__ import annotations

import json
import random
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Callable

import pytest

#: Tokens per call. Different on purpose: a call booked on the wrong side shows.
AGENT_USAGE = {"prompt_tokens": 1_000, "completion_tokens": 10}
USER_USAGE = {"prompt_tokens": 300, "completion_tokens": 7}
CASES = ("transfer", "refuel", "talk")


def _calls(*wanted: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for name, args in wanted
        ],
    }


def is_agent(request: dict[str, Any]) -> bool:
    return "<policy>" in str(request["messages"][0].get("content"))


class Script:
    """Records every request; ``peak`` is the most calls that were open at once.

    ``meet``: the first calls wait (at most 10 s) until this many are open, so that an
    overlap does not depend on how busy the computer is.
    """

    def __init__(
        self,
        case_of: Callable[[dict[str, Any], int], str] | None = None,
        meet: int = 1,
    ):
        self._meet, self._met = meet, threading.Event()
        self.requests: list[dict[str, Any]] = []
        self.peak = 0
        self._open = 0
        self._lock = threading.Lock()
        self._case_of = case_of or (lambda request, n: CASES[n % 3])
        self._delay = random.Random(0)

    def __call__(self, **kw: Any) -> Any:
        import litellm

        with self._lock:
            self.requests.append(kw)
            self._open += 1
            self.peak = max(self.peak, self._open)
            if self.peak >= self._meet:
                self._met.set()
            wait = self._delay.random() * 0.006
        self._met.wait(10)
        time.sleep(wait)
        reply = self._agent(kw) if is_agent(kw) else self._customer(kw)
        with self._lock:
            self._open -= 1
        return litellm.ModelResponse(
            model=kw["model"],
            choices=[{"message": reply}],
            usage=AGENT_USAGE if is_agent(kw) else USER_USAGE,
        )

    def _customer(self, kw: dict[str, Any]) -> dict[str, Any]:
        """Look at the phone once, then name the case, then leave."""
        history = kw["messages"]
        if "Done." in str(history[1:]):
            return {"role": "assistant", "content": "Thanks! ###STOP###"}
        if not any(m["role"] == "tool" for m in history):
            return _calls(("check_status_bar", {}))
        case = self._case_of(kw, zlib.crc32(str(history[0]["content"]).encode()))
        return {"role": "assistant", "content": f"My case is {case}."}

    def _agent(self, kw: dict[str, Any]) -> dict[str, Any]:
        history = kw["messages"]
        text = str(history[1:])
        acted = any(m["role"] == "tool" for m in history)
        if "case is transfer" in text and not acted:
            return _calls(("transfer_to_human_agents", {"summary": "x"}))
        if "case is refuel" in text and not acted:
            line = {"customer_id": "C1001", "line_id": "L1002", "gb_amount": 3}
            return _calls(
                ("get_customer_by_id", {"customer_id": "C1001"}), ("refuel_data", line)
            )
        return {"role": "assistant", "content": "Done. Anything else?"}

    def install(self, monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> "Script":
        import litellm
        import tau2.runner.batch as batch
        import tau2.utils.utils as tau2_utils
        from tau2.utils import llm_utils

        monkeypatch.setattr(batch, "DATA_DIR", data_dir)
        monkeypatch.setattr(tau2_utils, "DATA_DIR", data_dir)
        monkeypatch.setattr(litellm, "completion", self)
        monkeypatch.setattr(llm_utils, "completion", self)
        return self

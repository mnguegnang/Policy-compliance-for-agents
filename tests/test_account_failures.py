"""A refused key or an empty balance is our fault, not the host's (M0b validity)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import pytest

import ccp.baseline as bl
import ccp.dry_run as dr
from ccp.backoff import ACCOUNT_NOTE
from ccp.budget import BudgetExceededError, BudgetGuard
from ccp.config import BudgetConfig, RetryConfig
from tests.test_baseline import sim

MODEL = "deepinfra/openai/gpt-oss-120b"


@pytest.fixture
def host() -> Iterator[dict[str, Any]]:
    """A local server that refuses every request with ``state["code"]``."""
    state: dict[str, Any] = {"code": 402, "requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - name fixed by http.server
            self.rfile.read(int(self.headers.get("content-length", 0)))
            state["requests"] += 1
            payload = b'{"error": {"message": "refused"}}'
            self.send_response(state["code"])
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}/v1"
    yield state
    server.shutdown()
    server.server_close()


def ask(host: dict[str, Any], guard: BudgetGuard) -> None:
    from tau2.data_model.message import UserMessage
    from tau2.utils import llm_utils

    with dr.guarded_tau2(guard, RetryConfig()):
        llm_utils.generate(
            model=MODEL,
            messages=[UserMessage(role="user", content="hi")],
            api_base=host["url"],
            api_key="not-a-key",
            num_retries=0,
        )


def _trial_that_raised(call: Callable[[], None]) -> Any:
    """The failed trial tau2 itself would save for this error."""
    from tau2.runner.progress import run_with_retry

    def run() -> Any:
        call()
        pytest.fail("the call did not raise")

    return run_with_retry(
        run, SimpleNamespace(id="t"), 0, 1, max_retries=0, console_display=False
    )


@pytest.mark.parametrize("code", [401, 402, 403])
def test_an_account_problem_halts_the_run(host: dict[str, Any], code: int) -> None:
    """Without the halt, one empty balance failed all 40 trials of every arm."""
    host["code"] = code
    guard = BudgetGuard(limits=BudgetConfig())
    assert not bl.host_failed(_trial_that_raised(lambda: ask(host, guard)))
    assert guard.breach is not None and str(code) in guard.breach
    with pytest.raises(BudgetExceededError):
        ask(host, guard)
    assert host["requests"] == 1


def test_a_rejected_request_is_still_a_failed_trial(host: dict[str, Any]) -> None:
    """400 says the host cannot serve this request: that is what validity measures."""
    host["code"] = 400
    guard = BudgetGuard(limits=BudgetConfig())
    assert bl.host_failed(_trial_that_raised(lambda: ask(host, guard)))
    assert guard.breach is None


def _failed(task: str, error_type: str, trace: str) -> Any:
    s = sim(task, 0, "infrastructure_error")
    s.info = {"error": "boom", "error_type": error_type, "error_traceback": trace}
    return s


def test_failures_name_the_side_that_failed(tmp_path: Path) -> None:
    """tau2 deletes a failed trial on resume, so this must be saved before."""
    path = tmp_path / "run" / "results.json"
    sims = [
        _failed("a", "ValueError", 'File "/x/tau2/user/user_simulator.py", line 1'),
        _failed("b", "ValueError", 'File "/x/tau2/agent/llm_agent.py", line 1'),
        _failed("c", "ValueError", "    user_msg.validate()"),
        _failed("d", "ValueError", "    agent_msg.validate()"),
        _failed("e", "ValueError", "elsewhere"),
        _failed("f", "APIError", f"user_simulator.py\n{ACCOUNT_NOTE}"),
    ]
    assert bl.record_failures(path, sims) == ["a#0", "b#0", "c#0", "d#0", "e#0"]
    assert bl.record_failures(path, []) == ["a#0", "b#0", "c#0", "d#0", "e#0"]
    details = bl.load_failure_details(path)
    assert [details[f"{t}#0"]["side"] for t in "abcde"] == [
        "user",
        "agent",
        "user",
        "agent",
        "unknown",
    ]
    assert details["a#0"]["error_type"] == "ValueError"


def test_the_first_failure_of_a_trial_is_the_one_kept(tmp_path: Path) -> None:
    path = tmp_path / "run" / "results.json"
    bl.record_failures(path, [_failed("a", "ValueError", "user_simulator.py")])
    again = [_failed("a", "KeyError", "llm_agent.py"), _failed("b", "KeyError", "")]
    bl.record_failures(path, again)
    detail = bl.load_failure_details(path)["a#0"]
    assert (detail["side"], detail["error_type"]) == ("user", "ValueError")
    assert json.loads((path.parent / bl.FAILURES_FILE).read_text()) == ["a#0", "b#0"]

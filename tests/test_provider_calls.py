"""What really leaves the process: pinned arguments, one retry layer, one ceiling."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import Any, Iterator

import litellm
import pytest

import ccp.backoff as backoff
import ccp.dry_run as dr
from ccp import provenance
from ccp.budget import BudgetExceededError, BudgetGuard, prompt_tokens_estimate
from ccp.config import BudgetConfig, Config, RetryConfig
from ccp.pricing import ModelPrice
from ccp.redaction import redact
from tests.conftest import make_response


class TestPinnedArguments:
    @pytest.fixture
    def cfg(self) -> Config:
        return Config.load()

    def test_pinned_args_survive_drop_params(self, cfg: Config) -> None:
        models = {*cfg.candidates.agents, str(cfg.candidates.user_simulator)}
        models |= {c[0] for n, c in cfg.router.chains.items() if n != "judge"}
        for model in models:
            sent = provenance.check_pinned_args(cfg, model)
            assert (sent["temperature"], sent["seed"]) == (0.0, 42), model
            assert sent["reasoning_effort"] == "medium", model

    def test_without_the_allow_list_deepinfra_loses_effort_and_seed(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The silent failure this check exists for. Blueprint §1.5 names only effort."""
        bare = {"temperature": 0.0, "reasoning_effort": "medium"}
        monkeypatch.setattr(type(cfg.generation), "tau2_llm_args", lambda s, m: bare)
        with pytest.raises(
            provenance.PinnedArgumentDropped, match="reasoning_effort.*seed"
        ):
            provenance.check_pinned_args(cfg, "deepinfra/openai/gpt-oss-120b")

    def test_the_check_leaves_litellm_as_it_was(self, cfg: Config) -> None:
        before = litellm.drop_params
        provenance.check_pinned_args(cfg, "groq/openai/gpt-oss-120b")
        assert litellm.drop_params is before


@pytest.fixture
def failing_host() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """A local server that answers every request with 429 and keeps the bodies."""
    bodies: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - name fixed by http.server
            size = int(self.headers.get("content-length", 0))
            bodies.append(json.loads(self.rfile.read(size)))
            payload = b'{"error": {"message": "slow down", "type": "rate_limit"}}'
            self.send_response(429)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", bodies
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    "model", ["groq/openai/gpt-oss-120b", "deepinfra/openai/gpt-oss-120b"]
)
def test_a_failing_provider_is_called_exactly_max_attempts_times(
    model: str,
    failing_host: tuple[str, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ER I11: 20 attempts instead of 5. Counted at the socket, through tau2."""
    from tau2.data_model.message import UserMessage
    from tau2.utils import llm_utils

    url, bodies = failing_host
    monkeypatch.setattr(backoff.time, "sleep", lambda s: None)
    cfg = Config.load()
    guard = BudgetGuard(limits=BudgetConfig())
    retry = RetryConfig(max_attempts=5, initial_backoff_s=0.001, jitter_s=0)
    with dr.guarded_tau2(guard, retry):
        with pytest.raises(litellm.RateLimitError):
            llm_utils.generate(
                model=model,
                messages=[UserMessage(role="user", content="hi")],
                api_base=url,
                api_key="not-a-key",
                seed=42,
                **cfg.generation.tau2_llm_args(model),
            )
    assert len(bodies) == 5
    # The request body itself, not LiteLLM's intention.
    assert bodies[0]["reasoning_effort"] == "medium" and bodies[0]["seed"] == 42
    assert not {"max_retries", "num_retries", "allowed_openai_params"} & set(bodies[0])
    # Provider keeps failing: the run is halted, not tried on every later call.
    assert guard.breach is not None and "after 5 attempts" in guard.breach
    assert guard.calls == 0
    assert "not-a-key" not in json.dumps(guard.sent_args)


class TestConcurrentCeiling:
    PRICE = {"m": ModelPrice(input=1.0, cached_input=1.0, output=1.0)}

    def _hammer(self, limits: BudgetConfig, output: int, threads: int = 8) -> tuple:
        """Many threads calling at once; returns the guard and calls made."""
        guard = BudgetGuard(limits=limits, prices=self.PRICE)
        made: list[int] = []

        def provider(**kw: Any) -> Any:
            made.append(1)
            time.sleep(0.002)  # keep calls overlapping
            return make_response(prompt_tokens=10, completion_tokens=output)

        call = guard.wrap(provider)

        def work() -> None:
            for _ in range(20):
                try:
                    call(model="m", messages=[{"role": "user", "content": "x" * 30}])
                except BudgetExceededError:
                    return

        pool = [threading.Thread(target=work) for _ in range(threads)]
        for t in pool:
            t.start()
        for t in pool:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in pool), "a waiting call never woke up"
        assert guard._running == 0 and guard._reserved_tokens == 0
        return guard, len(made)

    def test_call_ceiling(self) -> None:
        guard, made = self._hammer(BudgetConfig(max_llm_calls=7), 5)
        assert made == guard.calls == 7

    def test_token_ceiling(self) -> None:
        limits = BudgetConfig(
            max_tokens_total=1_000, max_llm_calls=1_000, reserve_output_tokens=50
        )
        guard, _ = self._hammer(limits, 50)
        assert guard.breach is not None
        assert 800 < guard.total_tokens <= 1_000  # never passed, and not far short

    def test_spend_ceiling(self) -> None:
        limits = BudgetConfig(
            max_spend_usd=0.001,
            max_llm_calls=1_000,
            max_tokens_total=10**9,
            reserve_output_tokens=50,
        )
        guard, _ = self._hammer(limits, 50)
        assert guard.breach is not None and "max_spend_usd" in guard.breach
        assert 0.0008 < guard.cost_usd <= 0.001 + 1e-12

    def test_a_failed_call_gives_its_reservation_back(self) -> None:
        limits = BudgetConfig(max_tokens_total=100, reserve_output_tokens=90)
        guard = BudgetGuard(limits=limits)

        def broken(**kw: Any) -> Any:
            raise ValueError("provider down")

        for _ in range(3):
            with pytest.raises(ValueError):
                guard.wrap(broken)(model="m")
        guard.wrap(lambda **kw: make_response(prompt_tokens=1))(model="m")
        assert guard.calls == 1

    def test_shipped_config_reserves_output(self) -> None:
        assert Config.load().budget.reserve_output_tokens > 0

    def test_prompt_estimate_is_high_for_the_real_policy(self) -> None:
        """Compared with a real tokenizer on the longest text the agent reads."""
        from ccp.subsets import TELECOM_DIR

        text = (TELECOM_DIR / "tech_support_manual.md").read_text(encoding="utf-8")
        messages = [{"role": "system", "content": text}]
        real = litellm.token_counter(model="gpt-4o", messages=messages)
        assert real < prompt_tokens_estimate({"messages": messages}) < 2 * real


def test_cached_tokens_reach_the_ledger(tmp_path: Any) -> None:
    path = tmp_path / "x.ledger.jsonl"
    guard = BudgetGuard(limits=BudgetConfig(), ledger_path=path)
    response = make_response(prompt_tokens=100)
    response.usage.prompt_tokens_details = {"cached_tokens": 40}
    guard.record(response, "m")
    assert json.loads(path.read_text())["cached_tokens"] == 40
    assert guard.by_component["unattributed"]["cached_tokens"] == 40


def test_deepinfra_key_is_redacted_and_exported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    from types import SimpleNamespace

    from pydantic import SecretStr

    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    value = "fake" + "DeepInfraValue"
    keys = SimpleNamespace(
        groq_api_key=None, cerebras_api_key=None, deepinfra_api_key=SecretStr(value)
    )
    monkeypatch.setenv("DEEPINFRA_API_KEY", "")
    dr.export_keys(keys)  # type: ignore[arg-type]
    assert os.environ["DEEPINFRA_API_KEY"] == value
    assert value not in redact(f"error near {value}")


@pytest.fixture
def silent_host() -> Iterator[tuple[str, list[int]]]:
    """A local server that accepts the request and never answers."""
    seen: list[int] = []
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - name fixed by http.server
            seen.append(1)
            done.wait(30)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", seen
    done.set()
    server.shutdown()


def _ask_silent(url: str, cfg: Config, guard: BudgetGuard, model: str) -> None:
    from tau2.data_model.message import UserMessage
    from tau2.utils import llm_utils

    with dr.guarded_tau2(guard, cfg.router.retry):
        llm_utils.generate(
            model=model,
            messages=[UserMessage(role="user", content="x" * 300)],
            api_base=url,
            api_key="not-a-key",
            **cfg.tau2_llm_args(model),
        )


class TestNoAnswer:
    """DEC-016. LiteLLM's own limit is 600 s; the ledger used to miss these calls."""

    MODEL = "deepinfra/openai/gpt-oss-120b"

    @pytest.fixture
    def cfg(self, monkeypatch: pytest.MonkeyPatch) -> Config:
        cfg = Config.load()
        cfg.router.request_timeout_s = 0.3
        monkeypatch.setattr(backoff.time, "sleep", lambda s: None)
        return cfg

    def test_shipped_limits(self) -> None:
        router = Config.load().router
        assert Config.load().tau2_llm_args(self.MODEL)["timeout"] == 120.0
        assert (router.retry.max_attempts, router.retry.max_timeouts) == (8, 3)

    def test_gives_up_after_three_and_charges_each(
        self, cfg: Config, silent_host: tuple[str, list[int]], tmp_path: Any
    ) -> None:
        url, seen = silent_host
        path = tmp_path / "x.ledger.jsonl"
        guard = BudgetGuard(
            limits=BudgetConfig(reserve_output_tokens=1_000),
            ledger_path=path,
            prices={self.MODEL: ModelPrice(input=1.0, cached_input=1.0, output=1.0)},
        )
        start = time.monotonic()
        with pytest.raises(litellm.Timeout):
            _ask_silent(url, cfg, guard, self.MODEL)
        assert time.monotonic() - start < 10
        assert len(seen) == 3
        assert guard.breach is not None and "after 3 attempts" in guard.breach
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        assert [x["timed_out"] for x in lines] == [True] * 3
        assert guard.timeouts == 3 and guard._running == 0
        assert all(x["completion_tokens"] == 1_000 for x in lines)
        assert guard.cost_usd == pytest.approx(guard.total_tokens / 1e6)
        assert guard.total_tokens > 3_000

    def test_a_passed_ceiling_stops_the_retries(
        self, cfg: Config, silent_host: tuple[str, list[int]]
    ) -> None:
        url, seen = silent_host
        limits = BudgetConfig(max_tokens_total=1_300, reserve_output_tokens=1_000)
        guard = BudgetGuard(limits=limits)
        guard.prompt_tokens = 150
        with pytest.raises(BudgetExceededError):
            _ask_silent(url, cfg, guard, self.MODEL)
        assert len(seen) == 2  # the second one passes 1,300; without the stop, 3

    def test_busy_replies_do_not_use_up_the_timeouts(self) -> None:
        errors: list[Exception] = [litellm.Timeout("t", "m", "p") for _ in range(2)]
        errors[1:1] = [litellm.RateLimitError("busy", "p", "m") for _ in range(4)]

        def flaky(**kw: Any) -> str:
            if errors:
                raise errors.pop(0)
            return "ok"

        retry = Config.load().router.retry
        assert (
            backoff.with_transient_retry(flaky, retry, sleep=lambda s: None)() == "ok"
        )

"""One trace per trial (MLflow blueprint Stage C). Offline: fake completion, SQLite store."""

from __future__ import annotations

import concurrent.futures as cf
import socket
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import litellm
import pytest

import ccp.tracing as tc
from ccp.budget import BudgetExceededError, BudgetGuard
from ccp.config import BudgetConfig, Config, RetryConfig
from ccp.dry_run import guarded_tau2
from ccp.pricing import ModelPrice

MODEL = "groq/openai/gpt-oss-120b"
KEY = "gsk_" + "A" * 28


@pytest.fixture(scope="session")
def mlflow_uri(tmp_path_factory: pytest.TempPathFactory) -> str:
    return f"sqlite:///{tmp_path_factory.mktemp('mlflow_tc')}/mlflow.db"


@pytest.fixture(autouse=True)
def run(
    mlflow_uri: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Any]:
    """Active MLflow run in a fresh experiment; sockets loopback-only (I6)."""
    import mlflow

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("network call attempted in a unit test")

    real_connect = socket.socket.connect

    def loopback_only(self: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1"):
            raise AssertionError(f"non-loopback socket connect: {address!r}")
        return real_connect(self, address)

    monkeypatch.setattr(litellm, "completion", boom)
    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(f"tc-{uuid.uuid4().hex[:8]}")
    with mlflow.start_run() as active:
        yield active
    mlflow.set_tracking_uri(None)


@pytest.fixture
def cfg() -> Config:
    return Config.load()


def ctx(cfg: Config, prices: Any = None) -> tc.TraceContext:
    return tc.TraceContext(
        rung="L0",
        save_to="ccp_test",
        task_set="S-24",
        strata={"t1": "le3"},
        prices=cfg.pricing if prices is None else prices,
    )


def response(prompt: int = 11, completion: int = 4, cached: int = 0) -> Any:
    usage = litellm.Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details={"cached_tokens": cached},
    )
    return litellm.ModelResponse(
        model=MODEL,
        choices=[{"message": {"role": "assistant", "content": "ok"}}],
        usage=usage,
    )


def install_fake(
    monkeypatch: pytest.MonkeyPatch, fn: Callable[..., Any]
) -> list[dict[str, Any]]:
    """Replace tau2's completion with ``fn``; record what the provider received."""
    from tau2.utils import llm_utils

    seen: list[dict[str, Any]] = []

    def fake(**kw: Any) -> Any:
        seen.append(kw)
        return fn(**kw)

    monkeypatch.setattr(llm_utils, "completion", fake)
    return seen


def user_msg(text: str = "hi") -> Any:
    from tau2.data_model.message import UserMessage

    return UserMessage(role="user", content=text)


def stub_run_unit(
    monkeypatch: pytest.MonkeyPatch,
    text: str = "hi",
    reason: str = "user_stop",
    reward: float = 1.0,
) -> None:
    """A trial that makes one agent call and one user-simulator call."""
    from tau2.runner import batch

    def run_unit(bctx: Any, task: Any, trial: int, seed: int, p: str = "") -> Any:
        import tau2.agent.llm_agent as agent
        import tau2.user.user_simulator as user

        agent.generate(model=MODEL, messages=[user_msg(text)])
        user.generate(model=MODEL, messages=[user_msg(text)])
        return SimpleNamespace(
            termination_reason=SimpleNamespace(value=reason),
            reward_info=SimpleNamespace(reward=reward),
            messages=[] if reason == "infrastructure_error" else [object()],
            duration=1.5,
        )

    monkeypatch.setattr(batch, "run_unit", run_unit)


def trial(trial_no: int = 0) -> Any:
    from tau2.runner import batch

    return batch.run_unit(None, SimpleNamespace(id="t1"), trial_no, 42)


def last_trace() -> Any:
    import mlflow

    trace_id = mlflow.get_last_active_trace_id()
    assert trace_id
    trace = mlflow.get_trace(trace_id)
    assert trace is not None, "trace not stored"
    return trace


def spans(trace: Any) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for s in trace.data.spans:
        out.setdefault(s.name, []).append(s)
    return out


class TestTransparency:
    def test_tracing_is_transparent(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """I2: same messages to the provider, same guard counters, on and off."""
        results = []
        for trace in (None, ctx(cfg)):
            seen = install_fake(monkeypatch, lambda **kw: response())
            stub_run_unit(monkeypatch)
            guard = BudgetGuard(limits=BudgetConfig(), prices=cfg.pricing)
            with guarded_tau2(guard, cfg.router.retry, trace):
                trial()
            snap = guard.snapshot()
            results.append(([s["messages"] for s in seen], snap))
        assert results[0] == results[1]
        assert results[0][1]["calls"] == 2


class TestSpanTree:
    def test_span_tree_per_trial(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, run: Any
    ) -> None:
        install_fake(monkeypatch, lambda **kw: response())
        stub_run_unit(monkeypatch)
        guard = BudgetGuard(limits=BudgetConfig(), prices=cfg.pricing)
        with guarded_tau2(guard, cfg.router.retry, ctx(cfg)):
            trial()
        t = last_trace()
        s = spans(t)
        assert set(s) == {
            "tau2.trial",
            "agent.generate",
            "user_simulator.generate",
            "llm.completion",
        }
        root = s["tau2.trial"][0]
        assert root.parent_id is None and root.span_type == "WORKFLOW"
        assert s["agent.generate"][0].parent_id == root.span_id
        assert s["user_simulator.generate"][0].span_type == "CHAIN"
        sides = sorted(sp.attributes["ccp.side"] for sp in s["llm.completion"])
        assert sides == ["agent", "user"]
        parents = {sp.parent_id for sp in s["llm.completion"]}
        assert parents == {
            s["agent.generate"][0].span_id,
            s["user_simulator.generate"][0].span_id,
        }
        tags = t.info.tags
        assert tags["ccp.task_id"] == "t1" and tags["ccp.stratum"] == "le3"
        assert (tags["ccp.trial"], tags["ccp.seed"]) == ("0", "42")
        assert tags["ccp.reward"] == "1.0" and tags["ccp.valid"] == "true"
        assert tags["ccp.termination_reason"] == "user_stop"
        assert t.info.client_request_id == "t1#0"

    def test_trace_links_to_run_from_worker_thread(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, run: Any
    ) -> None:
        from mlflow.tracing.constant import TraceMetadataKey

        install_fake(monkeypatch, lambda **kw: response())
        stub_run_unit(monkeypatch)
        guard = BudgetGuard(limits=BudgetConfig(), prices=cfg.pricing)
        with guarded_tau2(guard, cfg.router.retry, ctx(cfg)):
            with cf.ThreadPoolExecutor(1) as ex:
                ex.submit(trial).result()
        t = last_trace()
        assert t.info.trace_metadata[TraceMetadataKey.SOURCE_RUN] == run.info.run_id


class TestOutcomeTags:
    def test_invalid_trial_is_tagged_invalid(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install_fake(monkeypatch, lambda **kw: response())
        stub_run_unit(monkeypatch, reason="infrastructure_error", reward=0.0)
        guard = BudgetGuard(limits=BudgetConfig(), prices=cfg.pricing)
        with guarded_tau2(guard, cfg.router.retry, ctx(cfg)):
            trial()
        tags = last_trace().info.tags
        assert tags["ccp.valid"] == "false" and tags["ccp.reward"] == "0.0"

    def test_retries_are_counted_on_one_span(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One logical call, one 429 then success: 1 span, ccp.retries=1, 1 guard call."""
        attempts = {"n": 0}

        def flaky(**kw: Any) -> Any:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise litellm.RateLimitError(
                    message="429", llm_provider="groq", model=MODEL
                )
            return response()

        install_fake(monkeypatch, flaky)
        stub_run_unit(monkeypatch)
        fast = RetryConfig(
            max_attempts=3, initial_backoff_s=0.001, max_backoff_s=0.005, jitter_s=0.0
        )
        guard = BudgetGuard(limits=BudgetConfig(), prices=cfg.pricing)
        with guarded_tau2(guard, fast, ctx(cfg)):
            trial()
        llm = spans(last_trace())["llm.completion"]
        assert sorted(sp.attributes["ccp.retries"] for sp in llm) == [0, 1]
        assert guard.calls == 2


class TestCostAndErrors:
    def test_span_cost_matches_pinned_table(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mlflow.tracing.constant import SpanAttributeKey as K

        fixed = ModelPrice(input=0.15, cached_input=0.075, output=0.60)
        cfg.pricing = {model: fixed for model in cfg.pricing}  # live prices move
        install_fake(monkeypatch, lambda **kw: response(10_000, 100, 8_000))
        stub_run_unit(monkeypatch)
        guard = BudgetGuard(limits=BudgetConfig(), prices=cfg.pricing)
        with guarded_tau2(guard, cfg.router.retry, ctx(cfg)):
            trial()
        expected = (2_000 * 0.15 + 8_000 * 0.075 + 100 * 0.60) / 1e6
        llm = spans(last_trace())["llm.completion"]
        for sp in llm:
            assert sp.attributes[K.LLM_COST]["total_cost"] == pytest.approx(expected)
            assert sp.attributes[K.CHAT_USAGE]["cache_read_input_tokens"] == 8_000
            assert sp.attributes[K.MODEL_PROVIDER] == "groq"
        assert guard.cost_usd == pytest.approx(2 * expected)

    def test_unpriced_span_gets_no_server_cost(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DEV-012: stored, no LiteLLM price, tokens kept under ccp.token_usage."""
        from mlflow.tracing.constant import SpanAttributeKey as K

        install_fake(monkeypatch, lambda **kw: response(1_000, 10))
        stub_run_unit(monkeypatch)
        guard = BudgetGuard(limits=BudgetConfig())
        with guarded_tau2(guard, cfg.router.retry, ctx(cfg, prices={})):
            trial()
        for sp in spans(last_trace())["llm.completion"]:
            assert K.LLM_COST not in sp.attributes
            assert K.CHAT_USAGE not in sp.attributes
            assert sp.attributes["ccp.cost_missing"] is True
            assert sp.attributes["ccp.token_usage"]["input_tokens"] == 1_000

    def test_trace_redacts_key_in_exception(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """I4: the key appears nowhere in the stored trace, inputs included."""
        from mlflow.entities import SpanStatusCode

        def fail(**kw: Any) -> Any:
            raise litellm.AuthenticationError(
                message=f"bad key {KEY}", llm_provider="groq", model=MODEL
            )

        install_fake(monkeypatch, fail)
        stub_run_unit(monkeypatch, text=f"my key is {KEY}")
        guard = BudgetGuard(limits=BudgetConfig(), prices=cfg.pricing)
        with guarded_tau2(guard, None, ctx(cfg)):
            with pytest.raises(litellm.AuthenticationError) as info:
                trial()
        assert KEY in str(info.value)  # the caller still gets the original
        t = last_trace()
        dumped = t.to_json()
        assert KEY not in dumped and "[REDACTED]" in dumped
        s = spans(t)
        for name in ("tau2.trial", "agent.generate", "llm.completion"):
            assert s[name][0].status.status_code == SpanStatusCode.ERROR, name

    def test_trace_redacts_key_in_model_output(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        leaked = litellm.ModelResponse(
            model=MODEL,
            choices=[{"message": {"role": "assistant", "content": f"use {KEY}"}}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )
        install_fake(monkeypatch, lambda **kw: leaked)
        stub_run_unit(monkeypatch)
        guard = BudgetGuard(limits=BudgetConfig(), prices=cfg.pricing)
        with guarded_tau2(guard, cfg.router.retry, ctx(cfg)):
            trial()
        dumped = last_trace().to_json()
        assert KEY not in dumped and "use [REDACTED]" in dumped

    def test_refused_call_is_an_error_span(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mlflow.entities import SpanStatusCode

        install_fake(monkeypatch, lambda **kw: response())
        stub_run_unit(monkeypatch)
        guard = BudgetGuard(limits=BudgetConfig(max_llm_calls=1), prices=cfg.pricing)
        with guarded_tau2(guard, cfg.router.retry, ctx(cfg)):
            with pytest.raises(BudgetExceededError):
                trial()
        llm = spans(last_trace())["llm.completion"]
        assert [sp.status.status_code for sp in llm] == [
            SpanStatusCode.OK,
            SpanStatusCode.ERROR,
        ]
        assert "BudgetExceededError" in llm[1].status.description
        assert llm[1].attributes["ccp.guard_calls_after"] == 1

    def test_tracing_failure_never_fails_trial(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mlflow

        def broken(*a: Any, **k: Any) -> None:
            raise RuntimeError("tracing bug")

        monkeypatch.setattr(mlflow, "update_current_trace", broken)
        monkeypatch.setattr(tc, "usage_attributes", broken)
        install_fake(monkeypatch, lambda **kw: response())
        stub_run_unit(monkeypatch)
        guard = BudgetGuard(limits=BudgetConfig(), prices=cfg.pricing)
        with guarded_tau2(guard, cfg.router.retry, ctx(cfg)):
            sim = trial()
        assert sim.reward_info.reward == 1.0 and guard.calls == 2


class TestRestore:
    def _bindings(self) -> list[Any]:
        import tau2.agent.llm_agent as agent
        import tau2.evaluator.evaluator_nl_assertions as ev
        import tau2.user.user_simulator as user
        from tau2.runner import batch
        from tau2.utils import llm_utils

        return [
            batch.run_unit,
            agent.generate,
            user.generate,
            ev.generate,
            llm_utils.completion,
        ]

    def test_original_bindings_restored(self, cfg: Config) -> None:
        before = self._bindings()
        guard = BudgetGuard(limits=BudgetConfig())
        with guarded_tau2(guard, cfg.router.retry, ctx(cfg)):
            during = self._bindings()
        assert all(a is not b for a, b in zip(before, during))
        assert all(a is b for a, b in zip(before, self._bindings()))
        with pytest.raises(RuntimeError):
            with guarded_tau2(guard, cfg.router.retry, ctx(cfg)):
                raise RuntimeError("x")
        assert all(a is b for a, b in zip(before, self._bindings()))


def test_a_reseeded_run_does_not_replace_earlier_traces(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tau2 seeds ``random`` at each run start, so MLflow's default IDs repeat."""
    import random

    install_fake(monkeypatch, lambda **kw: response())
    stub_run_unit(monkeypatch)
    ids = []
    for _ in range(2):
        random.seed(42)
        with guarded_tau2(BudgetGuard(limits=BudgetConfig()), None, ctx(cfg)):
            trial()
        ids.append(last_trace().info.trace_id)
    assert ids[0] != ids[1]


def test_an_invalid_trial_gets_no_rule_tags() -> None:
    """Its dialogue is incomplete: "no rule broken" would be a guess."""
    from tests.test_baseline import sim

    assert tc.policy_tags(None, sim("a", 0, "infrastructure_error")) == {}

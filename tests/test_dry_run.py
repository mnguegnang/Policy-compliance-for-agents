"""Dry-run harness: plan-only by default, guard installed on tau2's real call site.

No network. The tau2 integration test calls tau2's own ``generate`` against a
fake ``completion`` to prove the guard sits on the path tau2 actually uses.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

import ccp.budget as budget_mod
import ccp.dry_run as dr
from ccp.budget import BudgetExceededError, BudgetGuard
from ccp.config import BudgetConfig, Config
from ccp.subsets import load_frozen


@pytest.fixture
def cfg() -> Config:
    return Config.load()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("network call attempted in a unit test")

    monkeypatch.setattr(litellm, "completion", boom)
    monkeypatch.setattr(budget_mod, "_cost_of", lambda r, m: 0.0)


def _msg(role: str, prompt: int, completion: int, cost: float = 0.0) -> Any:
    usage = {"prompt_tokens": prompt, "completion_tokens": completion}
    return SimpleNamespace(role=role, usage=usage, cost=cost)


class TestSideUsage:
    def test_splits_agent_and_user_and_ignores_tool_messages(self) -> None:
        sim = SimpleNamespace(
            messages=[
                _msg("assistant", 100, 10, 0.5),
                _msg("user", 40, 4),
                SimpleNamespace(role="tool", usage=None, cost=None),
                _msg("assistant", 120, 12),
            ]
        )
        sides = dr.side_usage([sim])
        assert (sides["agent"].calls, sides["agent"].total_tokens) == (2, 242)
        assert sides["agent"].cost_usd == 0.5
        assert (sides["user"].calls, sides["user"].total_tokens) == (1, 44)

    def test_message_without_usage_is_not_counted(self) -> None:
        sim = SimpleNamespace(messages=[SimpleNamespace(role="user", usage=None)])
        assert dr.side_usage([sim])["user"].calls == 0


class TestEstimate:
    def test_extrapolates_to_tasks_times_trials(self, cfg: Config) -> None:
        e = dr.estimate(1000.0, 0.01, cfg)
        n = cfg.dry_run.full_run_tasks * cfg.dry_run.full_run_trials
        assert e["full_run_trials"] == n
        assert e["full_run_tokens"] == 1000.0 * n
        assert e["full_run_cost_usd_list_price"] == pytest.approx(0.01 * n)

    def test_shrink_trigger_fires_strictly_above_threshold(self, cfg: Config) -> None:
        t = cfg.dry_run.shrink_trigger_tokens_per_trial
        assert dr.estimate(t, 0.0, cfg)["shrink_trigger_fired"] is False
        assert dr.estimate(t + 1, 0.0, cfg)["shrink_trigger_fired"] is True


class TestGuardInstall:
    def test_tau2_generate_goes_through_the_guard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tau2.data_model.message import UserMessage
        from tau2.utils import llm_utils

        fake = litellm.ModelResponse(
            model="fake/model",
            choices=[{"message": {"role": "assistant", "content": "ok"}}],
            usage={"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
        )
        monkeypatch.setattr(llm_utils, "completion", lambda **kw: fake)
        guard = BudgetGuard(limits=BudgetConfig(max_llm_calls=1))
        with dr.guarded_tau2(guard):
            llm_utils.generate(
                model="fake/model", messages=[UserMessage(role="user", content="hi")]
            )
            with pytest.raises(BudgetExceededError):
                llm_utils.generate(
                    model="fake/model",
                    messages=[UserMessage(role="user", content="hi")],
                )
        assert (guard.calls, guard.total_tokens) == (1, 15)

    def test_original_restored_even_on_error(self) -> None:
        from tau2.utils import llm_utils

        original = llm_utils.completion
        with pytest.raises(RuntimeError):
            with dr.guarded_tau2(BudgetGuard(limits=BudgetConfig())):
                assert llm_utils.completion is not original
                raise RuntimeError("x")
        assert llm_utils.completion is original


class TestMain:
    def test_plan_only_without_live_makes_no_call(
        self, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        monkeypatch.setattr(dr, "run_live", lambda *a: pytest.fail("ran live"))
        assert dr.main([]) == 0
        assert "Plan only" in capsys.readouterr().out

    def test_missing_credentials_exit_before_any_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dr, "run_live", lambda *a: pytest.fail("ran live"))
        monkeypatch.setattr(
            dr, "Secrets", lambda: SimpleNamespace(available_providers=lambda: set())
        )
        assert dr.main(["--live"]) == dr.EXIT_MISSING_CREDENTIALS

    def test_breach_writes_report_and_exits_non_zero(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        monkeypatch.setattr(dr, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            dr,
            "Secrets",
            lambda: SimpleNamespace(
                available_providers=lambda: {"deepinfra"},
                groq_api_key=None,
                cerebras_api_key=None,
                deepinfra_api_key=None,
            ),
        )

        def fake_run(cfg: Config, guard: BudgetGuard, *_: Any) -> list[Any]:
            assert guard.prices == cfg.pricing and guard.prices  # LOG-048
            guard.record(SimpleNamespace(usage=None), "m")
            guard.breach = "max_tokens_total reached"
            return []

        monkeypatch.setattr(dr, "run_live", fake_run)
        assert dr.main(["--live"]) == dr.EXIT_BUDGET_BREACH
        reports = list((tmp_path / "results").glob("dry_run_*.json"))
        assert len(reports) == 1
        assert json.loads(reports[0].read_text())["guard"]["breach"]

    def test_non_telecom_domain_drops_the_split(
        self, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        assert dr.main(["--domain", "mock"]) == 0
        out = capsys.readouterr().out
        plan = json.loads(out[: out.index("COST ESTIMATE")])["plan"]
        assert plan["domain"] == "mock" and plan["task_split_name"] is None


class TestExportKeys:
    def test_sets_missing_and_keeps_existing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic import SecretStr

        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.setenv("CEREBRAS_API_KEY", "already-set")
        secrets = SimpleNamespace(
            groq_api_key=SecretStr("fake-groq"), cerebras_api_key=SecretStr("other")
        )
        dr.export_keys(secrets)  # type: ignore[arg-type]
        import os

        assert os.environ["GROQ_API_KEY"] == "fake-groq"
        assert os.environ["CEREBRAS_API_KEY"] == "already-set"


class TestWireFormatThroughTau2:
    def test_tool_call_history_reaches_provider_without_top_level_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reproduces LOG-040: Cerebras 400 on messages.N.assistant.tool_calls.0.name."""
        from tau2.data_model.message import (
            AssistantMessage,
            ToolCall,
            ToolMessage,
            UserMessage,
        )
        from tau2.utils import llm_utils

        sent: dict[str, Any] = {}
        fake = litellm.ModelResponse(
            model="fake/model",
            choices=[{"message": {"role": "assistant", "content": "ok"}}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )
        monkeypatch.setattr(
            llm_utils, "completion", lambda **kw: sent.update(kw) or fake
        )
        history = [
            UserMessage(role="user", content="my data is off"),
            AssistantMessage(
                role="assistant",
                tool_calls=[ToolCall(id="c1", name="get_details", arguments={})],
            ),
            ToolMessage(id="c1", role="tool", content="{}"),
        ]
        with dr.guarded_tau2(BudgetGuard(limits=BudgetConfig())):
            llm_utils.generate(model="fake/model", messages=history)
        calls = [m for m in sent["messages"] if m.get("tool_calls")]
        assert calls, "history lost its tool call"
        assert all("name" not in tc for m in calls for tc in m["tool_calls"])
        assert calls[0]["tool_calls"][0]["function"]["name"] == "get_details"


class TestValidity:
    @staticmethod
    def _sim(reason: str, n_msgs: int) -> Any:
        return SimpleNamespace(
            task_id="t",
            termination_reason=SimpleNamespace(value=reason),
            messages=[_msg("user", 1, 1)] * n_msgs,
            reward_info=None,
            duration=0.0,
        )

    def test_infrastructure_error_is_not_a_measurement(self, cfg: Config) -> None:
        g = BudgetGuard(limits=BudgetConfig())
        r = dr.summarise([self._sim("infrastructure_error", 0)], g, cfg)
        assert r["valid_measurement"] is False and r["estimate"] is None

    def test_harness_failure_invalid_even_with_messages(self, cfg: Config) -> None:
        g = BudgetGuard(limits=BudgetConfig())
        r = dr.summarise([self._sim("unexpected_error", 4)], g, cfg)
        assert r["valid_measurement"] is False

    def test_empty_trajectory_invalid_even_with_normal_stop(self, cfg: Config) -> None:
        g = BudgetGuard(limits=BudgetConfig())
        r = dr.summarise([self._sim("agent_stop", 0)], g, cfg)
        assert r["valid_measurement"] is False

    def test_agent_error_is_a_real_outcome(self, cfg: Config) -> None:
        g = BudgetGuard(limits=BudgetConfig())
        r = dr.summarise([self._sim("agent_error", 3)], g, cfg)
        assert r["valid_measurement"] is True and r["estimate"] is not None

    def test_main_exits_4_on_harness_failure(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        monkeypatch.setattr(dr, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            dr,
            "Secrets",
            lambda: SimpleNamespace(
                available_providers=lambda: {"deepinfra"},
                groq_api_key=None,
                cerebras_api_key=None,
                deepinfra_api_key=None,
            ),
        )
        monkeypatch.setattr(
            dr, "run_live", lambda c, g, *_: [self._sim("infrastructure_error", 0)]
        )
        assert dr.main(["--live"]) == dr.EXIT_INVALID_MEASUREMENT


class TestRetryInsideGuard:
    def test_rate_limited_attempt_is_retried_and_counted_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx
        from tau2.data_model.message import UserMessage
        from tau2.utils import llm_utils

        import ccp.backoff as backoff_mod
        from ccp.config import RetryConfig

        fake = litellm.ModelResponse(
            model="fake/model",
            choices=[{"message": {"role": "assistant", "content": "ok"}}],
            usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        )
        attempts = {"n": 0}

        def flaky(**kw: Any) -> Any:
            attempts["n"] += 1
            if attempts["n"] == 1:
                resp = httpx.Response(
                    429,
                    headers={"retry-after": "1"},
                    request=httpx.Request("POST", "https://x"),
                )
                raise litellm.RateLimitError(
                    message="tpm", llm_provider="groq", model="m", response=resp
                )
            return fake

        monkeypatch.setattr(llm_utils, "completion", flaky)
        monkeypatch.setattr(backoff_mod.time, "sleep", lambda s: None)
        guard = BudgetGuard(limits=BudgetConfig())
        retry = RetryConfig(max_attempts=3, initial_backoff_s=0.01, jitter_s=0)
        with dr.guarded_tau2(guard, retry):
            llm_utils.generate(
                model="fake/model",
                messages=[UserMessage(role="user", content="hi")],
                num_retries=0,
            )
        assert attempts["n"] == 2
        assert (guard.calls, guard.total_tokens) == (1, 6)


class TestRunLive:
    def test_run_live_builds_valid_config_and_retries_429(
        self, monkeypatch: pytest.MonkeyPatch, cfg: Config
    ) -> None:
        """run_live wires router.retry into tau2's path; TextRunConfig validates."""
        import httpx
        import tau2.runner.batch as batch
        from tau2.utils import llm_utils

        import ccp.backoff as backoff_mod

        attempts = {"n": 0}
        fake = litellm.ModelResponse(
            model="fake/model",
            choices=[{"message": {"role": "assistant", "content": "ok"}}],
            usage={"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        )

        def flaky(**kw: Any) -> Any:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise litellm.RateLimitError(
                    message="tpm",
                    llm_provider="groq",
                    model="m",
                    response=httpx.Response(
                        429, request=httpx.Request("POST", "https://x")
                    ),
                )
            return fake

        seen: dict[str, Any] = {}

        def fake_run_domain(run_cfg: Any) -> Any:
            seen["cfg"] = run_cfg
            llm_utils.completion(model="fake/model", messages=[])
            return SimpleNamespace(simulations=[])

        monkeypatch.setattr(llm_utils, "completion", flaky)
        monkeypatch.setattr(batch, "run_domain", fake_run_domain)
        monkeypatch.setattr(backoff_mod.time, "sleep", lambda s: None)
        guard = BudgetGuard(limits=BudgetConfig())
        assert dr.run_live(cfg, guard, "ccp_test_run") == []
        assert attempts["n"] == 2 and guard.calls == 1
        assert seen["cfg"].max_retries == cfg.dry_run.max_retries
        assert seen["cfg"].llm_agent == cfg.router.chains[cfg.dry_run.agent_chain][0]
        assert seen["cfg"].llm_args_agent["reasoning_effort"] == (
            cfg.generation.reasoning_effort
        )
        assert seen["cfg"].llm_args_user == seen["cfg"].llm_args_agent
        ids = load_frozen("T-DEV")["task_ids"]
        assert seen["cfg"].task_ids == ids[:1] and seen["cfg"].num_tasks is None
        assert seen["cfg"].task_split_name == "train"  # never a test task (v3 2.5.3)


def test_unpriced_model_refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    cfg = Config.load()
    cfg.cost.prices_file = "configs/no_such_file.json"
    monkeypatch.setattr(dr.Config, "load", classmethod(lambda c, p=None: cfg))
    monkeypatch.setattr(dr, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(dr, "run_live", lambda *a: pytest.fail("ran live"))
    monkeypatch.setattr(
        dr,
        "Secrets",
        lambda: SimpleNamespace(
            available_providers=lambda: {"deepinfra"},
            groq_api_key=None,
            cerebras_api_key=None,
            deepinfra_api_key=None,
        ),
    )
    assert dr.main(["--live"]) == dr.EXIT_UNPRICED_MODEL

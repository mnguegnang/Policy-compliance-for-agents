"""L0 baseline runner: phases, resume accounting, pilot review stop. No network."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

import ccp.baseline as bl
from ccp import preflight
from ccp.budget import BudgetGuard
from ccp.config import BudgetConfig, Config
from ccp.prices import PriceCheck
from ccp.pricing import ModelPrice
from ccp.provenance import PinnedArgumentDropped
from ccp.subsets import load_frozen

IDS: list[str] = load_frozen("T-DEV")["task_ids"]
N = len(IDS)


@pytest.fixture
def cfg() -> Config:
    return Config.load()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("network call attempted in a unit test")

    monkeypatch.setattr(litellm, "completion", boom)


def sim(
    task_id: str,
    trial: int = 0,
    reason: str = "user_stop",
    tokens: int = 1000,
    reward: float = 1.0,
) -> Any:
    msgs = (
        [
            SimpleNamespace(
                role="assistant",
                usage={"prompt_tokens": tokens, "completion_tokens": 0},
                cost=0.0,
            )
        ]
        if reason not in bl.INVALID_TERMINATIONS
        else []
    )
    return SimpleNamespace(
        task_id=task_id,
        trial=trial,
        termination_reason=SimpleNamespace(value=reason),
        messages=msgs,
        reward_info=SimpleNamespace(reward=reward),
    )


class TestAccounting:
    def test_remaining_counts_only_valid_trials_below_k(self) -> None:
        sims = [sim(IDS[0], 0), sim(IDS[1], 0, "infrastructure_error"), sim(IDS[2], 3)]
        # k=1: one valid trial-0 run; the infra error and the trial-3 run do not count
        assert bl.remaining_trials(sims, 24, 1) == 23
        assert bl.remaining_trials(sims, 24, 5) == 24 * 5 - 2

    def test_trials_beyond_k_do_not_count_as_done(self) -> None:
        """Trial numbers start at 0: with k=1, trial 1 is an extra one."""
        sims = [sim(IDS[0], 0), sim(IDS[1], 1)]
        assert bl.remaining_trials(sims, 24, 1) == 23

    def test_a_trial_without_messages_is_not_valid(self) -> None:
        empty = sim(IDS[0])
        empty.messages = []
        assert bl.is_valid(sim(IDS[0])) and not bl.is_valid(empty)

    def test_remaining_never_negative(self) -> None:
        sims = [sim(IDS[0], t) for t in range(5)] * 10
        assert bl.remaining_trials(sims, 1, 5) == 0

    def test_pilot_mean_uses_valid_pilot_trials_only(self) -> None:
        sims = [
            sim(IDS[0], 0, tokens=100),
            sim(IDS[1], 0, tokens=300),
            sim(IDS[2], 1, tokens=10_000),  # not a pilot trial
            sim(IDS[3], 0, "infrastructure_error"),
        ]
        assert bl.pilot_mean_tokens(sims, 1) == 200
        assert bl.pilot_mean_tokens([], 1) is None

    def test_phase_budget_scales_with_remaining_and_margin(self, cfg: Config) -> None:
        b = bl.phase_budget(cfg, 10, 1000.0)
        m = cfg.baseline.budget_margin
        assert b.max_tokens_total == int(10 * 1000 * m)
        assert b.max_llm_calls == int(10 * cfg.baseline.reference_calls_per_trial * m)
        assert b.reserve_output_tokens == cfg.budget.reserve_output_tokens > 0

    def test_spend_ceiling_follows_price_tokens_and_margin(self, cfg: Config) -> None:
        """126,895 prompt and 3,560 output tokens at 1 and 10 USD per 1M = 0.162495."""
        price = ModelPrice(input=1.0, cached_input=1.0, output=10.0)
        cfg.pricing = {cfg.router.chains["agent"][0]: price}
        ref = cfg.baseline.reference_tokens_per_trial
        cfg.baseline.budget_margin = 2.0
        b = bl.phase_budget(cfg, 10, ref)
        assert b.max_spend_usd == pytest.approx(10 * 0.162495 * 2)
        assert bl.phase_budget(cfg, 10, 3 * ref).max_spend_usd == pytest.approx(
            3 * b.max_spend_usd
        )


class TestSummarise:
    def test_pass_k_only_when_every_task_has_k_trials(self) -> None:
        sims = [sim(i, 0) for i in IDS]
        assert bl.summarise(sims, IDS, 1)["pass^1"] == 1.0
        out = bl.summarise(sims, IDS, 5)
        assert out["pass^5"] is None and out["pass^k_note"]

    def test_pass_k_requires_all_k_successes(self) -> None:
        sims = [sim(i, t) for i in IDS for t in range(2)]
        sims[0] = sim(IDS[0], 0, reward=0.0)  # one failure on task 0
        assert bl.summarise(sims, IDS, 2)["pass^2"] == pytest.approx((N - 1) / N)

    def test_strata_partition_the_valid_trials(self) -> None:
        sims = [sim(i, 0) for i in IDS] + [sim(IDS[0], 0, "infrastructure_error")]
        out = bl.summarise(sims, IDS, 1)
        assert sum(s["n_trials"] for s in out["strata"].values()) == N
        assert out["n_invalid_trials"] == 1
        assert set(out["strata"]) == {"<=3", "4-6", "7-9", ">=10"}


class TestMain:
    def _disk(self, monkeypatch: pytest.MonkeyPatch, sims: list[Any]) -> None:
        monkeypatch.setattr(bl, "load_sims", lambda p: list(sims))
        monkeypatch.setattr(bl, "results_path", lambda c: Path("/nonexistent"))

    def test_plan_only_makes_no_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._disk(monkeypatch, [])
        monkeypatch.setattr(bl, "run_phase", lambda *a: pytest.fail("ran live"))
        assert bl.main(["--phase", "pilot"]) == bl.EXIT_COMPLETE

    def test_full_refuses_before_pilot(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._disk(monkeypatch, [sim(IDS[0], 0)])
        assert bl.main(["--phase", "full"]) == bl.EXIT_PILOT_INCOMPLETE

    def test_full_stops_for_review_when_pilot_is_expensive(
        self, monkeypatch: pytest.MonkeyPatch, cfg: Config
    ) -> None:
        ref = cfg.baseline.reference_tokens_per_trial
        ratio = cfg.baseline.pilot_review_ratio
        self._disk(monkeypatch, [sim(i, 0, tokens=int(ref * ratio) + 1) for i in IDS])
        assert bl.main(["--phase", "full"]) == bl.EXIT_PILOT_REVIEW
        assert bl.main(["--phase", "full", "--accept-cost"]) == bl.EXIT_COMPLETE

    def test_full_proceeds_at_exactly_the_review_limit(
        self, monkeypatch: pytest.MonkeyPatch, cfg: Config
    ) -> None:
        """Only a mean strictly above the limit stops the run."""
        limit = (
            cfg.baseline.reference_tokens_per_trial * cfg.baseline.pilot_review_ratio
        )
        lo, hi = int(limit), int(limit) + 1  # integer tokens averaging to the limit
        tokens = [lo, hi] * (N // 2) if limit != int(limit) else [int(limit)] * N
        sims = [sim(i, 0, tokens=t) for i, t in zip(IDS, tokens)]
        assert bl.pilot_mean_tokens(sims, 1) == pytest.approx(limit)
        self._disk(monkeypatch, sims)
        assert bl.main(["--phase", "full"]) == bl.EXIT_COMPLETE

    def _live(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, after: list[Any]
    ) -> list[str]:
        """Live path with tau2 replaced; returns the phases run_phase saw."""
        calls: list[str] = []
        state = {"sims": []}  # empty before the run, ``after`` once it has run

        def fake_run(
            cfg: Config, phase: str, guard: BudgetGuard, p: Any, *_: Any
        ) -> None:
            assert guard.prices == cfg.pricing and guard.prices  # LOG-048
            calls.append(phase)
            state["sims"] = after

        monkeypatch.setattr(bl, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bl, "load_sims", lambda p: list(state["sims"]))
        monkeypatch.setattr(bl, "results_path", lambda c: tmp_path / "none.json")
        monkeypatch.setattr(bl, "run_phase", fake_run)
        monkeypatch.setattr(
            bl,
            "Secrets",
            lambda: SimpleNamespace(
                available_providers=lambda: {"deepinfra"},
                groq_api_key=None,
                cerebras_api_key=None,
                deepinfra_api_key=None,
            ),
        )
        return calls

    def test_live_pilot_complete_exits_0_and_writes_report(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls = self._live(monkeypatch, tmp_path, [sim(i, 0) for i in IDS])
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_COMPLETE
        assert calls == ["pilot"]
        assert len(list((tmp_path / "results").glob("l0_pilot_*.json"))) == 1

    def test_live_failed_trials_ask_for_rerun(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        after = [sim(i, 0) for i in IDS[:-1]] + [
            sim(IDS[-1], 0, "infrastructure_error")
        ]
        self._live(monkeypatch, tmp_path, after)
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_TRIALS_TO_RETRY

    def test_live_unpriced_model_exits_before_running(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls = self._live(monkeypatch, tmp_path, [])
        cfg = Config.load()
        cfg.cost.prices_file = "configs/no_such_file.json"
        monkeypatch.setattr(bl.Config, "load", classmethod(lambda c, p=None: cfg))
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_UNPRICED_MODEL
        assert calls == []

    def test_live_missing_keys_exit_before_running(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls = self._live(monkeypatch, tmp_path, [])
        monkeypatch.setattr(
            bl, "Secrets", lambda: SimpleNamespace(available_providers=lambda: set())
        )
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_MISSING_CREDENTIALS
        assert calls == []


class TestRunPhase:
    def _run(
        self, monkeypatch: pytest.MonkeyPatch, cfg: Config, phase: str
    ) -> tuple[Any, dict[str, Any]]:
        import tau2.runner.batch as batch

        seen: dict[str, Any] = {}

        def guarded(guard: Any, retry: Any, trace: Any) -> Any:
            seen.update(guard=guard, retry=retry, trace=trace)
            return nullcontext()

        monkeypatch.setattr(batch, "run_domain", lambda c: seen.setdefault("c", c))
        monkeypatch.setattr(bl, "guarded_tau2", guarded)
        guard = BudgetGuard(limits=BudgetConfig())
        bl.run_phase(cfg, phase, guard, bl.plan(cfg, phase, []))
        assert seen["guard"] is guard
        return seen["c"], seen

    @pytest.mark.parametrize("phase,k", [("pilot", 1), ("full", 3)])
    def test_every_field_sent_to_tau2(
        self, monkeypatch: pytest.MonkeyPatch, cfg: Config, phase: str, k: int
    ) -> None:
        """ER I2: a wrong run setting would change L0 without any test failing.

        Compared with a whole TextRunConfig, so a field added later is covered too.
        """
        from tau2.data_model.simulation import TextRunConfig

        model = "deepinfra/openai/gpt-oss-120b"
        args = {
            # LiteLLM would drop these for DeepInfra without a word (blueprint 1.5).
            "allowed_openai_params": ["reasoning_effort", "seed", "max_retries"],
            "temperature": 0.0,
            "reasoning_effort": "medium",
            "num_retries": 0,
            "timeout": 120.0,
        }
        sent, seen = self._run(monkeypatch, cfg, phase)
        expected = TextRunConfig(
            domain="telecom",
            task_ids=IDS,
            task_split_name="train",
            num_trials=k,
            max_steps=200,
            max_retries=0,
            max_concurrency=1,
            seed=42,
            llm_agent=model,
            llm_args_agent=args,
            llm_user=model,
            llm_args_user=args,
            save_to="ccp_l0_tdev_k3",
            auto_resume=True,
        )
        assert sent.model_dump() == expected.model_dump()
        assert seen["retry"] == cfg.router.retry  # the retry layer is installed

    def test_run_config_follows_the_configuration(
        self, monkeypatch: pytest.MonkeyPatch, cfg: Config
    ) -> None:
        """Different values everywhere, so no field can be hard-coded."""
        cfg.router.chains["agent"] = ["deepinfra/other"]
        cfg.router.chains["user_simulator"] = ["groq/openai/gpt-oss-120b"]
        cfg.generation.temperature, cfg.generation.seed = 0.5, 7
        cfg.router.request_timeout_s = 9.0
        cfg.baseline.max_steps, cfg.baseline.max_concurrency = 33, 2
        cfg.baseline.task_set = "T-SCREEN"
        sent, _ = self._run(monkeypatch, cfg, "full")
        assert (sent.max_steps, sent.max_concurrency, sent.seed) == (33, 2, 7)
        assert sent.llm_agent == "deepinfra/other"
        assert sent.llm_user == "groq/openai/gpt-oss-120b"
        assert sent.task_ids == load_frozen("T-SCREEN")["task_ids"]
        assert sent.llm_args_agent["allowed_openai_params"] == [
            "reasoning_effort",
            "seed",
            "max_retries",
        ]
        assert "allowed_openai_params" not in sent.llm_args_user  # Groq side
        assert sent.llm_args_user["temperature"] == 0.5
        assert (sent.llm_args_agent["timeout"], sent.llm_args_user["timeout"]) == (9, 9)


class TestSafetyStops:
    @pytest.fixture
    def live(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg: Config
    ) -> dict[str, Any]:
        """The live path with tau2 replaced; ``ran`` holds what run_phase received."""
        ran: dict[str, Any] = {}
        monkeypatch.setattr(bl.Config, "load", classmethod(lambda c, p=None: cfg))
        monkeypatch.setattr(bl, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bl, "results_path", lambda c: tmp_path / "run/results.json")
        monkeypatch.setattr(
            bl, "run_phase", lambda c, ph, guard, p, tr: ran.update(guard=guard, p=p)
        )
        keys = SimpleNamespace(
            available_providers=lambda: {"deepinfra"},
            groq_api_key=None,
            cerebras_api_key=None,
            deepinfra_api_key=None,
        )
        monkeypatch.setattr(bl, "Secrets", lambda: keys)
        return ran

    def test_guard_gets_the_phase_budget_not_the_dry_run_budget(
        self, live: dict[str, Any], cfg: Config
    ) -> None:
        bl.main(["--phase", "pilot", "--live"])
        limits = live["guard"].limits
        ref = cfg.baseline.reference_calls_per_trial
        assert limits.max_llm_calls == int(N * ref * cfg.baseline.budget_margin)
        assert limits.max_llm_calls != cfg.budget.max_llm_calls

    def test_spend_ceiling_never_passes_what_is_left_of_the_project(
        self, live: dict[str, Any], cfg: Config, tmp_path: Path
    ) -> None:
        cfg.cost.project_max_usd = 0.25  # the phase alone would ask for about 0.36
        bl.main(["--phase", "pilot", "--live"])
        assert live["guard"].limits.max_spend_usd == pytest.approx(0.25)

    def test_expected_cost_above_the_project_budget_is_refused(
        self, live: dict[str, Any], cfg: Config
    ) -> None:
        cfg.cost.project_max_usd = 0.10  # expected: about 0.18
        code = bl.main(["--phase", "pilot", "--live"])
        assert code == preflight.EXIT_PROJECT_BUDGET and not live

    def test_price_rise_is_refused(
        self, live: dict[str, Any], monkeypatch: pytest.MonkeyPatch, cfg: Config
    ) -> None:
        def dearer(c: Config, models: Any, fetch: Any = None) -> PriceCheck:
            quotes = {m: c.price_book().quotes[m] for m in models}
            return PriceCheck(quotes=quotes, blocked=["model: up 127%"])

        monkeypatch.setattr(preflight, "resolve", dearer)
        assert bl.main(["--phase", "pilot", "--live"]) == preflight.EXIT_PRICE_RISE
        assert not live

    def test_dropped_pinned_argument_is_refused(
        self, live: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def lost(cfg: Config, model: str) -> None:
            raise PinnedArgumentDropped("reasoning_effort")

        monkeypatch.setattr(preflight, "check_pinned_args", lost)
        code = bl.main(["--phase", "pilot", "--live"])
        assert code == preflight.EXIT_PINNED_ARG_DROPPED and not live

    @pytest.mark.parametrize("name", ["S-40", "S-24"])
    def test_test_tasks_are_locked_before_the_freeze(
        self,
        live: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        cfg: Config,
        name: str,
    ) -> None:
        cfg.baseline.task_set, cfg.baseline.task_split_name = name, "test"
        monkeypatch.setattr(bl, "_git", lambda *a: None)
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_TEST_SET_LOCKED
        assert not live
        monkeypatch.setattr(bl, "_git", lambda *a: "")  # the tag is an ancestor
        assert bl.set_locked(cfg) is None

    def test_split_and_task_set_must_agree(self, cfg: Config) -> None:
        cfg.baseline.task_split_name = "test"
        assert "comes from train" in str(bl.set_locked(cfg))

    def test_changed_config_refuses_to_resume(
        self,
        live: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        cfg: Config,
        tmp_path: Path,
    ) -> None:
        bl.main(["--phase", "pilot", "--live"])
        (tmp_path / "run/results.json").write_text("{}")
        monkeypatch.setattr(bl, "load_sims", lambda path: [])
        live.clear()
        cfg.generation.reasoning_effort = "high"
        assert bl.main(["--phase", "pilot"]) == bl.EXIT_CONFIG_CHANGED
        assert not live

    def test_report_stands_alone_without_mlflow(
        self, live: dict[str, Any], tmp_path: Path
    ) -> None:
        """W3: every setting is in the JSON; ``top_p`` is not, it is never sent."""
        bl.main(["--phase", "pilot", "--live", "--no-tracking"])
        (path,) = (tmp_path / "results").glob("l0_pilot_*.json")
        report = json.loads(path.read_text())
        s = report["settings"]
        assert (s["temperature"], s["seed"], s["reasoning_effort"]) == (0, 42, "medium")
        assert s["hosts"] == {"agent": "deepinfra", "user": "deepinfra"}
        assert s["litellm_version"] == "1.82.6"
        assert len(s["tau2_commit"]) == len(s["git_sha"]) == 40
        assert s["git_dirty"] in ("true", "false")
        assert s["args_reaching_provider"]["agent"]["seed"] == 42
        assert "top_p" not in json.dumps(report)
        assert report["costs"]["estimated_usd"] > 0
        assert report["prices"]["quotes"] and len(report["fingerprint"]) == 64

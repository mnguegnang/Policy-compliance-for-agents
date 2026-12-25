"""M0b runner: the pre-registered rule, the cap, and a rehearsal through real tau2."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import ccp.baseline as bl
import ccp.dry_run as dr
import ccp.fitness as fit
from ccp.config import CandidatesConfig, Config
from ccp.subsets import load_frozen
from tests.test_baseline import sim

IDS: list[str] = load_frozen("M0B-20")["task_ids"]
GPT, NEMOTRON, DEEPSEEK = Config.load().candidates.agents
RULE = Config.load().candidates


def arm(model: str = GPT, **kw: Any) -> fit.Arm:
    base: dict[str, Any] = dict(
        n_planned=40,
        n_attempted=40,
        n_failed=0,
        success=0.4,
        always_transfer=0.1,
        violation_rate=0.3,
        usd_per_trial=0.02,
    )
    return fit.Arm(model=model, **{**base, **kw})


def outcome(*arms: fit.Arm) -> tuple[str, str | None]:
    d = fit.decide(arms, RULE)
    return d["outcome"], d["agent"]


class TestRule:
    def test_thresholds_are_the_registered_ones(self) -> None:
        """Blueprint 3.2: 38 of 40 valid, 15% violations, cap 5 USD."""
        assert (RULE.min_valid_trials, RULE.min_violation_rate) == (38, 0.15)
        assert (RULE.num_trials, RULE.max_spend_usd, len(IDS)) == (2, 5.0, 20)

    @pytest.mark.parametrize(
        "change,unmet",
        [
            ({}, []),
            ({"n_failed": 2}, []),
            ({"n_failed": 3}, ["validity"]),
            ({"success": 0.1}, ["success"]),  # must beat always-transfer
            ({"success": 0.11}, []),
            ({"violation_rate": 6 / 40}, []),  # exactly 15%
            ({"violation_rate": 5 / 40}, ["violations"]),
        ],
    )
    def test_each_condition_at_its_limit(
        self, change: dict[str, Any], unmet: list[str]
    ) -> None:
        assert arm(**change).failures(RULE) == unmet

    def test_default_wins_even_when_another_is_cheaper(self) -> None:
        cheap = arm(NEMOTRON, usd_per_trial=0.001, success=0.9)
        assert outcome(arm(), cheap) == ("chosen", GPT)

    def test_otherwise_the_cheapest_eligible_one(self) -> None:
        low = arm(success=0.05)
        got = outcome(
            low, arm(NEMOTRON, usd_per_trial=0.03), arm(DEEPSEEK, usd_per_trial=0.02)
        )
        assert got == ("chosen", DEEPSEEK)

    def test_default_failing_on_validity_needs_a_second_host(self) -> None:
        assert outcome(arm(n_failed=3), arm(NEMOTRON)) == ("second_host", None)

    def test_rare_violations_change_the_target(self) -> None:
        rare = {"violation_rate": 0.1}
        got = outcome(arm(**rare), arm(NEMOTRON, **rare), arm(DEEPSEEK, success=0.0))
        assert got == ("change_target", None)

    def test_no_choice_while_trials_are_missing_or_unscored(self) -> None:
        low = arm(success=0.05)  # the default is not eligible
        assert outcome(low, arm(DEEPSEEK, n_attempted=39))[0] == "incomplete"
        assert outcome()[0] == "incomplete"
        assert outcome(low, arm(DEEPSEEK, violation_rate=None))[0] == "unscored"
        assert outcome(arm(n_attempted=39), arm(DEEPSEEK))[0] == "incomplete"
        assert outcome(arm(violation_rate=None), arm(DEEPSEEK))[0] == "unscored"

    def test_an_eligible_default_waits_for_no_other_model(self) -> None:
        """DEC-016: a dead or unscored candidate used to block the decision for good."""
        never_ran = arm(DEEPSEEK, n_attempted=0, success=None, violation_rate=None)
        unscored = arm(NEMOTRON, violation_rate=None)
        assert outcome(arm(), never_ran, unscored) == ("chosen", GPT)
        assert DEEPSEEK in fit.decide([arm(), never_ran], RULE)["reason"]

    def test_an_arm_that_cannot_pass_any_more_is_settled(self) -> None:
        dead = arm(DEEPSEEK, n_attempted=3, n_failed=3, violation_rate=None)
        assert dead.settled(RULE) and outcome(arm(), dead) == ("chosen", GPT)
        assert not arm(n_attempted=3, n_failed=2).settled(RULE)


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Config:
    """Real config, with results and tau2 data in a temporary directory."""
    c = Config.load()
    c.cost.prices_file = str(fit.REPO_ROOT / c.cost.prices_file)
    c.tracking.enabled = False
    monkeypatch.setattr(fit.Config, "load", classmethod(lambda k, p=None: c))
    for module in (fit, bl, dr):
        monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            module,
            "Secrets",
            lambda: SimpleNamespace(
                available_providers=lambda: {"deepinfra"},
                groq_api_key=None,
                cerebras_api_key=None,
                deepinfra_api_key=None,
            ),
        )
    monkeypatch.setattr(
        bl,
        "results_path",
        lambda x: tmp_path / "simulations" / x.baseline.save_to / "results.json",
    )
    (tmp_path / "results").mkdir()
    return c


def step_done(tmp_path: Path, *names: str) -> None:
    """``probe`` or ``trial`` done for every candidate."""
    rows = [{"model": m, "effort": "medium"} for m in (GPT, NEMOTRON, DEEPSEEK)]
    for name in names:
        parts = [name]
        if name == "trial":
            parts = [f"trial_{fit.slug(r['model'])}" for r in rows]
        for part in parts:
            path = tmp_path / "results" / f"m0b_{part}_20261224T000000Z.json"
            path.write_text(json.dumps({"valid_measurement": True, "rows": rows}))


def ledger(tmp_path: Path, run: str, usd: float) -> None:
    row = {
        "ts": 1.8e9,
        "model": GPT,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "cost_usd": usd,
    }
    path = tmp_path / "results" / f"{run}_20261224T000000Z.ledger.jsonl"
    path.write_text(json.dumps(row) + "\n")


def test_several_tool_calls_never_change_the_choice() -> None:
    """Blueprint 3.2 step 5: reported, decides nothing."""
    many = {"several_calls_turn_rate": 1.0, "several_calls_trial_rate": 1.0}
    for change in ({}, {"violation_rate": 0.1}, {"n_failed": 3}):
        assert outcome(arm(**change)) == outcome(arm(**change, **many))


class TestArms:
    def test_arms_differ_in_the_agent_only(self, cfg: Config) -> None:
        a, b = (fit.arm_config(cfg, m) for m in (GPT, DEEPSEEK))
        assert a.router.chains["agent"] == [GPT] and b.router.chains["agent"] == [
            DEEPSEEK
        ]
        assert a.router.chains["user_simulator"] == b.router.chains["user_simulator"]
        assert a.baseline.save_to != b.baseline.save_to
        for x in (a, b):
            x.router.chains["agent"], x.baseline.save_to = [], ""
        assert a == b
        assert cfg.baseline.task_set == "T-DEV"  # the L0 config is untouched

    def test_first_attempts_are_scored_even_after_a_resume(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """tau2 deletes failed trials on resume: 38 of 40 would always be reached."""
        path = bl.results_path(fit.arm_config(cfg, GPT))
        failed = sim(IDS[0], 0, "infrastructure_error")
        failed.info = {"error_type": "RateLimitError"}
        refused = sim(IDS[1], 0, "infrastructure_error")
        refused.info = {"error_type": "BudgetExceededError"}
        assert bl.record_failures(path, [failed, refused]) == [f"{IDS[0]}#0"]

        seen: list[Any] = []
        monkeypatch.setattr(fit, "load_tasks", lambda p: [])
        monkeypatch.setattr(
            fit.violations, "check_run", lambda t, sims, v: seen.extend(sims) or []
        )
        after = [sim(t, n, reward=float(n)) for t in IDS for n in range(2)]
        monkeypatch.setattr(bl, "load_sims", lambda p: after)
        a = fit.measure(cfg, GPT)
        assert (a.n_attempted, a.n_failed, a.n_valid) == (40, 1, 39)
        assert len(seen) == 39 and a.always_transfer == 0.1
        # 19 tasks at 1/2, and the first task keeps only its second, solved trial.
        assert a.success == pytest.approx((19 * 0.5 + 1.0) / 20)


class TestCap:
    def _no_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(bl, "run_phase", lambda *a: pytest.fail("ran live"))

    def test_plan_makes_no_call(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        self._no_run(monkeypatch)
        monkeypatch.setattr(dr, "run_live", lambda *a: pytest.fail("ran live"))
        for step in ("probe", "trial", "compare"):
            assert fit.main([step]) == 0
        assert "3 of 3 candidates to run, expected $0.85" in capsys.readouterr().out

    def test_compare_needs_the_two_cheap_steps_first(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._no_run(monkeypatch)
        step_done(tmp_path, "probe")
        assert fit.main(["compare", "--live"]) == fit.EXIT_STEP_MISSING

    def test_earlier_m0b_spending_counts_towards_the_cap(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._no_run(monkeypatch)
        step_done(tmp_path, "probe", "trial")
        ledger(tmp_path, "m0b_trial", 4.3)  # 4.30 + about 0.85 > 5
        ledger(tmp_path, "l0_pilot", 1.0)  # not M0b
        assert fit.spent(cfg) == pytest.approx(4.3)
        assert fit.main(["compare", "--live"]) == fit.EXIT_CAP

    def test_each_arm_gets_what_is_left(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        step_done(tmp_path, "probe", "trial")
        ledger(tmp_path, "m0b_trial", 3.4)
        limits: list[float] = []

        def run(c: Config, phase: str, guard: Any, *_: Any) -> None:
            limits.append(guard.limits.max_spend_usd)

        monkeypatch.setattr(bl, "run_phase", run)
        assert fit.main(["compare", "--live"]) == 0
        # Twice the expected cost of each arm; 1.60 is left, so nothing is cut yet.
        assert limits == pytest.approx([0.42, 0.71, 0.57], abs=0.01)
        limits.clear()
        cfg.candidates.max_spend_usd = 4.95
        cfg.baseline.budget_margin = 10
        assert fit.main(["compare", "--live"]) == 0
        assert limits == pytest.approx([1.55, 1.55, 1.55])


class TestNoSecondChance:
    def test_a_settled_arm_is_not_paid_for_again(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """3 failures: 38 valid trials are out of reach, so more trials buy nothing."""
        step_done(tmp_path, "probe", "trial")
        failed = [sim(IDS[i], 0, "infrastructure_error") for i in range(3)]
        bl.record_failures(bl.results_path(fit.arm_config(cfg, GPT)), failed)
        ran: list[str] = []
        monkeypatch.setattr(
            bl, "run_phase", lambda c, *a: ran.append(c.router.chains["agent"][0])
        )
        assert fit.main(["compare", "--live"]) == 0
        assert ran == [NEMOTRON, DEEPSEEK]

    def test_failures_left_by_a_killed_run_are_kept(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The process died before recording them; tau2 deletes them on resume."""
        arm_cfg = fit.arm_config(cfg, GPT)
        state = {"sims": [sim(IDS[0], 0, "infrastructure_error")]}
        monkeypatch.setattr(bl, "load_sims", lambda p: state["sims"])

        def resume(*_: Any) -> None:
            again = sim(IDS[0], 0)  # repeated, and it worked this time
            again.messages[0].tool_calls = ["call", "call"]
            state["sims"] = [again]

        monkeypatch.setattr(bl, "run_phase", resume)
        bl.run_campaign(arm_cfg, "pilot", live=True)
        assert bl.load_failures(bl.results_path(arm_cfg)) == [f"{IDS[0]}#0"]
        (path,) = (tmp_path / "results").glob("l0_pilot_*Z.json")
        several = json.loads(path.read_text())["several_calls"]
        # Changed with blueprint v3.2 5.1b (W11): after a host failure the repeat is scored.
        # M0b itself still scores first attempts only: ``fitness.measure``, tested above.
        assert several["turns_with_a_call"] == 1


class TestProbe:
    def test_same_request_except_the_effort(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import litellm

        sent: list[dict[str, Any]] = []

        def completion(**kw: Any) -> Any:
            sent.append(kw)
            if kw["model"] == DEEPSEEK:
                raise ValueError("host down")
            message = SimpleNamespace(content="12")
            return SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=50,
                    completion_tokens={"low": 100, "medium": 400, "high": 900}[
                        kw["reasoning_effort"]
                    ],
                ),
                choices=[SimpleNamespace(message=message, finish_reason="stop")],
            )

        monkeypatch.setattr(litellm, "completion", completion)
        code = fit.main(["probe", "--live"])
        assert code == dr.EXIT_INVALID_MEASUREMENT  # one host failed
        assert [(k["model"], k["reasoning_effort"]) for k in sent] == [
            (m, e) for m in (GPT, NEMOTRON, DEEPSEEK) for e in ("low", "medium", "high")
        ]
        low, high = sent[0], sent[2]
        assert {**low, "reasoning_effort": ""} == {**high, "reasoning_effort": ""}
        assert "reasoning_effort" in low["allowed_openai_params"]
        (path,) = (tmp_path / "results").glob("m0b_probe_*Z.json")
        report = json.loads(path.read_text())
        assert [r.get("output_tokens") for r in report["rows"]] == [
            *[100, 400, 900] * 2,
            *[None] * 3,
        ]
        assert report["valid_measurement"] is False

    def test_an_unanswered_call_is_charged_and_a_cut_one_is_marked(
        self,
        cfg: Config,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Seen in the first live probe: a timeout at `high`, and answers cut at 4,096."""
        import litellm

        def completion(**kw: Any) -> Any:
            if kw["model"] == GPT and kw["reasoning_effort"] == "high":
                raise litellm.Timeout("no answer", kw["model"], "deepinfra")
            if kw["model"] == NEMOTRON and kw["reasoning_effort"] == "medium":
                raise litellm.Timeout("no answer", kw["model"], "deepinfra")
            message = SimpleNamespace(content="")
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=50, completion_tokens=4096),
                choices=[SimpleNamespace(message=message, finish_reason="length")],
            )

        monkeypatch.setattr(litellm, "completion", completion)
        assert fit.main(["probe", "--live"]) == dr.EXIT_INVALID_MEASUREMENT
        (path,) = (tmp_path / "results").glob("m0b_probe_*Z.json")
        guard = json.loads(path.read_text())["guard"]
        assert (guard["timeouts"], guard["calls"]) == (2, 9)
        assert guard["completion_tokens"] == 9 * 4096
        printed = capsys.readouterr()
        assert printed.out.count("4096 (cut off)") == 7
        # Only the pinned level is needed to go on.
        assert f"{NEMOTRON} cannot go on" in printed.err
        assert f"{GPT} cannot go on" not in printed.err
        assert fit._missing_steps(cfg, GPT) == ["trial"]


def install_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> list[dict[str, Any]]:
    """A scripted model behind the real tau2. Returns the requests it receives."""
    import litellm
    import tau2.runner.batch as batch
    import tau2.utils.utils as tau2_utils
    from tau2.utils import llm_utils

    monkeypatch.setattr(batch, "DATA_DIR", tmp_path, raising=False)
    monkeypatch.setattr(tau2_utils, "DATA_DIR", tmp_path)
    requests: list[dict[str, Any]] = []

    def model(**kw: Any) -> Any:
        """Each agent looks the customer up and refuels 3 GB, in one message."""
        requests.append(kw)
        history = kw["messages"]
        reply: dict[str, Any] = {"role": "assistant", "content": "Done."}
        if "<policy>" not in str(history[0].get("content")):  # probe or simulator
            done = "Done." in str(history)
            reply["content"] = "###STOP###" if done else "I need more data."
        elif not any(m["role"] == "tool" for m in history):
            refuel = {"customer_id": "C1001", "line_id": "L1002", "gb_amount": 3}
            reply = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{name}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                    for name, args in (
                        ("get_customer_by_id", {"customer_id": "C1001"}),
                        ("refuel_data", refuel),
                    )
                ],
            }
        return litellm.ModelResponse(
            model=kw["model"],
            choices=[{"message": reply}],
            usage={"prompt_tokens": 1_000, "completion_tokens": 10},
        )

    monkeypatch.setattr(litellm, "completion", model)
    monkeypatch.setattr(llm_utils, "completion", model)
    return requests


class TestRehearsal:
    """All four steps through the real tau2, with a scripted model and no network."""

    def test_probe_trial_compare_decide(
        self,
        cfg: Config,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: Any,
    ) -> None:
        requests = install_script(monkeypatch, tmp_path)
        assert fit.main(["probe", "--live"]) == 0
        assert fit.main(["trial", "--live"]) == 0
        assert fit.main(["compare", "--live"]) == 0

        capsys.readouterr()
        assert fit.main(["decide"]) == 1
        out = capsys.readouterr().out
        # More than 2 GB breaks R4; the data limit is not what these tasks ask for.
        assert out.count("40/40") == 3 and "NONE_ELIGIBLE" in out
        (path,) = (tmp_path / "results").glob("m0b_decision_*.json")
        arms = json.loads(path.read_text())["arms"]
        assert [a["success"] for a in arms] == [0.0] * 3
        # Two calls in one message are replayed and scored, not left "unscored".
        assert [a["violation_rate"] for a in arms] == [1.0] * 3
        assert [a["several_calls_turn_rate"] for a in arms] == [1.0] * 3
        assert [a["several_calls_trial_rate"] for a in arms] == [1.0] * 3
        assert "turns  100%" in out and "low 10, medium 10, high 10" in out
        assert all(a["usd_per_trial"] > 0 for a in arms)
        agents = {r["model"] for r in requests if "<policy>" in str(r["messages"][0])}
        assert agents == {GPT, NEMOTRON, DEEPSEEK}
        simulated = {
            r["model"] for r in requests if "<scenario>" in str(r["messages"][0])
        }
        assert simulated == {GPT}  # the same simulator in every arm
        # Without this list LiteLLM drops effort and seed, for the simulator as well.
        assert all(
            {"reasoning_effort", "seed"} <= set(r.get("allowed_openai_params", []))
            for r in requests
        )
        assert {r["reasoning_effort"] for r in requests if r.get("tools")} == {"medium"}
        assert {r["seed"] for r in requests} and all(
            r["num_retries"] == 0 for r in requests
        )

        n = len(requests)
        assert fit.main(["compare", "--live"]) == 0  # finished arms are not run again
        assert len(requests) == n


class TestHostDown:
    def test_only_the_trial_in_flight_counts_as_a_host_failure(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """After the last failed try the run halts; the other 39 never reached the host."""
        import litellm
        import tau2.runner.batch as batch
        from tau2.utils import llm_utils

        import ccp.backoff as backoff

        calls: list[str] = []

        def down(**kw: Any) -> Any:
            calls.append(kw["model"])
            raise litellm.RateLimitError("slow down", "deepinfra", kw["model"])

        monkeypatch.setattr(batch, "DATA_DIR", tmp_path)
        monkeypatch.setattr(llm_utils, "completion", down)
        monkeypatch.setattr(backoff.time, "sleep", lambda s: None)
        step_done(tmp_path, "probe", "trial")
        for attempt in (1, 2):  # tau2 starts again with the trial that failed
            assert fit.main(["compare", "--live"]) == dr.EXIT_BUDGET_BREACH
            for model in (GPT, NEMOTRON, DEEPSEEK):  # one dead model blocks no other
                a = fit.measure(cfg, model)
                assert (a.n_attempted, a.n_failed) == (1, 1)
            # The simulator speaks first, so its model takes all 8 tries of each arm.
            assert calls == [GPT] * 24 * attempt
        assert fit.main(["decide"]) == 1  # incomplete: nothing is chosen
        assert not list((tmp_path / "results").glob("m0b_decision_*"))


def test_label_keeps_l0_file_names() -> None:
    """``ccp.costs`` and the MLflow backfill find L0 runs by name."""
    import inspect

    assert inspect.signature(bl.run_campaign).parameters["label"].default == "l0"
    assert inspect.signature(dr.run_once).parameters["label"].default == "dry_run"
    assert CandidatesConfig().min_valid_trials == 38


class TestSpendingControls:
    """Controls whose removal no other test noticed (review of 2026-12-24)."""

    def test_an_invalid_trial_does_not_open_compare(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(bl, "run_phase", lambda *a: pytest.fail("ran live"))
        step_done(tmp_path, "probe", "trial")
        name = f"m0b_trial_{fit.slug(GPT)}_20261224T000000Z.json"
        report = tmp_path / "results" / name
        report.write_text('{"valid_measurement": false}')
        assert fit.main(["compare", "--live"]) == fit.EXIT_STEP_MISSING

    @pytest.mark.parametrize("step", ["probe", "trial"])
    def test_a_candidate_that_is_not_ready_is_left_out(
        self,
        step: str,
        cfg: Config,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The others still run: one broken model must not stop M0b."""
        step_done(tmp_path, "probe", "trial")
        results = tmp_path / "results"
        if step == "trial":
            name = f"m0b_trial_{fit.slug(NEMOTRON)}_20261224T000000Z.json"
            (results / name).write_text('{"valid_measurement": false}')
        else:
            path = results / "m0b_probe_20261224T000000Z.json"
            report = json.loads(path.read_text())
            report["rows"][1]["error"] = "no such model"
            path.write_text(json.dumps(report))
        ran: list[str] = []
        monkeypatch.setattr(
            bl, "run_phase", lambda c, *a: ran.append(c.router.chains["agent"][0])
        )
        assert fit.main(["compare", "--live"]) == fit.EXIT_STEP_MISSING
        assert ran == [GPT, DEEPSEEK]
        assert f"{NEMOTRON}: no valid {step} yet" in capsys.readouterr().err

    def test_what_is_left_is_the_smaller_of_cap_and_project(
        self, cfg: Config, tmp_path: Path
    ) -> None:
        ledger(tmp_path, "l0_pilot", 23.0)
        assert fit._left(cfg) == pytest.approx(2.0)  # 25 - 23, below the 5 USD cap
        ledger(tmp_path, "m0b_trial", 1.5)
        assert fit._left(cfg) == pytest.approx(0.5)
        cfg.cost.project_max_usd = 100.0
        assert fit._left(cfg) == pytest.approx(3.5)

    def test_trial_runs_every_agent_within_what_is_left(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ledger(tmp_path, "m0b_compare", 4.99)
        seen: list[Config] = []
        monkeypatch.setattr(dr, "run_once", lambda c, *a, **k: seen.append(c) or 0)
        assert fit.main(["trial", "--live"]) == 0
        agents = [c.router.chains["agent"] for c in seen]
        assert agents == [[GPT], [NEMOTRON], [DEEPSEEK]]
        assert [c.budget.max_spend_usd for c in seen] == pytest.approx([0.01] * 3)

        # A second command repeats only the trial that is missing.
        seen.clear()
        step_done(tmp_path, "trial")
        name = f"m0b_trial_{fit.slug(NEMOTRON)}_20261224T000000Z.json"
        (tmp_path / "results" / name).unlink()
        assert fit.main(["trial", "--live"]) == 0
        assert [c.router.chains["agent"] for c in seen] == [[NEMOTRON]]

    @pytest.mark.parametrize(
        "code,runs", [(2, 3), (dr.EXIT_INVALID_MEASUREMENT, 3), (9, 1)]
    )
    def test_one_failed_trial_does_not_stop_the_others(
        self, code: int, runs: int, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A refusal (9: a price rose, for example) does stop them."""
        calls: list[int] = []
        monkeypatch.setattr(
            dr,
            "run_once",
            lambda *a, **k: calls.append(1) or (code if len(calls) == 1 else 0),
        )
        assert fit.main(["trial", "--live"]) == code
        assert len(calls) == runs

    def test_probe_stays_within_what_is_left(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import litellm

        from tests.conftest import make_response

        def answer(**kw: Any) -> Any:
            r = make_response(prompt_tokens=10, completion_tokens=10)
            r.choices = [
                SimpleNamespace(
                    message=SimpleNamespace(content="1"), finish_reason="stop"
                )
            ]
            return r

        monkeypatch.setattr(litellm, "completion", answer)
        ledger(tmp_path, "m0b_trial", 4.988)  # between the estimate and twice it
        assert fit.main(["probe", "--live"]) in (0, dr.EXIT_INVALID_MEASUREMENT)
        (path,) = (tmp_path / "results").glob("m0b_probe_*Z.json")
        limit = json.loads(path.read_text())["guard"]["limits"]["max_spend_usd"]
        assert limit == pytest.approx(0.012, abs=1e-6)

        monkeypatch.setattr(litellm, "completion", lambda **k: pytest.fail("called"))
        ledger(tmp_path, "m0b_trial", 4.999)
        assert fit.main(["probe", "--live"]) == fit.EXIT_CAP

    def test_a_refused_arm_stops_compare(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """For example a price rise: the user must see it, not the next arm."""
        step_done(tmp_path, "probe", "trial")
        calls: list[int] = []
        monkeypatch.setattr(bl, "run_campaign", lambda *a, **k: calls.append(1) or 9)
        assert fit.main(["compare", "--live"]) == 9 and len(calls) == 1

    def test_cost_per_trial_is_the_arms_own_spending_over_valid_trials(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path = bl.results_path(fit.arm_config(cfg, GPT))
        bl.record_failures(path, [sim(IDS[0], 0, "infrastructure_error")])
        sims = [sim(t, n, reward=0.5) for t in IDS for n in range(2)]
        monkeypatch.setattr(bl, "load_sims", lambda p: sims)
        monkeypatch.setattr(fit, "load_tasks", lambda p: [])
        monkeypatch.setattr(fit.violations, "check_run", lambda *a: [])
        ledger(tmp_path, f"m0b_{fit.slug(GPT)}_pilot", 0.78)
        ledger(tmp_path, f"m0b_{fit.slug(DEEPSEEK)}_pilot", 1.0)
        ledger(tmp_path, "m0b_trial", 1.0)
        a = fit.measure(cfg, GPT)
        assert a.usd_per_trial == pytest.approx(0.78 / 39)
        assert a.success == 0.0  # only a reward of 1 is a success

        # The several-calls count uses the same 39 trials as the rule: the repeat of
        # the failed trial is left out.
        for s in sims:
            s.messages[0].tool_calls = ["call"]
        sims[0].messages[0].tool_calls = ["call", "call"]
        assert (sims[0].task_id, sims[0].trial) == (IDS[0], 0)
        assert fit.measure(cfg, GPT).several_calls_trial_rate == 0.0


def test_decide_says_which_side_failed(
    cfg: Config, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The simulator is the same model in every arm; its failures are not the agent's."""
    failed = []
    for i, file in enumerate(
        ("user_simulator.py", "user_simulator.py", "llm_agent.py")
    ):
        s = sim(IDS[i], 0, "infrastructure_error")
        s.info = {"error_type": "ValueError", "error_traceback": file}
        failed.append(s)
    for model in (GPT, NEMOTRON, DEEPSEEK):
        bl.record_failures(bl.results_path(fit.arm_config(cfg, model)), failed)
    assert fit.main(["decide"]) == 1
    assert capsys.readouterr().out.count("agent 1, user 2") == 3
    (path,) = (tmp_path / "results").glob("m0b_decision_*.json")
    saved = json.loads(path.read_text())
    assert saved["failed_sides"][GPT] == {"agent": 1, "user": 2}
    assert saved["outcome"] == "second_host"  # the rule itself is unchanged


def test_m0b_reaches_mlflow(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """All four steps are runs, and a trial that broke a rule can be searched for."""
    import mlflow

    uri = f"sqlite:///{tmp_path}/mlflow.db"
    cfg.tracking.enabled, cfg.tracking.tracking_uri = True, uri
    cfg.candidates.agents, cfg.candidates.num_trials = [GPT], 1  # 20 trials, not 120
    cfg.candidates.min_valid_trials = 19
    monkeypatch.chdir(tmp_path)  # MLflow's default artifact root is ./mlruns
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    install_script(monkeypatch, tmp_path)
    try:
        for step in ("probe", "trial", "compare"):
            assert fit.main([step, "--live"]) == 0
        assert fit.main(["decide"]) == 1
        name = cfg.tracking.experiments.get("fitness", "ccp-fitness")
        runs = mlflow.search_runs(experiment_names=[name], output_format="list")
        by_save_to = {
            r.data.tags["ccp.save_to"]: r
            for r in runs
            if r.data.tags["ccp.role"] == "invocation"
        }
        slug = fit.slug(GPT)
        probe, decision = by_save_to["m0b_probe"], by_save_to["m0b_decision"]
        assert probe.data.metrics[f"t2.output_tokens.{slug}.medium"] == 10
        assert probe.data.metrics["t2.guard_cost_usd"] > 0
        assert decision.data.tags["ccp.outcome"] == "none_eligible"
        assert decision.info.status == "FINISHED"
        assert decision.data.metrics[f"t2.violation_rate.{slug}"] == 1.0
        assert decision.data.metrics[f"n.valid_trials.{slug}"] == 20

        arm_run = by_save_to[f"{cfg.candidates.save_prefix}_{slug}"].data.metrics
        assert arm_run["t2.several_calls_turn_rate"] == 1.0
        assert arm_run["n.failed_first_attempts"] == 0
        parts = [arm_run[f"t2.cost_usd.{side}"] for side in ("agent", "user")]
        assert min(parts) > 0
        assert sum(parts) == pytest.approx(arm_run["t2.guard_cost_usd"])

        where = [mlflow.get_experiment_by_name(name).experiment_id]
        found = mlflow.search_traces(
            locations=where,
            filter_string="tags.`ccp.violated` = 'true'",
            return_type="list",
        )
        assert len(found) == 21  # 20 trials and the single one
        assert {t.info.tags["ccp.rules_broken"] for t in found} == {"R4"}
        assert {t.info.tags["ccp.several_calls"] for t in found} == {"true"}
        saved = [
            json.loads(p.read_text())
            for p in (tmp_path / "results").glob("m0b_*Z.json")
        ]
        assert len(saved) == 4
        assert {r["mlflow"]["status"] for r in saved} == {"logged"}
    finally:
        while mlflow.active_run():
            mlflow.end_run()
        mlflow.set_tracking_uri(None)


class TestBudgetFromTrials:
    """The first live trials used 0.9, 4.8 and 3.2 times the tokens of MEAS-001."""

    def _trial(
        self, tmp_path: Path, model: str, prompt: int, valid: bool = True
    ) -> None:
        part = {"calls": 30, "prompt_tokens": prompt, "completion_tokens": 1_000}
        report = {
            "valid_measurement": valid,
            "guard": {"by_component": {"agent": part, "user": part}},
        }
        name = f"m0b_trial_{fit.slug(model)}_20261224T000000Z.json"
        (tmp_path / "results" / name).write_text(json.dumps(report))

    def test_a_larger_trial_sets_the_estimate_and_the_ceilings(
        self,
        cfg: Config,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        step_done(tmp_path, "probe")
        self._trial(tmp_path, GPT, 10_000)  # smaller than MEAS-001: not used
        self._trial(tmp_path, NEMOTRON, 300_000)
        self._trial(tmp_path, DEEPSEEK, 900_000, valid=False)  # not a measurement
        limits: dict[str, Any] = {}

        def run(c: Config, phase: str, guard: Any, *_: Any) -> None:
            limits[c.router.chains["agent"][0]] = guard.limits

        monkeypatch.setattr(bl, "run_phase", run)
        assert fit.main(["compare", "--live"]) == fit.EXIT_STEP_MISSING  # DeepSeek
        assert fit.trial_usage(cfg, DEEPSEEK)[1] == "MEAS-001"  # its trial was invalid
        assert limits[GPT].max_tokens_total == 40 * 130_455 * 2
        assert limits[NEMOTRON].max_tokens_total == 40 * 602_000 * 2
        assert limits[NEMOTRON].max_llm_calls == 40 * 60 * 2
        price, sim_price = cfg.pricing[NEMOTRON], cfg.pricing[GPT]
        usd = (0.3 * price.input + 0.001 * price.output) + (
            0.3 * sim_price.input + 0.001 * sim_price.output
        )
        assert limits[NEMOTRON].max_spend_usd == pytest.approx(40 * usd * 2)
        out = capsys.readouterr().out
        assert "this model's own trial" in out and "MEAS-001" in out
        assert f"expected ${40 * usd + 0.21:.2f}" in out

    def test_default_only_leaves_the_others_for_later(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        step_done(tmp_path, "probe", "trial")
        ran: list[str] = []
        monkeypatch.setattr(
            bl, "run_phase", lambda c, *a: ran.append(c.router.chains["agent"][0])
        )
        assert fit.main(["compare", "--live", "--default-only"]) == 0
        assert ran == [GPT]
        assert fit.main(["compare", "--live"]) == 0
        assert ran == [GPT, GPT, NEMOTRON, DEEPSEEK]

    def test_only_runs_the_named_candidate(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        step_done(tmp_path, "probe", "trial")
        ran: list[str] = []
        monkeypatch.setattr(
            bl, "run_phase", lambda c, *a: ran.append(c.router.chains["agent"][0])
        )
        assert fit.main(["compare", "--only", "deepseek"]) == 0
        assert ran == []  # plan only
        assert fit.main(["compare", "--live", "--only", "deepseek"]) == 0
        assert ran == [DEEPSEEK]

    def test_a_name_is_matched_whatever_its_case(self) -> None:
        agents = [GPT, NEMOTRON, DEEPSEEK]
        assert fit.pick(agents, "nemotron") == NEMOTRON
        assert fit.pick(agents, "DEEPSEEK") == DEEPSEEK

    def test_only_refuses_a_candidate_without_its_trial(
        self,
        cfg: Config,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        step_done(tmp_path, "probe")
        monkeypatch.setattr(bl, "run_phase", lambda *a: pytest.fail("ran"))
        code = fit.main(["compare", "--live", "--only", "deepseek"])
        assert code == fit.EXIT_STEP_MISSING
        assert f"{DEEPSEEK} is not ready" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "argv",
        [
            ["compare", "--only", "llama"],
            ["compare", "--only", "deepinfra"],  # matches all three
            ["compare", "--only", ""],
            ["compare", "--only", "deepseek", "--default-only"],
            ["trial", "--only", "deepseek"],
        ],
    )
    def test_only_must_name_one_candidate_of_compare(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, argv: list[str]
    ) -> None:
        def never(*a: object) -> int:
            raise AssertionError("a step was started")

        for step in ("compare", "trial"):
            monkeypatch.setattr(fit, step, never)
        with pytest.raises(SystemExit) as stop:
            fit.main(argv)
        assert stop.value.code == 2

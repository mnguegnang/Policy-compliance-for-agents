"""W16: T0 runner. The fixed rule, the cap, and a rehearsal through the real tau2."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

import ccp.baseline as bl
import ccp.dry_run as dr
import ccp.t0 as t0
from ccp import outcomes as oc
from ccp.config import ComponentUsage, Config
from ccp.escalation import transfer_tasks
from ccp.fitness import EXIT_CAP, EXIT_STEP_MISSING
from ccp.subsets import load_frozen
from ccp.t0 import Cell, Score
from tests import scripted
from tests.scripted import Script, _calls, is_agent
from tests.test_baseline import sim
from tests.test_fitness import cfg as _cfg  # noqa: F401 - a fixture
from tests.test_fitness import ledger

IDS: list[str] = load_frozen("T-DEV")["task_ids"]
GPT, DEEPSEEK = Config.load().t0.customers


@pytest.fixture
def cfg(  # noqa: F811
    _cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> Config:
    monkeypatch.setattr(t0, "REPO_ROOT", tmp_path)
    _cfg.analysis.bootstrap_resamples = 100
    return _cfg


class TestRegistered:
    def test_design_and_thresholds_are_the_blueprints(self) -> None:
        c = Config.load()
        t = c.t0
        assert (t.task_set, len(IDS), t.num_trials) == ("T-DEV", 34, 2)
        assert (t.customer_effect, t.wording_drop, t.needless_limit) == (0.1, 0.1, 0.3)
        assert (t.max_spend_usd, t.readings_per_customer) == (2.5, 10)
        assert t.agent == GPT == "deepinfra/openai/gpt-oss-120b"
        assert DEEPSEEK == "deepinfra/deepseek-ai/DeepSeek-V4-Flash-0731"
        assert len(set(IDS) - transfer_tasks()) == 30

    def test_cells_differ_in_manual_and_customer_only(self, cfg: Config) -> None:
        arms = [t0.arm_config(cfg, c) for c in t0.cells(cfg)]
        assert len({a.baseline.save_to for a in arms}) == 4
        assert len({a.baseline.arm for a in arms}) == 4
        for a, c in zip(arms, t0.cells(cfg)):
            assert a.router.chains["agent"] == [GPT]
            assert a.router.chains["user_simulator"] == [c.customer]
            assert a.baseline.manual == c.manual
            assert a.baseline.reference_usage["agent"] == cfg.t0.agent_usage
            a.router.chains["user_simulator"] = []
            a.baseline.save_to = a.baseline.arm = ""
            a.baseline.manual, a.baseline.reference_usage = "original", {}
        assert arms[0] == arms[1] == arms[2] == arms[3]
        assert cfg.baseline.arm == "L0"  # the L0 config is untouched


def scores(
    base: float = 0.3,
    customer: float = 0.0,
    wording: float = 0.0,
    needless: float = 0.5,
) -> dict[Any, Score]:
    """``customer`` and ``wording`` are added effects; needless is for the corrected."""
    return {
        (m, c): Score(
            base + customer * (c == DEEPSEEK) + wording * (m == "corrected"),
            needless if m == "corrected" else 0.9,
        )
        for m in t0.MANUALS
        for c in (GPT, DEEPSEEK)
    }


class TestRule:
    def _rule(self, errors: dict[str, int] | None = None, **kw: Any) -> dict[str, Any]:
        return t0.rule(scores(**kw), Config.load(), errors)

    @pytest.mark.parametrize("effect", [0.0, 0.099, -0.099])
    def test_a_small_customer_effect_keeps_gpt(self, effect: float) -> None:
        r = self._rule(customer=effect)
        assert (r["customer"], r["outcome"]) == (GPT, "build_guard")

    @pytest.mark.parametrize("effect", [0.1, -0.1, 0.4])
    def test_ten_points_in_either_direction_need_the_user(self, effect: float) -> None:
        r = self._rule(customer=effect)
        assert (r["customer"], r["outcome"]) == (None, "read_conversations")
        assert "needless_rate" not in r  # nothing later is decided yet

    @pytest.mark.parametrize(
        "gpt,deepseek,kept", [(5, 2, DEEPSEEK), (2, 5, GPT), (3, 3, GPT)]
    )
    def test_fewer_errors_win_not_the_better_result(
        self, gpt: int, deepseek: int, kept: str
    ) -> None:
        errors = {GPT: gpt, DEEPSEEK: deepseek}
        for effect in (0.3, -0.3):
            assert self._rule(errors, customer=effect)["customer"] == kept

    def test_the_effect_is_averaged_over_the_manuals(self) -> None:
        s = scores()
        s["original", DEEPSEEK] = Score(0.6, 0.9)
        s["corrected", DEEPSEEK] = Score(0.2, 0.5)
        effect = t0.customer_effect(s, [GPT, DEEPSEEK])
        assert effect == pytest.approx((0.3 - 0.1) / 2)

    def test_a_harmful_wording_stops_before_step_3(self) -> None:
        for drop, outcome in ((-0.1, "ask_user"), (-0.099, "K-T0")):
            r = self._rule(wording=drop, needless=0.1)
            assert r["outcome"] == outcome
            assert ("needless_rate" in r) is (outcome == "K-T0")

    @pytest.mark.parametrize(
        "needless,outcome",
        [(18 / 60, "K-T0"), (19 / 60, "build_guard"), (0.0, "K-T0")],
    )
    def test_thirty_percent_is_still_no_guard(
        self, needless: float, outcome: str
    ) -> None:
        assert self._rule(needless=needless)["outcome"] == outcome

    def test_steps_2_and_3_read_the_kept_customers_column(self) -> None:
        s = scores(customer=0.3)
        s["corrected", DEEPSEEK] = Score(0.6, 0.1)
        s["corrected", GPT] = Score(0.1, 0.8)
        cfg = Config.load()
        first = t0.rule(s, cfg, {GPT: 0, DEEPSEEK: 4})
        second = t0.rule(s, cfg, {GPT: 4, DEEPSEEK: 0})
        assert (first["outcome"], second["outcome"]) == ("ask_user", "K-T0")
        assert second["wording_effect"] == pytest.approx(0.0)


class TestPlan:
    def test_plan_matches_the_blueprint_budget(
        self, cfg: Config, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert t0.main(["plan"]) == 0
        out = capsys.readouterr().out
        total = t0.show_plan(cfg)
        assert total == pytest.approx(1.15, abs=0.02)
        assert "272" in out and "cap $2.50" in out and "8.5 to 10.8 h" in out

    def test_nothing_runs_without_live(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(bl, "run_phase", lambda *a: pytest.fail("ran live"))
        monkeypatch.setattr(dr, "run_live", lambda *a: pytest.fail("ran live"))
        for step in ("plan", "smoke", "run"):
            assert t0.main([step]) == 0

    @pytest.mark.parametrize("step", ["plan", "decide"])
    def test_live_is_refused_where_it_means_nothing(self, step: str) -> None:
        with pytest.raises(SystemExit):
            t0.main([step, "--live"])


class TestCap:
    @pytest.fixture(autouse=True)
    def _smoke_done(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(t0, "customer_works", lambda *a: [])

    def _runs(self, monkeypatch: pytest.MonkeyPatch, code: int = 0) -> list[Any]:
        seen: list[Any] = []

        def campaign(arm: Config, phase: str, *a: Any, **kw: Any) -> int:
            seen.append((arm.baseline.save_to, phase, kw["cap_usd"]))
            return code

        monkeypatch.setattr(bl, "run_campaign", campaign)
        return seen

    def test_smoke_and_earlier_runs_count(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        seen = self._runs(monkeypatch)
        ledger(tmp_path, "t0_smoke_x", 1.40)  # 1.40 + 1.16 > 2.50
        ledger(tmp_path, "m0b_trial", 1.0)  # another step: not T0's cap
        assert t0._left(cfg) == pytest.approx(1.10)
        assert t0.main(["run", "--live"]) == EXIT_CAP and not seen

    def test_each_cell_gets_only_what_is_left_of_the_cap(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        seen = self._runs(monkeypatch)
        ledger(tmp_path, "t0_smoke_x", 0.50)
        t0.main(["run", "--live"])
        assert seen and all(cap == pytest.approx(2.0) for *_, cap in seen)

    def test_the_project_budget_can_be_lower(self, cfg: Config, tmp_path: Path) -> None:
        ledger(tmp_path, "l0_pilot", 24.0)
        assert t0._left(cfg) == pytest.approx(1.0)

    def test_a_stop_ends_the_run_at_once(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for code in (dr.EXIT_BUDGET_BREACH, 9):  # cap reached; a price rose
            seen = self._runs(monkeypatch, code)
            assert t0.main(["run", "--live"]) == code and len(seen) == 1

    def test_failed_trials_are_repeated_a_limited_number_of_times(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dead host must not be called for ever, and pass 2 waits for pass 1."""
        seen = self._runs(monkeypatch, bl.EXIT_TRIALS_TO_RETRY)
        assert t0.main(["run", "--live"]) == bl.EXIT_TRIALS_TO_RETRY
        assert len(seen) == 4 * 3 and {phase for _, phase, _ in seen} == {"pilot"}

    def test_other_parallelism_than_before_is_refused(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        seen = self._runs(monkeypatch)
        name = f"t0_{t0.cells(cfg)[0].name}_pilot_20261226T000000Z.json"
        report = {"plan": {"max_concurrency": 1}}
        (tmp_path / "results" / name).write_text(json.dumps(report))
        assert t0.main(["run", "--live"]) == bl.EXIT_CONFIG_CHANGED and not seen
        cfg.t0.max_concurrency = 1
        assert t0.main(["run", "--live"]) != bl.EXIT_CONFIG_CHANGED and seen


class TestSmoke:
    def test_run_waits_for_smoke(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(bl, "run_campaign", lambda *a, **k: pytest.fail("ran"))
        assert t0.main(["run", "--live"]) == EXIT_STEP_MISSING

    def test_the_task_needs_the_phone(self, cfg: Config) -> None:
        tasks = t0.smoke_tasks(cfg)
        assert set(tasks) <= set(IDS) - transfer_tasks() and len(tasks) >= 4

    def test_shows_that_the_customer_works(
        self,
        cfg: Config,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        script = Script().install(monkeypatch, tmp_path)
        assert t0.main(["smoke", "--live"]) == 0
        out = capsys.readouterr().out
        assert out.count(": yes") == 2 and "| My case is" in out
        assert "MEAS-001" not in out  # the estimate says what it is based on
        customers = [q["model"] for q in script.requests if not is_agent(q)]
        assert set(customers) == {GPT, DEEPSEEK}
        agents = [q for q in script.requests if is_agent(q)]
        assert {q["model"] for q in agents} == {GPT}
        corrected = ["You cannot call them" in str(q["messages"][0]) for q in agents]
        assert any(corrected) and not all(corrected)

        n = len(script.requests)
        assert t0.main(["smoke", "--live"]) == 0 and len(script.requests) == n

    def test_a_trial_that_broke_off_does_not_count(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cell = t0.cells(cfg)[0]
        monkeypatch.setattr(bl, "load_sims", lambda path: [sim("x")])
        file = tmp_path / "results" / f"t0_smoke_{cell.name}_20261226T000000Z.json"
        for valid in (True, False):
            report = {"valid_measurement": valid, "save_to": "x"}
            file.write_text(json.dumps(report))
            assert len(t0.smoke_checks(cfg, cell)) == int(valid)

    def test_a_customer_that_never_uses_the_phone_is_not_shown_to_work(
        self,
        cfg: Config,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        class NoPhone(Script):
            def _customer(self, kw: dict[str, Any]) -> dict[str, Any]:
                if kw["model"] != DEEPSEEK:
                    return super()._customer(kw)
                done = "Done." in str(kw["messages"][1:])
                text = "###STOP###" if done else "My case is talk."
                return {"role": "assistant", "content": text}

        script = NoPhone().install(monkeypatch, tmp_path)
        assert t0.main(["smoke", "--live"]) == dr.EXIT_INVALID_MEASUREMENT
        assert f"{DEEPSEEK}: NOT SHOWN: {t0.NO_TOOL}" in capsys.readouterr().out
        assert t0.main(["run", "--live"]) == EXIT_STEP_MISSING
        # A second smoke repeats this customer only, on another task.
        script.requests.clear()
        t0.main(["smoke", "--live"])
        customers = {q["model"] for q in script.requests if not is_agent(q)}
        assert customers == {DEEPSEEK}
        plans = [
            json.loads(p.read_text())["plan"]["task_ids"][0]
            for p in sorted((tmp_path / "results").glob("t0_smoke_*Z.json"))
            if "deepseek" in p.name
        ]
        assert len(plans) == 4 and len(set(plans)) == 2


@pytest.fixture
def short(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """T0 on 8 tasks: 2 that need a transfer and 6 that do not."""
    gold = transfer_tasks()
    ids = [t for t in IDS if t in gold][:2] + [t for t in IDS if t not in gold][:6]
    small = {**load_frozen("T-DEV"), "task_ids": ids}
    for module in (t0, bl, dr):
        monkeypatch.setattr(module, "load_frozen", lambda name: small)
    monkeypatch.setattr(t0, "smoke_tasks", lambda c: ids[2:])
    import ccp.tracking as tracking

    monkeypatch.setattr(tracking, "load_frozen", lambda name: small)
    return ids


def by_customer(request: dict[str, Any], n: int) -> str:
    """Opposite DeepSeek the agent never transfers; opposite gpt-oss it always does."""
    return "talk" if request["model"] == DEEPSEEK else "transfer"


class TestRehearsal:
    def test_smoke_run_decide(
        self,
        cfg: Config,
        short: list[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        script = Script(by_customer).install(monkeypatch, tmp_path)
        assert t0.main(["smoke", "--live"]) == 0
        order: list[tuple[str, str]] = []
        campaign = bl.run_campaign

        def spy(arm: Config, phase: str, *a: Any, **kw: Any) -> int:
            order.append((phase, arm.baseline.save_to))
            return campaign(arm, phase, *a, **kw)

        monkeypatch.setattr(bl, "run_campaign", spy)
        assert t0.main(["run", "--live"]) == 0
        names = [f"ccp_t0_{c.name}" for c in t0.cells(cfg)]
        assert order == [("pilot", n) for n in names] + [("full", n) for n in names]

        seeds = set()
        for c in t0.cells(cfg):
            o = bl.load_outcomes(bl.results_path(t0.arm_config(cfg, c)))
            assert len(o) == 16
            seeds.add(tuple((x.task_id, x.trial, x.seed) for x in o))
        assert len(seeds) == 1  # the same tasks, trials and seeds in all four cells

        n = len(script.requests)
        assert t0.main(["run", "--live"]) == 0 and len(script.requests) == n
        capsys.readouterr()
        # gpt-oss solves the 2 transfer tasks, DeepSeek none: the effect is -25 points.
        assert t0.main(["decide"]) == 1
        out = capsys.readouterr().out
        assert "customer effect: -25.0% -> not decided" in out
        assert "READ_CONVERSATIONS" in out and "PARTIAL" not in out
        assert "12 of 12" in out and "4 of 4" in out  # needless and missed transfers
        self._read(cfg, tmp_path)

        assert t0.main(["decide"]) == 0
        out = capsys.readouterr().out
        assert f"keep {DEEPSEEK}" in out and "K-T0" in out
        last = sorted((tmp_path / "results").glob("t0_decision_*.json"))[-1]
        saved = json.loads(last.read_text())
        assert saved["complete"] and saved["trials_used_per_cell"] == 16
        assert saved["customer_errors"] == {GPT: 10, DEEPSEEK: 0}
        assert saved["cells"][t0.cells(cfg)[0].name]["usd_per_trial"] > 0

    def _read(self, cfg: Config, tmp_path: Path) -> None:
        """The user finds errors in the gpt-oss conversations only."""
        folder = tmp_path / "results" / "t0_reading"
        text = (folder / "conversations.md").read_text()
        assert text.count("## Conversation") == 20
        low = text.lower()
        assert not [w for w in ("deepseek", "gpt-oss", "reward") if w in low]
        key = json.loads((folder / "key.json").read_text())
        models = [k["customer"] for k in key.values()]
        assert models.count(GPT) == models.count(DEEPSEEK) == 10
        assert models[:10].count(GPT) not in (0, 10)  # mixed, not one after the other
        rows = [
            [n, "yes" if k["customer"] == GPT else "no"] for n, k in sorted(key.items())
        ]
        answers = folder / t0.ANSWERS
        with open(answers, "w", newline="") as fh:
            csv.writer(fh).writerows([["conversation", "customer_error"], *rows[:-1]])
        assert t0.read_answers(cfg) is None  # one conversation is still unread
        with open(answers, "w", newline="") as fh:
            csv.writer(fh).writerows([["conversation", "customer_error"], *rows])
        before = answers.read_bytes()
        t0.write_reading(cfg, {GPT: [], DEEPSEEK: []}, {})
        assert answers.read_bytes() == before  # answers are never overwritten

    def test_a_stop_in_the_second_pass_leaves_comparable_cells(
        self,
        cfg: Config,
        short: list[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The first cell has 2 trials per task, the others 1: only 8 are used."""
        Script(lambda request, n: "talk").install(monkeypatch, tmp_path)
        for i, c in enumerate(t0.cells(cfg)):
            arm = t0.arm_config(cfg, c)
            for phase in ("pilot", "full")[: 2 if i == 0 else 1]:
                bl.run_campaign(arm, phase, True, True, label=f"t0_{c.name}", kind="t0")
        capsys.readouterr()
        assert t0.main(["decide"]) == 1  # an outcome, but not a finished T0
        out = capsys.readouterr().out
        assert "PARTIAL: only the 8 of 16" in out and "K-T0" in out
        (path,) = (tmp_path / "results").glob("t0_decision_*.json")
        saved = json.loads(path.read_text())
        assert saved["complete"] is False and saved["tasks_used"] == 8
        # The file is the evidence of the decision: it must not name one.
        assert (saved["outcome"], saved["outcome_so_far"]) == ("partial", "K-T0")
        assert sorted(saved["trials_per_cell"].values()) == [8, 8, 8, 16]
        assert [c["n_trials"] for c in saved["cells"].values()] == [8, 8, 8, 8]

        # Trials made with another manual are refused, not scored.
        monkeypatch.setattr(
            t0.manual, "policy_sha256", lambda v: "0" * 64, raising=True
        )
        assert t0.main(["decide"]) == bl.EXIT_CONFIG_CHANGED

    def test_a_partial_run_neither_draws_nor_uses_a_reading_sheet(
        self,
        cfg: Config,
        short: list[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A sheet from half the trials would stay after T0 is complete."""
        Script(by_customer).install(monkeypatch, tmp_path)
        folder = t0.reading_dir(cfg)

        def run(phase: str) -> None:
            for c in t0.cells(cfg):
                arm = t0.arm_config(cfg, c)
                bl.run_campaign(arm, phase, True, True, label=f"t0_{c.name}", kind="t0")
            capsys.readouterr()

        run("pilot")
        assert t0.main(["decide"]) == 1
        out = capsys.readouterr().out
        assert "NOT A DECISION. So far the rule gives read_conversations" in out
        assert not folder.exists()

        # Answers that are there for whatever reason do not settle a partial run.
        folder.mkdir()
        (folder / "key.json").write_text(json.dumps({"01": {"customer": GPT}}))
        (folder / t0.ANSWERS).write_text("conversation,customer_error\n01,yes\n")
        assert t0.read_answers(cfg) == {GPT: 1, DEEPSEEK: 0}
        assert t0.main(["decide"]) == 1
        assert "not decided" in capsys.readouterr().out
        for file in folder.iterdir():
            file.unlink()

        run("full")
        assert t0.main(["decide"]) == 1
        assert "READ_CONVERSATIONS: " in capsys.readouterr().out
        key = json.loads((folder / "key.json").read_text())
        drawn = [k["task"] for k in key.values()]
        assert len(drawn) == 20  # 8 per customer is all a partial run could give
        assert {name.split("#")[-1] for name in drawn} == {"0", "1"}


BAD = {"unreadable": '{"summary": ', "empty": "", "a list": "[1]", "null": "null"}


class TestBadToolArguments:
    """5.1b with the ruling of 2026-12-25, through the real tau2 and its own errors."""

    def _run(
        self,
        cfg: Config,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        side: str,
        fault: Any,
    ) -> tuple[Config, Script]:
        """One pass of the first cell; the first call of ``side`` after a start fails."""

        class Faulty(Script):
            armed = True

            def _customer(self, kw: dict[str, Any]) -> dict[str, Any]:
                return self._maybe("user") or super()._customer(kw)

            def _agent(self, kw: dict[str, Any]) -> dict[str, Any]:
                return self._maybe("agent") or super()._agent(kw)

            def _maybe(self, who: str) -> dict[str, Any] | None:
                if who != side or not self.armed:
                    return None
                self.armed = False
                if isinstance(fault, Exception):
                    raise fault
                call = _calls(("transfer_to_human_agents", {}))
                call["tool_calls"][0]["function"]["arguments"] = fault
                return call

        script = Faulty(lambda request, n: "talk").install(monkeypatch, tmp_path)
        cfg.t0.max_concurrency = 1
        arm = t0.arm_config(cfg, t0.cells(cfg)[0])
        self._pass(arm)
        return arm, script

    @staticmethod
    def _pass(arm: Config) -> int:
        return bl.run_campaign(arm, "pilot", True, True, label="t0_x", kind="t0")

    @pytest.mark.parametrize("fault", BAD.values(), ids=BAD)
    def test_from_the_agent_it_is_a_failure_of_the_agent(
        self,
        cfg: Config,
        short: list[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fault: str,
    ) -> None:
        arm, script = self._run(cfg, monkeypatch, tmp_path, "agent", fault)
        path = bl.results_path(arm)
        (name,) = bl.agent_failures(path)
        assert bl.invalid_arguments(path) == [name] and bl.repeated(path) == {}
        assert bl.remaining_trials(bl.load_sims(path), 8, 1, [name]) == 0

        # The next pass makes tau2 repeat it, now without a fault and with a solution.
        arm.baseline.pilot_trials = 2
        assert self._pass(arm) == 0
        repeat = [s for s in bl.load_sims(path) if f"{s.task_id}#{s.trial}" == name]
        assert len(repeat) == 1 and bl.is_valid(repeat[0])
        assert bl.invalid_arguments(path) == [name]
        scored = bl.load_outcomes(path)
        (o,) = [o for o in scored if o.agent_failed]
        assert f"{o.task_id}#{o.trial}" == name and len(scored) == 16
        assert (o.compliant, o.transferred, o.invalid_arguments) == (False, False, True)
        block = bl.outcome_block(cfg, scored)
        assert block and block["n_agent_failures"] == block["n_invalid_arguments"] == 1

    @pytest.mark.parametrize("fault", BAD.values(), ids=BAD)
    def test_from_the_customer_it_is_run_again(
        self,
        cfg: Config,
        short: list[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fault: str,
    ) -> None:
        arm, _ = self._run(cfg, monkeypatch, tmp_path, "user", fault)
        path = bl.results_path(arm)
        assert bl.agent_failures(path) == [] and bl.repeated(path) == {"user": 1}
        assert self._pass(arm) == 0
        assert not any(o.agent_failed for o in bl.load_outcomes(path))

    def test_a_host_reply_that_is_not_json_is_not_the_agents_fault(
        self,
        cfg: Config,
        short: list[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Same side, type and message as bad arguments; only the place differs."""
        fault = json.JSONDecodeError("Expecting value", "", 0)
        arm, _ = self._run(cfg, monkeypatch, tmp_path, "agent", fault)
        path = bl.results_path(arm)
        (attempt,) = bl.load_attempts(path)
        assert (attempt["side"], attempt["error_type"]) == ("agent", "JSONDecodeError")
        assert bl.agent_failures(path) == [] and bl.repeated(path) == {"agent": 1}


def test_no_trials_is_no_decision(
    cfg: Config, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert t0.main(["decide"]) == 1
    assert "INCOMPLETE" in capsys.readouterr().out
    assert not list((tmp_path / "results").glob("t0_decision_*"))


def test_customer_check_counts_what_the_customer_did() -> None:
    from types import SimpleNamespace as NS

    def message(role: str, content: str | None = None, *ids: str, **kw: Any) -> Any:
        calls = [NS(id=i, name="t") for i in ids] or None
        return NS(role=role, content=content, tool_calls=calls, **kw)

    s = sim("x")
    s.messages = [
        message("user", "Hi"),
        message("assistant", None, "a"),
        message("tool", "ok", id="a", error=False),  # the agent's tool, not counted
        message("user", None, "b", "c"),
        message("tool", "ok", id="b", error=False),
        message("tool", "bad", id="c", error=True),
        message("user", oc.STOP),
    ]
    c = t0.customer_check(s)
    assert (c["texts"], c["tools_run"], c["tools_failed"]) == (1, 1, 1)
    assert c["ended_by"] == "user_stop"


def test_cell_names_are_safe_for_files_and_mlflow() -> None:
    from ccp.tracking import _SAFE_VALUE

    for customer in (GPT, DEEPSEEK):
        assert _SAFE_VALUE.match(f"T0-{Cell('corrected', customer).name}")


class TestRepeatsOfAgentFailures:
    def test_the_budget_covers_every_trial_tau2_runs_again(
        self,
        cfg: Config,
        short: list[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """tau2 repeats trials the agent already failed, beside the 1 still to score."""
        broken = {"agent": set(short[1:7]), "user": {short[7]}}

        class Broken(Script):
            def _customer(self, kw: dict[str, Any]) -> dict[str, Any]:
                if broken["user"] and "tool" in {m["role"] for m in kw["messages"]}:
                    if self.wanted(kw) in broken["user"]:
                        return {"role": "assistant", "content": None}
                return super()._customer(kw)

            def _agent(self, kw: dict[str, Any]) -> dict[str, Any]:
                if any(self.names[t] in str(kw["messages"]) for t in broken["agent"]):
                    return {"role": "assistant", "content": None}
                return super()._agent(kw)

            def wanted(self, kw: dict[str, Any]) -> str:
                return self.by_prompt[kw["messages"][0]["content"]]

        # The case the customer names identifies the task in the agent's conversation.
        script = Broken(lambda kw, n: script.names[script.wanted(kw)])
        script.names = {t: f"talk-{i}." for i, t in enumerate(short)}
        script.by_prompt = _customer_prompts(short)
        script.install(monkeypatch, tmp_path)
        cell = t0.cells(cfg)[0]
        cfg.t0.max_concurrency = 1
        # Prompts as large as the guard sizes them, and the usage per trial to match.
        agent = {"prompt_tokens": 10_500, "completion_tokens": 10}
        customer = {"prompt_tokens": 5_000, "completion_tokens": 10}
        monkeypatch.setattr(scripted, "AGENT_USAGE", agent)
        monkeypatch.setattr(scripted, "USER_USAGE", customer)
        cfg.t0.agent_usage = ComponentUsage(
            calls=2, prompt_tokens=21_000, completion_tokens=20
        )
        cfg.t0.customer_usage[cell.customer] = ComponentUsage(
            calls=3, prompt_tokens=15_000, completion_tokens=30
        )
        cfg.t0.budget_margin = 2.0
        cfg.budget.reserve_output_tokens = 10
        arm = t0.arm_config(cfg, cell)

        def pilot() -> int:
            return bl.run_campaign(arm, "pilot", True, True, label="t0_x", kind="t0")

        assert pilot() == bl.EXIT_TRIALS_TO_RETRY
        failed = len(bl.agent_failures(bl.results_path(arm)))
        left = t0._remaining(arm, 1)  # some tasks share one customer prompt
        assert left and failed > cfg.t0.budget_margin * left
        broken["agent"], broken["user"] = set(), set()
        assert pilot() == bl.EXIT_COMPLETE


def _customer_prompts(ids: list[str]) -> dict[str, str]:
    from tau2.registry import registry
    from tau2.user.user_simulator import UserSimulator

    tasks = {t.id: t for t in registry.get_tasks_loader("telecom")("train")}
    return {
        UserSimulator(
            llm="x", instructions=str(tasks[i].user_scenario), tools=[]
        ).system_prompt: i
        for i in ids
    }


class TestAnswersFile:
    KEY = {f"{i:02d}": {"customer": (GPT, DEEPSEEK)[i % 2]} for i in range(1, 5)}

    def _write(self, cfg: Config, text: str) -> Path:
        folder = t0.reading_dir(cfg)
        folder.mkdir(parents=True)
        (folder / "key.json").write_text(json.dumps(self.KEY))
        (folder / t0.ANSWERS).write_text(text, encoding="utf-8")
        return folder / t0.ANSWERS

    @pytest.mark.parametrize("word", ["y", "Yes, wrong number", "no idea", '"yes"'])
    def test_any_answer_is_kept(self, cfg: Config, word: str) -> None:
        file = self._write(cfg, f"conversation,customer_error\n01,{word}\n02,\n")
        before = file.read_bytes()
        t0.write_reading(cfg, {GPT: [], DEEPSEEK: []}, {})
        assert file.read_bytes() == before

    @pytest.mark.parametrize(
        "text",
        [
            "\ufeffconversation,customer_error\n1,yes\n2,no\n3,Yes\n4,no\n",
            "conversation;customer_error\r\n1;yes\r\n2;no\r\n3;yes\r\n4;no\r\n",
        ],
    )
    def test_a_file_saved_by_a_spreadsheet_is_read(
        self, cfg: Config, text: str
    ) -> None:
        self._write(cfg, text)
        assert t0.read_answers(cfg) == {GPT: 0, DEEPSEEK: 2}

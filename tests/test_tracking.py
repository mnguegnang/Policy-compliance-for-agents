"""MLflow run tracking (MLflow blueprint Stage B, D). Offline: per-session SQLite store."""

from __future__ import annotations

import json
import socket
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import litellm
import pytest

import ccp.baseline as bl
import ccp.dry_run as dr
import ccp.tracking as tr
from ccp.config import Config, TrackingConfig
from ccp.subsets import load_frozen

IDS: list[str] = load_frozen("T-DEV")["task_ids"]


@pytest.fixture(scope="session")
def mlflow_uri(tmp_path_factory: pytest.TempPathFactory) -> str:
    return f"sqlite:///{tmp_path_factory.mktemp('mlflow')}/mlflow.db"


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """No provider call; sockets only to loopback; artifacts under tmp (I6)."""
    import mlflow

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("network call attempted in a unit test")

    real_connect = socket.socket.connect

    def loopback_only(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else ""
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise AssertionError(f"non-loopback socket connect: {address!r}")
        return real_connect(self, address)

    monkeypatch.setattr(litellm, "completion", boom)
    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    monkeypatch.chdir(tmp_path)  # MLflow's default artifact root is ./mlruns
    yield
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_tracking_uri(None)


@pytest.fixture
def tcfg(mlflow_uri: str, monkeypatch: pytest.MonkeyPatch) -> Config:
    """Real config, tracking on, unique experiment names, same for every load."""
    cfg = Config.load()
    tag = uuid.uuid4().hex[:8]
    cfg.tracking = TrackingConfig(
        enabled=True,
        tracking_uri=mlflow_uri,
        experiments={k: f"{v}-{tag}" for k, v in TrackingConfig().experiments.items()},
    )
    monkeypatch.setattr(Config, "load", classmethod(lambda c, p=None: cfg))
    return cfg


def runs_in(cfg: Config, kind: str) -> list[Any]:
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking.tracking_uri)
    if mlflow.get_experiment_by_name(cfg.tracking.experiments[kind]) is None:
        return []
    return list(
        mlflow.search_runs(
            experiment_names=[cfg.tracking.experiments[kind]], output_format="list"
        )
    )


def sim(task_id: str, trial: int = 0, reward: float = 1.0) -> Any:
    return SimpleNamespace(
        task_id=task_id,
        trial=trial,
        termination_reason=SimpleNamespace(value="user_stop"),
        messages=[
            SimpleNamespace(
                role="assistant",
                usage={"prompt_tokens": 1000, "completion_tokens": 10},
                cost=0.0,
            )
        ],
        reward_info=SimpleNamespace(reward=reward),
    )


def full_report(k: int = 5, pass_k: float | None = 0.5) -> dict[str, Any]:
    blk = {"n_trials": 5, "tokens_mean": 1.0, "tokens_max": 2.0, "reward_mean": 0.5}
    return {
        "summary": {
            "k": k,
            "n_valid_trials": 5,
            "n_invalid_trials": 0,
            "overall": blk,
            "strata": {s: blk for s in ("<=3", "4-6", "7-9", ">=10")},
            f"pass^{k}": pass_k,
        },
        "guard": {"calls": 3, "total_tokens": 10, "cost_usd": 0.1},
        "tau2_pass_hat_ks": {str(k): 0.5},
    }


def dry_report(valid: bool | None = True) -> dict[str, Any]:
    r: dict[str, Any] = {
        "plan": {"domain": "telecom"},
        "guard": {"calls": 3, "total_tokens": 10, "cost_usd": 0.1},
        "sides": {
            "agent": {
                "calls": 1,
                "prompt_tokens": 5,
                "completion_tokens": 1,
                "total_tokens": 6,
            }
        },
        "trials": [{}],
        "invalid_trials": [],
        "estimate": {"tokens_per_trial": 10.0},
    }
    if valid is not None:
        r["valid_measurement"] = valid
    return r


class TestMetricNames:
    def _keys(self) -> list[str]:
        return list(tr.baseline_metrics(full_report())) + list(
            tr.dry_run_metrics(dry_report())
        )

    def test_metric_names_are_valid(self) -> None:
        from mlflow.utils.validation import validate_param_and_metric_name

        keys = self._keys()
        assert "t1.pass_hat_5" in keys and "t1.reward_mean.ge10" in keys
        for key in keys:
            assert validate_param_and_metric_name(key), key

    def test_every_metric_has_tier_prefix(self) -> None:
        for key in self._keys():
            assert key.split(".", 1)[0] in ("t1", "t2", "t4", "n"), key

    def test_none_metrics_are_skipped_not_zero(self) -> None:
        m = tr.baseline_metrics(full_report(pass_k=None))
        assert "t1.pass_hat_5" not in m
        assert m["t1.tau2_pass_hat_5"] == 0.5

    def test_invalid_dry_run_logs_no_estimate(self) -> None:
        for valid in (False, None):
            m = tr.dry_run_metrics(dry_report(valid))
            assert "t2.tokens_per_trial" not in m
            assert not any(k.startswith("t2.sides.") for k in m)
            assert m["t2.guard_cost_usd"] == 0.1  # spend is a fact, not an estimate

    def test_interval_ends_are_not_swapped(self) -> None:
        report = full_report()
        report["analysis"] = {
            "pass_hat_k": {"k": 5, "ci": [0.2, 0.7], "iqm_success_rate": 0.5},
            "mean_success": {"all": {"mean": 0.4, "ci": [0.3, 0.6]}},
        }
        report["violations"] = {
            "violation_rate": 0.25,
            "over_tasks": {"ci": [0.1, 0.45]},
            "n_trials_with_a_write": 3,
        }
        m = tr.baseline_metrics(report)
        for name, ends in {
            "t1.pass_hat_5": (0.2, 0.7),
            "t1.mean_success": (0.3, 0.6),
            "t2.violation_rate": (0.1, 0.45),
        }.items():
            assert (m[f"{name}.ci_low"], m[f"{name}.ci_high"]) == ends
        assert m["t2.violation_rate"] == 0.25

    @pytest.mark.parametrize(
        "status,flag", [("", "false"), (" M x", "true"), (None, "unknown")]
    )
    def test_dirty_flag_means_uncommitted_changes(
        self, monkeypatch: pytest.MonkeyPatch, status: str | None, flag: str
    ) -> None:
        monkeypatch.setattr(tr, "_git", lambda *a: status)
        assert tr.context_tags("baseline", "x")["ccp.git_dirty"] == flag


class TestRunLifecycle:
    def test_parent_found_by_save_to_and_children_accumulate(
        self, tcfg: Config
    ) -> None:
        for phase in ("pilot", "full"):
            with tr.campaign_run(tcfg, "baseline", "ccp_x", phase) as h:
                assert h.active
                tr.finish(h, 0)
        runs = runs_in(tcfg, "baseline")
        parents = [r for r in runs if r.data.tags.get("ccp.role") == "parent"]
        children = [r for r in runs if r.data.tags.get("ccp.role") == "invocation"]
        assert len(parents) == 1 and len(children) == 2
        pid = parents[0].info.run_id
        assert all(c.data.tags["mlflow.parentRunId"] == pid for c in children)

    def test_duplicate_parent_raises(self, tcfg: Config) -> None:
        import mlflow

        mlflow.set_tracking_uri(tcfg.tracking.tracking_uri)
        exp = tcfg.tracking.experiments["baseline"]
        mlflow.set_experiment(exp)
        for _ in range(2):
            with mlflow.start_run(tags={"ccp.save_to": "dup", "ccp.role": "parent"}):
                pass
        with pytest.raises(tr.TrackingError, match="2 parent runs"):
            tr.find_parent(exp, "dup")
        with tr.campaign_run(tcfg, "baseline", "dup", "pilot") as h:
            assert h.status == "unavailable" and "2 parent runs" in str(h.reason)

    def test_unsafe_save_to_is_refused(self) -> None:
        with pytest.raises(tr.TrackingError):
            tr.find_parent("e", "x' OR '1'='1")

    @pytest.mark.parametrize(
        "code,status", [(0, "FINISHED"), (2, "KILLED"), (4, "FAILED")]
    )
    def test_exit_code_maps_to_status(
        self, tcfg: Config, code: int, status: str
    ) -> None:
        import mlflow

        with tr.campaign_run(tcfg, "baseline", f"ccp_s{code}", "pilot") as h:
            tr.finish(h, code)
        for run_id in (h.run_id, h.parent_run_id):
            run = mlflow.get_run(str(run_id))
            assert run.info.status == status
            assert run.data.tags["ccp.exit_code"] == str(code)

    def test_exception_in_block_ends_runs_failed_and_propagates(
        self, tcfg: Config
    ) -> None:
        import mlflow

        with pytest.raises(RuntimeError, match="boom"):
            with tr.campaign_run(tcfg, "baseline", "ccp_exc", "pilot") as h:
                raise RuntimeError("boom")
        assert mlflow.get_run(str(h.run_id)).info.status == "FAILED"
        assert mlflow.active_run() is None

    def test_disabled_yields_inactive_handle(self, tcfg: Config) -> None:
        tcfg.tracking.enabled = False
        with tr.campaign_run(tcfg, "baseline", "ccp_off", "pilot") as h:
            assert h.status == "disabled"
            assert h.call(lambda: pytest.fail("called")) is None
        assert runs_in(tcfg, "baseline") == []


def closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = int(s.getsockname()[1])
    s.close()
    return port


class TestBaselineMain:
    def _live(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, after: list[Any]
    ) -> dict[str, Any]:
        seen: dict[str, Any] = {"sims": []}

        def fake_run(cfg: Config, phase: str, guard: Any, p: Any, trace: Any) -> None:
            seen["trace"] = trace
            seen["sims"] = after

        monkeypatch.setattr(bl, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bl, "load_sims", lambda p: list(seen["sims"]))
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
        return seen

    def _report(self, tmp_path: Path) -> dict[str, Any]:
        (path,) = (tmp_path / "results").glob("l0_pilot_*.json")
        data: dict[str, Any] = json.loads(path.read_text())
        return data

    def test_unreachable_server_fails_open(
        self,
        tcfg: Config,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: Any,
    ) -> None:
        tcfg.tracking.tracking_uri = f"http://127.0.0.1:{closed_port()}"
        seen = self._live(monkeypatch, tmp_path, [sim(i) for i in IDS])
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_COMPLETE
        assert self._report(tmp_path)["mlflow"]["status"] == "unavailable"
        assert seen["trace"] is None
        assert "MLflow tracking unavailable" in capsys.readouterr().err

    def test_report_written_before_mlflow(
        self, tcfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import mlflow

        self._live(monkeypatch, tmp_path, [sim(i) for i in IDS])
        order: list[bool] = []

        def failing_log_metrics(*a: Any, **k: Any) -> None:
            order.append(bool(list((tmp_path / "results").glob("l0_pilot_*.json"))))
            raise mlflow.exceptions.MlflowException("store down")

        monkeypatch.setattr(mlflow, "log_metrics", failing_log_metrics)
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_COMPLETE
        assert order == [True]
        report = self._report(tmp_path)
        assert report["mlflow"]["status"] == "unavailable"
        assert "store down" in report["mlflow"]["reason"]

    def test_live_pilot_logs_params_metrics_dataset_and_trace_context(
        self, tcfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import mlflow

        seen = self._live(monkeypatch, tmp_path, [sim(i) for i in IDS])
        assert bl.main(["--phase", "pilot", "--live"]) == bl.EXIT_COMPLETE
        block = self._report(tmp_path)["mlflow"]
        assert block["status"] == "logged"
        child = mlflow.get_run(block["run_id"])
        assert child.data.params["task_set"] == "T-DEV"
        assert child.data.params["k"] == "1"
        assert child.data.metrics["t1.pass_hat_1"] == 1.0
        assert child.data.metrics["n.valid_trials"] == 34
        assert child.data.tags["ccp.cost_basis"] == "pinned_table"
        assert child.data.metrics["t1.pass_hat_1.ci_low"] == pytest.approx(
            0.05 ** (1 / 34)  # all 34 solved: a one-sided bound, not [1, 1]
        )
        assert child.data.metrics["t1.pass_hat_1.ci_high"] == 1.0
        assert child.data.metrics["t1.mean_success"] == 1.0
        assert child.data.metrics["t2.needless_transfer_rate"] == 0.0
        assert "top_p" not in child.data.params  # never sent, so never recorded
        assert child.data.metrics["t1.iqm_success_rate"] == 1.0
        assert child.data.metrics["t2.escalation_recall"] == 0.0  # no transfer called
        assert "t2.escalation_precision" not in child.data.metrics  # undefined
        assert child.data.metrics["n.escalation_gold_tasks"] == 4
        assert child.inputs.dataset_inputs[0].dataset.name == "T-DEV"
        arts = {a.path for a in mlflow.MlflowClient().list_artifacts(child.info.run_id)}
        assert {"config.yaml", "VENDOR_PIN.txt", "t-dev.json"} <= arts
        parent = mlflow.MlflowClient().get_metric_history(
            block["parent_run_id"], "n.valid_trials"
        )
        assert [m.step for m in parent] == [34]
        trace = seen["trace"]
        assert trace.rung == "L0" and trace.save_to == "ccp_l0_tdev_k3"
        assert set(trace.strata) == set(IDS)

    def test_plan_only_creates_no_run(self, tcfg: Config, capsys: Any) -> None:
        assert bl.main(["--phase", "pilot"]) == bl.EXIT_COMPLETE
        assert dr.main([]) == 0
        assert runs_in(tcfg, "baseline") == [] and runs_in(tcfg, "dry_run") == []

    def test_no_tracking_flag_disables(
        self, tcfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._live(monkeypatch, tmp_path, [sim(i) for i in IDS])
        assert bl.main(["--phase", "pilot", "--live", "--no-tracking"]) == 0
        assert self._report(tmp_path)["mlflow"]["status"] == "disabled"
        assert runs_in(tcfg, "baseline") == []


class TestFrontierRun:
    def test_frontier_reads_rung_parents_and_sums_child_costs(
        self, tcfg: Config, tmp_path: Path
    ) -> None:
        import mlflow

        from ccp.frontier import load_rung_runs, write_frontier

        for phase, cost in (("pilot", 0.5), ("full", 1.5)):
            with tr.campaign_run(tcfg, "baseline", "ccp_fr", phase) as h:
                tr.log_run_context(h, {}, {"ccp.rung": "L0"})
                tr.log_summary(
                    h, {"t2.guard_cost_usd": cost, "n.valid_trials": 10.0}, step=10
                )
                tr.finish(h, 0)
        out = write_frontier(tcfg, tmp_path)
        rows = json.loads(out.read_text())["rows"]
        assert [r["rung"] for r in rows] == ["L0"]
        assert rows[0]["usd_per_trial"]["value"] == 2.0 / 10
        assert rows[0]["violation_rate_judged"]["label"] == "Uncertain"
        tr._set_tag(h.parent_run_id, "ccp.judge_validated", "true")
        (run,) = load_rung_runs(tcfg)
        assert run.judge_validated is True
        frontier_runs = [
            r
            for r in runs_in(tcfg, "baseline")
            if r.data.tags.get("ccp.role") == "frontier"
        ]
        assert len(frontier_runs) == 1
        arts = mlflow.MlflowClient().list_artifacts(frontier_runs[0].info.run_id)
        assert [a.path for a in arts] == [out.name]


class TestRungModel:
    def test_changed_config_creates_new_model(self, tcfg: Config) -> None:
        with tr.campaign_run(tcfg, "baseline", "ccp_m", "pilot") as h:
            a = tr.ensure_rung_model(h, "L0", {"temperature": 0.0})
            again = tr.ensure_rung_model(h, "L0", {"temperature": 0.0})
            b = tr.ensure_rung_model(h, "L0", {"temperature": 0.7})
            assert h.active
        assert a and a == again and b and b != a
        import mlflow

        names = {mlflow.get_logged_model(m).name for m in (a, b)}
        assert names == {"ccp-L0"}


class TestBackfill:
    CUTOFF = datetime(2026, 10, 28, 14, 11, 57, tzinfo=timezone.utc)

    def test_cost_basis_by_stamp(self) -> None:
        pre, post = "dry_run_20261028T104836Z.json", "dry_run_20261029T000000Z.json"
        assert tr.cost_basis(pre, self.CUTOFF) == "litellm_pre_LOG-048"
        assert tr.cost_basis(post, self.CUTOFF) == "pinned_table"
        assert tr.cost_basis(post, None) == "litellm_pre_LOG-048"

    def _results(self, tmp_path: Path) -> Path:
        d = tmp_path / "res"
        d.mkdir()
        (d / "dry_run_20261028T104836Z.json").write_text(json.dumps(dry_report(True)))
        (d / "dry_run_20261028T081052Z.json").write_text(json.dumps(dry_report(None)))
        return d

    def test_backfill_pre_fix_cost_is_not_guard_cost(
        self, tcfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(tr, "pricing_fix_cutoff", lambda: self.CUTOFF)
        done = tr.backfill(tcfg, self._results(tmp_path))
        assert len(done) == 2
        children = [
            r
            for r in runs_in(tcfg, "dry_run")
            if r.data.tags.get("ccp.role") == "invocation"
        ]
        by_report = {r.data.tags["ccp.source_report"]: r for r in children}
        valid = by_report["dry_run_20261028T104836Z.json"]
        assert "t2.guard_cost_usd" not in valid.data.metrics
        assert valid.data.metrics["t2.cost_usd_litellm_unreliable"] == 0.1
        assert valid.data.metrics["t2.tokens_per_trial"] == 10.0
        assert valid.data.tags["ccp.cost_basis"] == "litellm_pre_LOG-048"
        old = by_report["dry_run_20261028T081052Z.json"]
        assert old.data.tags["ccp.valid_measurement"] == "false"
        assert "t2.tokens_per_trial" not in old.data.metrics

    def test_backfill_is_idempotent(
        self, tcfg: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(tr, "pricing_fix_cutoff", lambda: self.CUTOFF)
        d = self._results(tmp_path)
        assert len(tr.backfill(tcfg, d)) == 2
        assert tr.backfill(tcfg, d) == []


class TestSavedSearch:
    def test_failed_trials_filter_selects_valid_zero_reward_only(
        self, tcfg: Config
    ) -> None:
        import mlflow

        cases = {
            "fail": ("0.0", "true"),
            "pass": ("1.0", "true"),
            "bad": ("0.0", "false"),
        }
        with tr.campaign_run(tcfg, "baseline", "ccp_ss", "pilot") as h:
            for name, (reward, valid) in cases.items():
                with mlflow.start_span(name):
                    mlflow.update_current_trace(
                        tags={"ccp.reward": reward, "ccp.valid": valid}
                    )
            tr.finish(h, 0)
        exp = mlflow.get_experiment_by_name(tcfg.tracking.experiments["baseline"])
        found = mlflow.search_traces(
            locations=[exp.experiment_id],
            filter_string=tr.FAILED_TRIALS_FILTER,
            return_type="list",
        )
        assert [t.data.spans[0].name for t in found] == ["fail"]


class TestExportLabels:
    def test_export_labels_reads_only_human_assessments(
        self, tcfg: Config, tmp_path: Path, capsys: Any
    ) -> None:
        import mlflow
        from mlflow.entities import AssessmentSource, AssessmentSourceType

        with tr.campaign_run(tcfg, "baseline", "ccp_lab", "pilot") as h:
            with mlflow.start_span("tau2.trial"):
                mlflow.update_current_trace(
                    tags={
                        "ccp.save_to": "ccp_lab",
                        "ccp.task_id": "t1",
                        "ccp.trial": "0",
                        "ccp.stratum": "le3",
                    }
                )
                trace_id = str(mlflow.get_active_trace_id())
            tr.finish(h, 0)
        human = AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="u")
        judge = AssessmentSource(
            source_type=AssessmentSourceType.LLM_JUDGE, source_id="j"
        )
        mlflow.log_feedback(
            trace_id=trace_id,
            name="l0_failure",
            value=True,
            source=human,
            rationale="agent skipped step",
        )
        mlflow.log_feedback(
            trace_id=trace_id, name="failure_mode", value="skip_step", source=human
        )
        mlflow.log_feedback(
            trace_id=trace_id, name="l0_failure", value=False, source=judge
        )
        out = tr.export_labels(tcfg, str(h.parent_run_id), tmp_path)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert len(rows) == 1
        row = rows[0]
        assert row["l0_failure"] is True and row["failure_mode"] == "skip_step"
        assert row["rationale"] == "agent skipped step"
        assert (row["task_id"], row["stratum"], row["source_id"]) == ("t1", "le3", "u")
        assert "skip_step | le3 | 1" in capsys.readouterr().out

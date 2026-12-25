"""MLflow run tracking for dry runs and the ladder campaigns (MLflow blueprint B, D).

MLflow is an observer, never the source of truth (I1): every number logged here
is computed by existing ccp functions and is already in a ``results/*.json``
report. When tracking is disabled or the server is unreachable, the run goes on
and its report says so (I3).

Run layout: one **parent** run per tau2 run directory (``ccp.save_to``), which
holds the scientific result, and one **child** run per invocation (its budget,
breach and exit code). ``baseline`` resumes the same directory across
invocations, so one result spans several processes.

CLI::

    python -m ccp.tracking backfill                 # log existing reports
    python -m ccp.tracking export-labels --run ID   # M1a human labels -> JSONL
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import shutil
import socket
import subprocess  # nosec B404 - fixed git argv, no shell
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import urlparse

from ccp import manual
from ccp.config import REPO_ROOT, Config, TrackingConfig
from ccp.redaction import redact
from ccp.subsets import FROZEN_DIR, load_frozen, load_split, stratum

STRATUM_SLUG: dict[str, str] = {
    "<=3": "le3",
    "4-6": "4to6",
    "7-9": "7to9",
    ">=10": "ge10",
}

#: M1a saved search: valid L0 trials that failed (README "MLflow").
FAILED_TRIALS_FILTER = "tags.`ccp.reward` = '0.0' AND tags.`ccp.valid` = 'true'"

#: Assessment names fixed by the MLflow blueprint 6, step 2.
LABEL_FAILURE = "l0_failure"
LABEL_MODE = "failure_mode"

_SAFE_VALUE = re.compile(r"^[A-Za-z0-9_.\-:]+$")
_STAMP = re.compile(r"_(\d{8}T\d{6}Z)")


class TrackingError(RuntimeError):
    """MLflow state that must not be resolved by guessing."""


@dataclass
class RunHandle:
    """The tracking side of one invocation. Inactive handles make every call a no-op."""

    status: str  # "logged" | "disabled" | "unavailable"
    reason: str | None = None
    experiment: str | None = None
    run_id: str | None = None
    parent_run_id: str | None = None
    exit_code: int | None = None
    warned: bool = field(default=False, repr=False)

    @property
    def active(self) -> bool:
        return self.status == "logged"

    def fail(self, exc: BaseException | str) -> None:
        """Mark tracking unavailable for the rest of the run, loudly, once."""
        reason = redact(exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}")
        if self.status != "unavailable":
            self.status, self.reason = "unavailable", reason
        if not self.warned:
            print(f"MLflow tracking unavailable: {reason}", file=sys.stderr)
            self.warned = True

    def call(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Run one MLflow operation; on ``Exception`` fail open (I3)."""
        if not self.active:
            return None
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - never BaseException
            self.fail(exc)
            return None

    def report_block(self) -> dict[str, Any]:
        """What goes into the JSON report under ``"mlflow"``."""
        return {
            "status": self.status,
            "reason": self.reason,
            "experiment": self.experiment,
            "run_id": self.run_id,
            "parent_run_id": self.parent_run_id,
        }


# --- server and run lifecycle ------------------------------------------------


def tracking_available(cfg: TrackingConfig) -> tuple[bool, str | None]:
    """TCP pre-flight for an HTTP tracking URI. Makes no MLflow call."""
    url = urlparse(cfg.tracking_uri)
    if url.scheme not in ("http", "https"):
        return True, None  # local store (sqlite:, file:)
    host = url.hostname or "127.0.0.1"
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=cfg.connect_timeout_s):
            return True, None
    except OSError as exc:
        return False, f"cannot reach {host}:{port} ({exc})"


def run_status(exit_code: int | None) -> str:
    """Exit code -> MLflow ``RunStatus``: 0 finished, 2 halted (resumable), else failed."""
    if exit_code == 0:
        return "FINISHED"
    if exit_code == 2:
        return "KILLED"
    return "FAILED"


def _quoted(value: str) -> str:
    if not _SAFE_VALUE.match(value):
        raise TrackingError(f"unsafe value for an MLflow filter: {value!r}")
    return f"'{value}'"


def find_parent(experiment: str, save_to: str) -> str | None:
    """Run ID of the parent run for ``save_to``; raises if it is ambiguous."""
    import mlflow

    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=(
            f"tags.`ccp.save_to` = {_quoted(save_to)} AND tags.`ccp.role` = 'parent'"
        ),
        output_format="list",
    )
    if len(runs) > 1:
        ids = sorted(r.info.run_id for r in runs)
        raise TrackingError(f"{len(runs)} parent runs for save_to={save_to}: {ids}")
    return runs[0].info.run_id if runs else None


@contextmanager
def campaign_run(
    cfg: Config,
    kind: str,
    save_to: str,
    phase: str,
    run_name: str | None = None,
) -> Iterator[RunHandle]:
    """Parent run (found or created by ``save_to``) plus one nested child run.

    Yields an inactive handle when tracking is disabled or unreachable. Both runs
    are ended on exit with the status mapped from ``handle.exit_code``; an
    exception in the block ends them ``FAILED`` and propagates unchanged.
    """
    t = cfg.tracking
    if not t.enabled:
        yield RunHandle("disabled", reason="tracking disabled in config")
        return
    handle = RunHandle("logged", experiment=t.experiments.get(kind, f"ccp-{kind}"))
    ok, reason = tracking_available(t)
    if not ok:
        handle.fail(reason or "unreachable")
        yield handle
        return

    import mlflow

    depth = 0
    try:
        mlflow.set_tracking_uri(t.tracking_uri)
        mlflow.set_experiment(handle.experiment)
        parent_id = find_parent(str(handle.experiment), save_to)
        role_tags = {"ccp.save_to": save_to, "ccp.kind": kind}
        if parent_id:
            parent = mlflow.start_run(run_id=parent_id)
        else:
            parent = mlflow.start_run(
                run_name=save_to, tags={**role_tags, "ccp.role": "parent"}
            )
        depth = 1
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        child = mlflow.start_run(
            run_name=run_name or f"{phase}-{stamp}",
            nested=True,
            tags={**role_tags, "ccp.role": "invocation", "ccp.phase": phase},
        )
        depth = 2
        handle.parent_run_id, handle.run_id = parent.info.run_id, child.info.run_id
    except Exception as exc:  # noqa: BLE001 - fail open (I3)
        handle.fail(exc)
    try:
        yield handle
    finally:
        status = run_status(handle.exit_code)
        for _ in range(depth):
            try:
                mlflow.end_run(status=status)
            except Exception as exc:  # noqa: BLE001 - fail open (I3)
                handle.fail(exc)


def _set_tag(run_id: str | None, key: str, value: str) -> None:
    """Tag a specific run (``mlflow.set_tag`` only tags the active one)."""
    from mlflow import MlflowClient

    if run_id is None:
        raise TrackingError("no run to tag")
    MlflowClient().set_tag(run_id, key, value)


def finish(handle: RunHandle, exit_code: int) -> None:
    """Record the exit code; ``campaign_run`` maps it to the run status on exit."""
    handle.exit_code = exit_code
    if handle.active:

        for run_id in (handle.run_id, handle.parent_run_id):
            handle.call(_set_tag, run_id, "ccp.exit_code", str(exit_code))


# --- what gets logged --------------------------------------------------------


def _git(*args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        out = subprocess.run(  # nosec B603 - absolute git path, fixed argv
            [git, *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tau2_commit() -> str | None:
    """The pinned tau2-bench commit from ``VENDOR_PIN.txt``."""
    pin = REPO_ROOT / "VENDOR_PIN.txt"
    if not pin.is_file():
        return None
    m = re.search(r"^commit\s*=\s*([0-9a-f]{40})", pin.read_text(), re.MULTILINE)
    return m.group(1) if m else None


def _version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def context_tags(
    kind: str, save_to: str, trajectories: Path | None = None, rung: str = "L0"
) -> dict[str, str]:
    """Provenance tags: code, harness and library versions, trajectory location."""
    sha = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain")
    tags = {
        "ccp.save_to": save_to,
        "ccp.kind": kind,
        "ccp.rung": rung,
        "ccp.git_sha": sha or "unknown",
        "ccp.git_dirty": "unknown" if dirty is None else str(bool(dirty)).lower(),
        "ccp.tau2_commit": tau2_commit() or "unknown",
        "ccp.litellm_version": _version("litellm"),
        "ccp.mlflow_version": _version("mlflow"),
    }
    if trajectories is not None:
        tags["ccp.trajectories"] = str(trajectories)
        tags["ccp.trajectories_sha256"] = file_sha256(trajectories) or "absent"
    return tags


def run_params(cfg: Config, plan: Mapping[str, Any], kind: str) -> dict[str, Any]:
    """Child-run params: everything needed to re-run this invocation."""
    gen = cfg.generation
    params: dict[str, Any] = {
        "seed": gen.seed,
        "temperature": gen.temperature,
        "reasoning_effort": gen.reasoning_effort,
        "agent_model": plan["agent_model"],
        "user_model": plan["user_model"],
        **{f"budget.{k}": v for k, v in plan["budget"].items()},
    }
    if kind == "baseline":
        b = cfg.baseline
        params.update(
            phase=plan["phase"],
            task_set=plan["task_set"],
            n_tasks=plan["n_tasks"],
            k=plan["trials_per_task_after_phase"],
            max_steps=b.max_steps,
            budget_margin=b.budget_margin,
            pilot_review_ratio=b.pilot_review_ratio,
            reference_tokens_per_trial=plan["tokens_per_trial_used_for_budget"],
        )
    else:
        params.update(
            domain=plan["domain"],
            task_split_name=plan["task_split_name"],
            n_tasks=plan["num_tasks"],
            num_trials=plan["num_trials"],
            max_steps=plan["max_steps"],
        )
    return params


def log_run_context(
    handle: RunHandle, params: Mapping[str, Any], tags: Mapping[str, str]
) -> None:
    """Params on the child; provenance tags on child and parent."""
    if not handle.active:
        return
    import mlflow

    handle.call(mlflow.log_params, {k: str(v) for k, v in params.items()})
    for run_id in (handle.run_id, handle.parent_run_id):
        for key, value in tags.items():
            handle.call(_set_tag, run_id, key, value)


def task_set_frame(name: str) -> Any:
    """The frozen task set as a DataFrame: task ID, stratum, gold action count."""
    import pandas as pd

    _, actions = load_split()
    ids = load_frozen(name)["task_ids"]
    return pd.DataFrame(
        {
            "task_id": ids,
            "stratum": [stratum(actions[i]) for i in ids],
            "n_gold_actions": [actions[i] for i in ids],
        }
    )


def log_task_set(handle: RunHandle, name: str) -> None:
    """Dataset lineage (A2): the run names the exact frozen set it scored."""
    if not handle.active:
        return
    import mlflow

    def _log() -> None:
        from mlflow.data.pandas_dataset import from_pandas

        df = task_set_frame(name)
        source = str(FROZEN_DIR / f"{name.lower()}.json")
        mlflow.log_input(from_pandas(df, source=source, name=name), context="eval")

    handle.call(_log)


def _put(out: dict[str, float], key: str, value: Any) -> None:
    """Skip ``None``: a 0 would read as a measurement."""
    if value is not None:
        out[key] = float(value)


def baseline_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    """Metric keys of an L0 report (tier prefixes per I8, valid names per I7)."""
    s = report["summary"]
    k = s["k"]
    out: dict[str, float] = {}
    _put(out, f"t1.pass_hat_{k}", s.get(f"pass^{k}"))
    _put(
        out, f"t1.tau2_pass_hat_{k}", (report.get("tau2_pass_hat_ks") or {}).get(str(k))
    )
    blocks = [("", s["overall"])] + [
        (f".{STRATUM_SLUG[name]}", blk) for name, blk in s["strata"].items()
    ]
    for suffix, blk in blocks:
        _put(out, f"t1.reward_mean{suffix}", blk["reward_mean"])
        _put(out, f"t2.tokens_per_trial_mean{suffix}", blk["tokens_mean"])
        _put(out, f"t2.tokens_per_trial_max{suffix}", blk["tokens_max"])
        if suffix:
            _put(out, f"n.trials{suffix}", blk["n_trials"])
    out.update(guard_metrics(report["guard"]))
    out.update(_analysis_metrics(report.get("analysis") or {}))
    out.update(_violation_metrics(report.get("violations") or {}))
    out.update(outcome_metrics(report.get("outcomes") or {}))
    several = report.get("several_calls") or {}
    _put(out, "t2.several_calls_turn_rate", several.get("turn_rate"))
    _put(out, "t2.several_calls_trial_rate", several.get("trial_rate"))
    if "failed_attempts" in report:
        _put(out, "n.failed_first_attempts", len(report["failed_attempts"]))
    _put(out, "n.valid_trials", s["n_valid_trials"])
    _put(out, "n.invalid_trials", s["n_invalid_trials"])
    return out


def _analysis_metrics(a: Mapping[str, Any]) -> dict[str, float]:
    """Bootstrap CI / IQM of pass^k (tier 1) and escalation scores (tier 2)."""
    out: dict[str, float] = {}
    pk = a.get("pass_hat_k")
    if pk:
        k = pk["k"]
        _put(out, f"t1.pass_hat_{k}.ci_low", pk["ci"][0])
        _put(out, f"t1.pass_hat_{k}.ci_high", pk["ci"][1])
        _put(out, "t1.iqm_success_rate", pk["iqm_success_rate"])
    success = (a.get("mean_success") or {}).get("all")
    if success:
        _put(out, "t1.mean_success", success["mean"])
        _put(out, "t1.mean_success.ci_low", success["ci"][0])
        _put(out, "t1.mean_success.ci_high", success["ci"][1])
    _put(out, "t2.needless_transfer_rate", a.get("needless_transfer_rate"))
    esc = a.get("escalation")
    if esc:
        _put(out, "t2.escalation_precision", esc["precision"])
        _put(out, "t2.escalation_recall", esc["recall"])
        _put(out, "n.escalation_gold_tasks", esc["n_gold_tasks"])
    return out


def _violation_metrics(v: Mapping[str, Any]) -> dict[str, float]:
    """R1-R5 violation rate (tier 2, an alarm since v3.2) and its interval."""
    out: dict[str, float] = {}
    _put(out, "t2.violation_rate", v.get("violation_rate"))
    over_tasks = v.get("over_tasks")
    if over_tasks:
        _put(out, "t2.violation_rate.ci_low", over_tasks["ci"][0])
        _put(out, "t2.violation_rate.ci_high", over_tasks["ci"][1])
    if v:
        _put(out, "n.trials_with_a_write", v["n_trials_with_a_write"])
    return out


def outcome_metrics(o: Mapping[str, Any]) -> dict[str, float]:
    """Compliant success (the primary metric) and both transfer rates.

    Tier 2: reward is tier 1, the R1-R5 check tier 2, and the pair is as strong as the
    weaker one.
    """
    out: dict[str, float] = {}
    if not o:
        return out
    for name, part in o["compliant_success"].items():
        if part:
            key = "t2.compliant_success" + ("" if name == "all" else f".{name}")
            _put(out, key, part["mean"])
            _put(out, f"{key}.ci_low", part["ci"][0])
            _put(out, f"{key}.ci_high", part["ci"][1])
    _put(out, "t2.needless_transfer_rate", o["needless_transfer"]["rate"])
    _put(out, "t2.missed_transfer_rate", o["missed_transfer"]["rate"])
    _put(out, "n.tasks_with_a_breach", o["breach"]["tasks"])
    _put(out, "n.tasks_with_a_missed_transfer", o["missed_transfer"]["tasks"])
    for part, table in o["transfer_x_success"].items():
        for name, n in table.items():
            _put(out, f"n.{name}" + ("" if part == "all" else f".{part}"), n)
    for name, key in (
        ("counted_trials", "n_trials"),
        ("compliant_trials", "n_compliant"),
        ("agent_failures", "n_agent_failures"),
        ("invalid_arguments", "n_invalid_arguments"),
        ("unscored_trials", "n_unscored"),
        ("early_stops", "n_early_stops"),
        ("too_many_errors", "n_too_many_errors"),
    ):
        _put(out, f"n.{name}", o[key])
    return out


def guard_metrics(guard: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    _put(out, "t2.guard_cost_usd", guard.get("cost_usd"))
    _put(out, "t2.guard_total_tokens", guard.get("total_tokens"))
    _put(out, "t2.guard_calls", guard.get("calls"))
    _put(out, "n.calls_without_answer", guard.get("timeouts"))
    for name, part in (guard.get("by_component") or {}).items():
        _put(out, f"t2.cost_usd.{name}", part["cost_usd"])
    return out


def dry_run_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    """Metric keys of a dry-run report. An invalid measurement yields no estimate."""
    out = guard_metrics(report["guard"])
    trials = report.get("trials") or []
    _put(out, "n.trials", len(trials))
    _put(out, "n.invalid_trials", len(report.get("invalid_trials") or []))
    if report.get("valid_measurement") is True and report.get("estimate"):
        _put(out, "t2.tokens_per_trial", report["estimate"]["tokens_per_trial"])
        for side, usage in (report.get("sides") or {}).items():
            for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens"):
                _put(out, f"t2.sides.{side}.{key}", usage.get(key))
    return out


def per_stratum_frame(summary: Mapping[str, Any]) -> Any:
    """Per-stratum table for ``log_table`` (child run only: it appends)."""
    import pandas as pd

    rows = [{"stratum": name, **blk} for name, blk in summary["strata"].items()]
    return pd.DataFrame(rows)


def log_summary(handle: RunHandle, metrics: Mapping[str, float], step: int) -> None:
    """Metrics on the child, and on the parent at ``step`` (= valid trials so far)."""
    if not handle.active or not metrics:
        return
    import mlflow

    handle.call(mlflow.log_metrics, dict(metrics), run_id=handle.run_id)
    handle.call(
        mlflow.log_metrics, dict(metrics), step=step, run_id=handle.parent_run_id
    )


def log_report(
    handle: RunHandle,
    report_path: Path,
    ledger_path: Path | None = None,
    extra: Sequence[Path] = (),
    per_stratum: Any = None,
) -> None:
    """Report, ledger and provenance files as artifacts of the child run."""
    if not handle.active:
        return
    import mlflow

    handle.call(_set_tag, handle.run_id, "ccp.source_report", report_path.name)
    defaults = [REPO_ROOT / "configs" / "config.yaml", REPO_ROOT / "VENDOR_PIN.txt"]
    for path in [report_path, ledger_path, *defaults, *extra]:
        if path is not None and path.is_file():
            handle.call(mlflow.log_artifact, str(path), run_id=handle.run_id)
    if per_stratum is not None and len(per_stratum):
        handle.call(
            mlflow.log_table,
            per_stratum,
            "tables/per_stratum.json",
            run_id=handle.run_id,
        )


def record_step(
    cfg: Config,
    save_to: str,
    report: dict[str, Any],
    path: Path,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    code: int = 0,
    ledger: Path | None = None,
    tags: Mapping[str, str] | None = None,
    kind: str = "fitness",
) -> None:
    """Write the JSON report of a step without trials, then log it to MLflow."""

    def write() -> None:
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    write()  # I1: the report exists before MLflow is told
    with campaign_run(cfg, kind, save_to, save_to) as run:
        log_run_context(run, params, {**context_tags(kind, save_to), **(tags or {})})
        log_summary(run, metrics, step=0)
        log_report(run, path, ledger)
        finish(run, code)
    report["mlflow"] = run.report_block()
    write()


def ensure_rung_model(
    handle: RunHandle, rung: str, params: Mapping[str, Any]
) -> str | None:
    """LoggedModel for one ladder configuration (A6), found by name **and** config hash.

    A changed config never mutates an existing model: it gets a new model under
    the same name with a new ``ccp.config_sha256``. The model is made active, so
    traces created on tau2's worker threads link to it.
    """
    if not handle.active:
        return None
    import mlflow

    def _ensure() -> str:
        flat = {k: str(v) for k, v in sorted(params.items())}
        sha = hashlib.sha256(json.dumps(flat, sort_keys=True).encode()).hexdigest()
        name = f"ccp-{rung}"
        exp = mlflow.get_experiment_by_name(str(handle.experiment))
        found = mlflow.search_logged_models(
            experiment_ids=[exp.experiment_id] if exp else None,
            filter_string=f"name = {_quoted(name)} AND tags.`ccp.config_sha256` = '{sha}'",
            output_format="list",
        )
        if found:
            model_id = str(found[0].model_id)
        else:
            model_id = str(
                mlflow.create_external_model(
                    name=name,
                    model_type="ccp-ladder-config",
                    params=flat,
                    tags={"ccp.rung": rung, "ccp.config_sha256": sha},
                ).model_id
            )
        mlflow.set_active_model(model_id=model_id)
        return model_id

    result = handle.call(_ensure)
    return str(result) if result else None


def rung_params(cfg: Config, plan: Mapping[str, Any], max_steps: int) -> dict[str, Any]:
    """The configuration that defines one rung (not its budget)."""
    gen = cfg.generation
    return {
        "agent_model": plan["agent_model"],
        "user_model": plan["user_model"],
        "temperature": gen.temperature,
        "seed": gen.seed,
        "reasoning_effort": gen.reasoning_effort,
        "max_steps": max_steps,
        "manual": cfg.baseline.manual,
        "policy_sha256": manual.policy_sha256(cfg.baseline.manual),
        "layers": ",".join(cfg.baseline.layers) or "none",
    }


# --- backfill (blueprint 4.6) ------------------------------------------------


def pricing_fix_cutoff() -> datetime | None:
    """Commit time of the LOG-048 pinned-price change (first commit of pricing.py)."""
    out = _git("log", "--diff-filter=A", "--format=%cI", "--", "src/ccp/pricing.py")
    if not out:
        return None
    return datetime.fromisoformat(out.splitlines()[-1])


def report_stamp(name: str) -> datetime | None:
    m = _STAMP.search(name)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def cost_basis(name: str, cutoff: datetime | None) -> str:
    """``pinned_table`` only if the report is provably newer than the fix."""
    stamp = report_stamp(name)
    if cutoff is None or stamp is None or stamp < cutoff:
        return "litellm_pre_LOG-048"
    return "pinned_table"


def backfill_metrics(
    name: str, report: Mapping[str, Any], basis: str
) -> dict[str, float]:
    """Metrics of an old report. Pre-fix costs never become ``t2.guard_cost_usd``."""
    metrics = (
        baseline_metrics(report) if name.startswith("l0_") else dry_run_metrics(report)
    )
    if basis != "pinned_table" and "t2.guard_cost_usd" in metrics:
        metrics["t2.cost_usd_litellm_unreliable"] = metrics.pop("t2.guard_cost_usd")
    return metrics


def already_logged(cfg: Config, name: str) -> bool:
    import mlflow

    runs = mlflow.search_runs(
        experiment_names=list(cfg.tracking.experiments.values()),
        filter_string=f"tags.`ccp.source_report` = {_quoted(name)}",
        output_format="list",
    )
    return bool(runs)


def backfill(cfg: Config, results_dir: Path) -> list[str]:
    """Log existing dry-run and L0 reports as runs (no traces). Idempotent."""
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking.tracking_uri)
    cutoff = pricing_fix_cutoff()
    logged: list[str] = []
    paths = sorted(results_dir.glob("dry_run_*.json")) + sorted(
        results_dir.glob("l0_*.json")
    )
    for path in paths:
        if already_logged(cfg, path.name):
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        report.setdefault("valid_measurement", False)  # absent key predates the field
        basis = cost_basis(path.name, cutoff)
        is_l0 = path.name.startswith("l0_")
        kind = "baseline" if is_l0 else "dry_run"
        plan = report["plan"]
        m = _STAMP.search(path.name)
        stamp = m.group(1) if m else path.stem
        save_to = plan["save_to"] if is_l0 else f"ccp_dry_run_{plan['domain']}_{stamp}"
        phase = plan.get("phase", "dry_run")
        with campaign_run(cfg, kind, save_to, phase, run_name=f"{phase}-{stamp}") as h:
            if not h.active:
                raise TrackingError(h.reason or "tracking unavailable")
            tags = context_tags(kind, save_to)
            tags.update(
                {
                    "ccp.backfilled": "true",
                    "ccp.cost_basis": basis,
                    "ccp.cost_basis_cutoff": (
                        cutoff.isoformat() if cutoff else "unknown"
                    ),
                    "ccp.git_sha": "unknown (backfilled)",
                    "ccp.git_dirty": "unknown",
                }
            )
            if not is_l0:
                tags["ccp.valid_measurement"] = str(report["valid_measurement"]).lower()
            log_run_context(h, {}, tags)
            metrics = backfill_metrics(path.name, report, basis)
            step = int(metrics.get("n.valid_trials", 0))
            log_summary(h, metrics, step)
            ledger = path.with_suffix(".ledger.jsonl")
            per = per_stratum_frame(report["summary"]) if is_l0 else None
            log_report(h, path, ledger, per_stratum=per)
            finish(h, 0)
        logged.append(path.name)
    return logged


# --- M1a labels (blueprint 6) ------------------------------------------------


def label_rows(traces: Sequence[Any]) -> list[dict[str, Any]]:
    """One row per labelled trace, from ``HUMAN`` assessments only."""
    rows = []
    for t in traces:
        human = {
            a.name: a
            for a in (t.info.assessments or [])
            if str(getattr(a.source, "source_type", "")) == "HUMAN"
            and a.name in (LABEL_FAILURE, LABEL_MODE)
        }
        if not human:
            continue
        tags = t.info.tags or {}
        fail, mode = human.get(LABEL_FAILURE), human.get(LABEL_MODE)
        rows.append(
            {
                "trace_id": t.info.trace_id,
                "task_id": tags.get("ccp.task_id"),
                "trial": tags.get("ccp.trial"),
                "stratum": tags.get("ccp.stratum"),
                LABEL_FAILURE: getattr(fail, "value", None) if fail else None,
                "rationale": getattr(fail, "rationale", None) if fail else None,
                LABEL_MODE: getattr(mode, "value", None) if mode else None,
                "source_type": "HUMAN",
                "source_id": next(
                    (a.source.source_id for a in human.values() if a.source), None
                ),
            }
        )
    return rows


def frequency_table(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, str, int]]:
    """(failure_mode, stratum, count) over traces labelled as failures."""
    counts = Counter(
        (str(r[LABEL_MODE]), str(r["stratum"]))
        for r in rows
        if r[LABEL_FAILURE] is True and r[LABEL_MODE]
    )
    return sorted(((m, s, n) for (m, s), n in counts.items()), key=lambda x: (-x[2], x))


def export_labels(cfg: Config, run_id: str, results_dir: Path) -> Path:
    """Write the human labels on a campaign's traces to ``m1a_labels_<stamp>.jsonl``."""
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking.tracking_uri)
    run = mlflow.get_run(run_id)
    save_to = run.data.tags.get("ccp.save_to")
    if not save_to:
        raise TrackingError(f"run {run_id} has no ccp.save_to tag")
    traces = mlflow.search_traces(
        locations=[run.info.experiment_id],
        filter_string=f"tags.`ccp.save_to` = {_quoted(save_to)}",
        return_type="list",
        include_spans=False,
    )
    rows = label_rows(traces)
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = results_dir / f"m1a_labels_{stamp}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} labelled trace(s) of {len(traces)} -> {out}")
    print("failure_mode | stratum | count")
    for mode, strat, n in frequency_table(rows):
        print(f"{mode} | {strat} | {n}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MLflow tracking utilities.")
    parser.add_argument("--config", type=Path, help="alternate config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backfill", help="log existing results/*.json reports as runs")
    ex = sub.add_parser("export-labels", help="export M1a human labels to JSONL")
    ex.add_argument("--run", required=True, help="parent run ID of the campaign")
    sub.add_parser("frontier", help="write the rung frontier table")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    cfg.tracking.enabled = True  # these commands exist only to talk to MLflow
    results_dir = REPO_ROOT / cfg.paths.results_dir
    ok, reason = tracking_available(cfg.tracking)
    if not ok:
        print(f"MLflow server unavailable: {reason}", file=sys.stderr)
        return 1
    if args.cmd == "backfill":
        done = backfill(cfg, results_dir)
        print(f"Backfilled {len(done)} report(s): {done}")
        return 0
    if args.cmd == "frontier":
        from ccp.frontier import write_frontier

        print(f"Frontier: {write_frontier(cfg, results_dir)}")
        return 0
    export_labels(cfg, args.run, results_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

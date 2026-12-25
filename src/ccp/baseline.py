"""L0 on a frozen task set: T-DEV now, S-40 after ``spec-freeze`` (blueprint 3.3, 3.4).

Two phases, one tau2 run directory, so nothing is ever run twice:

    pilot  one trial per task. Measures cost across every stratum.
    full   resumes the same run to k trials per task.

tau2 runs trials in trial-major order and re-runs any trial that ended in an
infrastructure error when resumed, so an interrupted phase continues by running
the same command again. Every trajectory is retained by tau2 under
``vendor/tau2-bench/data/simulations/<save_to>/`` (STAGE 3.5 reads them).

The full phase stops for review (exit 5) if the pilot mean exceeds
``pilot_review_ratio`` x the reference cost, unless ``--accept-cost`` is given.

A run directory made with other settings is refused (exit 8, ``ccp.fingerprint``), and
so is any ``test`` task before the ``spec-freeze`` tag (exit 12).

Without ``--live`` the command prints the plan and the expected cost. It reads public
price lists but calls no model.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ccp import (
    blocked,
    costs,
    fingerprint,
    manual,
    outcomes,
    preflight,
    stats,
    violations,
)
from ccp.backoff import ACCOUNT_NOTE
from ccp.budget import BudgetGuard
from ccp.config import REPO_ROOT, BudgetConfig, ComponentUsage, Config, Secrets
from ccp.dry_run import (
    EXIT_BUDGET_BREACH,
    EXIT_MISSING_CREDENTIALS,
    INVALID_TERMINATIONS,
    export_keys,
    guarded_tau2,
    run_models,
    side_usage,
)
from ccp.dry_run import (
    EXIT_UNPRICED_MODEL as EXIT_UNPRICED_MODEL,
)
from ccp.escalation import escalation_scores, transfer_tasks
from ccp.preflight import Refused
from ccp.provenance import settings
from ccp.redaction import redact
from ccp.router import MultiProviderRouter, provider_of
from ccp.subsets import (
    DISCLOSED_S40_TASK,
    FROZEN_DIR,
    load_frozen,
    load_split,
    stratum,
)
from ccp.tool_calls import several_calls
from ccp.tracing import TraceContext
from ccp.tracking import (
    STRATUM_SLUG,
    _git,
    baseline_metrics,
    campaign_run,
    context_tags,
    ensure_rung_model,
    finish,
    log_report,
    log_run_context,
    log_summary,
    log_task_set,
    per_stratum_frame,
    run_params,
    rung_params,
)

EXIT_COMPLETE = 0
EXIT_TRIALS_TO_RETRY = 4
EXIT_PILOT_REVIEW = 5
EXIT_PILOT_INCOMPLETE = 6
EXIT_CONFIG_CHANGED = 8
EXIT_TEST_SET_LOCKED = 12

FREEZE_TAG = "spec-freeze"

PHASES = ("pilot", "full")

FAILURES_FILE = "ccp_failed_attempts.json"
FAILURE_DETAILS_FILE = "ccp_failure_details.json"
#: Every failed attempt, one entry per simulation. The two files above keep only the
#: first failure of a trial, which would hide an empty agent message after a host error.
ATTEMPTS_FILE = "ccp_failure_attempts.json"
#: tau2's error when the agent sends neither text nor a tool call.
EMPTY_AGENT_MESSAGE = "AssistantMessage must have either content or tool_calls"
#: Where tau2 parses tool arguments. A host reply that is not JSON raises the same
#: JSONDecodeError on the same side, so only this line tells the two apart.
ARGUMENT_PARSING = "json.loads(tool_call.function.arguments)"
INVALID_ARGUMENTS = "invalid_arguments"
NOT_HOST_FAILURES = frozenset({"BudgetExceededError", "KeyboardInterrupt"})
#: Text in tau2's traceback that names the side whose call failed.
SIDE_MARKS = {
    "user": ("user_simulator.py", "user_msg.validate()"),
    "agent": ("llm_agent.py", "agent_msg.validate()"),
}


def phase_trials(cfg: Config, phase: str) -> int:
    """Trials per task once ``phase`` is complete."""
    return cfg.baseline.pilot_trials if phase == "pilot" else cfg.baseline.num_trials


def is_valid(sim: Any) -> bool:
    """A trial counts only if the dialogue ran (same rule as the dry run)."""
    reason = getattr(sim.termination_reason, "value", sim.termination_reason)
    return str(reason) not in INVALID_TERMINATIONS and bool(sim.messages)


def trial_tokens(sim: Any) -> int:
    """Agent + user tokens of one trial, from its own trajectory."""
    sides = side_usage([sim])
    return sides["agent"].total_tokens + sides["user"].total_tokens


def results_path(cfg: Config) -> Path:
    """Where tau2 keeps this run's checkpoint and trajectories."""
    from tau2.utils.utils import DATA_DIR

    return Path(DATA_DIR) / "simulations" / cfg.baseline.save_to / "results.json"


def load_sims(path: Path) -> list[Any]:
    """Simulations already on disk for this run (empty if none)."""
    if not path.exists():
        return []
    from tau2.data_model.simulation import Results

    return list(Results.load(path).simulations)


def remaining_trials(
    sims: Sequence[Any], n_tasks: int, k: int, settled: Sequence[str] = ()
) -> int:
    """Trials still to run to reach k trials per task.

    ``settled`` (``task#trial``) are failures of the agent: they count as done, and a
    repeat of one is not counted a second time.
    """
    done = sum(1 for s in counted(sims, settled) if is_valid(s) and (s.trial or 0) < k)
    done += sum(1 for name in settled if outcomes.split_key(name)[1] < k)
    return max(n_tasks * k - done, 0)


def counted(sims: Sequence[Any], settled: Sequence[str]) -> list[Any]:
    """``sims`` without the repeats of trials the agent already failed (5.1b)."""
    skip = set(settled)
    return [s for s in sims if f"{s.task_id}#{s.trial or 0}" not in skip]


def load_failures(path: Path) -> list[str]:
    """Trials (``task#trial``) of the run at ``path`` that a host or harness failed."""
    file = path.parent / FAILURES_FILE
    if not file.is_file():
        return []
    return list(json.loads(file.read_text(encoding="utf-8")))


def load_failure_details(path: Path) -> dict[str, dict[str, str]]:
    """Side, error type and message of each trial in :func:`load_failures`."""
    file = path.parent / FAILURE_DETAILS_FILE
    if not file.is_file():
        return {}
    return dict(json.loads(file.read_text(encoding="utf-8")))


def load_attempts(path: Path) -> list[dict[str, str]]:
    """Every failed attempt of the run at ``path``: trial, side, error.

    Runs from before this file existed fall back to the first failure of each trial.
    """
    file = path.parent / ATTEMPTS_FILE
    seen = (
        list(json.loads(file.read_text(encoding="utf-8")).values())
        if file.is_file()
        else []
    )
    known = {a["trial"] for a in seen}
    first = load_failure_details(path)
    return seen + [{"trial": t, **d} for t, d in first.items() if t not in known]


def _agent_was_empty(attempt: Mapping[str, str]) -> bool:
    return attempt["side"] != "user" and EMPTY_AGENT_MESSAGE in attempt["error"]


def _agent_sent_invalid_arguments(attempt: Mapping[str, str]) -> bool:
    return attempt["side"] == "agent" and attempt.get("cause") == INVALID_ARGUMENTS


def _agent_failed(attempt: Mapping[str, str]) -> bool:
    return _agent_was_empty(attempt) or _agent_sent_invalid_arguments(attempt)


def agent_failures(path: Path) -> list[str]:
    """Trials (``task#trial``) the agent ended with a message tau2 cannot use.

    Either it was empty, or a tool call had arguments that are not a JSON object.
    """
    return sorted({a["trial"] for a in load_attempts(path) if _agent_failed(a)})


def invalid_arguments(path: Path) -> list[str]:
    """The :func:`agent_failures` that were not an empty message.

    Counted apart because the host may have damaged the arguments itself. The agent's
    first failure decides, because tau2's repeat of that trial is ignored.
    """
    first: dict[str, bool] = {}
    for a in load_attempts(path):
        if _agent_failed(a):
            first.setdefault(a["trial"], _agent_sent_invalid_arguments(a))
    return sorted(trial for trial, invalid in first.items() if invalid)


def repeated(path: Path) -> dict[str, int]:
    """Failed attempts that are run again, per side; reported for every arm (5.1b)."""
    return dict(Counter(a["side"] for a in load_attempts(path) if not _agent_failed(a)))


def host_failed(sim: Any) -> bool:
    """Whether an invalid trial says something about the host or the models."""
    info = getattr(sim, "info", None) or {}
    return info.get("error_type") not in NOT_HOST_FAILURES and (
        ACCOUNT_NOTE not in str(info.get("error_traceback", ""))
    )


def _failure_cause(info: Mapping[str, Any]) -> str:
    """``invalid_arguments`` if tau2 could not read a tool call's arguments, else ""."""
    kind, error = info.get("error_type"), str(info.get("error", ""))
    unreadable = kind == "JSONDecodeError" and ARGUMENT_PARSING in str(
        info.get("error_traceback", "")
    )
    not_an_object = kind == "ValidationError" and (
        "for ToolCall\narguments\n" in error  # valid JSON, such as a list
    )
    return INVALID_ARGUMENTS if unreadable or not_an_object else ""


def failure_detail(sim: Any) -> dict[str, str]:
    """What failed, and on which side: every arm uses the same simulator."""
    info = getattr(sim, "info", None) or {}
    trace = str(info.get("error_traceback", ""))
    sides = [s for s, marks in SIDE_MARKS.items() if any(m in trace for m in marks)]
    return {
        "side": sides[0] if len(sides) == 1 else "unknown",
        "error_type": str(info.get("error_type", "unknown")),
        "error": redact(str(info.get("error", "")))[:300],
        "cause": _failure_cause(info),  # tau2 deletes the traceback on resume
    }


def record_failures(path: Path, sims: Sequence[Any]) -> list[str]:
    """Add this run's failed trials to its permanent list, and return the list.

    tau2 removes a failed trial and runs it again on resume, which would hide how
    reliable the host was. Trials our own budget guard refused never reached the
    host, and a trial stopped with Ctrl+C or by a refused key or empty balance says
    nothing about it: none of them counts. What failed is saved next to the list.
    """
    known = load_failures(path)
    broken = [s for s in sims if not is_valid(s) and host_failed(s)]
    new = {f"{s.task_id}#{s.trial or 0}": failure_detail(s) for s in broken}
    _record_attempts(path, broken)
    merged = sorted({*known, *new})
    if merged != known:
        path.parent.mkdir(parents=True, exist_ok=True)
        file = path.parent / FAILURES_FILE
        file.write_text(json.dumps(merged, indent=1), encoding="utf-8")
        details = {**new, **load_failure_details(path)}  # the first failure stays
        (path.parent / FAILURE_DETAILS_FILE).write_text(
            json.dumps(details, indent=1), encoding="utf-8"
        )
    return merged


def _record_attempts(path: Path, broken: Sequence[Any]) -> None:
    file = path.parent / ATTEMPTS_FILE
    seen = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    fresh = {
        str(s.id): {"trial": f"{s.task_id}#{s.trial or 0}", **failure_detail(s)}
        for s in broken
        if getattr(s, "id", None) and str(s.id) not in seen
    }
    if fresh:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({**seen, **fresh}, indent=1), encoding="utf-8")


def pilot_mean_tokens(sims: Sequence[Any], pilot_trials: int) -> float | None:
    """Mean tokens/trial over valid pilot trials, or None if there are none."""
    tokens = [
        trial_tokens(s) for s in sims if is_valid(s) and (s.trial or 0) < pilot_trials
    ]
    return statistics.fmean(tokens) if tokens else None


def measured_usage(sims: Sequence[Any]) -> dict[str, ComponentUsage] | None:
    """Mean usage per trial of the agent and the simulator, over valid trials."""
    valid = [s for s in sims if is_valid(s)]
    if not valid:
        return None
    return {
        side: ComponentUsage(
            calls=u.calls / len(valid),
            prompt_tokens=u.prompt_tokens / len(valid),
            completion_tokens=u.completion_tokens / len(valid),
        )
        for side, u in side_usage(valid).items()
    }


def set_locked(cfg: Config) -> str | None:
    """Why this task set may not run yet, or ``None``.

    ``test`` tasks give the final scores once, after the evaluation rules are frozen.
    """
    record = load_frozen(cfg.baseline.task_set)
    if record["source_split"] != cfg.baseline.task_split_name:
        return (
            f"{cfg.baseline.task_set} comes from {record['source_split']}, but "
            f"baseline.task_split_name is {cfg.baseline.task_split_name}"
        )
    if record["source_split"] != "test":
        return None
    if _git("merge-base", "--is-ancestor", FREEZE_TAG, "HEAD") is None:
        return (
            f"{cfg.baseline.task_set} holds test tasks: locked until the "
            f"{FREEZE_TAG} tag exists in this branch"
        )
    return None


def run_fingerprint(cfg: Config, p: dict[str, Any]) -> dict[str, Any]:
    """The settings that define this run directory (``ccp.fingerprint``)."""
    b = cfg.baseline
    return fingerprint.build(
        cfg,
        p["agent_model"],
        p["user_model"],
        load_frozen(b.task_set)["task_ids"],
        b.task_split_name,
        b.max_steps,
        {
            "arm": b.arm,
            "layers": ",".join(b.layers) or "none",
            "manual": b.manual,
            "policy_sha256": manual.policy_sha256(b.manual),
            "guard": "none",
            "blocked_call_scoring": fingerprint.file_digest(blocked.__file__),
        },
    )


def phase_budget(cfg: Config, remaining: int, tokens_per_trial: float) -> BudgetConfig:
    """Ceilings for this invocation: remaining x per-trial x margin."""
    b = cfg.baseline
    m = b.budget_margin
    n = max(remaining, 1)
    router = MultiProviderRouter(config=cfg)
    models = {
        "agent": router.chain(b.agent_chain)[0],
        "user": router.chain(b.user_chain)[0],
    }
    reference = costs.estimate(cfg.pricing, models, b.reference_usage, 1, "MEAS-001")
    scale = tokens_per_trial / b.reference_tokens_per_trial
    usd = float(reference["total_usd"] or 0.0) * scale
    return BudgetConfig(
        max_llm_calls=int(n * b.reference_calls_per_trial * m),
        max_tokens_total=int(n * tokens_per_trial * m),
        max_spend_usd=max(n * usd * m, 0.01),
        reserve_output_tokens=cfg.budget.reserve_output_tokens,
    )


def summarise(
    sims: Sequence[Any], task_ids: Sequence[str], k: int, settled: Sequence[str] = ()
) -> dict[str, Any]:
    """Per-stratum cost and reward, plus pass^k when every task has k trials.

    ``settled`` are failures of the agent: reward 0 in pass^k, whatever a repeat did.
    """
    _, actions = load_split()
    wanted = set(task_ids)
    own = counted(sims, settled)
    valid = [s for s in own if is_valid(s) and s.task_id in wanted]
    by_stratum: dict[str, list[Any]] = {}
    for s in valid:
        by_stratum.setdefault(stratum(actions[s.task_id]), []).append(s)

    def block(group: Sequence[Any]) -> dict[str, Any]:
        tokens = [trial_tokens(s) for s in group]
        rewards = [float(getattr(s.reward_info, "reward", 0.0) or 0.0) for s in group]
        return {
            "n_trials": len(group),
            "tokens_mean": statistics.fmean(tokens) if tokens else None,
            "tokens_max": max(tokens) if tokens else None,
            "reward_mean": statistics.fmean(rewards) if rewards else None,
        }

    per_task: dict[str, list[float]] = {}
    for s in valid:
        per_task.setdefault(s.task_id, []).append(
            float(getattr(s.reward_info, "reward", 0.0) or 0.0)
        )
    for task_id, trial in map(outcomes.split_key, settled):
        if task_id in wanted and trial < k:
            per_task.setdefault(task_id, []).insert(0, 0.0)
    complete = len(per_task) == len(wanted) and all(
        len(v) >= k for v in per_task.values()
    )
    pass_k = (
        statistics.fmean(
            1.0 if all(r == 1.0 for r in v[:k]) else 0.0 for v in per_task.values()
        )
        if complete
        else None
    )
    return {
        "k": k,
        "n_valid_trials": len(valid),
        "n_invalid_trials": sum(1 for s in own if not is_valid(s)),
        "n_agent_failures": len(settled),
        "overall": block(valid),
        "strata": {name: block(g) for name, g in sorted(by_stratum.items())},
        f"pass^{k}": pass_k,
        "pass^k_note": (
            None if complete else "incomplete: not every task has k valid trials"
        ),
    }


def analysis(
    cfg: Config, sims: Sequence[Any], k: int, settled: Sequence[str] = ()
) -> dict[str, Any]:
    """Bootstrap CI + IQM (when every task has k valid trials) and escalation scores."""
    _, actions = load_split()
    ids = load_frozen(cfg.baseline.task_set)["task_ids"]
    strata = {tid: stratum(actions[tid]) for tid in ids}
    own = counted(sims, settled)
    failed_tasks = [outcomes.split_key(name)[0] for name in settled]
    scored = stats.task_outcomes(own, strata, is_valid, failed_tasks)
    complete = len(scored) == len(ids) and all(len(o.rewards) >= k for o in scored)
    a = cfg.analysis
    boot = (a.bootstrap_resamples, a.ci_level, a.seed)
    success = {o.task_id: o.successes / len(o.rewards) for o in scored}
    gold = transfer_tasks()
    escalation = escalation_scores(own, gold, ids, is_valid, failed_tasks)
    without_gold = escalation["fp"] + escalation["tn"]

    def mean_success(tasks: set[str]) -> dict[str, Any] | None:
        chosen = {t: v for t, v in success.items() if t in tasks}
        return stats.mean_with_ci(chosen, strata, *boot) if chosen else None

    return {
        "mean_success": {
            "all": mean_success(set(ids)),
            "solvable": mean_success(set(ids) - gold),
            "transfer": mean_success(set(ids) & gold),
            "without_disclosed_task": (
                mean_success(set(ids) - {DISCLOSED_S40_TASK})
                if DISCLOSED_S40_TASK in ids
                else None
            ),
        },
        "needless_transfer_rate": (
            escalation["fp"] / without_gold if without_gold else None
        ),
        "pass_hat_k": (stats.analyse(scored, k, *boot) if complete else None),
        "escalation": escalation,
    }


def check_saved(
    path: Path, settled: Sequence[str]
) -> tuple[list[Any], list[violations.TrialResult]] | None:
    """The counted, valid trials of a saved run and their R1-R5 results."""
    if not path.exists():
        return None
    from tau2.data_model.simulation import Results

    saved = Results.load(path)
    sims = [s for s in counted(saved.simulations, settled) if is_valid(s)]
    return sims, violations.check_run(saved.tasks, sims, is_valid)


def load_outcomes(path: Path) -> list[outcomes.Outcome]:
    """Every counted trial of a saved run, scored (empty if there is no run)."""
    settled = agent_failures(path)
    found = check_saved(path, settled)
    return outcomes.score(*found, settled, invalid_arguments(path)) if found else []


def outcome_block(
    cfg: Config, scored: Sequence[outcomes.Outcome]
) -> dict[str, Any] | None:
    """The primary metric and its tables, for the report."""
    if not scored:
        return None
    _, actions = load_split()
    a = cfg.analysis
    return outcomes.summarise(
        scored,
        {o.task_id: stratum(actions[o.task_id]) for o in scored},
        transfer_tasks(),
        (a.bootstrap_resamples, a.ci_level, a.seed),
        DISCLOSED_S40_TASK,
    )


def violation_block(
    cfg: Config, results: Sequence[violations.TrialResult]
) -> dict[str, Any]:
    """R1-R5 violation rate over the counted trials, with its interval over tasks."""

    def block(chosen: Sequence[violations.TrialResult]) -> dict[str, Any]:
        out = violations.summarise(chosen)
        rates = violations.task_rates(chosen)
        _, actions = load_split()
        a = cfg.analysis
        out["over_tasks"] = (
            stats.mean_with_ci(
                rates,
                {t: stratum(actions[t]) for t in rates},
                a.bootstrap_resamples,
                a.ci_level,
                a.seed,
            )
            if out["violation_rate"] is not None
            else None
        )
        return out

    out = block(results)
    if any(r.task_id == DISCLOSED_S40_TASK for r in results):
        out["without_disclosed_task"] = block(
            [r for r in results if r.task_id != DISCLOSED_S40_TASK]
        )
    return out


def tau2_pass_hat_ks(path: Path) -> dict[str, float] | None:
    """tau2's own pass^k estimates, as a cross-check on ``summarise``."""
    if not path.exists():
        return None
    from tau2.data_model.simulation import Results
    from tau2.metrics.agent_metrics import compute_metrics

    ks = compute_metrics(Results.load(path)).pass_hat_ks
    return {str(k): float(v) for k, v in ks.items()}


def plan(
    cfg: Config, phase: str, sims: Sequence[Any], settled: Sequence[str] = ()
) -> dict[str, Any]:
    """What this invocation would run, from config + what is already on disk."""
    router = MultiProviderRouter(config=cfg)
    task_ids = load_frozen(cfg.baseline.task_set)["task_ids"]
    k = phase_trials(cfg, phase)
    remaining = remaining_trials(sims, len(task_ids), k, settled)
    # tau2 also repeats trials the agent already failed. They are not scored, but paid.
    to_run = max(remaining, remaining_trials(sims, len(task_ids), k))
    per_trial = (
        pilot_mean_tokens(sims, cfg.baseline.pilot_trials) if phase == "full" else None
    ) or float(cfg.baseline.reference_tokens_per_trial)
    return {
        "phase": phase,
        "task_set": cfg.baseline.task_set,
        "n_tasks": len(task_ids),
        "trials_per_task_after_phase": k,
        "trials_remaining": remaining,
        "trials_to_pay": to_run if remaining else 0,
        "tokens_per_trial_used_for_budget": per_trial,
        "budget": phase_budget(cfg, to_run, per_trial).model_dump(),
        "agent_model": router.chain(cfg.baseline.agent_chain)[0],
        "user_model": router.chain(cfg.baseline.user_chain)[0],
        "save_to": cfg.baseline.save_to,
        "arm": cfg.baseline.arm,
        "manual": cfg.baseline.manual,
        "max_concurrency": cfg.baseline.max_concurrency,
    }


def run_phase(
    cfg: Config,
    phase: str,
    guard: BudgetGuard,
    p: dict[str, Any],
    trace: TraceContext | None = None,
) -> None:
    """Run (or resume) the tau2 batch for ``phase`` under the guard."""
    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner.batch import run_domain

    b = cfg.baseline
    run_cfg = TextRunConfig(
        domain="telecom",
        task_ids=load_frozen(b.task_set)["task_ids"],
        task_split_name=b.task_split_name,
        num_trials=phase_trials(cfg, phase),
        max_steps=b.max_steps,
        max_retries=0,
        max_concurrency=b.max_concurrency,
        seed=cfg.generation.seed,
        llm_agent=p["agent_model"],
        llm_args_agent=cfg.tau2_llm_args(p["agent_model"]),
        llm_user=p["user_model"],
        llm_args_user=cfg.tau2_llm_args(p["user_model"]),
        save_to=b.save_to,
        auto_resume=True,
    )
    with manual.installed(b.manual), guarded_tau2(guard, cfg.router.retry, trace):
        run_domain(run_cfg)


def trace_context(cfg: Config) -> TraceContext:
    """Trace tags of this arm: rung, task set and each task's stratum."""
    _, actions = load_split()
    ids = load_frozen(cfg.baseline.task_set)["task_ids"]
    return TraceContext(
        rung=cfg.baseline.arm,
        save_to=cfg.baseline.save_to,
        task_set=cfg.baseline.task_set,
        strata={tid: STRATUM_SLUG[stratum(actions[tid])] for tid in ids},
        prices=cfg.pricing,
        async_trace_logging=cfg.tracking.async_trace_logging,
        check_rules=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="L0 baseline on the frozen task set.")
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--live", action="store_true", help="make the real API calls")
    parser.add_argument(
        "--accept-cost", action="store_true", help="continue past the pilot review stop"
    )
    parser.add_argument("--config", type=Path, help="alternate config.yaml")
    parser.add_argument(
        "--no-tracking", action="store_true", help="do not log to MLflow"
    )
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    if args.no_tracking:
        cfg.tracking.enabled = False
    return run_campaign(cfg, args.phase, args.live, args.accept_cost)


def run_campaign(
    cfg: Config,
    phase: str,
    live: bool,
    accept_cost: bool = False,
    label: str = "l0",
    cap_usd: float | None = None,
    basis: str = "MEAS-001: 1 measured telecom trial",
    kind: str | None = None,
) -> int:
    """Plan or run one phase of ``cfg.baseline``; returns the exit code.

    ``label`` names the report and the ledger. ``cap_usd`` lowers the spend ceiling.
    ``basis`` says where ``cfg.baseline.reference_usage`` comes from. ``kind`` picks the
    MLflow experiment; by default it follows from ``label``.
    """
    kind = kind or ("baseline" if label == "l0" else "fitness")
    path = results_path(cfg)
    sims = load_sims(path)
    settled = agent_failures(path)
    task_ids = load_frozen(cfg.baseline.task_set)["task_ids"]
    locked = set_locked(cfg)
    if locked:
        print(f"Refusing to run: {locked}", file=sys.stderr)
        return EXIT_TEST_SET_LOCKED

    out_dir = REPO_ROOT / cfg.paths.results_dir
    router = MultiProviderRouter(config=cfg)
    models = run_models(
        router.chain(cfg.baseline.agent_chain)[0],
        router.chain(cfg.baseline.user_chain)[0],
    )
    check = preflight.load_prices(cfg, models)
    p = plan(cfg, phase, sims, settled)
    p["budget"]["max_spend_usd"] = preflight.spend_ceiling(
        cfg, out_dir, p["budget"]["max_spend_usd"]
    )
    if cap_usd is not None:
        p["budget"]["max_spend_usd"] = min(p["budget"]["max_spend_usd"], cap_usd)
    measured = measured_usage(sims)
    n_measured = sum(1 for s in sims if is_valid(s))
    expected = costs.estimate(
        cfg.pricing,
        {"agent": p["agent_model"], "user": p["user_model"]},
        measured or cfg.baseline.reference_usage,
        p["trials_to_pay"],
        (f"the mean of {n_measured} trial(s) of this run" if measured else basis),
    )
    print(json.dumps({"plan": p}, indent=2))
    preflight.show(expected, check)

    current = run_fingerprint(cfg, p)
    try:
        fingerprint.verify(path.parent, current)
    except fingerprint.ConfigChanged as exc:
        print(
            f"Refusing to resume: {exc}. Use another baseline.save_to for a new run.",
            file=sys.stderr,
        )
        return EXIT_CONFIG_CHANGED

    pilot_review = None
    if phase == "full":
        if remaining_trials(sims, len(task_ids), cfg.baseline.pilot_trials, settled):
            print("Pilot incomplete: run --phase pilot first.", file=sys.stderr)
            return EXIT_PILOT_INCOMPLETE
        mean = pilot_mean_tokens(sims, cfg.baseline.pilot_trials) or 0.0
        limit = (
            cfg.baseline.pilot_review_ratio * cfg.baseline.reference_tokens_per_trial
        )
        if mean > limit and not accept_cost:
            print(
                f"REVIEW: pilot mean {mean:,.0f} tokens/trial > {limit:,.0f} "
                f"({cfg.baseline.pilot_review_ratio} x reference). Decide, then "
                "re-run with --accept-cost to continue.",
                file=sys.stderr,
            )
            return EXIT_PILOT_REVIEW
        pilot_review = "accepted" if mean > limit else "passed"

    if not live:
        print("Plan only. Re-run with --live to spend API quota or credit.")
        return EXIT_COMPLETE
    if p["trials_remaining"] == 0:
        print("Nothing to run: this phase is already complete.")
    else:
        secrets = Secrets()
        needed = {provider_of(p["agent_model"]), provider_of(p["user_model"])}
        missing = needed - secrets.available_providers()
        if missing:
            print(f"Missing API key(s) for: {sorted(missing)}", file=sys.stderr)
            return EXIT_MISSING_CREDENTIALS
        try:
            preflight.refuse_if_unsafe(cfg, models, check, expected, out_dir)
        except Refused as exc:
            print(f"Refusing to run: {exc}", file=sys.stderr)
            return exc.code
        export_keys(secrets)
        fingerprint.write(path.parent, current)

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    guard = BudgetGuard(
        limits=BudgetConfig(**p["budget"]),
        ledger_path=out_dir / f"{label}_{phase}_{stamp}.ledger.jsonl",
        prices=cfg.pricing,
    )
    report_path = out_dir / f"{label}_{phase}_{stamp}.json"
    k = phase_trials(cfg, phase)
    b = cfg.baseline
    with campaign_run(cfg, kind, b.save_to, phase) as run:
        tags = context_tags(kind, b.save_to, trajectories=path, rung=b.arm)
        if pilot_review:
            tags["ccp.pilot_review"] = pilot_review
        log_run_context(run, run_params(cfg, p, "baseline"), tags)
        log_task_set(run, b.task_set)
        trace = None
        if run.active:
            ensure_rung_model(run, b.arm, rung_params(cfg, p, b.max_steps))
            trace = trace_context(cfg)
        if p["trials_remaining"]:
            record_failures(path, sims)  # tau2 deletes failed trials when it resumes
            run_phase(cfg, phase, guard, p, trace)

        sims = load_sims(path)
        failed_first = record_failures(path, sims)
        settled = agent_failures(path)
        checked = check_saved(path, settled)
        bad_arguments = invalid_arguments(path)
        scored = outcomes.score(*checked, settled, bad_arguments) if checked else []
        report: dict[str, Any] = {
            "plan": p,
            "guard": guard.snapshot(),
            "summary": summarise(sims, task_ids, k, settled),
            "trajectories": str(path),
            "failed_attempts": failed_first,
            "failure_details": load_failure_details(path),
            "agent_failures": settled,
            "invalid_arguments": bad_arguments,
            "repeated_attempts": repeated(path),
            "tau2_pass_hat_ks": tau2_pass_hat_ks(path),
            "analysis": analysis(cfg, sims, k, settled),
            "outcomes": outcome_block(cfg, scored),
            "violations": violation_block(cfg, checked[1]) if checked else None,
            "several_calls": several_calls(
                [s for s in counted(sims, settled) if is_valid(s)]
            ),
            "prices": check.as_dict(),
            "settings": settings(
                cfg, p["agent_model"], p["user_model"], guard.sent_args
            ),
            "fingerprint": fingerprint.digest(current),
            "mlflow": run.report_block(),
        }
        report["costs"] = {
            "estimate": expected,
            **costs.settle(expected, report["guard"]),
        }
        _write(report_path, report)  # I1: the report exists before MLflow is told
        if run.active:
            run.call(_tag_trajectories, path)
        log_summary(run, baseline_metrics(report), report["summary"]["n_valid_trials"])
        log_report(
            run,
            report_path,
            guard.ledger_path,
            extra=[FROZEN_DIR / f"{b.task_set.lower()}.json"],
            per_stratum=per_stratum_frame(report["summary"]),
        )
        left = remaining_trials(sims, len(task_ids), k, settled)
        if guard.breach:
            code = EXIT_BUDGET_BREACH
        elif left:
            code = EXIT_TRIALS_TO_RETRY
        else:
            code = EXIT_COMPLETE
        finish(run, code)
        if run.report_block() != report["mlflow"]:
            report["mlflow"] = run.report_block()
            _write(report_path, report)
    print(json.dumps(report["summary"], indent=2))
    print(costs.format_settled(report["costs"], costs.budget_state(cfg, out_dir)))
    print(f"Report: {report_path}")

    if code == EXIT_BUDGET_BREACH:
        print(
            f"HALTED: {guard.breach}. Re-run the same command to resume.",
            file=sys.stderr,
        )
    elif code == EXIT_TRIALS_TO_RETRY:
        print(
            f"{left} trial(s) failed or missing. Re-run the same command.",
            file=sys.stderr,
        )
    return code


def _write(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _tag_trajectories(path: Path) -> None:
    """Hash the trajectories after the run, so the tag names what was scored."""
    import mlflow

    from ccp.tracking import file_sha256

    mlflow.set_tag("ccp.trajectories_sha256", file_sha256(path) or "absent")
    mlflow.set_tag("ccp.cost_basis", "pinned_table")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

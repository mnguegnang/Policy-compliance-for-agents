"""L0 baseline on the frozen task set (blueprint M0 steps 6 and 8).

Two phases, one tau2 run directory, so nothing is ever run twice:

    pilot  one trial per task (24 trials). Measures cost across every stratum.
    full   resumes the same run to k trials per task (96 more for k=5).

tau2 runs trials in trial-major order and re-runs any trial that ended in an
infrastructure error when resumed, so an interrupted phase continues by running
the same command again. Every trajectory is retained by tau2 under
``vendor/tau2-bench/data/simulations/<save_to>/`` (STAGE 3.5 reads them).

The full phase stops for review (exit 5) if the pilot mean exceeds
``pilot_review_ratio`` x the reference cost, unless ``--accept-cost`` is given.

Without ``--live`` the command prints the plan and makes no network call.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from ccp import stats
from ccp.budget import BudgetGuard
from ccp.config import REPO_ROOT, BudgetConfig, Config, Secrets
from ccp.dry_run import (
    EXIT_BUDGET_BREACH,
    EXIT_MISSING_CREDENTIALS,
    EXIT_UNPRICED_MODEL,
    INVALID_TERMINATIONS,
    export_keys,
    guarded_tau2,
    run_models,
    side_usage,
)
from ccp.escalation import escalation_scores, transfer_tasks
from ccp.pricing import PricingError, require_prices
from ccp.router import MultiProviderRouter, provider_of
from ccp.subsets import FROZEN_DIR, load_frozen, load_split, stratum
from ccp.tracing import TraceContext
from ccp.tracking import (
    STRATUM_SLUG,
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

PHASES = ("pilot", "full")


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


def remaining_trials(sims: Sequence[Any], n_tasks: int, k: int) -> int:
    """Trials still to run to reach k valid trials per task."""
    done = sum(1 for s in sims if is_valid(s) and (s.trial or 0) < k)
    return max(n_tasks * k - done, 0)


def pilot_mean_tokens(sims: Sequence[Any], pilot_trials: int) -> float | None:
    """Mean tokens/trial over valid pilot trials, or None if there are none."""
    tokens = [
        trial_tokens(s) for s in sims if is_valid(s) and (s.trial or 0) < pilot_trials
    ]
    return statistics.fmean(tokens) if tokens else None


def phase_budget(cfg: Config, remaining: int, tokens_per_trial: float) -> BudgetConfig:
    """Ceilings for this invocation: remaining x per-trial x margin."""
    b = cfg.baseline
    m = b.budget_margin
    n = max(remaining, 1)
    return BudgetConfig(
        max_llm_calls=int(n * b.reference_calls_per_trial * m),
        max_tokens_total=int(n * tokens_per_trial * m),
        max_spend_usd=max(n * b.reference_cost_per_trial_usd * m, 0.01),
    )


def summarise(sims: Sequence[Any], task_ids: Sequence[str], k: int) -> dict[str, Any]:
    """Per-stratum cost and reward, plus pass^k when every task has k trials."""
    _, actions = load_split()
    wanted = set(task_ids)
    valid = [s for s in sims if is_valid(s) and s.task_id in wanted]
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
        "n_invalid_trials": sum(1 for s in sims if not is_valid(s)),
        "overall": block(valid),
        "strata": {name: block(g) for name, g in sorted(by_stratum.items())},
        f"pass^{k}": pass_k,
        "pass^k_note": (
            None if complete else "incomplete: not every task has k valid trials"
        ),
    }


def analysis(cfg: Config, sims: Sequence[Any], k: int) -> dict[str, Any]:
    """Bootstrap CI + IQM (when every task has k valid trials) and escalation scores."""
    _, actions = load_split()
    ids = load_frozen(cfg.baseline.task_set)["task_ids"]
    strata = {tid: stratum(actions[tid]) for tid in ids}
    outcomes = stats.task_outcomes(sims, strata, is_valid)
    complete = len(outcomes) == len(ids) and all(len(o.rewards) >= k for o in outcomes)
    a = cfg.analysis
    return {
        "pass_hat_k": (
            stats.analyse(outcomes, k, a.bootstrap_resamples, a.ci_level, a.seed)
            if complete
            else None
        ),
        "escalation": escalation_scores(sims, transfer_tasks(), ids, is_valid),
    }


def tau2_pass_hat_ks(path: Path) -> dict[str, float] | None:
    """tau2's own pass^k estimates, as a cross-check on ``summarise``."""
    if not path.exists():
        return None
    from tau2.data_model.simulation import Results
    from tau2.metrics.agent_metrics import compute_metrics

    ks = compute_metrics(Results.load(path)).pass_hat_ks
    return {str(k): float(v) for k, v in ks.items()}


def plan(cfg: Config, phase: str, sims: Sequence[Any]) -> dict[str, Any]:
    """What this invocation would run, from config + what is already on disk."""
    router = MultiProviderRouter(config=cfg)
    task_ids = load_frozen(cfg.baseline.task_set)["task_ids"]
    k = phase_trials(cfg, phase)
    remaining = remaining_trials(sims, len(task_ids), k)
    per_trial = (
        pilot_mean_tokens(sims, cfg.baseline.pilot_trials) if phase == "full" else None
    ) or float(cfg.baseline.reference_tokens_per_trial)
    return {
        "phase": phase,
        "task_set": cfg.baseline.task_set,
        "n_tasks": len(task_ids),
        "trials_per_task_after_phase": k,
        "trials_remaining": remaining,
        "tokens_per_trial_used_for_budget": per_trial,
        "budget": phase_budget(cfg, remaining, per_trial).model_dump(),
        "agent_model": router.chain(cfg.baseline.agent_chain)[0],
        "user_model": router.chain(cfg.baseline.user_chain)[0],
        "save_to": cfg.baseline.save_to,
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
    gen = cfg.generation.tau2_llm_args()
    run_cfg = TextRunConfig(
        domain="telecom",
        task_ids=load_frozen(b.task_set)["task_ids"],
        task_split_name="test",
        num_trials=phase_trials(cfg, phase),
        max_steps=b.max_steps,
        max_retries=0,
        max_concurrency=b.max_concurrency,
        seed=cfg.generation.seed,
        llm_agent=p["agent_model"],
        llm_args_agent=dict(gen),
        llm_user=p["user_model"],
        llm_args_user=dict(gen),
        save_to=b.save_to,
        auto_resume=True,
    )
    with guarded_tau2(guard, cfg.router.retry, trace):
        run_domain(run_cfg)


def trace_context(cfg: Config) -> TraceContext:
    """Trace tags for the L0 campaign: rung, task set and each task's stratum."""
    _, actions = load_split()
    ids = load_frozen(cfg.baseline.task_set)["task_ids"]
    return TraceContext(
        rung="L0",
        save_to=cfg.baseline.save_to,
        task_set=cfg.baseline.task_set,
        strata={tid: STRATUM_SLUG[stratum(actions[tid])] for tid in ids},
        prices=cfg.pricing,
        async_trace_logging=cfg.tracking.async_trace_logging,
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
    path = results_path(cfg)
    sims = load_sims(path)
    task_ids = load_frozen(cfg.baseline.task_set)["task_ids"]
    p = plan(cfg, args.phase, sims)
    print(json.dumps({"plan": p}, indent=2))

    pilot_review = None
    if args.phase == "full":
        if remaining_trials(sims, len(task_ids), cfg.baseline.pilot_trials):
            print("Pilot incomplete: run --phase pilot first.", file=sys.stderr)
            return EXIT_PILOT_INCOMPLETE
        mean = pilot_mean_tokens(sims, cfg.baseline.pilot_trials) or 0.0
        limit = (
            cfg.baseline.pilot_review_ratio * cfg.baseline.reference_tokens_per_trial
        )
        if mean > limit and not args.accept_cost:
            print(
                f"REVIEW: pilot mean {mean:,.0f} tokens/trial > {limit:,.0f} "
                f"({cfg.baseline.pilot_review_ratio} x reference). Decide, then "
                "re-run with --accept-cost to continue.",
                file=sys.stderr,
            )
            return EXIT_PILOT_REVIEW
        pilot_review = "accepted" if mean > limit else "passed"

    if not args.live:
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
            require_prices(cfg.pricing, run_models(p["agent_model"], p["user_model"]))
        except PricingError as exc:
            print(f"Refusing to run: {exc}", file=sys.stderr)
            return EXIT_UNPRICED_MODEL
        export_keys(secrets)

    out_dir = REPO_ROOT / cfg.paths.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    guard = BudgetGuard(
        limits=BudgetConfig(**p["budget"]),
        ledger_path=out_dir / f"l0_{args.phase}_{stamp}.ledger.jsonl",
        prices=cfg.pricing,
    )
    report_path = out_dir / f"l0_{args.phase}_{stamp}.json"
    k = phase_trials(cfg, args.phase)
    b = cfg.baseline
    with campaign_run(cfg, "baseline", b.save_to, args.phase) as run:
        tags = context_tags("baseline", b.save_to, trajectories=path)
        if pilot_review:
            tags["ccp.pilot_review"] = pilot_review
        log_run_context(run, run_params(cfg, p, "baseline"), tags)
        log_task_set(run, b.task_set)
        trace = None
        if run.active:
            ensure_rung_model(run, "L0", rung_params(cfg, p, b.max_steps))
            trace = trace_context(cfg)
        if p["trials_remaining"]:
            run_phase(cfg, args.phase, guard, p, trace)

        sims = load_sims(path)
        report: dict[str, Any] = {
            "plan": p,
            "guard": guard.snapshot(),
            "summary": summarise(sims, task_ids, k),
            "trajectories": str(path),
            "tau2_pass_hat_ks": tau2_pass_hat_ks(path),
            "analysis": analysis(cfg, sims, k),
            "mlflow": run.report_block(),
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
        left = remaining_trials(sims, len(task_ids), k)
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

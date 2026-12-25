"""Single-task dry run and cost estimate (blueprint STAGE 3 steps 2-3, M0).

Runs exactly one tau2 trial with the budget guard installed on tau2's only
text-path LLM entry point, measures tokens on both sides, and extrapolates to
the full S-40 x k run.

Without ``--live`` the command prints the plan and the expected cost. It reads public
price lists but calls no model. The
live call spends the user's free-tier quota, so the user runs it::

    python -m ccp.dry_run --live
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from ccp import blocked, components, costs, manual, preflight
from ccp.backoff import with_account_stop, with_timeout_charge, with_transient_retry
from ccp.budget import BudgetGuard
from ccp.compat import with_standard_tool_calls
from ccp.config import REPO_ROOT, Config, RetryConfig, Secrets
from ccp.preflight import EXIT_UNPRICED_MODEL as EXIT_UNPRICED_MODEL
from ccp.preflight import Refused
from ccp.provenance import settings
from ccp.router import MultiProviderRouter
from ccp.subsets import load_frozen
from ccp.tracing import TraceContext
from ccp.tracking import (
    campaign_run,
    context_tags,
    dry_run_metrics,
    ensure_rung_model,
    finish,
    log_report,
    log_run_context,
    log_summary,
    run_params,
    rung_params,
)

#: Exit code for a run halted by the budget guard (distinct from a crash).
EXIT_BUDGET_BREACH = 2
EXIT_MISSING_CREDENTIALS = 3
EXIT_INVALID_MEASUREMENT = 4

#: Harness failures: the trial never ran as a dialogue, so its tokens measure
#: the crash, not the task (LOG-040). Agent/user errors are real outcomes.
INVALID_TERMINATIONS = frozenset({"infrastructure_error", "unexpected_error"})

_ENV_KEYS = {
    "groq": "GROQ_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "deepinfra": "DEEPINFRA_API_KEY",
}


@dataclass
class SideUsage:
    """Tokens and cost for one side of the dialogue (agent or user simulator)."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def plan(cfg: Config) -> dict[str, Any]:
    """What the dry run will do, without doing it."""
    router = MultiProviderRouter(config=cfg)
    dr = cfg.dry_run
    return {
        "domain": dr.domain,
        "task_set": dr.task_set,
        "task_split_name": dr.task_split_name,
        "task_ids": task_ids(cfg),
        "num_tasks": dr.num_tasks,
        "num_trials": dr.num_trials,
        "max_steps": dr.max_steps,
        "agent_model": router.chain(dr.agent_chain)[0],
        "user_model": router.chain(dr.user_chain)[0],
        "budget": cfg.budget.model_dump(),
    }


def task_ids(cfg: Config) -> list[str] | None:
    """The first ``num_tasks`` tasks of the dry-run set (``None``: tau2 picks)."""
    dr = cfg.dry_run
    if dr.task_ids is not None:
        return list(dr.task_ids)
    if dr.task_set is None:
        return None
    return list(load_frozen(dr.task_set)["task_ids"][: dr.num_tasks])


def run_models(
    agent_model: str, user_model: str, evaluation_type: str = "all"
) -> list[str]:
    """Every model a run can call, for the price check (exit 7).

    tau2's NL-assertion evaluator is called only when the evaluation type
    includes NL assertions; the default (``all``) never calls it.
    """
    models = [agent_model, user_model]
    if "nl_assertions" in evaluation_type:
        from tau2.config import DEFAULT_LLM_NL_ASSERTIONS

        models.append(DEFAULT_LLM_NL_ASSERTIONS)
    return models


def strata_slugs(domain: str) -> dict[str, str]:
    """task_id -> stratum slug for telecom (trace tag ``ccp.stratum``)."""
    if domain != "telecom":
        return {}
    from ccp.subsets import load_split, stratum
    from ccp.tracking import STRATUM_SLUG

    _, actions = load_split()
    return {tid: STRATUM_SLUG[stratum(n)] for tid, n in actions.items()}


def missing_providers(cfg: Config, secrets: Secrets) -> set[str]:
    """Providers the dry run needs but has no key for."""
    p = plan(cfg)
    needed = {p["agent_model"].split("/", 1)[0], p["user_model"].split("/", 1)[0]}
    return needed - secrets.available_providers()


def export_keys(secrets: Secrets) -> None:
    """Expose ``.env`` keys to LiteLLM, which reads ``os.environ``.

    Never overwrites a key already set in the environment.
    """
    values = {
        "groq": secrets.groq_api_key,
        "cerebras": secrets.cerebras_api_key,
        "deepinfra": getattr(secrets, "deepinfra_api_key", None),
    }
    for provider, var in _ENV_KEYS.items():
        secret = values[provider]
        if secret is not None and not os.environ.get(var):
            os.environ[var] = secret.get_secret_value()


@contextmanager
def guarded_tau2(
    guard: BudgetGuard,
    retry: RetryConfig | None = None,
    trace: TraceContext | None = None,
) -> Iterator[None]:
    """Install ``guard`` on ``tau2.utils.llm_utils.completion`` for the block.

    Calls are also adapted to the standard tool-call format (``ccp.compat``)
    and, if ``retry`` is given, retried on transient faults (``ccp.backoff``).
    Order: the guard admits one logical call; retries of it are free 429s, except
    that each try without an answer is charged.
    If ``trace`` is given, each trial becomes one MLflow trace (``ccp.tracing``);
    the LLM span is outermost, so a refused call is still recorded.

    Trials are scored without calls that were blocked before they ran (``ccp.blocked``).

    Every text-path tau2 LLM call (agent, user simulator, NL-assertion
    evaluator) goes through ``llm_utils.generate``, which calls this name.
    """
    from tau2.utils import llm_utils

    from ccp import tracing

    original = llm_utils.completion
    inner = with_timeout_charge(with_standard_tool_calls(original), guard)
    if trace is not None:
        inner = tracing.count_attempts(inner)
    if retry is not None:
        inner = with_transient_retry(
            inner,
            retry,
            on_exhausted=lambda exc, attempts: guard.halt(
                f"provider still failing after {attempts} attempts "
                f"({type(exc).__name__}); re-run later to resume"
            ),
        )
    outer = guard.wrap(with_account_stop(inner, guard.halt))
    if trace is not None:
        outer = tracing.traced_completion(outer, trace, guard)
    llm_utils.completion = outer
    try:
        with blocked.scoring(), components.installed():
            with tracing.installed(trace) if trace is not None else nullcontext():
                yield
    finally:
        llm_utils.completion = original


def side_usage(simulations: Sequence[Any]) -> dict[str, SideUsage]:
    """Split measured usage by dialogue side from tau2 trajectories.

    ``assistant`` messages are the agent's, ``user`` messages the simulator's.
    Tool messages carry no LLM usage.
    """
    sides = {"agent": SideUsage(), "user": SideUsage()}
    role_to_side = {"assistant": "agent", "user": "user"}
    for sim in simulations:
        for msg in sim.messages or []:
            side = role_to_side.get(str(getattr(msg, "role", "")))
            usage = getattr(msg, "usage", None)
            if side is None or not usage:
                continue
            s = sides[side]
            s.calls += 1
            s.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            s.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            s.cost_usd += float(getattr(msg, "cost", 0.0) or 0.0)
    return sides


def estimate(
    tokens_per_trial: float, cost_per_trial: float, cfg: Config
) -> dict[str, Any]:
    """Extrapolate one measured trial to the full run."""
    dr = cfg.dry_run
    n = dr.full_run_tasks * dr.full_run_trials
    return {
        "full_run_trials": n,
        "tokens_per_trial": tokens_per_trial,
        "full_run_tokens": tokens_per_trial * n,
        "full_run_cost_usd_list_price": cost_per_trial * n,
        "shrink_trigger_tokens_per_trial": dr.shrink_trigger_tokens_per_trial,
        "shrink_trigger_fired": tokens_per_trial > dr.shrink_trigger_tokens_per_trial,
    }


def run_live(
    cfg: Config,
    guard: BudgetGuard,
    save_to: str,
    trace: TraceContext | None = None,
) -> list[Any]:
    """Execute the tau2 dry run under the guard. Returns tau2 simulations."""
    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner.batch import run_domain

    p = plan(cfg)
    dr = cfg.dry_run
    run_cfg = TextRunConfig(
        domain=dr.domain,
        task_split_name=dr.task_split_name,
        task_ids=p["task_ids"],
        num_tasks=None if p["task_ids"] else dr.num_tasks,
        num_trials=dr.num_trials,
        max_steps=dr.max_steps,
        max_retries=dr.max_retries,
        max_concurrency=1,
        seed=cfg.generation.seed,
        llm_agent=p["agent_model"],
        llm_args_agent=cfg.tau2_llm_args(p["agent_model"]),
        llm_user=p["user_model"],
        llm_args_user=cfg.tau2_llm_args(p["user_model"]),
        save_to=save_to,
    )
    with (
        manual.installed(cfg.baseline.manual),
        guarded_tau2(guard, cfg.router.retry, trace),
    ):
        results = run_domain(run_cfg)
    return list(results.simulations)


def invalid_trials(simulations: Sequence[Any]) -> list[str]:
    """Task IDs of trials that cannot count as a cost measurement."""
    bad = []
    for s in simulations:
        reason = getattr(s.termination_reason, "value", s.termination_reason)
        if str(reason) in INVALID_TERMINATIONS or not s.messages:
            bad.append(str(s.task_id))
    return bad


def summarise(
    simulations: Sequence[Any], guard: BudgetGuard, cfg: Config
) -> dict[str, Any]:
    """Build the dry-run report from trajectories and the guard's counters."""
    sides = side_usage(simulations)
    invalid = invalid_trials(simulations)
    valid = bool(simulations) and not invalid
    n_trials = max(len(simulations), 1)
    trial_tokens = guard.total_tokens / n_trials
    trial_cost = guard.cost_usd / n_trials
    return {
        "plan": plan(cfg),
        "guard": guard.snapshot(),
        "sides": {
            k: {**asdict(v), "total_tokens": v.total_tokens} for k, v in sides.items()
        },
        "trials": [
            {
                "task_id": s.task_id,
                "termination_reason": str(s.termination_reason),
                "reward": getattr(s.reward_info, "reward", None),
                "duration_s": s.duration,
                "num_messages": len(s.messages or []),
            }
            for s in simulations
        ],
        "valid_measurement": valid,
        "invalid_trials": invalid,
        "estimate": estimate(trial_tokens, trial_cost, cfg) if valid else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="make the real API call")
    parser.add_argument("--domain", help="override dry_run.domain (e.g. mock)")
    parser.add_argument("--config", type=Path, help="alternate config.yaml")
    parser.add_argument(
        "--no-tracking", action="store_true", help="do not log to MLflow"
    )
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    if args.no_tracking:
        cfg.tracking.enabled = False
    if args.domain:
        cfg.dry_run.domain = args.domain
        if args.domain != "telecom":
            cfg.dry_run.task_split_name = None
            cfg.dry_run.task_set = None
    return run_once(cfg, args.live)


def run_once(
    cfg: Config,
    live: bool,
    label: str = "dry_run",
    kind: str | None = None,
    basis: str = "MEAS-001: 1 measured telecom trial",
) -> int:
    """One measured trial. ``label`` names the report and the ledger.

    ``kind`` picks the MLflow experiment; by default it follows from ``label``. ``basis``
    says where ``cfg.baseline.reference_usage`` comes from.
    """
    kind = kind or ("dry_run" if label == "dry_run" else "fitness")
    arm = cfg.baseline.arm
    out_dir = REPO_ROOT / cfg.paths.results_dir
    p = plan(cfg)
    models = run_models(p["agent_model"], p["user_model"])
    check = preflight.load_prices(cfg, models)
    expected = costs.estimate(
        cfg.pricing,
        {"agent": p["agent_model"], "user": p["user_model"]},
        cfg.baseline.reference_usage,
        cfg.dry_run.num_tasks * cfg.dry_run.num_trials,
        basis,
    )
    print(json.dumps({"plan": p}, indent=2))
    preflight.show(expected, check)
    if not live:
        print("Plan only. Re-run with --live to spend API quota or credit.")
        return 0

    secrets = Secrets()
    missing = missing_providers(cfg, secrets)
    if missing:
        print(f"Missing API key(s) for: {sorted(missing)}", file=sys.stderr)
        return EXIT_MISSING_CREDENTIALS
    try:
        preflight.refuse_if_unsafe(cfg, models, check, expected, out_dir)
    except Refused as exc:
        print(f"Refusing to run: {exc}", file=sys.stderr)
        return exc.code
    export_keys(secrets)
    cfg.budget.max_spend_usd = preflight.spend_ceiling(
        cfg, out_dir, cfg.budget.max_spend_usd
    )

    out_dir.mkdir(parents=True, exist_ok=True)  # a crash before call 1 still reports
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    guard = BudgetGuard(
        limits=cfg.budget,
        ledger_path=out_dir / f"{label}_{stamp}.ledger.jsonl",
        prices=cfg.pricing,
    )
    save_to = f"ccp_{label}_{cfg.dry_run.domain}_{stamp}"
    report_path = out_dir / f"{label}_{stamp}.json"
    with campaign_run(cfg, kind, save_to, "dry_run") as run:
        log_run_context(
            run, run_params(cfg, p, "dry_run"), context_tags(kind, save_to, rung=arm)
        )
        trace = None
        if run.active:
            ensure_rung_model(run, arm, rung_params(cfg, p, cfg.dry_run.max_steps))
            trace = TraceContext(
                rung=arm,
                save_to=save_to,
                strata=strata_slugs(cfg.dry_run.domain),
                prices=cfg.pricing,
                async_trace_logging=cfg.tracking.async_trace_logging,
                check_rules=cfg.dry_run.domain == "telecom",
            )
        simulations = run_live(cfg, guard, save_to, trace)
        report = summarise(simulations, guard, cfg)
        report["save_to"] = save_to
        report["prices"] = check.as_dict()
        report["costs"] = {
            "estimate": expected,
            **costs.settle(expected, report["guard"]),
        }
        report["settings"] = settings(
            cfg, p["agent_model"], p["user_model"], guard.sent_args
        )
        report["mlflow"] = run.report_block()
        _write(report_path, report)  # I1: the report exists before MLflow is told
        run.call(_tag_measurement, report)
        log_summary(run, dry_run_metrics(report), step=len(simulations))
        log_report(run, report_path, guard.ledger_path)
        code = _exit_code(guard, report)
        finish(run, code)
        if run.report_block() != report["mlflow"]:
            report["mlflow"] = run.report_block()
            _write(report_path, report)
    print(json.dumps(report["estimate"], indent=2))
    print(costs.format_settled(report["costs"], costs.budget_state(cfg, out_dir)))
    print(f"Report: {report_path}")
    if code == EXIT_BUDGET_BREACH:
        print(f"HALTED by budget guard: {guard.breach}", file=sys.stderr)
    elif code == EXIT_INVALID_MEASUREMENT:
        print(
            f"NOT A MEASUREMENT: harness failure in {report['invalid_trials']}. "
            "See the tau2 results.json for the error.",
            file=sys.stderr,
        )
    return code


def _write(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _tag_measurement(report: dict[str, Any]) -> None:
    import mlflow

    mlflow.set_tags(
        {
            "ccp.valid_measurement": str(report["valid_measurement"]).lower(),
            "ccp.cost_basis": "pinned_table",
        }
    )


def _exit_code(guard: BudgetGuard, report: dict[str, Any]) -> int:
    if guard.breach:
        return EXIT_BUDGET_BREACH
    if not report["valid_measurement"]:
        return EXIT_INVALID_MEASUREMENT
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

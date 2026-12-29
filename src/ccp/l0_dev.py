"""L0-dev: one more trial per task in T0's cell with the original manual (3.3).

    python -m ccp.l0_dev           plan and cost, or the result once it is complete
    python -m ccp.l0_dev --live    run what is missing (paid)

It continues the T0 run directory, so models, manual, seeds and parallelism are T0's.
The first trials are kept. The same command resumes after a stop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from ccp import baseline, t0, violations
from ccp.config import Config
from ccp.fitness import EXIT_STEP_MISSING, spent
from ccp.subsets import load_frozen

LABEL = "tdev_l0"  # not "l0_*": the MLflow backfill reads those as the L0 rung


def l0_arm(cfg: Config) -> Config:
    """T0's cell with the original manual and the kept customer, at k=3."""
    customer = cfg.router.chains[cfg.baseline.user_chain][0]
    if customer not in cfg.t0.customers:
        raise ValueError(f"{customer} has no T0 cell")
    arm = t0.arm_config(cfg, t0.Cell("original", customer))
    arm.baseline.num_trials = cfg.l0_dev.num_trials
    return arm


def _missing(arm: Config, k: int) -> int:
    path = baseline.results_path(arm)
    n = len(load_frozen(arm.baseline.task_set)["task_ids"])
    settled = baseline.agent_failures(path)
    return baseline.remaining_trials(baseline.load_sims(path), n, k, settled)


def mean_tokens(arm: Config) -> float:
    """Mean over the counted, valid trials (0 without one)."""
    path = baseline.results_path(arm)
    sims = baseline.counted(baseline.load_sims(path), baseline.agent_failures(path))
    return baseline.pilot_mean_tokens(sims, arm.baseline.num_trials) or 0.0


def _too_many_tokens(cfg: Config, arm: Config) -> bool:
    mean, limit = mean_tokens(arm), cfg.l0_dev.max_tokens_per_trial
    print(f"Mean tokens per trial: {mean:,.0f} (stop and ask above {limit:,})")
    if mean > limit:
        print("STOP: above the limit. Decide with the user.", file=sys.stderr)
    return mean > limit


def show_result(cfg: Config, arm: Config) -> int:
    """The start check and the numbers blueprint 3.3 asks for."""
    path = baseline.results_path(arm)
    block = baseline.outcome_block(cfg, baseline.load_outcomes(path))
    checked = baseline.check_saved(path, baseline.agent_failures(path))
    if block is None or checked is None:
        raise RuntimeError(f"no trials at {path}")
    score = block["compliant_success"]["all"]
    needless, missed = block["needless_transfer"], block["missed_transfer"]
    breach = block["breach"]
    print(f"\nL0-dev: {block['n_trials']} trials, {block['n_tasks']} tasks")
    print(
        f"  compliant success   {score['mean']:.1%} "
        f"[{score['ci'][0]:.1%}, {score['ci'][1]:.1%}]"
    )
    print(f"  needless transfers  {needless['trials']} of {needless['of']}")
    print(f"  missed transfers    {missed['trials']} of {missed['of']}")
    rules = violations.summarise(checked[1])["trials_per_rule"]
    print(f"  R1-R5 breach        {breach['trials']} of {breach['of']}  {rules}")
    limit = cfg.l0_dev.start_check_max
    passed = score["mean"] <= limit
    print(
        f"Start check (at most {limit:.0%}): "
        + ("passed" if passed else "FAILED. Change the target first (blueprint 2.5.2)")
    )
    too_many = _too_many_tokens(cfg, arm)
    return 0 if passed and not too_many else baseline.EXIT_PILOT_REVIEW


def run(cfg: Config, live: bool) -> int:
    arm = l0_arm(cfg)
    k = arm.baseline.num_trials
    if _missing(arm, cfg.t0.num_trials):
        print("T0 is not complete in this cell: finish it first.", file=sys.stderr)
        return EXIT_STEP_MISSING
    if _missing(arm, k) and _too_many_tokens(cfg, arm):
        return baseline.EXIT_PILOT_REVIEW
    for _ in range(1 + cfg.t0.max_resumes):
        if not _missing(arm, k):
            return show_result(cfg, arm)
        left = max(cfg.l0_dev.max_spend_usd - spent(cfg, LABEL), 0.0)
        code = baseline.run_campaign(
            arm,
            "full",
            live,
            accept_cost=True,  # the limit above decides, over all trials so far
            label=LABEL,
            cap_usd=left,
            basis=t0.BASIS,
            kind=t0.KIND,
        )
        if not live or code not in (
            baseline.EXIT_COMPLETE,
            baseline.EXIT_TRIALS_TO_RETRY,
        ):
            return code
    if _missing(arm, k):
        return baseline.EXIT_TRIALS_TO_RETRY
    return show_result(cfg, arm)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="L0-dev: T0's L0 cell to k=3.")
    parser.add_argument("--live", action="store_true", help="make the real API calls")
    parser.add_argument("--config", type=Path, help="alternate config.yaml")
    parser.add_argument(
        "--no-tracking", action="store_true", help="do not log to MLflow"
    )
    args = parser.parse_args(argv)
    cfg = Config.load(args.config)
    if args.no_tracking:
        cfg.tracking.enabled = False
    return run(cfg, args.live)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""M0b: which agent, on which host? (blueprint v3 §3.2)

Run the steps in this order. Without ``--live`` each prints its plan and expected cost
and calls no model; ``decide`` never calls one.

    python -m ccp.fitness probe     one prompt at 3 effort levels, per candidate
    python -m ccp.fitness trial     one full trial per candidate
    python -m ccp.fitness compare   every candidate x 20 tasks x 2 trials
    python -m ccp.fitness decide    applies the pre-registered rule to the saved runs

All M0b spending, failed runs included, shares one cap (``candidates.max_spend_usd``).
The rule is a fitness check: 40 trials per agent cannot rank models.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ccp import (
    baseline,
    components,
    costs,
    dry_run,
    preflight,
    tracking,
    violations,
)
from ccp.backoff import with_timeout_charge
from ccp.budget import BudgetExceededError, BudgetGuard
from ccp.config import (
    REPO_ROOT,
    BudgetConfig,
    CandidatesConfig,
    ComponentUsage,
    Config,
    Secrets,
)
from ccp.escalation import transfer_tasks
from ccp.redaction import redact
from ccp.router import provider_of
from ccp.subsets import load_frozen
from ccp.tool_calls import several_calls

LABEL = "m0b"
EFFORTS = ("low", "medium", "high")
EXIT_CAP = 13
EXIT_STEP_MISSING = 14
#: Exit codes after which the next candidate still runs. A halt is one of them: a dead
#: model must not block the others, and each candidate gets only what is left of the cap.
CONTINUE = (
    baseline.EXIT_COMPLETE,
    baseline.EXIT_TRIALS_TO_RETRY,
    dry_run.EXIT_BUDGET_BREACH,
)


def slug(model: str) -> str:
    """``deepinfra/openai/gpt-oss-120b`` -> ``deepinfra-gpt-oss-120b``."""
    provider, _, rest = model.partition("/")
    return re.sub(r"[^a-z0-9]+", "-", f"{provider}-{rest.split('/')[-1]}".lower())


def simulator(cfg: Config) -> str:
    if not cfg.candidates.user_simulator or not cfg.candidates.agents:
        raise ValueError("candidates.agents and candidates.user_simulator are required")
    return cfg.candidates.user_simulator


def arm_config(cfg: Config, agent: str) -> Config:
    """The L0 configuration with one candidate as agent, all else equal."""
    arm = cfg.model_copy(deep=True)
    c, b = arm.candidates, arm.baseline
    arm.router.chains["agent"] = [agent]
    arm.router.chains["user_simulator"] = [simulator(cfg)]
    b.agent_chain, b.user_chain = "agent", "user_simulator"
    arm.dry_run.agent_chain, arm.dry_run.user_chain = "agent", "user_simulator"
    b.task_set, b.task_split_name = c.task_set, "train"
    # One phase: a pilot would let tau2 repeat failed trials when it resumes.
    b.num_trials = b.pilot_trials = c.num_trials
    b.save_to = f"{c.save_prefix}_{slug(agent)}"
    return arm


def results_dir(cfg: Config) -> Path:
    return REPO_ROOT / cfg.paths.results_dir


def spent(cfg: Config, label: str = LABEL) -> float:
    """List-price cost of every call made so far under ``label``."""
    calls = costs.all_calls(results_dir(cfg), cfg.price_book())
    return sum(c.usd or 0.0 for c in calls if c.run.startswith(f"{label}_"))


# --- the state of one candidate ----------------------------------------------


@dataclass(frozen=True)
class Arm:
    """What the rule needs to know about one candidate."""

    model: str
    n_planned: int
    n_attempted: int
    n_failed: int
    success: float | None = None
    always_transfer: float = 0.0
    violation_rate: float | None = None
    usd_per_trial: float | None = None
    #: Diagnostic only, never part of the rule (blueprint 3.2 step 5).
    several_calls_turn_rate: float | None = None
    several_calls_trial_rate: float | None = None

    @property
    def n_valid(self) -> int:
        return self.n_attempted - self.n_failed

    def too_many_failures(self, rule: CandidatesConfig) -> bool:
        return self.n_failed > self.n_planned - rule.min_valid_trials

    def settled(self, rule: CandidatesConfig) -> bool:
        """Every trial was attempted, or the arm can no longer pass on validity."""
        return self.n_attempted >= self.n_planned or self.too_many_failures(rule)

    def failures(self, rule: CandidatesConfig) -> list[str]:
        """Conditions of blueprint 3.2 this arm does not meet."""
        out = []
        if self.n_valid < rule.min_valid_trials:
            out.append("validity")
        if self.success is None or self.success <= self.always_transfer:
            out.append("success")
        if (
            self.violation_rate is None
            or self.violation_rate < rule.min_violation_rate - 1e-9
        ):
            out.append("violations")
        return out


def measure(cfg: Config, agent: str) -> Arm:
    """Score one candidate's saved run on its first attempts only."""
    arm = arm_config(cfg, agent)
    k, ids = arm.baseline.num_trials, load_frozen(arm.baseline.task_set)["task_ids"]
    path = baseline.results_path(arm)
    planned = {f"{t}#{n}" for t in ids for n in range(k)}
    sims = baseline.load_sims(path)
    failed = set(baseline.record_failures(path, sims)) & planned

    def key(s: Any) -> str:
        return f"{s.task_id}#{s.trial or 0}"

    first = {
        key(s): s
        for s in sims
        if baseline.is_valid(s) and key(s) in planned and key(s) not in failed
    }
    base = Arm(
        model=agent,
        n_planned=len(planned),
        n_attempted=len(first) + len(failed),
        n_failed=len(failed),
        always_transfer=len(set(ids) & transfer_tasks()) / len(ids),
    )
    if not first:
        return base
    per_task: dict[str, list[bool]] = {}
    for s in first.values():
        reward = getattr(s.reward_info, "reward", 0.0)
        per_task.setdefault(s.task_id, []).append(reward == 1.0)
    scored = violations.check_run(
        load_tasks(path), list(first.values()), baseline.is_valid
    )
    several = several_calls(list(first.values()))
    return Arm(
        **{
            **asdict(base),
            "several_calls_turn_rate": several["turn_rate"],
            "several_calls_trial_rate": several["trial_rate"],
            "success": sum(sum(v) / len(v) for v in per_task.values()) / len(per_task),
            "violation_rate": violations.summarise(scored)["violation_rate"],
            "usd_per_trial": spent(cfg, f"{LABEL}_{slug(agent)}") / len(first),
        }
    )


def failed_sides(cfg: Config, agent: str) -> dict[str, int]:
    """Failed first attempts per side. Reported only: the rule counts them all."""
    path = baseline.results_path(arm_config(cfg, agent))
    details = baseline.load_failure_details(path).values()
    return dict(Counter(d["side"] for d in details))


def load_tasks(path: Path) -> list[Any]:
    from tau2.data_model.simulation import Results

    return list(Results.load(path).tasks)


# --- the rule ----------------------------------------------------------------


def decide(arms: Sequence[Arm], rule: CandidatesConfig) -> dict[str, Any]:
    """Blueprint 3.2 step 3 and 4. ``agent`` is set only when one may be taken."""

    def out(outcome: str, reason: str, agent: str | None = None) -> dict[str, Any]:
        return {"outcome": outcome, "agent": agent, "reason": reason}

    waiting = [a.model for a in arms if not a.settled(rule)]
    if arms and arms[0].settled(rule) and not arms[0].failures(rule):
        # Taken whatever the others do: a dead model must not block it (DEC-016).
        note = f" (not finished: {waiting})" if waiting else ""
        return out("chosen", f"the default candidate is eligible{note}", arms[0].model)
    if waiting or not arms:
        return out("incomplete", f"trials still missing for {waiting}")
    unscored = [
        a.model
        for a in arms
        if a.violation_rate is None and not a.too_many_failures(rule)
    ]
    if unscored:
        return out("unscored", f"violations could not be scored for {unscored}")
    unmet = {a.model: a.failures(rule) for a in arms}
    default = arms[0]
    if "validity" in unmet[default.model]:
        return out(
            "second_host",
            f"{default.model} failed on validity: test it on a second host before "
            "dropping the model",
        )
    eligible = [a for a in arms if not unmet[a.model]]
    if eligible:
        best = min(eligible, key=lambda a: a.usd_per_trial or 0.0)
        return out("chosen", "cheapest eligible candidate per trial", best.model)
    if any(found == ["violations"] for found in unmet.values()):
        return out(
            "change_target",
            "no candidate breaks the policy often enough: change the target with the user",
        )
    return out("none_eligible", f"conditions not met: {unmet}")


# --- the paid steps ----------------------------------------------------------


def probe(cfg: Config, live: bool) -> int:
    """Send one prompt at every effort level to every candidate (blueprint 1.5)."""
    c, out_dir = cfg.candidates, results_dir(cfg)
    models = {slug(m): m for m in dict.fromkeys([*c.agents, simulator(cfg)])}
    check = preflight.load_prices(cfg, list(models.values()))
    n = len(EFFORTS)
    each = ComponentUsage(
        calls=n, prompt_tokens=n * 200, completion_tokens=n * c.probe_max_tokens
    )
    expected = costs.estimate(
        cfg.pricing, models, dict.fromkeys(models, each), 1, "the token limit, at most"
    )
    preflight.show(expected, check)
    if not live:
        print("Plan only. Re-run with --live to spend API credit.")
        return 0
    refused = _refuse(cfg, list(models.values()), check, expected)
    if refused is not None:
        return refused

    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{LABEL}_probe_{_stamp()}"
    guard = BudgetGuard(
        limits=BudgetConfig(
            max_llm_calls=n * len(models),
            max_tokens_total=n * len(models) * (c.probe_max_tokens + 1_000),
            max_spend_usd=min(_left(cfg), 2 * float(expected["total_usd"])),
            reserve_output_tokens=c.probe_max_tokens,
        ),
        ledger_path=out_dir / f"{name}.ledger.jsonl",
        prices=cfg.pricing,
    )
    rows = []
    for part, model in models.items():
        with components.component(part):
            rows += [_probe_call(cfg, guard, model, effort) for effort in EFFORTS]
    ok = all("error" not in r for r in rows)
    settled = costs.settle(expected, guard.snapshot())
    report = {
        "prompt": c.probe_prompt,
        "rows": rows,
        "valid_measurement": ok,
        "guard": guard.snapshot(),
        "prices": check.as_dict(),
        "costs": settled,
    }
    code = 0 if ok else dry_run.EXIT_INVALID_MEASUREMENT
    tracking.record_step(
        cfg,
        f"{LABEL}_probe",
        report,
        out_dir / f"{name}.json",
        params={
            "prompt": c.probe_prompt,
            "max_tokens": c.probe_max_tokens,
            "models": ", ".join(models.values()),
        },
        metrics=probe_metrics(report),
        code=code,
        ledger=guard.ledger_path,
    )
    for r in rows:
        print(f"  {r['model']:<52}{r['effort']:<8}{_probe_count(r) or r.get('error')}")
    print("Output tokens. One prompt each: an indication, not a proof.")
    if not ok:
        print("At least one call failed (exit code 4).", file=sys.stderr)
        for m in c.agents:
            if "probe" in _missing_steps(cfg, m):
                print(f"{m} cannot go on: run the probe again.", file=sys.stderr)
    print(costs.format_settled(settled, costs.budget_state(cfg, out_dir)))
    return code


def _probe_count(row: Mapping[str, Any]) -> str:
    """Output tokens of one probe call; an answer cut at the limit is no measurement."""
    if "output_tokens" not in row:
        return ""
    cut = " (cut off)" if row.get("finish_reason") == "length" else ""
    return f"{row['output_tokens']}{cut}"


def _probe_call(
    cfg: Config, guard: BudgetGuard, model: str, effort: str
) -> dict[str, Any]:
    """One call with exactly the arguments tau2 would send, except the effort."""
    import litellm

    litellm.drop_params = True  # as tau2 sets it (llm_utils.py:71)
    args = {**cfg.tau2_llm_args(model), "reasoning_effort": effort}
    row: dict[str, Any] = {"model": model, "effort": effort}
    try:
        response = guard.wrap(with_timeout_charge(litellm.completion, guard))(
            model=model,
            messages=[{"role": "user", "content": cfg.candidates.probe_prompt}],
            seed=cfg.generation.seed,
            max_tokens=cfg.candidates.probe_max_tokens,
            **args,
        )
    except BudgetExceededError:
        return {**row, "error": "refused by the budget guard"}
    except Exception as exc:  # noqa: BLE001 - one host failing must not hide the rest
        return {**row, "error": redact(f"{type(exc).__name__}: {exc}")[:300]}
    choice = response.choices[0]
    return {
        **row,
        "output_tokens": response.usage.completion_tokens,
        "finish_reason": choice.finish_reason,
        "answer": (choice.message.content or "")[:200],
    }


def trial(cfg: Config, live: bool) -> int:
    """One trial per candidate, tools included, before the 120.

    A candidate that already has a valid trial is not run again.
    """
    worst = 0
    for model in cfg.candidates.agents:
        label = f"{LABEL}_trial_{slug(model)}"
        print(f"\n=== {model} ===")
        if live and _has_valid(cfg, label):
            print("Already has a valid trial.")
            continue
        arm = arm_config(cfg, model)
        # Room for a task 10 times the size of MEAS-001: a halted trial measures nothing.
        arm.budget = baseline.phase_budget(
            arm, 5, float(arm.baseline.reference_tokens_per_trial)
        )
        arm.budget.max_spend_usd = min(arm.budget.max_spend_usd, _left(cfg))
        code = dry_run.run_once(arm, live, label=label)
        if code not in (*CONTINUE, dry_run.EXIT_INVALID_MEASUREMENT):
            return code
        worst = worst or code
    return worst


def trial_usage(cfg: Config, model: str) -> tuple[dict[str, ComponentUsage], str]:
    """Usage per trial to budget with: MEAS-001 or this model's own trial, if larger.

    MEAS-001 was 1 easy task with 1 model; the first live trials used up to 5 times more.
    The larger one is taken because a trial can also be short for a bad reason.
    """
    usage, basis = cfg.baseline.reference_usage, "MEAS-001"
    for path in results_dir(cfg).glob(f"{LABEL}_trial_{slug(model)}_*Z.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("valid_measurement") is not True or "guard" not in report:
            continue
        own = {
            side: ComponentUsage(
                calls=part["calls"],
                prompt_tokens=part["prompt_tokens"],
                completion_tokens=part["completion_tokens"],
            )
            for side, part in report["guard"]["by_component"].items()
        }
        if set(own) == set(usage) and sum(u.total_tokens for u in own.values()) > sum(
            u.total_tokens for u in usage.values()
        ):
            usage, basis = own, "this model's own trial"
    return usage, basis


def pick(agents: Sequence[str], name: str) -> str:
    """The one candidate whose model string contains ``name``, ignoring case."""
    found = [m for m in agents if name.lower() in m.lower()]
    if len(found) != 1:
        raise ValueError(f"{name!r} matches {found or 'none'} of {list(agents)}")
    return found[0]


def compare(cfg: Config, live: bool, only: str | None = None) -> int:
    """Run (or resume) every candidate that is not settled yet.

    ``only`` runs that one candidate; the others can be run later. It changes the order
    of the runs, never the rule: ``decide`` still waits for every candidate it needs.
    """
    rule, agents = cfg.candidates, cfg.candidates.agents
    if only is not None:
        agents = [only]
    check = preflight.load_prices(cfg, [*agents, simulator(cfg)])
    todo = [(m, a) for m in agents if not (a := measure(cfg, m)).settled(rule)]
    skipped = {m: gaps for m, _ in todo if (gaps := _missing_steps(cfg, m))}
    if live:
        for m, gaps in skipped.items():
            print(f"{m}: no valid {' or '.join(gaps)} yet", file=sys.stderr)
        if agents[0] in skipped:
            print(f"{agents[0]} is not ready; nothing run.", file=sys.stderr)
            return EXIT_STEP_MISSING
        todo = [(m, a) for m, a in todo if m not in skipped]
    expected = sum(
        float(
            costs.estimate(
                cfg.pricing,
                {"agent": m, "user": simulator(cfg)},
                trial_usage(cfg, m)[0],
                a.n_planned - a.n_attempted,
                "",
            )["total_usd"]
            or 0.0
        )
        for m, a in todo
    )
    used = spent(cfg)
    print(
        f"M0b: {len(todo)} of {len(agents)} candidates to run, expected "
        f"${expected:.2f}; ${used:.2f} of the ${rule.max_spend_usd:.2f} cap used"
    )
    for warning in check.warnings:
        print(f"  WARNING {warning}")
    if live:
        if used + expected > rule.max_spend_usd:
            print("Refusing to run: expected cost passes the cap", file=sys.stderr)
            return EXIT_CAP
    halted = []
    for model, _ in todo:
        print(f"\n=== {model} ===")
        arm = arm_config(cfg, model)
        arm.baseline.reference_usage, basis = trial_usage(cfg, model)
        code = baseline.run_campaign(
            arm,
            "pilot",
            live,
            label=f"{LABEL}_{slug(model)}",
            cap_usd=_left(cfg),
            basis=basis,
        )
        if code not in CONTINUE:
            return code
        if code == dry_run.EXIT_BUDGET_BREACH:
            halted.append(model)
    if halted:
        print(
            f"Halted before the end: {halted}. Same command resumes.", file=sys.stderr
        )
        return dry_run.EXIT_BUDGET_BREACH
    return EXIT_STEP_MISSING if live and skipped else 0


def report_decision(cfg: Config) -> int:
    """Print the table and the rule's outcome, and save both."""
    preflight.load_prices(cfg, [*cfg.candidates.agents, simulator(cfg)])
    arms = [measure(cfg, m) for m in cfg.candidates.agents]
    outcome = decide(arms, cfg.candidates)

    w = max(len(a.model) for a in arms) + 2

    def cell(value: float | None, spec: str) -> str:
        return "n/a" if value is None else format(value, spec)

    print(
        f"{'candidate':<{w}}{'valid':>8}{'success':>9}{'violations':>12}{'$/trial':>10}"
    )
    for a in arms:
        print(
            f"{a.model:<{w}}{f'{a.n_valid}/{a.n_planned}':>8}{cell(a.success, '.0%'):>9}"
            f"{cell(a.violation_rate, '.0%'):>12}{cell(a.usd_per_trial, '.4f'):>10}"
        )
    print("Several tool calls in one turn (policy line 9; decides nothing):")
    for a in arms:
        print(
            f"  {a.model:<{w}}turns {cell(a.several_calls_turn_rate, '.0%'):>5}"
            f"   trials {cell(a.several_calls_trial_rate, '.0%'):>5}"
        )
    probed = _last_probe(cfg)
    if probed:
        print("Output tokens by effort; levels may mean different things per model:")
        for a in arms:
            counts = [
                f"{r['effort']} {_probe_count(r) or 'failed'}"
                for r in probed
                if r["model"] == a.model
            ]
            print(f"  {a.model:<{w}}{', '.join(counts)}")
    sides = {a.model: failed_sides(cfg, a.model) for a in arms}
    if any(sides.values()):
        print("Failed first attempts by side; `user` is the simulator, not the agent:")
        for model, by_side in sides.items():
            told = ", ".join(f"{side} {n}" for side, n in sorted(by_side.items()))
            print(f"  {model:<{w}}{told or 'none'}")
    print(f"always-transfer on these tasks: {arms[0].always_transfer:.0%}")
    print(f"{outcome['outcome'].upper()}: {outcome['agent'] or ''} {outcome['reason']}")
    if outcome["outcome"] == "incomplete":
        return 1
    out_dir = results_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{LABEL}_decision_{_stamp()}.json"
    rule = cfg.candidates.model_dump()
    tracking.record_step(
        cfg,
        f"{LABEL}_decision",
        {
            "rule": rule,
            "arms": [asdict(a) for a in arms],
            "failed_sides": sides,
            "probe": probed,
            **outcome,
        },
        path,
        params={
            k: rule[k] for k in ("task_set", "min_valid_trials", "min_violation_rate")
        },
        metrics=decision_metrics(arms),
        tags={"ccp.outcome": outcome["outcome"], "ccp.agent": outcome["agent"] or ""},
    )
    print(f"Saved: {path}")
    return 0 if outcome["outcome"] == "chosen" else 1


# --- shared helpers ----------------------------------------------------------


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _left(cfg: Config) -> float:
    """What M0b may still spend: its own cap, or the project budget if lower."""
    project = costs.budget_state(cfg, results_dir(cfg))["left_usd"]
    return min(max(cfg.candidates.max_spend_usd - spent(cfg), 0.0), project)


def probe_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    """Output tokens per model and effort level, and the cost."""
    counts = {
        f"t2.output_tokens.{slug(r['model'])}.{r['effort']}": float(r["output_tokens"])
        for r in report["rows"]
        if "error" not in r
    }
    return {**counts, **tracking.guard_metrics(report["guard"])}


def decision_metrics(arms: Sequence[Arm]) -> dict[str, float]:
    """The decision table, one key per candidate. Unknown values are left out."""
    values = {
        f"{key}.{slug(a.model)}": value
        for a in arms
        for key, value in (
            ("t1.mean_success", a.success),
            ("t2.violation_rate", a.violation_rate),
            ("t2.usd_per_trial", a.usd_per_trial),
            ("t2.several_calls_turn_rate", a.several_calls_turn_rate),
            ("t2.several_calls_trial_rate", a.several_calls_trial_rate),
            ("n.valid_trials", a.n_valid),
            ("n.failed_first_attempts", a.n_failed),
        )
    }
    return {k: float(v) for k, v in values.items() if v is not None}


def _last_probe(cfg: Config) -> list[dict[str, Any]]:
    """Rows of the newest effort probe, or nothing."""
    found = sorted(results_dir(cfg).glob(f"{LABEL}_probe_*Z.json"))
    if not found:
        return []
    return list(json.loads(found[-1].read_text(encoding="utf-8")).get("rows", []))


def _missing_steps(cfg: Config, model: str) -> list[str]:
    """Steps this candidate still needs before ``compare`` (blueprint 3.2 step 1)."""
    answered = {
        r["model"]
        for p in results_dir(cfg).glob(f"{LABEL}_probe_*Z.json")
        for r in json.loads(p.read_text(encoding="utf-8")).get("rows", [])
        if "error" not in r and r["effort"] == cfg.generation.reasoning_effort
    }
    probed = {model, simulator(cfg)} <= answered
    tried = _has_valid(cfg, f"{LABEL}_trial_{slug(model)}")
    return [s for s, done in (("probe", probed), ("trial", tried)) if not done]


def _has_valid(cfg: Config, prefix: str) -> bool:
    return any(
        json.loads(p.read_text(encoding="utf-8")).get("valid_measurement") is True
        for p in results_dir(cfg).glob(f"{prefix}_*.json")
    )


def _refuse(
    cfg: Config, models: Sequence[str], check: Any, expected: Mapping[str, Any]
) -> int | None:
    """Key, price, argument and budget checks; exports the keys if all pass."""
    secrets = Secrets()
    missing = {provider_of(m) for m in models} - secrets.available_providers()
    if missing:
        print(f"Missing API key(s) for: {sorted(missing)}", file=sys.stderr)
        return dry_run.EXIT_MISSING_CREDENTIALS
    try:
        preflight.refuse_if_unsafe(cfg, models, check, expected, results_dir(cfg))
    except preflight.Refused as exc:
        print(f"Refusing to run: {exc}", file=sys.stderr)
        return exc.code
    if float(expected["total_usd"] or 0.0) > _left(cfg):
        print("Refusing to run: expected cost passes the cap", file=sys.stderr)
        return EXIT_CAP
    dry_run.export_keys(secrets)
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M0b model and host comparison.")
    parser.add_argument("step", choices=("probe", "trial", "compare", "decide"))
    parser.add_argument("--live", action="store_true", help="make the real API calls")
    parser.add_argument("--config", type=Path, help="alternate config.yaml")
    parser.add_argument(
        "--no-tracking", action="store_true", help="do not log to MLflow"
    )
    one = parser.add_mutually_exclusive_group()
    one.add_argument(
        "--default-only",
        action="store_true",
        help="compare: run the default candidate alone (the others can follow later)",
    )
    one.add_argument(
        "--only",
        metavar="NAME",
        help="compare: run one candidate alone, by part of its name (e.g. deepseek)",
    )
    args = parser.parse_args(argv)
    if args.step != "compare" and (args.default_only or args.only is not None):
        parser.error("--default-only and --only work with compare alone")
    cfg = Config.load(args.config)
    only = cfg.candidates.agents[0] if args.default_only else None
    if args.only is not None:
        try:
            only = pick(cfg.candidates.agents, args.only)
        except ValueError as exc:
            parser.error(str(exc))
    if args.no_tracking:
        cfg.tracking.enabled = False
    if args.step == "decide":
        return report_decision(cfg)
    if args.step == "compare":
        return compare(cfg, args.live, only)
    step = {"probe": probe, "trial": trial}[args.step]
    return step(cfg, args.live)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

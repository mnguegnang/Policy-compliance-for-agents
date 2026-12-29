"""T0: is it the manual, or our simulated customer? (blueprint v3.2 §3.2a, W16)

Two manuals x two customers, the same agent, tasks and seeds. Run the steps in order.
Without ``--live`` nothing is paid for; ``plan`` and ``decide`` never call a model.

    python -m ccp.t0 plan      cells, trials, cost, time
    python -m ccp.t0 smoke     1 unscored trial per cell: does the new customer work?
    python -m ccp.t0 run       all cells with 1 trial per task, then all with 2
    python -m ccp.t0 decide    the rule fixed in the blueprint, on the saved trials

All T0 spending, smoke and failed trials included, shares ``t0.max_spend_usd``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ccp import baseline, costs, dry_run, manual, outcomes, preflight, tracking
from ccp.config import REPO_ROOT, Config
from ccp.escalation import transfer_tasks
from ccp.fitness import EXIT_CAP, EXIT_STEP_MISSING, slug, spent
from ccp.manual import ManualVersion
from ccp.outcomes import Outcome
from ccp.subsets import load_frozen, load_split, stratum
from ccp.tool_calls import calls_with_results

LABEL = "t0"
KIND = "t0"
MANUALS: tuple[ManualVersion, ...] = ("original", "corrected")
ANSWERS = "answers.csv"
NO_TOOL = "it never ran a tool on the phone"
BASIS = "M0b means per trial, cache discount included"
_EPS = 1e-9


@dataclass(frozen=True)
class Cell:
    manual: ManualVersion
    customer: str

    @property
    def name(self) -> str:
        return f"{self.manual}_{slug(self.customer)}"


def cells(cfg: Config) -> list[Cell]:
    if not cfg.t0.agent or len(cfg.t0.customers) != 2:
        raise ValueError("t0.agent and exactly two t0.customers are required")
    return [Cell(m, c) for m in MANUALS for c in cfg.t0.customers]


def arm_config(cfg: Config, cell: Cell) -> Config:
    """The configuration of one cell; cells differ in manual and customer only."""
    t, arm = cfg.t0, cfg.model_copy(deep=True)
    b = arm.baseline
    arm.router.chains["agent"] = [t.agent]
    arm.router.chains["user_simulator"] = [cell.customer]
    for part in (b, arm.dry_run):
        part.agent_chain, part.user_chain = "agent", "user_simulator"
        part.task_set, part.task_split_name = t.task_set, "train"
    b.num_trials, b.pilot_trials = t.num_trials, 1
    b.max_concurrency, b.budget_margin = t.max_concurrency, t.budget_margin
    b.save_to = f"{t.save_prefix}_{cell.name}"
    b.arm, b.manual = f"T0-{cell.name}", cell.manual
    if t.agent_usage is None or cell.customer not in t.customer_usage:
        raise ValueError(f"t0 usage per trial is missing for {cell.customer}")
    b.reference_usage = {
        "agent": t.agent_usage,
        "user": t.customer_usage[cell.customer],
    }
    return arm


def results_dir(cfg: Config) -> Path:
    return REPO_ROOT / cfg.paths.results_dir


def _left(cfg: Config) -> float:
    """What T0 may still spend: its own cap, or the project budget if lower."""
    project = costs.budget_state(cfg, results_dir(cfg))["left_usd"]
    return min(max(cfg.t0.max_spend_usd - spent(cfg, LABEL), 0.0), project)


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _remaining(arm: Config, k: int) -> int:
    path = baseline.results_path(arm)
    n = len(load_frozen(arm.baseline.task_set)["task_ids"])
    return baseline.remaining_trials(
        baseline.load_sims(path), n, k, baseline.agent_failures(path)
    )


def _usd(cfg: Config, arm: Config, customer: str, trials: int) -> float:
    models = {"agent": cfg.t0.agent, "user": customer}
    use = arm.baseline.reference_usage
    return float(costs.estimate(cfg.pricing, models, use, trials, "")["total_usd"] or 0)


# --- plan --------------------------------------------------------------------


def show_plan(cfg: Config) -> float:
    """Print what is left to run and what it should cost; returns the cost."""
    t = cfg.t0
    check = preflight.load_prices(cfg, [t.agent, *t.customers])
    n_tasks = len(load_frozen(t.task_set)["task_ids"])
    print(
        f"T0: {len(MANUALS)} manuals x {len(t.customers)} customers x {n_tasks} tasks"
    )
    print(
        f"    ({t.task_set}) x {t.num_trials} trials. Agent in every cell: {t.agent}\n"
    )
    print(f"  {'manual':<11}{'customer':<48}{'left to run':>12}{'cost':>9}")
    total, trials = 0.0, 0
    for cell in cells(cfg):
        arm = arm_config(cfg, cell)
        left = _remaining(arm, t.num_trials)
        usd = _usd(cfg, arm, cell.customer, left)
        total, trials = total + usd, trials + left
        print(f"  {cell.manual:<11}{cell.customer:<48}{left:>12}{f'${usd:.2f}':>9}")
    print(f"  {'total':<59}{trials:>12}{f'${total:.2f}':>9}\n")
    for version in MANUALS:
        print(f"  policy {version:<10} sha256 {manual.policy_sha256(version)[:16]}")
    lo, hi = (trials * s / 3600 for s in t.seconds_per_trial)
    print(
        f"  time: about {lo:.1f} to {hi:.1f} h one trial at a time; "
        f"{lo / t.max_concurrency:.1f} to {hi / t.max_concurrency:.1f} h at best with "
        f"{t.max_concurrency} in parallel"
    )
    print(
        "  cost basis: M0b means with their cache discount; DeepSeek as customer is an "
        "assumption until smoke"
    )
    print(
        f"  cap ${t.max_spend_usd:.2f} for all of T0, ${spent(cfg, LABEL):.4f} used, "
        f"${_left(cfg):.2f} left"
    )
    for q in check.warnings:
        print(f"  WARNING {q}")
    for q in check.blocked:
        print(f"  STOP    {q}")
    return total


# --- smoke -------------------------------------------------------------------


def smoke_tasks(cfg: Config) -> list[str]:
    """Solvable tasks of middle length: the customer has to use the phone's tools."""
    _, actions = load_split()
    gold = transfer_tasks()
    ids = load_frozen(cfg.t0.task_set)["task_ids"]
    return [t for t in ids if t not in gold and stratum(actions[t]) == "4-6"]


def customer_check(sim: Any) -> dict[str, Any]:
    """What the simulated customer did in one conversation."""
    said = [
        str(m.content).strip()
        for m in sim.messages or []
        if str(m.role) == "user" and getattr(m, "content", None)
    ]
    calls = [p for p in calls_with_results(sim.messages) if p.role == "user"]
    return {
        "texts": sum(bool(t.replace(outcomes.STOP, "").strip()) for t in said),
        "tools_run": sum(p.result is not None and not p.failed for p in calls),
        "tools_failed": sum(p.failed for p in calls),
        "ended_by": getattr(sim.termination_reason, "value", sim.termination_reason),
        "said": said,
    }


def smoke_checks(cfg: Config, cell: Cell) -> list[dict[str, Any]]:
    """Checks of this cell's valid smoke trials, oldest first."""
    out = []
    for path in sorted(results_dir(cfg).glob(f"{LABEL}_smoke_{cell.name}_*Z.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("valid_measurement") is not True:
            continue
        arm = arm_config(cfg, cell)
        arm.baseline.save_to = report["save_to"]
        for sim in baseline.load_sims(baseline.results_path(arm)):
            out.append({**customer_check(sim), "save_to": report["save_to"]})
    return out


def customer_works(cfg: Config, customer: str) -> list[str]:
    """What smoke has not shown yet for this customer; empty means it works."""
    gaps, tools = [], 0
    for cell in cells(cfg):
        if cell.customer != customer:
            continue
        done = smoke_checks(cfg, cell)
        tools += sum(c["tools_run"] for c in done)
        if not any(c["texts"] for c in done):
            gaps.append(f"no valid conversation with the {cell.manual} manual")
    if not gaps and not tools:
        gaps.append(NO_TOOL)
    return gaps


def smoke_todo(cfg: Config) -> list[Cell]:
    """Cells without a valid conversation, or both cells of a customer whose
    conversations never used the phone."""
    todo = []
    for cell in cells(cfg):
        talked = any(c["texts"] for c in smoke_checks(cfg, cell))
        gaps = customer_works(cfg, cell.customer)
        if gaps and (not talked or gaps == [NO_TOOL]):
            todo.append(cell)
    return todo


def smoke(cfg: Config, live: bool) -> int:
    """One unscored trial per cell. A customer already shown to work is not run again."""
    tasks = smoke_tasks(cfg)
    todo = smoke_todo(cfg)
    print(f"Smoke: {len(todo)} trial(s) to run")
    worst = 0
    for cell in todo:
        arm = arm_config(cfg, cell)
        # The same task again would mostly repeat the same conversation.
        arm.dry_run.task_ids = [tasks[len(smoke_checks(cfg, cell)) % len(tasks)]]
        print(f"\n=== smoke: {cell.manual} manual, customer {cell.customer} ===")
        preflight.load_prices(arm, [cfg.t0.agent, cell.customer])
        arm.budget = baseline.phase_budget(
            arm, 1, float(arm.baseline.reference_tokens_per_trial)
        )
        arm.budget.max_spend_usd = min(arm.budget.max_spend_usd, _left(cfg))
        code = dry_run.run_once(
            arm, live, label=f"{LABEL}_smoke_{cell.name}", kind=KIND, basis=BASIS
        )
        if code not in (
            0,
            dry_run.EXIT_BUDGET_BREACH,
            dry_run.EXIT_INVALID_MEASUREMENT,
        ):
            return code
        worst = worst or code
    if not live:
        return 0
    print("\nDOES THE SIMULATED CUSTOMER WORK?")
    for customer in cfg.t0.customers:
        gaps = customer_works(cfg, customer)
        print(f"  {customer}: {'yes' if not gaps else 'NOT SHOWN: ' + '; '.join(gaps)}")
        for cell in cells(cfg):
            for c in smoke_checks(cfg, cell) if cell.customer == customer else []:
                print(
                    f"    {cell.manual}: {c['texts']} messages, {c['tools_run']} phone "
                    f"tools run, {c['tools_failed']} failed, ended by {c['ended_by']}"
                )
                for text in c["said"]:
                    print(f"      | {' '.join(text.split())[:150]}")
        if gaps:
            worst = worst or dry_run.EXIT_INVALID_MEASUREMENT
    print("Read the lines above: do they sound like a customer, not like support?")
    return worst


# --- run ---------------------------------------------------------------------


def concurrency_used(cfg: Config) -> set[int]:
    """Parallel trials in the scored runs so far; it must be one value (W13)."""
    return {
        json.loads(p.read_text(encoding="utf-8"))["plan"]["max_concurrency"]
        for cell in cells(cfg)
        for p in results_dir(cfg).glob(f"{LABEL}_{cell.name}_*Z.json")
    }


def run(cfg: Config, live: bool) -> int:
    """Every cell with 1 trial per task, then every cell with the rest.

    In passes, so that a stop at the cap leaves the cells comparable.
    """
    expected = show_plan(cfg)
    if not live:
        print("Plan only. Re-run with --live to spend API credit.")
        return 0
    for customer in cfg.t0.customers:
        gaps = customer_works(cfg, customer)
        if gaps:
            print(f"{customer}: {'; '.join(gaps)}. Run smoke first.", file=sys.stderr)
            return EXIT_STEP_MISSING
    used = concurrency_used(cfg) - {cfg.t0.max_concurrency}
    if used:
        print(
            f"Refusing to run: earlier cells ran {sorted(used)} trial(s) in parallel, "
            f"the config says {cfg.t0.max_concurrency}",
            file=sys.stderr,
        )
        return baseline.EXIT_CONFIG_CHANGED
    if expected > _left(cfg):
        print("Refusing to run: expected cost passes the cap", file=sys.stderr)
        return EXIT_CAP
    for phase, k in (("pilot", 1), ("full", cfg.t0.num_trials)):
        missing = {}
        for cell in cells(cfg):
            arm = arm_config(cfg, cell)
            for _ in range(1 + cfg.t0.max_resumes):
                if not _remaining(arm, k):
                    break
                print(f"\n=== {cell.name}: to {k} trial(s) per task ===")
                code = baseline.run_campaign(
                    arm,
                    phase,
                    live,
                    accept_cost=True,  # the shared cap decides, not a pilot review
                    label=f"{LABEL}_{cell.name}",
                    cap_usd=_left(cfg),
                    basis=BASIS,
                    kind=KIND,
                )
                if code not in (
                    baseline.EXIT_COMPLETE,
                    baseline.EXIT_TRIALS_TO_RETRY,
                ):
                    return code
            if left := _remaining(arm, k):
                missing[cell.name] = left
        if missing:
            print(
                f"Trials still missing: {missing}. The same command goes on.",
                file=sys.stderr,
            )
            return baseline.EXIT_TRIALS_TO_RETRY
    print("All cells are complete. Next: python -m ccp.t0 decide")
    return 0


# --- the rule ----------------------------------------------------------------


@dataclass(frozen=True)
class Score:
    """The two numbers of one cell that the rule reads."""

    compliant_success: float
    needless_rate: float


Scores = Mapping[tuple[ManualVersion, str], Score]


def customer_effect(scores: Scores, customers: Sequence[str]) -> float:
    """Second customer minus first, averaged over the two manuals."""
    first, second = customers
    return sum(
        scores[m, second].compliant_success - scores[m, first].compliant_success
        for m in MANUALS
    ) / len(MANUALS)


def rule(
    scores: Scores, cfg: Config, errors: Mapping[str, int] | None = None
) -> dict[str, Any]:
    """Blueprint 3.2a, "Decide, in this order".

    ``errors`` is the user's count of customer errors per customer, once it exists.
    """
    t, (first, second) = cfg.t0, cfg.t0.customers
    effect = customer_effect(scores, t.customers)
    out: dict[str, Any] = {"customer_effect": effect, "customer_errors": errors}
    if abs(effect) < t.customer_effect - _EPS:
        kept = first
    elif errors is None:
        return {**out, "outcome": "read_conversations", "customer": None}
    else:
        kept = second if errors[second] < errors[first] else first
    change = (
        scores["corrected", kept].compliant_success
        - scores["original", kept].compliant_success
    )
    needless = scores["corrected", kept].needless_rate
    out |= {"customer": kept, "wording_effect": change}
    if change <= -t.wording_drop + _EPS:
        return {**out, "outcome": "ask_user"}
    out["needless_rate"] = needless
    if needless <= t.needless_limit + _EPS:
        return {**out, "outcome": "K-T0"}
    return {**out, "outcome": "build_guard"}


MEANING = {
    "incomplete": "no solvable task has a trial in all four cells yet",
    "read_conversations": "the customer changes the result by 10 points or more: read "
    "the 20 conversations, fill in the answers, then run decide again",
    "ask_user": "the corrected manual lowers compliant success by 10 points or more: "
    "stop and decide with the user",
    "K-T0": "needless transfers are at 30% or less with the corrected manual: do not "
    "build the transfer guard",
    "build_guard": "needless transfers stay above 30% with the corrected manual: build "
    "the placebo and the guard",
}


# --- reading conversations ---------------------------------------------------


def reading_dir(cfg: Config) -> Path:
    return results_dir(cfg) / f"{LABEL}_reading"


def _answers(folder: Path) -> dict[str, str]:
    """The form as saved; empty without a file.

    Spreadsheets change the separator, add a byte-order mark and turn 01 into 1.
    """
    if not (folder / ANSWERS).is_file():
        return {}
    lines = (folder / ANSWERS).read_text(encoding="utf-8-sig").splitlines()
    sep = ";" if lines and ";" in lines[0] else ","
    return {
        r[0].strip().zfill(2): " ".join(r[1:]).strip().lower()
        for r in csv.reader(lines[1:], delimiter=sep)
        if r
    }


def read_answers(cfg: Config) -> dict[str, int] | None:
    """Customer errors per customer, or ``None`` until every row says yes or no."""
    folder = reading_dir(cfg)
    rows = _answers(folder)
    if not rows:
        return None
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    if set(rows) != set(key) or not set(rows.values()) <= {"yes", "no"}:
        return None
    return {
        c: sum(rows[n] == "yes" for n in key if key[n]["customer"] == c)
        for c in cfg.t0.customers
    }


def write_reading(
    cfg: Config, sims: Mapping[str, Sequence[Any]], tasks: Mapping[str, Any]
) -> None:
    """20 conversations without model names or results, a form, and the key.

    Never rewritten once anything is filled in, whatever it says.
    """
    folder, t = reading_dir(cfg), cfg.t0
    if any(_answers(folder).values()):
        return
    rng = random.Random(cfg.generation.seed)  # nosec B311 - a fixed draw, not a secret
    drawn: list[tuple[str, Any]] = []
    for customer in t.customers:
        pool = sorted(sims[customer], key=lambda s: (str(s.task_id), s.trial or 0))
        drawn += [
            (customer, s)
            for s in rng.sample(pool, min(t.readings_per_customer, len(pool)))
        ]
    rng.shuffle(drawn)
    folder.mkdir(parents=True, exist_ok=True)
    text = [
        "# T0: did the customer make the task impossible?\n",
        "For each conversation write `yes` or `no` in `answers.csv`. `yes` means: the "
        "customer made an error after which the agent could not solve the task (wrong "
        "information, a refused or invented step, leaving too early). Errors of the "
        "agent do not count. Do not open `key.json` before you have finished.\n",
    ]
    key = {}
    for i, (customer, s) in enumerate(drawn, 1):
        number = f"{i:02d}"
        key[number] = {"customer": customer, "task": f"{s.task_id}#{s.trial or 0}"}
        text += [
            f"\n## Conversation {number}\n",
            f"What the customer was told:\n\n```\n{tasks[str(s.task_id)].user_scenario}\n```\n",
            _transcript(s),
        ]
    (folder / "conversations.md").write_text("\n".join(text), encoding="utf-8")
    (folder / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    with open(folder / ANSWERS, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["conversation", "customer_error"])
        writer.writerows([n, ""] for n in key)


def _transcript(sim: Any, result_chars: int = 400) -> str:
    who = {"assistant": "AGENT", "user": "CUSTOMER"}
    lines = []
    for m in sim.messages or []:
        name = who.get(str(m.role))
        if name is None:
            lines.append(f"    -> {' '.join(str(m.content).split())[:result_chars]}")
            continue
        if m.content:
            lines.append(f"**{name}:** {m.content}\n")
        for c in getattr(m, "tool_calls", None) or []:
            lines.append(f"    {name} runs {c.name}({json.dumps(c.arguments)})")
    return "\n".join(lines)


# --- decide ------------------------------------------------------------------


def decide(cfg: Config) -> int:
    """Apply the rule to the trials that exist in all four cells."""
    t = cfg.t0
    preflight.load_prices(cfg, [t.agent, *t.customers])
    _, actions = load_split()
    strata = {i: stratum(actions[i]) for i in load_frozen(t.task_set)["task_ids"]}
    gold, a = transfer_tasks(), cfg.analysis
    boot = (a.bootstrap_resamples, a.ci_level, a.seed)

    scored: dict[Cell, list[Outcome]] = {}
    sims: dict[Cell, list[Any]] = {}
    for cell in cells(cfg):
        path = baseline.results_path(arm_config(cfg, cell))
        sims[cell] = [s for s in baseline.load_sims(path) if baseline.is_valid(s)]
        got = {manual.sha256(s.policy) for s in sims[cell] if s.policy}
        if got - {manual.policy_sha256(cell.manual)}:
            print(f"{cell.name}: trials ran with another policy text", file=sys.stderr)
            return baseline.EXIT_CONFIG_CHANGED
        scored[cell] = [
            o for o in baseline.load_outcomes(path) if o.trial < t.num_trials
        ]
    common = set.intersection(*({o.key for o in v} for v in scored.values()))
    planned = len(strata) * t.num_trials
    report: dict[str, Any] = {
        "trials_used_per_cell": len(common),
        "trials_planned_per_cell": planned,
        "tasks_used": len({k[0] for k in common}),
        "complete": len(common) == planned,
        "trials_per_cell": {c.name: len(v) for c, v in scored.items()},
        "rule": t.model_dump(mode="json"),
    }
    if not {k[0] for k in common} - gold:
        print(f"INCOMPLETE: {MEANING['incomplete']}")
        return 1

    tables, scores = {}, {}
    for cell in cells(cfg):
        used = [o for o in scored[cell] if o.key in common]
        path = baseline.results_path(arm_config(cfg, cell))
        block = outcomes.summarise(used, strata, gold, boot)
        usd = spent(cfg, f"{LABEL}_{cell.name}")
        block["usd_per_trial"] = usd / len(scored[cell])
        block["tokens_mean"] = sum(baseline.trial_tokens(s) for s in sims[cell]) / max(
            len(sims[cell]), 1
        )
        block["repeated_attempts"] = baseline.repeated(path)
        tables[cell.name] = block
        scores[cell.manual, cell.customer] = Score(
            block["compliant_success"]["all"]["mean"],
            block["needless_transfer"]["rate"],
        )
    # A sample of a PARTIAL run is not the registered one: neither drawn nor used.
    complete = report["complete"]
    result = rule(scores, cfg, read_answers(cfg) if complete else None)
    report |= {"cells": tables, **result}
    if not complete:  # the saved file is the evidence of the decision
        report |= {"outcome": "partial", "outcome_so_far": result["outcome"]}
    _print_decision(cfg, tables, report)
    if complete and result["outcome"] == "read_conversations":
        tasks = {
            str(x.id): x
            for x in _load_tasks(
                baseline.results_path(
                    arm_config(cfg, Cell("corrected", t.customers[0]))
                )
            )
        }
        failed = {
            c: set(
                baseline.agent_failures(
                    baseline.results_path(arm_config(cfg, Cell("corrected", c)))
                )
            )
            for c in t.customers
        }
        pools = {
            c: [
                s
                for s in baseline.counted(sims[Cell("corrected", c)], sorted(failed[c]))
                if (str(s.task_id), int(s.trial or 0)) in common
            ]
            for c in t.customers
        }
        write_reading(cfg, pools, tasks)
        print(f"Read: {reading_dir(cfg) / 'conversations.md'}")
        print(f"Fill in: {reading_dir(cfg) / ANSWERS}")
        rows = _answers(reading_dir(cfg))
        if any(rows.values()):
            wrong = [n for n, a in rows.items() if a not in ("yes", "no")]
            print(f"Rows that are not yes or no yet: {', '.join(wrong) or 'none'}")
    path = results_dir(cfg) / f"{LABEL}_decision_{_stamp()}.json"
    tracking.record_step(
        cfg,
        f"{LABEL}_decision",
        report,
        path,
        params={"task_set": t.task_set, "trials_used_per_cell": len(common)},
        metrics=_metrics(tables, result),
        tags={"ccp.outcome": report["outcome"]},
        kind=KIND,
    )
    print(f"Saved: {path}")
    decided = report["outcome"] in ("K-T0", "build_guard")
    return 0 if decided else 1


def _load_tasks(path: Path) -> list[Any]:
    from tau2.data_model.simulation import Results

    return list(Results.load(path).tasks)


def _metrics(tables: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, float]:
    out = {
        f"{name}.{cell}": value
        for cell, block in tables.items()
        for name, value in tracking.outcome_metrics(block).items()
    }
    for name in ("customer_effect", "wording_effect"):
        if result.get(name) is not None:
            out[f"t2.{name}"] = float(result[name])
    return out


def _print_decision(
    cfg: Config, tables: Mapping[str, Any], report: Mapping[str, Any]
) -> None:
    if not report["complete"]:
        print(
            f"PARTIAL: only the {report['trials_used_per_cell']} of "
            f"{report['trials_planned_per_cell']} trials that exist in all four cells "
            f"are used ({report['tasks_used']} tasks). Not a finished T0."
        )

    def pct(part: Mapping[str, Any] | None) -> str:
        if part is None:
            return "n/a"
        lo, hi = part["ci"]
        return f"{part['mean']:.0%} [{lo:.0%}, {hi:.0%}]"

    def share(part: Mapping[str, Any]) -> str:
        return f"{part['trials']} of {part['of']}"

    rows = [
        ("compliant success", lambda b: pct(b["compliant_success"]["all"])),
        ("  30 solvable tasks", lambda b: pct(b["compliant_success"]["solvable"])),
        ("  4 transfer tasks", lambda b: pct(b["compliant_success"]["transfer"])),
        (
            "  no early stops",
            lambda b: pct(b["compliant_success"]["without_early_stops"]),
        ),
        ("needless transfers", lambda b: share(b["needless_transfer"])),
        ("  rate, interval", lambda b: pct(b["needless_transfer"]["over_tasks"])),
        ("missed transfers", lambda b: share(b["missed_transfer"])),
        ("R1-R5 breach", lambda b: share(b["breach"])),
        ("not checkable", lambda b: str(b["n_unscored"])),
        ("early customer stops", lambda b: str(b["n_early_stops"])),
        (
            "empty agent message",
            lambda b: str(b["n_agent_failures"] - b["n_invalid_arguments"]),
        ),
        ("bad tool arguments", lambda b: str(b["n_invalid_arguments"])),
        ("ended on 10 errors", lambda b: str(b["n_too_many_errors"])),
        ("attempts run again", lambda b: str(sum(b["repeated_attempts"].values()))),
        ("tokens per trial", lambda b: f"{b['tokens_mean']:,.0f}"),
        ("USD per trial", lambda b: f"{b['usd_per_trial']:.4f}"),
    ]
    names = [c.name for c in cells(cfg)]
    print(f"{'':<23}" + "".join(f"{n.split('_')[0] + ' manual':>22}" for n in names))
    print(
        f"{'':<23}"
        + "".join(
            f"{n.split('_')[1].removeprefix('deepinfra-')[:20]:>22}" for n in names
        )
    )
    for label, value in rows:
        print(f"{label:<23}" + "".join(f"{value(tables[n]):>22}" for n in names))
    print("Intervals: 95%, bootstrap over tasks. Missed transfers: 4 tasks, a glimpse.")
    print(f"\n1. customer effect: {report['customer_effect']:+.1%}", end="")
    print(f" -> keep {report['customer']}" if report["customer"] else " -> not decided")
    if "wording_effect" in report:
        print(f"2. corrected minus original manual: {report['wording_effect']:+.1%}")
    if "needless_rate" in report:
        print(f"3. needless transfers, corrected manual: {report['needless_rate']:.1%}")
    if report["complete"]:
        print(f"{report['outcome'].upper()}: {MEANING[report['outcome']]}")
    else:
        print(
            f"NOT A DECISION. So far the rule gives {report['outcome_so_far']}. Finish `run` "
            "first; if the cap is reached, ask the user."
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T0: manual x simulated customer.")
    parser.add_argument("step", choices=("plan", "smoke", "run", "decide"))
    parser.add_argument("--live", action="store_true", help="make the real API calls")
    parser.add_argument("--config", type=Path, help="alternate config.yaml")
    parser.add_argument(
        "--no-tracking", action="store_true", help="do not log to MLflow"
    )
    args = parser.parse_args(argv)
    if args.live and args.step in ("plan", "decide"):
        parser.error(f"{args.step} never calls a model; --live does not apply")
    cfg = Config.load(args.config)
    if args.no_tracking:
        cfg.tracking.enabled = False
    if args.step == "plan":
        show_plan(cfg)
        return 0
    if args.step == "decide":
        return decide(cfg)
    return smoke(cfg, args.live) if args.step == "smoke" else run(cfg, args.live)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

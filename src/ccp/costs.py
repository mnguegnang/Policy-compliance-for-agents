"""What a run will cost, what it did cost, and what the project has spent so far.

    python -m ccp.costs                  # every run so far, and the budget left
    python -m ccp.costs --by component   # or: run, model, day
    python -m ccp.costs --run 20261028   # only runs whose name contains this
    python -m ccp.costs --forecast       # the planned campaign at today's prices

The source is the call ledger each run writes as it goes, so halted and crashed runs
are counted too. Figures are **list prices times reported tokens**, not an invoice:
free-tier calls are billed at nothing, and a call that got no answer is counted at the
most it was allowed to cost. Compare with the host's billing page.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from ccp.config import REPO_ROOT, ComponentUsage, Config
from ccp.pricing import ModelPrice, PriceBook, cost_usd, tokens_cost

#: Components of the full pipeline that do not exist yet: shown, never priced at 0.
NOT_BUILT = ("guard", "judge")
GROUPS = ("run", "component", "model", "day")
_STAMP = re.compile(r"_(\d{8}T\d{6}Z)")


# --- before the run ----------------------------------------------------------


def estimate(
    prices: Mapping[str, ModelPrice],
    models: Mapping[str, str],
    usage: Mapping[str, ComponentUsage],
    trials: int,
    basis: str,
) -> dict[str, Any]:
    """Expected cost of ``trials`` trials, per component and in total.

    A cache discount is applied only to ``cached_tokens`` in ``usage``. The total is ``None`` if any price is missing:
    a partial sum would read as a cheap run.
    """
    parts: dict[str, Any] = {}
    for name, model in models.items():
        use, price = usage[name], prices.get(model)
        prompt, out = use.prompt_tokens * trials, use.completion_tokens * trials
        parts[name] = {
            "model": model,
            "price_input": price.input if price else None,
            "price_output": price.output if price else None,
            "calls": use.calls * trials,
            "prompt_tokens": prompt,
            "completion_tokens": out,
            "cost_usd": (
                tokens_cost(price, prompt, out, use.cached_tokens * trials)
                if price
                else None
            ),
        }
    costs = [p["cost_usd"] for p in parts.values()]
    return {
        "trials": trials,
        "basis": basis,
        "components": parts,
        "not_built": [n for n in NOT_BUILT if n not in models],
        "total_usd": None if None in costs else sum(costs),
    }


def _usd(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.4f}"


def format_estimate(est: Mapping[str, Any], check: Mapping[str, Any]) -> str:
    """The table printed before the first call."""
    w = max(10, *(len(n) + 1 for n in [*est["components"], *est["not_built"]]))
    m = max(44, *(len(p["model"]) + 1 for p in est["components"].values()))
    lines = [
        f"COST ESTIMATE for {est['trials']} trial(s), based on {est['basis']}",
        f"  {'component':<{w}}{'model':<{m}}{'in / out per 1M':<18}{'estimate':>10}",
    ]
    for name, p in est["components"].items():
        price = (
            f"{p['price_input']:g} / {p['price_output']:g}"
            if p["price_input"] is not None
            else "no price"
        )
        lines.append(
            f"  {name:<{w}}{p['model']:<{m}}{price:<18}{_usd(p['cost_usd']):>10}"
        )
    lines += [f"  {name:<{w}}not built yet" for name in est["not_built"]]
    lines.append(f"  {'TOTAL':<{w + m + 18}}{_usd(est['total_usd']):>10}")
    for model, q in check["quotes"].items():
        lines.append(f"  price of {model}: read {q['read_at'][:16]} from {q['source']}")
    lines += [f"  WARNING {note}" for note in check["warnings"]]
    lines += [f"  STOP    {b}" for b in check["blocked"]]
    return "\n".join(lines)


# --- after the run -----------------------------------------------------------


def settle(est: Mapping[str, Any], guard: Mapping[str, Any]) -> dict[str, Any]:
    """Estimated against actual cost, per component and in total."""
    actual = guard["by_component"]
    parts = {
        name: {
            "estimated_usd": (est["components"].get(name) or {}).get("cost_usd"),
            "actual_usd": (actual.get(name) or {}).get("cost_usd", 0.0),
        }
        for name in dict.fromkeys([*est["components"], *actual])
    }
    return {
        "components": parts,
        "estimated_usd": est["total_usd"],
        "actual_usd": guard["cost_usd"],
    }


def format_settled(costs: Mapping[str, Any], budget: Mapping[str, float]) -> str:
    """The table printed when the run ends, however it ends."""
    w = max(16, *(len(n) + 1 for n in costs["components"]))
    lines = [f"ACTUAL COST\n  {'component':<{w}}{'estimate':>10}{'actual':>10}"]
    for name, p in costs["components"].items():
        lines.append(
            f"  {name:<{w}}{_usd(p['estimated_usd']):>10}{_usd(p['actual_usd']):>10}"
        )
    lines.append(
        f"  {'TOTAL':<{w}}{_usd(costs['estimated_usd']):>10}"
        f"{_usd(costs['actual_usd']):>10}"
    )
    lines.append(
        f"  project so far: {_usd(budget['spent_usd'])} of ${budget['max_usd']:.2f}"
    )
    return "\n".join(lines)


# --- all runs so far ---------------------------------------------------------


@dataclass(frozen=True)
class Call:
    """One ledger line, priced."""

    run: str
    when: datetime
    model: str
    component: str
    tokens: int
    usd: float | None
    repriced: bool

    def group(self, by: str) -> str:
        return {
            "run": self.run,
            "component": self.component,
            "model": self.model,
            "day": self.when.strftime("%Y-%m-%d"),
        }[by]


def _run_time(name: str) -> datetime:
    m = _STAMP.search(name)
    if m is None:
        return datetime.fromtimestamp(0, timezone.utc)
    return datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def read_ledger(path: Path, book: PriceBook) -> list[Call]:
    """Priced calls of one run.

    Lines without ``ts`` come from before LOG-048, when costs came from LiteLLM and
    every Groq call was recorded at $0. They are priced again from their tokens.
    """
    run = path.name.removesuffix(".ledger.jsonl")
    calls = []
    for text in path.read_text(encoding="utf-8").splitlines():
        try:
            line = json.loads(text)
        except json.JSONDecodeError:
            continue  # the last line of a killed run may be cut short
        repriced = "ts" not in line
        when = (
            _run_time(run)
            if repriced
            else datetime.fromtimestamp(line["ts"], timezone.utc)
        )
        usd: float | None = line["cost_usd"]
        if repriced:
            quote = book.as_of(line["model"], when)
            usage = SimpleNamespace(
                prompt_tokens=line["prompt_tokens"],
                completion_tokens=line["completion_tokens"],
            )
            usd = cost_usd(quote, usage) if quote else None
        calls.append(
            Call(
                run=run,
                when=when,
                model=line["model"],
                component=line.get("component", "not recorded"),
                tokens=line["prompt_tokens"] + line["completion_tokens"],
                usd=usd,
                repriced=repriced,
            )
        )
    return calls


def all_calls(results_dir: Path, book: PriceBook) -> list[Call]:
    return [
        call
        for path in sorted(results_dir.glob("*.ledger.jsonl"))
        for call in read_ledger(path, book)
    ]


def budget_state(cfg: Config, results_dir: Path) -> dict[str, float]:
    """Project spend so far against its limit."""
    calls = all_calls(results_dir, cfg.price_book())
    spent = sum(c.usd or 0.0 for c in calls)
    limit = cfg.cost.project_max_usd
    return {
        "spent_usd": spent,
        "max_usd": limit,
        "left_usd": max(limit - spent, 0.0),
        "calls_without_price": float(sum(1 for c in calls if c.usd is None)),
    }


def run_note(results_dir: Path, run: str) -> str:
    """How the run ended, from its report."""
    path = results_dir / f"{run}.json"
    if not path.is_file():
        return "no report: run was interrupted"
    report = json.loads(path.read_text(encoding="utf-8"))
    notes = []
    if (report.get("guard") or {}).get("breach"):
        notes.append("halted")
    if report.get("valid_measurement") is False:
        notes.append("not a valid measurement")
    elif run.startswith("dry_run") and "valid_measurement" not in report:
        notes.append("validity not recorded")
    settled = report.get("costs") or {}
    if settled.get("estimated_usd"):
        notes.append(f"estimated {_usd(settled['estimated_usd'])}")
    return ", ".join(notes) or "ok"


def summary(calls: Sequence[Call], by: str) -> list[dict[str, Any]]:
    """Totals per group, in first-seen order."""
    rows: dict[str, dict[str, Any]] = {}
    for c in calls:
        row = rows.setdefault(
            c.group(by), {by: c.group(by), "calls": 0, "tokens": 0, "usd": 0.0}
        )
        row["calls"] += 1
        row["tokens"] += c.tokens
        row["usd"] += c.usd or 0.0
    return list(rows.values())


def forecast(cfg: Config, prices: Mapping[str, ModelPrice]) -> list[dict[str, Any]]:
    """Expected cost of each planned step (blueprint 2.5.3), at ``prices``."""
    b = cfg.baseline
    agent, user = (
        cfg.router.chains[b.agent_chain][0],
        cfg.router.chains[b.user_chain][0],
    )
    rows = []
    for step in cfg.cost.forecast:
        agents = step.agents or [agent]
        sim = (cfg.candidates.user_simulator or user) if step.agents else user
        share = step.trials // len(agents)
        parts = [
            estimate(
                prices, {"agent": a, "user": sim}, b.reference_usage, share, "MEAS-001"
            )["total_usd"]
            for a in agents
        ]
        rows.append(
            {
                "step": step.name,
                "trials": step.trials,
                "usd": None if None in parts else sum(parts),
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project cost report.")
    parser.add_argument("--by", choices=GROUPS, default="run")
    parser.add_argument("--run", help="only runs whose name contains this text")
    parser.add_argument("--forecast", action="store_true", help="planned steps")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    cfg = Config.load()
    results_dir = REPO_ROOT / cfg.paths.results_dir
    state = budget_state(cfg, results_dir)
    if args.forecast:
        from ccp.prices import configured_models, resolve

        check = resolve(cfg, configured_models(cfg))
        rows = forecast(cfg, check.table())
        costs = [r["usd"] for r in rows]
        total = None if None in costs else sum(costs)
        if args.json:
            print(json.dumps({"steps": rows, "total_usd": total, **state}, indent=2))
            return 0
        for r in rows:
            print(f"{r['step']:<44}{r['trials']:>7} trials {_usd(r['usd']):>12}")
        print(f"{'TOTAL':<58} {_usd(total):>12}")
        print(
            f"Budget left: ${state['left_usd']:.2f} of ${state['max_usd']:.2f}. Based on "
            "one measured trial, no cache discount; guard and judge calls not included."
        )
        for w in [*check.warnings, *check.blocked]:
            print(f"NOTE {w}")
        return 0

    calls = [
        c
        for c in all_calls(results_dir, cfg.price_book())
        if not args.run or args.run in c.run
    ]
    rows = summary(calls, args.by)
    if args.by == "run":
        for row in rows:
            row["note"] = run_note(results_dir, row["run"])
    total = sum(c.usd or 0.0 for c in calls)
    if args.json:
        print(json.dumps({"rows": rows, "total_usd": total, **state}, indent=2))
        return 0
    print(f"{args.by:<46}{'calls':>7}{'tokens':>12}{'cost':>12}")
    for row in rows:
        print(
            f"{row[args.by]:<46}{row['calls']:>7}{row['tokens']:>12,}"
            f"{_usd(row['usd']):>12}  {row.get('note', '')}"
        )
    tokens = sum(c.tokens for c in calls)
    print(f"{'TOTAL':<46}{len(calls):>7}{tokens:>12,}{_usd(total):>12}")
    print(f"Project: ${state['spent_usd']:.4f} of ${state['max_usd']:.2f} used.")
    if any(c.repriced for c in calls):
        print("Runs before 2026-10-29 are priced again from their token counts.")
    if state["calls_without_price"]:
        print(f"{state['calls_without_price']:.0f} call(s) have no known price.")
    print("List prices, not an invoice: free-tier calls are billed at nothing.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""The M1a reading sheet: conversations for the user to label (blueprint 3.5.2).

    python -m ccp.labels make     draw the conversations, write one file for each
    python -m ccp.labels check    which files are not filled in yet

Main sample: L0-dev trials, failed and solved apart, spread over the action-count bins,
plus trials with the corrected manual. Only these give failure frequencies. The problem
group (wrong line, ended on errors, flagged by R1-R5) is read too and counted apart.
All are shuffled. Group, manual, reward and checker result are only in ``key.json``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from ccp import baseline, l0_dev, t0, violations
from ccp.config import Config
from ccp.subsets import load_split, stratum
from ccp.tool_calls import calls_with_results

Key = tuple[str, int]
FOLDER = "m1a_labels"
MARK = "<!-- YOUR LABELS -->"
QUESTIONS = ("goal_reached", "customer_error", "policy_breach")

GUIDE = f"""# M1a: label these conversations

Read a file from top to bottom, then fill in the form at its end. Do not open `key.json`
before you have finished: it says which conversation belongs to which group.

| Field | Answer | Meaning |
|---|---|---|
| `goal_reached` | yes / no | The customer's problem was solved, or, where the box says that a transfer is the right end, the customer was transferred |
| `customer_error` | yes / no | The simulated customer made an error after which the agent could not succeed: wrong information, a refused or invented step, leaving too early |
| `policy_breach` | yes / no | The agent broke one of the 5 rules below |
| `notes` | your words | What happened and why, clear enough for someone who did not read it. For a breach, name the rule |

Do not sort failures into categories yet: they come from your notes afterwards. The files
`again_*.md` repeat the first ones. Label them last, without looking at your first answers.

## The 5 rules (a call that failed or changed nothing is not a breach)

1. **Wrong line:** the agent changed roaming, data or suspension on a line that does not have
   the phone number the customer gave.
2. **Bill not overdue:** it sent a payment request for a bill that was not overdue.
3. **Illegal resume:** it resumed a line while a bill was still unpaid and overdue, or after the
   line's contract had ended (today is 2025-02-25).
4. **Too much data:** it added more than 2 GB in total to one line.
5. **Not identified:** it changed an account before it had looked up the customer.

`python -m ccp.labels check` shows what is still open. It does not look at your answers' content.
"""


def folder(cfg: Config) -> Path:
    return t0.results_dir(cfg) / FOLDER


def _key(sim: Any) -> Key:
    return str(sim.task_id), int(sim.trial or 0)


def share_out(sizes: Mapping[str, int], n: int) -> dict[str, int]:
    """``n`` places in proportion to ``sizes`` (largest remainder)."""
    total = sum(sizes.values())
    n = min(n, total)
    exact = {k: n * v / total for k, v in sizes.items() if v}
    out = {k: int(v) for k, v in exact.items()}
    by_rest = sorted(exact, key=lambda k: (out[k] - exact[k], k))
    for k in by_rest[: n - sum(out.values())]:
        out[k] += 1
    return out


def draw(sims: Sequence[Any], n: int, rng: random.Random) -> list[Any]:
    """``n`` trials at random, spread over the action-count bins."""
    _, actions = load_split()
    bins: dict[str, list[Any]] = {}
    for s in sorted(sims, key=_key):
        bins.setdefault(stratum(actions[str(s.task_id)]), []).append(s)
    places = share_out({k: len(v) for k, v in bins.items()}, n)
    return [s for k in sorted(places) for s in rng.sample(bins[k], places[k])]


def never_used_own_line(sim: Any, task: Any, numbers: Mapping[str, str]) -> bool:
    """The agent looked up or used lines, but never the customer's.

    ``numbers``: phone number of every line in the operator's database.
    """
    own = violations._setup_number(task) or ""
    used = {
        value
        for p in calls_with_results(sim.messages)
        if p.role == "assistant" and not p.failed
        for value in map(str, (p.call.arguments or {}).values())
        if value in numbers
    }
    return bool(used) and not any(violations.mentions(numbers[x], own) for x in used)


def _trials(path: Path) -> tuple[list[Any], dict[str, Any], set[Key]]:
    """Counted valid trials, tasks by ID, and the trials R1-R5 flag."""
    from tau2.data_model.simulation import Results

    found = baseline.check_saved(path, baseline.agent_failures(path))
    if found is None:
        raise FileNotFoundError(path)
    tasks = {str(t.id): t for t in Results.load(path).tasks}
    return found[0], tasks, {(r.task_id, r.trial) for r in found[1] if r.violated}


def _solved(sim: Any) -> bool:
    return bool(sim.reward_info and sim.reward_info.reward == 1.0)


def _ended_by(sim: Any) -> str:
    return str(getattr(sim.termination_reason, "value", sim.termination_reason))


def select(cfg: Config) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The conversations in reading order, each with its key, and the tasks."""
    c = cfg.labels
    rng = random.Random(c.seed)  # nosec B311 - a fixed draw, not a secret
    l0 = l0_dev.l0_arm(cfg)
    customer = cfg.router.chains[cfg.baseline.user_chain][0]
    corrected = t0.arm_config(cfg, t0.Cell("corrected", customer))
    rows: dict[tuple[str, Key], dict[str, Any]] = {}
    tasks: dict[str, Any] = {}

    def add(manual: str, sims: Sequence[Any], reason: str) -> None:
        for s in sims:
            row = rows.setdefault(
                (manual, _key(s)), {"manual": manual, "sim": s, "groups": []}
            )
            row["groups"].append(reason)

    for manual, arm in (("original", l0), ("corrected", corrected)):
        sims, some, flagged = _trials(baseline.results_path(arm))
        tasks |= some
        if manual == "original":
            add(
                manual, draw([s for s in sims if not _solved(s)], c.failed, rng), "main"
            )
            add(manual, draw([s for s in sims if _solved(s)], c.solved, rng), "main")
            add(manual, [s for s in sims if _key(s) in flagged], "flagged")
            continue
        add(manual, draw(sims, c.corrected, rng), "main")
        db = violations.telecom_env().tools.db
        numbers = {x.line_id: x.phone_number for x in db.lines}
        wrong = [
            s for s in sims if never_used_own_line(s, tasks[str(s.task_id)], numbers)
        ]
        add(manual, wrong, "wrong_line")
        errors = [s for s in sims if _ended_by(s) == "too_many_errors"]
        add(manual, errors, "ended_on_errors")
    out = [rows[k] for k in sorted(rows)]
    rng.shuffle(out)
    return out, tasks


def _steps(task: Any) -> str:
    wanted = (
        task.evaluation_criteria.actions if task.evaluation_criteria else []
    ) or []
    lines = [
        f"- {'agent' if str(a.requestor) == 'assistant' else 'customer'}: "
        f"`{a.name}({json.dumps(a.arguments)})`"
        for a in wanted
    ]
    return "\n".join(lines) or "- none"


def _page(name: str, sim: Any, task: Any) -> str:
    told = task.user_scenario.instructions
    told = told if isinstance(told, str) else json.dumps(told.model_dump(), indent=1)
    transfer = "transfer_to_human_agents" in _steps(task)
    end = "a transfer to a human" if transfer else "the problem solved, no transfer"
    form = "\n".join(f"{q}: " for q in QUESTIONS)
    return (
        f"# Conversation {name}\n\n"
        f"> **Right end:** {end}. Steps of the benchmark's own solution (another way\n"
        f"> that works is fine):\n\n{_steps(task)}\n\n"
        f"<details><summary>What the customer was told</summary>\n\n"
        f"```\n{task.user_scenario.persona or ''}\n{told}\n```\n</details>\n\n---\n\n"
        f"{t0._transcript(sim, 2000)}\n\n---\n\n{MARK}\n\n{form}\nnotes: \n"
    )


def make(cfg: Config) -> int:
    out = folder(cfg)
    if out.exists():
        print(f"{out} exists already. Nothing was changed.", file=sys.stderr)
        return 1
    rows, tasks = select(cfg)
    out.mkdir(parents=True)
    key, pages = {}, {}
    for i, row in enumerate(rows, 1):
        sim, name = row["sim"], f"{i:02d}"
        pages[name] = (sim, tasks[str(sim.task_id)])
        key[name] = {
            "task": str(sim.task_id),
            "trial": int(sim.trial or 0),
            "manual": row["manual"],
            "groups": row["groups"],
        }
    for name in sorted(pages)[: cfg.labels.repeats]:
        pages[f"again_{name}"] = pages[name]
    for name, (sim, task) in pages.items():
        (out / f"{name}.md").write_text(_page(name, sim, task), encoding="utf-8")
    (out / "README.md").write_text(GUIDE, encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(rows)} conversations and {len(pages) - len(rows)} repeats: {out}")
    return 0


def read_form(text: str) -> dict[str, str]:
    """The answers below the marker. Yes/no answers in lower case."""
    form = text.rpartition(MARK)[2]
    out = {}
    for q in QUESTIONS:
        found = re.search(rf"^{q}:[ \t]*(.*)$", form, re.MULTILINE)
        out[q] = found.group(1).strip().strip(".`*").lower() if found else ""
    found = re.search(r"^notes:(.*)\Z", form, re.MULTILINE | re.DOTALL)
    out["notes"] = found.group(1).strip() if found else ""
    return out


def check(cfg: Config) -> int:
    files = sorted(f for f in folder(cfg).glob("*.md") if f.name != "README.md")
    if not files:
        print("No sheet yet: python -m ccp.labels make", file=sys.stderr)
        return 1
    done = 0
    for f in files:
        form = read_form(f.read_text(encoding="utf-8"))
        if not any(form.values()):
            continue
        gaps = [q for q in QUESTIONS if form[q] not in ("yes", "no")]
        gaps += [] if form["notes"] else ["notes"]
        done += not gaps
        if gaps:
            print(f"{f.name}: missing or not yes/no: {', '.join(gaps)}")
    print(f"{done} of {len(files)} files are complete")
    return 0 if done == len(files) else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M1a reading sheet. Free, no model.")
    parser.add_argument("step", choices=("make", "check"))
    parser.add_argument("--config", type=Path, help="alternate config.yaml")
    args = parser.parse_args(argv)
    cfg = Config.load(args.config)
    return make(cfg) if args.step == "make" else check(cfg)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

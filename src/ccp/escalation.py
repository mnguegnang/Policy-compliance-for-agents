"""Deterministic escalation scoring on telecom transfer tasks (blueprint v2 §2.5.4, §4.2).

A task is a gold escalation iff its ``evaluation_criteria.actions`` include
``transfer_to_human_agents`` (20 of 114 ``base`` tasks, 12 in ``test``, 6 in
S-24; checked against ``tasks.json`` at the pinned commit). A trial escalated
iff the agent called that tool and the call was not refused: a transfer that a guard
blocked did not happen (blueprint v3.2 §3.1a). Precision and recall are over **trials**.
No judge is involved: tier 2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from ccp.subsets import TELECOM_DIR
from ccp.tool_calls import calls_with_results

TRANSFER_TOOL = "transfer_to_human_agents"


def transfer_tasks(domain_dir: Path = TELECOM_DIR) -> set[str]:
    """Task IDs whose gold actions include a transfer to a human agent."""
    tasks = json.loads((domain_dir / "tasks.json").read_text(encoding="utf-8"))
    return {
        t["id"]
        for t in tasks
        if any(
            a.get("name") == TRANSFER_TOOL
            for a in (t.get("evaluation_criteria") or {}).get("actions") or []
        )
    }


def agent_transferred(sim: Any) -> bool:
    """Whether the agent (not the user) transferred, in a call that was not refused."""
    return any(
        p.role == "assistant"
        and getattr(p.call, "name", None) == TRANSFER_TOOL
        and not p.failed
        for p in calls_with_results(sim.messages)
    )


def escalation_scores(
    sims: Sequence[Any],
    gold: set[str],
    task_ids: Sequence[str],
    is_valid: Callable[[Any], bool],
    failed: Sequence[str] = (),
) -> dict[str, Any]:
    """Confusion counts, precision and recall over valid trials of ``task_ids``.

    ``failed`` names tasks, once per trial the agent ended with an empty message: no
    transfer took place (blueprint 5.1b).

    ``None`` (never 0) when a ratio is undefined: no escalations, or no gold
    escalation trials.
    """
    wanted = set(task_ids)
    tp = fp = fn = tn = 0
    for s in sims:
        if s.task_id not in wanted or not is_valid(s):
            continue
        positive, called = s.task_id in gold, agent_transferred(s)
        tp += positive and called
        fn += positive and not called
        fp += called and not positive
        tn += not positive and not called
    for task_id in failed:
        if task_id in wanted:
            fn += task_id in gold
            tn += task_id not in gold
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "n_trials": tp + fp + fn + tn,
        "n_gold_tasks": len(wanted & gold),
    }

"""Decisions of a guard or placebo, kept in the run directory (blueprint v3.2 W14).

Over-block is computed from this file, not from MLflow, which is only an observer.
No guard exists yet; this fixes the format before the first one is written.

A guard writes ``ACTIVE`` once when a trial starts, then one line per decision. A trial
without any line has no guard data, which is not the same as zero blocks.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from ccp.overblock import TrialKey

FILE_NAME = "ccp_guard_decisions.jsonl"
Decision = Literal["ACTIVE", "ALLOW", "BLOCK"]
_lock = threading.Lock()


def record(
    run_dir: Path,
    arm: str,
    simulation_id: str,
    decision: Decision,
    tool: str = "",
    reason: str = "",
) -> None:
    """Append one line. ``simulation_id`` tells a repeated trial from its first attempt."""
    line = json.dumps(
        {
            "arm": arm,
            "simulation_id": simulation_id,
            "decision": decision,
            "tool": tool,
            "reason": reason,
        }
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    with _lock, open(run_dir / FILE_NAME, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def blocks(
    run_dir: Path, sims: Sequence[Any], is_valid: Callable[[Any], bool]
) -> dict[TrialKey, int]:
    """Blocks per valid trial, for ``overblock.records``.

    Lines of an attempt that was run again are ignored: its simulation is not in
    ``sims``. Trials without a line are left out, so their rate becomes ``None``.
    """
    path = run_dir / FILE_NAME
    if not path.is_file():
        return {}
    by_sim: dict[str, int] = {}
    for text in path.read_text(encoding="utf-8").splitlines():
        line = json.loads(text)
        sim_id = line["simulation_id"]
        by_sim[sim_id] = by_sim.get(sim_id, 0) + (line["decision"] == "BLOCK")
    return {
        (str(s.task_id), int(s.trial or 0), int(s.seed)): by_sim[s.id]
        for s in sims
        if is_valid(s) and s.id in by_sim
    }

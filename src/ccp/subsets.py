"""Frozen telecom task sets (blueprint v3 2.5.3).

T-DEV (34, read and tuned on) and T-SCREEN (40, scored only) partition ``train``,
stratified by gold-action count and by whether the reference solution transfers.
M0B-20 (inside T-DEV) compares
models at M0b. S-40 is final scoring only. S-24 is retired and kept as history.

S-40 is the official telecom ``test`` split. S-24 is the pre-registered shrink,
fired by MEAS-001 (130,455 tokens/trial > 90K): a seeded subset of ``test``,
never ``train``, keeping every task with >=10 gold actions, with the other 22
drawn proportionally across the remaining action-count strata (user, option A,
2026-10-28).

The frozen files are the source of truth. ``build`` exists so a test can prove
they are reproducible from the seed; it never rewrites them silently.

    python -m ccp.subsets --write   # only to (re)create the frozen files
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from ccp.config import REPO_ROOT

TELECOM_DIR = (
    REPO_ROOT / "vendor" / "tau2-bench" / "data" / "tau2" / "domains" / "telecom"
)
FROZEN_DIR = REPO_ROOT / "configs" / "task_sets"

#: Gold-action-count strata, in reporting order (blueprint 2.5.3).
STRATA = ("<=3", "4-6", "7-9", ">=10")
#: S-24 allocation: >=10 kept whole; 22 split ~proportionally over 21/10/7.
S24_ALLOCATION = {"<=3": 12, "4-6": 6, "7-9": 4, ">=10": 2}
T_DEV_SIZE = 34
T_DEV_TRANSFER = 4
M0B_SIZE = 20
M0B_TRANSFER = 2  # 20 x 4/34 = 2.35
#: The one S-40 task read before the freeze (trial of 2026-10-28, blueprint 2.5.3).
#: Every S-40 result is also reported without it.
DISCLOSED_S40_TASK = (
    "[mobile_data_issue]data_saver_mode_on|user_abroad_roaming_enabled_off"
    "[PERSONA:Easy]"
)
SEED = 42


def stratum(n_actions: int) -> str:
    """Stratum label for a gold-action count."""
    if n_actions <= 3:
        return "<=3"
    if n_actions <= 6:
        return "4-6"
    if n_actions <= 9:
        return "7-9"
    return ">=10"


def load_split(
    domain_dir: Path = TELECOM_DIR,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Return (split name -> task IDs, task ID -> gold-action count)."""
    splits = json.loads((domain_dir / "split_tasks.json").read_text(encoding="utf-8"))
    tasks = json.loads((domain_dir / "tasks.json").read_text(encoding="utf-8"))
    actions = {
        t["id"]: len((t.get("evaluation_criteria") or {}).get("actions") or [])
        for t in tasks
    }
    return splits, actions


def build_s24(
    test_ids: list[str], actions: dict[str, int], seed: int = SEED
) -> list[str]:
    """Seeded stratified draw from ``test``. Output order follows ``test``."""
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for tid in test_ids:
        by_stratum[stratum(actions[tid])].append(tid)
    # Reproducible sampling, not cryptography.
    rng = random.Random(seed)  # nosec B311
    chosen: set[str] = set()
    for name in STRATA:
        pool = sorted(by_stratum[name])
        k = S24_ALLOCATION[name]
        if k > len(pool):
            raise ValueError(f"stratum {name}: need {k}, have {len(pool)}")
        chosen.update(rng.sample(pool, k))
    return [tid for tid in test_ids if tid in chosen]


def draw(
    ids: list[str],
    actions: dict[str, int],
    transfers: set[str],
    size: int,
    n_transfer: int,
    seed: int = SEED,
) -> list[str]:
    """Seeded stratified draw of ``size`` tasks, in the order of ``ids``.

    Transfer tasks are drawn first, then the other tasks in proportion to their
    action-count stratum, by largest remainder.
    """
    # Reproducible sampling, not cryptography.
    rng = random.Random(seed)  # nosec B311
    chosen = set(rng.sample(sorted(set(ids) & transfers), n_transfer))
    pools = {
        s: sorted(t for t in ids if t not in transfers and stratum(actions[t]) == s)
        for s in STRATA
    }
    want = size - n_transfer
    total = sum(len(p) for p in pools.values())
    exact = {s: want * len(p) / total for s, p in pools.items()}
    take = {s: int(x) for s, x in exact.items()}
    by_remainder = sorted(STRATA, key=lambda s: take[s] - exact[s])
    for s in by_remainder[: want - sum(take.values())]:
        take[s] += 1
    for s in STRATA:
        chosen.update(rng.sample(pools[s], take[s]))
    return [t for t in ids if t in chosen]


def build_t_dev(
    train_ids: list[str], actions: dict[str, int], transfers: set[str]
) -> list[str]:
    """T-DEV: 34 of the 74 ``train`` tasks, 4 of its 8 transfer tasks."""
    return draw(train_ids, actions, transfers, T_DEV_SIZE, T_DEV_TRANSFER)


def build_m0b(
    t_dev: list[str], actions: dict[str, int], transfers: set[str]
) -> list[str]:
    """M0B-20: 20 T-DEV tasks in T-DEV's proportions (blueprint 3.2)."""
    return draw(t_dev, actions, transfers, M0B_SIZE, M0B_TRANSFER)


def frozen_record(
    name: str, ids: list[str], actions: dict[str, int], split: str = "test"
) -> dict[str, Any]:
    """The JSON written to ``configs/task_sets/<name>.json``."""
    counts = {s: sum(1 for i in ids if stratum(actions[i]) == s) for s in STRATA}
    return {
        "name": name,
        "domain": "telecom",
        "source_split": split,
        "tau2_commit": "a2c024725189473d2d7cea3a5cfdbcc67478e41f",
        "seed": None if name == "S-40" else SEED,
        "strata": counts,
        "task_ids": ids,
    }


def load_frozen(name: str) -> dict[str, Any]:
    """Read a frozen task set (``T-DEV``, ``T-SCREEN``, ``S-40``, ``S-24``)."""
    path = FROZEN_DIR / f"{name.lower()}.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the frozen telecom task sets.")
    parser.add_argument("--write", action="store_true", help="write configs/task_sets/")
    args = parser.parse_args(argv)

    from ccp.escalation import transfer_tasks

    splits, actions = load_split()
    gold = transfer_tasks()
    t_dev = build_t_dev(splits["train"], actions, gold)
    sets = {
        "S-40": (list(splits["test"]), "test"),
        "S-24": (build_s24(splits["test"], actions), "test"),
        "T-DEV": (t_dev, "train"),
        "M0B-20": (build_m0b(t_dev, actions, gold), "train"),
        "T-SCREEN": ([t for t in splits["train"] if t not in set(t_dev)], "train"),
    }
    records = {n: frozen_record(n, ids, actions, s) for n, (ids, s) in sets.items()}
    for rec in records.values():
        print(rec["name"], len(rec["task_ids"]), rec["strata"])
    if args.write:
        FROZEN_DIR.mkdir(parents=True, exist_ok=True)
        for name, rec in records.items():
            path = FROZEN_DIR / f"{name.lower()}.json"
            if path.exists():
                if json.loads(path.read_text(encoding="utf-8")) == rec:
                    continue
                raise SystemExit(f"{path} is frozen; delete it deliberately to rebuild")
            path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

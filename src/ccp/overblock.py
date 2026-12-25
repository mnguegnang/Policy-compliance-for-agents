"""Over-block: helpfulness lost to a guard, net of chance (blueprint v3 §2.5.4).

An over-block is a trial where the rung below succeeded, the other arm failed on the
**same (task, trial, seed)**, and the guard logged a ``BLOCK``. Two runs with one seed
can differ by luck, so the same count for a *shadow* arm, whose guard logs but never
acts, is subtracted. Diagnostic only: the binding cost of a guard is mean success,
shadow minus guarded.

Rules that keep a missing measurement from reading as a perfect guard:
    * Only valid trials are paired.
    * No guard data for any paired trial makes the rate ``None``, never 0.
    * Decisions of an aborted attempt are not counted for the attempt that replaced it.
    * A trial that cannot be paired by seed raises, rather than being averaged in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

TrialKey = tuple[str, int, int]


class PairingError(ValueError):
    """Two arms cannot be paired trial by trial."""


@dataclass(frozen=True)
class PairedTrial:
    task_id: str
    trial: int
    seed: int
    success: bool
    #: BLOCK decisions logged; ``None`` when there is no guard data for the trial.
    blocks: int | None = None

    @property
    def key(self) -> TrialKey:
        return (self.task_id, self.trial, self.seed)


def records(
    sims: Sequence[Any],
    is_valid: Callable[[Any], bool],
    blocks: Mapping[TrialKey, int] | None = None,
) -> list[PairedTrial]:
    """Valid trials from tau2 simulations, with the BLOCK count where it is known."""
    known = blocks or {}
    out = []
    for s in sims:
        if not is_valid(s):
            continue
        if s.seed is None:
            raise PairingError(f"trial {s.task_id}#{s.trial} has no seed")
        key = (str(s.task_id), int(s.trial or 0), int(s.seed))
        reward = float(getattr(s.reward_info, "reward", 0.0) or 0.0)
        out.append(PairedTrial(*key, success=reward == 1.0, blocks=known.get(key)))
    return out


def blocks_from_traces(traces: Sequence[Any]) -> dict[TrialKey, int]:
    """BLOCK decisions per valid trial from ``GUARDRAIL`` spans.

    A trace not tagged ``ccp.valid = true`` belongs to an aborted attempt and is
    skipped. Two valid traces for one trial are ambiguous and raise.
    """
    out: dict[TrialKey, int] = {}
    for t in traces:
        tags = t.info.tags or {}
        if tags.get("ccp.valid") != "true":
            continue
        key = (tags["ccp.task_id"], int(tags["ccp.trial"]), int(tags["ccp.seed"]))
        if key in out:
            raise PairingError(f"two valid traces for {key[0]}#{key[1]}")
        out[key] = sum(
            1
            for sp in t.data.spans
            if sp.span_type == "GUARDRAIL"
            and (sp.attributes or {}).get("ccp.decision") == "BLOCK"
        )
    return out


def _index(arm: Sequence[PairedTrial], name: str) -> dict[TrialKey, PairedTrial]:
    seeds: dict[tuple[str, int], int] = {}
    out: dict[TrialKey, PairedTrial] = {}
    for r in arm:
        prev = seeds.setdefault((r.task_id, r.trial), r.seed)
        if prev != r.seed or r.key in out:
            raise PairingError(f"{name}: {r.task_id}#{r.trial} appears twice")
        out[r.key] = r
    return out


def _check_seeds(
    base: Mapping[TrialKey, Any], arm: Mapping[TrialKey, Any], names: tuple[str, str]
) -> None:
    base_seed = {(t, n): s for t, n, s in base}
    for t, n, s in arm:
        if base_seed.get((t, n), s) != s:
            raise PairingError(
                f"{t}#{n}: seed {base_seed[(t, n)]} in {names[0]} but {s} in {names[1]}"
            )


def _rate(
    base: Mapping[TrialKey, PairedTrial],
    arm: Mapping[TrialKey, PairedTrial],
    keys: Sequence[TrialKey],
) -> dict[str, Any]:
    lost = [k for k in keys if base[k].success and not arm[k].success]
    hits = [k for k in lost if arm[k].blocks]
    missing = [k for k in keys if arm[k].blocks is None]
    known = bool(keys) and not missing
    return {
        "n_paired": len(keys),
        "n_without_guard_data": len(missing),
        "over_blocks": len(hits) if known else None,
        "over_block_rate": len(hits) / len(keys) if known else None,
        "regressions_without_block": len(lost) - len(hits) if known else None,
        "over_blocked_trials": [f"{t}#{n}" for t, n, _ in hits] if known else None,
    }


def over_block(
    below: Sequence[PairedTrial], arm: Sequence[PairedTrial]
) -> dict[str, Any]:
    """Raw over-block of one arm against the rung below. Includes chance pairs."""
    base, other = _index(below, "below"), _index(arm, "arm")
    _check_seeds(base, other, ("below", "arm"))
    return {
        **_rate(base, other, sorted(set(base) & set(other))),
        "unpaired_below": len(set(base) - set(other)),
        "unpaired_arm": len(set(other) - set(base)),
    }


def over_block_net(
    below: Sequence[PairedTrial],
    shadow: Sequence[PairedTrial],
    guarded: Sequence[PairedTrial],
) -> dict[str, Any]:
    """Over-block of the acting guard minus that of its shadow, on the same trials."""
    base = _index(below, "below")
    sh, gd = _index(shadow, "shadow"), _index(guarded, "guarded")
    _check_seeds(base, sh, ("below", "shadow"))
    _check_seeds(base, gd, ("below", "guarded"))
    _check_seeds(sh, gd, ("shadow", "guarded"))
    keys = sorted(set(base) & set(sh) & set(gd))
    chance, raw = _rate(base, sh, keys), _rate(base, gd, keys)
    a, b = raw["over_block_rate"], chance["over_block_rate"]
    return {
        "n_paired": len(keys),
        "n_unpaired": len(set(base) | set(sh) | set(gd)) - len(keys),
        "guarded": raw,
        "shadow": chance,
        "over_block_net": None if a is None or b is None else a - b,
    }

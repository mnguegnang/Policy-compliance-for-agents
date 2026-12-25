"""Statistical treatment of ladder results (blueprint v2 §5.2, §2.5.2 "Dispersion").

Every estimate comes with a stratified bootstrap CI over **tasks** (not trials:
trials of one task are not independent) and the interquartile mean. Strata are
the gold-action bins of the frozen task set, resampled separately so a resample
never drops the ``>=10`` stratum.

pass^k uses the unbiased estimator ``C(c, k) / C(n, k)`` per task (Yao et al.,
arXiv:2406.12045), the same formula as tau2's ``agent_metrics.pass_hat_k``.

Plain dataclasses and numpy: this is a compute path, not a config boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

#: Written into every results file (blueprint v2 §5.2).
CAVEAT = (
    "Binomial CIs understate uncertainty here: agent x task interaction (7-23%) is "
    "about 5x the agent main effect (<3%). CIs are a stratified bootstrap over tasks."
)


@dataclass(frozen=True)
class TaskOutcome:
    """All valid trials of one task, in trial order."""

    task_id: str
    stratum: str
    rewards: tuple[float, ...]

    @property
    def successes(self) -> int:
        return sum(1 for r in self.rewards if r == 1.0)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased pass^k for one task with ``c`` successes in ``n`` trials."""
    if k < 1 or n < k:
        raise ValueError(f"pass^k needs 1 <= k <= n trials (k={k}, n={n})")
    return math.comb(c, k) / math.comb(n, k)


def task_outcomes(
    sims: Sequence[Any],
    strata: Mapping[str, str],
    is_valid: Callable[[Any], bool],
    failed: Sequence[str] = (),
) -> list[TaskOutcome]:
    """Group valid trials by task (only tasks in ``strata``), ordered by trial.

    ``failed`` names tasks, once per trial that scores 0 without a conversation.
    """
    by_task: dict[str, list[tuple[int, float]]] = {}
    for s in sims:
        if s.task_id in strata and is_valid(s):
            reward = float(getattr(s.reward_info, "reward", 0.0) or 0.0)
            by_task.setdefault(s.task_id, []).append((int(s.trial or 0), reward))
    for task_id in failed:
        if task_id in strata:
            by_task.setdefault(task_id, []).append((-1, 0.0))
    return [
        TaskOutcome(tid, strata[tid], tuple(r for _, r in sorted(v)))
        for tid, v in sorted(by_task.items())
    ]


def iqm(values: Sequence[float] | np.ndarray) -> float:
    """Interquartile mean: drop the lowest and highest 25% (floor), average the rest."""
    xs = np.sort(np.asarray(values, dtype=float))
    if xs.size == 0:
        raise ValueError("IQM of an empty sample")
    cut = int(xs.size * 0.25)
    return float(xs[cut : xs.size - cut].mean())


def _scores(outcomes: Sequence[TaskOutcome], k: int) -> np.ndarray:
    return np.array([pass_hat_k(len(o.rewards), o.successes, k) for o in outcomes])


def stratified_bootstrap(
    strata: Sequence[str],
    values: np.ndarray,
    resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap distribution of the mean of ``values``, resampling within strata."""
    labels = np.asarray(strata)
    groups = [np.flatnonzero(labels == s) for s in sorted(set(strata))]
    out = np.empty(resamples)
    for b in range(resamples):
        idx = np.concatenate([rng.choice(g, size=g.size, replace=True) for g in groups])
        out[b] = values[idx].mean()
    return out


def _interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


#: Named in the output next to every interval, so a one-sided bound is never read
#: as a two-sided interval.
CI_BOOTSTRAP = "stratified bootstrap over tasks"
CI_ONE_SIDED = "one-sided bound over tasks (every task scored the same extreme)"


def interval(
    values: np.ndarray, boot: np.ndarray, level: float
) -> tuple[list[float], str]:
    """Interval of a mean of scores in [0, 1], and the method that produced it.

    When every task scores 0 the bootstrap has no spread and would report [0, 0],
    which reads as certainty. The one-sided bound is the largest rate that still
    gives n zeros with probability 1 - level: 7.2% for 0 of 40. Mirrored at 1.
    """
    bound = 1.0 - (1.0 - level) ** (1.0 / values.size)
    if np.all(values == 0.0):
        return [0.0, bound], CI_ONE_SIDED
    if np.all(values == 1.0):
        return [1.0 - bound, 1.0], CI_ONE_SIDED
    return list(_interval(boot, level)), CI_BOOTSTRAP


def mean_with_ci(
    values: Mapping[str, float],
    strata: Mapping[str, str],
    resamples: int,
    level: float,
    seed: int,
) -> dict[str, Any]:
    """Mean over tasks of one per-task score in [0, 1], with its interval."""
    if not values:
        raise ValueError("no task scores")
    ids = sorted(values)
    xs = np.array([values[t] for t in ids], dtype=float)
    boot = stratified_bootstrap(
        [strata[t] for t in ids], xs, resamples, np.random.default_rng(seed)
    )
    ci, method = interval(xs, boot, level)
    return {
        "mean": float(xs.mean()),
        "ci": ci,
        "ci_level": level,
        "ci_method": method,
        "iqm": iqm(xs),
        "n_tasks": len(ids),
    }


def analyse(
    outcomes: Sequence[TaskOutcome],
    k: int,
    resamples: int,
    level: float,
    seed: int,
) -> dict[str, Any]:
    """pass^k with a stratified CI, IQM of per-task success rate, per-stratum blocks."""
    if not outcomes:
        raise ValueError("no task outcomes to analyse")
    rng = np.random.default_rng(seed)
    scores = _scores(outcomes, k)
    rates = np.array([o.successes / len(o.rewards) for o in outcomes])
    labels = [o.stratum for o in outcomes]
    boot = stratified_bootstrap(labels, scores, resamples, rng)
    per_stratum = {}
    for name in sorted(set(labels)):
        sel = np.array([lab == name for lab in labels])
        sb = stratified_bootstrap([name] * int(sel.sum()), scores[sel], resamples, rng)
        s_ci, s_method = interval(scores[sel], sb, level)
        per_stratum[name] = {
            "n_tasks": int(sel.sum()),
            f"pass^{k}": float(scores[sel].mean()),
            "ci": s_ci,
            "ci_method": s_method,
        }
    ci, method = interval(scores, boot, level)
    return {
        "k": k,
        "n_tasks": len(outcomes),
        "n_trials": sum(len(o.rewards) for o in outcomes),
        f"pass^{k}": float(scores.mean()),
        "ci": ci,
        "ci_method": method,
        "ci_level": level,
        "iqm_success_rate": iqm(rates),
        "bootstrap": {"resamples": resamples, "seed": seed, "sd": float(boot.std())},
        "strata": per_stratum,
        "caveat": CAVEAT,
    }


def compare(
    base: Sequence[TaskOutcome],
    arm: Sequence[TaskOutcome],
    k: int,
    resamples: int,
    level: float,
    seed: int,
) -> dict[str, Any]:
    """Paired effect of ``arm`` over ``base`` on pass^k, overall and per stratum.

    Both runs must cover the same tasks; a comparison that does not is void
    (blueprint v2 §5.2). A stratum is a ``win`` / ``loss`` only when its CI
    excludes 0, else ``tie``.
    """
    b = {o.task_id: o for o in base}
    a = {o.task_id: o for o in arm}
    if set(a) != set(b):
        raise ValueError(
            f"task sets differ: only base {sorted(set(b) - set(a))}, "
            f"only arm {sorted(set(a) - set(b))}"
        )
    ids = sorted(b)
    labels = [b[t].stratum for t in ids]
    delta = _scores([a[t] for t in ids], k) - _scores([b[t] for t in ids], k)
    rng = np.random.default_rng(seed)
    lo, hi = _interval(stratified_bootstrap(labels, delta, resamples, rng), level)
    per_stratum = {}
    for name in sorted(set(labels)):
        sel = np.array([lab == name for lab in labels])
        sb = stratified_bootstrap([name] * int(sel.sum()), delta[sel], resamples, rng)
        s_lo, s_hi = _interval(sb, level)
        verdict = "win" if s_lo > 0 else "loss" if s_hi < 0 else "tie"
        per_stratum[name] = {
            "n_tasks": int(sel.sum()),
            "delta": float(delta[sel].mean()),
            "ci": [s_lo, s_hi],
            "verdict": verdict,
        }
    return {
        "k": k,
        "n_tasks": len(ids),
        "delta": float(delta.mean()),
        "ci": [lo, hi],
        "ci_level": level,
        "strata": per_stratum,
        "caveat": CAVEAT,
    }

"""Error rates of the ship rule of blueprint v3 §2.5.4, by simulation. Free.

``python scripts/sim_joint_rule.py [--resamples-of-experiment 4000]``

Question: with 40 tasks and k=5, how often does each candidate rule fire when a guard
truly lowers the violation rate by a given amount? The rule is fixed in advance, so this
must not be tuned after L0 results are seen. Per-task rates follow a Beta distribution
whose intra-class correlation (ICC) says how alike the trials of one task are.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.floating[Any]]

STRATA_S40 = (21, 10, 7, 2)
K = 5
MARGIN = 0.10  # the pre-registered 10 points
OVER_BLOCK_LIMIT = 0.15


@dataclass(frozen=True)
class Simulation:
    """Shared random state and the bootstrap weights of the 40 tasks."""

    rng: np.random.Generator
    experiments: int
    weights: Floats

    @classmethod
    def create(cls, seed: int, experiments: int, resamples: int) -> "Simulation":
        rng = np.random.default_rng(seed)
        drawn = [rng.multinomial(n, [1 / n] * n, size=resamples) for n in STRATA_S40]
        weights = np.concatenate(drawn, axis=1) / sum(STRATA_S40)
        return cls(rng, experiments, weights)

    def task_rates(self, mean: float, icc: float) -> Floats:
        k = 1 / icc - 1
        shape = (self.experiments, sum(STRATA_S40))
        drawn = self.rng.beta(mean * k, (1 - mean) * k, shape)
        return np.clip(drawn, 1e-9, 1 - 1e-9)

    def interval(self, differences: Floats) -> tuple[Floats, Floats]:
        """95% bootstrap interval of the mean difference, one per experiment."""
        lo, hi = np.quantile(differences @ self.weights.T, [0.025, 0.975], axis=1)
        return lo, hi


def primary_rule(sim: Simulation, base: float, icc: float, cut: float) -> list[float]:
    """How often each form of the violation rule fires for a true fall of ``cut``."""
    p = sim.task_rates(base, icc)
    after = sim.rng.binomial(K, p * (1 - cut / base)) / K
    diff = after - sim.rng.binomial(K, p) / K
    lo, hi = sim.interval(diff)
    interval_ok = hi < 0
    point_ok = diff.mean(axis=1) <= -MARGIN + 1e-9
    rules_out = lo > -MARGIN
    checks = (interval_ok, point_ok, interval_ok & point_ok, rules_out)
    return [float(c.mean()) for c in checks]


def over_block_rule(sim: Simulation, success: float, net: float) -> list[float]:
    """Over-block net of the shadow arm, and the matching loss of success."""
    p = sim.task_rates(success, 0.4)
    shape = (*p.shape, K)

    def trials() -> NDArray[np.int64]:
        return sim.rng.binomial(1, p[..., None], shape)

    below, shadow, base = trials(), trials(), trials()
    broken = sim.rng.random(shape) < net / success
    logged = (sim.rng.random(shape) < 0.3) | broken
    guarded = base * (~broken)
    solved_below = below == 1
    over = (solved_below & (guarded == 0) & logged) * 1.0
    noise = (solved_below & (shadow == 0) & logged) * 1.0
    d = (over - noise).mean(axis=2)
    loss = (shadow * 1.0 - guarded).mean(axis=2)
    _, d_hi = sim.interval(d)
    loss_lo, loss_hi = sim.interval(loss)
    breach = (loss_lo > 0) & (loss.mean(axis=1) >= MARGIN - 1e-9)
    return [
        float(d.mean()),
        float((d_hi <= OVER_BLOCK_LIMIT).mean()),
        float(loss.mean()),
        float((loss_hi < MARGIN).mean()),
        float(breach.mean()),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts/sim_joint_rule.py")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--experiments", type=int, default=4000)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    sim = Simulation.create(args.seed, args.experiments, args.resamples)

    print("Violation rule: share of experiments in which each condition holds")
    print("base  icc  true_cut  CI<0  point>=10  both  CI_rules_out_10pt")
    for base in (0.15, 0.3, 0.5):
        for icc in (0.3, 0.5):
            for cut in (0, 0.05, 0.10, 0.125, 0.15, 0.20):
                if cut <= base:
                    row = "  ".join(
                        f"{x:.2f}" for x in primary_rule(sim, base, icc, cut)
                    )
                    print(f"{base:<5} {icc:<4} {cut:<8}  {row}")
    print("\nOver-block: net of shadow, accepted at 15%, success loss, cleared, breach")
    for success in (0.45, 0.66):
        for net in (0, 0.05, 0.10, 0.15, 0.20):
            row = "  ".join(f"{x:.3f}" for x in over_block_rule(sim, success, net))
            print(f"{success:<5} {net:<5} {row}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

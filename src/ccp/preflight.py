"""Checks every paid run must pass before its first call, in one place.

Shared by ``ccp.dry_run`` and ``ccp.baseline`` so a new entry point cannot forget one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from ccp.config import Config
from ccp.costs import budget_state, format_estimate
from ccp.prices import PriceCheck, resolve
from ccp.pricing import PricingError, require_prices
from ccp.provenance import PinnedArgumentDropped, check_pinned_args

EXIT_UNPRICED_MODEL = 7
EXIT_PRICE_RISE = 9
EXIT_PROJECT_BUDGET = 10
EXIT_PINNED_ARG_DROPPED = 11


class Refused(RuntimeError):
    """The run must not start. ``code`` is the process exit code."""

    def __init__(self, code: int, reason: str) -> None:
        super().__init__(reason)
        self.code = code


def load_prices(cfg: Config, models: Sequence[str]) -> PriceCheck:
    """Read today's prices and make them this run's price table."""
    check = resolve(cfg, models)
    cfg.pricing = check.table()
    return check


def spend_ceiling(cfg: Config, results_dir: Path, wanted: float) -> float:
    """The run's own ceiling, or what is left of the project budget if less."""
    return min(wanted, budget_state(cfg, results_dir)["left_usd"])


def show(estimate: Mapping[str, Any], check: PriceCheck) -> None:
    print(format_estimate(estimate, check.as_dict()))


def refuse_if_unsafe(
    cfg: Config,
    models: Sequence[str],
    check: PriceCheck,
    estimate: Mapping[str, Any],
    results_dir: Path,
) -> None:
    """Raise :class:`Refused` on a price, argument or budget problem."""
    try:
        require_prices(cfg.pricing, list(models))
    except PricingError as exc:
        raise Refused(EXIT_UNPRICED_MODEL, str(exc)) from exc
    if check.blocked:
        raise Refused(
            EXIT_PRICE_RISE,
            "; ".join(check.blocked)
            + ". Accept with `python -m ccp.prices --refresh`, then run again.",
        )
    try:
        for model in dict.fromkeys(models):
            check_pinned_args(cfg, model)
    except PinnedArgumentDropped as exc:
        raise Refused(EXIT_PINNED_ARG_DROPPED, str(exc)) from exc
    state = budget_state(cfg, results_dir)
    expected = float(estimate["total_usd"] or 0.0)
    if state["spent_usd"] + expected > state["max_usd"]:
        raise Refused(
            EXIT_PROJECT_BUDGET,
            f"project budget: ${state['spent_usd']:.2f} spent + ${expected:.2f} "
            f"expected > ${state['max_usd']:.2f} (cost.project_max_usd)",
        )

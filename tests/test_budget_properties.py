"""Property-based and metamorphic tests for the budget guard (LOG-046).

A state machine fires random call sequences at the guard and checks, after every
call, the rules that must always hold (QuickCheck idea, Claessen & Hughes 2000 §2;
Hypothesis stateful testing). The metamorphic tests compare two executions where
no single expected output exists (Segura et al. 2016 §2).

Boundary rule under test: a call is refused *before* it starts once a ceiling is
reached; token and spend ceilings may be overshot by the one call that crossed them.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import hypothesis.strategies as st

# LiteLLM loads this on the first priced call (0.5 s); that is not part of any example.
import litellm.litellm_core_utils.token_counter  # noqa: F401
from hypothesis import given, settings
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

import ccp.budget as budget_mod
from ccp.budget import BudgetExceededError, BudgetGuard
from ccp.config import BudgetConfig

TOKENS = st.integers(min_value=0, max_value=5_000)
COST = st.floats(min_value=0, max_value=0.5, allow_nan=False)


def _resp(prompt: int, completion: int, cost: float) -> Any:
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
        _cost=cost,
    )


def _cost_from_response(response: Any, model: str) -> float:
    return float(getattr(response, "_cost", 0.0))


def _accepted(guard: BudgetGuard, calls: list[int]) -> int:
    """Feed one prompt-token count per call; return how many the guard admitted."""
    fn = guard.wrap(lambda **kw: kw["response"])
    n = 0
    for tokens in calls:
        try:
            fn(model="m", response=_resp(tokens, 0, 0.0))
            n += 1
        except BudgetExceededError:
            pass
    return n


class GuardMachine(RuleBasedStateMachine):
    """Random call sequences against one guard; invariants checked after each step."""

    def __init__(self) -> None:
        super().__init__()
        self._orig_cost = budget_mod._cost_of
        budget_mod._cost_of = _cost_from_response  # type: ignore[assignment]

    def teardown(self) -> None:
        budget_mod._cost_of = self._orig_cost  # type: ignore[assignment]

    @initialize(
        max_calls=st.integers(1, 30),
        max_tokens=st.integers(1, 40_000),
        max_spend=st.floats(0.01, 5.0, allow_nan=False),
    )
    def setup(self, max_calls: int, max_tokens: int, max_spend: float) -> None:
        self.limits = BudgetConfig(
            max_llm_calls=max_calls,
            max_tokens_total=max_tokens,
            max_spend_usd=max_spend,
        )
        self.guard = BudgetGuard(limits=self.limits)
        self.made = 0
        self.prev = (0, 0, 0.0)
        self.was_breached = False
        self.refused_while_breached_ran = False

    @rule(prompt=TOKENS, completion=TOKENS, cost=COST)
    def call(self, prompt: int, completion: int, cost: float) -> None:
        breached_before = self.guard.breach is not None
        ran = {"n": 0}

        def fn(**kw: Any) -> Any:
            ran["n"] += 1
            return _resp(prompt, completion, cost)

        try:
            self.guard.wrap(fn)(model="m")
            self.made += 1
        except BudgetExceededError:
            pass
        if breached_before and ran["n"]:
            self.refused_while_breached_ran = True

    @invariant()
    def counters_never_decrease(self) -> None:
        if not hasattr(self, "guard"):
            return
        now = (self.guard.calls, self.guard.total_tokens, self.guard.cost_usd)
        assert all(a >= b for a, b in zip(now, self.prev))
        self.prev = now

    @invariant()
    def call_ceiling_is_hard(self) -> None:
        if hasattr(self, "guard"):
            assert self.made <= self.limits.max_llm_calls
            assert self.guard.calls == self.made

    @invariant()
    def breach_is_sticky_and_blocks(self) -> None:
        if not hasattr(self, "guard"):
            return
        if self.was_breached:
            assert self.guard.breach is not None
        self.was_breached = self.guard.breach is not None
        assert not self.refused_while_breached_ran

    @invariant()
    def crossing_a_ceiling_always_breaches(self) -> None:
        if not hasattr(self, "guard"):
            return
        g = self.guard
        if g.total_tokens >= self.limits.max_tokens_total:
            assert g.breach is not None
        if g.cost_usd >= self.limits.max_spend_usd:
            assert g.breach is not None


TestGuardMachine = GuardMachine.TestCase
TestGuardMachine.settings = settings(max_examples=200, stateful_step_count=40)


class TestMetamorphic:
    @given(
        n=st.integers(0, 20_000),
        k=st.integers(1, 8),
        ceiling=st.integers(1, 20_000),
    )
    def test_splitting_tokens_preserves_whether_ceiling_is_reached(
        self, n: int, k: int, ceiling: int
    ) -> None:
        """MR1: one call of n tokens vs k calls summing to n, all admitted.

        With the call ceiling out of the way, the final total is n either way, so
        the token breach must agree. Only the *last* call may cross the ceiling in
        the split run, so admit all k by giving the earlier ones the remainder.
        """
        parts = [n // k] * k
        parts[-1] += n - sum(parts)
        if sum(parts[:-1]) >= ceiling:  # split run would stop early: not comparable
            return
        limits = BudgetConfig(
            max_llm_calls=100, max_tokens_total=ceiling, max_spend_usd=1e9
        )
        one, many = BudgetGuard(limits=limits), BudgetGuard(limits=limits)
        assert _accepted(one, [n]) == 1
        assert _accepted(many, parts) == k
        assert (one.breach is None) == (many.breach is None)
        assert one.total_tokens == many.total_tokens == n

    @given(
        calls=st.lists(st.integers(0, 3_000), max_size=25),
        low=st.integers(1, 30_000),
        extra=st.integers(0, 30_000),
    )
    def test_raising_the_ceiling_never_admits_fewer_calls(
        self, calls: list[int], low: int, extra: int
    ) -> None:
        """MR2: same sequence, higher token ceiling => at least as many admitted."""

        def run(ceiling: int) -> int:
            limits = BudgetConfig(
                max_llm_calls=100, max_tokens_total=ceiling, max_spend_usd=1e9
            )
            return _accepted(BudgetGuard(limits=limits), calls)

        assert run(low + extra) >= run(low)

    @given(calls=st.lists(st.integers(0, 3_000), min_size=1, max_size=25))
    def test_overshoot_is_at_most_the_crossing_call(self, calls: list[int]) -> None:
        """Tokens admitted before the last admitted call stay below the ceiling."""
        ceiling = max(1, sum(calls) // 2)
        guard = BudgetGuard(
            limits=BudgetConfig(
                max_llm_calls=100, max_tokens_total=ceiling, max_spend_usd=1e9
            )
        )
        n = _accepted(guard, calls)
        assert sum(calls[: n - 1]) < ceiling if n else True

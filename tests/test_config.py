"""The shipped config.yaml matches decisions the blueprint has frozen."""

from __future__ import annotations

from ccp.config import Config
from ccp.router import provider_of


def test_guard_chain_drops_llama_guard_and_falls_back_cross_provider() -> None:
    """Blueprint 1.5 (revised at M0): llama-guard-4-12b's 8K window cannot hold
    the ~5K-token telecom policy plus dialogue; fallback must change provider."""
    chain = Config.load().router.chains["guard"]
    assert not any("llama-guard" in m for m in chain)
    assert len({provider_of(m) for m in chain}) >= 2


def test_scored_chains_are_one_deployment_each() -> None:
    """DEC-018 and DEC-021: agent and customer on DeepInfra, no fallback."""
    cfg = Config.load()
    for run in (cfg.dry_run, cfg.baseline):
        for chain in (run.agent_chain, run.user_chain):
            assert cfg.router.chains[chain] == ["deepinfra/openai/gpt-oss-120b"]
    assert cfg.router.chains["agent"] == [cfg.t0.agent]


def test_reasoning_effort_is_pinned_and_sent_to_tau2() -> None:
    cfg = Config.load()
    args = cfg.generation.tau2_llm_args()
    assert args["reasoning_effort"] == cfg.generation.reasoning_effort
    assert args["temperature"] == cfg.generation.temperature

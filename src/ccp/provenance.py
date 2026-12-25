"""Everything a report needs to be understood without MLflow (W3), and the check
that pinned request arguments really reach the provider (W7).
"""

from __future__ import annotations

from typing import Any, Mapping

from ccp import manual
from ccp.config import Config
from ccp.router import provider_of

#: Arguments the comparison depends on. A provider that never sees one of them
#: runs a different experiment from the one the report describes.
PINNED = ("temperature", "reasoning_effort", "seed")


class PinnedArgumentDropped(RuntimeError):
    """LiteLLM would silently remove a pinned argument for this model."""


def provider_params(model: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """The parameters LiteLLM would send, computed offline.

    ``drop_params`` is set the way tau2 sets it (``llm_utils.py:71``).
    """
    import litellm
    from litellm.utils import get_optional_params

    provider, _, model_id = model.partition("/")
    skip = {"num_retries", "model", "tool_choice", "timeout"}
    previous = litellm.drop_params
    litellm.drop_params = True
    try:
        sent = get_optional_params(
            model=model_id,
            custom_llm_provider=provider,
            **{k: v for k, v in args.items() if k not in skip},
        )
    finally:
        litellm.drop_params = previous
    return {k: v for k, v in sent.items() if k != "extra_body" or v}


def check_pinned_args(cfg: Config, model: str) -> dict[str, Any]:
    """Parameters that will be sent to ``model``; raises if a pinned one is lost."""
    args = {**cfg.generation.tau2_llm_args(model), "seed": cfg.generation.seed}
    sent = provider_params(model, args)
    lost = [name for name in PINNED if sent.get(name) != args[name]]
    if lost:
        raise PinnedArgumentDropped(f"{model}: {lost} would not reach the provider")
    return sent


def settings(
    cfg: Config, agent_model: str, user_model: str, sent_args: Mapping[str, Any]
) -> dict[str, Any]:
    """Run settings, versions and commits for the JSON report.

    ``sent_args`` are the settings observed on real requests, per component. ``top_p``
    is absent on purpose: tau2 never sends it.
    """
    from ccp.tracking import context_tags

    tags = context_tags("", "")
    return {
        "temperature": cfg.generation.temperature,
        "seed": cfg.generation.seed,
        "reasoning_effort": cfg.generation.reasoning_effort,
        "arm": cfg.baseline.arm,
        "layers": cfg.baseline.layers,
        "manual": cfg.baseline.manual,
        "policy_sha256": manual.policy_sha256(cfg.baseline.manual),
        "models": {"agent": agent_model, "user": user_model},
        "hosts": {"agent": provider_of(agent_model), "user": provider_of(user_model)},
        "litellm_version": tags["ccp.litellm_version"],
        "tau2_commit": tags["ccp.tau2_commit"],
        "git_sha": tags["ccp.git_sha"],
        "git_dirty": tags["ccp.git_dirty"],
        "args_sent": {name: list(sent) for name, sent in sent_args.items()},
        "args_reaching_provider": {
            "agent": check_pinned_args(cfg, agent_model),
            "user": check_pinned_args(cfg, user_model),
        },
    }

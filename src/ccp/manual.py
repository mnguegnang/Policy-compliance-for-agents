"""Which telecom manual the agent receives (blueprint v3.2 §3.2a, W15).

``original`` is tau2's text. ``corrected`` says in 7 places that a tool belongs to the
customer (``configs/manuals/corrected.yaml``). tau2 refuses to register a second
``telecom`` domain and its scorer looks the domain up by name, so the existing registry
entry is replaced for the duration of a run. Nothing in ``vendor/`` is edited.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal

import yaml

ManualVersion = Literal["original", "corrected"]
DOMAIN = "telecom"
EDITS_FILE = Path(__file__).resolve().parents[2] / "configs/manuals/corrected.yaml"


class ManualMismatch(RuntimeError):
    """The policy text is not the one the corrections were written for."""


def load_edits(path: Path = EDITS_FILE) -> list[dict[str, str]]:
    """The corrections as ``place``, ``old`` and ``new``; an added line keeps its anchor."""
    edits = []
    for e in yaml.safe_load(path.read_text(encoding="utf-8"))["edits"]:
        if "after" in e:
            e = {
                "place": e["place"],
                "old": e["after"],
                "new": f"{e['after']}\n{e['add']}",
            }
        edits.append(e)
    return edits


def correct(policy: str) -> str:
    """``policy`` with every correction applied; raises if one text is not there once."""
    edits = load_edits()
    wrong = {e["place"]: n for e in edits if (n := policy.count(e["old"])) != 1}
    if wrong:
        raise ManualMismatch(f"texts not found exactly once: {wrong}")
    for e in edits:
        policy = policy.replace(e["old"], e["new"])
    return policy


def policy_text(version: ManualVersion) -> str:
    """The full policy the agent receives with this manual."""
    from tau2.registry import registry

    text = str(registry.get_env_constructor(DOMAIN)().get_policy())
    return correct(text) if version == "corrected" else text


def policy_sha256(version: ManualVersion) -> str:
    return sha256(policy_text(version))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@contextmanager
def installed(version: ManualVersion) -> Iterator[None]:
    """Give every telecom environment built inside the block this manual."""
    if version == "original":
        yield
        return
    from tau2.registry import registry

    original = registry.get_env_constructor(DOMAIN)
    correct(original().get_policy())  # refuse before the first call, not inside a trial

    def corrected_environment(*args: Any, **kwargs: Any) -> Any:
        env = original(*args, **kwargs)
        env.policy = correct(env.policy)
        return env

    registry._domains[DOMAIN] = corrected_environment
    try:
        yield
    finally:
        registry._domains[DOMAIN] = original

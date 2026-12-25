"""Refuse to resume a run whose configuration changed (W1).

tau2 resumes with a warning and keeps the old trials, so one result could mix two
models under one name. This module writes everything that can change a trial into the
run directory and compares it before every later invocation.

Left out on purpose: ``num_trials`` (a pilot must be able to grow to full k), budgets,
prices and concurrency. They change how much runs, not what a trial does.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ccp import compat
from ccp.config import REPO_ROOT, Config

FILE_NAME = "ccp_fingerprint.json"
VENDOR = REPO_ROOT / "vendor" / "tau2-bench"


class ConfigChanged(RuntimeError):
    """The run directory holds trials made under another configuration."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_digest(path: str | Path) -> str:
    return _sha(Path(path).read_text(encoding="utf-8"))


def _harness_state() -> dict[str, str]:
    """The tau2 code actually on disk, not only the commit it should be at."""
    from ccp.tracking import _git, tau2_commit

    head = _git("-C", str(VENDOR), "rev-parse", "HEAD")
    diff = _git("-C", str(VENDOR), "diff", "HEAD")
    return {
        "tau2_commit": head or tau2_commit() or "unknown",
        "tau2_local_changes": _sha(diff) if diff else "none",
    }


def build(
    cfg: Config,
    agent_model: str,
    user_model: str,
    task_ids: Sequence[str],
    split: str,
    max_steps: int,
    versions: Mapping[str, str],
) -> dict[str, Any]:
    """Every setting that can change a trial. ``versions`` names prompts and guards."""
    from ccp.tracking import _version

    gen = cfg.generation
    return {
        "agent_model": agent_model,
        "user_model": user_model,
        "agent_args": cfg.tau2_llm_args(agent_model),
        "user_args": cfg.tau2_llm_args(user_model),
        "seed": gen.seed,
        "domain": "telecom",
        "task_split_name": split,
        "task_ids": sorted(task_ids),
        "max_steps": max_steps,
        "litellm_version": _version("litellm"),
        "wire_format": file_digest(compat.__file__),
        **_harness_state(),
        "versions": dict(versions),
    }


def digest(content: Mapping[str, Any]) -> str:
    return _sha(json.dumps(content, sort_keys=True))


def verify(run_dir: Path, current: Mapping[str, Any]) -> None:
    """Raise unless ``run_dir`` is new or was made with exactly ``current``."""
    if not (run_dir / "results.json").exists():
        return
    path = run_dir / FILE_NAME
    if not path.is_file():
        raise ConfigChanged(
            f"{run_dir} holds trials but no {FILE_NAME}: their configuration is unknown"
        )
    saved = json.loads(path.read_text(encoding="utf-8"))["content"]
    if digest(saved) == digest(current):
        return
    changed = sorted(
        k for k in {*saved, *current} if saved.get(k) != dict(current).get(k)
    )
    raise ConfigChanged(f"{run_dir} was made with other settings; changed: {changed}")


def write(run_dir: Path, current: Mapping[str, Any]) -> None:
    """Record the configuration before the first trial. Call ``verify`` first."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / FILE_NAME
    payload = {"sha256": digest(current), "content": dict(current)}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)

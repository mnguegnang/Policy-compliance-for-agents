"""W1: a run directory accepts only the configuration it was made with."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ccp import fingerprint as fp
from ccp.config import Config


def build(cfg: Config, **changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        agent_model="groq/a",
        user_model="groq/b",
        task_ids=["t1", "t2"],
        split="train",
        max_steps=200,
        versions={"guard": "none", "prompt": "default"},
    )
    return fp.build(cfg, **{**base, **changes})


@pytest.fixture
def cfg() -> Config:
    return Config.load()


@pytest.fixture
def started(cfg: Config, tmp_path: Path) -> Path:
    """A run directory that already holds trials."""
    fp.write(tmp_path, build(cfg))
    (tmp_path / "results.json").write_text("{}")
    return tmp_path


@pytest.mark.parametrize(
    "change",
    [
        {"agent_model": "deepinfra/a"},
        {"user_model": "groq/c"},
        {"task_ids": ["t1"]},
        {"split": "test"},
        {"max_steps": 20},
        {"versions": {"guard": "v1", "prompt": "default"}},
        {"versions": {"guard": "none", "prompt": "gepa-1"}},
    ],
)
def test_each_changed_setting_is_refused(
    cfg: Config, started: Path, change: dict[str, Any]
) -> None:
    with pytest.raises(fp.ConfigChanged, match="other settings"):
        fp.verify(started, build(cfg, **change))


@pytest.mark.parametrize(
    "field,value", [("temperature", 0.7), ("seed", 1), ("reasoning_effort", "high")]
)
def test_each_changed_generation_setting_is_refused(
    cfg: Config, started: Path, field: str, value: Any
) -> None:
    setattr(cfg.generation, field, value)
    with pytest.raises(fp.ConfigChanged):
        fp.verify(started, build(cfg))


@pytest.mark.parametrize(
    "state",
    [
        {"tau2_commit": "other", "tau2_local_changes": "none"},
        {"tau2_commit": None, "tau2_local_changes": "edited"},
    ],
)
def test_a_changed_harness_is_refused(
    cfg: Config, started: Path, monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]
) -> None:
    real = fp._harness_state()
    changed = {k: v if v is not None else real[k] for k, v in state.items()}
    monkeypatch.setattr(fp, "_harness_state", lambda: changed)
    with pytest.raises(fp.ConfigChanged, match="tau2"):
        fp.verify(started, build(cfg))


def test_same_settings_and_more_trials_are_accepted(cfg: Config, started: Path) -> None:
    """A pilot must be able to grow to full k, at another price and budget."""
    cfg.baseline.num_trials = 9
    cfg.baseline.budget_margin = 5.0
    cfg.pricing = {}
    fp.verify(started, build(cfg, task_ids=["t2", "t1"]))


def test_trials_of_unknown_origin_are_refused(cfg: Config, tmp_path: Path) -> None:
    (tmp_path / "results.json").write_text("{}")
    with pytest.raises(fp.ConfigChanged, match="unknown"):
        fp.verify(tmp_path, build(cfg))


def test_a_new_directory_is_accepted(cfg: Config, tmp_path: Path) -> None:
    fp.verify(tmp_path / "new", build(cfg))

"""W15 and W14: the corrected manual, and a run directory that knows which one it used."""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

import pytest
from tau2.registry import registry

import ccp.baseline as bl
from ccp import fingerprint, manual
from ccp.config import REPO_ROOT, Config

DOMAIN_DIR = REPO_ROOT / "vendor/tau2-bench/data/tau2/domains/telecom"


def current_policy() -> str:
    return str(registry.get_env_constructor("telecom")().get_policy())


def test_both_versions_differ_in_exactly_the_seven_places() -> None:
    old, new = (manual.policy_text(v).splitlines() for v in ("original", "corrected"))
    diff = [
        x for x in difflib.ndiff(old, new) if x[:2] in ("- ", "+ ")  # not the hints
    ]
    removed = [x[2:] for x in diff if x[0] == "-"]
    added = [x[2:] for x in diff if x[0] == "+"]
    assert (len(removed), len(added)) == (6, 7)
    changes = manual.load_edits()
    assert len(changes) == 7
    assert set(removed) == {e["old"] for e in changes if "\n" not in e["new"]}
    assert {e["new"].split("\n")[-1] for e in changes} == set(added)


@pytest.mark.parametrize("edit", manual.load_edits(), ids=lambda e: e["place"])
def test_each_text_is_at_the_place_the_blueprint_names(edit: dict[str, str]) -> None:
    """Places are ``file, line n`` or ``file, after line n``."""
    file, where = edit["place"].split(", ")
    lines = (DOMAIN_DIR / file).read_text(encoding="utf-8").splitlines()
    assert lines[int(where.split()[-1]) - 1] == edit["old"]


def test_nothing_but_ownership_was_added() -> None:
    """No word about transfers or trying harder: that would be another experiment."""
    for e in manual.load_edits():
        new = e["new"].lower()
        assert not [w for w in ("transfer", "human", "try", "before you") if w in new]


@pytest.mark.parametrize("change", ["missing", "twice"])
def test_a_changed_source_text_is_refused(change: str) -> None:
    text, anchor = manual.policy_text("original"), manual.load_edits()[3]["old"]
    text = text.replace(anchor, "") if change == "missing" else f"{text}\n{anchor}"
    with pytest.raises(manual.ManualMismatch, match="line 83"):
        manual.correct(text)


class TestSwap:
    def test_only_inside_the_block(self) -> None:
        before = registry.get_env_constructor("telecom")
        with manual.installed("corrected"):
            assert current_policy() == manual.correct(before().get_policy())
            assert "You cannot call them yourself" in current_policy()
        assert registry.get_env_constructor("telecom") is before

    def test_original_is_untouched(self) -> None:
        before = registry.get_env_constructor("telecom")
        with manual.installed("original"):
            assert registry.get_env_constructor("telecom") is before

    def test_restored_after_an_error(self) -> None:
        before = registry.get_env_constructor("telecom")
        with pytest.raises(RuntimeError), manual.installed("corrected"):
            raise RuntimeError
        assert registry.get_env_constructor("telecom") is before

    def test_refuses_before_the_run_starts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = registry.get_env_constructor("telecom")()
        env.policy = "another policy"
        monkeypatch.setitem(registry._domains, "telecom", lambda: env)
        with pytest.raises(manual.ManualMismatch), manual.installed("corrected"):
            pytest.fail("the run started")

    def test_database_and_tools_are_the_same(self) -> None:
        plain = registry.get_env_constructor("telecom")()
        with manual.installed("corrected"):
            env = registry.get_env_constructor("telecom")()
        assert env.get_db_hash() == plain.get_db_hash()
        assert [t.name for t in env.get_tools()] == [t.name for t in plain.get_tools()]


class TestRunIdentity:
    def _fingerprint(self, cfg: Config) -> dict[str, Any]:
        return bl.run_fingerprint(cfg, bl.plan(cfg, "pilot", []))

    def test_the_fingerprint_holds_the_policy_the_agent_receives(self) -> None:
        cfg = Config.load()
        cfg.baseline.manual, cfg.baseline.arm = "corrected", "L2"
        v = self._fingerprint(cfg)["versions"]
        with manual.installed("corrected"):
            assert v["policy_sha256"] == manual.sha256(current_policy())
        assert (v["arm"], v["layers"], v["manual"]) == ("L2", "L2", "corrected")

    def test_another_manual_is_refused_on_resume(self, tmp_path: Path) -> None:
        """tau2 leaves the policy out of its own check (runner/checkpoint.py:99)."""
        cfg = Config.load()
        fingerprint.write(tmp_path, self._fingerprint(cfg))
        (tmp_path / "results.json").write_text("{}")
        fingerprint.verify(tmp_path, self._fingerprint(cfg))
        cfg.baseline.manual = "corrected"
        with pytest.raises(fingerprint.ConfigChanged, match="versions"):
            fingerprint.verify(tmp_path, self._fingerprint(cfg))

    def test_an_edited_manual_is_refused_on_resume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Same version name, other text."""
        cfg = Config.load()
        cfg.baseline.manual = "corrected"
        fingerprint.write(tmp_path, self._fingerprint(cfg))
        (tmp_path / "results.json").write_text("{}")
        text = manual.EDITS_FILE.read_text(encoding="utf-8")
        other = tmp_path / "corrected.yaml"
        other.write_text(text.replace("and to tell you the result", "and to report"))
        load = manual.load_edits
        monkeypatch.setattr(manual, "load_edits", lambda: load(other))
        with pytest.raises(fingerprint.ConfigChanged):
            fingerprint.verify(tmp_path, self._fingerprint(cfg))

    def test_another_customer_model_is_refused_on_resume(self, tmp_path: Path) -> None:
        cfg = Config.load()
        fingerprint.write(tmp_path, self._fingerprint(cfg))
        (tmp_path / "results.json").write_text("{}")
        cfg.router.chains["user_simulator"] = [cfg.t0.customers[1]]
        with pytest.raises(fingerprint.ConfigChanged, match="user_model"):
            fingerprint.verify(tmp_path, self._fingerprint(cfg))

    def test_labels_come_from_the_arm(self) -> None:
        from ccp.tracking import rung_params

        cfg = Config.load()
        assert bl.trace_context(cfg).rung == "L0"
        cfg.baseline.arm, cfg.baseline.manual = "T0-x", "corrected"
        assert bl.trace_context(cfg).rung == "T0-x"
        params = rung_params(cfg, bl.plan(cfg, "pilot", []), 200)
        assert params["layers"] == "L2"
        assert params["policy_sha256"] == manual.policy_sha256("corrected")
        assert json.dumps(params)

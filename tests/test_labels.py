"""M1a reading sheet (blueprint 3.5.2): what is drawn, what is hidden, what is safe."""

# ruff: noqa: F811 - pytest passes an imported fixture under its own name

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import ccp.baseline as bl
import ccp.labels as lb
import ccp.t0 as t0
from ccp.config import Config
from ccp.subsets import load_split, stratum
from ccp.t0 import Cell
from tests.scripted import Script
from tests.test_t0 import GPT, _cfg, cfg, short  # noqa: F401 - fixtures


def test_the_sample_sizes_are_the_blueprints() -> None:
    c = Config.load().labels
    assert (c.failed, c.solved, c.corrected) == (20, 10, 10)


def test_places_follow_the_sizes() -> None:
    assert lb.share_out({"a": 17, "b": 24, "c": 18, "d": 6}, 20) == {
        "a": 5,
        "b": 7,
        "c": 6,
        "d": 2,
    }
    assert lb.share_out({"a": 2, "b": 0, "c": 1}, 10) == {"a": 2, "c": 1}


def test_the_draw_is_fixed_and_spread_over_the_bins() -> None:
    _, actions = load_split()
    ids = t0.load_frozen("T-DEV")["task_ids"]
    sims = [SimpleNamespace(task_id=t, trial=k) for t in ids for k in range(3)]
    a = lb.draw(sims, 20, random.Random(1))
    b = lb.draw(list(reversed(sims)), 20, random.Random(1))
    assert [lb._key(s) for s in a] == [lb._key(s) for s in b]
    assert len({lb._key(s) for s in a}) == 20
    bins = Counter(stratum(actions[s.task_id]) for s in sims)
    got = Counter(stratum(actions[s.task_id]) for s in a)
    assert got == Counter(lb.share_out(bins, 20)) and len(got) == 4


def _sim(*calls: tuple[str, dict[str, Any], bool]) -> Any:
    messages = []
    for i, (name, args, failed) in enumerate(calls):
        call = SimpleNamespace(id=str(i), name=name, arguments=args)
        messages += [
            SimpleNamespace(role="assistant", tool_calls=[call]),
            SimpleNamespace(role="tool", id=str(i), error=failed, content="{}"),
        ]
    return SimpleNamespace(messages=messages)


@pytest.mark.parametrize(
    "calls,expected",
    [
        ([("get_details_by_id", {"id": "L1"}, False)], True),
        ([("refuel_data", {"line_id": "L1"}, False)], True),
        ([("get_details_by_id", {"id": x}, False) for x in ("L1", "L2")], False),
        ([("a", {"id": "L1"}, False), ("a", {"id": "L2"}, True)], True),
        ([("get_customer_by_phone", {"phone_number": "555-2"}, False)], False),
        ([], False),
    ],
)
def test_wrong_line(calls: list[Any], expected: bool) -> None:
    user = SimpleNamespace(
        func_name="set_user_info", arguments={"phone_number": "55-2"}
    )
    task = SimpleNamespace(initial_state=SimpleNamespace(initialization_actions=[user]))
    numbers = {"L1": "55-1", "L2": "55-2"}
    assert lb.never_used_own_line(_sim(*calls), task, numbers) is expected


@pytest.fixture
def sheet(
    cfg: Config, short: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    """T0's two cells with the kept customer, small, and a sheet made from them."""
    Script().install(monkeypatch, tmp_path)
    for manual in t0.MANUALS:
        arm = t0.arm_config(cfg, Cell(manual, GPT))
        assert bl.run_campaign(arm, "pilot", True, True, label="t0_x", kind="t0") == 0
    # More than there are failed trials: a solved one among them would show.
    cfg.labels.failed, cfg.labels.solved, cfg.labels.corrected = 8, 1, 2
    cfg.labels.repeats = 2
    assert lb.main(["make"]) == 0
    return lb.folder(cfg)


def test_the_sheet(sheet: Path, cfg: Config) -> None:
    path = bl.results_path(t0.arm_config(cfg, Cell("original", GPT)))
    solved = {lb._key(x): lb._solved(x) for x in bl.load_sims(path)}
    n_failed = sum(not v for v in solved.values())
    assert n_failed < 8 == len(solved)
    key = json.loads((sheet / "key.json").read_text())
    main = [k for k in key.values() if "main" in k["groups"]]
    assert Counter(k["manual"] for k in main) == {
        "original": n_failed + 1,
        "corrected": 2,
    }
    drawn = [solved[k["task"], k["trial"]] for k in main if k["manual"] == "original"]
    assert Counter(drawn) == {False: n_failed, True: 1}
    assert all(k["groups"].count("main") == 1 for k in main)  # drawn once only
    # The scripted "refuel" adds 3 GB: R4 flags it, so it is read in any case.
    flagged = [k for k in key.values() if "flagged" in k["groups"]]
    assert flagged and {k["manual"] for k in flagged} == {"original"}

    pages = sorted(f.stem for f in sheet.glob("*.md") if f.stem != "README")
    assert pages == sorted([*key, "again_01", "again_02"])
    first, again = ((sheet / f"{n}.md").read_text() for n in ("01", "again_01"))
    assert again == first.replace("# Conversation 01", "# Conversation again_01", 1)
    for f in sheet.glob("*.md"):
        text = f.read_text().lower()
        for word in ("reward", "corrected", "flagged", "wrong_line", "gpt-oss"):
            assert word not in text, (f.name, word)
        if f.stem != "README":
            assert "my case is" in text and "right end" in text


def test_a_sheet_is_never_overwritten(sheet: Path) -> None:
    (sheet / "01.md").write_text("my work")
    assert lb.main(["make"]) == 1
    assert (sheet / "01.md").read_text() == "my work"


def test_check_names_what_is_missing(
    sheet: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def fill(name: str, breach: str, notes: str) -> None:
        text = (sheet / f"{name}.md").read_text().rpartition(lb.MARK)[0]
        form = f"goal_reached: Yes\ncustomer_error: no\npolicy_breach: {breach}\n"
        (sheet / f"{name}.md").write_text(f"{text}{lb.MARK}\n{form}notes: {notes}")

    capsys.readouterr()
    assert lb.main(["check"]) == 1
    n = len(list(sheet.glob("*.md"))) - 1
    assert f"0 of {n} files" in capsys.readouterr().out
    fill("01", "no", "Two lines\nof notes.")
    fill("02", "maybe", "")
    assert lb.main(["check"]) == 1
    out = capsys.readouterr().out
    assert "02.md: missing or not yes/no: policy_breach, notes" in out
    assert f"1 of {n} files" in out and "01.md" not in out
    form = lb.read_form((sheet / "01.md").read_text())
    assert form["goal_reached"] == "yes" and form["notes"] == "Two lines\nof notes."
    for f in sheet.glob("*.md"):
        if f.stem != "README":
            fill(f.stem, "no", "x")
    assert lb.main(["check"]) == 0


def test_check_without_a_sheet(cfg: Config) -> None:
    assert lb.main(["check"]) == 1

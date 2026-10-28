"""Frozen task sets: reproducible, test-only, disjoint from train (blueprint 2.5.3)."""

from __future__ import annotations

from typing import Any

import pytest

import ccp.subsets as sub


@pytest.fixture(scope="module")
def split() -> tuple[dict[str, list[str]], dict[str, int]]:
    return sub.load_split()


class TestStratum:
    @pytest.mark.parametrize(
        "n,label",
        [
            (0, "<=3"),
            (3, "<=3"),
            (4, "4-6"),
            (6, "4-6"),
            (7, "7-9"),
            (9, "7-9"),
            (10, ">=10"),
            (25, ">=10"),
        ],
    )
    def test_boundaries(self, n: int, label: str) -> None:
        assert sub.stratum(n) == label


class TestFrozenSets:
    def test_s40_is_exactly_the_official_test_split(self, split: Any) -> None:
        splits, _ = split
        assert sub.load_frozen("S-40")["task_ids"] == splits["test"]

    def test_s24_reproduces_from_seed(self, split: Any) -> None:
        splits, actions = split
        assert sub.load_frozen("S-24")["task_ids"] == sub.build_s24(
            splits["test"], actions
        )

    def test_s24_allocation_and_keeps_every_long_task(self, split: Any) -> None:
        splits, actions = split
        s24 = sub.load_frozen("S-24")
        ids = s24["task_ids"]
        assert len(ids) == len(set(ids)) == 24
        assert s24["strata"] == sub.S24_ALLOCATION
        long_tasks = {i for i in splits["test"] if actions[i] >= 10}
        assert long_tasks and long_tasks <= set(ids)

    @pytest.mark.parametrize("name", ["S-40", "S-24"])
    def test_test_only_never_train(self, split: Any, name: str) -> None:
        splits, _ = split
        ids = set(sub.load_frozen(name)["task_ids"])
        assert ids <= set(splits["test"])
        assert not ids & set(splits["train"])

    def test_different_seed_gives_different_draw(self, split: Any) -> None:
        splits, actions = split
        a = sub.build_s24(splits["test"], actions, seed=sub.SEED)
        b = sub.build_s24(splits["test"], actions, seed=sub.SEED + 1)
        assert a != b  # the seed actually drives the draw


def test_write_refuses_to_overwrite_frozen_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Runs against a temp dir: a broken guard must never touch the real files."""
    monkeypatch.setattr(sub, "FROZEN_DIR", tmp_path)
    (tmp_path / "s-40.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="frozen"):
        sub.main(["--write"])
    assert (tmp_path / "s-40.json").read_text(encoding="utf-8") == "{}"


def test_allocation_larger_than_stratum_raises() -> None:
    with pytest.raises(ValueError, match="need"):
        sub.build_s24(["a"], {"a": 0})

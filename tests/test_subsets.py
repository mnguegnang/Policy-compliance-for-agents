"""Frozen task sets: reproducible, test-only, disjoint from train (blueprint 2.5.3)."""

from __future__ import annotations

from typing import Any

import pytest

import ccp.subsets as sub
from ccp.escalation import transfer_tasks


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

    def test_dev_and_screen_split_train_and_never_touch_test(self, split: Any) -> None:
        """Overlap would raise no error anywhere else (blueprint v3 §2.5.3)."""
        splits, actions = split
        dev, screen, final = (
            set(sub.load_frozen(n)["task_ids"]) for n in ("T-DEV", "T-SCREEN", "S-40")
        )
        assert (len(dev), len(screen), len(final)) == (34, 40, 40)
        assert not dev & screen and not dev & final and not screen & final
        assert dev | screen == set(splits["train"])
        gold = transfer_tasks()
        assert len(dev & gold) == len(screen & gold) == 4
        rebuilt = sub.build_t_dev(splits["train"], actions, gold)
        assert rebuilt == sub.load_frozen("T-DEV")["task_ids"]

    def test_m0b_set_is_a_reproducible_part_of_t_dev(self, split: Any) -> None:
        _, actions = split
        dev = sub.load_frozen("T-DEV")["task_ids"]
        rec, gold = sub.load_frozen("M0B-20"), transfer_tasks()
        ids = rec["task_ids"]
        assert len(set(ids)) == 20 and set(ids) <= set(dev)
        assert ids == sub.build_m0b(dev, actions, gold) and len(set(ids) & gold) == 2
        for name, n in sub.load_frozen("T-DEV")["strata"].items():
            assert abs(rec["strata"][name] - 20 * n / 34) < 1

    def test_dev_and_screen_have_similar_strata(self, split: Any) -> None:
        dev, screen = (sub.load_frozen(n)["strata"] for n in ("T-DEV", "T-SCREEN"))
        for name in sub.STRATA:
            assert abs(dev[name] / 34 - screen[name] / 40) < 0.05

    def test_disclosed_task_is_in_s40_only(self) -> None:
        assert sub.DISCLOSED_S40_TASK in sub.load_frozen("S-40")["task_ids"]
        assert sub.DISCLOSED_S40_TASK not in sub.load_frozen("T-DEV")["task_ids"]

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

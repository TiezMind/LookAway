"""Frozen training selections preserve blind provenance and video-level isolation."""
import importlib.util
from pathlib import Path

import pytest

from lookaway.video.bench import Item


def builder():
    path = Path(__file__).resolve().parents[1] / "scripts/video/build_items.py"
    spec = importlib.util.spec_from_file_location("build_video_items", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(i, picks, bench="llavavideo"):
    return {"bench": bench, "id": f"v/{i}/0", "video": "v", "answer": "A",
            "id_schema": 2, "picks": picks}


def test_retry_only_replaces_unknown_groups():
    mod = builder()
    original = [record(0, ["B"] * 4), record(1, [None] * 4), record(2, ["A"] * 4)]
    retry = [record(1, ["B"] * 4)]
    got = mod.merge_decisions(original, retry)
    assert [r["blind_solvable"] for r in got] == [False, False, True]
    assert got[1]["blind_stage"] == "retry8k"
    assert got[0]["blind_stage"] == "original2k"
    assert got[1]["prior_picks"] == [None] * 4


@pytest.mark.parametrize("bad", [
    [record(0, ["A"] * 4)],
    [record(1, ["B"] * 4), record(1, ["B"] * 4)],
    [{**record(1, ["B"] * 4), "answer": "B"}],
    [],
])
def test_bad_or_incomplete_retry_rejected(bad):
    mod = builder()
    with pytest.raises(ValueError):
        mod.merge_decisions([record(0, ["B"] * 4), record(1, [None] * 4)], bad)


def test_select_is_deterministic_capped_and_video_disjoint():
    mod = builder()
    items = [Item("llavavideo", f"v{i}/{q}/0", f"v{i}", "Q", ("a", "b"), "A")
             for i in range(40) for q in range(4)]
    rows = [{"bench": it.bench, "id": it.id, "video": it.video, "answer": it.answer,
             "id_schema": 2, "picks": ["B"] * 4, "blind_solvable": False} for it in items]
    got = mod.select(items, rows, seed=20261019, per_video=2)
    assert got == mod.select(items[::-1], rows[::-1], seed=20261019, per_video=2)
    assert len(got) == 80
    assert {r["partition"] for r in got} == {"sft", "rl", "val"}
    for video in {r["video"] for r in got}:
        group = [r for r in got if r["video"] == video]
        assert len(group) == 2 and len({r["partition"] for r in group}) == 1


def test_unknown_and_blind_solvable_never_selected():
    mod = builder()
    items = [Item("llavavideo", f"v/{i}/0", "v", "Q", ("a", "b"), "A") for i in range(3)]
    rows = [record(0, ["B"] * 4), record(1, [None] * 4), record(2, ["A"] * 4)]
    assert [r["id"] for r in mod.select(items, rows)] == ["v/0/0"]


def test_selection_rejects_annotation_mismatch():
    mod = builder()
    it = Item("llavavideo", "v/0/0", "v", "Q", ("a", "b"), "B")
    with pytest.raises(ValueError, match="annotation"):
        mod.select([it], [record(0, ["B"] * 4)])


def test_two_question_cap_cannot_be_relaxed():
    with pytest.raises(ValueError, match="two"):
        builder().select([], [], per_video=3)

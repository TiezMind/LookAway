"""A missing final answer is unknown, not evidence that a question needs video."""
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "blind_filter", Path(__file__).resolve().parents[1] / "scripts/video/blind_filter.py")
blind = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(blind)


@pytest.mark.parametrize(("picks", "expected"), [
    ([None, None, None, None], None),
    (["A", "B", None, "C"], None),
    (["A", "A", None, None], True),
    (["B", "B", "C", None], False),
    (["B", "B", "C", "D"], False),
])
def test_blind_decision_bounds_unknown_answers(picks, expected):
    assert blind.decision({"answer": "A", "picks": picks}) is expected


def test_incomplete_sample_group_is_rejected():
    with pytest.raises(ValueError, match="4"):
        blind.decision({"answer": "A", "picks": ["B"]})


def test_retry_selection_ignores_legacy_false_label():
    records = [
        {"bench": "toy", "id": "unknown", "answer": "A", "picks": [None] * 4, "blind_solvable": False},
        {"bench": "toy", "id": "keep", "answer": "A", "picks": ["B"] * 4, "blind_solvable": False},
        {"bench": "toy", "id": "drop", "answer": "A", "picks": ["A"] * 4, "blind_solvable": True},
    ]
    assert blind.resolved_keys(records) == {("toy", "keep"), ("toy", "drop")}


def test_multiple_annotation_records_for_one_video_have_unique_ids(tmp_path, monkeypatch):
    from lookaway.video import bench as B

    path = tmp_path / "qa.json"
    path.write_text(json.dumps([
        {"id": "same", "video": "academic_source/activitynet/same.mp4", "conversations": [
            {"value": "<image>\nQuestion one?\nA. yes\nB. no"}, {"value": "A"}]},
        {"id": "same", "video": "academic_source/activitynet/same.mp4", "conversations": [
            {"value": "<image>\nQuestion two?\nA. left\nB. right"}, {"value": "B"}]},
    ]))
    monkeypatch.setattr(B, "_raw", lambda *args: [path])
    B.load.cache_clear()
    try:
        items = B.load("llavavideo")
        assert len({it.id for it in items}) == 2
        assert [it.id for it in items] == [
            "academic_source__activitynet__same/0/0", "academic_source__activitynet__same/1/0"]
    finally:
        B.load.cache_clear()


def test_migrate_complete_shard_keeps_each_duplicate_by_order():
    from lookaway.video.bench import Item

    items = [Item("llavavideo", "v/10/0", "v", "one", ("x", "y"), "A"),
             Item("llavavideo", "v/11/0", "v", "two", ("x", "y"), "B")]
    rows = [{"bench": "llavavideo", "video": "v", "id": "v/0", "answer": it.answer,
             "picks": [None] * 4, "blind_solvable": False} for it in items]
    got = blind.migrate_records(rows, items)
    assert [r["id"] for r in got] == ["v/10/0", "v/11/0"]
    assert all(r["blind_solvable"] is None and r["id_schema"] == 2 for r in got)
    assert all(r["legacy_id"] == "v/0" for r in got)
    with pytest.raises(ValueError, match="order"):
        blind.migrate_records(rows[::-1], items)
    with pytest.raises(ValueError, match="complete"):
        blind.migrate_records(rows[:1], items)


@pytest.mark.parametrize("filename", ["v__example.mp4", "v_example.mkv"])
def test_video_path_preserves_original_filename_and_extension(tmp_path, monkeypatch, filename):
    from lookaway.video import bench as B

    path = tmp_path / "qa.json"
    relative = f"academic_source/activitynet/{filename}"
    path.write_text(json.dumps([{"id": "video", "video": relative, "conversations": [
        {"value": "<image>\nQ?\nA. yes\nB. no"}, {"value": "A"}]}]))
    monkeypatch.setattr(B, "_raw", lambda *args: [path])
    monkeypatch.setattr(B, "VIDEO_ROOT", tmp_path)
    B.load.cache_clear()
    try:
        it, = B.load("llavavideo")
        assert B.video_path(it) == tmp_path / "videos" / "llavavideo" / relative
    finally:
        B.load.cache_clear()

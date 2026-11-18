"""Teacher generation is scoped to a frozen training list, not an entire benchmark."""
import json
import hashlib
from pathlib import Path

import pytest

from lookaway.video import harness as H
from lookaway.video.bench import Item


def question(bench, qid, video):
    return Item(bench, qid, video, "Q?", ("x", "y"), "A")


def write_list(tmp_path, rows):
    path = tmp_path / "items.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def row(bench="llavavideo", qid="a", video="v", partition="sft"):
    return {"bench": bench, "id": qid, "video": video, "answer": "A",
            "partition": partition, "id_schema": 2,
            "question_sha256": hashlib.sha256(json.dumps(
                ["Q?", ["x", "y"], "A"], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()}


def test_explicit_list_filters_before_sharding(tmp_path, monkeypatch):
    items = [question("llavavideo", str(i), f"v{i}") for i in range(6)]
    monkeypatch.setattr(H.B, "split", lambda bench, split: items)
    path = write_list(tmp_path, [row(qid=str(i), video=f"v{i}") for i in (1, 3, 5)])
    got = H.select_items("llavavideo", "train", item_list=path, shard=(1, 2))
    assert [it.id for it in got] == ["3"]


@pytest.mark.parametrize("rows", [
    [row(), row()],
    [row(), row(qid="b", partition="rl")],
    [row(qid="unknown")],
    [row(video="wrong")],
    [{**row(), "answer": "B"}],
    [{**row(), "id_schema": 1}],
    [row(partition="test")],
])
def test_bad_item_list_fails_closed(tmp_path, monkeypatch, rows):
    monkeypatch.setattr(H.B, "split", lambda *args: [question("llavavideo", "a", "v"),
                                                   question("llavavideo", "b", "v")])
    path = write_list(tmp_path, rows)
    with pytest.raises(ValueError):
        H.select_items("llavavideo", "train", item_list=path)


def test_training_list_cannot_target_heldout_split(tmp_path, monkeypatch):
    def no_read(*args):
        raise AssertionError("heldout annotations must not be read")
    monkeypatch.setattr(H.B, "split", no_read)
    with pytest.raises(ValueError, match="training"):
        H.select_items("videoholmes", "test", item_list=write_list(tmp_path, [row()]))


def test_teacher_metadata_pins_policy_and_model():
    path = Path(__file__).resolve().parents[1] / "policies/video_notes_tool_think.py"
    arm = H.parse_varm(str(path))
    got = H.teacher_metadata(arm, "/model/base", "list-hash")
    assert got["policy_sha"] == arm.policy.policy_sha
    assert got["model_path"] == "/model/base"
    assert got["item_list_sha256"] == "list-hash"
    assert H.parse_varm(got["spec"]).policy.policy_sha == arm.policy.policy_sha


def test_resume_rejects_mixed_list_and_unchecked_outputs():
    arm = H.parse_varm(str(Path(__file__).resolve().parents[1] / "policies/video_notes_tool_think.py"))
    metadata = H.teacher_metadata(arm, "/base", "a")
    good = {**metadata, "id": "mine", "verified": "offline", "kind": "policy"}
    H.check_teacher_resume([good], metadata, {"mine"})
    with pytest.raises(ValueError, match="list"):
        H.check_teacher_resume([good], {**metadata, "item_list_sha256": "b"}, {"mine"})
    with pytest.raises(ValueError, match="unchecked"):
        H.check_teacher_resume([{**good, "verified": None, "model": "missing", "session": "missing"}],
                               metadata, {"mine"})
    with pytest.raises(ValueError, match="model_path"):
        H.check_teacher_resume([good], {**metadata, "model_path": "/other"}, {"mine"})
    H.check_teacher_resume([{**good, "id": "sibling", "verified": None, "model": "missing", "session": "missing"}],
                           metadata, {"mine"})


def test_changed_question_text_rejected_even_when_answer_unchanged(tmp_path, monkeypatch):
    path = write_list(tmp_path, [row()])
    monkeypatch.setattr(H.B, "split", lambda *args: [Item("llavavideo", "a", "v", "Different?",
                                                       ("x", "y"), "A")])
    with pytest.raises(ValueError, match="content"):
        H.select_items("llavavideo", "train", item_list=path)


def test_fixed_shard_resume_never_parses_active_sibling_partial_line(tmp_path):
    (tmp_path / "generations.s0of4.jsonl").write_text('{"id":"mine"}\n')
    (tmp_path / "generations.s1of4.jsonl").write_text('{"id":"sibling"')
    assert H.read_teacher_generations(tmp_path, (0, 4)) == [{"id": "mine"}]

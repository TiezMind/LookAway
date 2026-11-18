"""Matched video SFT conversion, with real policy/controller replay and synthetic CPU inputs."""
import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from lookaway import harness as H
from lookaway.accounting import replay_policy
from lookaway.policy_api import file_sha
from lookaway.rules import get_protocol, replay_guard
from lookaway.video import bench as B
from lookaway.video import harness as VH

ROOT = Path(__file__).resolve().parents[1]
TABLE = [bytes([i]) for i in range(256)]
FRAMES = "f768-fps2-px230400"


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


class ByteTokenizer:
    eos_token_id = 0

    def __init__(self, path):
        self.name_or_path = str(path)

    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode("ascii"))}

    def convert_tokens_to_ids(self, text):
        return 0

    def decode(self, ids, skip_special_tokens=False):
        return bytes(int(t) for t in ids if not skip_special_tokens or t != 0).decode("ascii")


@pytest.fixture
def case(tmp_path, monkeypatch):
    from lookaway.train import replay, sft, video_items
    from lookaway.train.rl import pinned

    store = tmp_path / "policies"
    store.mkdir()
    monkeypatch.setattr(H, "POLICY_STORE", store)
    monkeypatch.setattr(VH, "OUT", tmp_path / "video")
    monkeypatch.setattr(H, "stop_ids", lambda *args: [0])
    monkeypatch.setattr(replay, "token_bytes", lambda *args: TABLE)
    monkeypatch.setattr(sft, "token_bytes", lambda *args: TABLE)
    tok = ByteTokenizer(tmp_path)
    arms = {}
    for label, name in (("notes", "video_notes_tool_think"), ("vanilla", "video_vanilla_think")):
        source = ROOT / "policies" / f"{name}.py"
        snap = store / f"{file_sha(source)}.py"
        snap.write_bytes(source.read_bytes())
        arms[label] = H.parse_arm(str(snap))
    start = "</think>\n\n<tool_call>\n<function=put_away_video>\n<parameter=notes>\n"
    info = {"family": "qwen", "clip_windows": [[0, 8]], "clips": [[0, 16]],
            "start_ids": tok(start)["input_ids"],
            "responses": {"put_away_video": tok("\n<think>")["input_ids"]},
            "default_tool": "put_away_video", "nonstop_ids": [], "terminal_id": 0}
    layout = {"prompt_len": 96, "spans": {"head": [0, 16], "clip:1": [16, 80], "tail": [80, 96]},
              "content": [[16, 80]], "question_start": 80, "info": info}
    monkeypatch.setattr(video_items, "rendered",
                        lambda *args: ((1, 2, 3), tuple([42] * layout["prompt_len"]), layout))
    annotations = [B.Item("llavavideo", f"q{i}", f"v{i}", "Question?", ("a", "b"), "A") for i in range(8)]
    annotations += [B.Item("videoholmes", "train/q0", "film0", "Question?", ("a", "b"), "A")]
    monkeypatch.setattr(B, "split", lambda bench, split: tuple(it for it in annotations if it.bench == bench))
    partitions = ["sft", "sft", "val", "rl", "sft", "sft", "sft", "sft", "val"]
    items = [{"bench": it.bench, "id": it.id, "video": it.video, "answer": it.answer,
              "partition": part, "id_schema": 2, "question_sha256": VH.item_digest(it)}
             for it, part in zip(annotations, partitions, strict=True)]
    item_list = write_jsonl(tmp_path / "items.jsonl", items)
    tag, session = "isolated-training-teacher", f"session-{tmp_path.name}"
    session_file = VH.OUT / tag / "_sessions" / session / "session.json"
    session_file.parent.mkdir(parents=True)
    session_file.write_text(json.dumps({"plugin_check": {"mismatches": 0}}))

    def record(item_id="q0", label="notes", seed=0, answer="A", text="Evidence."):
        it = next(it for it in annotations if it.id == item_id)
        a = arms[label]
        response = (start + text + "\n</parameter>\n</function>\n</tool_call>\n<think>"
                    if label == "notes" else text)
        response += f"Reasoning.</think>\n<answer>{answer}</answer>"
        ids = tok(response)["input_ids"] + [0]
        stats = replay_policy(a.load(), ids, TABLE, layout, 16, mask=a.masked)
        meta = H.harness_meta(get_protocol("t2"), a.load(), layout, tok, "qwen")
        meta.update(layout=layout, mask=a.masked)
        guards = replay_guard(get_protocol("t2"), meta, TABLE, ids, a.load())
        return {"model": tag, "model_path": "/synthetic/teacher", "bench": it.bench,
                "split": "train" if it.bench == "llavavideo" else "trainrest",
                "id": it.id, "video": it.video, "answer": it.answer, "frames": FRAMES,
                "arm": a.id, "kind": a.kind, "spec": pinned(a), "policy_sha": a.policy_sha,
                "options": dict(a.options), "seed": seed, "protocol": "t2", "kernel_block": 16,
                "prompt_tokens": layout["prompt_len"], "session": session, "output_ids": ids, "num_output": len(ids),
                "response": response, "choice": answer, "correct": answer == it.answer,
                "item_list_sha256": file_sha(item_list), **stats, **guards}

    def convert(records, name="out", **kwargs):
        from lookaway.train.video_traces import convert

        traces = write_jsonl(tmp_path / f"{name}.jsonl", records)
        return convert(item_list, [str(traces)], tmp_path / name, tokenizer=tok, family="qwen", vocab_size=256,
                       notes_arm=pinned(arms["notes"]), vanilla_arm=pinned(arms["vanilla"]),
                       output_tag=tag, **kwargs)

    return NS(items=items, item_list=item_list, record=record, convert=convert, tmp=tmp_path,
              arms=arms, session_file=session_file, tokenizer=tok, tag=tag, annotations=annotations, layout=layout)


def test_converter_module_exists():
    assert importlib.util.find_spec("lookaway.train.video_traces") is not None


def test_matched_items_partitions_and_train_compatible_manifests(case):
    from lookaway.train.sft import overrides

    records = [case.record(i, arm) for i in ("q0", "q2", "q3", "train/q0") for arm in ("notes", "vanilla")]
    records += [case.record("q1"), case.record("q1", "vanilla", answer="B")]
    manifest = case.convert(records, seed=19)
    assert manifest["item_list_sha256"] == file_sha(case.item_list)
    assert manifest["seed"] == 19
    assert manifest["dropped"]["rl_partition"] == 2
    assert manifest["dropped"]["incorrect"] == 1
    assert manifest["dropped"]["unmatched_item"] == 1
    assert manifest["source_files"][0]["sha256"] == file_sha(case.tmp / "out.jsonl")
    assert set(manifest["annotation_sha256"]) == {"llavavideo", "videoholmes"}
    recipe = NS(SFT_TOKENS_PER_GPU=4096, SFT_BATCH=2, SFT_LR=1e-5, SFT_WARMUP=0.1,
                SFT_WEIGHT_DECAY=0, SFT_EPOCHS=1)
    args = NS(data_workers=0, model="student", name="test", gpus=1, ckpt_dir=None)
    for arm in ("notes", "vanilla"):
        root = case.tmp / "out" / arm
        m = json.loads((root / "manifest.json").read_text())
        train = pd.read_parquet(root / "train.parquet").to_dict("records")
        val = pd.read_parquet(root / "val.parquet").to_dict("records")
        assert [(r["extra_info"]["source"], r["extra_info"]["id"]) for r in train] == [("llavavideo", "q0")]
        assert {(r["extra_info"]["source"], r["extra_info"]["id"]) for r in val} == {
            ("llavavideo", "q2"), ("videoholmes", "train/q0")}
        for split, rows in (("train", train), ("val", val)):
            assert m[split]["rows"] == len(rows)
            assert m[split]["max_tokens"] == max(96 + len(r["response_ids"]) for r in rows)
            assert m[split]["parquet_sha256"] == file_sha(root / f"{split}.parquet")
            for row in rows:
                info = row["extra_info"]
                assert info["modality"] == "video" and info["protocol"] == "t2s"
                assert info["teacher"] == case.tag and info["kernel_block"] == 16
                assert info["teacher_model_path"] == "/synthetic/teacher" and info["seed"] == 0
                assert info["arm"].endswith(case.arms[arm].policy_sha + ".py")
                it = next(it for it in case.annotations if (it.bench, it.id) == (info["source"], info["id"]))
                assert info["question_sha256"] == VH.item_digest(it)
        opts = overrides(recipe, m, root, args)
        assert f"data.max_length={max(m[s]['max_tokens'] for s in ('train', 'val'))}" in opts
        assert f"data.val_files={root / 'val.parquet'}" in opts


def test_selection_is_seeded_random_order_independent_and_not_cost_ranked(case):
    records = [case.record(label=arm, seed=s, text="Evidence." * (s + 1))
               for arm in ("notes", "vanilla") for s in range(4)]
    selections = set()
    for seed in range(6):
        case.convert(records, name=f"draw{seed}", seed=seed)
        case.convert(list(reversed(records)), name=f"reverse{seed}", seed=seed)
        chosen = []
        for arm in ("notes", "vanilla"):
            row = pd.read_parquet(case.tmp / f"draw{seed}" / arm / "train.parquet").iloc[0]
            reverse = pd.read_parquet(case.tmp / f"reverse{seed}" / arm / "train.parquet").iloc[0]
            want = random.Random(json.dumps([seed, "llavavideo", "q0", arm])).choice(range(4))
            assert row.extra_info["seed"] == reverse.extra_info["seed"] == want
            chosen.append(want)
        selections.add(tuple(chosen))
    assert len(selections) > 1
    assert any(a > 0 or b > 0 for a, b in selections)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("bench", "videomme", "bench"),
    ("id", "not-in-list", "item"),
    ("video", "wrong-video", "video"),
    ("answer", "B", "answer"),
    ("split", "test", "split"),
    ("frames", "f2-fps1-px1024", "frames"),
    ("arm", "another-arm", "arm"),
    ("kind", "nomask", "kind"),
    ("policy_sha", "0" * 64, "policy"),
    ("spec", str(ROOT / "policies/video_notes_tool_think.py"), "pinned"),
    ("options", {"keep": 1}, "options"),
    ("model", "heldout-tag", "model"),
    ("model_path", "", "model_path"),
    ("item_list_sha256", "0" * 64, "item_list_sha256"),
    ("protocol", "t2s", "protocol"),
    ("prompt_tokens", 0, "prompt_tokens"),
    ("attended_decode", None, "attended_decode"),
    ("attended_block_tokens", -1, "attended_block_tokens"),
    ("kernel_block", None, "kernel_block"),
    ("seed", True, "seed"),
    ("output_ids", [1, "2"], "output_ids"),
    ("num_output", 0, "num_output"),
    ("correct", "true", "correct"),
    ("choice", "B", "choice"),
])
def test_rejects_bad_teacher_metadata(case, field, value, message):
    bad = {**case.record(), field: value}
    with pytest.raises(ValueError, match=message):
        case.convert([bad, case.record(label="vanilla")])
    assert not (case.tmp / "out").exists()


def test_rejects_answer_metadata_not_supported_by_output_tokens(case):
    bad = case.record(answer="B")
    bad.update(choice="A", correct=True)
    with pytest.raises(ValueError, match="choice"):
        case.convert([bad, case.record(label="vanilla")])


@pytest.mark.parametrize("mode", ["unfinished", "mismatch", "marker", "copied_marker"])
def test_rejects_unchecked_or_failed_records(case, mode):
    record = case.record()
    if mode == "unfinished":
        case.session_file.unlink()
    elif mode == "mismatch":
        case.session_file.write_text(json.dumps({"plugin_check": {"mismatches": 1}}))
        record["verified"] = "offline"
    elif mode == "marker":
        (case.tmp / "CHECK_FAILED").touch()
    else:
        run = VH.run_dir(case.tag, record["bench"], record["split"], FRAMES, record["arm"], 0)
        run.mkdir(parents=True)
        (run / "CHECK_FAILED").touch()
    with pytest.raises(ValueError, match="check|CHECK_FAILED"):
        case.convert([record, case.record(label="vanilla")])


def test_accepts_harness_offline_verified_records(case):
    records = [{**case.record(label=arm), "verified": "offline"} for arm in ("notes", "vanilla")]
    case.session_file.unlink()
    case.convert(records)
    assert (case.tmp / "out/notes/train.parquet").is_file()


def test_duplicate_records_are_rejected_even_when_incorrect(case):
    record = case.record(answer="B")
    with pytest.raises(ValueError, match="duplicate"):
        case.convert([record, record])


@pytest.mark.parametrize("mode", ["duplicate", "partition", "video", "answer", "schema", "source"])
def test_rejects_bad_frozen_list(case, mode):
    rows = [dict(r) for r in case.items]
    if mode == "duplicate":
        rows.append(dict(rows[0]))
    elif mode == "partition":
        rows[0]["partition"] = "test"
    elif mode == "video":
        rows[1]["video"] = rows[0]["video"]
        rows[1]["partition"] = "val"
        case.annotations[1] = B.Item("llavavideo", "q1", "v0", "Question?", ("a", "b"), "A")
    elif mode == "answer":
        rows[0]["answer"] = "B"
    elif mode == "schema":
        rows[0]["id_schema"] = 1
    else:
        rows[0]["bench"] = "videommmu"
    write_jsonl(case.item_list, rows)
    with pytest.raises(ValueError):
        case.convert([case.record(), case.record(label="vanilla")])


def test_expected_frozen_list_hash_is_checked(case):
    records = [case.record(label=arm) for arm in ("notes", "vanilla")]
    with pytest.raises(ValueError, match="SHA256"):
        case.convert(records, item_list_sha256="0" * 64)


@pytest.mark.parametrize(("change", "reason"), [
    ("guard", "replay_error"), ("teacher_guard", "teacher_guard"), ("prompt", "student_reads_differ"),
    ("reads", "student_reads_differ"), ("blocks", "student_reads_differ"), ("response_length", "response_too_long"),
    ("prompt_length", "prompt_too_long"), ("total_length", "too_long"),
])
def test_drops_invalid_candidates_before_selection_and_intersection(case, change, reason):
    valid = case.record()
    bad = case.record("q1")
    kwargs = {}
    if change == "guard":
        bad["output_ids"][0] = ord("X")
    elif change == "teacher_guard":
        bad["guard_consistent"] = False
    elif change == "prompt":
        bad["prompt_tokens"] += 1
    elif change == "reads":
        bad["attended_decode"] += 1
    elif change == "blocks":
        bad["attended_block_tokens"] += 1
    elif change == "response_length":
        bad["output_ids"] = [ord("X")] * 8193 + bad["output_ids"]
        bad["num_output"] = len(bad["output_ids"])
    elif change == "prompt_length":
        kwargs["max_prompt"] = 96
        bad["prompt_tokens"] = 97
    elif change == "total_length":
        kwargs["max_length"] = 96 + len(valid["output_ids"])
        bad = case.record("q1", text=" ".join(f"Observation {i}." for i in range(20)))
    records = [valid, case.record(label="vanilla"), bad, case.record("q1", "vanilla")]
    manifest = case.convert(records, **kwargs)
    assert manifest["dropped"][reason] == 1
    assert manifest["dropped"]["unmatched_item"] == 1
    for arm in ("notes", "vanilla"):
        rows = pd.read_parquet(case.tmp / "out" / arm / "train.parquet").to_dict("records")
        assert [r["extra_info"]["id"] for r in rows] == ["q0"]


def test_valid_alternative_survives_invalid_seed_and_empty_val_is_disabled(case):
    bad = case.record(seed=0)
    bad["output_ids"][0] = ord("X")
    case.convert([bad, case.record(seed=1), case.record(label="vanilla")])
    root = case.tmp / "out/notes"
    assert pd.read_parquet(root / "train.parquet").iloc[0].extra_info["seed"] == 1
    assert pd.read_parquet(root / "val.parquet").empty
    manifest = json.loads((root / "manifest.json").read_text())
    assert "val" not in manifest and manifest["empty_splits"] == ["val"]


def test_rejects_existing_output_without_modifying_it(case):
    root = case.tmp / "out"
    root.mkdir()
    sentinel = root / "keep"
    sentinel.write_text("unchanged")
    with pytest.raises(FileExistsError):
        case.convert([case.record(), case.record(label="vanilla")])
    assert sentinel.read_text() == "unchanged" and sorted(p.name for p in root.iterdir()) == ["keep"]


def test_no_matched_training_rows_fails_without_output(case):
    with pytest.raises(ValueError, match="no matched training"):
        case.convert([case.record(), case.record("q2", "vanilla")])
    assert not (case.tmp / "out").exists()


def test_explicit_globs_and_cross_file_duplicates(case):
    from lookaway.train.video_traces import expand_inputs

    a = write_jsonl(case.tmp / "teacher-a.jsonl", [case.record()])
    b = write_jsonl(case.tmp / "teacher-b.jsonl", [case.record()])
    assert expand_inputs([str(case.tmp / "teacher-*.jsonl")]) == [a, b]
    with pytest.raises(ValueError, match="no files"):
        expand_inputs([str(case.tmp / "missing-*.jsonl")])
    with pytest.raises(ValueError, match="file"):
        expand_inputs([str(case.tmp)])
    from lookaway.train.rl import pinned
    from lookaway.train.video_traces import convert

    with pytest.raises(ValueError, match="duplicate"):
        convert(case.item_list, [str(a), str(b)], case.tmp / "out", tokenizer=case.tokenizer, family="qwen",
                vocab_size=256, notes_arm=pinned(case.arms["notes"]), vanilla_arm=pinned(case.arms["vanilla"]),
                output_tag=case.tag)


@pytest.mark.parametrize("choice", ["", "AB", 1, []])
def test_malformed_choice_is_rejected_with_a_validation_error(case, choice):
    bad = {**case.record(), "choice": choice, "correct": False}
    with pytest.raises(ValueError, match="choice"):
        case.convert([bad, case.record(label="vanilla")])


@pytest.mark.parametrize("mutation", ["input", "session", "marker", "policy"])
def test_changes_during_replay_are_rejected_before_publishing(case, monkeypatch, mutation):
    from lookaway.train import sft

    original = sft.build
    records = [case.record(label=arm) for arm in ("notes", "vanilla")]

    def changing_build(*args):
        built = original(*args)
        if mutation == "input":
            with (case.tmp / "out.jsonl").open("a") as stream:
                stream.write("\n")
        elif mutation == "session":
            case.session_file.write_text(json.dumps({"plugin_check": {"mismatches": 1}}))
        elif mutation == "marker":
            (case.tmp / "CHECK_FAILED").touch()
        else:
            with Path(case.arms["notes"].policy_file).open("a") as stream:
                stream.write("\n# changed\n")
        return built

    monkeypatch.setattr(sft, "build", changing_build)
    with pytest.raises(ValueError, match="changed|CHECK_FAILED"):
        case.convert(records)
    assert not (case.tmp / "out").exists()


def test_filtering_counts_account_for_every_record(case):
    records = [case.record(label=arm, seed=s) for arm in ("notes", "vanilla") for s in range(2)]
    records += [case.record("q1"), case.record("q4", answer="B"), case.record("q3")]
    manifest = case.convert(records)
    assert manifest["dropped"]["unmatched_valid"] == 1
    assert manifest["input_records"] == (
        2 * sum(manifest["matched"].values())
        + sum(count for reason, count in manifest["dropped"].items() if reason != "unmatched_item"))


def test_item_identity_includes_benchmark(case):
    case.annotations.append(B.Item("videoholmes", "q0", "film1", "Question?", ("a", "b"), "A"))
    write_jsonl(case.item_list, case.items + [{"bench": "videoholmes", "id": "q0", "video": "film1",
                                              "answer": "A", "partition": "val", "id_schema": 2,
                                              "question_sha256": VH.item_digest(case.annotations[-1])}])
    records = [case.record(label=arm) for arm in ("notes", "vanilla")]
    for arm in ("notes", "vanilla"):
        r = case.record("train/q0", arm)
        records.append({**r, "id": "q0", "video": "film1"})
    case.convert(records)
    for arm in ("notes", "vanilla"):
        train = pd.read_parquet(case.tmp / "out" / arm / "train.parquet")
        val = pd.read_parquet(case.tmp / "out" / arm / "val.parquet")
        assert train.iloc[0].extra_info["id"] == val.iloc[0].extra_info["id"] == "q0"
        assert train.iloc[0].extra_info["source"] == "llavavideo"
        assert val.iloc[0].extra_info["source"] == "videoholmes"


def test_cmd_train_rejects_tampered_converter_parquet(case):
    from lookaway.train import sft

    case.convert([case.record(label=arm) for arm in ("notes", "vanilla")])
    root = case.tmp / "out/notes"
    with (root / "train.parquet").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(SystemExit, match="does not match its manifest"):
        sft.cmd_train(NS(data=str(root), name="test-hash-only"))


def test_cli_runs_conversion_with_student_tokenizer(case, monkeypatch, capsys):
    from transformers import AutoTokenizer

    from lookaway.train import sft, video_traces
    from lookaway.train.rl import pinned
    from lookaway import transcript

    records = [case.record(label=arm) for arm in ("notes", "vanilla")]
    source = write_jsonl(case.tmp / "teacher.jsonl", records)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args: case.tokenizer)
    monkeypatch.setattr(sft, "_vocab_size", lambda tok: 256)
    monkeypatch.setattr(transcript, "template_family", lambda tok: "qwen")
    video_traces.main(["--item-list", str(case.item_list), "--item-list-sha256", file_sha(case.item_list),
                       "--traces", str(source), "--output-tag", case.tag,
                       "--notes-arm", pinned(case.arms["notes"]), "--vanilla-arm", pinned(case.arms["vanilla"]),
                       "--tokenizer", "synthetic", "--out", str(case.tmp / "cli")])
    assert json.loads(capsys.readouterr().out)["matched"] == {"train": 1, "val": 0}
    manifest = json.loads((case.tmp / "cli/manifest.json").read_text())
    assert manifest["max_prompt"] == 49152 and manifest["max_length"] == 57344


@pytest.mark.parametrize("mode", ["missing", "wrong", "changed_question", "changed_options"])
def test_frozen_question_content_hash_is_required(case, mode):
    rows = [dict(r) for r in case.items]
    if mode == "missing":
        rows[0].pop("question_sha256")
    elif mode == "wrong":
        rows[0]["question_sha256"] = "0" * 64
    else:
        it = case.annotations[0]
        case.annotations[0] = B.Item(it.bench, it.id, it.video,
                                    "Changed question?" if mode == "changed_question" else it.question,
                                    ("other a", "b") if mode == "changed_options" else it.options, it.answer)
    write_jsonl(case.item_list, rows)
    with pytest.raises(ValueError, match="question_sha256"):
        case.convert([case.record(), case.record(label="vanilla")])
    assert not (case.tmp / "out").exists()


@pytest.mark.parametrize("prompt_length", [40000, 49152])
def test_video_defaults_accept_prompts_above_text_limit(case, prompt_length):
    case.layout.update(prompt_len=prompt_length, question_start=prompt_length - 16,
                       content=[[16, prompt_length - 16]])
    case.layout["spans"].update({"clip:1": [16, prompt_length - 16], "tail": [prompt_length - 16, prompt_length]})
    records = [case.record(label=arm) for arm in ("notes", "vanilla")]
    manifest = case.convert(records)
    assert manifest["matched"]["train"] == 1
    assert manifest["max_prompt"] == 49152 and manifest["max_length"] == 57344
    assert manifest["max_response"] == 8192
    for arm in ("notes", "vanilla"):
        m = json.loads((case.tmp / "out" / arm / "manifest.json").read_text())
        assert prompt_length < m["train"]["max_tokens"] <= 57344

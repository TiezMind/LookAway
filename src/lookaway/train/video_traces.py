"""Checked video teacher traces to matched notes/vanilla SFT datasets.

    python -m lookaway.train.video_traces --item-list items.jsonl --traces 'teacher/*/generations*.jsonl' \
        --output-tag training-teacher --notes-arm <pinned-spec> --vanilla-arm <pinned-spec> \
        --tokenizer <student-model> --out <new-directory>

Only explicit inputs are read. Provenance failures abort conversion; incorrect, overlong or
student-replay-incompatible responses are filtered before seeded sampling and item intersection.
The two output directories can each be passed to ``python -m lookaway.train.sft train --data``.
"""
import argparse
import glob
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from lookaway import harness as H
from lookaway.policy_api import load_policy, parse_options
from lookaway.rules import get_protocol, think_split
from lookaway.video import bench as B
from lookaway.video import harness as VH
from lookaway.video import prompt as VP

from . import sft, video_items
from .rl import ROOT, pinned, sha256

TRAIN_SPLITS = {"llavavideo": "train", "videoholmes": "trainrest"}
LABELS = ("notes", "vanilla")


def expand_inputs(patterns):
    """Resolve explicit files/globs, never infer a teacher directory or scan evaluation outputs."""
    paths = set()
    for pattern in patterns:
        matches = glob.glob(str(pattern), recursive=True)
        if not matches:
            raise ValueError(f"no files match {pattern!r}")
        for match in matches:
            path = Path(match).resolve()
            if not path.is_file():
                raise ValueError(f"teacher input must be a file: {path}")
            paths.add(path)
    if not paths:
        raise ValueError("no files supplied")
    return sorted(paths)


def _read_jsonl(path):
    data = Path(path).read_bytes()
    rows = []
    for line, text in enumerate(data.decode("utf-8").splitlines(), 1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line}: expected a JSON object")
        rows.append(row)
    return rows, hashlib.sha256(data).hexdigest()


def read_items(path, expected_sha256=None):
    """Validate the frozen list against the allowed annotation splits, including video isolation."""
    rows, digest = _read_jsonl(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"item list SHA256 {digest} != {expected_sha256}")
    if not rows:
        raise ValueError("empty item list")
    benches = set()
    for row in rows:
        if row.get("bench") not in TRAIN_SPLITS:
            raise ValueError(f"item list bench is not a training source: {row.get('bench')!r}")
        benches.add(row["bench"])
    annotations, annotation_hashes = {}, {}
    for bench in sorted(benches):
        items = sorted(B.split(bench, TRAIN_SPLITS[bench]), key=lambda it: it.id)
        for it in items:
            key = (bench, it.id)
            if key in annotations or it.bench != bench:
                raise ValueError(f"duplicate or inconsistent annotation item {key}")
            if not 2 <= len(it.options) <= len(B.LETTERS) or it.answer not in B.LETTERS[:len(it.options)]:
                raise ValueError(f"invalid annotation answer/options for {key}")
            annotations[key] = it
        serialized = json.dumps([asdict(it) for it in items], sort_keys=True, separators=(",", ":"))
        annotation_hashes[bench] = hashlib.sha256(serialized.encode()).hexdigest()
    indexed, videos = {}, {}
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k] for k in ("id", "video", "partition")):
            raise ValueError("item list requires nonempty id, video and partition strings")
        key = (row["bench"], row["id"])
        if type(row.get("id_schema")) is not int or row["id_schema"] != 2:
            raise ValueError(f"{key}: item list requires id_schema=2")
        if key in indexed:
            raise ValueError(f"duplicate item list key {key}")
        if row["partition"] not in ("sft", "rl", "val"):
            raise ValueError(f"{key}: unknown partition {row['partition']!r}")
        it = annotations.get(key)
        if it is None:
            raise ValueError(f"{key}: item is outside the permitted training split")
        if it.video != row["video"] or ("answer" in row and it.answer != row["answer"]):
            raise ValueError(f"{key}: video/answer differs from training annotations")
        if row.get("question_sha256") != VH.item_digest(it):
            raise ValueError(f"{key}: question_sha256 differs from training annotations")
        video_key = (row["bench"], row["video"])
        if videos.setdefault(video_key, row["partition"]) != row["partition"]:
            raise ValueError(f"{video_key}: video appears in multiple partitions")
        indexed[key] = {**row, "answer": it.answer, "n_options": len(it.options)}
    return indexed, digest, annotation_hashes


def _pinned_arm(spec):
    """Inspect an existing content-addressed policy without creating or rewriting a snapshot."""
    if not isinstance(spec, str):
        raise ValueError("arm spec must name a pinned policy snapshot")
    rest, _, flag = spec.partition(":")
    path, _, options = rest.partition("#")
    path = Path(path)
    path = path if path.is_absolute() else ROOT / path
    if flag not in ("", "nomask") or not path.is_file():
        raise ValueError(f"invalid pinned policy spec {spec!r}")
    digest = sha256(path)
    if path.name != f"{digest}.py":
        raise ValueError(f"arm must use a pinned policy snapshot named {digest}.py")
    opts = parse_options(options)
    policy = load_policy(path, digest, opts)
    a = H.Arm("nomask" if flag else "policy", str(path.resolve()), digest, policy.name,
              tuple(sorted(opts.items())))
    if not a.masked or not getattr(policy, "thinking", False):
        raise ValueError(f"{spec}: expected a masked thinking video policy")
    return a


def _integer(record, field, minimum=0):
    value = record.get(field)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _checked(record, source, sessions):
    run = VH.run_dir(record["model"], record["bench"], record["split"], record["frames"],
                     record["arm"], record["seed"])
    if any((parent / "CHECK_FAILED").exists() for parent in (*source.parents, run)):
        raise ValueError(f"{source}: CHECK_FAILED teacher records cannot be used")
    session = record.get("session")
    if not isinstance(session, str) or not session or Path(session).name != session or session in (".", ".."):
        raise ValueError("teacher session must be a nonempty session name")
    path = VH.OUT / record["model"] / "_sessions" / session / "session.json"
    if path not in sessions:
        if path.exists():
            data = path.read_bytes()
            meta = json.loads(data)
            mismatches = meta.get("plugin_check", {}).get("mismatches")
            if type(mismatches) is not int or mismatches != 0:
                raise ValueError(f"{path}: plugin accounting check failed")
            sessions[path] = hashlib.sha256(data).hexdigest()
        else:
            sessions[path] = None
    # Read the session afresh per conversion; the harness helper also has a process-wide cache.
    if sessions[path] is None and record.get("verified") != "offline":
        raise ValueError(f"{source}: unchecked teacher session {session}")
    if not VH._record_checked(record):
        raise ValueError(f"{source}: teacher record has no plugin accounting check")


def _validate_record(r, source, items, arms, list_sha, output_tag, frames, kernel_block, vocab_size, sessions):
    if r.get("bench") not in TRAIN_SPLITS:
        raise ValueError(f"teacher bench is not a training source: {r.get('bench')!r}")
    if not isinstance(r.get("id"), str) or (r["bench"], r["id"]) not in items:
        raise ValueError(f"teacher item is not in the frozen list: {r.get('id')!r}")
    item = items[r["bench"], r["id"]]
    for field, want in (("video", item["video"]), ("answer", item["answer"]),
                        ("split", TRAIN_SPLITS[r["bench"]]), ("frames", frames),
                        ("model", output_tag), ("item_list_sha256", list_sha), ("protocol", "t2")):
        if r.get(field) != want:
            raise ValueError(f"{r['id']}: teacher {field} {r.get(field)!r} != {want!r}")
    if not isinstance(r.get("model_path"), str) or not r["model_path"].strip():
        raise ValueError("teacher model_path is required")
    a = _pinned_arm(r.get("spec"))
    if r.get("policy_sha") != a.policy_sha:
        raise ValueError("teacher policy_sha does not match the pinned policy")
    if r.get("arm") != a.id:
        raise ValueError("teacher arm does not match its pinned spec")
    if r.get("kind") != a.kind:
        raise ValueError("teacher kind does not match its pinned arm")
    if not isinstance(r.get("options"), dict) or r["options"] != dict(a.options):
        raise ValueError("teacher options do not match its pinned spec")
    label = next((label for label, expected in arms.items()
                  if expected.id == a.id and expected.key == a.key), None)
    if label is None:
        raise ValueError(f"unexpected teacher arm {a.id}")
    for field in ("seed", "attended_decode", "attended_block_tokens"):
        _integer(r, field)
    _integer(r, "prompt_tokens", 1)
    if _integer(r, "kernel_block", 1) != kernel_block:
        raise ValueError("teacher kernel_block does not match the student kernel_block")
    ids = r.get("output_ids")
    if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < vocab_size for t in ids):
        raise ValueError("output_ids must contain valid integer student token IDs")
    if "num_output" in r and _integer(r, "num_output", 1) != len(ids):
        raise ValueError("num_output does not match output_ids")
    if type(r.get("correct")) is not bool or type(r.get("guard_consistent")) is not bool:
        raise ValueError("correct and guard_consistent must be booleans")
    choice = r.get("choice")
    if ("choice" not in r or (choice is not None and
            (not isinstance(choice, str) or len(choice) != 1 or choice not in B.LETTERS[:item["n_options"]]))):
        raise ValueError("invalid teacher choice")
    if r["correct"] != (r["choice"] == item["answer"]):
        raise ValueError("teacher correct/choice differs from the annotated answer")
    _checked(r, source, sessions)
    return label, item


def _row(r, a, item):
    return {"data_source": r["bench"], "response_ids": r["output_ids"],
            "extra_info": {"modality": "video", "source": r["bench"], "id": r["id"], "video": r["video"],
                           "answer": item["answer"], "partition": item["partition"], "id_schema": 2,
                           "question_sha256": item["question_sha256"],
                           "frames": r["frames"], "arm": pinned(a), "teacher_arm": r["spec"],
                           "protocol": "t2s", "a_ref": None, "kernel_block": r["kernel_block"],
                           "teacher": r["model"], "teacher_model_path": r["model_path"], "seed": r["seed"],
                           "teacher_session": r["session"], "item_list_sha256": r["item_list_sha256"]}}


def _split_manifest(rows, checks, path):
    return {"rows": len(rows), "items": len(rows),
            "arms": dict(Counter(r["extra_info"]["arm"] for r in rows)),
            "teacher_arms": dict(Counter(r["extra_info"]["teacher_arm"] for r in rows)),
            "tokens": sum(c["tokens"] for c in checks), "loss_tokens": sum(c["loss_tokens"] for c in checks),
            "forced_tokens": sum(c["forced"] for c in checks), "max_tokens": max(c["tokens"] for c in checks),
            "prompt_len_mean": sum(c["prompt_len"] for c in checks) / len(rows),
            "response_len_mean": sum(c["num_output"] for c in checks) / len(rows),
            "parquet_sha256": sha256(path)}


def convert(item_list, inputs, out, *, tokenizer, family, vocab_size, notes_arm, vanilla_arm, output_tag,
            seed=0, kernel_block=16, frames=video_items.FRAMES, max_prompt=49152, max_length=57344,
            item_list_sha256=None):
    """Validate, replay, sample and write a new matched dataset; no generation or training is run."""
    out, item_list = Path(out), Path(item_list).resolve()
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"output already exists: {out}")
    for name, value in (("seed", seed), ("kernel_block", kernel_block), ("vocab_size", vocab_size),
                        ("max_prompt", max_prompt), ("max_length", max_length)):
        _integer({name: value}, name, 0 if name == "seed" else 1)
    if (not isinstance(output_tag, str) or not output_tag or Path(output_tag).name != output_tag
            or output_tag in (".", "..")):
        raise ValueError("output_tag must be a single nonempty directory name")
    if frames != video_items.FRAMES:
        raise ValueError(f"frames must match the student reader: {video_items.FRAMES}")
    arms = {label: _pinned_arm(spec) for label, spec in zip(LABELS, (notes_arm, vanilla_arm), strict=True)}
    for label, name in (("notes", "video-notes-tool-think"), ("vanilla", "video-vanilla-think")):
        if arms[label].policy_name != name:
            raise ValueError(f"{label} arm must name a pinned {name} policy")
    items, list_sha, annotation_hashes = read_items(item_list, item_list_sha256)
    source_files, records, record_sources, seen, sessions = [], [], [], set(), {}
    for path in expand_inputs(inputs):
        rs, digest = _read_jsonl(path)
        source_files.append({"path": str(path), "sha256": digest, "rows": len(rs)})
        for r in rs:
            try:
                label, item = _validate_record(r, path, items, arms, list_sha, output_tag, frames,
                                               kernel_block, vocab_size, sessions)
            except ValueError as exc:
                raise ValueError(f"{path} [{r.get('bench')}/{r.get('id')}]: {exc}") from exc
            key = (r["bench"], r["id"], r["arm"], r["seed"])
            if key in seen:
                raise ValueError(f"duplicate teacher record {key}")
            seen.add(key)
            records.append((r, label, item))
            record_sources.append((r, path))
    if len({r["model_path"] for r, _, _ in records}) > 1:
        raise ValueError("one teacher output tag names multiple model_path values")

    candidates, dropped = defaultdict(list), Counter()
    dropped_by_arm = {label: Counter() for label in LABELS}
    table = sft.token_bytes(tokenizer, vocab_size)
    response_limit = get_protocol("t2s").max_tokens
    for r, label, item in records:
        post = think_split(H.think_markers(family), table, r["output_ids"])["post_start"]
        text = "" if post is None else tokenizer.decode(r["output_ids"][post:], skip_special_tokens=True)
        if VP.choice(text, item["n_options"]) != r["choice"]:
            raise ValueError(f"{r['bench']}/{r['id']}: teacher choice differs from decoded output_ids")
        row = _row(r, arms[label], item)
        reason, check = None, None
        if item["partition"] == "rl":
            reason = "rl_partition"
        elif not r["correct"]:
            reason = "incorrect"
        elif not r["guard_consistent"]:
            reason = "teacher_guard"
        elif len(r["output_ids"]) > response_limit:
            reason = "response_too_long"
        elif r["prompt_tokens"] > max_prompt:
            reason = "prompt_too_long"
        else:
            try:
                built = sft.build(tokenizer, family, vocab_size, row)
                check = {**built["stats"], "tokens": len(built["input_ids"]), "loss_tokens": sum(built["loss_mask"])}
            except ValueError:
                reason = "replay_error"
            if check is not None:
                if check["prompt_len"] > max_prompt:
                    reason = "prompt_too_long"
                elif check["tokens"] > max_length:
                    reason = "too_long"
                elif (check["prompt_len"] != r["prompt_tokens"] or check["attended"] != r["attended_decode"]
                      or check["attended_block_tokens"] != r["attended_block_tokens"]):
                    reason = "student_reads_differ"
        if reason:
            dropped[reason] += 1
            dropped_by_arm[label][reason] += 1
        else:
            candidates[r["bench"], r["id"], label].append((row, check))

    keys = {label: {k[:2] for k in candidates if k[2] == label} for label in LABELS}
    matched = keys["notes"] & keys["vanilla"]
    dropped["unmatched_item"] = len((keys["notes"] | keys["vanilla"]) - matched)
    if not any(items[key]["partition"] == "sft" for key in matched):
        raise ValueError(f"no matched training items remain: {dict(dropped)}")
    kept = {label: {"train": [], "val": []} for label in LABELS}
    for key in sorted(matched):
        split = "val" if items[key]["partition"] == "val" else "train"
        for label in LABELS:
            choices = sorted(candidates[*key, label], key=lambda pair: pair[0]["extra_info"]["seed"])
            rng = random.Random(json.dumps([seed, *key, label]))
            row, check = rng.choice(choices)
            row["extra_info"]["index"] = len(kept[label][split])
            kept[label][split].append((row, check))
            dropped_by_arm[label]["unselected_valid"] += len(choices) - 1
    dropped["unselected_valid"] = sum(c["unselected_valid"] for c in dropped_by_arm.values())
    for label in LABELS:
        dropped_by_arm[label]["unmatched_valid"] = sum(len(v) for k, v in candidates.items()
                                                      if k[2] == label and k[:2] not in matched)
    dropped["unmatched_valid"] = sum(c["unmatched_valid"] for c in dropped_by_arm.values())

    # Do not publish a manifest for inputs which changed while replay was running.
    hashes = {item_list: list_sha, **{Path(s["path"]): s["sha256"] for s in source_files},
              **{p: h for p, h in sessions.items() if h is not None},
              **{Path(a.policy_file): a.policy_sha for a in arms.values()},
              **{ROOT / r["spec"].split("#", 1)[0]: r["policy_sha"] for r, _, _ in records}}
    if any(sha256(path) != digest for path, digest in hashes.items()):
        raise ValueError("source/list/session/policy hashes changed during conversion")
    final_sessions = {}
    for record, source in record_sources:
        _checked(record, source, final_sessions)
    manifest = {"format": "matched-video-sft-v1", "protocol": "t2s", "teacher_protocol": "t2",
                "item_list": str(item_list), "item_list_sha256": list_sha, "id_schema": 2,
                "source_files": source_files, "annotation_sha256": annotation_hashes,
                "session_sha256": {str(p): h for p, h in sessions.items()},
                "training_sources": TRAIN_SPLITS, "tokenizer": str(tokenizer.name_or_path),
                "teacher": output_tag, "teacher_model_paths": sorted({r["model_path"] for r, _, _ in records}),
                "arms": {label: pinned(a) for label, a in arms.items()}, "frames": frames,
                "kernel_block": kernel_block, "max_prompt": max_prompt, "max_length": max_length,
                "max_response": response_limit, "seed": seed, "selection": "uniform-per-item-arm-seeded-v1",
                "input_records": len(records), "partition_items": dict(Counter(it["partition"] for it in items.values())),
                "matched": {split: len(rows) for split, rows in kept["notes"].items()},
                "items_without_pair": sum(it["partition"] != "rl" for it in items.values()) - len(matched),
                "dropped": dict(dropped), "dropped_by_arm": {k: dict(v) for k, v in dropped_by_arm.items()}}
    import pandas as pd

    out.mkdir(parents=True, exist_ok=False)
    for label in LABELS:
        directory = out / label
        directory.mkdir()
        m = {**manifest, "arm": pinned(arms[label]), "empty_splits": []}
        for split, pairs in kept[label].items():
            rows, checks = [r for r, _ in pairs], [c for _, c in pairs]
            path = directory / f"{split}.parquet"
            pd.DataFrame(rows, columns=["data_source", "response_ids", "extra_info"]).to_parquet(path, index=False)
            if rows:
                m[split] = _split_manifest(rows, checks, path)
            else:
                # cmd_train uses the presence of "val" to enable validation, even for an empty file.
                m["empty_splits"].append(split)
        (directory / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lookaway.train.video_traces", description=__doc__)
    ap.add_argument("--item-list", required=True)
    ap.add_argument("--item-list-sha256", help="expected SHA256 of the frozen list")
    ap.add_argument("--traces", "--teacher-files", nargs="+", required=True, help="explicit JSONL paths/globs")
    ap.add_argument("--output-tag", required=True, help="isolated teacher namespace, the records' model field")
    ap.add_argument("--notes-arm", required=True, help="content-addressed policy snapshot, with pinned options")
    ap.add_argument("--vanilla-arm", required=True, help="content-addressed policy snapshot, with pinned options")
    ap.add_argument("--tokenizer", required=True, help="student tokenizer/model directory")
    ap.add_argument("--kernel-block", type=int, default=16)
    ap.add_argument("--frames", default=video_items.FRAMES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-prompt", type=int, default=49152, help="video prompt limit (default: 49152)")
    ap.add_argument("--max-length", type=int, default=57344, help="prompt + response limit (default: 57344)")
    ap.add_argument("--out", required=True, help="new output directory")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    from lookaway.transcript import template_family

    if Path(args.out).exists() or Path(args.out).is_symlink():
        ap.error(f"output already exists: {args.out}")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    try:
        manifest = convert(args.item_list, args.traces, args.out, tokenizer=tok, family=template_family(tok),
                           vocab_size=sft._vocab_size(tok), notes_arm=args.notes_arm, vanilla_arm=args.vanilla_arm,
                           output_tag=args.output_tag, seed=args.seed, kernel_block=args.kernel_block,
                           frames=args.frames, max_prompt=args.max_prompt, max_length=args.max_length,
                           item_list_sha256=args.item_list_sha256)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    print(json.dumps({"out": args.out, "matched": manifest["matched"], "dropped": manifest["dropped"]}, indent=2))


if __name__ == "__main__":
    main()

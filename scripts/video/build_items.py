"""Freeze blind-filtered training questions and disjoint SFT/RL/validation videos."""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
from blind_filter import candidates, decision  # noqa: E402

from lookaway.train.rl import sha256  # noqa: E402
from lookaway.video import frames as F  # noqa: E402
from lookaway.video.harness import item_digest  # noqa: E402

SEED = 20261019


def _index(rows):
    out = {}
    for r in rows:
        key = (r["bench"], r["id"])
        if r.get("id_schema") != 2 or key in out:
            raise ValueError(f"duplicate or unmigrated blind key {key}")
        out[key] = r
    return out


def merge_decisions(original, retry):
    base, new = _index(original), _index(retry)
    unknown = {key for key, r in base.items() if decision(r) is None}
    if new.keys() != unknown:
        raise ValueError(f"retry coverage differs: missing {len(unknown - new.keys())}, "
                         f"unexpected {len(new.keys() - unknown)}")
    out = []
    for key, r in sorted(base.items()):
        if key in new:
            updated = new[key]
            if any(updated[field] != r[field] for field in ("bench", "id", "video", "answer")):
                raise ValueError(f"retry metadata differs for {key}")
            r = {**updated, "prior_picks": r["picks"], "blind_stage": "retry8k"}
        else:
            r = {**r, "blind_stage": "original2k"}
        out.append({**r, "blind_solvable": decision(r)})
    return out


def select(items, records, seed=SEED, per_video=2):
    if per_video not in (1, 2):
        raise ValueError("per_video must be one or two")
    rows = _index(records)
    index = {(it.bench, it.id): it for it in items}
    if len(index) != len(items) or index.keys() != rows.keys():
        raise ValueError("candidate/annotation coverage differs from blind records")
    groups = defaultdict(list)
    for key, it in sorted(index.items()):
        r = rows[key]
        if (it.video, it.answer) != (r["video"], r["answer"]):
            raise ValueError(f"annotation differs for {key}")
        if decision(r) is False:
            groups[it.bench, it.video].append(it)
    partitions = {}
    for bench in sorted({bench for bench, _ in groups}):
        videos = sorted(video for b, video in groups if b == bench)
        random.Random(f"{seed}:{bench}:partitions").shuffle(videos)
        n_val, n_rl = round(len(videos) * 0.05), round(len(videos) * 0.25)
        for i, video in enumerate(videos):
            partitions[bench, video] = "val" if i < n_val else "rl" if i < n_val + n_rl else "sft"
    selected = []
    for key, group in sorted(groups.items()):
        group = sorted(group, key=lambda it: it.id)
        random.Random(f"{seed}:{key}:questions").shuffle(group)
        for it in group[:per_video]:
            r = rows[it.bench, it.id]
            selected.append({"bench": it.bench, "id": it.id, "video": it.video, "answer": it.answer,
                             "partition": partitions[key], "id_schema": 2, "blind_picks": r["picks"],
                             "blind_stage": r.get("blind_stage"), "question_sha256": item_digest(it)})
    return sorted(selected, key=lambda r: (r["bench"], r["video"], r["id"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", nargs="+", type=Path, required=True)
    ap.add_argument("--retry", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new directory for immutable lists")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--per-video", type=int, default=2)
    ap.add_argument("--audit", type=Path, required=True,
                    help="JSON whose sha256 maps each annotation file the blind filter read to its digest")
    args = ap.parse_args()
    read = lambda paths: [json.loads(line) for p in paths for line in p.read_text().splitlines()]
    audit = json.loads(args.audit.read_text())
    annotations = {path: digest for path, digest in audit["sha256"].items() if "/raw/" in path}
    if not annotations:
        raise ValueError("blind audit contains no annotation hashes")
    for path, digest in annotations.items():
        if sha256(path) != digest:
            raise ValueError(f"annotation bytes changed since blind filtering: {path}")
    merged = merge_decisions(read(args.original), read(args.retry))
    selected = select(candidates(), merged, args.seed, args.per_video)
    for r in selected:
        if not all(p.is_file() for p in F.cache_paths(F.FrameConfig(), r["bench"], r["video"])):
            raise ValueError(f"missing frames: {r['bench']}/{r['video']}")
    args.out.mkdir(parents=True, exist_ok=False)
    paths = {"items": args.out / "items.jsonl", "blind": args.out / "blind_merged.jsonl"}
    for name, rows in (("items", selected), ("blind", merged)):
        paths[name].write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {"seed": args.seed, "per_video": args.per_video, "frames": F.FrameConfig().tag,
                "partition_video_fractions": {"sft": 0.70, "rl": 0.25, "val": 0.05},
                "blind": dict(Counter("keep" if decision(r) is False else "drop" if decision(r) else "unknown"
                                     for r in merged)),
                "items": len(selected), "videos": len({(r["bench"], r["video"]) for r in selected}),
                "partition_items": dict(Counter(r["partition"] for r in selected)),
                "partition_videos": dict(Counter(p for _, _, p in
                                                {(r["bench"], r["video"], r["partition"]) for r in selected})),
                "bench_items": dict(Counter(r["bench"] for r in selected)),
                "inputs": {str(p): sha256(p) for p in args.original + args.retry},
                "annotations": annotations, "audit_sha256": sha256(args.audit),
                "files": {p.name: sha256(p) for p in paths.values()}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

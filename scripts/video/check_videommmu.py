#!/usr/bin/env python3
"""Content check of the VideoMMMU question parquets fetched from the ModelScope mirror.

The mirror's Perception and Comprehension parquets are re-exports of the gated HF repo's (other bytes and sizes),
so their sha256 cannot be checked against HF's. Instead every question is matched, by video id, stem, options
and answer letter, against an independent public copy of the same 600 questions (lccshunli/VideoMMMU,
eval_videommmu.json, options written "A. text"). Exits non-zero unless all 600 match exactly.

Usage: check_videommmu.py <VideoMMMU dir> [--reference eval_videommmu.json]
"""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

REFERENCE = "https://huggingface.co/datasets/lccshunli/VideoMMMU/resolve/main/eval_videommmu.json"
TRACKS = ("Perception", "Comprehension")


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--reference", help="a local copy of eval_videommmu.json (default: download it)")
    a = ap.parse_args()
    if a.reference:
        ref = json.loads(Path(a.reference).read_text())
    else:
        with urllib.request.urlopen(REFERENCE, timeout=60) as r:
            ref = json.load(r)
    by_video = {}
    for x in ref:
        by_video.setdefault(Path(x["path"]).stem, []).append(
            (x["problem"].strip(), [o.split(". ", 1)[1] if ". " in o else o for o in x["options"] or ()],
             re.sub(r"</?answer>", "", x["solution"]).strip()))
    bad, total = [], 0
    for track in TRACKS:
        df = pd.read_parquet(Path(a.dir) / track / "test-00000-of-00001.parquet")
        for r in df.itertuples():
            total += 1
            if (r.question.strip(), list(r.options), r.answer) not in by_video.get(r.id, []):
                bad.append(f"{track}/{r.id}")
    print(json.dumps({"questions": total, "matched": total - len(bad), "unmatched": bad[:20]}))
    sys.exit(1 if bad or total != 600 else 0)


if __name__ == "__main__":
    main()

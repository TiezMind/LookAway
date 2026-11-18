"""Lenient answer extraction for the s1 thinking-budget rows, descriptive.

A forced exit after a cut-off thinking often leaves the answer block without a leading option letter (free text,
a nested <answer>, the reasoning continued). The harness scores those as wrong. This script re-reads the post-thinking
text of every dev row with a lenient extractor, in this order:
  1. the block is a lone letter;
  2. "(X)" anywhere;
  3. "X." / "X:" / "X)" opening a line;
  4. exactly one option's text found in the block, or the block found in exactly one option's text.
It reports strict and lenient accuracy side by side for every arm, so the size of the scoring effect is visible
on the arms that finish their thinking too. Lenient scoring can only raise an arm's accuracy.
Usage: python scripts/video/s1_lenient.py [--out outputs/video/reports/s1_lenient.json]
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_baselines_dev as R  # noqa: E402
from lookaway.video import bench as B  # noqa: E402

_BLOCK = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)


def _norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def lenient(post, options):
    if not post:
        return None
    blocks = _BLOCK.findall(post)
    text = re.sub(r"</?answer>", " ", blocks[-1] if blocks else post, flags=re.I).strip()
    letters = "ABCDEFGHIJKLMN"[:len(options)]
    cls = f"[{letters}]"
    for pat in (rf"^\(?({cls})\)?[.:)]?$", rf"\(({cls})\)", rf"(?m)^\s*({cls})[.:)]"):
        m = re.search(pat, text)
        if m:
            return m.group(1)
    t = _norm(text)
    opts = [_norm(re.sub(rf"^\(?{cls}\)?[.:)]\s*", "", o)) for o in options]
    hits = [letters[i] for i, o in enumerate(opts) if o and (o in t or (len(t) >= 4 and t in o))]
    return hits[0] if len(hits) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "video" / "reports" / "s1_lenient.json"))
    a = ap.parse_args()
    out = {}
    for bench in R.BENCHES:
        items = {it.id: it for it in B.split(bench, "gate")}
        res = {}
        for arm, spec in R.ARMS.items():
            recs = R.load(bench, spec)
            if not recs:
                continue
            strict = sum(r["correct"] for r in recs.values())
            picks = [r["choice"] if r["choice"] is not None else lenient(r.get("post_think") or "", items[r["id"]].options)
                     for r in recs.values()]
            len_ok = sum(p == r["answer"] for p, r in zip(picks, recs.values()))
            res[arm] = {"n": len(recs), "strict": strict / len(recs), "lenient": len_ok / len(recs),
                        "unparsed_strict": sum(r["choice"] is None for r in recs.values()) / len(recs),
                        "unparsed_lenient": sum(p is None for p in picks) / len(recs)}
        out[bench] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for bench, res in out.items():
        print(f"== {bench}")
        for arm, v in res.items():
            print(f"  {arm:17s} strict {100 * v['strict']:5.1f}%  lenient {100 * v['lenient']:5.1f}%  unparsed "
                  f"{100 * v['unparsed_strict']:4.1f}% -> {100 * v['unparsed_lenient']:4.1f}%")


if __name__ == "__main__":
    main()

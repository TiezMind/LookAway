"""Withdraw@tau positions for the second-model access table: per gate question, where this model's LookAway call
completed (scripts/video/e1_positions.py's rule, for any model and notes arm).

The position of a question is the mean over the seeds (rounded half up) of `policy_stats.hidden_at` (the number of
response tokens when the put_away_video call completed) in the gate runs of the LookAway arm
(outputs/video/<model>/<bench>-gate/<frames>/<notes arm id>/s<seed>, read by lookaway.video.harness.load_run); a question whose LookAway run never called the
tool on any seed takes its benchmark's median (counted). Every (question, seed) of the split must have a record unless
--partial (smoke tests: positions only for the questions with records). The key is
sha256("<frame config tag>/<bench>/<video>\\n<item.mcq()>")[:20], what policies/video_withdraw_think_qvl.py computes.

Writes --out (default policies/video_withdraw_positions_qvl.json; refuses to overwrite) and prints its sha256; --pin
then writes that sha256 into policies/video_withdraw_think_qvl.py (POSITIONS_SHA256 = None -> the sha), which changes
the Withdraw@tau arm id: commit the policy and the positions file together.

Usage: python scripts/video/qvl_positions.py [--model Qwen3-VL-32B-Thinking] [--output-tag T] [--pin]
       python scripts/video/qvl_positions.py --output-tag smoke --benches videommmu --seeds 0 --partial --out /tmp/p.json
"""
import argparse
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lookaway.video import bench as B, frames as F  # noqa: E402

NOTES = "policies/video_notes_tool_think_qvl.py"
POLICY = ROOT / "policies" / "video_withdraw_think_qvl.py"
OUT = ROOT / "policies" / "video_withdraw_positions_qvl.json"
CFG = F.FrameConfig().tag
_UNPINNED = re.compile(r"^POSITIONS_SHA256 = None$", re.M)


def key(bench, video, mcq):
    return hashlib.sha256(f"{CFG}/{bench}/{video}\n{mcq}".encode()).hexdigest()[:20]


def build(model_tag, notes_id, benches, seeds, partial):
    from lookaway.video.harness import load_run, run_dir

    positions, sources, summary = {}, {}, {}
    for bench in benches:
        items = B.split(bench, "gate")
        # lookaway.video.harness.load_run: refuses a run whose plugin accounting check failed, an unchecked record and a
        # (question, seed) generated twice (which would count twice in the mean)
        recs = load_run(model_tag, bench, "gate", CFG, notes_id, seeds)
        for seed in seeds:
            d = run_dir(model_tag, bench, "gate", CFG, notes_id, seed)
            files = sorted(d.glob("generations*.jsonl"))
            if not files:
                raise SystemExit(f"no LookAway generations in {d}")
            sources.update({str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
        seen, hidden = set(recs), {}
        for (qid, _), r in sorted(recs.items()):
            h = (r.get("policy_stats") or {}).get("hidden_at")
            if h is not None:
                hidden.setdefault(qid, []).append(h)
        missing = [(it.id, s) for it in items for s in seeds if (it.id, s) not in seen]
        if missing and not partial:
            raise SystemExit(f"{bench}: {len(missing)} (question, seed) pairs without a LookAway record, e.g. {missing[0]}")
        known = [int(sum(v) / len(v) + 0.5) for v in hidden.values()]
        if not known:
            raise SystemExit(f"{bench}: no LookAway call completed")
        median = int(statistics.median(known) + 0.5)
        fallback = 0
        for it in items:
            if partial and not any((it.id, s) in seen for s in seeds):
                continue
            v = hidden.get(it.id)
            fallback += not v
            positions[key(bench, it.video, it.mcq())] = int(sum(v) / len(v) + 0.5) if v else median
        summary[bench] = {"questions": len(items), "with_records": len({i for i, _ in seen}), "median": median,
                          "fallback_to_median": fallback, "mean": sum(known) / len(known), "min": min(known),
                          "max": max(known)}
    return positions, sources, summary


def pin(digest):
    text = POLICY.read_text()
    if not _UNPINNED.search(text):
        raise SystemExit(f"{POLICY} is already pinned")
    POLICY.write_text(_UNPINNED.sub(f'POSITIONS_SHA256 = "{digest}"', text, count=1))
    print(f"pinned {POLICY.name}: sha256 {hashlib.sha256(POLICY.read_bytes()).hexdigest()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-32B-Thinking")
    ap.add_argument("--output-tag")
    ap.add_argument("--benches", nargs="+", default=["videommmu", "videoholmes"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--partial", action="store_true", help="smoke tests: only the questions with records")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--pin", action="store_true", help="write the positions' sha256 into the Withdraw@tau policy")
    a = ap.parse_args()
    out = Path(a.out)
    if a.pin and (a.partial or out.resolve() != OUT.resolve()):
        raise SystemExit("--pin takes the full positions file at its default path")
    if out.exists():
        raise SystemExit(f"{out} exists; positions are frozen once built")
    from lookaway.video.harness import output_model_tag, parse_varm

    notes_id = parse_varm(NOTES).id
    model_tag = output_model_tag(a.model, a.output_tag)
    positions, sources, summary = build(model_tag, notes_id, a.benches, a.seeds, a.partial)
    rule = __doc__.split("\n\n")[1]
    out.write_text(json.dumps({"rule": rule, "model": model_tag, "notes_arm": notes_id, "seeds": a.seeds,
                               "partial": a.partial, "sources": sources, "summary": summary, "positions": positions},
                              indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print("sha256", digest)
    if a.pin:
        pin(digest)


if __name__ == "__main__":
    main()

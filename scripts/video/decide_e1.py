"""Decide E1: notes against position-matched withdrawal, per gate benchmark.

Primary: D = acc(notes) - acc(position-matched) over (question, seed), seeds 0 and 1; notes beat position-matched
withdrawal iff on >= 1 benchmark the 95% lower bound of D > 0 and on the other the point estimate > 0. Every
(question, seed) of the split must be present in both arms (no intersection). Statistics as decide_gate.py
(video-clustered paired bootstrap, B = 10,000, seed 0); decode time from lookaway.roofline.
Secondary rows are descriptive. Usage: python scripts/video/decide_e1.py [--out outputs/video/reports/e1.json]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import decide_gate as D  # noqa: E402
from lookaway.video import bench as B  # noqa: E402

VAN, NOTES = D.VAN, D.NOTES
WD = "policies/video_withdraw_think.py"
ARMS = {
    "vanilla": (VAN, (0, 1)), "nothink": (f"{VAN}#think=0", (0, 1)), "notes": (NOTES, (0, 1)),
    "position-matched": (f"{WD}#match=1", (0, 1)), "fixed-512": (f"{WD}#at=512", (0, 1)),
    "notes-visible": ("policies/video_notes_visible_think.py", (0, 1)),
    "blind": (f"{NOTES}#blind=1", (0, 1)), "pinsonly": (f"{NOTES}#blind=1,keep=1", (0, 1)),
}
BENCHES = ("videommmu", "videoholmes")
SECONDARY = [("notes", "fixed-512"), ("position-matched", "blind"), ("notes-visible", "notes"),
             ("notes-visible", "vanilla"), ("notes", "blind"), ("fixed-512", "blind")]


def load(bench, arm):
    spec, seeds = ARMS[arm]
    try:
        return D.load_run(D.MODEL, bench, "gate", D.FRAMES, D.parse_varm(spec).id, seeds)
    except SystemExit as e:
        if "plugin accounting" in str(e) or "generated twice" in str(e) or "no plugin accounting" in str(e):
            raise
        return {}


def complete(recs, want):
    return set(recs) == want


def decide(primary):
    """primary: {bench: delta dict or None}. The pre-registered rule."""
    if any(primary[b] is None for b in BENCHES):
        return None
    for a, b in ((BENCHES[0], BENCHES[1]), (BENCHES[1], BENCHES[0])):
        if primary[a]["lo"] > 0 and primary[b]["point"] > 0:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "video" / "reports" / "e1.json"))
    a = ap.parse_args()
    out, primary = {}, {}
    for bench in BENCHES:
        want = {(it.id, s) for it in B.split(bench, "gate") for s in (0, 1)}
        runs = {arm: load(bench, arm) for arm in ARMS}
        status = {arm: f"{len(set(r) & want)}/{len(want)}" for arm, r in runs.items()}
        full = {arm: r for arm, r in runs.items() if complete(r, want)}
        res = {"status": status, "arms": D.describe(full)}
        primary[bench] = D.delta(full, "notes", "position-matched") if {"notes", "position-matched"} <= set(full) else None
        res["primary_notes_minus_position_matched"] = primary[bench]
        res["secondary"] = {f"{x} - {y}": D.delta(full, x, y) for x, y in SECONDARY if {x, y} <= set(full)}
        res["time_ratio_to_vanilla"] = {arm: D.time_ratio(full, arm, "vanilla") for arm in full if arm != "vanilla"}
        if {"vanilla", "blind"} <= set(full):
            gap = D.delta(full, "vanilla", "blind")["point"]
            res["gap_recovery"] = {arm: (D.delta(full, arm, "blind")["point"] / gap if gap > 0 else None)
                                   for arm in full if arm not in ("vanilla", "blind", "nothink")}
        out[bench] = res
    out["decision"] = {"notes_beat_position_matched": decide(primary),
                       "rule": ">=1 benchmark lower bound > 0 and the other point > 0"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    fmt = lambda d: f"{d['point']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]" if d else "-"  # noqa: E731
    for bench in BENCHES:
        r = out[bench]
        print(f"== {bench}: " + " ".join(f"{k}:{v}" for k, v in r["status"].items()))
        for arm, d in r["arms"].items():
            t = r["time_ratio_to_vanilla"].get(arm)
            print(f"  {arm:17s} acc {100 * d['acc']:5.1f}%  out {d['mean_output']:6.0f}" + (f"  time {t['point']:.3f}" if t else ""))
        print(f"  PRIMARY notes - position-matched: {fmt(r['primary_notes_minus_position_matched'])}")
        for k, d in r["secondary"].items():
            print(f"  {k:30s} {fmt(d)}")
    print("DECISION:", out["decision"])


if __name__ == "__main__":
    main()

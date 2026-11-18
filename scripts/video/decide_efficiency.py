"""Decide the efficiency question of the non-thinking closed-book arms.

Per bench (VideoMMMU gate, Video-Holmes gate, LVBench dev), within each mode, each closed-book arm against the same
mode's vanilla:
  N1 (non-thinking)  nt-notes or nt-pins: delta acc (candidate - nothink) 95% lower bound > -2pp and decode-time ratio
                     (candidate / nothink) 95% upper bound < 0.5.
  T1 (thinking, post hoc)  notes or pins: delta acc (candidate - vanilla) lower bound > -2pp and decode-time ratio
                     upper bound < 0.25.
Statistics as decide_gate.py: video-clustered paired bootstrap, B = 10,000, 95%, seed 0; pairs by (item, seed); LVBench
uses seed 0 only. Decode time: the text paper's roofline per response (lookaway.roofline, Qwen3.6-27B), forced tokens included.

Usage: python scripts/video/decide_efficiency.py [--out outputs/video/reports/efficiency.json]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import decide_gate as D  # noqa: E402

NT = "policies/video_notes_tool_nothink.py"
ARMS = {
    "nothink": D.ARMS["nothink"], "vanilla": D.ARMS["vanilla"],
    "notes": D.ARMS["notes"], "pins": D.ARMS["pins"], "blind": D.ARMS["blind"], "pinsonly": D.ARMS["pinsonly"],
    "nt-notes": (NT, (0, 1)), "nt-pins": (f"{NT}#keep=1", (0, 1)), "nt-blind": (f"{NT}#blind=1", (0,)),
}
BENCHES = (("videommmu", "gate", (0, 1)), ("videoholmes", "gate", (0, 1)), ("lvbench", "dev", (0,)))
MODES = {"N1": ("nothink", ("nt-notes", "nt-pins"), 0.5), "T1": ("vanilla", ("notes", "pins"), 0.25)}
BOUND = -2.0


def load(bench, split, arm, seeds):
    spec, arm_seeds = ARMS[arm]
    keep = tuple(s for s in arm_seeds if s in seeds)
    try:
        return D.load_run(D.MODEL, bench, split, D.FRAMES, D.parse_varm(spec).id, keep)
    except SystemExit as e:
        if "plugin accounting" in str(e) or "generated twice" in str(e):
            raise
        return {}


def decide_bench(runs):
    res = {"arms": D.describe(runs)}
    for rule, (ref, cands, cap) in MODES.items():
        rows = {}
        for c in cands:
            d, t = D.delta(runs, c, ref), D.time_ratio(runs, c, ref)
            rows[c] = {"delta_acc": d, "time_ratio": t,
                       "pass": bool(d and t and d["lo"] > BOUND and t["hi"] < cap)}
        res[rule] = {"reference": ref, "time_cap": cap, "rows": rows, "pass": any(r["pass"] for r in rows.values())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "video" / "reports" / "efficiency.json"))
    a = ap.parse_args()
    out = {}
    for bench, split, seeds in BENCHES:
        runs = {arm: load(bench, split, arm, seeds) for arm in ARMS}
        out[bench] = decide_bench(runs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    fmt = lambda d: f"{d['point']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]" if d else "-"
    fmr = lambda d: f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]" if d else "-"
    for bench, r in out.items():
        for rule in MODES:
            for c, row in r[rule]["rows"].items():
                print(f"{bench:12s} {rule} {c:9s} dacc {fmt(row['delta_acc']):22s} time {fmr(row['time_ratio']):24s} "
                      f"{'PASS' if row['pass'] else 'fail'}")
    print(json.dumps({b: {rule: r[rule]["pass"] for rule in MODES} for b, r in out.items()}))


if __name__ == "__main__":
    main()

"""E4/E5 descriptive report: contrasts with the gate's statistics (decide_gate.py helpers).
Usage: python scripts/video/report_e45.py [--out outputs/video/reports/e45.json]"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import decide_gate as D  # noqa: E402
from lookaway.video import bench as B  # noqa: E402

FN, NOTES, VAN = "policies/video_forced_notes_think.py", D.NOTES, D.VAN
RL = "Qwen3.6-27B-video-rl-notes-v1-s150"
ARMS = {"vanilla": (D.MODEL, VAN), "notes": (D.MODEL, NOTES), "blind": (D.MODEL, f"{NOTES}#blind=1"),
        "forced own": (D.MODEL, f"{FN}#src=own"), "forced swap": (D.MODEL, f"{FN}#src=swap"),
        "forced shuffle": (D.MODEL, f"{FN}#src=shuffle"),
        "RL notes": (RL, NOTES), "RL pins": (RL, f"{NOTES}#keep=1")}
CONTRASTS = [("forced own", "forced swap"), ("forced own", "forced shuffle"), ("forced own", "blind"),
             ("forced swap", "blind"), ("forced own", "notes"), ("RL pins", "RL notes")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/video/reports/e45.json"))
    a = ap.parse_args()
    out = {}
    fmt = lambda d: f"{d['point']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]" if d else "-"  # noqa: E731
    for bench in ("videommmu", "videoholmes"):
        want = {(it.id, s) for it in B.split(bench, "gate") for s in (0, 1)}
        runs = {k: D.load_run(m, bench, "gate", D.FRAMES, D.parse_varm(s).id, (0, 1)) for k, (m, s) in ARMS.items()}
        bad = {k: len(set(r) & want) for k, r in runs.items() if set(r) != want}
        if bad:
            raise SystemExit(f"{bench}: incomplete {bad}")
        res = {"arms": D.describe(runs), "contrasts": {f"{x} - {y}": D.delta(runs, x, y) for x, y in CONTRASTS},
               "time_ratio_to_vanilla": {k: D.time_ratio(runs, k, "vanilla") for k in runs if k != "vanilla"}}
        out[bench] = res
        print(f"== {bench}")
        for k, d in res["arms"].items():
            t = res["time_ratio_to_vanilla"].get(k)
            print(f"  {k:15s} acc {100 * d['acc']:5.1f}%  out {d['mean_output']:6.0f}" + (f"  time {t['point']:.3f}" if t else ""))
        for k, d in res["contrasts"].items():
            print(f"  {k:28s} {fmt(d)}")
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()

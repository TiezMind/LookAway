"""Descriptive dev rows of the baselines plan: Withdraw@K and the s1 thinking budget, beside
E1's references, on the gate splits (seeds 0 and 1). Per arm: accuracy, mean output tokens, accuracy difference from
full-video thinking (video-clustered paired bootstrap, as decide_gate.py) and decode-time ratio to it (lookaway.roofline).
Usage: python scripts/video/report_baselines_dev.py [--out outputs/video/reports/baselines_dev.json]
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

WD, BF = "policies/video_withdraw_think.py", "policies/video_budget_think.py"
ARMS = {
    "vanilla": D.VAN, "nothink": f"{D.VAN}#think=0", "notes": D.NOTES, "blind": f"{D.NOTES}#blind=1",
    "position-matched": f"{WD}#match=1", **{f"withdraw@{k}": f"{WD}#at={k}" for k in (64, 128, 256, 512)},
    **{f"budget@{n}": f"{BF}#budget={n}" for n in (256, 512, 1024)},
}
BENCHES = ("videommmu", "videoholmes")


def load(bench, spec):
    try:
        return D.load_run(D.MODEL, bench, "gate", D.FRAMES, D.parse_varm(spec).id, (0, 1))
    except SystemExit as e:
        if "plugin accounting" in str(e) or "generated twice" in str(e):
            raise
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "video" / "reports" / "baselines_dev.json"))
    a = ap.parse_args()
    out = {}
    for bench in BENCHES:
        want = {(it.id, s) for it in B.split(bench, "gate") for s in (0, 1)}
        runs = {arm: load(bench, spec) for arm, spec in ARMS.items()}
        status = {arm: f"{len(set(r) & want)}/{len(want)}" for arm, r in runs.items()}
        full = {arm: r for arm, r in runs.items() if set(r) == want}
        res = {"status": status, "arms": D.describe(full), "vs_vanilla": {}}
        if "vanilla" in full:
            for arm in full:
                if arm != "vanilla":
                    res["vs_vanilla"][arm] = {"delta_acc": D.delta(full, arm, "vanilla"),
                                              "time_ratio": D.time_ratio(full, arm, "vanilla")}
        out[bench] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    fmt = lambda d: f"{d['point']:+5.1f} [{d['lo']:+5.1f}, {d['hi']:+5.1f}]"  # noqa: E731
    for bench, r in out.items():
        print(f"== {bench}: " + " ".join(f"{k}:{v}" for k, v in r["status"].items()))
        for arm, d in r["arms"].items():
            v = r["vs_vanilla"].get(arm)
            print(f"  {arm:17s} acc {100 * d['acc']:5.1f}%  out {d['mean_output']:6.0f}"
                  + (f"  dacc {fmt(v['delta_acc'])}  time {v['time_ratio']['point']:.3f}" if v else ""))


if __name__ == "__main__":
    main()

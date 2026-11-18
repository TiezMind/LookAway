"""E2 report: E5's forced notes without the video in the prompt, against the gate runs.
Usage: python scripts/video/report_e2.py [--out outputs/video/reports/e2.json]"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import decide_gate as D  # noqa: E402
from lookaway.video import bench as B  # noqa: E402

TO, FN, NOTES, VAN = "policies/video_textonly_notes_think.py", "policies/video_forced_notes_think.py", D.NOTES, D.VAN
ARMS = {"vanilla": VAN, "notes": NOTES, "blind": f"{NOTES}#blind=1", "forced own": f"{FN}#src=own",
        "text-only own": f"{TO}#src=own", "text-only empty": f"{TO}#src=empty"}
CONTRASTS = [("text-only own", "forced own"), ("blind", "text-only empty"), ("text-only own", "text-only empty"),
             ("text-only own", "notes")]
MARGIN = -2.0  # points: the paper's non-inferiority margin


def reading(d):
    if d["lo"] > MARGIN:
        return "text carries the answer"
    if d["hi"] < 0:
        return "video-conditioned channels carry part of it"
    return "inconclusive"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/video/reports/e2.json"))
    a = ap.parse_args()
    out = {}
    fmt = lambda d: f"{d['point']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]" if d else "-"  # noqa: E731
    for bench in ("videommmu", "videoholmes"):
        want = {(it.id, s) for it in B.split(bench, "gate") for s in (0, 1)}
        runs = {k: D.load_run(D.MODEL, bench, "gate", D.FRAMES, D.parse_varm(s).id, (0, 1)) for k, s in ARMS.items()}
        bad = {k: len(set(r) & want) for k, r in runs.items() if set(r) != want}
        if bad:
            raise SystemExit(f"{bench}: incomplete {bad}")
        con = {f"{x} - {y}": D.delta(runs, x, y) for x, y in CONTRASTS}
        arms = D.describe(runs)
        for k, r in runs.items():  # the re-prefill of a two-call deployment is the text-only prompt
            arms[k]["mean_prompt"] = sum(x["prompt_tokens"] for x in r.values()) / len(r)
        res = {"arms": arms, "contrasts": con,
               "primary_reading": reading(con["text-only own - forced own"]),
               "time_ratio_to_vanilla": {k: D.time_ratio(runs, k, "vanilla") for k in runs if k != "vanilla"}}
        out[bench] = res
        print(f"== {bench}  (primary: {res['primary_reading']})")
        for k, d in res["arms"].items():
            t = res["time_ratio_to_vanilla"].get(k)
            print(f"  {k:16s} acc {100 * d['acc']:5.1f}%  out {d['mean_output']:6.0f}" + (f"  time {t['point']:.3f}" if t else ""))
        for k, d in con.items():
            print(f"  {k:34s} {fmt(d)}")
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()

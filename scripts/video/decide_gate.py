"""Decide the gate (the zero-shot access experiment) from the gate runs.

Reads the generations of the gate arms (lookaway.video.harness run directories) for Qwen3.6-27B on VideoMMMU "gate" and
Video-Holmes "gate", computes the quantities below with a video-clustered paired bootstrap (B = 10,000,
95%, seed 0) and applies the rules mechanically. The LVBench dev control is summarized, never decided on.

  G1  per reasoning bench: delta(vanilla, nothink) point >= +3pp and 95% lower bound > 0.
  G2  per bench passing G1: gap = delta(vanilla, notes) point >= 2pp (upper bound < 1pp is reported as non-inferior).
  G3  per bench passing G2: recovery (acc(pins) - acc(notes)) / gap point >= 0.5; decode-time ratio pins / vanilla
      point <= 0.35; delta(pins, pins+siglip) and delta(pins, pins+random) points > 0, at least one lower bound > 0.
  verdict  G1, G2 and G3 on at least one reasoning bench -> "G1-G3"; G1 but no G2 -> "G1 only";
           otherwise "none".

Decode time: the roofline of the text paper (lookaway.roofline, Qwen3.6-27B constants), per response, from its decode
steps and its plugin-counted block-level reads; forced tokens count as decode steps.

Usage: python scripts/video/decide_gate.py [--out outputs/video/reports/decide.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lookaway.roofline import wall_time  # noqa: E402
from lookaway.video.harness import load_run, parse_varm  # noqa: E402

MODEL = "Qwen3.6-27B"
FRAMES = "f768-fps2-px230400"
B, ALPHA, SEED = 10_000, 0.05, 0
VAN = "policies/video_vanilla_think.py"
NOTES = "policies/video_notes_tool_think.py"
ARMS = {
    "nothink": (f"{VAN}#think=0", (0, 1)),
    "vanilla": (VAN, (0, 1)),
    "notes": (NOTES, (0, 1)),
    "pins": (f"{NOTES}#keep=1", (0, 1)),
    "pins+random": (f"swap:random:{NOTES}#keep=1", (0,)),
    "pins+siglip": (f"swap:siglip:{NOTES}#keep=1", (0,)),
    "blind": (f"{NOTES}#blind=1", (0,)),
    "pinsonly": (f"{NOTES}#blind=1,keep=1", (0,)),
}
BENCHES = (("videommmu", "gate"), ("videoholmes", "gate"))
CONTROL = ("lvbench", "dev")


def decode_seconds(r):
    return wall_time(MODEL, r["num_output"], r["attended_block_tokens"])["total"]


def load(bench, split, arm):
    spec, seeds = ARMS[arm]
    try:
        return load_run(MODEL, bench, split, FRAMES, parse_varm(spec).id, seeds)
    except SystemExit as e:
        if "plugin accounting" in str(e) or "generated twice" in str(e):
            raise
        return {}


def by_video(recs, common, value):
    """{video: [value per (item, seed)]} over the common keys, for the clustered bootstrap."""
    out = {}
    for k in sorted(common):
        out.setdefault(recs[k]["video"], []).append(value(recs[k]))
    return out


def boot(groups, stat):
    """Point estimate and 95% interval of stat(list of per-video arrays...) resampling videos."""
    vids = sorted(groups[0])
    arrs = [[np.asarray(g[v], dtype=float) for v in vids] for g in groups]
    point = stat(*[np.concatenate(a) for a in arrs])
    idx = np.random.default_rng(SEED).integers(0, len(vids), size=(B, len(vids)))
    boots = np.array([stat(*[np.concatenate([a[i] for i in row]) for a in arrs]) for row in idx])
    lo, hi = np.percentile(boots, [50 * ALPHA, 100 - 50 * ALPHA])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def delta(runs, a, b):
    common = set(runs[a]) & set(runs[b])
    if not common:
        return None
    ga = by_video(runs[a], common, lambda r: float(r["correct"]))
    gb = by_video(runs[b], common, lambda r: float(r["correct"]))
    d = boot([ga, gb], lambda x, y: 100 * (x.mean() - y.mean()))
    d["n"] = len(common)
    return d


def recovery(runs, gap_point):
    common = set(runs["pins"]) & set(runs["notes"]) & set(runs["vanilla"])
    g = [by_video(runs[a], common, lambda r: float(r["correct"])) for a in ("pins", "notes", "vanilla")]

    def stat(p, n, v):
        gap = v.mean() - n.mean()
        return (p.mean() - n.mean()) / gap if gap > 0 else float("nan")

    out = boot(g, stat)
    out["gap_point_pp"] = gap_point
    return out


def time_ratio(runs, a, b):
    common = set(runs[a]) & set(runs[b])
    if not common:
        return None
    ga = by_video(runs[a], common, decode_seconds)
    gb = by_video(runs[b], common, decode_seconds)
    return boot([ga, gb], lambda x, y: x.sum() / y.sum())


def describe(runs):
    rows = {}
    for arm, recs in runs.items():
        if not recs:
            continue
        rs = list(recs.values())
        rows[arm] = {"n": len(rs), "acc": float(np.mean([r["correct"] for r in rs])),
                     "format_fail": float(np.mean([r["choice"] is None for r in rs])),
                     "mean_output": float(np.mean([r["num_output"] for r in rs])),
                     "hit_max": float(np.mean([r["finish_reason"] == "length" for r in rs])),
                     "mean_decode_s": float(np.mean([decode_seconds(r) for r in rs]))}
        stats = [r.get("policy_stats") or {} for r in rs]
        if any("hidden_at" in s for s in stats):
            hid = [s.get("hidden_at") for s in stats]
            rows[arm]["called"] = float(np.mean([h is not None for h in hid]))
            rows[arm]["hidden_at_median"] = float(np.median([h for h in hid if h is not None])) if any(hid) else None
            rows[arm]["pins_mean"] = float(np.mean([len(s.get("focused", [])) for s in stats]))
            rows[arm]["notes_chars_median"] = float(np.median([s.get("notes_chars", 0) for s in stats]))
    return rows


def decide_bench(runs):
    res = {"arms": describe(runs)}
    d1 = delta(runs, "vanilla", "nothink")
    res["G1"] = {"delta": d1, "pass": bool(d1 and d1["point"] >= 3 and d1["lo"] > 0)}
    if not res["G1"]["pass"]:
        return res
    gap = delta(runs, "vanilla", "notes")
    res["G2"] = {"gap": gap, "pass": bool(gap and gap["point"] >= 2),
                 "non_inferior": bool(gap and gap["hi"] < 1)}
    if not res["G2"]["pass"]:
        return res
    rec = recovery(runs, gap["point"])
    tr = time_ratio(runs, "pins", "vanilla")
    ds, dr = delta(runs, "pins", "pins+siglip"), delta(runs, "pins", "pins+random")
    sel_ok = bool(ds and dr and ds["point"] > 0 and dr["point"] > 0 and (ds["lo"] > 0 or dr["lo"] > 0))
    res["G3"] = {"recovery": rec, "time_ratio_pins_vs_vanilla": tr, "delta_vs_siglip": ds, "delta_vs_random": dr,
                 "pass": bool(rec["point"] >= 0.5 and tr and tr["point"] <= 0.35 and sel_ok)}
    res["time_ratio_notes_vs_vanilla"] = time_ratio(runs, "notes", "vanilla")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "video" / "reports" / "decide.json"))
    a = ap.parse_args()
    out = {"benches": {}, "control": {}}
    for bench, split in BENCHES:
        runs = {arm: load(bench, split, arm) for arm in ARMS}
        out["benches"][bench] = decide_bench(runs)
    runs = {arm: load(*CONTROL, arm) for arm in ("nothink", "vanilla", "notes", "pins", "pins+siglip")}
    out["control"] = {"arms": describe(runs), "delta_vanilla_nothink": delta(runs, "vanilla", "nothink"),
                      "gap_vanilla_notes": delta(runs, "vanilla", "notes"), "delta_pins_notes": delta(runs, "pins", "notes")}
    passed = {b: r for b, r in out["benches"].items() if r["G1"]["pass"]}
    if any(r.get("G2", {}).get("pass") and r.get("G3", {}).get("pass") for r in passed.values()):
        verdict = "G1-G3"
    elif passed and not any(r.get("G2", {}).get("pass") for r in passed.values()):
        verdict = "G1 only"
    else:
        verdict = "none"
    out["verdict"] = verdict
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"verdict": verdict, **{b: {g: r.get(g, {}).get("pass") for g in ("G1", "G2", "G3")}
                                            for b, r in out["benches"].items()}}, indent=1))


if __name__ == "__main__":
    main()

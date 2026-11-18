"""Second-model access table (Qwen3-VL-32B-Thinking, zero-shot) on the gate splits: per benchmark and arm the accuracy,
the difference to Full video with its video-clustered paired bootstrap 95% interval, the decode-cost ratio to Full
video and the median number of response tokens before the video was withdrawn; E1's contrasts between the withdrawal
arms (primary LookAway - Withdraw@tau) and the share of the access gap (Full video - Withdraw@start) each arm recovers.

Arms (seeds 0 and 1, as for Qwen3.6): Full video (policies/video_vanilla_think.py), LookAway
(policies/video_notes_tool_think_qvl.py, keep=0), Withdraw@start (its blind=1), No thinking
(policies/video_vanilla_nothink_qvl.py) and Withdraw@tau (policies/video_withdraw_think_qvl.py#match=1, this model's
own LookAway positions). Statistics are E1's (scripts/video/decide_e1.py: paired bootstrap over videos, B = 10,000,
95%, seed 0, every (question, seed) of the split in both arms); decode cost is lookaway.roofline's per-response decode time
with the model's own constants (picked by the model name, lookaway.roofline.model_key), forced tokens included. Only arms
complete on a split enter its statistics ("status" shows the rest); --partial (smoke tests) uses the (question, seed)
pairs both arms have and marks the output partial. E1's decision rule is applied descriptively: it was pre-registered
for Qwen3.6, not for this model.

No thinking: the template has no non-thinking mode, so its prompt closes an empty thinking block
(policies/video_vanilla_nothink_qvl.py); the row also reports the share of responses that close a thinking block
anyway ("</think>" in the response) and its output-token ratio to Full video (Qwen3.6 #think=0: 0.23 / 0.10).

Usage: python scripts/video/report_qvl.py [--model Qwen3-VL-32B-Thinking] [--output-tag T] [--partial] [--out <json>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import decide_e1 as E1  # noqa: E402
import decide_gate as D  # noqa: E402
from lookaway.roofline import model_key, wall_time  # noqa: E402
from lookaway.video import bench as B  # noqa: E402
from lookaway.video.harness import output_model_tag  # noqa: E402

LOOKAWAY = "policies/video_notes_tool_think_qvl.py"
ARMS = {
    "Full video": "policies/video_vanilla_think.py",
    "LookAway": LOOKAWAY,
    "Withdraw@start": f"{LOOKAWAY}#blind=1",
    "Withdraw@tau": "policies/video_withdraw_think_qvl.py#match=1",
    "No thinking": "policies/video_vanilla_nothink_qvl.py",
}
REF, BLIND, NOTHINK = "Full video", "Withdraw@start", "No thinking"
PRIMARY = ("LookAway", "Withdraw@tau")  # E1's primary: notes - position-matched withdrawal
CONTRASTS = [PRIMARY, ("Withdraw@tau", BLIND), ("LookAway", BLIND)]
BENCHES = ("videommmu", "videoholmes")


def load(model_tag, bench, spec, seeds):
    try:
        arm_id = D.parse_varm(spec).id
    except (RuntimeError, KeyError, ValueError):  # e.g. Withdraw@tau before its positions are built
        return None, {}
    try:
        return arm_id, D.load_run(model_tag, bench, "gate", D.FRAMES, arm_id, seeds)
    except SystemExit as e:
        if "plugin accounting" in str(e) or "generated twice" in str(e) or "no plugin accounting" in str(e):
            raise
        return arm_id, {}


def bench_report(runs, want, cost_key, partial=False):
    """One benchmark: runs {arm: {(id, seed): record}}, want the split's (id, seed) pairs. Without partial only the arms
    with every pair enter the statistics; with partial every arm with records does, on the pairs both arms share."""
    use = {arm: recs for arm, recs in runs.items() if recs and (partial or set(recs) == want)}

    def seconds(r):
        return wall_time(cost_key, r["num_output"], r["attended_block_tokens"])["total"]

    def ratio(a, b, value):
        common = set(use[a]) & set(use[b])
        if not common:
            return None
        return D.boot([D.by_video(use[x], common, value) for x in (a, b)], lambda x, y: x.sum() / y.sum())

    rows = {}
    for arm, recs in use.items():
        rs = list(recs.values())
        hid = [(r.get("policy_stats") or {}).get("hidden_at") for r in rs]
        row = {"n": len(rs), "acc": float(np.mean([r["correct"] for r in rs])),
               "format_fail": float(np.mean([r["choice"] is None for r in rs])),
               "mean_output": float(np.mean([r["num_output"] for r in rs])),
               "hit_max": float(np.mean([r["finish_reason"] == "length" for r in rs])),
               "mean_decode_s": float(np.mean([seconds(r) for r in rs]))}
        if any(h is not None for h in hid):
            row["withdrawn"] = float(np.mean([h is not None for h in hid]))
            row["tokens_before_withdrawal_median"] = float(np.median([h for h in hid if h is not None]))
        if arm == NOTHINK:  # its prompt closed the thinking block; a "</think>" in the response closes one anyway
            row["stray_think_close"] = float(np.mean(["</think>" in r["response"] for r in rs]))
        if arm != REF and REF in use:
            row["delta_vs_full_pp"] = D.delta(use, arm, REF)
            row["cost_ratio_vs_full"] = ratio(arm, REF, seconds)
            if arm == NOTHINK:
                row["output_ratio_vs_full"] = ratio(arm, REF, lambda r: float(r["num_output"]))
        rows[arm] = row
    contrasts = {f"{a} - {b}": D.delta(use, a, b) for a, b in CONTRASTS if {a, b} <= set(use)}
    gap = D.delta(use, REF, BLIND)["point"] if {REF, BLIND} <= set(use) else None
    recovery = {arm: (D.delta(use, arm, BLIND)["point"] / gap if gap and gap > 0 else None)
                for arm in ("LookAway", "Withdraw@tau") if arm in use and gap is not None}
    return {"arms": rows, "contrasts": contrasts, "access_gap_full_minus_start_pp": gap,
            "gap_recovery": recovery}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-32B-Thinking")
    ap.add_argument("--output-tag")
    ap.add_argument("--benches", nargs="+", default=list(BENCHES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--partial", action="store_true", help="smoke tests: statistics on the pairs both arms have")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "qvl" / "access_table.json"))
    a = ap.parse_args()
    model_tag = output_model_tag(a.model, a.output_tag)
    cost_key = model_key(a.model)
    out = {"model": model_tag, "roofline": cost_key, "seeds": a.seeds, "partial": a.partial, "benches": {}}
    for bench in a.benches:
        want = {(it.id, s) for it in B.split(bench, "gate") for s in a.seeds}
        loaded = {arm: load(model_tag, bench, spec, a.seeds) for arm, spec in ARMS.items()}
        runs = {arm: recs for arm, (_, recs) in loaded.items()}
        out["benches"][bench] = {"arm_ids": {arm: i for arm, (i, _) in loaded.items()},
                                 "status": {arm: f"{len(set(r) & want)}/{len(want)}" for arm, r in runs.items()},
                                 **bench_report(runs, want, cost_key, a.partial)}
    primary = {b: out["benches"].get(b, {}).get("contrasts", {}).get(" - ".join(PRIMARY)) for b in E1.BENCHES}
    out["e1_rule_descriptive"] = {"notes_beat_position_matched": None if a.partial else E1.decide(primary),
                                  "rule": "E1's, pre-registered for Qwen3.6 only"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    ci = lambda d, f: f"{f(d['point'])} [{f(d['lo'])}, {f(d['hi'])}]" if d else "-"  # noqa: E731
    pp = lambda d: ci(d, lambda x: f"{x:+.1f}")  # noqa: E731
    for bench, res in out["benches"].items():
        print(f"== {bench} ({model_tag}, roofline {cost_key}{', PARTIAL' if a.partial else ''}): "
              + " ".join(f"{k}:{v}" for k, v in res["status"].items()))
        for arm, r in res["arms"].items():
            tb = r.get("tokens_before_withdrawal_median")
            print(f"  {arm:15s} n {r['n']:4d}  acc {100 * r['acc']:5.1f}%  out {r['mean_output']:6.0f}"
                  f"  d_vs_full {pp(r.get('delta_vs_full_pp')):>22s}"
                  f"  cost {ci(r.get('cost_ratio_vs_full'), lambda x: f'{x:.3f}'):>22s}"
                  + (f"  withdrawn@median {tb:.0f} ({100 * r['withdrawn']:.0f}%)" if tb is not None else "")
                  + (f"  out/full {r['output_ratio_vs_full']['point']:.2f}" if r.get("output_ratio_vs_full") else "")
                  + (f"  stray </think> {100 * r['stray_think_close']:.0f}%" if "stray_think_close" in r else ""))
        for k, d in res["contrasts"].items():
            print(f"  {k:30s} {pp(d)}")
        if res["gap_recovery"]:
            print(f"  gap recovery (gap {res['access_gap_full_minus_start_pp']:+.1f}pp): "
                  + " ".join(f"{k} {v:.2f}" if v is not None else f"{k} n/a" for k, v in res["gap_recovery"].items()))
    print("E1 rule (descriptive):", out["e1_rule_descriptive"]["notes_beat_position_matched"])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

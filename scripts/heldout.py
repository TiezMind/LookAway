"""Held-out evaluation of the video paper: rows, generation commands and the report.

Rows: base vanilla, base LookAway (notes), base no-thinking, SFT and RL of both arms (Qwen3.6-27B), on the three test
splits (Video-Holmes test, VideoMMMU rest, LVBench test), seeds 0 and 1, protocol t2, 768 frames at 2 fps
(f768-fps2-px230400); `--suite baselines` adds the input-reduction rows (192 frames; VidCom2 token pruning at 0.75).

  commands   the `lookaway.video.harness generate` command of every (row, benchmark, shard)
  report     accuracy, format validity and output length per row; every row against base vanilla; H1 (LookAway RL
             vs base vanilla: accuracy difference lower bound above -2 points and decode-time ratio upper bound below
             0.25) and H3 (LookAway RL vs vanilla RL: the same bound, time ratio below 1) per benchmark; the pooled
             secondary; the thinking-dependent subset. Intervals: 95%, resampling videos (B = 10,000).

    python scripts/heldout.py [--suite final|baselines] commands|report [--out report.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAMES = "f768-fps2-px230400"
BENCHES = (("videoholmes", "test"), ("videommmu", "rest"), ("lvbench", "test"))
EXPECTED = {"videoholmes": 1837, "videommmu": 400, "lvbench": 1095}
SEEDS = (0, 1)
POLICIES = {"notes": "policies/video_notes_tool_think.py", "vanilla": "policies/video_vanilla_think.py",
            "nothink": "policies/video_vanilla_think.py#think=0"}  # nothink: descriptive
RL_VANILLA_STEP = 150
# row: (model directory under models/, arm, name of the released checkpoint, trained by RL)
ROWS = {
    "base-vanilla": ("Qwen3.6-27B", "vanilla", "Qwen3.6-27B", False),
    "base-notes": ("Qwen3.6-27B", "notes", "Qwen3.6-27B", False),
    "base-nothink": ("Qwen3.6-27B", "nothink", "Qwen3.6-27B", False),  # descriptive reference
    "sft-notes": ("Qwen3.6-27B-video-sft-notes-v1", "notes", "Qwen3.6-27B-video-sft-notes-v1", False),
    "sft-vanilla": ("Qwen3.6-27B-video-sft-vanilla-v1", "vanilla", "Qwen3.6-27B-video-sft-vanilla-v1", False),
    "rl-notes": ("Qwen3.6-27B-video-rl-notes-v1-s150", "notes", "video-rl-notes-v1-s150", True),
    "rl-vanilla": (f"Qwen3.6-27B-video-rl-vanilla-v1-s{RL_VANILLA_STEP}", "vanilla",
                   f"video-rl-vanilla-v1-s{RL_VANILLA_STEP}", True),
}
# Input-reduction baselines (`--suite baselines`, run tags "baseline-<model>"): the trained rows and base nothink on 192 frames
# derived from the f768 cache, or on f768 with vLLM's VidCom2 video token pruning at rate 0.75; the final rows' runs
# are read as references and never rewritten.
F192 = "f192-fps2-px230400"
REDUCED = {"f192": F192, "vidcom2": f"{FRAMES}+vidcom2-q0.75"}
FINAL_ROWS = dict(ROWS)
BASELINE_ROWS = {f"{row}@{name}": ROWS[row] for row in ("rl-vanilla", "rl-notes", "base-nothink") for name in REDUCED}
INPUTS = {f"{row}@{name}": tag for row in ("rl-vanilla", "rl-notes", "base-nothink") for name, tag in REDUCED.items()}
ALL_ROWS = {**FINAL_ROWS, **BASELINE_ROWS}
SUITE = "final"
LONG = ("base-vanilla", "sft-vanilla")  # long thinking (about 3,000 output tokens on DEV); the rest 500-1,400
SHARDS = {"videoholmes": (4, 2), "videommmu": (2, 1), "lvbench": (4, 2)}  # (long rows, short rows)
COST = {"videoholmes": 1837, "videommmu": 600, "lvbench": 2200}  # rough relative work per row and seed
B_, ALPHA, BOOT_SEED = 10_000, 0.05, 0


def use_suite(name):
    global SUITE, ROWS
    if name == "baselines":
        SUITE, ROWS = name, BASELINE_ROWS


def tag(row):
    return f"{'final' if row in FINAL_ROWS else 'baseline'}-{ALL_ROWS[row][0]}"


def frames(row):
    """The row's input tag (lookaway.video.frames.parse_input): its frame config, plus vLLM video token pruning if any."""
    return INPUTS.get(row, FRAMES)


def arm_id(row):
    sys.path.insert(0, str(ROOT / "src"))
    from lookaway.video.harness import parse_varm
    return parse_varm(POLICIES[ALL_ROWS[row][1]]).id


def tasks():
    """[(task id, row, bench, split, k, n)], most expensive first."""
    out = []
    for row in ROWS:
        for bench, split in BENCHES:
            n = SHARDS[bench][0 if row in LONG else 1]
            for k in range(n):
                cost = COST[bench] * (5 if row in LONG else 1) / n
                out.append((cost, (f"{row}.{bench}.{k}of{n}", row, bench, split, k, n)))
    return [t for _, t in sorted(out, key=lambda x: -x[0])]


def command(row, bench, split, k, n):
    model, arm, _, _ = ROWS[row]
    return ["python", "-m", "lookaway.video.harness", "generate", "--model", f"models/{model}", "--output-tag", tag(row),
            "--bench", bench, "--split", split, "--frames", frames(row), "--arms", POLICIES[arm],
            "--seeds", *map(str, SEEDS), "--tp", "2", "--shard", f"{k}/{n}"]


def boot(groups, stat):
    """Point estimate and 95% percentile interval of stat over per-video arrays, resampling videos (all questions and
    seeds of a sampled video kept)."""
    vids = sorted(groups[0])
    arrs = [[np.asarray(g[v], dtype=float) for v in vids] for g in groups]
    point = stat(*[np.concatenate(a) for a in arrs])
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(vids), size=(B_, len(vids)))
    boots = np.array([stat(*[np.concatenate([a[i] for i in row]) for a in arrs]) for row in idx])
    lo, hi = np.percentile(boots, [50 * ALPHA, 100 - 50 * ALPHA])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def decode_seconds(r):
    from lookaway.roofline import wall_time
    return wall_time("Qwen3.6-27B", r["num_output"], r["attended_block_tokens"])["total"]


def compare(cand, ref, cost=decode_seconds):
    """Delta accuracy (pp; mean over (question, seed) pairs = the seed-averaged question mean on complete pairs) and
    decode-time ratio (summed cost) of cand against ref, paired on identical keys."""
    if set(cand) != set(ref):
        raise ValueError("compare needs identical (question, seed) keys")
    keys = sorted(ref)

    def by_video(recs, value):
        out = {}
        for k in keys:
            out.setdefault(recs[k]["video"], []).append(value(recs[k]))
        return out

    acc = lambda r: 100.0 * r["correct"]  # noqa: E731
    return {"delta_acc_pp": boot([by_video(cand, acc), by_video(ref, acc)], lambda x, y: x.mean() - y.mean()),
            "time_ratio": boot([by_video(cand, cost), by_video(ref, cost)], lambda x, y: x.sum() / y.sum())}


def decide(c, time_cap, bound=-2.0):
    return bool(c["delta_acc_pp"]["lo"] > bound and c["time_ratio"]["hi"] < time_cap)


HYPOTHESES = {"H1": ("rl-notes", "base-vanilla", 0.25), "H3": ("rl-notes", "rl-vanilla", 1.0)}


def thinking_subset(runs, define=0, evaluate=1):
    """Descriptive: the questions base vanilla answered and base nothink missed with seed `define`;
    every row's seed-`evaluate` records on them against base vanilla's. Selecting and evaluating on disjoint seeds
    keeps the selection's noise out of the comparison (selecting on the reference's own records favors it)."""
    if not {"base-vanilla", "base-nothink"} <= set(runs):
        return None
    van, no = runs["base-vanilla"], runs["base-nothink"]
    ids = sorted(q for (q, s), r in van.items() if s == define and r["correct"] and not no[(q, s)]["correct"])
    out = {"define_seed": define, "eval_seed": evaluate, "questions": len(ids), "rows": {}}
    if not ids:
        return out
    pick = lambda recs: {(q, evaluate): recs[(q, evaluate)] for q in ids}  # noqa: E731
    for row, recs in runs.items():
        sub = pick(recs)
        out["rows"][row] = {"acc": float(np.mean([r["correct"] for r in sub.values()])),
                            **({"vs_base_vanilla": compare(sub, pick(van))} if row != "base-vanilla" else {})}
    return out


def cmd_report(args):
    sys.path.insert(0, str(ROOT / "src"))
    from lookaway.video import bench as B, harness as VH

    out = {"benches": {}, "rl_vanilla_step": RL_VANILLA_STEP,
           "rl_vanilla_label": None if RL_VANILLA_STEP == 150 else
           f"vanilla-RL s{RL_VANILLA_STEP}: pre-registered fallback, s150 unavailable (deviation)"}
    pooled = []
    for bench, split in BENCHES:
        items = B.split(bench, split)
        want = {(it.id, s) for it in items for s in SEEDS}
        runs, status = {}, {}
        for row, (_, arm, _, _) in ROWS.items():
            try:
                recs = VH.load_run(tag(row), bench, split, FRAMES, arm_id(row), SEEDS)
            except (SystemExit, OSError, ValueError) as exc:  # ValueError: a torn JSONL line
                status[row] = f"unusable: {type(exc).__name__}: {exc}"
                continue
            extra = set(recs) - want
            if extra:
                raise SystemExit(f"{row} {bench}: {len(extra)} records outside the split")
            status[row] = f"{len(recs)}/{len(want)}"
            if set(recs) == want:
                runs[row] = recs
        res = {"questions": len(items), "videos": len({it.video for it in items}), "status": status, "rows": {},
               "hypotheses": {}}
        for row, recs in runs.items():
            rs = list(recs.values())
            res["rows"][row] = {"acc": float(np.mean([r["correct"] for r in rs])),
                                "format_valid": float(np.mean([r["choice"] is not None for r in rs])),
                                "guard_consistent": float(np.mean([bool(r.get("guard_consistent")) for r in rs])),
                                "mean_output_tokens": float(np.mean([r["num_output"] for r in rs])),
                                **({"vs_base_vanilla": compare(recs, runs["base-vanilla"])}
                                   if row != "base-vanilla" and "base-vanilla" in runs else {})}
        for name, (cand, ref, cap) in HYPOTHESES.items():
            if cand in runs and ref in runs:
                c = compare(runs[cand], runs[ref])
                res["hypotheses"][name] = {"candidate": cand, "reference": ref, "time_cap": cap, **c,
                                           "pass": decide(c, cap)}
            else:
                res["hypotheses"][name] = {"candidate": cand, "reference": ref, "time_cap": cap,
                                           "pass": None, "missing": [r for r in (cand, ref) if r not in runs]}
        # Descriptive: notes-RL against base nothink; the thinking-dependent subset.
        if "rl-notes" in runs and "base-nothink" in runs:
            res["rl_notes_vs_base_nothink"] = compare(runs["rl-notes"], runs["base-nothink"])
        res["thinking_subset"] = thinking_subset(runs)
        out["benches"][bench] = res
        pooled.append((bench, runs))
    # Secondary: the three test splits pooled, records
    # keyed by (bench, question, seed) and clustered by (bench, video), so question-weighted across benches.
    out["pooled_secondary"] = {}
    for name, (cand, ref, cap) in HYPOTHESES.items():
        if all(cand in runs and ref in runs for _, runs in pooled):
            merge = lambda row: {(b, *k): {**r, "video": f"{b}/{r['video']}"}  # noqa: E731
                                 for b, runs in pooled for k, r in runs[row].items()}
            out["pooled_secondary"][name] = {"candidate": cand, "reference": ref, **compare(merge(cand), merge(ref))}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")
    f = lambda d: f"{d['point']:+5.1f} [{d['lo']:+5.1f}, {d['hi']:+5.1f}]"  # noqa: E731
    g = lambda d: f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"  # noqa: E731
    if out["rl_vanilla_label"]:
        print("NOTE:", out["rl_vanilla_label"])
    for bench, res in out["benches"].items():
        print(f"== {bench} ({res['questions']} q, {res['videos']} videos) " +
              " ".join(f"{r}:{s}" for r, s in res["status"].items()))
        for row, r in res["rows"].items():
            v = r.get("vs_base_vanilla")
            print(f"  {row:13s} acc {100 * r['acc']:5.1f}%  fmt {100 * r['format_valid']:5.1f}%  out {r['mean_output_tokens']:6.0f}"
                  + (f"  dacc {f(v['delta_acc_pp'])}  time {g(v['time_ratio'])}" if v else ""))
        if "rl_notes_vs_base_nothink" in res:
            c = res["rl_notes_vs_base_nothink"]
            print(f"  (descriptive) rl-notes vs base-nothink: dacc {f(c['delta_acc_pp'])}  time {g(c['time_ratio'])}")
        t = res.get("thinking_subset")
        if t and t["rows"]:
            print(f"  (descriptive) thinking subset: {t['questions']} questions (vanilla right, nothink wrong on seed "
                  f"{t['define_seed']}), seed {t['eval_seed']}: " + ", ".join(
                      f"{row} {100 * r['acc']:.1f}%" + (f" (dacc {r['vs_base_vanilla']['delta_acc_pp']['point']:+.1f})"
                                                       if "vs_base_vanilla" in r else "") for row, r in t["rows"].items()))
        for name, h in res["hypotheses"].items():
            if h["pass"] is None:
                print(f"  {name}: missing {h['missing']}")
            else:
                print(f"  {name} {h['candidate']} vs {h['reference']}: dacc {f(h['delta_acc_pp'])} (bound -2), "
                      f"time {g(h['time_ratio'])} (cap {h['time_cap']}) -> {'PASS' if h['pass'] else 'fail'}")
    for name, h in out["pooled_secondary"].items():
        print(f"pooled (secondary, report only) {name} {h['candidate']} vs {h['reference']}: "
              f"dacc {f(h['delta_acc_pp'])}, time {g(h['time_ratio'])}")


# A reduced-input row "matches" LookAway RL on a bench when its accuracy
# is within 0.5 pp of notes-RL's (point estimate) at no more decode cost (point estimate of the summed-cost ratio).
MATCH_ACC_PP, MATCH_TIME = -0.5, 1.0


def matches(c):
    return bool(c["delta_acc_pp"]["point"] >= MATCH_ACC_PP and c["time_ratio"]["point"] <= MATCH_TIME)


def report_baselines(args):
    sys.path.insert(0, str(ROOT / "src"))
    from lookaway.video import bench as B, harness as VH

    out = {"benches": {}, "match_rule": {"delta_acc_pp_at_least": MATCH_ACC_PP, "time_ratio_at_most": MATCH_TIME}}
    for bench, split in BENCHES:
        items = B.split(bench, split)
        want = {(it.id, s) for it in items for s in SEEDS}
        runs, status = {}, {}
        for row in ("base-vanilla", "base-nothink", "rl-notes", "rl-vanilla", *BASELINE_ROWS):
            try:
                recs = VH.load_run(tag(row), bench, split, frames(row), arm_id(row), SEEDS)
            except (SystemExit, OSError, ValueError) as exc:
                status[row] = f"unusable: {type(exc).__name__}: {exc}"
                continue
            status[row] = f"{len(recs)}/{len(want)}"
            if set(recs) == want:
                runs[row] = recs
        res = {"status": status, "rows": {}, "comparisons": {}}
        for row in (r for r in BASELINE_ROWS if r in runs):
            rs = list(runs[row].values())
            ref = row.split("@")[0]
            res["rows"][row] = {"input": frames(row), "acc": float(np.mean([r["correct"] for r in rs])),
                                "format_valid": float(np.mean([r["choice"] is not None for r in rs])),
                                "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rs])),
                                "mean_output_tokens": float(np.mean([r["num_output"] for r in rs])),
                                **({"vs_base_vanilla": compare(runs[row], runs["base-vanilla"])}
                                   if "base-vanilla" in runs else {}),
                                **({"vs_same_row_f768": compare(runs[row], runs[ref])} if ref in runs else {})}
        for name in REDUCED:
            for cand in (f"rl-vanilla@{name}", f"base-nothink@{name}"):
                if cand in runs and "rl-notes" in runs:
                    c = compare(runs[cand], runs["rl-notes"])
                    res["comparisons"][f"{cand} vs rl-notes"] = {**c, "matches": matches(c)}
            a, b = f"rl-notes@{name}", f"rl-vanilla@{name}"
            if a in runs and b in runs:
                res["comparisons"][f"{a} vs {b}"] = compare(runs[a], runs[b])
        out["benches"][bench] = res
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")
    f = lambda d: f"{d['point']:+5.1f} [{d['lo']:+5.1f}, {d['hi']:+5.1f}]"  # noqa: E731
    g = lambda d: f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"  # noqa: E731
    for bench, res in out["benches"].items():
        print(f"== {bench} " + " ".join(f"{r}:{s}" for r, s in res["status"].items()))
        for row, r in res["rows"].items():
            v, w = r.get("vs_base_vanilla"), r.get("vs_same_row_f768")
            print(f"  {row:21s} acc {100 * r['acc']:5.1f}%  prompt {r['mean_prompt_tokens']:7.0f}  out "
                  f"{r['mean_output_tokens']:5.0f}" + (f"  vs full-video thinking: dacc {f(v['delta_acc_pp'])} time "
                                                       f"{g(v['time_ratio'])}" if v else "")
                  + (f"  vs own f768: dacc {f(w['delta_acc_pp'])}" if w else ""))
        for name, c in res["comparisons"].items():
            print(f"  {name}: dacc {f(c['delta_acc_pp'])}  time {g(c['time_ratio'])}"
                  + (f"  -> {'MATCHES' if c['matches'] else 'does not match'} LookAway RL" if "matches" in c else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python scripts/heldout.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("final", "baselines"), default="final")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("commands")
    p = sub.add_parser("report")
    p.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    use_suite(args.suite)
    if args.cmd == "commands":
        for _, row, bench, split, k, n in tasks():
            print(" ".join(command(row, bench, split, k, n)))
        return
    (report_baselines if SUITE == "baselines" else cmd_report)(args)


if __name__ == "__main__":
    main()

"""Build matched video RL datasets and self-contained copies of the approved cost recipe."""
import argparse
import ast
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from lookaway.harness import parse_arm, read_jsonl
from lookaway.video.harness import run_dir

from .replay import video_rendered
from .rl import ROOT, pinned, sha256

ARMS = {"notes": "policies/video_notes_tool_think.py",
        "vanilla": "policies/video_vanilla_think.py"}


def policy_shas():
    return {label: parse_arm(spec).policy_sha for label, spec in ARMS.items()}


def _teacher_record(r, expected, list_sha, base_model, items, sources, sessions):
    """Check one base-model teacher record against its pinned arm and the frozen item list; its key."""
    from .video_traces import TRAIN_SPLITS, _checked, _pinned_arm
    from .video_items import FRAMES

    actual = _pinned_arm(r.get("spec"))
    if (actual.key != expected.key or r.get("policy_sha") != expected.policy_sha
            or r.get("arm") != expected.id or r.get("options") != dict(expected.options)
            or r.get("kind") != "policy"):
        raise ValueError(f"teacher record requires the pinned policy {expected.id}")
    if r.get("model_path") != base_model:
        raise ValueError("reference model differs from requested base model")
    if r.get("item_list_sha256") != list_sha:
        raise ValueError("reference item list hash differs")
    key = r["bench"], r["id"]
    if key not in items:
        raise ValueError(f"reference item not in frozen list: {key}")
    if (r.get("video") != items[key]["video"] or r.get("answer") != items[key]["answer"]
            or r.get("split") != TRAIN_SPLITS.get(r["bench"])
            or r.get("frames") != FRAMES or r.get("protocol") != "t2"):
        raise ValueError("reference item/configuration differs from frozen teacher setup")
    if not isinstance(r.get("model"), str) or Path(r["model"]).name != r["model"]:
        raise ValueError("invalid reference model output tag")
    source = sources.get(id(r)) if sources else None
    source = source or run_dir(r["model"], r["bench"], r["split"], r["frames"], r["arm"], r["seed"]) / "generations.jsonl"
    _checked(r, Path(source).resolve(), sessions)
    if not r.get("guard_consistent"):
        raise ValueError("reference record is not guard-consistent")
    return key


def solve_counts(records, list_sha, base_model, seeds=(0, 1), *, items, sources=None):
    """{item: correct teacher traces} over both pinned arms x seeds: the symmetric difficulty filter
    of the text recipe drops the items all of
    them answered correctly."""
    arms = {a.id: a for a in map(parse_arm, ARMS.values())}
    want = {(arm, seed) for arm in arms for seed in seeds}
    groups, sessions = defaultdict(dict), {}
    for r in records:
        if r.get("arm") not in arms:
            raise ValueError(f"solve counts require the pinned notes and vanilla policies: {r.get('arm')!r}")
        key = _teacher_record(r, arms[r["arm"]], list_sha, base_model, items, sources, sessions)
        if type(r.get("correct")) is not bool:
            raise ValueError(f"teacher record without a boolean correct: {key}")
        if (r["arm"], r["seed"]) in groups[key]:
            raise ValueError(f"duplicate teacher trace: {key}/{r['arm']}/{r['seed']}")
        groups[key][r["arm"], r["seed"]] = r["correct"]
    for key, got in groups.items():
        if set(got) != want:
            raise ValueError(f"teacher traces incomplete for {key}")
    return {key: sum(got.values()) for key, got in groups.items()}


def reference_costs(records, list_sha, base_model, seeds=(0, 1), *, items, sources=None):
    expected = parse_arm(ARMS["vanilla"])
    groups = defaultdict(dict)
    sessions = {}
    for r in records:
        key = _teacher_record(r, expected, list_sha, base_model, items, sources, sessions)
        if r.get("accounting") != 2 or not math.isfinite(r["attended"]) or r["attended"] <= 0:
            raise ValueError("reference requires positive prompt-charged attended cost")
        if r["seed"] in groups[key]:
            raise ValueError(f"duplicate reference seed: {key}/{r['seed']}")
        groups[key][r["seed"]] = r["attended"]
    for key, costs in groups.items():
        if set(costs) != set(seeds):
            raise ValueError(f"reference seeds incomplete for {key}")
    return {key: sum(costs.values()) / len(costs) for key, costs in groups.items()}


def matched_rows(items, refs, prompt_length, max_prompt=49152, *, partitions=("rl",), drop=frozenset()):
    out = {label: [] for label in ARMS}
    specs = {label: pinned(parse_arm(spec)) for label, spec in ARMS.items()}
    for it in sorted(items, key=lambda r: (r["bench"], r["id"])):
        if it["partition"] not in partitions or (it["bench"], it["id"]) in drop:
            continue
        key = it["bench"], it["id"]
        if key not in refs:
            raise ValueError(f"missing vanilla reference for {key}")
        lengths = {label: prompt_length(label, it) for label in ARMS}
        if any(P > max_prompt for P in lengths.values()):
            continue
        for label in ARMS:
            out[label].append({
                "data_source": it["bench"], "prompt": [{"role": "user", "content": "/".join(key)}],
                "agent_name": "da_agent", "reward_model": {"style": "rule", "ground_truth": it["answer"]},
                "extra_info": {"index": len(out[label]), "modality": "video", "source": it["bench"],
                               "id": it["id"], "video": it["video"], "arm": specs[label], "protocol": "t2s",
                               "prompt_len": lengths[label], "a_ref": refs[key]},
            })
    return out


def write_recipe(path, label):
    """Freeze a self-contained existing recipe with only the approved video hyperparameters changed."""
    tree = ast.parse((ROOT / "recipes" / "qwen3.6-27b-video-notes.py").read_text())  # ARMS etc. replaced below
    settings = {"ARMS": (ARMS[label],), "PROTOCOL": "t2s", "SFT_LR": 1e-6, "SFT_EPOCHS": 1,
                "SFT_TOKENS_PER_GPU": 32768, "PROMPTS_PER_STEP": 16, "GROUP": 8, "MINI_BATCHES": 2,
                "LR": 1e-6, "PRICE": 1.0, "PENALTY_CAP": 3.0, "BUDGET": 0.25,
                "COST": "cost_to_go", "SEED": 0}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in settings:
                node.value = ast.parse(repr(settings[key]), mode="eval").body
    Path(path).write_text(ast.unparse(ast.fix_missing_locations(tree)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--vanilla-traces", type=Path, nargs="+", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-prompt", type=int, default=49152)
    ap.add_argument("--partitions", nargs="+", default=["rl"], choices=["sft", "rl", "val"],
                    help="item-list partitions to draw RL items from")
    ap.add_argument("--solved-traces", type=Path, nargs="*", default=[],
                    help="both arms' teacher generations (2 arms x 2 seeds): drop the items all of them solved")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    import pandas as pd

    from .video_traces import read_items

    indexed, list_sha, _ = read_items(args.items)
    selected = list(indexed.values())

    def load(paths):
        records, sources = [], {}
        for path in paths:
            if (path.parent / "CHECK_FAILED").exists():
                raise ValueError(f"failed teacher accounting in {path.parent}")
            rows = read_jsonl(path)
            records.extend(rows)
            sources.update({id(r): path for r in rows})
        return records, sources

    records, sources = load(args.vanilla_traces)
    refs = reference_costs(records, list_sha, args.base_model, items=indexed, sources=sources)
    drop, solved = frozenset(), None
    if args.solved_traces:
        records, sources = load(args.solved_traces)
        counts = solve_counts(records, list_sha, args.base_model, items=indexed, sources=sources)
        pool = [(it["bench"], it["id"]) for it in selected if it["partition"] in args.partitions]
        if set(pool) - set(counts):
            raise ValueError(f"{len(set(pool) - set(counts))} pool items lack teacher traces")
        full = 2 * len(ARMS)
        drop = frozenset(k for k in pool if counts[k] == full)
        solved = {"rule": f"drop items whose {full} teacher traces (2 arms x seeds 0, 1) are all correct",
                  "traces": {str(p): sha256(p) for p in args.solved_traces},
                  "pool": len(pool), "dropped": len(drop),
                  "pool_by_correct": {str(n): sum(counts[k] == n for k in pool) for n in range(full + 1)}}
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    specs = {label: pinned(parse_arm(spec)) for label, spec in ARMS.items()}

    def length(label, it):
        return len(video_rendered(tok, {"arm": specs[label], "source": it["bench"], "id": it["id"]})[1])

    rows = matched_rows(selected, refs, length, args.max_prompt, partitions=tuple(args.partitions), drop=drop)
    if not rows["notes"]:
        raise ValueError("no matched RL rows after length filtering")
    args.out.mkdir(parents=True, exist_ok=False)
    for label, batch in rows.items():
        dest = args.out / label
        dest.mkdir()
        parquet = dest / "train.parquet"
        pd.DataFrame(batch).to_parquet(parquet)
        write_recipe(dest / "recipe.py", label)
        lens = [r["extra_info"]["prompt_len"] for r in batch]
        manifest = {"modality": "video", "rows": len(batch), "items": len(batch),
                    "prompt_len_max": max(lens), "prompt_len_mean": sum(lens) / len(lens),
                    "max_prompt": args.max_prompt, "a_ref_missing": 0, "a_ref_seeds": [0, 1],
                    "a_ref_reduction": "mean_prompt_charged", "base_model": args.base_model,
                    "tokenizer": args.tokenizer, "item_list_sha256": list_sha,
                    "partitions": list(args.partitions), "drop_solved": solved,
                    "items_per_source": dict(Counter(r["data_source"] for r in batch)),
                    "teacher_files": {str(p): sha256(p) for p in args.vanilla_traces},
                    "arms": {label: specs[label]}, "protocol": "t2s",
                    "train.parquet": sha256(parquet), "recipe_sha256": sha256(dest / "recipe.py")}
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(label, len(batch), "rows; longest prompt", max(lens))


if __name__ == "__main__":
    main()

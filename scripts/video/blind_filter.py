"""Blind filter of the video training items: questions answerable without the video are dropped.

Candidates: every Video-Holmes trainrest item and, per LLaVA-Video video, at most MAX_PER_VIDEO of its questions
(a seeded sample; a video has about 17). For every candidate, Qwen3.6-27B in thinking mode answers the multiple-choice question from its text alone (no video item, no frames) with the vanilla tail of
lookaway.video.prompt (the question, the step-by-step instruction, the answer specification), K samples at the thinking
sampling parameters, response cap MAX_TOKENS. An item is "blind-solvable" when at least BLIND_MIN of its K samples
pick the right letter; the training item set keeps confirmed failures (TimeSearch-R's filter of questions a model answers
from a few frames, taken to its limit).
Missing final answers are unknown: a group is retained only if even counting all unknowns as correct would leave it
below BLIND_MIN. Otherwise blind_solvable is null and the item needs another pass with a longer response budget.

Writes outputs/video/train_items/blind.jsonl (one record per item: bench, id, video, answer, picks, correct count) and
resumes from it. Plain vLLM, no DA plugin: nothing is masked.

Usage (from the repository root):
    python scripts/video/blind_filter.py --model models/Qwen3.6-27B --tp 2 --shard k/n
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lookaway.video import bench as B  # noqa: E402
from lookaway.video import prompt as VP  # noqa: E402

OUT = ROOT / "outputs" / "video" / "train_items"
SETS = (("llavavideo", "train"), ("videoholmes", "trainrest"))
K = 4
BLIND_MIN = 2  # correct samples (of K) that make an item blind-solvable
MAX_TOKENS = 2048
MAX_PER_VIDEO = {"llavavideo": 4}  # candidates per video; other benches keep every item
SEED = 20261019


def decision(record):
    """True: blind-solvable; False: confirmed below threshold; None: missing answers could change it."""
    picks = record["picks"]
    if len(picks) != K:
        raise ValueError(f"expected {K} blind samples, got {len(picks)}")
    correct = sum(p == record["answer"] for p in picks)
    if correct >= BLIND_MIN:
        return True
    return False if correct + picks.count(None) < BLIND_MIN else None


def resolved_keys(records):
    return {(r["bench"], r["id"]) for r in records if decision(r) is not None}


def legacy_id(it):
    return f"{it.video}/{it.id.rsplit('/', 1)[-1]}" if it.bench == "llavavideo" else it.id


def migrate_records(records, expected):
    """Recover IDs only from a complete shard whose original request order and answers match."""
    if len(records) != len(expected):
        raise ValueError("legacy migration requires a complete shard")
    out = []
    for index, (r, it) in enumerate(zip(records, expected, strict=True)):
        if (r["bench"], r["video"], r["id"], r["answer"]) != (it.bench, it.video, legacy_id(it), it.answer):
            raise ValueError(f"legacy request order differs at row {index}")
        out.append({**r, "legacy_id": r["id"], "id": it.id, "id_schema": 2, "max_tokens": MAX_TOKENS,
                    "blind_solvable": decision(r)})
    if len({(r["bench"], r["id"]) for r in out}) != len(out):
        raise ValueError("duplicate ids after legacy migration")
    return out


def candidates():
    out = []
    for bench, split in SETS:
        cap = MAX_PER_VIDEO.get(bench)
        for video, its in sorted(B.by_video(B.split(bench, split)).items()):
            # Preserve the original sampling order while assigning distinct IDs to annotation rows.
            its = sorted(its, key=legacy_id)
            out += random.Random(f"{SEED}:{bench}:{video}").sample(its, min(cap, len(its))) if cap else its
    return out


def items(shard):
    out = candidates()
    videos = sorted({(it.bench, it.video) for it in out})
    keep = set(videos[shard[0]::shard[1]]) if shard else set(videos)
    return [it for it in out if (it.bench, it.video) in keep]


def prompt(tok, it):
    tail = f"**Question**\n{it.mcq()}\n\n{VP.COT_INSTRUCTION}{VP.ANSWER_SPEC}"
    msgs = [{"role": "system", "content": VP.SYSTEM_PROMPT}, {"role": "user", "content": tail}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--shard", help="k/n over the sorted (bench, video) pairs")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="cap pending items for a smoke run (0: all)")
    ap.add_argument("--out", type=Path, help="new output file, e.g. blind.retry8k.s0of4.jsonl")
    ap.add_argument("--resume-from", type=Path, nargs="*", default=[], help="reuse resolved decisions, retry unknowns")
    ap.add_argument("--migrate-legacy", type=Path, help="recover IDs in a complete original shard without inference")
    a = ap.parse_args()
    shard = tuple(map(int, a.shard.split("/"))) if a.shard else None
    if shard and (len(shard) != 2 or not 0 <= shard[0] < shard[1]):
        ap.error("--shard must be k/n with 0 <= k < n")
    if a.max_tokens < 1 or a.batch_size < 1 or a.limit < 0:
        ap.error("token and batch limits must be positive; item limit must be nonnegative")
    if a.migrate_legacy:
        if a.out is None or a.out.exists():
            ap.error("--migrate-legacy requires a new --out path; original files are never overwritten")
        rows = migrate_records(list(map(json.loads, a.migrate_legacy.read_text().splitlines())), items(shard))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps({"rows": len(rows), "keep": sum(r["blind_solvable"] is False for r in rows),
                          "drop": sum(r["blind_solvable"] is True for r in rows),
                          "unknown": sum(r["blind_solvable"] is None for r in rows)}))
        return
    if not a.model:
        ap.error("--model is required for inference")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from lookaway.engine import SAMPLING_THINKING

    OUT.mkdir(parents=True, exist_ok=True)
    path = a.out or OUT / (f"blind.s{shard[0]}of{shard[1]}.jsonl" if shard else "blind.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = [r for p in a.resume_from for r in map(json.loads, p.read_text().splitlines())]
    if path.exists():
        previous += list(map(json.loads, path.read_text().splitlines()))
    if any(r.get("id_schema") != 2 for r in previous):
        ap.error("legacy question IDs must be migrated to a new file with --migrate-legacy before resuming")
    done = resolved_keys(previous)
    todo = [it for it in items(shard) if (it.bench, it.id) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} items to filter ({len(done)} done) -> {path}", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, language_model_only=True, max_model_len=a.max_tokens + 4096,
              enable_prefix_caching=True, gpu_memory_utilization=0.9, seed=0)
    params = SamplingParams(n=K, max_tokens=a.max_tokens, seed=0, **SAMPLING_THINKING["qwen"])
    t0 = time.time()
    with open(path, "a") as f:
        for start in range(0, len(todo), a.batch_size):
            batch = todo[start:start + a.batch_size]
            outs = llm.generate([prompt(tok, it) for it in batch], params, use_tqdm=False)
            for it, o in zip(batch, outs, strict=True):
                picks = []
                for c in o.outputs:
                    post = c.text.rsplit("</think>", 1)[-1] if "</think>" in c.text else ""
                    picks.append(VP.choice(post, len(it.options)))
                n = sum(p == it.answer for p in picks)
                record = {"bench": it.bench, "id": it.id, "video": it.video, "answer": it.answer,
                          "picks": picks, "correct": n, "valid": K - picks.count(None),
                          "max_tokens": a.max_tokens, "model": a.model, "seed": 0, "id_schema": 2,
                          "finish_reasons": [c.finish_reason for c in o.outputs],
                          "output_tokens": [len(c.token_ids) for c in o.outputs],
                          "post_think": [c.text.rsplit("</think>", 1)[-1] if "</think>" in c.text else ""
                                         for c in o.outputs]}
                record["blind_solvable"] = decision(record)
                f.write(json.dumps(record) + "\n")
            f.flush()
            print(f"{time.strftime('%H:%M:%S')} {start + len(batch)}/{len(todo)} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

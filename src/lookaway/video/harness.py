"""The fixed harness of the video experiments: frames, generation, MCQ scoring, grounding, summaries.

`generate` runs (arm, seed) pairs of one model over a bench split on one vLLM engine and appends to
outputs/video/<model>/<bench>-<split>/<frame config>/<arm id>/s<seed>/generations[.s<k>of<n>].jsonl
(one file per shard, so parallel engines never share a file); only the items a run directory lacks
are generated. Arms: native-direct and native-cot (the whole video as one item, as model cards
evaluate; answer letter only / step-by-step), clips-cot (the clip delivery with a step-by-step
instruction), a video policy file (lookaway.video.prompt contract), "<policy file>:nomask", fixed-selection
controls "fixed:<selector>[:k]" (policies/video_fixed.py: clips-cot with decode attention restricted
to clips chosen before generation; selectors: oracle = the clips overlapping the annotated evidence,
plus k neighbours on each side; uniform / random = k clips; none = no clip), and swap controls
"swap:<control>:<policy file>" (e.g. LookAway with pins, policies/video_notes_tool_think.py#keep=1,
which then shows as many random clips, or clips ranked best by SigLIP against the question, as the
model pinned; each policy lists the controls it supports).

Guarantees, as in lookaway.harness:
- No preemption: a request is admitted only while the KV blocks of every admitted request at full
  length (served prompt + max_tokens) fit the pool. Shared video prefixes save prefill compute
  through prefix caching but earn no admission credit: a hybrid model's cached prefix can be
  evicted down to an earlier scheduler-step boundary before a follower runs.
- A masked request recomputed anyway (recompute_unmasked) is discarded and resubmitted.
- The served prompt token ids of every request must equal the offline expansion its layout
  indexes, and the plugin's on-GPU accounting of every masked response must equal the offline
  replay (else CHECK_FAILED).
Requests of one video run back to back, so its prefix is prefilled once per prompt format.
Touching STOP in a session's log directory makes it finish the requests in flight, run the checks and
exit, leaving the rest to a later run (e.g. to re-shard a slow shard without losing checked records).
"""
import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..harness import (MAX_NEW_TOKENS, Admission, Events, _check_plugin, check_import_root, continuation_stops,
                       external_id, git_state, harness_meta, parse_arm, read_jsonl, seed_for, think_markers)
from ..rules import get_protocol, replay_guard, think_split
from ..llm import ROOT
from ..policy_api import load_policy
from . import bench as B
from . import frames as F
from . import prompt as VP

OUT = ROOT / "outputs" / "video"
BASELINES = ("native-direct", "native-cot", "clips-cot")
SELECTORS = ("oracle", "uniform", "random", "none")
SWAPS = ("random", "siglip")
SIGLIP_DIR = OUT / "siglip"
FIXED_POLICY = ROOT / "policies" / "video_fixed.py"
DIRECT_MAX_TOKENS = 64
MAX_MODEL_LEN = 131072
PROTOCOL = "t2"  # thinking arms: lookaway.rules t2 (stop after </answer> outside thinking, loop and length guards, 32K)
NOTHINK_PROTOCOL = "g1"  # non-thinking arms whose controller forces tokens: g1 (stop after </answer>, guards, 8K)


@dataclass(frozen=True)
class VArm:
    kind: str  # a BASELINES name, "policy", "fixed" or "swap"
    policy: object = None  # lookaway.harness.Arm of a policy file (kind "policy" or "nomask")
    selector: str = None  # fixed arms: which clips; swap arms: which control (SWAPS)
    k: int = 0

    @property
    def id(self):
        if self.kind == "fixed":
            return f"fixed-{self.selector}{self.k}@{self.policy.policy_sha[:10]}"
        if self.kind == "swap":
            return f"{self.policy.id}+swap-{self.selector}"
        return self.kind if self.policy is None else self.policy.id

    @property
    def masked(self):
        return self.policy is not None and self.policy.masked

    @property
    def render_key(self):
        if self.kind in ("fixed", "swap"):
            return f"{self.kind}:{self.selector}:{self.k}:{self.policy.policy_sha}:{self.policy.options}"
        return self.kind if self.policy is None else f"{self.policy.policy_sha}:{self.policy.options}"

    @property
    def thinking(self):
        return self.policy is not None and bool(getattr(self.policy.load(), "thinking", False))

    @property
    def protocol(self):
        """The lookaway.rules protocol whose guard runs on this arm: t2 for thinking arms, g1 for non-thinking arms
        whose policy has a controller (the tool forms), None for the rest."""
        if self.thinking:  # a policy may name a variant of t2 (policies/video_budget_think.py: t2-n<N>)
            return getattr(self.policy.load(), "protocol", None) or PROTOCOL
        if self.policy is not None and hasattr(self.policy.load(), "new_controller"):
            return NOTHINK_PROTOCOL
        return None

    @property
    def max_tokens(self):
        if self.protocol:
            return get_protocol(self.protocol).max_tokens
        return DIRECT_MAX_TOKENS if self.kind == "native-direct" else MAX_NEW_TOKENS


def parse_varm(spec):
    if spec in BASELINES:
        return VArm(spec)
    if spec.startswith("fixed:"):
        _, selector, *k = spec.split(":")
        if selector not in SELECTORS:
            raise ValueError(f"unknown selector {selector!r}; one of {SELECTORS}")
        return VArm("fixed", parse_arm(str(FIXED_POLICY)), selector,
                    int(k[0]) if k else (0 if selector in ("oracle", "none") else 4))
    if spec.startswith("swap:"):
        _, control, *policy_file = spec.split(":", 2)
        if control not in SWAPS or not policy_file:
            raise ValueError(f"swap arms are swap:<control>:<policy file>, control one of {SWAPS}: {spec!r}")
        return VArm("swap", parse_arm(policy_file[0]), control)
    return VArm("policy", parse_arm(spec))


def fixed_clips(selector, k, item, info):
    """The clips (1-based) a fixed arm attends to while decoding; "none" leaves only head and tail."""
    n, windows = info["num_clips"], info["clip_windows"]
    if selector == "none":
        return []
    if selector == "oracle":
        if not item.evidence:
            return list(range(1, n + 1))
        hit = VP.grounding([], windows, item.evidence)["evidence_clips"]
        return sorted({c for h in hit for c in range(max(1, h - k), min(n, h + k) + 1)})
    if selector == "uniform":
        return sorted({1 + round(i * (n - 1) / max(k - 1, 1)) for i in range(k)}) if k > 1 else [1 + (n - 1) // 2]
    return sorted(random.Random(f"{item.bench}/{item.id}").sample(range(1, n + 1), min(k, n)))


def siglip_path(bench, cfg_tag):
    """Per item, the SigLIP similarity of the question to each sampled frame (scripts/video/siglip_scores.py)."""
    return SIGLIP_DIR / f"{bench}-{cfg_tag}.json"


def siglip_rank(sims, clips):
    """Clip numbers (1-based) by descending best-frame similarity to the question; ties by number."""
    best = [max(sims[a:b]) for a, b in clips]
    return sorted(range(1, len(clips) + 1), key=lambda k: (-best[k - 1], k))


def run_dir(model_tag, bench, split, cfg_tag, arm_id, seed):
    return OUT / model_tag / f"{bench}-{split}" / cfg_tag / arm_id / f"s{seed}"


def item_digest(item):
    content = json.dumps([item.question, list(item.options), item.answer], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def select_items(bench, split, limit_videos=None, shard=None, item_list=None):
    """Items of a split, optionally limited to a seeded sample of its videos; shard (k, n) keeps the
    k-th of n interleaved slices of the sorted videos."""
    if item_list and (bench, split) not in (("llavavideo", "train"), ("videoholmes", "trainrest")):
        raise ValueError("explicit item lists are restricted to approved training splits")
    items = B.split(bench, split)
    if item_list:
        rows = read_jsonl(item_list)
        keys, partitions = set(), {}
        for r in rows:
            key, video = (r["bench"], r["id"]), (r["bench"], r["video"])
            if r["bench"] not in ("llavavideo", "videoholmes") or r.get("id_schema") != 2:
                raise ValueError(f"invalid training item schema {key}")
            if key in keys or r.get("partition") not in ("sft", "rl", "val"):
                raise ValueError(f"duplicate or invalid training item {key}")
            if video in partitions and partitions[video] != r["partition"]:
                raise ValueError(f"video crosses training partitions: {video}")
            keys.add(key)
            partitions[video] = r["partition"]
        requested = {r["id"]: r for r in rows if r["bench"] == bench}
        index = {it.id: it for it in items}
        if len(index) != len(items) or not requested.keys() <= index.keys():
            raise ValueError(f"item list includes unknown or duplicated {bench} training questions")
        for key, r in requested.items():
            it = index[key]
            if it.video != r["video"] or ("answer" in r and it.answer != r["answer"]):
                raise ValueError(f"item list annotation mismatch: {bench}/{key}")
            if r.get("question_sha256") != item_digest(it):
                raise ValueError(f"item list question content differs: {bench}/{key}")
        items = tuple(it for it in items if it.id in requested)
    videos = sorted({it.video for it in items})
    if limit_videos:
        videos = sorted(random.Random(f"{B.SPLIT_SEED}:{bench}:{split}:pilot").sample(videos, min(limit_videos, len(videos))))
    if shard:
        videos = videos[shard[0]::shard[1]]
    keep = set(videos)
    return tuple(it for it in items if it.video in keep)


def teacher_metadata(arm, model_path, item_list_sha256):
    from ..policy_api import format_options

    a = arm.policy
    if a is None:
        raise ValueError("teacher arms must use pinned policies")
    opts = f"#{format_options(dict(a.options))}" if a.options else ""
    return {"spec": f"{a.policy_file}{opts}" + ("" if a.masked else ":nomask"),
            "policy_sha": a.policy_sha, "options": dict(a.options), "model_path": str(model_path),
            "item_list_sha256": item_list_sha256}


def check_teacher_resume(records, metadata, item_ids):
    for r in records:
        for field, value in metadata.items():
            if r.get(field) != value:
                raise ValueError(f"teacher output has different or missing {field}")
        if r["id"] in item_ids and not _record_checked(r):
            raise ValueError("teacher output contains unchecked records; verify the session before resuming")


def shard_suffix(shard):
    return f".s{shard[0]}of{shard[1]}" if shard else ""


def read_generations(d):
    """Records of a run directory, merged over its shard files."""
    return [r for p in sorted(Path(d).glob("generations*.jsonl")) for r in read_jsonl(p)]


def read_teacher_generations(d, shard):
    """Fixed teacher shards resume only their own file; other shards may be mid-write."""
    return read_jsonl(Path(d) / f"generations{shard_suffix(shard)}.jsonl")


# ---- frames ----------------------------------------------------------------------------------

def _extract_one(args):
    src, cfg_tag, npy, meta = args
    t = time.time()
    m = F.extract(Path(src), F.FrameConfig.parse(cfg_tag), Path(npy), Path(meta))
    return src, len(m["frames_indices"]), time.time() - t


def extract_frames(bench, cfg_tag, workers=24):
    cfg = F.FrameConfig.parse(cfg_tag)
    jobs, missing = [], []
    for video, its in B.by_video(B.load(bench)).items():
        src = B.video_path(its[0])
        npy, meta = F.cache_paths(cfg, bench, video)
        if meta.exists():
            continue
        (jobs if src.exists() else missing).append((str(src), cfg_tag, str(npy), str(meta)))
    print(f"{bench} {cfg_tag}: {len(jobs)} to extract, {len(missing)} videos missing", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as pool:
        futs = [pool.submit(_extract_one, j) for j in jobs]
        for f in as_completed(futs):
            try:
                src, k, dt = f.result()
                done += 1
                print(f"{time.strftime('%H:%M:%S')} {done}/{len(jobs)} {Path(src).name}: {k} frames in {dt:.0f}s", flush=True)
            except Exception as e:  # a broken video is reported, not fatal
                print(f"FAILED: {e!r}", flush=True)
    print(f"extracted {done}/{len(jobs)} in {(time.time() - t0) / 60:.1f} min", flush=True)


def load_video(cfg, bench, video, with_frames=False, prune=None):
    frames, meta = F.load(cfg, bench, video) if with_frames else (None, json.loads(F.cache_paths(cfg, bench, video)[1].read_text()))
    return VP.Video(f"{cfg.tag}/{bench.partition('-')[0]}/{video}", meta, frames, prune)


# ---- rendering --------------------------------------------------------------------------------

_TOK = None


def _init_render(model_path):
    global _TOK
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(model_path)


def render(tok, kind, policy_file, policy_sha, video, question, options=None):
    if kind == "native-direct":
        r, spec = VP.render_native(tok, video, question, direct=True), VP.DIRECT_INSTRUCTION
    elif kind == "native-cot":
        r, spec = VP.render_native(tok, video, question, direct=False), VP.ANSWER_SPEC
    elif kind == "clips-cot":
        r, spec = VP.render_clips_cot(tok, video, question), VP.ANSWER_SPEC
    else:
        r, spec = load_policy(policy_file, policy_sha, options).render(tok, video, question), VP.ANSWER_SPEC
    return VP.render_checked(r, tok, video, question, answer_spec=spec)


def digest(ids):
    return hashlib.sha1(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def _render_job(job):
    kind, policy_file, policy_sha, options, uid, meta, item, selector, k, sims, prune = job
    ids, served, layout = render(_TOK, kind, policy_file, policy_sha, VP.Video(uid, meta, prune=prune), item.mcq(), options)
    if kind == "fixed":
        layout["info"]["fixed_clips"] = fixed_clips(selector, k, item, layout["info"])
    elif kind == "swap":
        layout["info"].update(swap=selector, seed_key=f"{item.bench}/{item.id}")
        if selector == "siglip":
            layout["info"]["siglip_rank"] = siglip_rank(sims, layout["info"]["clips"])
    return np.asarray(ids, dtype=np.int32), (len(served), digest(served)), layout


# ---- generation -------------------------------------------------------------------------------

class VideoAdmission(Admission):
    """lookaway.harness.Admission with a per-request max_tokens."""

    def reserve(self, prompt_len, max_new=None):
        m = self.max_new if max_new is None else max_new
        n = 0
        for g in self.kv["groups"]:
            if g["kind"] == "full":
                n += -(-min(prompt_len + m, self.max_len) // g["block_size"])
            elif g["kind"] == "sliding":
                n += -(-(g["sliding_window"] - 1) // g["block_size"]) + 1
            else:
                n += g["cap_blocks"]
        return n


def engine_kwargs(cfg, max_clips=128):
    # Frames arrive pre-sampled and pre-resized, so the processor's total-pixel cap never binds; it is set to the
    # largest item the frame plan can produce. vLLM derives the encoder budget from this cap and profiles encoder
    # memory with a 2-frame dummy spending the whole cap. Dummy size overrides only shrink that dummy, and an
    # unprofiled full video then OOMs in the vision tower, so none are given.
    return {"language_model_only": False, "max_model_len": MAX_MODEL_LEN, "max_num_batched_tokens": 16384,
            "limit_mm_per_prompt": {"image": 0, "video": {"count": max_clips}},
            "mm_processor_kwargs": {"size": {"longest_edge": cfg.max_frames * cfg.max_pixels, "shortest_edge": 4096},
                                    "cap_pixels_per_frame": False},
            "mm_processor_cache_gb": 16}


def output_model_tag(model_path, output_tag=None):
    """The model level of the run directories: the model directory's name, or the output tag of an isolated run
    (teacher traces, smoke tests), which then keeps its own run directories and sessions."""
    return output_tag or Path(model_path).name


def generate(model_path, bench, split, cfg_tag, arm_specs, seeds, tp=1, limit_videos=None,
             gpu_memory_utilization=0.9, render_workers=32, max_num_seqs=None, shard=None,
             item_list=None, output_tag=None):
    from transformers import AutoConfig, AutoTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    from ..accounting import replay_policy, vanilla_attended
    from ..engine import make_llm, sampling_for
    from ..tokens import token_bytes_table
    from ..transcript import template_family

    cfg, prune = F.parse_input(cfg_tag)  # cfg_tag names the input condition: run directories and records carry it whole
    if output_tag and (Path(output_tag).name != output_tag or output_tag in (".", "..")):
        raise ValueError("output_tag must be a single directory name")
    if item_list and not output_tag:
        raise ValueError("teacher item lists require an isolated output_tag")
    model_tag = output_model_tag(model_path, output_tag)
    list_sha = hashlib.sha256(Path(item_list).read_bytes()).hexdigest() if item_list else None
    tok = AutoTokenizer.from_pretrained(model_path)
    items = select_items(bench, split, limit_videos, shard, item_list=item_list)
    suffix = shard_suffix(shard)
    arms = [parse_varm(a) for a in arm_specs]
    family = template_family(tok)
    sampling = {a.id: sampling_for(Path(model_path).name, family, a.thinking) for a in arms}  # model card, per mode
    videos = {v: load_video(cfg, bench, v, prune=prune) for v in sorted({it.video for it in items})
              if F.cache_paths(cfg, bench, v)[1].exists()}
    skipped = sorted({it.video for it in items} - set(videos))
    if skipped:
        if item_list:
            raise ValueError(f"teacher items lack frames for {len(skipped)} videos")
        print(f"no frames for {len(skipped)} videos (skipped): {skipped[:5]}", flush=True)
    todo = []
    for arm in arms:
        for s in seeds:
            directory = run_dir(model_tag, bench, split, cfg_tag, arm.id, s)
            existing = read_teacher_generations(directory, shard) if item_list else read_generations(directory)
            if item_list:
                check_teacher_resume(existing, teacher_metadata(arm, model_path, list_sha), {it.id for it in items})
            done = {r["id"] for r in existing}
            todo += [(arm, s, it) for it in items if it.video in videos and it.id not in done]
    if not todo:
        print("nothing to do", flush=True)
        return None

    def rkey(t):
        return t[0].render_key, t[2].id

    by_key = {rkey(t): t for t in todo}
    keys = sorted(by_key, key=str)
    sims = {}
    if any(a.selector == "siglip" for a in arms):
        p = siglip_path(bench, cfg_tag)
        if not p.exists():
            raise SystemExit(f"{p} missing; run scripts/video/siglip_scores.py first")
        sims = json.loads(p.read_text())["sims"]
    jobs = []
    for key in keys:
        arm, _, it = by_key[key]
        jobs.append((arm.kind, arm.policy and arm.policy.policy_file, arm.policy and arm.policy.policy_sha,
                     dict(arm.policy.options) if arm.policy else None, videos[it.video].uid, videos[it.video].meta, it, arm.selector, arm.k,
                     sims[it.id] if arm.selector == "siglip" else None, prune))
    t_render = time.time()
    with ProcessPoolExecutor(render_workers, initializer=_init_render, initargs=(model_path,)) as pool:
        rendered = dict(zip(keys, pool.map(_render_job, jobs, chunksize=4)))
    print(f"rendered {len(rendered)} prompts for {len(todo)} requests in {time.time() - t_render:.0f}s", flush=True)
    for v in videos:
        videos[v] = load_video(cfg, bench, v, with_frames=True, prune=prune)

    session = f"{time.strftime('%Y%m%d-%H%M%S')}{suffix}-{os.getpid()}"
    log_dir = OUT / model_tag / "_sessions" / session
    os.environ["DA_VLLM_LOG_DIR"] = str(log_dir)
    extra = engine_kwargs(cfg, max(1, max(len(lay["info"]["clips"]) for _, _, lay in rendered.values())))
    if max_num_seqs:
        extra["max_num_seqs"] = max_num_seqs
    if prune:
        # Pruning recomputes a request's M-RoPE positions (and its position delta, which places the question and every
        # decode step) only when its video embeddings are gathered; a prefix-cache hit on the video skips that, so
        # pruned runs prefill every request in full. Decode cost is unaffected.
        extra.update(video_pruning_method=prune[0], video_pruning_rate=prune[1], enable_prefix_caching=False)
    policies = {a.policy.key: a.policy.load() for a in arms if a.policy}
    if any(a.protocol for a in arms) or any(hasattr(p, "new_controller") for p in policies.values()):
        extra["logits_processors"] = ["lookaway.controller:ControllerLogitsProcessor"]
    t0 = time.time()
    llm = make_llm(model_path, tensor_parallel_size=tp, gpu_memory_utilization=gpu_memory_utilization,
                   scheduling_policy="priority", **extra)
    engine = llm.llm_engine
    t_ready = time.time()
    events = Events(log_dir)
    events.poll()
    # vLLM first allocates a small pool for memory profiling; the served pool is the last one logged.
    kv = [e for e in events.records if e["event"] == "kv_cache"][-1]
    check_import_root(kv)
    ecfg = engine.vllm_config
    admission = VideoAdmission(kv, MAX_NEW_TOKENS, ecfg.scheduler_config.max_num_seqs, ecfg.model_config.max_model_len)
    stop = log_dir / "STOP"
    print(f"engine ready in {t_ready - t0:.0f}s; KV pool {kv['num_blocks']} blocks, admission budget "
          f"{admission.budget} blocks; touch {stop} to finish the requests in flight and stop", flush=True)
    vocab = AutoConfig.from_pretrained(model_path).get_text_config().vocab_size
    token_bytes = token_bytes_table(tok, vocab)

    order = {v: i for i, v in enumerate(videos)}
    queue = deque((t, 0, 0) for t in sorted(todo, key=lambda t: (order[t[2].video], str(t[0].render_key), t[2].id, t[1])))
    outs = {}
    for arm in arms:
        for s in seeds:
            d = run_dir(model_tag, bench, split, cfg_tag, arm.id, s)
            d.mkdir(parents=True, exist_ok=True)
            outs[(arm.id, s)] = open(d / f"generations{suffix}.jsonl", "a")
    inflight, tainted, masked, per_run = {}, set(), [], {}
    resubmits = finished = n_out = 0
    kernel_block = None

    def max_new(t):
        """Thinking arms cap a response at what the context window leaves after its prompt, so the length guard
        fires before the engine cuts the response off."""
        return min(t[0].max_tokens, MAX_MODEL_LEN - rendered[rkey(t)][2]["prompt_len"])

    def blocks_of(t):
        return admission.reserve(rendered[rkey(t)][2]["prompt_len"], max_new(t))

    def metas(t):
        """(da, harness) extra args of a request; harness is None for arms without thinking."""
        arm = t[0]
        layout = rendered[rkey(t)][2]
        da = None
        if arm.policy:
            da = {"policy_file": arm.policy.policy_file, "policy_sha": arm.policy.policy_sha,
                  "options": dict(arm.policy.options), "layout": layout, "mask": arm.masked}
        h = None
        if arm.protocol:
            h = harness_meta(get_protocol(arm.protocol), policies[arm.policy.key], layout, tok, family)
            h["max_tokens"] = max_new(t)
        return da, h

    def submit(t, priority, attempt):
        arm, s, it = t
        ids, _, layout = rendered[rkey(t)]
        mm, uuids = VP.mm_items(videos[it.video], layout["info"]["clips"])
        prompt = {"prompt_token_ids": ids.tolist()}
        if mm:  # text-only renders (E2) send no multimodal data
            prompt.update(multi_modal_data={"video": mm}, multi_modal_uuids={"video": uuids})
        da, h = metas(t)
        extra_args = {**({"da": da} if da else {}), **({"harness": h} if h else {})} or None
        params = SamplingParams(max_tokens=max_new(t), seed=seed_for(it.bench, it.id, s), extra_args=extra_args,
                                **sampling[arm.id], **continuation_stops(layout, tok, family))
        params.output_kind = RequestOutputKind.FINAL_ONLY
        rid = f"{arm.id}|s{s}|{it.bench}|{it.id}#{attempt}"
        blocks = blocks_of(t)
        engine.add_request(rid, prompt, params, priority=priority)
        admission.admit(blocks)
        inflight[rid] = (t, attempt, blocks, time.time())

    while queue or inflight:
        if queue and stop.exists():
            print(f"{stop} found: {len(queue)} requests left for a later run", flush=True)
            queue.clear()
        while queue and admission.fits(blocks_of(queue[0][0])):
            submit(*queue.popleft())
        for o in engine.step():
            if not o.finished:
                continue
            t, attempt, blocks, t_sub = inflight.pop(o.request_id)
            admission.release(blocks)
            arm, s, it = t
            events.poll()
            if arm.masked:
                tainted |= {external_id(e["req_id"]) for e in events.records if e["event"] == "recompute_unmasked"}
                if o.request_id in tainted:
                    resubmits += 1
                    queue.appendleft((t, 0, attempt + 1))
                    continue
            ids_sub, (P, want), layout = rendered[rkey(t)]
            got = list(o.prompt_token_ids)
            if len(got) != P or digest(got) != want:
                raise SystemExit(f"{o.request_id}: served prompt ({len(got)} tokens) differs from the offline "
                                 f"expansion ({P} tokens); layout spans would not index it")
            if kernel_block is None:
                init = events.first("init")
                kernel_block = int(next(iter(init["kernel_block_sizes"].values()))) if init else None
            c = o.outputs[0]
            out_ids = list(c.token_ids)
            post = None
            if arm.thinking:
                th = think_split(think_markers(family), token_bytes, out_ids)
                post = None if th["post_start"] is None else tok.decode(out_ids[th["post_start"]:], skip_special_tokens=True)
            pick = VP.choice(c.text if not arm.thinking else (post or ""), len(it.options), tagged=arm.kind != "native-direct")
            rec = {"model": model_tag, "bench": bench, "split": split, "frames": cfg_tag, "session": session, "arm": arm.id,
                   "kind": arm.policy.kind if arm.kind == "policy" else arm.kind, "seed": s, "id": it.id,
                   "video": it.video, "request_id": o.request_id, "resubmits": attempt, "prompt_tokens": P,
                   "cached_tokens": getattr(o, "num_cached_tokens", None), "num_output": len(out_ids), "finish_reason": c.finish_reason,
                   "latency_s": round(time.time() - t_sub, 2), "choice": pick, "answer": it.answer,
                   "correct": pick == it.answer, "response": c.text}
            if item_list:
                rec.update(teacher_metadata(arm, model_path, list_sha))
            if arm.policy is None:
                v = vanilla_attended(P, len(out_ids))
                rec.update(attended=v, attended_decode=v, attended_block_tokens=v, attended_vanilla_equiv=v)
            else:
                rec["kernel_block"] = kernel_block
                rec.update(replay_policy(policies[arm.policy.key], out_ids, token_bytes, layout, kernel_block,
                                         mask=arm.masked))
            if arm.thinking:
                rec["think"], rec["post_think"] = th, post
            if arm.protocol:
                rec["protocol"] = arm.protocol
                da, h = metas(t)
                rec.update(replay_guard(get_protocol(arm.protocol), {**da, **h}, token_bytes, out_ids, policies[arm.policy.key]))
                focused = layout["info"]["fixed_clips"] if arm.kind == "fixed" else rec["policy_stats"].get("focused", [])
                rec["grounding"] = VP.grounding(focused, layout["info"]["clip_windows"], it.evidence)
            rec["output_ids"] = out_ids
            outs[(arm.id, s)].write(json.dumps(rec, ensure_ascii=False) + "\n")
            outs[(arm.id, s)].flush()
            if arm.masked:
                masked.append((o.request_id, (arm.id, s), P, rec["attended_decode"], rec["attended_block_tokens"]))
            per_run[(arm.id, s)] = per_run.get((arm.id, s), 0) + 1
            finished, n_out = finished + 1, n_out + len(out_ids)
            if finished % 32 == 0 or not (queue or inflight):
                dt = time.time() - t_ready
                print(f"{time.strftime('%H:%M:%S')} {finished}/{len(todo)} done in {dt / 60:.1f} min; {len(inflight)} in "
                      f"flight ({admission.used}/{admission.budget} blocks reserved); {n_out / dt:.0f} output tok/s; "
                      f"{resubmits} resubmitted", flush=True)
    t_done = time.time()

    # One more engine step lets the workers notice the last requests left and log their totals.
    flush = SamplingParams(max_tokens=1)
    flush.output_kind = RequestOutputKind.FINAL_ONLY
    engine.add_request("flush", {"prompt_token_ids": tok("flush", add_special_tokens=False)["input_ids"]}, flush)
    while not any(o.finished for o in engine.step()):
        pass
    time.sleep(1)
    events.poll()
    check = _check_plugin(events, masked)
    meta = {"session": session, "bench": bench, "split": split, "frames": cfg_tag, "model": model_tag,
            "arms": [a.id for a in arms], "seeds": list(seeds), "tp": tp, "git": git_state(), "requests": len(todo),
            "resubmits": resubmits, "engine_init_s": round(t_ready - t0, 1), "generate_s": round(t_done - t_ready, 1),
            "wall_s": round(time.time() - t_render, 1), "kv_cache": kv, "admission_budget": admission.budget,
            "plugin_check": check, "family": family, "sampling": sampling}
    if item_list:
        meta.update(model_path=str(model_path), item_list=str(item_list), item_list_sha256=list_sha)
    (log_dir / "session.json").write_text(json.dumps(meta, indent=1) + "\n")
    for (arm_id, s), n in per_run.items():
        d = run_dir(model_tag, bench, split, cfg_tag, arm_id, s)
        with open(d / f"sessions{suffix}.jsonl", "a") as f:
            f.write(json.dumps({"session": session, "requests": n, "session_requests": finished,
                                "gpu_minutes": round(tp * meta["wall_s"] / 60 * n / max(finished, 1), 2),
                                "git": meta["git"]}) + "\n")
        if check["mismatches"] and any(m[1] == [arm_id, s] or m[1] == (arm_id, s) for m in check["examples"]):
            (d / "CHECK_FAILED").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("requests", "resubmits", "engine_init_s", "generate_s", "wall_s",
                                             "plugin_check")}), flush=True)
    if check["mismatches"]:
        raise SystemExit(f"plugin accounting mismatch in {check['mismatches']} responses; see {log_dir}/session.json")
    return meta


# ---- summaries --------------------------------------------------------------------------------

MASKED_KINDS = ("policy", "fixed", "swap")


def _session_checked(model_tag, session, _cache={}):
    """Whether a session finished and its own plugin cross-check found no mismatch."""
    key = (model_tag, session)
    if key not in _cache:
        p = OUT / model_tag / "_sessions" / str(session) / "session.json"
        _cache[key] = bool(session) and p.exists() and json.loads(p.read_text())["plugin_check"]["mismatches"] == 0
    return _cache[key]


def _record_checked(r):
    return r["kind"] not in MASKED_KINDS or r.get("verified") == "offline" or _session_checked(r["model"], r.get("session"))


def verify(model_tag):
    """Complete the plugin cross-check for masked records whose session ended without its own (e.g. on
    worker loss), against the request_done events every session persisted. A record matching an event
    is stamped verified; one without an event moves to unverified[.s<k>of<n>].jsonl beside its shard
    file, so the next run regenerates it; one whose event disagrees marks its run CHECK_FAILED."""
    events = {}
    for p in (OUT / model_tag / "_sessions").glob("*/events.*.jsonl"):
        for e in read_jsonl(p):
            if e["event"] == "request_done":
                events.setdefault(external_id(e["req_id"]), []).append((p.parent.name, e))
    totals = {"verified": 0, "unverified": 0, "mismatched": 0}
    for p in sorted((OUT / model_tag).glob("*/*/*/s*/generations*.jsonl")):
        keep, drop, bad, stamped = [], [], [], 0
        for r in read_jsonl(p):
            if _record_checked(r):
                keep.append(r)
                continue
            P, found = r["prompt_tokens"], events.get(r["request_id"], [])
            match = [s for s, e in found if P + e["attended"] == r.get("attended_decode", r["attended"])
                     and P + e["attended_blocks"] == r["attended_block_tokens"]]
            if match:
                keep.append({**r, "session": r.get("session") or match[-1], "verified": "offline"})
                stamped += 1
            elif found:
                bad.append(r)
                keep.append(r)
            else:
                drop.append(r)
        if drop:
            with open(p.with_name(p.name.replace("generations", "unverified")), "a") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in drop)
        if drop or stamped:
            tmp = p.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
            os.replace(tmp, p)
        if bad:
            (p.parent / "CHECK_FAILED").write_text(json.dumps([[r["request_id"], r.get("attended_decode", r["attended"]), r["attended_block_tokens"]]
                                                               for r in bad], indent=1) + "\n")
        totals["verified"] += stamped
        totals["unverified"] += len(drop)
        totals["mismatched"] += len(bad)
    return totals


def load_run(model_tag, bench, split, cfg_tag, arm_id, seeds):
    recs = {}
    for s in seeds:
        d = run_dir(model_tag, bench, split, cfg_tag, arm_id, s)
        if (d / "CHECK_FAILED").exists():
            raise SystemExit(f"{d}: plugin accounting check failed; its results are not usable")
        for r in read_generations(d):
            if (r["id"], s) in recs:
                raise SystemExit(f"{d}: item {r['id']} generated twice")
            if not _record_checked(r):
                raise SystemExit(f"{d}: item {r['id']} has no plugin accounting check (its session did not finish); "
                                 f"run `python -m lookaway.video.harness verify --model {model_tag}`")
            recs[(r["id"], s)] = r
    return recs


def _cluster_boot(num_by_video, den_by_video=None, B_=10000, alpha=0.05, seed=0):
    """Ratio of item sums (the mean of the items when den_by_video is None) and its 1 - alpha interval,
    resampling videos, since items cluster by video."""
    vids = list(num_by_video)
    num = np.array([sum(num_by_video[v]) for v in vids], dtype=float)
    den = np.array([sum(den_by_video[v]) if den_by_video else len(num_by_video[v]) for v in vids], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(vids), size=(B_, len(vids)))
    boots = num[idx].sum(1) / den[idx].sum(1)
    return num.sum() / den.sum(), np.percentile(boots, 50 * alpha), np.percentile(boots, 100 - 50 * alpha)


def summarize(model_tag, bench, split, cfg_tag, arm_ids, seeds, ref=None):
    rows, runs = [], {a: load_run(model_tag, bench, split, cfg_tag, a, seeds) for a in arm_ids}
    common = set.intersection(*(set(r) for r in runs.values())) if runs else set()
    for a in arm_ids:
        rs = [runs[a][k] for k in sorted(common)]
        if not rs:
            continue
        g = [r["grounding"] for r in rs if r.get("grounding")]
        row = {"arm": a, "n": len(rs), "acc": np.mean([r["correct"] for r in rs]),
               "format_fail": np.mean([r["choice"] is None for r in rs]),
               "decode_steps": np.mean([r["num_output"] for r in rs]),
               "attended_M": np.mean([r.get("attended_decode", r["attended"]) for r in rs]) / 1e6,
               "reads_M": np.mean([r["attended_block_tokens"] for r in rs]) / 1e6,
               "attended_ratio": np.sum([r.get("attended_decode", r["attended"]) for r in rs]) / np.sum([r["attended_vanilla_equiv"] for r in rs]),
               "prompt_tokens": np.mean([r["prompt_tokens"] for r in rs]),
               "hit_max": np.mean([r["finish_reason"] == "length" for r in rs])}
        if any("policy_stats" in r for r in rs):
            row["focus_used"] = np.mean([r["policy_stats"].get("focus_valid", 0) > 0 for r in rs])
            modes = {}
            for r in rs:
                for m, n in r.get("mode_tokens", {}).items():
                    modes[m] = modes.get(m, 0) + n
            tot = sum(modes.values()) or 1
            row.update({f"tok_{m}": n / tot for m, n in modes.items()})
        if g:
            row["ground_hit"] = np.mean([x["hit"] for x in g])
            row["ground_joint"] = np.mean([r["grounding"]["hit"] and r["correct"] for r in rs if r.get("grounding")])
            row["ground_n"] = len(g)
            row["clips_selected"] = np.mean([x["num_selected"] for x in g])
        rows.append(row)
    if ref:
        for row in rows:
            if row["arm"] == ref:
                continue
            diff, reads, ref_reads = {}, {}, {}
            for k in common:
                a, b = runs[row["arm"]][k], runs[ref][k]
                diff.setdefault(b["video"], []).append(float(a["correct"]) - float(b["correct"]))
                reads.setdefault(b["video"], []).append(a["attended_block_tokens"])
                ref_reads.setdefault(b["video"], []).append(b["attended_block_tokens"])
            m, lo, hi = _cluster_boot(diff)
            row[f"dacc_vs_{ref}"] = f"{m:+.3f} [{lo:+.3f},{hi:+.3f}]"
            m, lo, hi = _cluster_boot(reads, ref_reads)
            row[f"reads_vs_{ref}"] = f"{m:.3f} [{lo:.3f},{hi:.3f}]"
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lookaway.video.harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fr = sub.add_parser("frames")
    fr.add_argument("--bench", required=True)
    fr.add_argument("--frames", default=F.FrameConfig().tag)
    fr.add_argument("--workers", type=int, default=24)
    for name in ("generate", "summary"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--bench", required=True)
        p.add_argument("--split", default="dev")
        p.add_argument("--frames", default=F.FrameConfig().tag,
                       help="input tag: a frame config tag, optionally +<evs|vidcom2>-q<rate> for vLLM video token pruning")
        p.add_argument("--arms", nargs="+", required=True)
        p.add_argument("--seeds", nargs="+", type=int, default=[0])
    g = sub.choices["generate"]
    g.add_argument("--tp", type=int, default=1)
    g.add_argument("--limit-videos", type=int)
    g.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    g.add_argument("--max-num-seqs", type=int)
    g.add_argument("--shard", help="k/n: run the k-th (0-based) of n interleaved slices of the split's videos")
    g.add_argument("--item-list", type=Path, help="frozen training questions; requires --output-tag")
    g.add_argument("--render-workers", type=int, default=32)
    for name in ("generate", "summary"):
        sub.choices[name].add_argument("--output-tag", help="isolated runs (teacher traces, smoke tests): the model-level "
                                                          "output directory name instead of the model directory's")
    sub.choices["summary"].add_argument("--ref")
    sub.add_parser("verify").add_argument("--model", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "frames":
        extract_frames(a.bench, a.frames, a.workers)
    elif a.cmd == "verify":
        print(json.dumps(verify(Path(a.model).name)))
    elif a.cmd == "generate":
        shard = tuple(map(int, a.shard.split("/"))) if a.shard else None
        if shard and not 0 <= shard[0] < shard[1]:
            raise SystemExit(f"bad --shard {a.shard}")
        generate(a.model, a.bench, a.split, a.frames, a.arms, a.seeds, a.tp, a.limit_videos,
                 a.gpu_memory_utilization, render_workers=a.render_workers, max_num_seqs=a.max_num_seqs, shard=shard,
                 item_list=a.item_list, output_tag=a.output_tag)
    else:
        arm_ids = [parse_varm(x).id for x in a.arms]
        for row in summarize(output_model_tag(a.model, a.output_tag), a.bench, a.split, a.frames, arm_ids, a.seeds, a.ref):
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))


if __name__ == "__main__":
    main()

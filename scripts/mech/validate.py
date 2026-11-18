"""Validate the mechanism engine against the HF model before any analysis run.

  1. visible: one-shot HF forward (SDPA, the model's own layer code) vs the engine (chunked prefill + exact-attention
     response pass) on a full-video response: per-token log-probs of the response;
  2. masked: the training-side LookAway mask (lookaway.train.mask, FlexAttention through the HF model, checked
     against vLLM) vs the engine's Access with the video hidden from tau on, on a LookAway response;
  3. chunked state: probe at a cut computed from GDN/KV snapshots vs the same tokens run straight through.
Writes a JSON report; the analysis run requires every check to pass (verdict(): mean |dlogp| <= 0.02, p99 <= 0.25,
or within the FlexAttention reference's own numerical floor for the masked check).
Usage: python scripts/mech/validate.py --model models/Qwen3.6-27B --out outputs/mech/validate.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lookaway.mech import items as I
from lookaway.mech.engine import Engine, access, prompt_visibility
from lookaway.tokens import token_bytes_table

MEAN_TOL, P99_TOL = 0.02, 0.25


def stats(d):
    d = np.abs(np.asarray(d))
    return {"mean": float(d.mean()), "p99": float(np.percentile(d, 99)), "max": float(d.max()), "n": int(d.size)}


def ok(s):
    return s["mean"] <= MEAN_TOL and s["p99"] <= P99_TOL


def verdict(checks):
    """visible: within tolerance; snapshot: KL <= 0.01 and |dp| <= 0.02; masked: within tolerance or within the
    FlexAttention reference's own floor (the training-side gate's factors: 1.5x mean, 2x p99 of flex-unmasked vs engine-visible);
    control (masked vs visible engine) at least 5x the masked error."""
    good = True
    for k, v in checks.items():
        q, kind = k.rsplit("/", 1)
        if kind == "visible":
            good &= ok(v)
        elif kind == "snapshot":
            good &= v["kl"] <= 0.01 and v["max_abs_dp"] <= 0.02
        elif kind == "masked":
            f = checks[f"{q}/flex_floor"]
            good &= v["mean"] <= max(MEAN_TOL, 1.5 * f["mean"]) and v["p99"] <= max(P99_TOL, 2 * f["p99"])
            good &= checks[f"{q}/masked_vs_visible_engine"]["mean"] >= 5 * v["mean"]
    return bool(good)


def hf_logprobs(eng, served, out, vis, pos3, delta, mask_mode=None, policy=None, layout=None, tb=None):
    """Log-probs of out[1:] from a one-shot HF forward (native SDPA, or the training-side FlexAttention LookAway mask)."""
    ids = list(served) + list(out)
    resp = (torch.arange(len(served), len(ids)) + delta)[None].expand(3, -1)
    pos = torch.cat((torch.as_tensor(pos3), resp), 1)
    pos = torch.cat((torch.arange(len(ids))[None], pos), 0)[:, None].to(eng.device)
    inp = torch.tensor(ids, device=eng.device)[None]
    pix = {k: v.to(eng.device) for k, v in vis.items()}
    kw = {}
    if mask_mode in ("da", "danm"):
        from lookaway.train.mask import ATTN_IMPLEMENTATION, block_masks, pack, register_attention, replay_spec

        register_attention()
        spec = replay_spec(policy, layout, out, tb, 16, mask=mask_mode == "da")
        kw["da_block_masks"] = block_masks(pack([spec], [len(ids)], len(ids), eng.device, 16), None, compile=True)
        prev = eng.model.config._attn_implementation
        eng.model.set_attn_implementation(ATTN_IMPLEMENTATION)
    try:
        with torch.inference_mode():
            h = eng.model.model(input_ids=inp, position_ids=pos, use_cache=False, **pix, **kw).last_hidden_state[0]
            h = h[len(served):len(ids) - 1]
            lp = torch.cat([eng.logits(h[i:i + 256]).log_softmax(-1).gather(
                1, torch.tensor(out[1 + i:1 + i + 256], device=eng.device)[:, None])[:, 0] for i in range(0, len(h), 256)])
    finally:
        if mask_mode in ("da", "danm"):
            eng.model.set_attn_implementation(prev)
    return lp.cpu().numpy()


def engine_logprobs(eng, served, out, vemb, pos3, delta, acc):
    pre = eng.prefill(served, pos3, vemb)
    h, _ = eng.run(out, delta, acc)
    return eng.token_stats(h[:-1], None, out[1:])[:, 0], pre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default="videoholmes")
    ap.add_argument("--max-prompt", type=int, default=30000, help="HF one-shot forward must fit one GPU")
    args = ap.parse_args()
    eng = Engine(args.model)
    tb = token_bytes_table(eng.tok, eng.config.get_text_config().vocab_size)
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    la = I.records(args.bench, "lookaway", 1)  # seed 1: not part of the analysis sample (seed 0)
    van = I.records(args.bench, "vanilla", 1)
    report = {"checks": {}}
    picked = []
    for qid in sorted(la):
        r = la[qid]
        if r["prompt_tokens"] <= args.max_prompt and r["policy_stats"].get("hidden_at") and r["num_output"] <= 1500 \
                and qid in van and van[qid]["num_output"] <= 1500:
            picked.append(qid)
        if len(picked) == 2:
            break
    for qid in picked:
        it = I.items(args.bench)[qid]
        # 1. visible, vanilla prompt
        served, layout = I.render(eng.tok, args.bench, qid, "vanilla")
        item = I.build(eng.tok, tb, args.bench, qid, "vanilla", van[qid], served, layout)
        vis = I.vision_inputs(eng.proc, args.bench, it.video, layout["info"]["clips"])
        vemb = eng.video_embeds(vis)
        pos3, delta = I.rope_positions(Qwen3_5Model, eng.config, served, vis["video_grid_thw"], eng.config.video_token_id)
        hf = hf_logprobs(eng, served, item.out, vis, pos3, delta)
        en, pre = engine_logprobs(eng, served, item.out, vemb, pos3, delta, access(len(served)))
        report["checks"][f"{qid}/visible"] = s = stats(hf - en)
        print(qid, "visible", s, flush=True)
        # 3. snapshot probe vs straight run, at the cut c = T // 2
        P, out = len(served), item.out
        c = len(out) // 2
        suf = eng.tok.encode(I.SUFFIX_TEXT, add_special_tokens=False)
        eng.restore(pre["gdn"], P)
        _, snaps = eng.run(out[:c + 3], delta, access(P), boundaries={P + c - 1})
        eng.restore(snaps[P + c - 1], P + c - 1)
        h1, _ = eng.run([out[c - 1]] + suf, delta, access(P))
        eng.restore(pre["gdn"], P)
        h2, _ = eng.run(out[:c] + suf, delta, access(P))
        l1 = eng.logits(h1[-1:]).log_softmax(-1)[0]
        l2 = eng.logits(h2[-1:]).log_softmax(-1)[0]
        kl = float((l2.exp() * (l2 - l1)).sum())
        dp = float((l2.exp() - l1.exp()).abs().max())
        # the probe's tolerance: KL <= 0.01 nats and |dp| <= 0.02 (bf16 segmentation noise, not a state error)
        report["checks"][f"{qid}/snapshot"] = s = {"kl": kl, "max_abs_dp": dp, "mean": 0.0 if kl <= 0.01 and dp <= 0.02 else 1.0,
                                                   "p99": 0.0}
        print(qid, "snapshot", s, flush=True)
        # 2. masked, LookAway prompt and response
        served, layout = I.render(eng.tok, args.bench, qid, "lookaway")
        item = I.build(eng.tok, tb, args.bench, qid, "lookaway", la[qid], served, layout)
        pos3, delta = I.rope_positions(Qwen3_5Model, eng.config, served, vis["video_grid_thw"], eng.config.video_token_id)
        hf = hf_logprobs(eng, served, item.out, vis, pos3, delta, "da", I.notes_policy(), layout, tb)
        P = len(served)
        hid = prompt_visibility(I.hidden_spans(layout), P, 16, eng.device)
        en, _ = engine_logprobs(eng, served, item.out, vemb, pos3, delta, access(P, (P + item.tau - 1, hid)))
        report["checks"][f"{qid}/masked"] = s = stats(hf - en)
        d = np.abs(hf - en)
        s["argmax_minus_tau"] = int(np.argmax(d)) + 1 - item.tau  # target index of the largest error, relative to tau
        s["around_tau"] = [round(float(x), 4) for x in d[max(0, item.tau - 4):item.tau + 3]]
        vis_en, _ = engine_logprobs(eng, served, item.out, vemb, pos3, delta, access(P))
        hf_nm = hf_logprobs(eng, served, item.out, vis, pos3, delta, "danm", I.notes_policy(), layout, tb)
        report["checks"][f"{qid}/flex_floor"] = stats(hf_nm - vis_en)
        report["checks"][f"{qid}/masked_vs_visible_engine"] = stats((vis_en - en)[item.tau:])  # must be well above tol
        print(qid, "masked", s, "control", report["checks"][f"{qid}/masked_vs_visible_engine"], "flex floor",
              report["checks"][f"{qid}/flex_floor"], flush=True)
        del vemb
        torch.cuda.empty_cache()
    report["pass"] = verdict(report["checks"])
    report["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

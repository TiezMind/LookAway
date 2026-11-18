"""Patch-level attention of one example response, for the report's frame overlays.

Re-runs the V pass of the example's LookAway response up to the end of its notes and keeps, for every note row, the
attention over all prompt keys (summed over the 24 heads and 16 full-attention layers), plus each pixel key's
(pair, row, col). Output: outputs/mech/example_<bench>__<qid>.pt.
Usage: python -m lookaway.mech.examples --model models/Qwen3.6-27B --item videoholmes/train/123
"""
import argparse

import numpy as np
import torch

from lookaway.tokens import token_bytes_table

from . import items as I
from .engine import Capture, Engine, access
from .score import CATS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--item", required=True)
    ap.add_argument("--arm", default="lookaway", choices=("lookaway", "notesvis"))
    args = ap.parse_args()
    bench, qid = args.item.split("/", 1)
    eng = Engine(args.model)
    tb = token_bytes_table(eng.tok, eng.config.get_text_config().vocab_size)
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    it = I.items(bench)[qid]
    served, layout = I.render(eng.tok, bench, qid, args.arm)
    item = I.build(eng.tok, tb, bench, qid, args.arm, I.records(bench, args.arm, 0)[qid], served, layout)
    vis = I.vision_inputs(eng.proc, bench, it.video, layout["info"]["clips"])
    vemb = eng.video_embeds(vis)
    pos3, delta = I.rope_positions(Qwen3_5Model, eng.config, served, vis["video_grid_thw"], eng.config.video_token_id)
    v = I.video(bench, it.video)
    pb = I.prompt_bins(eng.tok, v, served, layout)
    P, tau = len(served), item.tau
    pre = eng.prefill(served, pos3, vemb)
    G = pb["n_pairs"]
    out = item.out[:tau]
    key_bins = np.concatenate([pb["bins"], I.response_bins(item, G, tau), np.zeros(64, dtype=np.int32)])
    cat = np.zeros(len(key_bins), dtype=np.int64)
    cap = Capture(key_bins, G + len(I.BIN_NAMES), cat, len(CATS), (key_bins < G).astype(np.float32), P, tau,
                  len(eng.attn_layers), eng.n_heads, eng.device, dump=(P, P + tau))
    eng.restore(pre["gdn"], P)
    eng.run(out, delta, access(P), capture=cap)
    torch.save({"bench": bench, "qid": qid, "arm": args.arm, "tau": tau, "lines": item.lines, "segs": item.segs,
                "dumped": cap.dumped.half().cpu(), "bins": pb["bins"], "row": pb["row"], "col": pb["col"],
                "grid": pb["grid"], "pair_time": pb["pair_time"], "out": out,
                "frames_indices": v.meta["frames_indices"], "fps": v.meta["fps"]},
               I.VH.ROOT / "outputs" / "mech" / f"example_{bench}__{qid.replace('/', '__')}_{args.arm}.pt")
    print("saved", flush=True)


if __name__ == "__main__":
    main()

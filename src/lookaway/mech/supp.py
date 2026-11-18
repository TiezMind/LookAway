"""Exploratory follow-up of the mechanism analyses.

The pre-registered probes found the forced answer unchanged when the response rows stop reading the video's KV, at
every cut (V = H = B within a point) but far lower with no video at all (N). Two questions follow, on the same 199
questions and saved seed-0 responses:

  S1  where the prefill keeps the video for the answer: the full-video prompt prefilled four ways - as served (F); with
      the question and instructions (the tail) unable to attend to the clips in the full-attention layers (Qb); with
      the tail given the Gated DeltaNet recurrent and conv state from before the clips (Gs; the clips themselves are
      encoded normally); both (QbGs) - then the answer forced at c = 0 with the suffix rows not reading the clips
      (exact clip-span masks). Version 1 (outputs/mech/supp, GateSkip) gated the clip positions instead, which also
      changed the clips' own hidden states and KV; the adversarial review found it unclean, so --s1-only re-runs S1
      as described here into outputs/mech/supp_s1v2;
  S2  what the written text alone carries at the call: the LookAway prefix up to tau (+ tool response) after the notes
      prompt without its clips (no video anywhere), against the full-video prefix cut at the same tau (run data).
Output: outputs/mech/supp/<bench>/<qid>.pt.  Usage: python -m lookaway.mech.supp --model ... --shard i/8
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from lookaway.tokens import token_bytes_table

from . import items as I
from . import sample as S
from .engine import PREFILL_CHUNK, Access, Engine, GDNCache, access, prompt_visibility

OUT = I.VH.ROOT / "outputs" / "mech" / "supp"


def clip_span(layout):
    spans = [tuple(v) for k, v in layout["spans"].items() if k.startswith("clip:")]
    return min(s for s, _ in spans), max(e for _, e in spans)


class GateSkip:
    """Forward hooks on the GDN input-gate projections: rows flagged in `mask` (positions of the current chunk) get
    a = b = -1e4, i.e. decay exp(g) = 1 and write strength beta = 0: the recurrent state skips those positions."""

    def __init__(self, eng):
        self.mask, self.handles = None, []
        for layer in eng.lm.layers:
            if layer.layer_type == "linear_attention":
                for mod in (layer.linear_attn.in_proj_a, layer.linear_attn.in_proj_b):
                    self.handles.append(mod.register_forward_hook(self.hook))

    def hook(self, mod, inp, out):
        if self.mask is not None and bool(self.mask.any()):
            out = out.clone()
            out[:, self.mask, :] = -1e4
        return out

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.inference_mode()
def prefill_to(eng, e, pos3, t0, skip=None, skipmask=None):
    """Causal prefill of embeddings e[:, :t0] (chunked), optionally with the GDN skipping flagged positions."""
    eng.kv.len, eng.cache = 0, GDNCache()
    for a in range(0, t0, PREFILL_CHUNK):
        b = min(t0, a + PREFILL_CHUNK)
        if skip is not None:
            skip.mask = skipmask[a:b]
        eng._layers(e[:, a:b], pos3[:, None, a:b], {"kind": "causal"})
    if skip is not None:
        skip.mask = None
    return eng.cache.snapshot()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--s1-only", action="store_true", help="S1 v2 only, to outputs/mech/supp_s1v2")
    args = ap.parse_args()
    out_dir = OUT.parent / "supp_s1v2" if args.s1_only else OUT
    k, n = map(int, args.shard.split("/"))
    work = S.build()[0][k::n]
    eng = Engine(args.model)
    tb = token_bytes_table(eng.tok, eng.config.get_text_config().vocab_size)
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    suffix = eng.tok.encode(I.SUFFIX_TEXT, add_special_tokens=False)
    for w in work:
        bench, qid = w["bench"], w["qid"]
        path = out_dir / bench / (qid.replace("/", "__") + ".pt")
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        try:
            it = I.items(bench)[qid]
            letters = [eng.tok.encode(">" + L, add_special_tokens=False)[0] for L in I.B.LETTERS[:len(it.options)]]
            served, layout = I.render(eng.tok, bench, qid, "vanilla")
            P = len(served)
            vis = I.vision_inputs(eng.proc, bench, it.video, layout["info"]["clips"])
            vemb = eng.video_embeds(vis)
            pos3, delta = I.rope_positions(Qwen3_5Model, eng.config, served, vis["video_grid_thw"], eng.config.video_token_id)
            pos3 = torch.as_tensor(pos3, device=eng.device)
            e = eng.embed(served, vemb)
            t0 = layout["spans"]["tail"][0]
            c0, c1 = clip_span(layout)
            hid = prompt_visibility(I.hidden_spans(layout), P, 16, eng.device)
            tail_vis = torch.ones(t0, dtype=torch.bool, device=eng.device)
            tail_vis[c0:c1] = False
            tail_ids = served[t0:]
            res = {"bench": bench, "qid": qid, "group": w["group"], "answer": I.B.LETTERS.index(it.answer)}

            def probe(snap_P, acc):
                eng.restore(snap_P, P)
                h, _ = eng.run(suffix, delta, acc)
                return eng.letter_logprobs(h[-1], letters)

            def finish(snap_t0, qblind):
                """From the state after the clips (KV length t0): the tail, causal or not reading the clips."""
                eng.restore(snap_t0, t0)
                eng.run(tail_ids, delta, Access(t0, ((t0, tail_vis),)) if qblind else access(t0))
                return eng.cache.snapshot()

            probes = {}
            # S1 v2 (after the adversarial review): the GDN channel is removed by giving the tail the recurrent and
            # conv state from before the clips (Gs'), not by gating the clip positions (which also altered the clips'
            # own hidden states and hence their KV); all masks are exact clip-span masks.
            snap_c0 = prefill_to(eng, e, pos3, c0)
            with torch.inference_mode():
                for a in range(c0, t0, PREFILL_CHUNK):
                    b = min(t0, a + PREFILL_CHUNK)
                    eng._layers(e[:, a:b], pos3[:, None, a:b], {"kind": "causal"})
                snap_t0 = eng.cache.snapshot()
            exact = torch.ones(P, dtype=torch.bool, device=eng.device)
            exact[c0:c1] = False
            for gs in (False, True):
                for qb in (False, True):
                    eng.restore(snap_c0 if gs else snap_t0, t0)  # KV [0, t0) holds the normally encoded clips
                    eng.run(tail_ids, delta, Access(t0, ((t0, tail_vis),)) if qb else access(t0))
                    snapP = eng.cache.snapshot()
                    name = ("Qb" if qb else "") + ("Gs" if gs else "") or "F"
                    probes[name] = probe(snapP, access(P, (P, exact)))
                    if name == "F":
                        probes["F_visible"] = probe(snapP, access(P))
            res["c0"] = probes
            del e, vemb
            if args.s1_only:
                tmp = path.with_suffix(".tmp")
                torch.save(res, tmp)
                tmp.rename(path)
                print(json.dumps({"item": f"{bench}/{qid}", "secs": round(time.time() - t, 1)}), flush=True)
                continue
            # S2: no video anywhere, the LookAway prefix up to tau and the tool response
            rec = I.records(bench, "lookaway", 0)[qid]
            served_n, layout_n = I.render(eng.tok, bench, qid, "lookaway")
            la = I.build(eng.tok, tb, bench, qid, "lookaway", rec, served_n, layout_n)
            keep = np.ones(len(served_n), dtype=bool)
            for name_, (s_, e_) in layout_n["spans"].items():
                if name_.startswith("clip:"):
                    keep[s_:e_] = False
            nv = served_n[keep]
            Pn = len(nv)
            pre = eng.prefill(nv, np.tile(np.arange(Pn), (3, 1)))
            resp = list(layout_n["info"]["responses"]["put_away_video"])
            h, _ = eng.run(la.out[:la.tau] + resp + suffix, 0, access(Pn))
            res["N_notes_tau"] = eng.letter_logprobs(h[-1], letters)
            res["tau"] = la.tau
            # the same notes text, without the notes (forced empty call): the floor of the notes prompt
            S_ = len(layout_n["info"]["start_ids"])
            eng.restore(pre["gdn"], Pn)
            empty = eng.tok.encode("\n</parameter>\n</function>\n</tool_call>", add_special_tokens=False)
            h, _ = eng.run(la.out[:S_] + empty + resp + suffix, 0, access(Pn))
            res["N_notes_empty"] = eng.letter_logprobs(h[-1], letters)
            tmp = path.with_suffix(".tmp")
            torch.save(res, tmp)
            tmp.rename(path)
            print(json.dumps({"item": f"{bench}/{qid}", "secs": round(time.time() - t, 1)}), flush=True)
        except Exception:
            print(json.dumps({"item": f"{bench}/{qid}", "error": traceback.format_exc()}), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

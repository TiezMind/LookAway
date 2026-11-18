"""Score the sample (lookaway.mech.sample): per question, the analysis conditions on the three saved seed-0
responses (full-video, LookAway, Notes + video), written to outputs/mech/run/<bench>/<qid>.pt.

Per question the video is encoded once; the full-video prompt and the notes prompt (shared by LookAway and Notes +
video) are prefilled once each, and every pass resumes from GDN/KV snapshots (src/lookaway/mech/engine.py).
Usage (one lane per GPU): python -m lookaway.mech.score --model models/Qwen3.6-27B --shard 0/8
"""
import argparse
import json
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from lookaway.tokens import token_bytes_table

from . import items as I
from . import sample as S
from .engine import Capture, Engine, access, prompt_visibility

T_MAX = 8192
CUTS = (0, 32, 64, 128, 256, 512, 1024, 2048)
MAX_LINES = 8
BLOCK = 16
THINK_END = "</think>"
CATS = ("pixel", "prompt_text", "tail", "response")  # contribution categories of the keys
OUT = I.VH.ROOT / "outputs" / "mech" / "run"


def f16(x):
    return x.half().cpu() if torch.is_tensor(x) else torch.as_tensor(x).half()


class Question:
    def __init__(self, eng, tb, bench, qid):
        self.eng, self.tb, self.bench, self.qid = eng, tb, bench, qid
        self.it = I.items(bench)[qid]
        self.recs = {k: I.records(bench, k, 0)[qid] for k in ("vanilla", "lookaway", "notesvis")}
        self.suffix = eng.tok.encode(I.SUFFIX_TEXT, add_special_tokens=False)
        self.letters = [eng.tok.encode(">" + L, add_special_tokens=False) for L in I.B.LETTERS[:len(self.it.options)]]
        if any(len(x) != 1 for x in self.letters):
            raise ValueError(f"option tokens are not single tokens: {self.letters}")
        self.letters = [x[0] for x in self.letters]

    # ---- helpers -----------------------------------------------------------------------------------------------

    def probe(self, snap, at, ids, delta, acc):
        """Restore (snap, KV length at) and read the option log-probs after ids (+ suffix)."""
        self.eng.restore(snap, at)
        h, _ = self.eng.run(list(ids) + self.suffix, delta, acc)
        return self.eng.letter_logprobs(h[-1], self.letters)

    def capture(self, pb, item, T, extra_resp=None):
        G = pb["n_pairs"]
        rb = I.response_bins(item, G, T) if extra_resp is None else extra_resp
        key_bins = np.concatenate([pb["bins"], rb, np.full(len(self.suffix) + 64, I.bin_of("r_probe", G))])
        names = np.asarray(I.BIN_NAMES)
        cat = np.full(len(key_bins), 1)
        cat[key_bins < G] = 0
        cat[key_bins == I.bin_of("tail", G)] = 2
        cat[len(pb["bins"]):] = 3
        pix = (key_bins < G).astype(np.float32)
        return Capture(key_bins, G + len(names), cat, len(CATS), pix, len(pb["bins"]), T, len(self.eng.attn_layers),
                       self.eng.n_heads, self.eng.device)

    def pack_capture(self, cap, pb, r0=0):
        """fp16 summaries: layer-mean per-pair/named bin masses, per-layer named bins and per-clip masses."""
        G = pb["n_pairs"]
        heads = self.eng.n_heads
        bins = cap.bins[r0:] / heads  # [rows, L, B]
        clips = torch.as_tensor(pb["clip_of_pair"], device=bins.device).long() - 1
        n_clips = int(clips.max()) + 1
        clip_layer = torch.zeros(bins.shape[0], bins.shape[1], n_clips, device=bins.device)
        clip_layer.index_add_(2, clips, bins[:, :, :G])
        return {"bins_mean": f16(bins.mean(1)), "named_layer": f16(bins[:, :, G:]), "clip_layer": f16(clip_layer),
                "pixhead": f16(cap.pixhead[r0:]), "contrib": f16(cap.contrib[r0:]), "row0": r0}

    def stats(self, hv, hx, out, k0, k1):
        """Token stats of targets out[k0:k1] from rows predicting them (hv/hx rows k0-1..k1-2 relative to P)."""
        return self.eng.token_stats(hv, hx, out[k0:k1])

    # ---- arms ----------------------------------------------------------------------------------------------------

    def run(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

        eng, res = self.eng, {"bench": self.bench, "qid": self.qid, "answer": I.B.LETTERS.index(self.it.answer),
                              "n_options": len(self.it.options), "timing": {}}
        t0 = time.time()
        served_v, layout_v = I.render(eng.tok, self.bench, self.qid, "vanilla")
        served_n, layout_n = I.render(eng.tok, self.bench, self.qid, "lookaway")
        if layout_v["info"]["clips"] != layout_n["info"]["clips"]:
            raise ValueError("the two prompts deliver different clips")
        vis = I.vision_inputs(eng.proc, self.bench, self.it.video, layout_v["info"]["clips"])
        vemb = eng.video_embeds(vis)
        grid = vis["video_grid_thw"]
        del vis
        v = I.video(self.bench, self.it.video)
        res["timing"]["vision"] = time.time() - t0

        la = I.build(eng.tok, self.tb, self.bench, self.qid, "lookaway", self.recs["lookaway"], served_n, layout_n)
        nv = I.build(eng.tok, self.tb, self.bench, self.qid, "notesvis", self.recs["notesvis"], served_n, layout_n)
        res["vanilla"] = self.vanilla(served_v, layout_v, vemb, grid, v, la.tau, nv.tau, Qwen3_5Model)
        res["timing"]["vanilla"] = time.time() - t0
        res["notes"] = self.notes(served_n, layout_n, vemb, grid, v, la, nv, Qwen3_5Model)
        res["timing"]["total"] = time.time() - t0
        return res

    def vanilla(self, served, layout, vemb, grid, v, tau_la, tau_nv, model_cls):
        eng = self.eng
        item = I.build(eng.tok, self.tb, self.bench, self.qid, "vanilla", self.recs["vanilla"], served, layout)
        out, P = item.out[:T_MAX], item.P
        T = len(out)
        think_id = eng.tok.convert_tokens_to_ids(THINK_END)
        ends = [j for j, t in enumerate(out) if t == think_id]
        t_end = ends[-1] if ends else T
        cuts = sorted({min(c, t_end) for c in (*CUTS, tau_la, t_end)})
        ks = sorted({k for k in (512, tau_la, tau_nv) if 1 <= k < T})
        pos3, delta = I.rope_positions(model_cls, eng.config, served, grid, eng.config.video_token_id)
        pb = I.prompt_bins(eng.tok, v, served, layout)
        hid = prompt_visibility(I.hidden_spans(layout), P, BLOCK, eng.device)
        V, Bacc = access(P), access(P, (P, hid))
        Hk = lambda k: access(P, (P + k - 1, hid))  # noqa: E731
        r = {"T": item.T, "T_used": T, "t_end": t_end, "cuts": cuts, "ks": ks, "tau_la": tau_la, "tau_nv": tau_nv,
             "correct": bool(item.rec["correct"]), "P": P,
             "named_key_counts": {n: int((pb["bins"] == I.bin_of(n, pb["n_pairs"])).sum()) for n in I.BIN_NAMES[:5]}}
        pre = eng.prefill(served, pos3, vemb)
        bounds = {P + c - 1 for c in cuts if c >= 1} | {P + k - 1 for k in ks}
        cap = self.capture(pb, item, T)
        eng.restore(pre["gdn"], P)
        hV, snaps = eng.run(out, delta, V, capture=cap, boundaries=bounds)
        r["attn"] = self.pack_capture(cap, pb)
        del cap
        probes = {"V": {}, "H": {}, "B": {}, "N": {}}
        tok = {"VB": None, "VN": None, "Hk": {}}
        # Every pass resuming from a V snapshot overwrites the KV from its resume position on, so they run in
        # decreasing resume position: each finds the prefix it reads intact.
        ops = [(P + c - 1, 0, c) for c in cuts if c >= 1] + [(P + k - 1, 1, k) for k in ks]
        for at, kind, x in sorted(ops, key=lambda o: (-o[0], o[1])):
            snap = pre["gdn"] if at == P else snaps[at]
            if kind == 0:
                probes["V"][x] = self.probe(snap, at, [out[x - 1]], delta, V)
                probes["H"][x] = self.probe(snap, at, [out[x - 1]], delta, Hk(x))
            else:
                eng.restore(snap, at)
                hk, _ = eng.run(out[x - 1:], delta, Hk(x))
                tok["Hk"][x] = self.stats(hV[x - 1:T - 1], hk[:T - x], out, x, T)
                del hk
        if 0 in cuts:
            probes["V"][0] = self.probe(pre["gdn"], P, [], delta, V)
            probes["H"][0] = self.probe(pre["gdn"], P, [], delta, Bacc)
        del snaps
        eng.restore(pre["gdn"], P)
        hB, snapsB = eng.run(out, delta, Bacc, boundaries={P + c - 1 for c in cuts if c >= 1})
        tok["VB"] = self.stats(hV[:T - 1], hB[:T - 1], out, 1, T)
        probes["B"][0] = probes["H"][0]
        for c in sorted(cuts, reverse=True):
            if c >= 1:
                at = P + c - 1
                probes["B"][c] = self.probe(pre["gdn"] if at == P else snapsB[at], at, [out[c - 1]], delta, Bacc)
        del snapsB, hB
        # N: the prompt without its clip spans, no video anywhere
        keep = np.ones(P, dtype=bool)
        for name, (s, e) in layout["spans"].items():
            if name.startswith("clip:"):
                keep[s:e] = False
        served_nv = served[keep]
        Pn = len(served_nv)
        preN = eng.prefill(served_nv, np.tile(np.arange(Pn), (3, 1)))
        hN, snapsN = eng.run(out, 0, access(Pn), boundaries={Pn + c - 1 for c in cuts if c >= 1})
        tok["VN"] = self.stats(hV[:T - 1], hN[:T - 1], out, 1, T)
        for c in sorted(cuts, reverse=True):
            if c >= 1:
                at = Pn + c - 1
                probes["N"][c] = self.probe(preN["gdn"] if at == Pn else snapsN[at], at, [out[c - 1]], 0, access(Pn))
        probes["N"][0] = self.probe(preN["gdn"], Pn, [], 0, access(Pn))
        del snapsN, hN, hV
        r["probes"] = probes
        r["tok"] = tok
        return r

    def notes(self, served, layout, vemb, grid, v, la, nv, model_cls):
        eng = self.eng
        P = len(served)
        pos3, delta = I.rope_positions(model_cls, eng.config, served, grid, eng.config.video_token_id)
        pb = I.prompt_bins(eng.tok, v, served, layout)
        hid = prompt_visibility(I.hidden_spans(layout), P, BLOCK, eng.device)
        V, Bacc = access(P), access(P, (P, hid))
        Hk = lambda k: access(P, (P + k - 1, hid))  # noqa: E731
        pre = eng.prefill(served, pos3, vemb)
        res = {"P": P, "n_pairs": pb["n_pairs"], "pair_time": pb["pair_time"], "clip_of_pair": pb["clip_of_pair"],
               "pixel_keys_per_pair": np.bincount(pb["bins"][pb["bins"] < pb["n_pairs"]], minlength=pb["n_pairs"]),
               "named_key_counts": {n: int((pb["bins"] == I.bin_of(n, pb["n_pairs"])).sum()) for n in I.BIN_NAMES[:5]}}
        # ---- LookAway --------------------------------------------------------------------------------------------
        out, tau = la.out[:T_MAX], la.tau
        T = len(out)
        r = {"T": la.T, "T_used": T, "tau": tau, "segs": la.segs, "lines": la.lines, "correct": bool(la.rec["correct"])}
        cap = self.capture(pb, la, T)
        eng.restore(pre["gdn"], P)
        hV, snaps = eng.run(out, delta, V, capture=cap, boundaries={P + tau - 1})
        r["attn"] = self.pack_capture(cap, pb)
        del cap
        resp = list(la.layout["info"]["responses"]["put_away_video"])
        probe_ids = [out[tau - 1]] + out[tau:tau + len(resp)]
        r["probes"] = {"V": self.probe(snaps[P + tau - 1], P + tau - 1, probe_ids, delta, V),
                       "H": self.probe(snaps[P + tau - 1], P + tau - 1, probe_ids, delta, Hk(tau))}
        eng.restore(snaps[P + tau - 1], P + tau - 1)
        hA, _ = eng.run(out[tau - 1:], delta, Hk(tau))
        r["tok_VH"] = self.stats(hV[tau - 1:T - 1], hA[:T - tau], out, tau, T)
        del hA
        eng.restore(pre["gdn"], P)
        hB, snapsB = eng.run(out, delta, Bacc, boundaries={P + tau - 1})
        r["tok_VB"] = self.stats(hV[:T - 1], hB[:T - 1], out, 1, T)
        r["probes"]["B"] = self.probe(snapsB[P + tau - 1], P + tau - 1, probe_ids, delta, Bacc)
        del hB, snapsB
        r["knockout"] = self.knockout(la, out, pre, P, delta, hV, layout)
        del hV, snaps
        res["lookaway"] = r
        # ---- Notes + video ---------------------------------------------------------------------------------------
        out, tau = nv.out[:T_MAX], nv.tau
        T = len(out)
        r = {"T": nv.T, "T_used": T, "tau": tau, "segs": nv.segs, "lines": nv.lines, "correct": bool(nv.rec["correct"])}
        cap = self.capture(pb, nv, T)
        eng.restore(pre["gdn"], P)
        hV, snaps = eng.run(out, delta, V, capture=cap, boundaries={P + tau - 1})
        r["attn"] = self.pack_capture(cap, pb)
        del cap
        eng.restore(snaps[P + tau - 1], P + tau - 1)
        hH, _ = eng.run(out[tau - 1:], delta, Hk(tau))
        r["tok_VH"] = self.stats(hV[tau - 1:T - 1], hH[:T - tau], out, tau, T)
        del hH
        # neutral reply: same notes, "Notes received." instead of "The video is now hidden. ..."
        resp = list(nv.layout["info"]["responses"]["put_away_video"])
        text = eng.tok.decode(resp, skip_special_tokens=False)
        old = text[text.index("<tool_response>") + len("<tool_response>"):text.index("</tool_response>")]
        neutral = eng.tok.encode(text.replace(old, "\n" + I.NEUTRAL_REPLY + "\n"), add_special_tokens=False)
        out2 = out[:tau] + neutral + out[tau + len(resp):]
        out2 = out2[:T_MAX]
        T2 = len(out2)
        rb = I.response_bins(nv, pb["n_pairs"], T)
        G = pb["n_pairs"]
        rb2 = np.concatenate([rb[:tau], np.full(len(neutral), I.bin_of("r_tool", G)), rb[tau + len(resp):]])[:T2]
        cap = self.capture(pb, nv, T2, extra_resp=rb2)
        eng.restore(snaps[P + tau - 1], P + tau - 1)
        hV2, _ = eng.run(out2[tau - 1:], delta, V, capture=cap)
        r["attn_neutral"] = self.pack_capture(cap, pb, r0=tau - 1)
        del cap
        eng.restore(snaps[P + tau - 1], P + tau - 1)
        hH2, _ = eng.run(out2[tau - 1:], delta, Hk(tau))
        r["tok_VH_neutral"] = self.eng.token_stats(hV2[:T2 - tau], hH2[:T2 - tau], out2[tau:T2])
        r["neutral"] = {"reply_len": len(neutral), "orig_reply_len": len(resp), "T": T2}
        del hV2, hH2, hV, snaps
        res["notesvis"] = r
        return res

    def knockout(self, item, out, pre, P, delta, hV, layout):
        """Per note line: content-token log-probs with the cited clips, or as many random clips, hidden from its rows."""
        eng, rows = self.eng, []
        windows = [tuple(w) for w in layout["info"]["clip_windows"]]
        n_clips = len(windows)
        spans = {k: tuple(layout["spans"][f"clip:{k}"]) for k in range(1, n_clips + 1)}
        lines = [ln for ln in item.lines if ln.get("clips") and ln["tok"][1] - ln["content"] >= 3][:MAX_LINES]
        rng = random.Random(f"{S.SALT}:{self.bench}:{self.qid}:knockout")
        for n, ln in enumerate(lines):
            cited = sorted(ln["clips"])
            near = {k + d for k in cited for d in (-1, 0, 1)}
            pool = [k for k in range(1, n_clips + 1) if k not in near]
            if len(pool) < len(cited):
                rows.append({"line": n, "skipped": "no random clips outside the cited window"})
                continue
            rand = sorted(rng.sample(pool, len(cited)))
            a, b = ln["content"], ln["tok"][1]
            ref = eng.token_stats(hV[a - 1:b - 1], None, out[a:b])[:, 0]
            entry = {"line": n, "cited": cited, "random": rand, "V": ref}
            for name, clips in (("cited", cited), ("random", rand)):
                hidden = sorted(spans[k] for k in clips)
                keep, at = [], 0
                for s, e in hidden:
                    keep.append((at, s))
                    at = e
                keep.append((at, P))
                vis = prompt_visibility([x for x in keep if x[1] > x[0]], P, BLOCK, eng.device)
                eng.restore(pre["gdn"], P)
                h, _ = eng.run(out[:b], delta, access(P, (P + a - 1, vis), (P + b - 1, None)))
                entry[name] = eng.token_stats(h[a - 1:b - 1], None, out[a:b])[:, 0]
            rows.append(entry)
        return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", nargs="*", help="bench/qid items (smoke tests)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))
    if args.only:
        work = [dict(zip(("bench", "qid"), x.split("/", 1))) for x in args.only]
    else:
        work = S.build()[0][k::n]
    eng = Engine(args.model)
    tb = token_bytes_table(eng.tok, eng.config.get_text_config().vocab_size)
    out = Path(args.out)
    for w in work:
        path = out / w["bench"] / (w["qid"].replace("/", "__") + ".pt")
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        try:
            res = Question(eng, tb, w["bench"], w["qid"]).run()
            res["group"] = w.get("group")
            tmp = path.with_suffix(".tmp")
            torch.save(res, tmp)
            tmp.rename(path)
            print(json.dumps({"item": f"{w['bench']}/{w['qid']}", "secs": round(time.time() - t, 1),
                              "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                              "timing": {k: round(v, 1) for k, v in res["timing"].items()}}), flush=True)
        except Exception:
            print(json.dumps({"item": f"{w['bench']}/{w['qid']}", "error": traceback.format_exc()}), flush=True)
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()

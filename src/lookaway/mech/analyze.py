"""Decide the predictions P1-P5 of the mechanism analyses and compute the descriptive statistics, from outputs/mech/run/*/*.pt.

Writes outputs/mech/results.json (decisions with intervals) and outputs/mech/figdata.pt (curves for the figures).
Intervals: paired bootstrap over videos (10,000 resamples, percentile), questions weighted equally (section 3).
Usage: python -m lookaway.mech.analyze [--run outputs/mech/run]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import items as I

NB = 10000
CUT_KS = (0, 32, 64, 128, 256, 512, 1024, 2048)
WD_KS = (64, 128, 256, 512)
WIN = 482  # tokens after the neutral reply (= 512 after tau minus the 30-token original reply)
ROOT_MODEL = I.VH.ROOT / "models" / "Qwen3.6-27B"  # tokenizer only


def softmax(lp):
    lp = np.asarray(lp, dtype=np.float64)
    e = np.exp(lp - lp.max())
    return e / e.sum()


def load(run):
    out = []
    for p in sorted(Path(run).glob("*/*.pt")):
        r = torch.load(p, weights_only=False)
        r["video"] = f"{r['bench']}/{I.items(r['bench'])[r['qid']].video}"
        out.append(r)
    return out


class Boot:
    """Cluster bootstrap weights: W[b, i] = multiplicity of question i's video in resample b."""

    def __init__(self, videos, nb=NB, seed=0):
        uv, inv = np.unique(videos, return_inverse=True)
        rng = np.random.default_rng(seed)
        counts = rng.multinomial(len(uv), np.full(len(uv), 1 / len(uv)), size=nb)  # [nb, videos]
        self.W = counts[:, inv].astype(np.float64)
        self.n = len(videos)

    def mean(self, x, mask=None):
        """(point, lo, hi) of the mean of x over questions (NaN entries and ~mask excluded)."""
        x = np.asarray(x, dtype=np.float64)
        ok = ~np.isnan(x) if mask is None else (~np.isnan(x) & mask)
        xv = np.where(ok, x, 0.0)
        W = self.W * ok
        bs = (W @ xv) / np.maximum(W.sum(1), 1e-12)
        return float(xv.sum() / max(ok.sum(), 1)), *map(float, np.percentile(bs, [2.5, 97.5]))

    def ratio(self, a, b, mask=None):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        ok = ~np.isnan(a) & ~np.isnan(b) if mask is None else (~np.isnan(a) & ~np.isnan(b) & mask)
        av, bv = np.where(ok, a, 0), np.where(ok, b, 0)
        W = self.W * ok
        bs = (W @ av) / (W @ bv)
        return float(av.sum() / bv.sum()), *map(float, np.percentile(bs, [2.5, 97.5]))

    def fn(self, f, *arrays, mask=None):
        """Generic statistic f(weights [n]) for the point (weights = 1) and each resample (slow path)."""
        ok = np.ones(self.n, bool) if mask is None else mask
        pt = f(ok.astype(float))
        bs = np.array([f(w * ok) for w in self.W])
        return float(pt), *map(float, np.nanpercentile(bs, [2.5, 97.5]))


def est(t):
    return {"point": t[0], "lo": t[1], "hi": t[2]}


def withdraw_acc(bench, qids, k):
    a = I.VH.parse_varm(f"policies/video_withdraw_think.py#at={k}")
    d = I.VH.run_dir(I.GEN_MODEL, bench, I.SPLIT, I.CFG.tag, a.id, 0)
    recs = {r["id"]: r for r in I.VH.read_generations(d)}
    return np.array([float(recs[q]["correct"]) if q in recs else np.nan for q in qids])


def enrich_rows(attn_bins, rows, G, P, n_pix, n_named):
    """Per row: pixel and tail enrichment (mass share / key share) and masses; rows are response indices."""
    b = attn_bins[rows].float().numpy()
    keys = P + np.asarray(rows) + 1
    pix = b[:, :G].sum(1)
    tail = b[:, G + I.BIN_NAMES.index("tail")]
    return pix / (n_pix / keys), tail / (n_named["tail"] / keys), pix, tail


_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer

        _TOK = AutoTokenizer.from_pretrained(ROOT_MODEL)
    return _TOK


def notes_seg(r, arm):
    """(start, end) of the notes proper: items.build's end also took the '</', 'parameter' tokens of the closing tag
    (found by the adversarial review); trim them here."""
    x = r["notes"][arm]
    s0, s1 = x["segs"]["r_notes"]
    out = I.records(r["bench"], arm, 0)[r["qid"]]["output_ids"]
    tok = tokenizer()
    text = tok.decode(out[s0:s1])
    k = text.rfind("</")
    if k < 0 or not "</parameter".startswith(text[k:].strip()) and not text[k:].startswith("</parameter"):
        return s0, s1
    j = s1
    while j > s0 and len(tok.decode(out[s0:j])) > k:
        j -= 1
    return s0, j


def _load_supp(R, d):
    S = {}
    for i, r in enumerate(R):
        p = d / r["bench"] / (r["qid"].replace("/", "__") + ".pt")
        if p.exists():
            S[i] = torch.load(p, weights_only=False)
    return S


def exploratory(R, supp, bt, dep, Q, j0):
    """src/lookaway/mech/supp.py (not pre-registered): where the prefill keeps the video for the answer (S1; version 2 in
    outputs/mech/supp_s1v2 replaces the gated version 1, kept as S1v1), and what the written text alone carries at the
    call (S2)."""
    n = len(R)
    S = _load_supp(R, supp)
    S1 = _load_supp(R, supp.parent / "supp_s1v2")
    out = {"n": len(S), "n_s1v2": len(S1)}
    names = ("F_visible", "F", "Qb", "Gs", "QbGs")
    for tag, src in (("S1", S1), ("S1v1", S)):
        q = {k: np.full(n, np.nan) for k in names}
        for i, s in src.items():
            for k in names:
                q[k][i] = softmax(s["c0"][k])[s["answer"]]
        q["N"] = Q["N"][:, j0].copy()
        q["N"][[i for i in range(n) if i not in src]] = np.nan
        for sub, m in (("dependent", dep), ("all", None)):
            out[f"{tag}_{sub}"] = {k: est(bt.mean(v, m)) for k, v in q.items()}
            out[f"{tag}_{sub}_diff"] = {"F-Qb": est(bt.mean(q["F"] - q["Qb"], m)), "F-Gs": est(bt.mean(q["F"] - q["Gs"], m)),
                                        "F-QbGs": est(bt.mean(q["F"] - q["QbGs"], m)), "Qb-N": est(bt.mean(q["Qb"] - q["N"], m)),
                                        "Gs-N": est(bt.mean(q["Gs"] - q["N"], m)), "QbGs-N": est(bt.mean(q["QbGs"] - q["N"], m)),
                                        "Fvis-F": est(bt.mean(q["F_visible"] - q["F"], m))}
    nt, nv, ne, n0 = (np.full(n, np.nan) for _ in range(4))
    for i, s in S.items():
        r = R[i]
        v = r["vanilla"]
        nt[i] = softmax(s["N_notes_tau"])[s["answer"]]
        ne[i] = softmax(s["N_notes_empty"])[s["answer"]]
        nv[i] = softmax(v["probes"]["N"][min(v["tau_la"], v["t_end"])])[r["answer"]]
        n0[i] = softmax(v["probes"]["N"][0])[r["answer"]]
    for sub, m in (("dependent", dep), ("all", None)):
        out[f"S2_{sub}"] = {"notes_at_tau": est(bt.mean(nt, m)), "free_at_tau": est(bt.mean(nv, m)),
                            "notes_minus_free": est(bt.mean(nt - nv, m)), "empty_notes": est(bt.mean(ne, m)),
                            "no_text": est(bt.mean(n0, m)), "full_video_answer_c0": est(bt.mean(Q["V"][:, j0], m))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(I.VH.ROOT / "outputs" / "mech" / "run"))
    ap.add_argument("--out", default=str(I.VH.ROOT / "outputs" / "mech"))
    args = ap.parse_args()
    R = load(args.run)
    n = len(R)
    videos = np.array([r["video"] for r in R])
    dep = np.array([r["group"] == "dependent" for r in R])
    bench = np.array([r["bench"] for r in R])
    bt = Boot(videos)
    res = {"n": n, "n_dependent": int(dep.sum()), "per_bench": {b: int((bench == b).sum()) for b in set(bench)}}
    fig = {}

    # ---- probes ------------------------------------------------------------------------------------------------
    def q_at(r, cond, k):
        v = r["vanilla"]
        c = min(k, v["t_end"])
        return softmax(v["probes"][cond][c])[r["answer"]]

    Q = {cond: np.array([[q_at(r, cond, k) for k in CUT_KS] for r in R]) for cond in "VHBN"}
    gap = Q["V"] - Q["H"]
    res["probe_means"] = {sub: {cond: {str(k): est(bt.mean(Q[cond][:, j], m)) for j, k in enumerate(CUT_KS)}
                                for cond in "VHBN"} for sub, m in (("dependent", dep), ("all", None))}
    fig["probe_q"] = {cond: Q[cond] for cond in "VHBN"}
    t_end = np.array([r["vanilla"]["t_end"] for r in R])
    res["probe_means_thinking"] = {sub: {"n": {str(k): int(((t_end > k) & (m if m is not None else True)).sum()) for k in CUT_KS},
                                         **{cond: {str(k): est(bt.mean(Q[cond][:, j], (t_end > k) & (m if m is not None else np.ones(n, bool))))
                                                   for j, k in enumerate(CUT_KS)} for cond in "VHBN"}}
                                   for sub, m in (("dependent", dep), ("all", None))}
    fig["cut_ks"] = CUT_KS
    j0, j512 = CUT_KS.index(0), CUT_KS.index(512)

    def retention(w):
        g0 = (w * gap[:, j0]).sum() / w.sum()
        return 1 - ((w * gap[:, j512]).sum() / w.sum()) / g0

    p1 = est(bt.fn(retention, mask=dep))
    p1["gap0"] = est(bt.mean(gap[:, j0], dep))
    p1["gap512"] = est(bt.mean(gap[:, j512], dep))
    p1["gapK"] = {str(k): est(bt.mean(gap[:, j], dep)) for j, k in enumerate(CUT_KS)}
    p1["outcome"] = "holds" if p1["point"] >= 0.8 and p1["lo"] >= 0.6 else ("rejected" if p1["hi"] < 0.5 else "inconclusive")
    # consistency: Gap(K) vs measured Withdraw@K loss (seed 0, same questions)
    loss, gaps = [], []
    for k in WD_KS:
        acc = np.concatenate([withdraw_acc(b, [r["qid"] for r in R if r["bench"] == b], k) for b in ("videoholmes", "videommmu")])
        order = [i for b in ("videoholmes", "videommmu") for i, r in enumerate(R) if r["bench"] == b]
        acc_q = np.empty(n)
        acc_q[order] = acc
        van = np.array([float(r["vanilla"]["correct"]) for r in R])
        loss.append(float(np.nanmean((van - acc_q)[dep])))
        gaps.append(p1["gapK"][str(k)]["point"])
    rank = lambda x: np.argsort(np.argsort(x)).astype(float)  # noqa: E731 (no ties expected among 4 means)
    p1["consistency"] = {"K": WD_KS, "withdraw_loss": loss, "gap": gaps,
                         "spearman": float(np.corrcoef(rank(loss), rank(gaps))[0, 1])}
    res["P1"] = p1

    # ---- P2 ----------------------------------------------------------------------------------------------------
    gv = np.array([(lambda v, c: softmax(v["probes"]["V"][c])[r["answer"]] - softmax(v["probes"]["H"][c])[r["answer"]])(
        r["vanilla"], min(r["vanilla"]["tau_la"], r["vanilla"]["t_end"])) for r in R])
    la = [r["notes"]["lookaway"] for r in R]
    gn = np.array([softmax(x["probes"]["V"])[r["answer"]] - softmax(x["probes"]["H"])[r["answer"]] for x, r in zip(la, R)])
    gnB = np.array([softmax(x["probes"]["V"])[r["answer"]] - softmax(x["probes"]["B"])[r["answer"]] for x, r in zip(la, R)])
    p2 = est(bt.mean(gv - gn, dep))
    p2.update(gap_full=est(bt.mean(gv, dep)), gap_notes=est(bt.mean(gn, dep)), all=est(bt.mean(gv - gn)),
              gap_notes_vs_B=est(bt.mean(gnB, dep)))
    p2["outcome"] = "holds" if p2["lo"] > 0 else ("inconclusive (trajectory effect)" if p2["hi"] >= 0 else "reversed")
    res["P2"] = p2

    # ---- P3 ----------------------------------------------------------------------------------------------------
    def kl_win(arr, a, b):
        x = np.asarray(arr)[a:b, 2]
        return float(x.mean()) if len(x) else np.nan

    nvN = np.array([kl_win(r["notes"]["notesvis"]["tok_VH_neutral"], r["notes"]["notesvis"]["neutral"]["reply_len"],
                           r["notes"]["notesvis"]["neutral"]["reply_len"] + WIN) for r in R])
    nvO = np.array([kl_win(r["notes"]["notesvis"]["tok_VH"], 30, 512) for r in R])
    vanK = np.array([kl_win(r["vanilla"]["tok"]["Hk"].get(r["vanilla"]["tau_nv"], np.zeros((0, 4))), 30, 512) for r in R])
    p3 = est(bt.ratio(nvN, vanK))
    p3.update(kl_notesvis_neutral=est(bt.mean(nvN)), kl_vanilla=est(bt.mean(vanK)), ratio_original_reply=est(bt.ratio(nvO, vanK)),
              ratio_dependent=est(bt.ratio(nvN, vanK, dep)), n_used=int((~np.isnan(nvN) & ~np.isnan(vanK)).sum()))
    p3["outcome"] = "holds" if p3["point"] <= 0.5 and p3["hi"] < 1 else ("rejected" if p3["lo"] >= 1 else "inconclusive")
    okr = ~np.isnan(nvN) & ~np.isnan(vanK) & (vanK > 0)
    p3["per_question_ratio"] = {"median": float(np.median(nvN[okr] / vanK[okr])), "mean": est(bt.mean(np.where(okr, nvN / np.where(vanK > 0, vanK, 1), np.nan))),
                                "share_below_1": float(np.mean(nvN[okr] < vanK[okr]))}
    short = [r["notes"]["notesvis"]["neutral"]["T"] - r["notes"]["notesvis"]["tau"] - r["notes"]["notesvis"]["neutral"]["reply_len"] < WIN for r in R]
    p3["short_windows"] = {"notesvis": int(sum(short)),
                           "vanilla": int(sum(r["vanilla"]["T_used"] - r["vanilla"]["tau_nv"] < 512 for r in R))}
    res["P3"] = p3

    # ---- P4 ----------------------------------------------------------------------------------------------------
    p4a, p4b, ex_scores = np.full(n, np.nan), np.full(n, np.nan), {}
    e_true, e_perm = np.full(n, np.nan), np.full(n, np.nan)
    lag, p4a_pred, lead = [], np.full(n, np.nan), []
    for i, r in enumerate(R):
        nt, x = r["notes"], r["notes"]["lookaway"]
        G, cop, npp = nt["n_pairs"], nt["clip_of_pair"], nt["pixel_keys_per_pair"].astype(float)
        n_clips = int(cop.max())
        lines = [ln for ln in x["lines"] if ln.get("clips") and ln["tok"][1] - ln["content"] >= 3][:8]
        b = x["attn"]["bins_mean"].float().numpy()

        def window(clips):
            near = sorted({k + d for k in clips for d in (-1, 0, 1) if 1 <= k + d <= n_clips})
            return np.isin(cop, near)

        def E(rows, w):
            m = b[rows][:, :G].mean(0)
            return (m[w].sum() / m.sum()) / (npp[w].sum() / npp.sum())

        if len(lines) >= 2:
            ws = [window(ln["clips"]) for ln in lines]
            d, et_, ep_ = [], [], []
            for li, ln in enumerate(lines):
                rows = np.arange(ln["content"], min(ln["tok"][1], x["T_used"]))
                if not len(rows):
                    continue
                et = E(rows, ws[li])
                ep = np.mean([E(rows, ws[o]) for o in range(len(lines)) if o != li])
                d.append(et - ep)
                et_.append(et)
                ep_.append(ep)
                ts_rows = np.arange(ln["tok"][0], ln["content"])
                if len(ts_rows):
                    lag.append((E(ts_rows, ws[li]), et))
            dpred = []
            for li, ln in enumerate(lines):  # rows that predict the line's tokens (row P+j predicts y_{j+1})
                pre, c, e_ = ln["tok"][0] - 1, ln["content"] - 1, min(ln["tok"][1] - 1, x["T_used"])
                rows = np.arange(c, e_)
                if not len(rows) or pre < 0:
                    continue
                others = [o for o in range(len(lines)) if o != li]
                et = E(rows, ws[li])
                dpred.append(et - np.mean([E(rows, ws[o]) for o in others]))
                ts = np.arange(pre + 1, c)
                lead.append({"before_timestamp": E(np.array([pre]), ws[li]),
                             "before_timestamp_other": np.mean([E(np.array([pre]), ws[o]) for o in others]),
                             "timestamp": E(ts, ws[li]) if len(ts) else np.nan, "content": et})
            if dpred:
                p4a_pred[i] = np.mean(dpred)
            if d:
                p4a[i] = np.mean(d)
                e_true[i], e_perm[i] = np.mean(et_), np.mean(ep_)
                if x["correct"] and sum(1 for ln in x["lines"] if ln.get("seconds")) >= 5:
                    ex_scores[i] = np.mean(d)
        ko = [e for e in x["knockout"] if "V" in e]
        if ko:
            p4b[i] = np.mean([np.mean(e["cited"] - e["V"]) - np.mean(e["random"] - e["V"]) for e in ko])
    p4 = {"a": est(bt.mean(p4a)), "b": est(bt.mean(p4b)), "E_cited": est(bt.mean(e_true)), "E_other": est(bt.mean(e_perm)), "n_a": int((~np.isnan(p4a)).sum()), "n_b": int((~np.isnan(p4b)).sum())}
    ko_all = [(np.mean(e["cited"] - e["V"]), np.mean(e["random"] - e["V"])) for r in R for e in r["notes"]["lookaway"]["knockout"] if "V" in e]
    p4["knockout_means"] = {"cited": float(np.mean([a for a, _ in ko_all])), "random": float(np.mean([b for _, b in ko_all])),
                            "lines": len(ko_all)}
    p4["lead_lag"] = {k: float(np.nanmean([d_[k] for d_ in lead])) for k in lead[0]} | {"lines": len(lead),
                      "note": "rows that predict: the row before the first timestamp token, the timestamp tokens, the content"}
    p4["a_predicting_rows"] = est(bt.mean(p4a_pred))
    p4["outcome"] = "holds" if p4["a"]["lo"] > 0 and p4["b"]["hi"] < 0 else "does not hold"
    res["P4"] = p4
    # the example of section 5: median P4(a) among correct LookAway responses with >= 5 timestamped lines
    if ex_scores:
        items_ = sorted(ex_scores.items(), key=lambda kv: (kv[1], R[kv[0]]["bench"], R[kv[0]]["qid"]))
        med = items_[(len(items_) - 1) // 2][0]
        res["example"] = {"bench": R[med]["bench"], "qid": R[med]["qid"], "score": ex_scores[med], "candidates": len(items_)}

    # ---- P5 ----------------------------------------------------------------------------------------------------
    dp, dt, curves = np.full(n, np.nan), np.full(n, np.nan), []
    en_p, ea_p, en_t, ea_t = (np.full(n, np.nan) for _ in range(4))
    for i, r in enumerate(R):
        nt, x = r["notes"], r["notes"]["notesvis"]
        G, P = nt["n_pairs"], nt["P"]
        npix = float(nt["pixel_keys_per_pair"].sum())
        s0, s1 = notes_seg(r, "notesvis")
        notes_rows = np.arange(s0, s1)
        a = x["attn_neutral"]
        tau, rl, T2 = x["tau"], x["neutral"]["reply_len"], x["neutral"]["T"]
        after = np.arange(tau + rl, min(tau + rl + WIN, T2))
        if not len(after) or not len(notes_rows):
            continue
        ep_n, et_n, _, _ = enrich_rows(x["attn"]["bins_mean"], notes_rows, G, P, npix, nt["named_key_counts"])
        ep_a, et_a, _, _ = enrich_rows(a["bins_mean"], after - a["row0"], G, P, npix, nt["named_key_counts"])
        dp[i] = 1 - ep_a.mean() / ep_n.mean()
        dt[i] = 1 - et_a.mean() / et_n.mean()
        en_p[i], ea_p[i], en_t[i], ea_t[i] = ep_n.mean(), ep_a.mean(), et_n.mean(), et_a.mean()
    # position control (descriptive, after the adversarial review): the full-video response of the same question at
    # the same row positions (the Notes + video note rows and the 482 rows after the reply)
    vdp, vdt = np.full(n, np.nan), np.full(n, np.nan)
    for i, r in enumerate(R):
        nt, x, v = r["notes"], r["notes"]["notesvis"], r["vanilla"]
        G, npix = nt["n_pairs"], float(nt["pixel_keys_per_pair"].sum())
        s0, s1 = notes_seg(r, "notesvis")
        Tv = len(v["attn"]["bins_mean"])
        nr = np.arange(s0, min(s1, Tv))
        ar = np.arange(x["tau"] + x["neutral"]["reply_len"], min(x["tau"] + x["neutral"]["reply_len"] + WIN, Tv))
        if not len(nr) or not len(ar):
            continue
        nk = v.get("named_key_counts", nt["named_key_counts"])
        p_n, t_n, _, _ = enrich_rows(v["attn"]["bins_mean"], nr, G, v["P"], npix, nk)
        p_a, t_a, _, _ = enrich_rows(v["attn"]["bins_mean"], ar, G, v["P"], npix, nk)
        vdp[i], vdt[i] = 1 - p_a.mean() / p_n.mean(), 1 - t_a.mean() / t_n.mean()
    p5 = est(bt.mean(dp - dt))
    p5.update(drop_pixel=est(bt.mean(dp)), drop_tail=est(bt.mean(dt)), dependent=est(bt.mean(dp - dt, dep)))
    p5["position_control"] = {"fullvideo_drop_pixel": est(bt.mean(vdp)), "fullvideo_drop_tail": est(bt.mean(vdt)),
                              "fullvideo_diff": est(bt.mean(vdp - vdt)), "did_drop_pixel": est(bt.mean(dp - vdp)),
                              "did_diff": est(bt.mean((dp - dt) - (vdp - vdt))),
                              "n": int((~np.isnan(vdp) & ~np.isnan(dp)).sum())}
    p5["outcome"] = "holds" if p5["lo"] > 0 else "does not hold"
    # aggregation robustness (descriptive): ratio of means, medians, share of questions
    p5["ratio_of_means_change"] = {"pixel": est(bt.ratio(ea_p, en_p)), "question": est(bt.ratio(ea_t, en_t))}
    ok5 = ~np.isnan(en_p)
    p5["median_change"] = {"pixel": float(np.median(ea_p[ok5] / en_p[ok5] - 1)),
                           "question": float(np.median(ea_t[ok5] / en_t[ok5] - 1))}
    p5["share"] = {"pixel_fell": float(np.mean(ea_p[ok5] < en_p[ok5])), "question_rose": float(np.mean(ea_t[ok5] > en_t[ok5]))}
    # robustness: the gated, value-weighted output contribution of pixel / tail keys (share of the layer output norm)
    cp, ct, mass_n, mass_a = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i, r in enumerate(R):
        nt, x = r["notes"], r["notes"]["notesvis"]
        s0, s1 = notes_seg(r, "notesvis")
        tau, rl, T2 = x["tau"], x["neutral"]["reply_len"], x["neutral"]["T"]
        a = x["attn_neutral"]
        after = np.arange(tau + rl, min(tau + rl + WIN, T2)) - a["row0"]
        if not len(after) or s1 <= s0:
            continue
        c0 = x["attn"]["contrib"][s0:s1].float().numpy()  # [rows, layers, cats + 1]
        c1 = a["contrib"][after].float().numpy()
        share = lambda c, k: (c[:, :, k] / c[:, :, -1]).mean()  # noqa: E731
        cp[i] = 1 - share(c1, 0) / share(c0, 0)
        ct[i] = 1 - share(c1, 2) / share(c0, 2)
        G = nt["n_pairs"]
        mass_n[i] = x["attn"]["bins_mean"][s0:s1, :G].float().sum(1).mean().item()
        mass_a[i] = a["bins_mean"][after, :G].float().sum(1).mean().item()
    p5["contribution"] = {"drop_pixel": est(bt.mean(cp)), "drop_tail": est(bt.mean(ct)), "diff": est(bt.mean(cp - ct))}
    p5["pixel_mass"] = {"notes": est(bt.mean(mass_n)), "after": est(bt.mean(mass_a))}
    res["P5"] = p5

    # ---- per benchmark (descriptive) ---------------------------------------------------------------------------
    pb = {}
    for b in sorted(set(bench)):
        m = bench == b
        md = m & dep
        pb[b] = {"P1_retention": est(bt.fn(retention, mask=md)), "P1_gap0": est(bt.mean(gap[:, j0], md)),
                 "P1_gap512": est(bt.mean(gap[:, j512], md)), "P2": est(bt.mean(gv - gn, md)),
                 "P3": est(bt.ratio(nvN, vanK, m)), "P4a": est(bt.mean(p4a, m)), "P4b": est(bt.mean(p4b, m)),
                 "P5": est(bt.mean(dp - dt, m)), "n": int(m.sum()), "n_dependent": int(md.sum())}
    res["per_bench_estimates"] = pb

    # ---- descriptive -------------------------------------------------------------------------------------------
    desc = {}
    # token-level video dependence by segment (LookAway: notes vs reasoning; vanilla: first 256 vs rest)
    kl_seg = {"la_notes": [], "la_think": [], "van_first256": [], "van_rest": [], "novel": [], "repeat": []}
    for r in R:
        x = r["notes"]["lookaway"]
        kl = np.asarray(x["tok_VB"])[:, 2]  # targets out[1:]
        s0, s1 = notes_seg(r, "lookaway")
        kl_seg["la_notes"].append(kl[s0 - 1:s1 - 1].mean())
        if "r_think" in x["segs"]:
            t0 = x["segs"]["r_think"][0]
            kl_seg["la_think"].append(kl[t0 - 1:].mean() if len(kl) > t0 else np.nan)
        v = np.asarray(r["vanilla"]["tok"]["VB"])[:, 2]
        kl_seg["van_first256"].append(v[:255].mean())
        kl_seg["van_rest"].append(v[255:].mean() if len(v) > 255 else np.nan)
    desc["kl_VB_segments"] = {k: float(np.nanmean(v)) for k, v in kl_seg.items() if v}
    # tokens that introduce a word vs tokens that repeat one already in the question or the response, within one
    # segment (adversarial review: the first version mixed notes with the reasoning written after the withdrawal)
    tok = tokenizer()
    nr = {"la_notes": ([], []), "van_all": ([], []), "van_first512": ([], [])}
    for r in R:
        it = I.items(r["bench"])[r["qid"]]
        q_ids = set(tok.encode(it.mcq(), add_special_tokens=False))
        for key, arm in (("la_notes", "lookaway"), ("van_all", "vanilla")):
            if arm == "lookaway":
                x = r["notes"]["lookaway"]
                kl = np.asarray(x["tok_VB"])[:, 2]
                s0, s1 = notes_seg(r, "lookaway")
            else:
                x = r["vanilla"]
                kl = np.asarray(x["tok"]["VB"])[:, 2]
                s0, s1 = 0, x["T_used"]
            out = I.records(r["bench"], arm, 0)[r["qid"]]["output_ids"][:x["T_used"]]
            seen = set(q_ids) | set(out[:s0])
            groups = {"all": ([], []), "first512": ([], [])}
            for j in range(max(s0, 1), s1):
                t = out[j]
                if sum(ch.isalnum() for ch in tok.decode([t]).strip()) >= 3:
                    g = 1 if t in seen else 0
                    groups["all"][g].append(kl[j - 1])
                    if j < 512:
                        groups["first512"][g].append(kl[j - 1])
                seen.add(t)
            tgt = [("la_notes", "all")] if arm == "lookaway" else [("van_all", "all"), ("van_first512", "first512")]
            for name, gk in tgt:
                nv_, rp_ = groups[gk]
                nr[name][0].append(np.mean(nv_) if nv_ else np.nan)
                nr[name][1].append(np.mean(rp_) if rp_ else np.nan)
    desc["kl_VB_novel_vs_repeat"] = {name: {"novel": est(bt.mean(np.array(a))), "repeat": est(bt.mean(np.array(b))),
                                            "diff": est(bt.mean(np.array(a) - np.array(b)))} for name, (a, b) in nr.items()}
    desc["kl_VB_novel_vs_repeat"]["definition"] = ("token ids with >= 3 alphanumeric characters; repeat = already in the "
                                                   "question text or earlier in the response; within one segment")
    # what answers the question at c = 0: decode-time reads (V - B) vs the prefill's residual channels (B - N)
    desc["c0_decomposition_dependent"] = {c: est(bt.mean(Q[c][:, j0], dep)) for c in "VBN"}
    desc["c0_decomposition_all"] = {c: est(bt.mean(Q[c][:, j0])) for c in "VBN"}
    # attention over decoding steps, full-video thinking: pixel enrichment in the first 256 tokens vs tokens 512-2048
    e_early, e_late = np.full(n, np.nan), np.full(n, np.nan)
    for i, r in enumerate(R):
        v, nt = r["vanilla"], r["notes"]
        G, npix = nt["n_pairs"], float(nt["pixel_keys_per_pair"].sum())
        T = len(v["attn"]["bins_mean"])
        e, _, _, _ = enrich_rows(v["attn"]["bins_mean"], np.arange(T), G, v["P"], npix, v.get("named_key_counts", nt["named_key_counts"]))
        e_early[i] = e[:256].mean()
        if T > 512:
            e_late[i] = e[512:2048].mean()
    desc["vanilla_pixel_enrichment"] = {"first256": est(bt.mean(e_early)), "512to2048": est(bt.mean(e_late)),
                                        "ratio": est(bt.ratio(e_late, e_early))}
    desc["truncated_responses"] = int(sum(r["vanilla"]["T"] > r["vanilla"]["T_used"] for r in R) +
                                      sum(r["notes"][k]["T"] > r["notes"][k]["T_used"] for r in R for k in ("lookaway", "notesvis")))
    res["descriptive"] = desc
    supp = Path(args.run).parent / "supp"
    if supp.exists():
        res["exploratory"] = exploratory(R, supp, bt, dep, Q, j0)
    fig["records"] = [{"bench": r["bench"], "qid": r["qid"], "group": r["group"]} for r in R]
    fig["p4a"], fig["p4b"], fig["p5_drop_pix"], fig["p5_drop_tail"] = p4a, p4b, dp, dt
    fig["p3"] = {"nv_neutral": nvN, "nv_orig": nvO, "vanilla": vanK}
    fig["gap_full_tau"], fig["gap_notes_tau"] = gv, gn
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    torch.save(fig, Path(args.out) / "figdata.pt")
    print(json.dumps({k: res[k].get("outcome") if isinstance(res[k], dict) else res[k] for k in res}, indent=1, default=str))


if __name__ == "__main__":
    main()

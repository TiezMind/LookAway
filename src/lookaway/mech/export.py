"""Export the data behind the paper's mechanism figures as plain JSON + PNG (report/figdata/), so that a renderer
needs only numpy and matplotlib.
Usage: python -m lookaway.mech.export
"""
import json
from pathlib import Path

import numpy as np
import torch

from . import analyze as A
from . import figures as Fg
from . import items as I

ROOT = I.VH.ROOT
OUT = ROOT / "report" / "figdata"


def curve(mid, m, lo, hi):
    return {"x": [float(v) for v in mid], "mean": [float(v) for v in m], "lo": [float(v) for v in lo],
            "hi": [float(v) for v in hi]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((ROOT / "outputs" / "mech" / "results.json").read_text())
    fd = torch.load(ROOT / "outputs" / "mech" / "figdata.pt", weights_only=False)
    R0 = A.load(ROOT / "outputs" / "mech" / "run")
    by = {(r["bench"], r["qid"]): r for r in R0}
    R = [by[(x["bench"], x["qid"])] for x in fd["records"]]
    dep = np.array([r["group"] == "dependent" for r in R])
    data = {"notes": "all curves: mean over questions with 95% normal intervals (figures only; the report's decisions "
                     "use the cluster bootstrap of results.json)"}

    # (a) the example: its Notes + video response (neutral reply after the notes), rows x frame pairs
    ex = by[(res["example"]["bench"], res["example"]["qid"])]
    M, tau, rl = Fg.heatmap_rows(ex, "notesvis")
    x = ex["notes"]["notesvis"]
    M = M[:tau + rl + 640]
    data["example"] = {"bench": ex["bench"], "qid": ex["qid"], "tau": int(tau), "reply_len": int(rl),
                       "pair_time": [float(t) for t in ex["notes"]["pair_time"]],
                       "rows_by_pairs": np.round(M, 6).tolist(), "pixel_mass": np.round(M.sum(1), 5).tolist(),
                       "lines": [{"seconds": ln.get("seconds"), "tok": ln["tok"], "text": ln["text"]} for ln in x["lines"]
                                 if ln.get("seconds")],
                       "question": I.items(ex["bench"])[ex["qid"]].mcq(), "answer": I.items(ex["bench"])[ex["qid"]].answer,
                       "rule": "the question whose LookAway response has the median P4(a) score among correct responses "
                               "with >= 5 timestamped lines; shown: the same question's Notes + video "
                               "response, which keeps the video readable throughout"}
    # frames + patch attention at the cited times (Notes + video response dump)
    d = torch.load(ROOT / "outputs" / "mech" / f"example_{ex['bench']}__{ex['qid'].replace('/', '__')}_notesvis.pt",
                   weights_only=False)
    from lookaway.video import frames as Fr
    from PIL import Image

    frames, _ = Fr.load(I.CFG, d["bench"], I.items(d["bench"])[d["qid"]].video)
    bins, row, col, (gh, gw) = d["bins"], d["row"], d["col"], d["grid"]
    att = d["dumped"].float().numpy() / (24 * 16)
    pt = np.asarray(d["pair_time"])
    patches = []
    for k, ln in enumerate([ln for ln in d["lines"] if ln.get("seconds") and ln["tok"][1] - ln["content"] >= 3]):
        rows = np.arange(ln["content"], ln["tok"][1])
        a = att[rows].mean(0)
        lo, hi = ln["seconds"]
        win = np.flatnonzero((pt >= lo - 4) & (pt <= hi + 4))
        g = int(win[np.argmax([a[bins == w].sum() for w in win])])
        sel = bins == g
        heat = np.zeros((gh, gw))
        heat[row[sel], col[sel]] = a[sel]
        f = f"frame_{k}.png"
        Image.fromarray(np.asarray(frames[2 * g])).save(OUT / f)
        # the line's attention over all frame pairs (where in time it looks), pixel keys only
        per_pair = np.bincount(bins[bins < len(pt)], weights=a[bins < len(pt)], minlength=len(pt))
        patches.append({"line": ln["text"], "seconds": ln["seconds"], "frame_png": f, "pair": g,
                        "pair_time": float(pt[g]), "heat": np.round(heat, 7).tolist(),
                        "attention_over_time": np.round(per_pair, 6).tolist()})
    data["patches"] = patches
    # the example's LookAway response, token by token: KL(video readable || hidden from the start) of each own token
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(A.ROOT_MODEL)
    la = ex["notes"]["lookaway"]
    out = I.records(ex["bench"], "lookaway", 0)[ex["qid"]]["output_ids"]
    kl = np.asarray(la["tok_VB"])[:, 2]
    seg_of = {}
    for name, (a, b) in la["segs"].items():
        for j in range(a, b):
            seg_of[j] = name
    end = min(len(out), la["segs"]["r_think"][0] + 160)
    data["token_strip"] = [{"t": tok.decode([out[j]]), "kl": float(kl[j - 1]) if j >= 1 else 0.0,
                            "seg": seg_of.get(j, "r_think")} for j in range(la["segs"]["r_notes"][0], end)]

    # (b) pixel enrichment aligned at the end of the notes, (c) KL after the notes
    curves = {}
    xs = {"nvn": [], "nvo": [], "van": []}
    ys = {"nvn": [], "nvo": [], "van": []}
    kx = {"nvn": [], "nvo": [], "van": []}
    ky = {"nvn": [], "nvo": [], "van": []}
    tx, ty = {"nvn": [], "van": []}, {"nvn": [], "van": []}
    for r in R:
        nt, x, v = r["notes"], r["notes"]["notesvis"], r["vanilla"]
        G, P, npix = nt["n_pairs"], nt["P"], float(nt["pixel_keys_per_pair"].sum())
        tau, rl = x["tau"], x["neutral"]["reply_len"]
        rows = np.arange(0, tau - 1)
        rows2 = np.arange(tau - 1, x["neutral"]["T"])
        xs["nvn"].append(np.concatenate([rows, rows2]) - (tau + rl))
        ys["nvn"].append(np.concatenate([Fg.pixel_enrichment(x["attn"], rows, P, G, npix),
                                         Fg.pixel_enrichment(x["attn_neutral"], rows2, P, G, npix)]))
        ntail = nt["named_key_counts"]["tail"]
        tx["nvn"].append(np.concatenate([rows, rows2]) - (tau + rl))
        ty["nvn"].append(np.concatenate([Fg.tail_enrichment(x["attn"], rows, P, G, ntail),
                                         Fg.tail_enrichment(x["attn_neutral"], rows2, P, G, ntail)]))
        rows3 = np.arange(0, len(x["attn"]["bins_mean"]))
        xs["nvo"].append(rows3 - (tau + 30))
        ys["nvo"].append(Fg.pixel_enrichment(x["attn"], rows3, P, G, npix))
        tv = v["tau_nv"]
        rv = np.arange(0, len(v["attn"]["bins_mean"]))
        xs["van"].append(rv - (tv + 30))
        ys["van"].append(Fg.pixel_enrichment(v["attn"], rv, v["P"], G, npix))
        tx["van"].append(rv - (tv + 30))
        ty["van"].append(Fg.tail_enrichment(v["attn"], rv, v["P"], G, v["named_key_counts"]["tail"]))
        a = np.asarray(x["tok_VH_neutral"])[:, 2]
        kx["nvn"].append(np.arange(len(a)) - rl)
        ky["nvn"].append(a)
        b = np.asarray(x["tok_VH"])[:, 2]
        kx["nvo"].append(np.arange(len(b)) - 30)
        ky["nvo"].append(b)
        if tv in v["tok"]["Hk"]:
            c = np.asarray(v["tok"]["Hk"][tv])[:, 2]
            kx["van"].append(np.arange(len(c)) - 30)
            ky["van"].append(c)
    labels = {"nvn": "Notes + video, neutral reply", "nvo": "Notes + video, \"video hidden\" reply",
              "van": "full-video thinking, aligned at the same step"}
    curves["pixel_enrichment"] = {k: {**curve(*Fg.binned(xs[k], ys[k], -256, 480)), "label": labels[k]} for k in xs}
    curves["tail_enrichment"] = {k: {**curve(*Fg.binned(tx[k], ty[k], -256, 480)), "label": labels[k]} for k in tx}
    curves["kl_after_notes"] = {k: {**curve(*Fg.binned(kx[k], ky[k], 0, 480, step=32)), "label": labels[k]} for k in kx}
    curves["x_note"] = "tokens from the start of the post-notes thinking (tau + reply); full-video: tau_NV + 30"
    data["curves"] = curves

    # (d) answer probes over cuts (dependent subset) and the measured Withdraw@K accuracy
    pm = res["probe_means_thinking"]["dependent"]  # responses still thinking at each cut (adversarial review)
    ns = pm["n"]
    data["probes"] = {"cuts": list(A.CUT_KS), "label": {"V": "video kept", "H": "video withdrawn at the cut",
                                                         "B": "video withdrawn at the start", "N": "no video at all"},
                      "n_per_cut": ns,
                      **{c: {k: pm[c][k] for k in pm[c]} for c in "VHBN"},
                      "withdraw_acc": {str(k): 1 - l for k, l in zip(res["P1"]["consistency"]["K"],
                                                                    res["P1"]["consistency"]["withdraw_loss"])},
                      "subset": f"dependent, still thinking (n = {ns['0']}-{ns['2048']}): "
                                "full-video thinking right, Withdraw@start wrong (seed 0)"}
    data["exploratory"] = res["exploratory"]
    data["P"] = {k: res[k] for k in ("P1", "P2", "P3", "P4", "P5")}
    data["descriptive"] = res["descriptive"]
    # steps and layers
    xs_, pix, tail, own = [], [], [], []
    for r in R:
        b = r["vanilla"]["attn"]["bins_mean"].float().numpy()
        G = b.shape[1] - len(I.BIN_NAMES)
        xs_.append(np.arange(len(b)))
        pix.append(b[:, :G].sum(1))
        tail.append(b[:, G + I.BIN_NAMES.index("tail")])
        own.append(b[:, G + I.BIN_NAMES.index("r_think"):].sum(1))
    data["steps"] = {"pixels": curve(*Fg.binned(xs_, pix, 0, 2048, 32)), "question": curve(*Fg.binned(xs_, tail, 0, 2048, 32)),
                     "own_text": curve(*Fg.binned(xs_, own, 0, 2048, 32))}
    notes_l, after_l = [], []
    for r in R:
        nt, x = r["notes"], r["notes"]["notesvis"]
        s0, s1 = x["segs"]["r_notes"]
        tau, rl, T2 = x["tau"], x["neutral"]["reply_len"], x["neutral"]["T"]
        rows = np.arange(tau + rl, min(tau + rl + A.WIN, T2)) - x["attn_neutral"]["row0"]
        if len(rows) and s1 > s0:
            notes_l.append(x["attn"]["clip_layer"][s0:s1].float().numpy().sum(-1).mean(0))
            after_l.append(x["attn_neutral"]["clip_layer"][rows].float().numpy().sum(-1).mean(0))
    data["layers"] = {"layer_ids": [4 * i + 3 for i in range(16)], "notes": np.mean(notes_l, 0).tolist(),
                      "after": np.mean(after_l, 0).tolist()}
    (OUT / "data.json").write_text(json.dumps(data, default=float) + "\n")
    print("exported", OUT, len(patches), "patches")


if __name__ == "__main__":
    main()

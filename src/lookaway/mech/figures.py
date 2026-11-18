"""Figures of the mechanism report from outputs/mech/run, results.json and figdata.pt.

Palette and type follow the paper's figures: purple = notes / LookAway, orange = full-video access or
withdrawal without notes, gray = references. Output: report/figures/*.pdf.
Usage: python -m lookaway.mech.figures [--run outputs/mech/run]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from . import analyze as A  # noqa: E402
from . import items as I  # noqa: E402

PURPLE, ORANGE, GRAY = "#6a4fd0", "#eb6834", "#8a8986"
LIGHTPURPLE, LIGHTORANGE, LIGHTGRAY = "#c4b8ef", "#f4b293", "#dddcd8"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arimo", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
ROOT = I.VH.ROOT
OUT = ROOT / "report" / "figures"
BIN = 16


def binned(xs, ys, lo, hi, step=BIN):
    """Mean and 95% interval (over questions) of per-question binned curves; xs/ys: lists of arrays."""
    edges = np.arange(lo, hi + step, step)
    M = np.full((len(xs), len(edges) - 1), np.nan)
    for i, (x, y) in enumerate(zip(xs, ys)):
        idx = np.digitize(x, edges) - 1
        for b in range(len(edges) - 1):
            sel = idx == b
            if sel.any():
                M[i, b] = np.nanmean(y[sel])
    mid = (edges[:-1] + edges[1:]) / 2
    mean = np.nanmean(M, 0)
    n = np.sum(~np.isnan(M), 0)
    se = np.nanstd(M, 0) / np.sqrt(np.maximum(n, 1))
    return mid, mean, mean - 1.96 * se, mean + 1.96 * se


def pixel_enrichment(attn, rows, P, G, npix):
    b = attn["bins_mean"][rows - attn["row0"]].float().numpy()
    return b[:, :G].sum(1) / (npix / (P + rows + 1))


def tail_enrichment(attn, rows, P, G, ntail):
    b = attn["bins_mean"][rows - attn["row0"]].float().numpy()
    return b[:, G + I.BIN_NAMES.index("tail")] / (ntail / (P + rows + 1))


# ---- panel helpers ------------------------------------------------------------------------------------------------

def panel_tau_locked(ax, ax2, R):
    """Pixel enrichment and per-token KL(p_V || p_H) aligned at the start of post-notes thinking."""
    xs = {"nvn": [], "nvo": [], "van": []}
    ys = {"nvn": [], "nvo": [], "van": []}
    kx = {"nvn": [], "van": []}
    ky = {"nvn": [], "van": []}
    for r in R:
        nt, x, v = r["notes"], r["notes"]["notesvis"], r["vanilla"]
        G, P, npix = nt["n_pairs"], nt["P"], float(nt["pixel_keys_per_pair"].sum())
        tau, rl = x["tau"], x["neutral"]["reply_len"]
        rows = np.arange(0, tau - 1)  # notes rows (identical in both reply variants)
        e0 = pixel_enrichment(x["attn"], rows, P, G, npix)
        rows2 = np.arange(tau - 1, x["neutral"]["T"])
        e2 = pixel_enrichment(x["attn_neutral"], rows2, P, G, npix)
        xs["nvn"].append(np.concatenate([rows, rows2]) - (tau + rl))
        ys["nvn"].append(np.concatenate([e0, e2]))
        rows3 = np.arange(0, min(x["T_used"], len(x["attn"]["bins_mean"])))
        xs["nvo"].append(rows3 - (tau + 30))
        ys["nvo"].append(pixel_enrichment(x["attn"], rows3, P, G, npix))
        tv = v["tau_nv"]
        rv = np.arange(0, len(v["attn"]["bins_mean"]))
        xs["van"].append(rv - (tv + 30))
        ys["van"].append(pixel_enrichment(v["attn"], rv, v["P"], G, npix))
        a = np.asarray(x["tok_VH_neutral"])[:, 2]
        kx["nvn"].append(np.arange(len(a)) - rl)
        ky["nvn"].append(a)
        if tv in v["tok"]["Hk"]:
            b = np.asarray(v["tok"]["Hk"][tv])[:, 2]
            kx["van"].append(np.arange(len(b)) - 30)
            ky["van"].append(b)
    style = {"nvn": (PURPLE, "-", "Notes + video (neutral reply)"),
             "nvo": (LIGHTPURPLE, "--", "Notes + video (“video hidden” reply)"),
             "van": (ORANGE, "-", "Full-video thinking, aligned at τ")}
    for k in ("van", "nvo", "nvn"):
        mid, m, lo, hi = binned(xs[k], ys[k], -256, 480)
        c, ls, lab = style[k]
        ax.fill_between(mid, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(mid, m, color=c, ls=ls, lw=1.1, label=lab)
    ax.axvline(0, color=INK2, lw=0.6, ls=":")
    ax.axhline(1, color=LIGHTGRAY, lw=0.6)
    ax.set_xlabel("tokens from the end of the notes (τ + reply)")
    ax.set_ylabel("pixel attention enrichment")
    ax.legend(frameon=False, fontsize=5.6, loc="upper right")
    for k in ("van", "nvn"):
        mid, m, lo, hi = binned(kx[k], ky[k], 0, 480, step=32)
        c, ls, lab = style[k]
        ax2.fill_between(mid, lo, hi, color=c, alpha=0.18, lw=0)
        ax2.plot(mid, m, color=c, ls=ls, lw=1.1, label=lab)
    ax2.set_xlabel("tokens after the notes")
    ax2.set_ylabel("KL(video kept ‖ hidden), nats/token")
    ax2.set_ylim(bottom=0)


def panel_probes(ax, R, res, fig_data):
    ks = list(A.CUT_KS)
    xpos = [0] + [np.log2(k) - 4 for k in ks[1:]]  # 0 at the start, then log2 spacing (32 -> 1, ..., 2048 -> 7)
    dep = np.array([r["group"] == "dependent" for r in R])
    lab = {"V": ("video kept", GRAY, "-"), "H": ("withdrawn at the cut", ORANGE, "-"),
           "B": ("withdrawn at the start", LIGHTORANGE, "--"), "N": ("no video at all", INK2, ":")}
    for cond in ("V", "H", "B", "N"):
        q = fig_data["probe_q"][cond][dep]
        m = q.mean(0)
        se = q.std(0) / np.sqrt(len(q))
        c = lab[cond]
        ax.fill_between(xpos, m - 1.96 * se, m + 1.96 * se, color=c[1], alpha=0.15, lw=0)
        ax.plot(xpos, m, color=c[1], ls=c[2], lw=1.1, marker="o", ms=2.2, label=c[0])
    cons = res["P1"]["consistency"]
    wx = [np.log2(k) - 4 for k in cons["K"]]
    ax.plot(wx, 1 - np.asarray(cons["withdraw_loss"]), ls="none", marker="o", mfc="white", mec=ORANGE, ms=3.6, mew=0.9,
            label="Withdraw@K, free generation (acc.)")
    ax.set_xticks(xpos)
    ax.set_xticklabels([str(k) for k in ks], fontsize=6)
    ax.set_xlabel("cut c: reasoning tokens written before the answer is forced")
    ax.set_ylabel("p(correct option)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=5.6, loc="lower right")


def heatmap_rows(r, use="notesvis"):
    """Rows x pairs pixel attention of the example's Notes + video response (neutral reply after the notes)."""
    nt, x = r["notes"], r["notes"][use]
    G = nt["n_pairs"]
    tau = x["tau"]
    a0 = x["attn"]["bins_mean"][:tau - 1, :G].float().numpy()
    if use == "notesvis":
        a1 = x["attn_neutral"]["bins_mean"][:, :G].float().numpy()
        rl = x["neutral"]["reply_len"]
    else:
        a1 = x["attn"]["bins_mean"][tau - 1:, :G].float().numpy()
        rl = 30
    return np.concatenate([a0, a1]), tau, rl


def panel_heatmap(ax, axm, r, use="notesvis", max_after=640):
    nt, x = r["notes"], r["notes"][use]
    G, times = nt["n_pairs"], nt["pair_time"]
    M, tau, rl = heatmap_rows(r, use)
    M = M[:tau + rl + max_after]
    npp = nt["pixel_keys_per_pair"].astype(float)
    E = M / (npp / npp.sum())[None]  # per-pair mass over the pair's share of pixel keys (uniform over pixels = mass)
    rows = np.arange(len(M))
    ext = [times[0], times[-1], rows[-1], 0]
    im = ax.imshow(np.clip(M, 1e-5, None), aspect="auto", extent=ext, cmap="magma_r",
                   norm=LogNorm(vmin=1e-4, vmax=max(2e-2, float(np.percentile(M, 99.9)))), interpolation="nearest")
    for ln in x["lines"]:
        if ln.get("seconds"):
            a, b = ln["seconds"]
            y0, y1 = ln["tok"]
            ax.plot([a, max(b, a + 0.01)], [(y0 + y1) / 2] * 2, color="#19a974", lw=1.6, solid_capstyle="butt")
            ax.plot([a], [(y0 + y1) / 2], marker="o", ms=2.2, color="#19a974")
    ax.axhline(tau, color="white", lw=0.8, ls="--")
    ax.axhline(tau, color=INK, lw=0.5, ls="--")
    ax.text(times[-1], tau, " τ: notes end", va="center", ha="left", fontsize=5.6, color=INK, clip_on=False)
    ax.set_xlabel("video time (s)")
    ax.set_ylabel("response token")
    pix = M.sum(1)
    axm.plot(pix, rows, color=PURPLE, lw=0.7)
    axm.set_ylim(rows[-1], 0)
    axm.set_xlabel("pixel mass")
    axm.axhline(tau, color=INK, lw=0.5, ls="--")
    axm.set_yticks([])
    return im


# ---- figures ------------------------------------------------------------------------------------------------------

def fig_main(R, res, fd, ex):
    fig = plt.figure(figsize=(7.0, 2.5))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.55, 0.32, 1.25, 1.25, 1.35], wspace=0.55, left=0.06, right=0.99,
                          bottom=0.17, top=0.86)
    ax_h, ax_m = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    im = panel_heatmap(ax_h, ax_m, ex)
    cb = fig.colorbar(im, ax=[ax_h], fraction=0.05, pad=0.02, location="top")
    cb.ax.tick_params(labelsize=5)
    ax_b, ax_k = fig.add_subplot(gs[2]), fig.add_subplot(gs[3])
    panel_tau_locked(ax_b, ax_k, R)
    ax_c = fig.add_subplot(gs[4])
    panel_probes(ax_c, R, res, fd)
    for ax, t in ((ax_h, "(a) where one response looks"), (ax_b, "(b) attention after the notes"),
                  (ax_k, "(c) does the video still matter?"), (ax_c, "(d) when can the video go?")):
        ax.set_title(t, fontsize=7.2, loc="left", fontweight="bold", pad=12 if ax is ax_h else 4)
    fig.savefig(OUT / "mech_main.pdf")
    plt.close(fig)


def fig_grounding(R, res, fd):
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 1.9))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.2, top=0.85, wspace=0.45)
    ax = axes[0]
    p4a = fd["p4a"][~np.isnan(fd["p4a"])]
    ax.hist(p4a, bins=30, color=PURPLE, alpha=0.8)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlabel("enrichment: cited window − other lines' windows")
    ax.set_ylabel("responses")
    ax.set_title("(a) attention on the cited time", fontsize=7.2, loc="left", fontweight="bold")
    ax = axes[1]
    km = res["P4"]["knockout_means"]
    ax.bar([0, 1], [km["cited"], km["random"]], color=[PURPLE, LIGHTGRAY], width=0.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["cited clips\nhidden", "random clips\nhidden"])
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylabel("Δ log p of the note's content tokens")
    ax.set_title("(b) knock-out", fontsize=7.2, loc="left", fontweight="bold")
    fig.savefig(OUT / "mech_grounding.pdf")
    plt.close(fig)


def fig_layers(R):
    """Per full-attention layer: pixel mass during the notes vs the 482 rows after the (neutral) reply."""
    notes, after = [], []
    for r in R:
        nt, x = r["notes"], r["notes"]["notesvis"]
        G = nt["n_pairs"]
        s0, s1 = x["segs"]["r_notes"]
        nl = x["attn"]["clip_layer"][s0:s1].float().numpy().sum(-1).mean(0)  # [16]
        tau, rl, T2 = x["tau"], x["neutral"]["reply_len"], x["neutral"]["T"]
        rows = np.arange(tau + rl, min(tau + rl + A.WIN, T2)) - x["attn_neutral"]["row0"]
        if len(rows):
            al = x["attn_neutral"]["clip_layer"][rows].float().numpy().sum(-1).mean(0)
            notes.append(nl)
            after.append(al)
    notes, after = np.array(notes), np.array(after)
    fig, ax = plt.subplots(figsize=(3.3, 1.8))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.22, top=0.9)
    L = np.arange(notes.shape[1])
    ax.plot(L, notes.mean(0), color=PURPLE, marker="o", ms=2.5, lw=1, label="while writing the notes")
    ax.plot(L, after.mean(0), color=PURPLE, ls="--", marker="o", ms=2.5, mfc="white", lw=1, label="after the notes")
    ax.set_xticks(L)
    ax.set_xticklabels([str(4 * i + 3) for i in L], fontsize=5.5)
    ax.set_xlabel("full-attention layer")
    ax.set_ylabel("pixel attention mass")
    ax.legend(frameon=False, fontsize=5.8)
    fig.savefig(OUT / "mech_layers.pdf")
    plt.close(fig)


def fig_steps(R):
    """Full-video thinking: attention mass on pixels, the question and the model's own text over decoding steps."""
    fig, ax = plt.subplots(figsize=(3.3, 1.8))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.22, top=0.9)
    xs, pix, tail, resp = [], [], [], []
    for r in R:
        v = r["vanilla"]
        b = v["attn"]["bins_mean"].float().numpy()
        G = len(b[0]) - len(I.BIN_NAMES)
        rows = np.arange(len(b))
        xs.append(rows)
        pix.append(b[:, :G].sum(1))
        tail.append(b[:, G + I.BIN_NAMES.index("tail")])
        resp.append(b[:, G + I.BIN_NAMES.index("r_think"):].sum(1))
    for ys, c, lab in ((pix, ORANGE, "video pixels"), (tail, GRAY, "question and instructions"),
                       (resp, PURPLE, "own reasoning")):
        mid, m, lo, hi = binned(xs, ys, 0, 2048, step=32)
        ax.fill_between(mid, lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(mid, m, color=c, lw=1.1, label=lab)
    ax.set_xlabel("decoding step (full-video thinking)")
    ax.set_ylabel("attention mass")
    ax.legend(frameon=False, fontsize=5.8)
    fig.savefig(OUT / "mech_steps.pdf")
    plt.close(fig)


def fig_tokens(r, tok, max_tokens=None):
    """Example LookAway response: per-token KL(video visible || hidden from the start), notes and reasoning."""
    x = r["notes"]["lookaway"]
    kl = np.asarray(x["tok_VB"])[:, 2].copy()  # kl[j] is the KL of token j + 1
    for name in ("r_call", "r_tool"):  # forced tokens are not the model's choices
        a, b = x["segs"][name]
        kl[max(a - 1, 0):b - 1] = 0
    T = len(kl) if max_tokens is None else min(len(kl), max_tokens)
    fig, ax = plt.subplots(figsize=(7.0, 1.4))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.25, top=0.88)
    t = np.arange(1, T + 1)
    s0, s1 = x["segs"]["r_notes"]
    ax.axvspan(s0, s1, color=LIGHTPURPLE, alpha=0.35, lw=0, label="notes")
    a, b = x["segs"]["r_tool"]
    ax.axvspan(a, b, color=LIGHTGRAY, alpha=0.6, lw=0, label="call close + forced tool response")
    ax.bar(t, kl[:T], width=1.0, color=INK2)
    ax.axvline(x["tau"], color=INK, lw=0.6, ls="--")
    ax.set_xlim(0, T)
    ax.set_xlabel("response token")
    ax.set_ylabel("KL, nats")
    rec = I.records(r["bench"], "lookaway", 0)[r["qid"]]
    out = rec["output_ids"]
    top = np.argsort(kl[:T])[::-1][:8]
    for j in top:
        ax.annotate(repr(tok.decode([out[j + 1]]))[1:-1][:10], (j + 1, kl[j]), fontsize=4.8, color=PURPLE, ha="center",
                    va="bottom", rotation=0, xytext=(0, 1), textcoords="offset points")
    ax.legend(frameon=False, fontsize=5.8, loc="upper right")
    fig.savefig(OUT / "mech_tokens.pdf")
    plt.close(fig)


def fig_patches(path, n_lines=4):
    """Frames at the times the example's notes cite, overlaid with the attention of the note's content tokens over
    that frame pair's patches (heads and full-attention layers averaged); the frame pair is the most attended one
    inside the cited window."""
    import textwrap

    from lookaway.video import frames as Fr

    d = torch.load(path, weights_only=False)
    bins, row, col, (gh, gw) = d["bins"], d["row"], d["col"], d["grid"]
    G = len(d["pair_time"])
    att = d["dumped"].float().numpy() / (24 * 16)
    frames, _ = Fr.load(I.CFG, d["bench"], I.items(d["bench"])[d["qid"]].video)
    lines = [ln for ln in d["lines"] if ln.get("seconds") and ln["tok"][1] - ln["content"] >= 3][:n_lines]
    fig, axes = plt.subplots(1, len(lines), figsize=(1.75 * len(lines), 1.75))
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.30, top=0.97, wspace=0.05)
    pt = np.asarray(d["pair_time"])
    for ax, ln in zip(axes, lines):
        rows = np.arange(ln["content"], ln["tok"][1])
        a = att[rows].mean(0)
        lo, hi = ln["seconds"]
        win = np.flatnonzero((pt >= lo - 4) & (pt <= hi + 4))
        per_pair = np.array([a[bins == g].sum() for g in win])
        g = int(win[np.argmax(per_pair)])
        sel = bins == g
        heat = np.zeros((gh, gw))
        heat[row[sel], col[sel]] = a[sel]
        img = np.asarray(frames[2 * g])
        ax.imshow(img)
        H, W = img.shape[:2]
        ax.imshow(heat / heat.max(), extent=[0, W, H, 0], cmap="magma", alpha=0.55, interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"cited {int(lo) // 60:02d}:{int(lo) % 60:02d}, frame at {pt[g]:.0f}s", fontsize=5.6, pad=2)
        ax.text(0.0, -0.04, "\n".join(textwrap.wrap(ln["text"], 42)[:4]), transform=ax.transAxes, fontsize=4.6,
                va="top", ha="left", color=INK2)
    fig.savefig(OUT / "mech_patches.pdf", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "outputs" / "mech" / "run"))
    ap.add_argument("--mech", default=str(ROOT / "outputs" / "mech"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    R = A.load(args.run)
    res = json.loads((Path(args.mech) / "results.json").read_text())
    fd = torch.load(Path(args.mech) / "figdata.pt", weights_only=False)
    by = {(r["bench"], r["qid"]): r for r in R}
    R = [by[(x["bench"], x["qid"])] for x in fd["records"]]  # the analysed questions, in figdata's order
    ex = by[(res["example"]["bench"], res["example"]["qid"])]
    fig_main(R, res, fd, ex)
    fig_grounding(R, res, fd)
    fig_layers(R)
    fig_steps(R)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ROOT / "models" / "Qwen3.6-27B")
    fig_tokens(ex, tok)
    exf = Path(args.mech) / f"example_{ex['bench']}__{ex['qid'].replace('/', '__')}_lookaway.pt"
    if exf.exists():
        fig_patches(exf)
    print("figures in", OUT)


if __name__ == "__main__":
    main()

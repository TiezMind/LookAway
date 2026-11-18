"""Saved zero-shot responses as teacher-forcing inputs for the mechanism analyses.

A response is re-scored, never re-generated: its prompt is re-rendered with the harness code that served it
(lookaway.video.harness.render; checked against the record's prompt length), its token ids are the record's output_ids, and
tau is the policy's own hidden_at. This module adds what the analyses need on top of the served ids:

  prompt bins   every prompt position gets a bin: one bin per frame pair for the video's pixel tokens (<|video_pad|>),
                then BOS, the rest of the head, the clip and timestamp text inside the clip spans, the vision markers,
                and the tail (question and instructions);
  response bins the forced call opening, the notes, the call close plus the forced tool response, and the model's own
                reasoning (all of a vanilla response); probe suffixes get their own bin;
  note lines    each line of the notes with its token span, the timestamp(s) it starts with (mm:ss or a range), the
                clips that cover them and the first token after the "mm:ss:" prefix.
"""
import functools
import re
from dataclasses import dataclass, field

import numpy as np

from lookaway.policy_api import load_policy
from lookaway.video import bench as B
from lookaway.video import frames as F
from lookaway.video import harness as VH
from lookaway.video import prompt as VP

GEN_MODEL = "Qwen3.6-27B"  # the model tag of the saved runs
SPLIT = "gate"
CFG = F.FrameConfig.parse("f768-fps2-px230400")
ARMS = {
    "vanilla": "policies/video_vanilla_think.py",
    "lookaway": "policies/video_notes_tool_think.py",
    "notesvis": "policies/video_notes_visible_think.py",
    "blind": "policies/video_notes_tool_think.py#blind=1",
}
# The probe forces the answer block and reads the next token: the model writes "<", "answer", ">X" (">X" is one token).
SUFFIX_TEXT = "\n</think>\n\n<answer"
NEUTRAL_REPLY = "Notes received."
BIN_NAMES = ("bos", "head", "cliptext", "vmark", "tail", "r_call", "r_notes", "r_tool", "r_think", "r_probe")
META_KEYS = ("fps", "frames_indices", "total_num_frames", "duration", "width", "height", "video_backend")


def bin_of(name, n_pairs):
    return n_pairs + BIN_NAMES.index(name)


@functools.cache
def varm(key):
    a = VH.parse_varm(ARMS[key])
    return a


@functools.cache
def records(bench, key, seed):
    d = VH.run_dir(GEN_MODEL, bench, SPLIT, CFG.tag, varm(key).id, seed)
    out = {r["id"]: r for r in VH.read_generations(d)}
    if not out:
        raise FileNotFoundError(f"no generations in {d}")
    return out


@functools.cache
def items(bench):
    return {it.id: it for it in B.split(bench, SPLIT)}


@functools.cache
def video(bench, video_id, with_frames=False):
    return VH.load_video(CFG, bench, video_id, with_frames=with_frames)


def render(tok, bench, qid, key):
    """(served ids, layout) of an item's prompt under arm `key`."""
    a, it = varm(key), items(bench)[qid]
    _, served, layout = VH.render(tok, "policy", a.policy.policy_file, a.policy.policy_sha, video(bench, it.video),
                                  it.mcq(), dict(a.policy.options) or None)
    return np.asarray(served, dtype=np.int64), layout


def prompt_bins(tok, v, served, layout):
    """Per prompt position: bin id (frame pair for pixel tokens, else a named bin), plus the pair geometry."""
    start, pad, end = VP.special_ids(tok)
    P = len(served)
    gh, gw = v.meta["height"] // 32, v.meta["width"] // 32
    n_pairs = v.num_frames // 2
    bins = np.full(P, bin_of("head", n_pairs), dtype=np.int32)
    row = np.full(P, -1, dtype=np.int16)
    col = np.full(P, -1, dtype=np.int16)
    bins[0] = bin_of("bos", n_pairs)
    sp = layout["spans"]
    bins[sp["tail"][0]:sp["tail"][1]] = bin_of("tail", n_pairs)
    clip_of_pair = np.zeros(n_pairs, dtype=np.int32)
    for k, (a, b) in enumerate(layout["info"]["clips"], 1):
        s, e = sp[f"clip:{k}"]
        seg = served[s:e]
        bins[s:e] = bin_of("cliptext", n_pairs)
        bins[s:e][(seg == start) | (seg == end)] = bin_of("vmark", n_pairs)
        pos = s + np.flatnonzero(seg == pad)
        per = gh * gw
        if len(pos) != (b - a) // 2 * per:
            raise ValueError(f"clip {k}: {len(pos)} pads for {(b - a) // 2} pairs of {per}")
        j = np.arange(len(pos))
        bins[pos] = a // 2 + j // per
        row[pos], col[pos] = (j % per) // gw, (j % per) % gw
        clip_of_pair[a // 2:b // 2] = k
    return {"bins": bins, "row": row, "col": col, "grid": (gh, gw), "n_pairs": n_pairs,
            "pair_time": np.asarray(v.pair_times()), "clip_of_pair": clip_of_pair,
            "clip_windows": [tuple(w) for w in layout["info"]["clip_windows"]]}


def hidden_spans(layout):
    """Prompt spans the engine keeps after a withdrawal (head and tail), as policies/video_withdraw_think.py."""
    return [tuple(layout["spans"]["head"]), tuple(layout["spans"]["tail"])]


_TS = re.compile(rb"^(?:[\s\-\*]|\xe2\x80\xa2)*((?:\d+:)?\d{1,2}:\d{2})(?:\s*(?:-|\xe2\x80\x93|to)\s*((?:\d+:)?\d{1,2}:\d{2}))?\s*[,:]?")


def _seconds(clock):
    s = 0
    for part in clock.split(b":"):
        s = 60 * s + int(part)
    return s


def clips_covering(a, b, windows):
    if b < a:
        a, b = b, a
    return [k for k, (s, e) in enumerate(windows, 1) if (s < b and a < e) or (a == b and s <= a < e)] or (
        [len(windows)] if a >= windows[-1][1] else [])


def note_lines(out_ids, token_bytes, s0, s1, windows):
    """Lines of the notes in response tokens [s0, s1): token span, cited seconds, cited clips, content start."""
    offs, buf = [], b""
    for t in out_ids[s0:s1]:
        offs.append(len(buf))
        buf += token_bytes[t]
    offs.append(len(buf))
    offs = np.asarray(offs)
    lines, pos = [], 0
    for raw in buf.split(b"\n"):
        a, b = pos, pos + len(raw)
        pos = b + 1
        if not raw.strip():
            continue
        t0 = int(np.searchsorted(offs, a, side="right") - 1)
        t1 = int(np.searchsorted(offs, b, side="left"))
        m = _TS.match(raw)
        entry = {"tok": (s0 + t0, s0 + t1), "text": raw.decode("utf-8", "replace")}
        if m:
            x = _seconds(m.group(1))
            y = _seconds(m.group(2)) if m.group(2) else x
            entry.update(seconds=(x, y), clips=clips_covering(x, y, windows),
                         content=s0 + int(np.searchsorted(offs, a + m.end(), side="left")))
        lines.append(entry)
    return lines


@dataclass
class Item:
    bench: str
    qid: str
    key: str  # arm
    rec: dict
    served: np.ndarray
    layout: dict
    out: list
    tau: int | None
    segs: dict  # name -> (start, end) in response token indices
    lines: list = field(default_factory=list)
    answer: int = 0  # index of the correct option
    n_options: int = 0

    @property
    def P(self):
        return len(self.served)

    @property
    def T(self):
        return len(self.out)


def build(tok, token_bytes, bench, qid, key, rec, served=None, layout=None):
    """An Item for a saved record; `served, layout` may be passed when the prompt is shared with another arm."""
    if served is None:
        served, layout = render(tok, bench, qid, key)
    if len(served) != rec["prompt_tokens"]:
        raise ValueError(f"{bench}/{qid}/{key}: re-rendered prompt {len(served)} != served {rec['prompt_tokens']}")
    it = items(bench)[qid]
    out = list(map(int, rec["output_ids"]))
    T = len(out)
    tau = (rec.get("policy_stats") or {}).get("hidden_at")
    segs = {}
    lines = []
    if key == "vanilla":
        segs["r_think"] = (0, T)
    else:
        info = layout["info"]
        S = len(info["start_ids"])
        if out[:S] != list(info["start_ids"]):
            raise ValueError(f"{bench}/{qid}/{key}: forced call opening differs")
        if tau is None:
            segs["r_call"], segs["r_notes"] = (0, S), (S, T)
        else:
            resp = list(info["responses"]["put_away_video"])
            if out[tau:tau + len(resp)] != resp:
                raise ValueError(f"{bench}/{qid}/{key}: forced tool response not at tau")
            text = b""
            end = tau
            for j in range(S, tau):  # the notes end where "</parameter>" starts
                if b"</parameter>" in text + token_bytes[out[j]]:
                    end = j
                    break
                text += token_bytes[out[j]]
            segs["r_call"], segs["r_notes"] = (0, S), (S, end)
            segs["r_tool"], segs["r_think"] = (end, tau + len(resp)), (tau + len(resp), T)
            lines = note_lines(out, token_bytes, S, end, [tuple(w) for w in info["clip_windows"]])
    return Item(bench, qid, key, rec, served, layout, out, tau, segs, lines, B.LETTERS.index(it.answer),
                len(it.options))


def response_bins(item, n_pairs, T=None):
    T = item.T if T is None else T
    b = np.full(T, bin_of("r_think", n_pairs), dtype=np.int32)
    for name, (s, e) in item.segs.items():
        b[s:min(e, T)] = bin_of(name, n_pairs)
    return b


# ---- model inputs ---------------------------------------------------------------------------------------------

def processor_kwargs(processor):
    """The engine's video processor settings (lookaway.video.harness.engine_kwargs), as lookaway.train.video_items.processor_kwargs."""
    kw = dict(VH.engine_kwargs(CFG)["mm_processor_kwargs"])
    if "cap_pixels_per_frame" not in processor.video_processor.valid_kwargs.__annotations__:
        kw.pop("cap_pixels_per_frame")
    return {**kw, "do_sample_frames": False}


def vision_inputs(processor, bench, video_id, clips):
    """{"pixel_values_videos", "video_grid_thw"} of a prompt's clips from the frames vLLM was served."""
    frames_and_meta, _ = VP.mm_items(video(bench, video_id, with_frames=True), clips)
    out = processor.video_processor(videos=[f for f, _ in frames_and_meta],
                                    video_metadata=[{k: m[k] for k in META_KEYS} for _, m in frames_and_meta],
                                    return_tensors="pt", **processor_kwargs(processor))
    return {"pixel_values_videos": out["pixel_values_videos"], "video_grid_thw": out["video_grid_thw"]}


def rope_positions(model_cls, config, served_ids, video_grid_thw, video_token_id):
    """M-RoPE positions [3, P] of the served prompt and the text-position delta of what follows it."""
    import torch

    ids = torch.as_tensor(np.asarray(served_ids), dtype=torch.long).unsqueeze(0)
    mtt = (ids == video_token_id).int() * 2
    model = model_cls.__new__(model_cls)
    model.config = config
    pos, delta = model_cls.get_rope_index(model, ids, mtt, None, video_grid_thw, None)
    return pos[:, 0], int(delta.reshape(-1)[0])


def notes_policy():
    a = varm("lookaway")
    return load_policy(a.policy.policy_file, a.policy.policy_sha, dict(a.policy.options) or None)

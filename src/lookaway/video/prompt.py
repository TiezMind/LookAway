"""Video prompts: clip items, their exact token expansion, layouts, answers and grounding.

A prompt is text holding one VIDEO_ITEM placeholder per clip. A clip is a run of an even number of
consecutive sampled frames, sent to vLLM as its own video item with the frames' absolute indices,
so the timestamps the model reads inside a clip are the frames' times in the full video. vLLM
(Qwen3-VL processor, transformers >= 5.10) replaces the bare video token of each placeholder by,
per frame pair, the tokens of "<t seconds>", a vision-start token, (H/32)(W/32) video tokens and a
vision-end token, keeping the placeholder's own start/end markers. expand() mirrors that offline
so layout spans index the served prompt; the harness checks the served prompt token ids against
the expansion on every request.

Policy contract (policies/video_*.py), as in lookaway.policy_api but over a video:
  render(tokenizer, video, question) -> VRendered
  new_state_machine(layout), visible_prompt_spans(state, layout)   (unchanged)
render_checked() enforces lossless delivery (the clips partition the sampled frames, in order),
the question followed by the answer spec after the last clip, and piecewise tokenization at every
span and placeholder boundary equal to whole-prompt tokenization. A render whose info sets text_only
(the E2 control, policies/video_textonly_notes_think.py) holds no clip at all and is exempt from the
delivery check; the other checks apply.
"""
import re
from dataclasses import dataclass, field

VIDEO_ITEM = "<|vision_start|><|video_pad|><|vision_end|>"
SYSTEM_PROMPT = "You are a helpful assistant."
ANSWER_SPEC = ("**Answer**\nEnd your response with the letter of the correct option wrapped in "
               "`<answer>...</answer>`, e.g., `<answer>B</answer>`.")
DIRECT_INSTRUCTION = "Answer with the option's letter from the given choices directly."
COT_INSTRUCTION = ("**Instructions**\nAnswer the question above based on the video. Reason through the "
                   "relevant parts of the video step by step.\n\n")
CLIP_SECONDS = 60
CLIP_PAIRS = 8  # the paper's delivery: clips of 8 frame pairs (16 frames), one cost whatever the video length
LETTERS = "ABCDEFGHIJKLMN"


@dataclass
class Video:
    uid: str  # "<frame config tag>/<bench>/<video id>": names the clips in vLLM's multimodal caches
    meta: dict  # frames.extract's metadata
    frames: object = None  # [k, H, W, 3] uint8 array-like; only needed to serve requests
    prune: tuple = None  # (method, rate) when the engine prunes video tokens (frames.parse_input)

    @property
    def num_frames(self):
        return len(self.meta["frames_indices"])

    @property
    def duration(self):
        return self.meta["duration"]

    @property
    def tokens_per_pair(self):
        return (self.meta["height"] // 32) * (self.meta["width"] // 32)

    def pair_times(self, f0=0, f1=None):
        """Timestamps of the frame pairs in [f0, f1), computed as vLLM does (mean of the pair's times)."""
        fps = self.meta["fps"]
        ts = [i / fps for i in self.meta["frames_indices"][f0:f1]]
        return [(ts[i] + ts[i + 1]) / 2 for i in range(0, len(ts), 2)]


@dataclass
class VRendered:
    text: str
    clips: list  # [(f0, f1)]: the sampled-frame range of each VIDEO_ITEM, in order
    spans: dict  # name -> (char start, char end), half-open
    info: dict = field(default_factory=dict)


def clock(seconds):
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def clips_by_seconds(video, seconds):
    """Frame-pair runs of the fixed windows [c*seconds, (c+1)*seconds) holding their pair times."""
    out = []
    for g, t in enumerate(video.pair_times()):
        c = int(t // seconds)
        if out and out[-1][2] == c:
            out[-1][1] = 2 * g + 2
        else:
            out.append([2 * g, 2 * g + 2, c])
    return [(a, b) for a, b, _ in out], [(c * seconds, min((c + 1) * seconds, video.duration)) for _, _, c in out]


def clips_by_pairs(video, pairs):
    """Runs of `pairs` consecutive frame pairs (the last one shorter), so every clip costs the same number of
    tokens whatever the video's length; a clip's window runs from its first frame to the next clip's first frame."""
    fps, idx = video.meta["fps"], video.meta["frames_indices"]
    clips = [(a, min(a + 2 * pairs, video.num_frames)) for a in range(0, video.num_frames, 2 * pairs)]
    starts = [idx[a] / fps for a, _ in clips]
    return clips, [(s, e) for s, e in zip(starts, starts[1:] + [video.duration])]


def deliver_clips(video, seconds=CLIP_SECONDS, pairs=None):
    """The clip section: "Clip k (mm:ss-mm:ss):" then the clip's video item, per clip. Each piece
    ends with a blank line, so a span boundary never splits a whitespace run the tokenizer merges.
    Clips are fixed windows of `seconds`, or runs of `pairs` frame pairs when given.
    Returns (text, clips, [(char start, char end)] per clip, clip windows in seconds)."""
    clips, windows = clips_by_pairs(video, pairs) if pairs else clips_by_seconds(video, seconds)
    parts, bounds, pos = [], [], 0
    for k, (a, b) in enumerate(windows, 1):
        piece = f"Clip {k} ({clock(a)}-{clock(b)}):\n{VIDEO_ITEM}\n\n"
        bounds.append((pos, pos + len(piece)))
        parts.append(piece)
        pos += len(piece)
    return "".join(parts), clips, bounds, windows


def chat(tokenizer, user, enable_thinking=False):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=enable_thinking)


# The harness's fixed renderers. native-*: the whole video as one item, as model cards evaluate;
# clips-cot: the clip delivery DA uses, with a plain step-by-step instruction.
def render_native(tokenizer, video, question, direct):
    tail = f"{question}\n{DIRECT_INSTRUCTION}" if direct else f"**Question**\n{question}\n\n{COT_INSTRUCTION}{ANSWER_SPEC}"
    text = chat(tokenizer, f"{VIDEO_ITEM}\n{tail}")
    t = text.rindex(tail)
    return VRendered(text, [(0, video.num_frames)], {"tail": (t, len(text))}, {"num_clips": 1})


CLIPS_HEAD = "The video is delivered below as {num_clips} clips in time order; each clip starts with its label and time range.\n\n"
COT_SENTENCE = "Reason through the relevant parts of the video step by step."


def clips_tail(question):
    return f"**Question**\n{question}\n\n{COT_INSTRUCTION}{ANSWER_SPEC}"


def render_clips_cot(tokenizer, video, question, seconds=CLIP_SECONDS, pairs=None, enable_thinking=False):
    body, clips, bounds, windows = deliver_clips(video, seconds, pairs)
    head = CLIPS_HEAD.format(num_clips=len(clips))
    tail = clips_tail(question)
    text = chat(tokenizer, head + body + tail, enable_thinking)
    at = text.index(head) + len(head)
    spans = {f"clip:{k}": (at + s, at + e) for k, (s, e) in enumerate(bounds, 1)}
    spans["head"] = (0, at)
    spans["tail"] = (at + len(body), len(text))
    return VRendered(text, clips, spans, {"num_clips": len(clips), "clip_windows": windows})


def _encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def special_ids(tokenizer):
    ids = tokenizer.convert_tokens_to_ids(["<|vision_start|>", "<|video_pad|>", "<|vision_end|>"])
    if any(i is None or i == tokenizer.unk_token_id for i in ids):
        raise ValueError("the tokenizer lacks Qwen-VL vision tokens")
    return ids


def retained_tokens(prune, tokens_per_pair, pairs):
    """Video tokens vLLM keeps of a pruned item, by its own count function (float rounding included)."""
    method, q = prune
    if method == "vidcom2":
        from vllm.multimodal.video_prune.vidcom2 import compute_retained_tokens_count as count
    else:
        from vllm.multimodal.video_prune.evs import compute_retained_tokens_count as count
    return count(tokens_per_frame=tokens_per_pair, num_frames=pairs, q=q)


def item_token_ids(tokenizer, video, clip):
    """The tokens vLLM expands one clip's bare video token into (Qwen3VLMultiModalProcessor.get_video_repl). With
    pruning, every retained token of the item sits in its first pair and later pairs keep only their timestamp and
    start/end markers; which tokens are kept is decided after encoding and lives in the embeddings."""
    start, pad, end = special_ids(tokenizer)
    times = video.pair_times(*clip)
    pads = [video.tokens_per_pair] * len(times)
    if video.prune:
        pads = [retained_tokens(video.prune, video.tokens_per_pair, len(times))] + [0] * (len(times) - 1)
    out = []
    for t, n in zip(times, pads):
        out += tokenizer.encode(f"<{t:.1f} seconds>", add_special_tokens=False)
        out += [start] + [pad] * n + [end]
    return out


def render_checked(r, tokenizer, video, question, answer_spec=ANSWER_SPEC):
    """(submitted token ids, served token ids, layout) of a rendered prompt, after the checks in
    the module docstring. Submitted ids hold one bare video token per clip; served ids are their
    expansion; layout spans index the served ids."""
    text_only = bool(r.info.get("text_only"))
    if text_only and r.clips:
        raise ValueError("a text-only render holds no clips")
    pos = 0
    for a, b in r.clips:
        if a != pos or b <= a or (b - a) % 2:
            raise ValueError(f"clips must partition the sampled frames in order, as frame pairs: {r.clips}")
        pos = b
    if not text_only and pos != video.num_frames:
        raise ValueError(f"clips cover {pos} of {video.num_frames} frames")
    if r.text.count(VIDEO_ITEM) != len(r.clips) or r.text.count("<|video_pad|>") != len(r.clips):
        raise ValueError("the prompt must hold exactly one video placeholder per clip")
    last = r.text.rindex(VIDEO_ITEM) + len(VIDEO_ITEM) if r.clips else 0
    q = r.text.find(question, last)
    if q < 0 or (answer_spec and r.text.find(answer_spec, q + len(question)) < 0):
        raise ValueError("the question followed by the answer spec must appear verbatim after the last clip")
    items = [m.start() for m in re.finditer(re.escape(VIDEO_ITEM), r.text)]
    bounds = sorted({0, len(r.text), *(x for span in r.spans.values() for x in span),
                     *items, *(i + len(VIDEO_ITEM) for i in items)})
    if bounds[0] < 0 or bounds[-1] > len(r.text):
        raise ValueError("span out of the prompt text")
    ids, at = [], {}
    for a, b in zip(bounds, bounds[1:]):
        at[a] = len(ids)
        ids += _encode(tokenizer, r.text[a:b])
    at[len(r.text)] = len(ids)
    if ids != _encode(tokenizer, r.text):
        raise ValueError("piecewise tokenization at the span boundaries differs from whole-prompt tokenization")
    pad = special_ids(tokenizer)[1]
    served, where, j = [], [], 0
    for t in ids:
        where.append(len(served))
        if t == pad:
            served += item_token_ids(tokenizer, video, r.clips[j])
            j += 1
        else:
            served.append(t)
    where.append(len(served))
    spans = {n: [where[at[s]], where[at[e]]] for n, (s, e) in r.spans.items()}
    # For the prompt charge (lookaway.accounting): the clips are the document (free), and the question opens the tail.
    content = sorted(v for n, v in spans.items() if n.startswith("clip:"))
    layout = {"prompt_len": len(served), "spans": spans, "info": {**r.info, "clips": [list(c) for c in r.clips]},
              "content": content, "question_start": spans["tail"][0] if "tail" in spans else len(served) - 1}
    return ids, served, layout


def mm_items(video, clips):
    """vLLM multimodal data and cache ids of the clips: each clip is a pre-sampled video item."""
    m = video.meta
    items = [(video.frames[a:b], {"fps": m["fps"], "frames_indices": m["frames_indices"][a:b],
                                  "total_num_frames": m["total_num_frames"], "duration": m["duration"],
                                  "width": m["width"], "height": m["height"], "video_backend": "torchcodec",
                                  "do_sample_frames": False})
             for a, b in clips]
    return items, [f"{video.uid}/{a}-{b}" for a, b in clips]


_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
_LETTER = re.compile(r"\s*\(?([A-N])\)?(?:[.:)\s]|$)")


def choice(response, n_options, tagged=True):
    """The chosen letter: the last <answer> block's leading option letter; untagged responses (the
    direct arm) are read the same way from their start. None if no valid letter."""
    found = _ANSWER.findall(response)
    s = found[-1] if found else (None if tagged else response)
    if s is None:
        return None
    m = _LETTER.match(s)
    return m.group(1) if m and m.group(1) in LETTERS[:n_options] else None


def _union(windows):
    out = []
    for a, b in sorted(windows):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _length(windows):
    return sum(b - a for a, b in windows)


def _intersect(x, y):
    out, i, j = [], 0, 0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if a < b:
            out.append([a, b])
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return out


def grounding(selected, windows, evidence):
    """Overlap of the selected clips' windows with the annotated evidence windows (seconds).
    selected: 1-based clip numbers. None if the item has no evidence annotation."""
    if not evidence:
        return None
    sel = _union([windows[k - 1] for k in selected])
    ev = _union([(a, max(b, a + 1)) for a, b in evidence])  # point annotations count as one second
    inter = _length(_intersect(sel, ev))
    hit_clips = [k for k in range(1, len(windows) + 1) if _intersect([list(windows[k - 1])], ev)]
    return {"hit": any(k in hit_clips for k in selected), "selected_s": _length(sel),
            "evidence_s": _length(ev), "overlap_s": inter, "recall": inter / max(_length(ev), 1e-9),
            "precision": inter / _length(sel) if sel else 0.0, "evidence_clips": hit_clips,
            "num_selected": len(set(selected))}

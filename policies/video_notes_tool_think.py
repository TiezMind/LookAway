"""Closed-book thinking over a long video: notes, and optionally pinned evidence clips, then the video is put away.

The clip delivery of policies/video_vanilla_think.py (runs of lookaway.video.prompt.CLIP_PAIRS frame pairs, each "Clip k
(mm:ss-mm:ss):" followed by its own video item, then the question and the instructions as the tail), rendered with
thinking on and one tool in the model's native tool format, `put_away_video(notes[, clips])`. Completing that call hides the clips for the rest of
the response; the head (system turn and delivery line), the tail and everything generated (the notes in the call's
arguments included) stay visible. No tool runs: the controller forces the template's tool-response tokens with a
fixed confirmation (lookaway.think_tools), and the model keeps thinking and answers in the same response. There is no way
back to the hidden clips.

The protocol is the closed-book tool form of the text setting (notes_tool_think, options start=1, v=2): start=1 forces
the opening of the call as the first output tokens (Qwen: its open thinking closed empty, then the call up to the
notes value), so the notes come before any reasoning.

Options:
  keep=0  notes only: after the call only the head, the tail and the generated text are visible.
  keep=1  notes and pins: the call also names up to MAX_PINS clips (by number, number range or time range in the
          labels' clock format; "Clip k" and quoted or bracketed references are read the same) that stay visible
          after the call; the other clips are hidden.
  blind=1 no notes (the "nothing kept" corner of the 2x2): the forced start is the empty call itself, so the video is
          hidden from the first decode step; with keep=1 the forced start opens the clips argument instead, so the
          model names clips but writes no notes ("pins only").
  swap=random|siglip (evaluation controls, set by the harness in layout["info"]["swap"], never seen by the model):
          show as many random / SigLIP-top clips as the model pinned, from the call on.
"""
import random
import re
from dataclasses import dataclass

from lookaway.think_tools import CallScanner, ForcedResponses, call_args, continuation_info, response_text
from lookaway.transcript import template_family
from lookaway.video.prompt import CLIP_PAIRS, CLIPS_HEAD, COT_SENTENCE, SYSTEM_PROMPT, VRendered, clips_tail, deliver_clips

MAX_PINS = 4
TOOL_NAME = "put_away_video"
RESPONSE = "The video is now hidden{pinned}. Continue from your notes and the Question."
PINNED = "; the clips you kept stay visible"

TOOL_DESC = ("Put the video away once you have noted what you need from it. After this call the video is hidden from "
             "you{keep_desc}; the instructions, the Question, your notes and everything you have written stay visible.")
NOTES_DESC = ("The observations from the video needed to answer the Question, one per line: a timestamp (mm:ss), a "
              "colon and what is shown or said there (people, objects, actions, on-screen text, numbers, formulas).")
CLIPS_DESC = ("Up to {max_pins} clips to keep visible after the call, by number (\"3\", \"3,7\", \"4-5\") or by time "
              "range (\"12:00-13:30\"): the clips whose exact visual detail you may still need.")
KEEP_DESC = ", except the clips you name in `clips`"

# The closed-book instruction replaces the vanilla arm's step-by-step sentence (lookaway.video.prompt.COT_SENTENCE), so the
# two prompts differ only in the tool and this paragraph (as notes_tool_think.py replaces vanilla_semi's anchor).
INSTRUCTION = ("First watch the video and call the `put_away_video` tool once, passing as `notes` only the observations "
               "from the video that you need to answer the Question, one per line: a timestamp (mm:ss), a colon, and "
               "what is shown or said there (the people, objects, actions, on-screen text, numbers or formulas).{keep} "
               "The call puts the video away: after it, the video is hidden from you{except_kept}, so work out the "
               "answer using only your notes{and_kept} and the Question. Call the tool exactly once. After the call and "
               "your remaining thinking, reply with the `<answer>` block alone.")
KEEP_INSTRUCTION = (" Also pass as `clips` up to {max_pins} clips whose exact visual detail you may still need (a diagram, "
                    "a table, a frame to compare), by number or time range; they stay visible after the call.")


def tool(keep):
    props = {"notes": {"type": "string", "description": NOTES_DESC}}
    if keep:
        props["clips"] = {"type": "string", "description": CLIPS_DESC.format(max_pins=MAX_PINS)}
    return {"type": "function", "function": {
        "name": TOOL_NAME, "description": TOOL_DESC.format(keep_desc=KEEP_DESC if keep else ""),
        "parameters": {"type": "object", "properties": props, "required": ["notes"]}}}


GLOBAL, HIDDEN = "global", "hidden"
_ID = re.compile(r"\s*([0-9]+)\s*(?:-\s*([0-9]+)\s*)?")
_CLOCK = r"(?:[0-9]+:)?[0-9]{1,2}:[0-9]{2}"
_RANGE = re.compile(rf"\s*({_CLOCK})\s*(?:-\s*({_CLOCK})\s*)?")


@dataclass(frozen=True)
class State:
    mode: str = GLOBAL
    chunks: tuple = ()


def _seconds(clock):
    s = 0
    for part in clock.split(":"):
        s = 60 * s + int(part)
    return s


# Words and marks a model wraps around clip references: "Clip 8", "[3, 5]", "\"1:20-1:35\"", "3 and 5", "3 to 5".
_CLIP_WORD = re.compile(r"(?i)\bclips?\b\s*(?:#|no\.?)?\s*")
_MARKS = str.maketrans({**{c: " " for c in "\"'`[](){}"}, "\u2013": "-", "\u2014": "-"})
_JOIN = re.compile(r"(?i)\s+(and|to)\s+")


def _parts(value):
    v = _CLIP_WORD.sub("", (value or "").translate(_MARKS))
    v = _JOIN.sub(lambda m: "," if m.group(1).lower() == "and" else "-", v)
    return [p for p in re.split(r"[,;\n]", v) if p.strip()]


def _resolve(part, windows):
    """Clip numbers (1-based) one reference names: a clip number, a number range, or a time point or range in the
    labels' clock format; out-of-range numbers and unparseable references name nothing."""
    if m := _ID.fullmatch(part):
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        return [k for k in range(a, b + 1) if 1 <= k <= len(windows)]
    if m := _RANGE.fullmatch(part):
        a = _seconds(m.group(1))
        b = _seconds(m.group(2)) if m.group(2) else a
        return [k for k, (s, e) in enumerate(windows, 1) if (s < b and a < e) or (a == b and s <= a < e)]
    return []


def named_clips(value, windows):
    """Clip numbers named by `value` (references separated by commas, semicolons, newlines or "and"), in the order
    named, without repeats."""
    out = []
    for part in _parts(value):
        out += [k for k in _resolve(part, windows) if k not in out]
    return out


def clips_of(value, windows):
    return sorted(named_clips(value, windows))


class StateMachine:
    """Global until the first completed `put_away_video` call, then hidden; with keep=1 the clips named in that call
    (at most MAX_PINS, the first ones named) stay visible."""

    def __init__(self, family, windows, keep, swap=None, seed_key="", rank=None):
        self.state = State()
        self.scanner = CallScanner(family)
        self.family, self.windows, self.keep = family, windows, keep
        self.swap, self.seed_key, self.rank = swap, seed_key, rank
        self.tokens = 0
        self.calls, self.hidden_at, self.other_calls = 0, None, 0
        self.pinned, self.notes_chars = [], 0

    def feed(self, data):
        self.tokens += 1
        call = self.scanner.feed(data)
        if call is not None:
            if call[0] == TOOL_NAME:
                self.calls += 1
                if self.hidden_at is None:
                    self.hidden_at = self.tokens
                    args = call_args(self.family, call[1])
                    self.notes_chars = len(args.get("notes", ""))
                    if self.keep:
                        self.pinned = named_clips(args.get("clips", ""), self.windows)[:MAX_PINS]
                    self.state = State(HIDDEN, tuple(sorted(self._show(self.pinned))))
            else:
                self.other_calls += 1
        return self.state

    def _show(self, ids):
        if not ids or self.swap is None:
            return ids
        if self.swap == "random":
            return random.Random(f"{self.seed_key}/pins").sample(range(1, len(self.windows) + 1), len(ids))
        if self.swap == "siglip":
            return list(self.rank[: len(ids)])
        raise ValueError(f"unknown swap control {self.swap!r}")

    def stats(self):
        return {"calls": self.calls, "other_calls": self.other_calls, "hidden_at": self.hidden_at,
                "notes_chars": self.notes_chars, "focused": list(self.pinned), "shown": list(self.state.chunks)}


START = {"qwen": "</think>\n\n<tool_call>\n<function=" + TOOL_NAME + ">\n<parameter=notes>\n"}
BLIND_START = {"qwen": "</think>\n\n<tool_call>\n<function=" + TOOL_NAME + ">\n<parameter=notes>\n\n</parameter>\n"}
CALL_END = {"qwen": "</function>\n</tool_call>"}


class Policy:
    name = "video-notes-tool-think"
    thinking = True

    def __init__(self, keep=0, blind=0):
        if keep not in (0, 1) or blind not in (0, 1):
            raise ValueError(f"unknown option keep={keep} or blind={blind} (0 or 1)")
        self.keep, self.blind = keep, blind

    def with_options(self, keep=0, blind=0):
        return Policy(keep, blind)

    def instruction(self):
        return INSTRUCTION.format(keep=KEEP_INSTRUCTION.format(max_pins=MAX_PINS) if self.keep else "",
                                  except_kept=" except the clips you kept" if self.keep else "",
                                  and_kept=", the clips you kept" if self.keep else "")

    def user_text(self, head, body, question):
        tail = clips_tail(question)
        if COT_SENTENCE not in tail:
            raise ValueError("vanilla instruction anchor missing")
        tail = tail.replace(COT_SENTENCE, self.instruction())
        return head + body + tail

    def messages(self, user):
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    def render(self, tokenizer, video, question):
        family = template_family(tokenizer)
        if family not in START:
            raise ValueError(f"no forced start for template family {family}")
        body, clips, bounds, windows = deliver_clips(video, pairs=CLIP_PAIRS)
        head = CLIPS_HEAD.format(num_clips=len(clips))
        user = self.user_text(head, body, question)
        tools = [tool(self.keep)]
        text = tokenizer.apply_chat_template(self.messages(user), tools=tools, tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
        at = text.index(head + body) + len(head)
        spans = {f"clip:{k}": (at + s, at + e) for k, (s, e) in enumerate(bounds, 1)}
        spans["head"] = (0, at)
        spans["tail"] = (at + len(body), len(text))
        # The forced response does not depend on the item: render it after a placeholder prompt.
        args = {"notes": "N", **({"clips": "1"} if self.keep else {})}
        forced = response_text(tokenizer, self.messages("V"), tools, TOOL_NAME, args,
                               RESPONSE.format(pinned=PINNED if self.keep else ""))
        info = {"num_clips": len(clips), "clip_windows": windows, **continuation_info(tokenizer, {TOOL_NAME: forced})}
        if not self.blind:
            start = tokenizer(START[family], add_special_tokens=False)["input_ids"]
        elif self.keep:  # pins only: the notes are forced empty, the model names the clips
            start = tokenizer(BLIND_START[family] + "<parameter=clips>\n", add_special_tokens=False)["input_ids"]
        else:  # nothing kept: the whole empty call and its response are forced (a call inside forced tokens gets no
            # response from the controller), so the video is hidden from the first decoded token on
            start = tokenizer(BLIND_START[family] + CALL_END[family], add_special_tokens=False)["input_ids"]
            start += info["responses"][TOOL_NAME]
        info["start_ids"] = start
        return VRendered(text, clips, spans, info)

    def new_state_machine(self, layout):
        info = layout["info"]
        return StateMachine(info["family"], [tuple(w) for w in info["clip_windows"]], self.keep, info.get("swap"),
                            info.get("seed_key", ""), info.get("siglip_rank"))

    def new_controller(self, layout, token_bytes):
        return ForcedResponses(layout["info"], token_bytes)

    def visible_prompt_spans(self, state, layout):
        P, spans = layout["prompt_len"], layout["spans"]
        if state.mode == GLOBAL:
            return [(0, P)]
        return [tuple(spans["head"]), tuple(spans["tail"])] + [tuple(spans[f"clip:{k}"]) for k in state.chunks]


POLICY = Policy()

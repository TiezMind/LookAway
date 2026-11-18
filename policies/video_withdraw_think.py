"""Vanilla thinking with silent visual withdrawal: experiment E1 of the discovery paper.

The prompt is exactly policies/video_vanilla_think.py's (thinking on); the model is not told anything. After `at`
response tokens every clip is hidden from all later decode steps; the head (system, instructions), the tail (question,
answer specification) and everything generated stay visible, as after the closed-book call. Options:

  at=K     withdraw after K tokens (at=512: the fixed-step withdrawal of the Fewer-Eyes line of work).
  match=1  withdraw at this question's position from the zero-shot notes arm: the mean over seeds 0 and 1 of
           video_notes_tool_think's hidden_at on the gate (scripts/video/e1_positions.py), from the positions file
           pinned below by its sha256. The state machine switches after the same number of tokens after which the
           notes arm's call completed; no notes are written.

Steps 1..K read the whole prompt and steps K+1.. the visible part, as in the notes arm (step t reads the state after
t tokens).
"""
import hashlib
import json
from dataclasses import dataclass

from lookaway.llm import ROOT
from lookaway.video.prompt import CLIP_PAIRS, render_clips_cot

# The harness runs a content-addressed snapshot of this file (outputs/harness/policies/<sha>.py): locate the data from
# the repository root, not from __file__.
POSITIONS = ROOT / "policies" / "video_withdraw_positions.json"
POSITIONS_SHA256 = "6b11c547510c936b6f357edfc11ac9ad96879712d006775875f391d5da839f22"
_positions = None


def positions():
    global _positions
    if _positions is None:
        data = POSITIONS.read_bytes()
        if hashlib.sha256(data).hexdigest() != POSITIONS_SHA256:
            raise RuntimeError(f"{POSITIONS} is not the pinned positions file")
        _positions = json.loads(data)["positions"]
    return _positions


def position_key(video_uid, question):
    return hashlib.sha256(f"{video_uid}\n{question}".encode()).hexdigest()[:20]


@dataclass(frozen=True)
class State:
    mode: str = "global"
    chunks: tuple = ()


HIDDEN = State("hidden")


class StateMachine:
    def __init__(self, at):
        self.at, self.tokens, self.hidden_at, self.state = at, 0, None, State()

    def feed(self, data):
        self.tokens += 1
        if self.hidden_at is None and self.tokens >= self.at:
            self.hidden_at, self.state = self.tokens, HIDDEN
        return self.state

    def stats(self):
        return {"withdraw_at": self.at, "hidden_at": self.hidden_at}


class Policy:
    name = "video-withdraw-think"
    thinking = True

    def __init__(self, at=0, match=0):
        if match not in (0, 1) or (match == 1) == (at > 0) or at < 0:
            raise ValueError(f"exactly one of at=K (K > 0) or match=1, got at={at} match={match}")
        self.at, self.match = at, match

    def with_options(self, at=0, match=0):
        return Policy(at, match)

    def render(self, tokenizer, video, question):
        r = render_clips_cot(tokenizer, video, question, pairs=CLIP_PAIRS, enable_thinking=True)
        if self.match:
            key = position_key(video.uid, question)
            if key not in positions():
                raise KeyError(f"no E1 position for {video.uid} (outside the gate splits?)")
            r.info["withdraw_at"] = positions()[key]
        else:
            r.info["withdraw_at"] = self.at
        return r

    def new_state_machine(self, layout):
        return StateMachine(layout["info"]["withdraw_at"])

    def visible_prompt_spans(self, state, layout):
        if state.mode == "global":
            return [(0, layout["prompt_len"])]
        spans = layout["spans"]
        return [tuple(spans["head"]), tuple(spans["tail"])]


POLICY = Policy(at=512)

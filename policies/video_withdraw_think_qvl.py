"""Vanilla thinking with silent visual withdrawal at this model's own LookAway positions (Withdraw@tau) for the
second-model access table (Qwen3-VL-32B-Thinking): policies/video_withdraw_think.py#match=1 with a model-specific
positions file.

The prompt is exactly policies/video_vanilla_think.py's (thinking on); the model is told nothing. After `withdraw_at`
response tokens every clip is hidden from all later decode steps; the head (system, instructions), the tail (question,
answer specification) and everything generated stay visible, as after the closed-book call. The position of a gate
question is the mean over seeds 0 and 1 of this model's LookAway hidden_at (policies/video_notes_tool_think_qvl.py,
keep=0) on the gate, built by scripts/video/qvl_positions.py into the positions file pinned below by its sha256 (the
builder's --pin writes the pin; commit the pinned policy and positions together before running the arm).

Smoke tests only: while POSITIONS_SHA256 is None, the positions come from the file named by $DA_WITHDRAW_POSITIONS
(unpinned); a pinned policy refuses that variable. Option: match=1 (required; the only mode).

Steps 1..K read the whole prompt and steps K+1.. the visible part, as in the notes arm (step t reads the state after
t tokens).
"""
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from lookaway.llm import ROOT
from lookaway.video.prompt import CLIP_PAIRS, render_clips_cot

# The harness runs a content-addressed snapshot of this file (outputs/harness/policies/<sha>.py): locate the data from
# the repository root, not from __file__.
POSITIONS = ROOT / "policies" / "video_withdraw_positions_qvl.json"
POSITIONS_SHA256 = "d2b4efb74a54dcebc7b5a759e664fece828698de5ec36b5986334fb8aa7e493b"
UNPINNED_ENV = "DA_WITHDRAW_POSITIONS"
_positions = None


def positions():
    global _positions
    if _positions is None:
        unpinned = os.environ.get(UNPINNED_ENV)
        if POSITIONS_SHA256 is None:
            if not unpinned:
                raise RuntimeError(f"no pinned positions: run scripts/video/qvl_positions.py --pin (or set "
                                   f"{UNPINNED_ENV} to an unpinned positions file, smoke tests only)")
            data = Path(unpinned).read_bytes()
        else:
            if unpinned:
                raise RuntimeError(f"{UNPINNED_ENV} is set but the positions are pinned")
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
    name = "video-withdraw-think-qvl"
    thinking = True

    def __init__(self, match=1):
        if match != 1:
            raise ValueError(f"only match=1 (this model's LookAway positions), got match={match}")
        self.match = match

    def with_options(self, match=1):
        return Policy(match)

    def render(self, tokenizer, video, question):
        r = render_clips_cot(tokenizer, video, question, pairs=CLIP_PAIRS, enable_thinking=True)
        key = position_key(video.uid, question)
        if key not in positions():
            raise KeyError(f"no Withdraw@tau position for {video.uid} (outside the gate splits?)")
        r.info["withdraw_at"] = positions()[key]
        return r

    def new_state_machine(self, layout):
        return StateMachine(layout["info"]["withdraw_at"])

    def visible_prompt_spans(self, state, layout):
        if state.mode == "global":
            return [(0, layout["prompt_len"])]
        spans = layout["spans"]
        return [tuple(spans["head"]), tuple(spans["tail"])]


POLICY = Policy()

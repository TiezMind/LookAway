"""Vanilla thinking over the clip delivery of the gate experiment: every clip stays visible at
every step. With think=0 the same prompt is rendered with thinking off, the non-thinking reference of gate G1.

Delivery: runs of lookaway.video.prompt.CLIP_PAIRS frame pairs, each "Clip k (mm:ss-mm:ss):" followed by its own video item,
then the question, the step-by-step instruction and the answer specification (the tail), exactly as the closed-book
policy (policies/video_notes_tool_think.py) delivers them, so the arms differ only in the tool and its instructions.
"""
from dataclasses import dataclass

from lookaway.video.prompt import CLIP_PAIRS, render_clips_cot


@dataclass(frozen=True)
class State:
    mode: str = "global"
    chunks: tuple = ()


class StateMachine:
    state = State()

    def feed(self, data):
        return self.state

    def stats(self):
        return {}


class Policy:
    name = "video-vanilla-think"

    def __init__(self, think=1):
        if think not in (0, 1):
            raise ValueError(f"unknown option think={think} (0 or 1)")
        self.think = think

    @property
    def thinking(self):
        return bool(self.think)

    def with_options(self, think=1):
        return Policy(think)

    def render(self, tokenizer, video, question):
        return render_clips_cot(tokenizer, video, question, pairs=CLIP_PAIRS, enable_thinking=self.thinking)

    def new_state_machine(self, layout):
        return StateMachine()

    def visible_prompt_spans(self, state, layout):
        return [(0, layout["prompt_len"])]


POLICY = Policy()

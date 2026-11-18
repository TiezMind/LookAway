"""Vanilla thinking with a thinking budget: s1's budget forcing (arXiv 2501.19393) as a training-free length control
(descriptive).

The prompt is exactly policies/video_vanilla_think.py's (thinking on, every clip visible at every step). The policy
names the protocol t2-c<budget> (lookaway.rules): once `budget` tokens have been generated inside the thinking, the guard
forces only the thinking's close ("</think>\\n\\n"), as s1 appends its end-of-thinking delimiter; the model then writes
its answer as after a natural close, under t2's stop rule and guards. A response that closes its thinking earlier is
untouched.

  budget=N   thinking tokens before the forced exit (required, N > 0).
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
    name = "video-budget-think"
    thinking = True

    def __init__(self, budget=0):
        if budget < 0:
            raise ValueError(f"budget must be positive, got {budget}")
        self.budget = budget

    @property
    def protocol(self):
        if not self.budget:
            raise ValueError("video_budget_think needs budget=N")
        return f"t2-c{self.budget}"

    def with_options(self, budget=0):
        return Policy(budget)

    def render(self, tokenizer, video, question):
        return render_clips_cot(tokenizer, video, question, pairs=CLIP_PAIRS, enable_thinking=True)

    def new_state_machine(self, layout):
        return StateMachine()

    def visible_prompt_spans(self, state, layout):
        return [(0, layout["prompt_len"])]


POLICY = Policy()

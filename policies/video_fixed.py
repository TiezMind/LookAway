"""Fixed clip selection (harness-owned controls, not an editable policy): the clips-cot prompt, with
decode-time attention restricted from the first masked step to the head, a clip set the harness
chose before generation (layout["info"]["fixed_clips"]: oracle evidence clips, uniform or random
k clips, or a scorer's top k) and the tail. The model is not told about the restriction, so these
arms measure what attending to a given clip set costs or gains, against DA's declared clips.
"""
from dataclasses import dataclass

from lookaway.video.prompt import render_clips_cot


@dataclass(frozen=True)
class State:
    mode: str = "fixed"


class StateMachine:
    state = State()

    def feed(self, data):
        return self.state

    def stats(self):
        return {}


class Policy:
    name = "video-fixed"

    def render(self, tokenizer, video, question):
        return render_clips_cot(tokenizer, video, question)

    def new_state_machine(self, layout):
        return StateMachine()

    def visible_prompt_spans(self, state, layout):
        spans = layout["spans"]
        return [tuple(spans["head"]), tuple(spans["tail"])] + [tuple(spans[f"clip:{k}"]) for k in layout["info"]["fixed_clips"]]


POLICY = Policy()

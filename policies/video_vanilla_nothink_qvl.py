"""No thinking over the clip delivery for any Qwen template: the prompt of policies/video_vanilla_think.py#think=0 (the
non-thinking reference of the gate experiment), also for a thinking-only model whose template ignores enable_thinking=False.

Qwen3.5/3.6 templates honour enable_thinking=False: the generation prompt ends in an empty, closed thinking block
('<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'), and this policy renders exactly that prompt. Qwen3-VL-32B-Thinking's
template has no non-thinking mode: its generation prompt always opens the thinking ('<|im_start|>assistant\\n<think>\\n').
The closest faithful form is the one the hybrid templates use: the same empty block, closed in the prompt, so the
response starts after '<think>\\n\\n</think>\\n\\n' exactly as on Qwen3.6. Nothing is forced during decoding; the arm has no
controller or guard (as #think=0: answer parsed from the whole response, MAX_NEW_TOKENS).
"""
from dataclasses import dataclass

from lookaway.video.prompt import CLIP_PAIRS, render_clips_cot

OPEN = "<think>\n"
CLOSED = "<think>\n\n</think>\n\n"


class ThinkingClosed:
    """A tokenizer whose chat template renders with thinking off, closing an opened thinking block empty."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, *args, **kwargs):
        text = self.tokenizer.apply_chat_template(*args, **{**kwargs, "enable_thinking": False})
        if kwargs.get("add_generation_prompt"):
            if text.endswith(OPEN):
                text = text[: -len(OPEN)] + CLOSED
            if not text.endswith(CLOSED):
                raise ValueError("the generation prompt with thinking off does not end in an empty thinking block")
        return text

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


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
    name = "video-vanilla-nothink-qvl"
    thinking = False

    def render(self, tokenizer, video, question):
        return render_clips_cot(ThinkingClosed(tokenizer), video, question, pairs=CLIP_PAIRS, enable_thinking=False)

    def new_state_machine(self, layout):
        return StateMachine()

    def visible_prompt_spans(self, state, layout):
        return [(0, layout["prompt_len"])]


POLICY = Policy()

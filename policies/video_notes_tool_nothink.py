"""Closed-book over a long video without thinking: the thinking policy policies/video_notes_tool_think.py rendered with
the chat template's thinking off, for the non-thinking protocol g1 (as policies/notes_tool_nothink.py is to
notes_tool_think.py in the text paper). The tool `put_away_video(notes[, clips])`, its description, the instruction
paragraph, the fixed tool response, the options (keep, blind), the state machine and the visible spans are the
thinking policy's: this policy subclasses it, imported from its pinned file.

What thinking off changes around the call:
  - the forced start is the call's opening alone: Qwen's generation prompt with thinking off already ends in an empty,
    closed thinking block (the thinking policy's start first closes the open one);
  - the forced tool response is the template's text after the call with thinking off, which ends in the next assistant
    turn's empty, closed thinking block;
  - the instruction's last sentence asks for the answer block after the call; the step-by-step sentence of the
    non-thinking vanilla arm (policies/video_vanilla_think.py#think=0) is replaced by the closed-book paragraph, exactly
    as in the thinking pair, so the two non-thinking prompts differ only in the tool and that paragraph.
"""
import sys

from lookaway.llm import ROOT
from lookaway.policy_api import load_policy
from lookaway.think_tools import continuation_info, response_text
from lookaway.transcript import template_family

THINK_SHA = "a8977b911bfa7e513c5ae44d6687e6a23fb11bea23d0d02c536b1ad94e382a53"
think = sys.modules[type(load_policy(ROOT / "policies" / "video_notes_tool_think.py", sha=THINK_SHA)).__module__]
LAST = "After the call and your remaining thinking, reply with the `<answer>` block alone."
NOTHINK_LAST = "After the call, reply with the `<answer>` block."
START = {"qwen": f"<tool_call>\n<function={think.TOOL_NAME}>\n<parameter=notes>\n"}
BLIND_START = {"qwen": START["qwen"] + "\n</parameter>\n"}
if think.START["qwen"] != "</think>\n\n" + START["qwen"]:
    raise ValueError("video_notes_tool_think's Qwen start is no longer '</think>' plus the call's opening")


class ThinkingOff:
    """A tokenizer whose apply_chat_template always renders with thinking off."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **{**kwargs, "enable_thinking": False})

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


class Policy(think.Policy):
    name = "video-notes-tool-nothink"
    thinking = False

    def with_options(self, keep=0, blind=0):
        return Policy(keep, blind)

    def instruction(self):
        text = super().instruction()
        if text.count(LAST) != 1:
            raise ValueError("the thinking instruction's last sentence is missing")
        return text.replace(LAST, NOTHINK_LAST)

    def render(self, tokenizer, video, question):
        family = template_family(tokenizer)
        if family not in START:
            raise ValueError(f"no forced start for template family {family}")
        off = ThinkingOff(tokenizer)
        r = super().render(off, video, question)
        # The tool response with thinking off (the parent rendered it with thinking on).
        tools = [think.tool(self.keep)]
        args = {"notes": "N", **({"clips": "1"} if self.keep else {})}
        forced = response_text(off, self.messages("V"), tools, think.TOOL_NAME, args,
                               think.RESPONSE.format(pinned=think.PINNED if self.keep else ""))
        r.info.update(continuation_info(off, {think.TOOL_NAME: forced}))
        if not self.blind:
            start = tokenizer(START[family], add_special_tokens=False)["input_ids"]
        elif self.keep:
            start = tokenizer(BLIND_START[family] + "<parameter=clips>\n", add_special_tokens=False)["input_ids"]
        else:
            start = tokenizer(BLIND_START[family] + think.CALL_END[family], add_special_tokens=False)["input_ids"]
            start += r.info["responses"][think.TOOL_NAME]
        r.info["start_ids"] = start
        return r


POLICY = Policy()

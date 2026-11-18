"""Closed-book thinking over a long video for a second model: policies/video_notes_tool_think.py (pinned below by sha256)
with the forced start in the chat template's own tool-call form, so it also runs Qwen3-VL-32B-Thinking.

Everything but the forced start is the pinned policy's (this policy subclasses it): the clip delivery, the tool
`put_away_video(notes[, clips])` and its description, the instruction paragraph, the fixed tool response, the options
(keep, blind), the state machine and the visible spans. The forced start depends on the template family
(lookaway.transcript.template_family):

  qwen         (Qwen3.5/3.6, qwen3_coder XML calls): the pinned policy's own render, unchanged.
  qwen-hermes  (Qwen3-VL Thinking, hermes JSON calls): the open thinking closed empty, then the call as the template
               renders it, up to the notes value: '</think>\\n\\n<tool_call>\\n{"name": "put_away_video", "arguments":
               {"notes": "'. blind=1 forces the whole call with empty notes, '..."notes": ""}}\\n</tool_call>' (the
               template's rendering of put_away_video(notes="")), and its tool response; blind=1,keep=1 forces empty
               notes and opens the clips value ('"notes": "", "clips": "').

The forced tool response is the template's text after the call (lookaway.think_tools.response_text): for qwen-hermes the end
of the assistant turn, the response inside a user turn ('<|im_start|>user\\n<tool_response>\\n...\\n</tool_response>
<|im_end|>') and the next assistant turn, whose generation prompt reopens thinking ('<|im_start|>assistant\\n<think>\\n').
The call completes at '</tool_call>' and its JSON is read leniently (raw newlines in the notes are fine;
lookaway.think_tools.call_args). As in the pinned policy the empty thinking is closed right after the generation prompt's
'<think>\\n' (the template itself would render '<think>\\n\\n</think>'), so the two models' forced starts differ only in
the call's form.
"""
import sys

from lookaway.llm import ROOT
from lookaway.policy_api import load_policy
from lookaway.think_tools import continuation_info, response_text
from lookaway.transcript import template_family
from lookaway.video.prompt import CLIP_PAIRS, CLIPS_HEAD, VRendered, deliver_clips

THINK_SHA = "a8977b911bfa7e513c5ae44d6687e6a23fb11bea23d0d02c536b1ad94e382a53"
think = sys.modules[type(load_policy(ROOT / "policies" / "video_notes_tool_think.py", sha=THINK_SHA)).__module__]
TOOL_NAME = think.TOOL_NAME
OPEN_THINKING = "<|im_start|>assistant\n<think>\n"  # the end of a qwen-hermes generation prompt
CALL_OPEN = '<tool_call>\n{"name": "' + TOOL_NAME + '", "arguments": {"notes": "'
START = {"qwen-hermes": "</think>\n\n" + CALL_OPEN}
EMPTY_NOTES_END = {"qwen-hermes": '"}}\n</tool_call>'}  # after START: put_away_video(notes="")
CLIPS_OPEN = {"qwen-hermes": '", "clips": "'}  # after START: empty notes, then the clips value opens


def check_call_form(tokenizer, messages, tools, family):
    """The forced call must be the template's own rendering of put_away_video(notes="")."""
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": TOOL_NAME, "arguments": {"notes": ""}}}]}
    text = tokenizer.apply_chat_template(messages + [call], tools=tools, tokenize=False)
    want = START[family].removeprefix("</think>\n\n") + EMPTY_NOTES_END[family]
    if want not in text:
        raise ValueError(f"the template renders put_away_video(notes='') differently from the forced call {want!r}")


class Policy(think.Policy):
    name = "video-notes-tool-think-qvl"

    def with_options(self, keep=0, blind=0):
        return Policy(keep, blind)

    def render(self, tokenizer, video, question):
        family = template_family(tokenizer)
        if family == "qwen":
            return super().render(tokenizer, video, question)
        if family not in START:
            raise ValueError(f"no forced start for template family {family}")
        body, clips, bounds, windows = deliver_clips(video, pairs=CLIP_PAIRS)
        head = CLIPS_HEAD.format(num_clips=len(clips))
        user = self.user_text(head, body, question)
        tools = [think.tool(self.keep)]
        text = tokenizer.apply_chat_template(self.messages(user), tools=tools, tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
        if not text.endswith(OPEN_THINKING):
            raise ValueError("the generation prompt does not open the thinking")
        check_call_form(tokenizer, self.messages("V"), tools, family)
        at = text.index(head + body) + len(head)
        spans = {f"clip:{k}": (at + s, at + e) for k, (s, e) in enumerate(bounds, 1)}
        spans["head"] = (0, at)
        spans["tail"] = (at + len(body), len(text))
        args = {"notes": "N", **({"clips": "1"} if self.keep else {})}
        forced = response_text(tokenizer, self.messages("V"), tools, TOOL_NAME, args,
                               think.RESPONSE.format(pinned=think.PINNED if self.keep else ""))
        info = {"num_clips": len(clips), "clip_windows": windows, **continuation_info(tokenizer, {TOOL_NAME: forced})}
        if not self.blind:
            start = tokenizer(START[family], add_special_tokens=False)["input_ids"]
        elif self.keep:  # pins only: the notes are forced empty, the model names the clips
            start = tokenizer(START[family] + CLIPS_OPEN[family], add_special_tokens=False)["input_ids"]
        else:  # nothing kept: the whole empty call and its response are forced, the video is hidden from the start
            start = tokenizer(START[family] + EMPTY_NOTES_END[family], add_special_tokens=False)["input_ids"]
            start += info["responses"][TOOL_NAME]
        info["start_ids"] = start
        return VRendered(text, clips, spans, info)


POLICY = Policy()

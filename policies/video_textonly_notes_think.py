"""Notes without the video: experiment E2 of the paper.

Exactly policies/video_forced_notes_think.py with src=own (pinned below by sha256), except that the prompt holds no
video: the clip section (every "Clip k (mm:ss-mm:ss):" label and its video item) is left out, so prefill never sees a
frame. The head (system turn, tool schema, delivery line), the tail (question and instructions), the forced call and
the forced tool response are the same tokens. Option src picks the notes of the forced call:

  src=own    E5's pinned notes for the question (the zero-shot notes arm's seed-0 notes): against E5 src=own, which
             encodes the video in prefill and hides it after the call, this measures what the video-conditioned
             channels (the Gated DeltaNet state, the KV of the question and of the notes) add beyond the notes' text;
  src=empty  an empty call: the no-video counterpart of the blind arm (Withdraw@start), the question-only floor.

Nothing is hidden at decode time (there is no video); the state machine still records the call.
"""
import sys

from lookaway.llm import ROOT
from lookaway.policy_api import load_policy
from lookaway.video.prompt import VRendered

FORCED = ROOT / "policies" / "video_forced_notes_think.py"
FORCED_SHA256 = "2bacbc1d3cf1d7f5e59e18b648a8ffb3bb35c6e2684b943cd59a6d13fefd605d"
SOURCES = ("own", "empty")
_forced = load_policy(FORCED, FORCED_SHA256)
_fmod = sys.modules[type(_forced).__module__]
_base = _fmod._base


class Policy(type(_forced)):
    name = "video-textonly-notes-think"

    def __init__(self, src="own"):
        if src not in SOURCES:
            raise ValueError(f"src must be one of {SOURCES}, got {src!r}")
        super().__init__("own")
        self.notes_src = src

    def with_options(self, src="own"):
        return Policy(src)

    def render(self, tokenizer, video, question):
        r = super().render(tokenizer, video, question)  # E5 forced own, with the video
        if self.notes_src == "empty":
            family = r.info["family"]
            call = _base.BLIND_START[family] + _base.CALL_END[family]
            r.info["start_ids"] = (tokenizer(call, add_special_tokens=False)["input_ids"]
                                   + list(r.info["responses"][_base.TOOL_NAME]))
            r.info["forced_notes_chars"] = 0
        at, end = r.spans["head"][1], r.spans["tail"][0]
        text = r.text[:at] + r.text[end:]
        spans = {"head": (0, at), "tail": (at, len(text))}
        info = {**r.info, "text_only": True, "clip_windows": [], "num_clips": 0}
        return VRendered(text, [], spans, info)


POLICY = Policy()

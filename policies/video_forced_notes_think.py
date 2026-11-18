"""Closed-book notes with forced note content: experiment E5 of the discovery paper.

Exactly policies/video_notes_tool_think.py (pinned below by sha256): the same prompt, tool and instructions. The whole
put_away_video call is forced, as in its blind=1 arm, except that the notes argument holds a given text instead of
nothing; the tool response follows (forced too), the video is hidden from then on and the model continues and
answers. Option src picks the text per question from the pinned notes file (scripts/video/e5_notes.py):

  src=own      the zero-shot notes arm's own seed-0 notes (the replay control);
  src=swap     the notes of another video of the same benchmark;
  src=shuffle  its own notes with their lines, sentences or words reordered.

Against src=own, swap measures whether the answer depends on the notes' content (if the evidence survived in the
recurrent GDN state the full-attention mask cannot hide, swapping would cost little); shuffle whether it depends on
their order. Empty notes are the existing blind=1 arm.
"""
import hashlib
import json
import sys

from lookaway.llm import ROOT
from lookaway.policy_api import load_policy

NOTES = ROOT / "policies" / "video_notes_tool_think.py"
NOTES_SHA256 = "a8977b911bfa7e513c5ae44d6687e6a23fb11bea23d0d02c536b1ad94e382a53"
TEXTS = ROOT / "policies" / "video_forced_notes_base.json"
TEXTS_SHA256 = "394b155396d00ed9b4301e178aedcd92d970d90a6a3f90e27af7ab655c52bf2e"
SOURCES = ("own", "swap", "shuffle")
_notes = load_policy(NOTES, NOTES_SHA256)
_base = sys.modules[type(_notes).__module__]
_texts = None


def texts():
    global _texts
    if _texts is None:
        data = TEXTS.read_bytes()
        if hashlib.sha256(data).hexdigest() != TEXTS_SHA256:
            raise RuntimeError(f"{TEXTS} is not the pinned notes file")
        _texts = json.loads(data)["notes"]
    return _texts


def text_key(video_uid, question):
    return hashlib.sha256(f"{video_uid}\n{question}".encode()).hexdigest()[:20]


class Policy(type(_notes)):
    name = "video-forced-notes-think"

    def __init__(self, src="own"):
        if src not in SOURCES:
            raise ValueError(f"src must be one of {SOURCES}, got {src!r}")
        super().__init__(keep=0, blind=0)
        self.src = src

    def with_options(self, src="own"):
        return Policy(src)

    def render(self, tokenizer, video, question):
        r = super().render(tokenizer, video, question)
        key = text_key(video.uid, question)
        if key not in texts():
            raise KeyError(f"no E5 notes for {video.uid} (outside the gate splits?)")
        notes = texts()[key][self.src]
        family = r.info["family"]
        call = _base.START[family] + notes + "\n</parameter>\n" + _base.CALL_END[family]
        # A call inside forced tokens gets no response from the controller: force the response too (as blind=1).
        r.info["start_ids"] = (tokenizer(call, add_special_tokens=False)["input_ids"]
                               + list(r.info["responses"][_base.TOOL_NAME]))
        r.info["forced_notes_chars"] = len(notes)
        return r


POLICY = Policy()

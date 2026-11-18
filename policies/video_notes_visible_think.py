"""Closed-book notes with the book left open: experiment E1's "notes, video visible" arm.

Exactly policies/video_notes_tool_think.py (pinned below by sha256): the same prompt, tool, instructions, forced start
and forced tool response, so the model writes its notes believing the video will be hidden. But nothing is hidden:
every step reads the whole prompt. Against the notes arm this measures what hiding the video costs once the notes are
written; against vanilla, what the notes detour costs with the video kept. Only keep=0 (notes only) is offered.
"""
import sys

from lookaway.llm import ROOT
from lookaway.policy_api import load_policy

# The harness runs a content-addressed snapshot of this file: locate the notes policy from the repository root.
NOTES = ROOT / "policies" / "video_notes_tool_think.py"
NOTES_SHA256 = "a8977b911bfa7e513c5ae44d6687e6a23fb11bea23d0d02c536b1ad94e382a53"
_notes = load_policy(NOTES, NOTES_SHA256)
_base = sys.modules[type(_notes).__module__]


class VisibleStateMachine:
    """The notes arm's state machine for the statistics (calls, hidden_at, notes_chars); its state is ignored."""

    def __init__(self, inner):
        self.inner, self.state = inner, _base.State()

    def feed(self, data):
        self.inner.feed(data)
        return self.state

    def stats(self):
        return {**self.inner.stats(), "shown": "all"}


class Policy(type(_notes)):
    name = "video-notes-visible-think"

    def __init__(self):
        super().__init__(keep=0, blind=0)

    def with_options(self, **options):
        if options:
            raise ValueError(f"{self.name} takes no options, got {options}")
        return self

    def new_state_machine(self, layout):
        return VisibleStateMachine(super().new_state_machine(layout))

    def visible_prompt_spans(self, state, layout):
        return [(0, layout["prompt_len"])]


POLICY = Policy()

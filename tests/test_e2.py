"""E2 policy: E5's forced notes without the video in the prompt."""
import sys
from pathlib import Path

import pytest

from test_video import QWEN36, make_video, tok36  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
FORCED = ROOT / "policies" / "video_forced_notes_think.py"
TEXTONLY = ROOT / "policies" / "video_textonly_notes_think.py"
Q = "What is written on the board?\n(A) x\n(B) y"


@pytest.fixture
def notes_for():
    """Register E5 notes for a synthetic video, removed afterwards."""
    from lookaway.policy_api import load_policy

    mod = sys.modules[type(load_policy(FORCED)).__module__]
    added = []

    def register(video):
        key = mod.text_key(video.uid, Q)
        mod.texts()[key] = {"own": "00:10: board says x", "swap": "01:00: a dog runs", "shuffle": "x says board 00:10:"}
        added.append(key)

    yield register
    for key in added:
        del mod.texts()[key]


def test_textonly_is_forced_own_without_the_clip_section(tok36, notes_for):
    """Same head, tail and forced start as E5 src=own; no clip label, no video token, nothing to hide."""
    from lookaway.policy_api import load_policy
    from lookaway.tokens import token_bytes_table
    from lookaway.video.harness import render
    from lookaway.video.prompt import VIDEO_ITEM

    v = make_video(duration_s=600.0)
    notes_for(v)
    pol = load_policy(TEXTONLY, None, {"src": "own"})
    forced = load_policy(FORCED, None, {"src": "own"})
    rt, rf = pol.render(tok36, v, Q), forced.render(tok36, v, Q)
    assert rt.clips == [] and VIDEO_ITEM not in rt.text and "Clip 1 (" not in rt.text
    head, tail = rf.text[: rf.spans["head"][1]], rf.text[rf.spans["tail"][0]:]
    assert rt.text == head + tail
    _, served, lay = render(tok36, "policy", str(TEXTONLY), None, v, Q, {"src": "own"})
    assert lay["spans"] == {"head": [0, lay["spans"]["head"][1]], "tail": [lay["spans"]["head"][1], lay["prompt_len"]]}
    assert lay["info"]["clips"] == [] and lay["content"] == []
    assert tok36.convert_tokens_to_ids("<|video_pad|>") not in served
    _, _, lay_f = render(tok36, "policy", str(FORCED), None, v, Q, {"src": "own"})
    assert list(lay["info"]["start_ids"]) == list(lay_f["info"]["start_ids"])
    table = token_bytes_table(tok36, len(tok36))
    sm = pol.new_state_machine(lay)
    for t in lay["info"]["start_ids"]:
        sm.feed(table[t])
    assert sm.state.mode == "hidden" and sm.stats()["notes_chars"] == len("00:10: board says x")
    assert pol.visible_prompt_spans(sm.state, lay) == [tuple(lay["spans"]["head"]), tuple(lay["spans"]["tail"])]


def test_textonly_empty_forces_the_blind_call(tok36, notes_for):
    from lookaway.video.harness import render

    v = make_video(duration_s=600.0)
    notes_for(v)
    _, _, lay = render(tok36, "policy", str(TEXTONLY), None, v, Q, {"src": "empty"})
    _, _, lay_b = render(tok36, "policy", str(ROOT / "policies" / "video_notes_tool_think.py"), None, v, Q, {"blind": 1})
    assert list(lay["info"]["start_ids"]) == list(lay_b["info"]["start_ids"])
    assert lay["info"]["clips"] == []


def test_textonly_options_and_pin():
    import hashlib

    from lookaway.policy_api import load_policy

    with pytest.raises(ValueError):
        load_policy(TEXTONLY, None, {"src": "swap"})
    mod = sys.modules[type(load_policy(TEXTONLY)).__module__]
    assert hashlib.sha256(FORCED.read_bytes()).hexdigest() == mod.FORCED_SHA256


def test_render_checked_rejects_clips_in_a_text_only_render(tok36):
    from lookaway.video.prompt import VRendered, render_checked

    v = make_video(duration_s=60.0)
    r = VRendered("x " + Q + "\n**Answer**", [(0, 2)], {"head": (0, 2)}, {"text_only": True})
    with pytest.raises(ValueError):
        render_checked(r, tok36, v, Q, answer_spec=None)

"""E1 policies: silent withdrawal (at=K, match=1) and notes with the video left visible."""
import json
from pathlib import Path

import pytest

from test_video import NOTES_POLICY, QWEN36, VANILLA_POLICY, make_video, tok36  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
WITHDRAW = ROOT / "policies" / "video_withdraw_think.py"
VISIBLE = ROOT / "policies" / "video_notes_visible_think.py"
Q = "What is written on the board?\n(A) x\n(B) y"


def test_withdraw_prompt_is_vanillas(tok36):
    from lookaway.video.harness import render

    v = make_video(duration_s=600.0)
    _, s_van, lay_v = render(tok36, "policy", str(VANILLA_POLICY), None, v, Q, {})
    _, s_wd, lay_w = render(tok36, "policy", str(WITHDRAW), None, v, Q, {"at": 512})
    assert list(s_wd) == list(s_van) and lay_w["spans"] == lay_v["spans"]
    assert lay_w["info"]["withdraw_at"] == 512


@pytest.mark.parametrize("at", [1, 7, 20])
def test_withdraw_switches_after_k_tokens_and_accounts(tok36, at):
    from lookaway.accounting import replay_policy
    from lookaway.policy_api import load_policy
    from lookaway.tokens import token_bytes_table
    from lookaway.video.harness import render

    v = make_video(duration_s=600.0)
    _, served, layout = render(tok36, "policy", str(WITHDRAW), None, v, Q, {"at": at})
    pol = load_policy(WITHDRAW, None, {"at": at})
    table = token_bytes_table(tok36, len(tok36))
    out = tok36("Let me look at the board in the clips carefully. It clearly says x, so the answer is A.\n</think>\n\n"
                "<answer>A</answer>", add_special_tokens=False)["input_ids"]
    assert len(out) > 25
    sm = pol.new_state_machine(layout)
    for k, t in enumerate(out, 1):
        st = sm.feed(table[t])
        assert st.mode == ("hidden" if k >= at else "global")
    assert sm.stats() == {"withdraw_at": at, "hidden_at": at}
    spans, P = layout["spans"], layout["prompt_len"]
    visible = (spans["head"][1] - spans["head"][0]) + (spans["tail"][1] - spans["tail"][0])
    rec = replay_policy(pol, out, table, layout, 16, mask=True)
    # Step t reads the state after t tokens: steps 0..at-1 read the whole prompt, steps at.. head and tail.
    assert rec["attended_decode"] == sum(P + t for t in range(at)) + sum(visible + t for t in range(at, len(out)))


def test_withdraw_options():
    from lookaway.policy_api import load_policy

    for bad in ({"at": 0}, {"at": 5, "match": 1}, {"match": 2}, {"at": -1}):
        with pytest.raises(ValueError):
            load_policy(WITHDRAW, None, bad)


def test_match_positions_cover_the_gate_and_are_pinned():
    import hashlib

    from lookaway.policy_api import load_policy

    pol = load_policy(WITHDRAW, None, {"match": 1})
    mod = __import__("sys").modules[type(pol).__module__]
    data = json.loads(mod.POSITIONS.read_text())
    assert hashlib.sha256(mod.POSITIONS.read_bytes()).hexdigest() == mod.POSITIONS_SHA256
    assert data["summary"]["videommmu"]["questions"] == 200 and data["summary"]["videoholmes"]["questions"] == 661
    assert len(data["positions"]) == 861 and all(isinstance(p, int) and p > 0 for p in data["positions"].values())
    assert mod.position_key("f768-fps2-px230400/videoholmes/abc", "Q") == mod.position_key("f768-fps2-px230400/videoholmes/abc", "Q")
    assert mod.position_key("f768-fps2-px230400/videoholmes/abc", "Q") != mod.position_key("f768-fps2-px230400/videoholmes/abd", "Q")


def test_match_raises_outside_the_gate(tok36):
    from lookaway.video.harness import render

    with pytest.raises(KeyError):
        render(tok36, "policy", str(WITHDRAW), None, make_video(duration_s=600.0), Q, {"match": 1})


def test_notes_visible_renders_like_notes_and_never_hides(tok36):
    from lookaway.policy_api import load_policy
    from lookaway.tokens import token_bytes_table
    from lookaway.video.harness import render

    v = make_video(duration_s=600.0)
    _, s_notes, lay_n = render(tok36, "policy", str(NOTES_POLICY), None, v, Q, {})
    _, s_vis, lay_v = render(tok36, "policy", str(VISIBLE), None, v, Q, {})
    assert list(s_vis) == list(s_notes) and lay_v["info"]["start_ids"] == lay_n["info"]["start_ids"]
    pol, notes = load_policy(VISIBLE), load_policy(NOTES_POLICY)
    table = token_bytes_table(tok36, len(tok36))
    start = list(lay_v["info"]["start_ids"])
    call = tok36("board reads x\n</parameter>\n</function>\n</tool_call>", add_special_tokens=False)["input_ids"]
    out = start + call + list(lay_v["info"]["responses"]["put_away_video"]) + \
        tok36("So A.\n</think>\n\n<answer>A</answer>", add_special_tokens=False)["input_ids"]
    sm, ref = pol.new_state_machine(lay_v), notes.new_state_machine(lay_n)
    for t in out:
        assert sm.feed(table[t]).mode == "global"
        ref.feed(table[t])
    assert ref.state.mode == "hidden"  # the notes arm would have hidden the video here
    st = sm.stats()
    assert st["calls"] == 1 and st["hidden_at"] == ref.stats()["hidden_at"] == len(start) + len(call)
    assert pol.visible_prompt_spans(sm.state, lay_v) == [(0, lay_v["prompt_len"])]
    with pytest.raises(ValueError):
        pol.with_options(keep=1)


def test_decide_e1_rule():
    import sys

    sys.path.insert(0, str(ROOT / "scripts" / "video"))
    import decide_e1 as E

    d = lambda p, lo: {"point": p, "lo": lo, "hi": p + 3}  # noqa: E731
    assert E.decide({"videommmu": d(3.0, 0.5), "videoholmes": d(0.2, -2.0)}) is True
    assert E.decide({"videommmu": d(0.2, -2.0), "videoholmes": d(3.0, 0.5)}) is True
    assert E.decide({"videommmu": d(3.0, 0.5), "videoholmes": d(-0.1, -2.0)}) is False
    assert E.decide({"videommmu": d(3.0, -0.1), "videoholmes": d(3.0, -0.1)}) is False
    assert E.decide({"videommmu": d(3.0, 0.5), "videoholmes": None}) is None


FORCED = ROOT / "policies" / "video_forced_notes_think.py"


def test_forced_notes_force_the_whole_call_then_hide(tok36):
    """E5: the forced start is the complete call with the given notes plus the tool response; after it the state
    machine has hidden the video and counted the notes; the prompt is the notes arm's."""
    import sys

    from lookaway.policy_api import load_policy
    from lookaway.tokens import token_bytes_table
    from lookaway.video.harness import render

    pol = load_policy(FORCED, None, {"src": "swap"})
    mod = sys.modules[type(pol).__module__]
    v = make_video(duration_s=600.0)
    key = mod.text_key(v.uid, Q)
    mod.texts()[key] = {"own": "00:10: board says x", "swap": "01:00: a dog runs", "shuffle": "board says x 00:10:"}
    try:
        _, s_forced, lay = render(tok36, "policy", str(FORCED), None, v, Q, {"src": "swap"})
        _, s_notes, lay_n = render(tok36, "policy", str(NOTES_POLICY), None, v, Q, {})
        assert list(s_forced) == list(s_notes)
        start = list(lay["info"]["start_ids"])
        text = tok36.decode(start)
        assert text.startswith("</think>") and "01:00: a dog runs\n</parameter>" in text
        assert "<tool_response>" in text and text.rstrip().endswith("<think>")
        table = token_bytes_table(tok36, len(tok36))
        sm = load_policy(FORCED, None, {"src": "swap"}).new_state_machine(lay)
        for t in start:
            sm.feed(table[t])
        assert sm.state.mode == "hidden" and sm.stats()["notes_chars"] == len("01:00: a dog runs")
    finally:
        del mod.texts()[key]
    with pytest.raises(ValueError):
        load_policy(FORCED, None, {"src": "blank"})


def test_forced_notes_file_is_pinned_and_covers_the_gate():
    import hashlib
    import sys

    from lookaway.policy_api import load_policy

    mod = sys.modules[type(load_policy(FORCED)).__module__]
    assert hashlib.sha256(mod.TEXTS.read_bytes()).hexdigest() == mod.TEXTS_SHA256
    data = json.loads(mod.TEXTS.read_text())
    assert len(data["notes"]) == 861
    assert all(v["swap"] != v["own"] and v["shuffle"] != v["own"] for v in data["notes"].values())

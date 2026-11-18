"""s1-style thinking budget (protocol t2-n<N>, policies/video_budget_think.py) for the baselines plan."""
import pytest

from lookaway import rules


# token bytes: 0 "x", 1 "<think>", 2 "</think>", 3 "\n<answer>", 4 "</answer>", 5 end of turn
_TB = [b"x", b"<think>", b"</think>", b"\n<answer>", b"</answer>", b""]


def _meta():
    lay = {"prompt_len": 100, "content": [[0, 50]], "question_start": 60}
    return {"prompt_len": 100, "layout": lay, "exit_ids": [3], "close_ids": [4], "prefix_ids": [], "eos_id": 5,
            "think": {"open": "<think>", "close": "</think>", "inside": True}, "think_exit_ids": [2, 3],
            "think_close_ids": [2]}


def _guard(pid, max_tokens=None):
    return rules.Guard(rules.get_protocol(pid), {**_meta(), "max_tokens": max_tokens}, _TB)


def test_think_budget_protocol_parses():
    p = rules.get_protocol("t2-n512")
    assert p.think_budget == 512 and p.thinking and p.loop_repeats == 8 and p.guarded and p.base.id == "t2"
    with pytest.raises(ValueError):
        rules.get_protocol("g1-n512")  # not a thinking protocol
    assert rules.get_protocol("t2").think_budget == 0


def test_think_budget_forces_close_and_exit_after_n_thinking_tokens():
    g = _guard("t2-n4")
    out = []
    for _ in range(4):
        assert g.step(out) is None
        out.append(0)
    assert g.step(out) == 2  # </think> at t = 4
    out.append(2)
    assert g.step(out) == 3  # then the exit text
    assert g.summary() == {"fired": "think-budget", "fired_at": 4}


def test_think_budget_leaves_early_closers_alone():
    g = _guard("t2-n4")
    out = [0, 2] + [0] * 6  # thinking closed at t = 2
    assert all(g.step(out, t) is None for t in range(len(out)))
    assert g.summary()["fired"] is None


def test_budget_policy_names_its_protocol():
    from lookaway.policy_api import load_policy

    p = load_policy("policies/video_budget_think.py", options={"budget": 256})
    assert p.protocol == "t2-c256" and p.thinking
    with pytest.raises(ValueError):
        load_policy("policies/video_budget_think.py").protocol


def test_close_only_budget_forces_just_the_close_then_runs_free():
    p = rules.get_protocol("t2-c4")
    assert p.think_budget == 4 and p.budget_close_only and p.base.id == "t2"
    g = _guard("t2-c4")
    out = []
    for _ in range(4):
        assert g.step(out) is None
        out.append(0)
    assert g.step(out) == 2  # </think> at t = 4, nothing else forced
    out.append(2)
    for _ in range(5):  # the model writes its own answer
        assert g.step(out) is None
        out.append(0)
    out += [3, 0, 4]  # "\n<answer>", a letter, "</answer>"
    assert g.step(out) == 5  # the stop rule still ends the response
    assert g.summary() == {"fired": None, "fired_at": None, "think_budget_at": 4}
    assert rules.replay_guard(p, {**_meta(), "max_tokens": None}, _TB, out + [5])["guard_consistent"]

"""The second model of the access table, Qwen3-VL-32B-Thinking (template family "qwen-hermes"): hermes JSON tool calls,
the forced starts and responses of the LookAway / Withdraw@start arms, the no-thinking prompt of a thinking-only
template, Withdraw@tau positions, sampling and roofline constants; and that the new policy files render Qwen3.6's
prompts and forced tokens exactly as the pinned originals do."""
import json
import re
import os
import subprocess
import sys
from pathlib import Path

import pytest

from test_video import NOTES_POLICY, QWEN36, VANILLA_POLICY, make_video, tok36  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
QVL = Path(os.environ.get("DA_TEST_QVL_MODEL", str(Path(__file__).resolve().parents[1] / "models" / "Qwen3-VL-32B-Thinking")))
NOTES_QVL = ROOT / "policies" / "video_notes_tool_think_qvl.py"
NOTHINK_QVL = ROOT / "policies" / "video_vanilla_nothink_qvl.py"
WITHDRAW_QVL = ROOT / "policies" / "video_withdraw_think_qvl.py"
Q = "What is written on the board?\n(A) x\n(B) y"


@pytest.fixture(scope="module")
def tokvl():
    from transformers import AutoTokenizer

    if not (QVL / "tokenizer_config.json").exists():
        pytest.skip(f"no tokenizer at {QVL}")
    return AutoTokenizer.from_pretrained(QVL)


@pytest.fixture(scope="module")
def table_vl(tokvl):
    from lookaway.tokens import token_bytes_table

    return token_bytes_table(tokvl, len(tokvl))


def test_template_families(tokvl, tok36):
    from types import SimpleNamespace

    from lookaway.transcript import template_family

    assert template_family(tokvl) == "qwen-hermes" and template_family(tok36) == "qwen"
    # a hermes template whose generation prompt does not open <think> (Qwen3-VL Instruct) is refused, not "qwen-hermes"
    t = tokvl.chat_template
    gen = "'<|im_start|>assistant\\n<think>\\n'"
    assert t.count(gen) == 1
    with pytest.raises(ValueError):
        template_family(SimpleNamespace(chat_template=t.replace(gen, "'<|im_start|>assistant\\n'")))
    instruct = QVL.parent / "Qwen3-VL-8B-Instruct" / "chat_template.json"
    if instruct.exists():
        with pytest.raises(ValueError):
            template_family(SimpleNamespace(chat_template=json.loads(instruct.read_text())["chat_template"]))


def test_hermes_call_parsing():
    from lookaway.think_tools import call_args, call_name

    ok = '\n{"name": "put_away_video", "arguments": {"notes": "00:10: a\\n00:20: b", "clips": "3"}}\n'
    assert call_name("qwen-hermes", ok) == "put_away_video"
    assert call_args("qwen-hermes", ok) == {"notes": "00:10: a\n00:20: b", "clips": "3"}
    raw = '\n{"name": "put_away_video", "arguments": {"notes": "00:10: a\n00:20: \\"b\\""}}\n'  # raw newline
    assert call_args("qwen-hermes", raw) == {"notes": '00:10: a\n00:20: "b"'}
    cut = '\n{"name": "put_away_video", "arguments": {"notes": "00:10: a\n00:20: b"\n'  # no closing braces
    assert call_args("qwen-hermes", cut) == {"notes": "00:10: a\n00:20: b"}
    as_str = '{"name": "f", "arguments": "{\\"notes\\": \\"x\\", \\"k\\": 2}"}'
    assert call_args("qwen-hermes", as_str) == {"notes": "x", "k": "2"}
    assert call_name("qwen-hermes", "\n{\"arguments\": {}}\n") is None
    assert call_name("qwen", "<function=put_away_video>\n") == "put_away_video"  # the XML form is unchanged


def test_sampling_and_roofline():
    from lookaway.engine import SAMPLING, SAMPLING_THINKING, sampling_for
    from lookaway.roofline import MODELS, model_key, wall_time

    assert sampling_for("Qwen3.6-27B", "qwen", True) == SAMPLING_THINKING["qwen"]
    assert sampling_for("Qwen3.6-27B", "qwen", False) == SAMPLING["qwen"]
    card = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
    assert sampling_for("Qwen3-VL-32B-Thinking", "qwen-hermes", True) == card
    assert sampling_for("Qwen3-VL-32B-Thinking", "qwen-hermes", False) == card
    with pytest.raises(KeyError):
        sampling_for("Qwen3-VL-8B-Thinking", "qwen-hermes", True)  # no card entry: no silent family default
    c = MODELS["Qwen3-VL-32B-Thinking"]
    assert c.kv_bytes_per_token == 2 * 64 * 8 * 128 * 2 and c.local_bytes_per_step == 0
    assert wall_time("Qwen3-VL-32B-Thinking", 10, 0)["local_memory"] == 0
    assert model_key("Qwen3-VL-32B-Thinking-smoke") == "Qwen3-VL-32B-Thinking"
    assert model_key("Qwen3.6-27B-rl-notes-s150") == "Qwen3.6-27B"
    with pytest.raises(KeyError):
        model_key("Qwen3-VL-8B")


def _render(tok, policy, options, v=None, q=Q):
    from lookaway.video.harness import render

    return render(tok, "policy", str(policy), None, v or make_video(duration_s=600.0), q, options)


@pytest.mark.parametrize("options", [{}, {"keep": 1}, {"blind": 1}, {"blind": 1, "keep": 1}])
def test_qvl_notes_render_qwen36_identical(tok36, options):
    """On Qwen3.6 the new notes policy is the pinned one: same served prompt, layout and forced tokens."""
    v = make_video(duration_s=600.0)
    _, s_old, lay_old = _render(tok36, NOTES_POLICY, options, v)
    _, s_new, lay_new = _render(tok36, NOTES_QVL, options, v)
    assert list(s_new) == list(s_old) and lay_new == lay_old


def test_qvl_nothink_render_qwen36_identical(tok36):
    v = make_video(duration_s=600.0)
    _, s_old, lay_old = _render(tok36, VANILLA_POLICY, {"think": 0}, v)
    _, s_new, lay_new = _render(tok36, NOTHINK_QVL, {}, v)
    assert list(s_new) == list(s_old) and lay_new == lay_old


def test_qvl_notes_render_hermes(tokvl):
    for options in ({}, {"keep": 1}, {"blind": 1}, {"blind": 1, "keep": 1}):
        _, served, layout = _render(tokvl, NOTES_QVL, options)
        text, info = tokvl.decode(served), layout["info"]
        assert text.endswith("<|im_start|>assistant\n<think>\n") and '"name": "put_away_video"' in text
        assert ('"clips"' in text[text.index("<tools>\n"):text.index("\n</tools>")]) == bool(options.get("keep"))
        start = tokvl.decode(info["start_ids"])
        resp = tokvl.decode(info["responses"]["put_away_video"])
        assert resp.startswith("<|im_end|>\n<|im_start|>user\n<tool_response>\nThe video is now hidden")
        assert resp.endswith("</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n")
        assert info["family"] == "qwen-hermes"
        assert info["nonstop_ids"] == [tokvl.convert_tokens_to_ids("<|im_end|>")]
        assert info["terminal_id"] == tokvl.convert_tokens_to_ids("<|endoftext|>")
        call = '</think>\n\n<tool_call>\n{"name": "put_away_video", "arguments": {"notes": "'
        if not options.get("blind"):
            assert start == call
        elif options.get("keep"):
            assert start == call + '", "clips": "'
        else:
            assert start == call + '"}}\n</tool_call>' + resp


def test_qvl_nothink_render_hermes(tokvl):
    _, served, layout = _render(tokvl, NOTHINK_QVL, {})
    _, s_van, l_van = _render(tokvl, VANILLA_POLICY, {})
    text, van = tokvl.decode(served), tokvl.decode(s_van)
    assert van.endswith("<|im_start|>assistant\n<think>\n")  # the template ignores enable_thinking=False
    assert text == van + "\n</think>\n\n" and text.endswith("<think>\n\n</think>\n\n")
    assert layout["spans"]["tail"][1] == layout["prompt_len"] and layout["spans"]["head"] == l_van["spans"]["head"]


def _decode(pol, layout, info, table, model_tokens, tok, protocol="t2", mask=True):
    """Controller and guard as in lookaway.controller over a tape of model tokens; returns the output ids."""
    import torch

    from lookaway.harness import harness_meta
    from lookaway.rules import Guard, get_protocol

    ctrl = pol.new_controller(layout, table)
    h = harness_meta(get_protocol(protocol), pol, layout, tok, info["family"])
    meta = {"layout": layout, "mask": mask, **h}
    guard = Guard(get_protocol(protocol), meta, table, pol)
    out, k, vocab = [], 0, len(table)
    while len(out) < 400:
        logits = ctrl(out, torch.zeros(vocab))
        f = guard.step(out)
        if f is not None:
            logits.fill_(float("-inf"))
            logits[f] = 0.0
        if torch.isinf(logits).any():
            out.append(int(torch.argmax(logits)))
        else:
            out.append(model_tokens[k])
            k += 1
        if out[-1] == info["terminal_id"] or k >= len(model_tokens) and not torch.isinf(logits).any():
            break
    return out, meta


def test_qvl_notes_controller_guard_and_accounting(tokvl, table_vl):
    """LookAway on Qwen3-VL: forced start, the model's notes (raw newlines) and '"}}\\n</tool_call>', the forced tool
    response, thinking, the answer; the guard closes the turn after </answer>, the guard replay is consistent, the
    state machine hides the video at the call, and the plugin accounting follows."""
    from lookaway.accounting import replay_policy
    from lookaway.policy_api import load_policy
    from lookaway.rules import get_protocol, replay_guard, think_split
    from lookaway.harness import think_markers
    from lookaway.video import prompt as VP

    _, served, layout = _render(tokvl, NOTES_QVL, {})
    pol, info = load_policy(NOTES_QVL, None, {}), layout["info"]
    call = tokvl('00:30: the board reads x\n01:10: a table"}}\n</tool_call>', add_special_tokens=False)["input_ids"]
    after = tokvl("The notes say x.\n</think>\n\n<answer>A</answer>", add_special_tokens=False)["input_ids"]
    out, meta = _decode(pol, layout, info, table_vl, call + after + [0] * 8, tokvl)
    start, resp = info["start_ids"], info["responses"]["put_away_video"]
    n = len(start) + len(call)
    assert out[: len(start)] == start and out[len(start): n] == call and out[n: n + len(resp)] == resp
    assert out[n + len(resp): n + len(resp) + len(after)] == after
    assert out[-2:] == [tokvl.convert_tokens_to_ids("<|im_end|>"), info["terminal_id"]]
    assert replay_guard(get_protocol("t2"), meta, table_vl, out, pol)["guard_consistent"]
    sm = pol.new_state_machine(layout)
    for t in out:
        sm.feed(table_vl[t])
    st = sm.stats()
    assert st["calls"] == 1 and st["hidden_at"] == n and st["notes_chars"] == len("00:30: the board reads x\n01:10: a table")
    th = think_split(think_markers("qwen-hermes"), table_vl, out)
    post = tokvl.decode(out[th["post_start"]:], skip_special_tokens=True)
    assert th["blocks"] == 2 and VP.choice(post, 2) == "A"
    rec = replay_policy(pol, out, table_vl, layout, 16, mask=True)
    spans, P = layout["spans"], layout["prompt_len"]
    visible = sum(e - s for s, e in (spans["head"], spans["tail"]))
    assert rec["attended_decode"] == sum(P + t for t in range(n)) + sum(visible + t for t in range(n, len(out)))


def test_qvl_withdraw_at_start_hides_from_the_first_step(tokvl, table_vl):
    from lookaway.policy_api import load_policy

    _, served, layout = _render(tokvl, NOTES_QVL, {"blind": 1})
    pol = load_policy(NOTES_QVL, None, {"blind": 1})
    start = layout["info"]["start_ids"]
    sm = pol.new_state_machine(layout)
    for t in start:
        sm.feed(table_vl[t])
    st = sm.stats()
    call_end = tokvl.decode(start).index("</tool_call>") + len("</tool_call>")
    assert sm.state.mode == "hidden" and st["notes_chars"] == 0 and st["calls"] == 1
    assert tokvl.decode(start[: st["hidden_at"]]).endswith("</tool_call>") and st["hidden_at"] < len(start)
    assert len(tokvl.decode(start[: st["hidden_at"]])) == call_end


def _unpinned(tmp_path):
    """A copy of the Withdraw@tau policy with its pin reset (the shipped file is pinned)."""
    text = re.sub(r'^POSITIONS_SHA256 = "[0-9a-f]{64}"$', "POSITIONS_SHA256 = None", WITHDRAW_QVL.read_text(), flags=re.M)
    out = tmp_path / "video_withdraw_think_qvl.py"
    out.write_text(text)
    return out


def test_qvl_committed_pin_matches_positions():
    import hashlib

    m = re.search(r'^POSITIONS_SHA256 = "([0-9a-f]{64})"$', WITHDRAW_QVL.read_text(), flags=re.M)
    assert m and hashlib.sha256((ROOT / "policies" / "video_withdraw_positions_qvl.json").read_bytes()).hexdigest() == m[1]


def test_qvl_withdraw_positions(tokvl, tmp_path, monkeypatch):
    import importlib.util

    from lookaway.policy_api import load_policy

    v = make_video(duration_s=600.0)
    unpinned = _unpinned(tmp_path)
    spec = importlib.util.spec_from_file_location("wq", unpinned)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.POSITIONS_SHA256 is None  # pinned only after phase 1 (scripts/video/qvl_positions.py --pin)
    p = tmp_path / "pos.json"
    p.write_text(json.dumps({"positions": {mod.position_key(v.uid, Q): 37}}))
    monkeypatch.setenv(mod.UNPINNED_ENV, str(p))
    pol = load_policy(unpinned, None, {"match": 1})
    sys.modules[type(pol).__module__]._positions = None
    _, s_wd, lay = _render(tokvl, unpinned, {"match": 1}, v)
    _, s_van, lay_v = _render(tokvl, VANILLA_POLICY, {}, v)
    assert list(s_wd) == list(s_van) and lay["info"]["withdraw_at"] == 37 and lay["spans"] == lay_v["spans"]
    with pytest.raises(KeyError):
        _render(tokvl, unpinned, {"match": 1}, v, "Another question?\n(A) a\n(B) b")
    with pytest.raises(ValueError):
        load_policy(unpinned, None, {"match": 0})


def test_qvl_positions_builder(tmp_path):
    """The builder's --pin rewrites only the pin line of a copy of the policy."""
    sys.path.insert(0, str(ROOT / "scripts" / "video"))
    import qvl_positions as QP

    pol = tmp_path / "p.py"
    pol.write_text(_unpinned(tmp_path).read_text())
    old = QP.POLICY
    QP.POLICY = pol
    try:
        QP.pin("ab" * 32)
        assert 'POSITIONS_SHA256 = "' + "ab" * 32 + '"' in pol.read_text()
        assert pol.read_text().replace('"' + "ab" * 32 + '"', "None") == _unpinned(tmp_path).read_text()
        with pytest.raises(SystemExit):
            QP.pin("cd" * 32)
    finally:
        QP.POLICY = old


def _items(n_videos=4, per_video=2):
    from lookaway.video import bench as B

    return [B.Item("videommmu", f"q{v}-{i}", f"v{v}", f"question {v}-{i}", ("x", "y"), "A")
            for v in range(n_videos) for i in range(per_video)]


def _write_run(out, notes_id, seed, records):
    from lookaway.video import frames as F

    d = out / "M" / "videommmu-gate" / F.FrameConfig().tag / notes_id / f"s{seed}"
    d.mkdir(parents=True)
    (d / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def test_qvl_positions_build_reads_checked_runs(tmp_path, monkeypatch):
    """Positions: mean over the seeds rounded half up, the median for a question never withdrawn; a (question, seed)
    generated twice is refused (it would count twice), as is an incomplete split without --partial."""
    sys.path.insert(0, str(ROOT / "scripts" / "video"))
    import qvl_positions as QP
    from lookaway.video import harness as H

    items = _items()
    monkeypatch.setattr(QP.B, "split", lambda bench, name: items)
    monkeypatch.setattr(QP, "ROOT", tmp_path)
    monkeypatch.setattr(H, "OUT", tmp_path / "outputs" / "video")
    rec = lambda it, h: {"id": it.id, "kind": "policy", "verified": "offline",  # noqa: E731
                         "policy_stats": {"hidden_at": h} if h is not None else {}}
    hid = {0: [10, 20, 30, None, 40, 50, 60, 70], 1: [11, 20, 30, None, None, 50, 60, 70]}
    for s in (0, 1):
        _write_run(H.OUT, "N", s, [rec(it, h) for it, h in zip(items, hid[s])])
    pos, sources, summary = QP.build("M", "N", ["videommmu"], [0, 1], partial=False)
    by_id = {it.id: pos[QP.key("videommmu", it.video, it.mcq())] for it in items}
    assert by_id["q0-0"] == 11 and by_id["q2-0"] == 40 and summary["videommmu"]["fallback_to_median"] == 1
    assert by_id["q1-1"] == summary["videommmu"]["median"] == 40 and len(sources) == 2
    (H.OUT / "M" / "videommmu-gate").rename(tmp_path / "full")
    _write_run(H.OUT, "N", 0, [rec(it, 5) for it in items] + [rec(items[0], 7)])
    _write_run(H.OUT, "N", 1, [rec(it, 5) for it in items])
    with pytest.raises(SystemExit, match="generated twice"):
        QP.build("M", "N", ["videommmu"], [0, 1], partial=False)
    (H.OUT / "M" / "videommmu-gate").rename(tmp_path / "dup")
    _write_run(H.OUT, "N", 0, [rec(it, 5) for it in items[:-1]])
    _write_run(H.OUT, "N", 1, [rec(it, 5) for it in items[:-1]])
    with pytest.raises(SystemExit, match="without a LookAway record"):
        QP.build("M", "N", ["videommmu"], [0, 1], partial=False)
    assert len(QP.build("M", "N", ["videommmu"], [0, 1], partial=True)[0]) == len(items) - 1


def test_report_qvl_contrasts_and_completeness(monkeypatch):
    """The report: E1's primary LookAway - Withdraw@tau and the withdrawal contrasts, only for arms complete on the
    split (an incomplete arm is left out, not intersected) unless partial; gap recovery; No thinking's stray </think>."""
    sys.path.insert(0, str(ROOT / "scripts" / "video"))
    import report_qvl as R

    monkeypatch.setattr(R.D, "B", 200)
    items = _items()
    want = {(it.id, s) for it in items for s in (0, 1)}
    acc = {"Full video": 1.0, "LookAway": 0.75, "Withdraw@tau": 0.5, "Withdraw@start": 0.25, "No thinking": 0.75}

    def run(arm, drop=0):
        recs = {}
        for k, (it, s) in enumerate(sorted(want)):
            correct = (k % 4) < 4 * acc[arm]
            recs[(it, s)] = {"video": it.split("-")[0], "correct": correct, "choice": "A", "num_output": 100,
                             "finish_reason": "stop", "attended_block_tokens": 10_000, "policy_stats": {},
                             "response": "a\n</think>\n\n<answer>A</answer>" if k % 2 else "<answer>A</answer>"}
        return dict(sorted(recs.items())[drop:])

    runs = {arm: run(arm) for arm in acc}
    res = R.bench_report(runs, want, "Qwen3-VL-32B-Thinking")
    assert res["contrasts"]["LookAway - Withdraw@tau"]["point"] == pytest.approx(25.0)
    assert res["contrasts"]["Withdraw@tau - Withdraw@start"]["point"] == pytest.approx(25.0)
    assert res["contrasts"]["LookAway - Withdraw@tau"]["n"] == len(want)
    assert res["access_gap_full_minus_start_pp"] == pytest.approx(75.0)
    assert res["gap_recovery"] == pytest.approx({"LookAway": 2 / 3, "Withdraw@tau": 1 / 3})
    nt = res["arms"]["No thinking"]
    assert nt["stray_think_close"] == 0.5 and nt["output_ratio_vs_full"]["point"] == pytest.approx(1.0)
    runs["Withdraw@tau"] = run("Withdraw@tau", drop=1)
    res = R.bench_report(runs, want, "Qwen3-VL-32B-Thinking")
    assert "Withdraw@tau" not in res["arms"] and "LookAway - Withdraw@tau" not in res["contrasts"]
    res = R.bench_report(runs, want, "Qwen3-VL-32B-Thinking", partial=True)
    assert res["contrasts"]["LookAway - Withdraw@tau"]["n"] == len(want) - 1


def test_experiments_script_parses():
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / "experiments.sh")]).returncode == 0

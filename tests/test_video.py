"""CPU tests of the video path: frame plans, clip prompts, the token expansion, state machine and metrics.

The expansion is checked against vLLM's own Qwen3-VL replacement builder and its rule for which
placeholder tokens a transformers >= 5.10 processor expands.
"""
import os
import sys
from pathlib import Path

import pytest

from lookaway.video import frames as F
from lookaway.video import prompt as VP

MODEL = os.environ.get("DA_TEST_VL_MODEL", str(Path(__file__).resolve().parents[1] / "models" / "Qwen3.6-27B"))


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    if not Path(MODEL).exists():
        pytest.skip(f"no tokenizer at {MODEL}")
    return AutoTokenizer.from_pretrained(MODEL)


def make_video(duration_s=3600.0, fps=29.97, cfg=F.FrameConfig(), hw=(720, 1280)):
    total = int(duration_s * fps)
    idx = F.sample_indices(total, fps, cfg)
    H, W = F.target_size(*hw, cfg.max_pixels)
    meta = {"fps": fps, "total_num_frames": total, "duration": total / fps, "frames_indices": idx,
            "height": H, "width": W}
    return VP.Video(f"{cfg.tag}/test/v", meta)


def test_frame_plan():
    cfg = F.FrameConfig()
    assert F.target_size(720, 1280, cfg.max_pixels) == (352, 640)
    assert F.target_size(1080, 1920, cfg.max_pixels) == (352, 640)
    assert F.target_size(360, 640, cfg.max_pixels) == (352, 640)
    idx = F.sample_indices(107892, 29.97, cfg)
    assert len(idx) == 768 and idx[0] == 0 and idx[-1] == 107891 and idx == sorted(set(idx))
    assert len(F.sample_indices(3000, 30.0, cfg)) == 200  # 100 s at 2 fps
    assert F.FrameConfig.parse(cfg.tag) == cfg


def test_clips_partition():
    v = make_video()
    clips, windows = VP.clips_by_seconds(v, 60)
    assert clips[0][0] == 0 and clips[-1][1] == v.num_frames
    assert all(a < b and (b - a) % 2 == 0 for a, b in clips)
    assert all(clips[i][1] == clips[i + 1][0] for i in range(len(clips) - 1))
    assert len(clips) == 60 and windows[0] == (0, 60) and windows[-1][1] == pytest.approx(v.duration)
    for (a, b), (s, e) in zip(clips, windows):
        assert all(s <= t < e + 1e-9 for t in v.pair_times(a, b))


def test_expansion_matches_vllm(tok):
    from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor

    v = make_video(duration_s=300.0)
    clip = (10, 24)
    ref = Qwen3VLMultiModalProcessor.get_video_repl(
        tokens_per_frame=[v.tokens_per_pair] * ((clip[1] - clip[0]) // 2), timestamps=v.pair_times(*clip),
        tokenizer=tok, vision_start_token_id=tok.convert_tokens_to_ids("<|vision_start|>"),
        vision_end_token_id=tok.convert_tokens_to_ids("<|vision_end|>"),
        video_token_id=tok.convert_tokens_to_ids("<|video_pad|>"), select_token_id=True)
    assert VP.item_token_ids(tok, v, clip) == list(ref.full)


def test_only_bare_video_token_expands(tok):
    from transformers import AutoProcessor
    from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor

    proc = AutoProcessor.from_pretrained(MODEL)
    assert Qwen3VLMultiModalProcessor._expands_only_video_token(proc)


def _check_layout(tok, v, ids, served, layout, num_clips):
    P = layout["prompt_len"]
    assert len(served) == P
    spans = layout["spans"]
    pad = tok.convert_tokens_to_ids("<|video_pad|>")
    assert ids.count(pad) == num_clips
    assert served.count(pad) == v.num_frames // 2 * v.tokens_per_pair
    assert spans["tail"][1] == P
    return spans


@pytest.mark.parametrize("kind", ["policy", "clips-cot", "native-cot", "native-direct"])
def test_render_checked(tok, kind):
    from lookaway.policy_api import load_policy
    from lookaway.video.harness import render

    v = make_video()
    q = "What happens first?\n(A) a\n(B) b\n(C) c\n(D) d"
    policy = Path(__file__).resolve().parents[1] / "policies" / "video_vanilla_think.py"
    ids, served, layout = render(tok, kind, str(policy) if kind == "policy" else None, None, v, q)
    n = layout["info"]["num_clips"]
    spans = _check_layout(tok, v, ids, served, layout, n)
    if kind in ("policy", "clips-cot"):
        assert n == (60 if kind == "clips-cot" else v.num_frames // 2 // VP.CLIP_PAIRS)  # minutes / CLIP_PAIRS pairs
        edges = [spans["head"]] + [spans[f"clip:{k}"] for k in range(1, n + 1)] + [spans["tail"]]
        assert edges[0][0] == 0 and all(edges[i][1] == edges[i + 1][0] for i in range(len(edges) - 1))
        pad = tok.convert_tokens_to_ids("<|video_pad|>")
        clips = layout["info"]["clips"]
        for k in range(1, n + 1):
            s, e = spans[f"clip:{k}"]
            a, b = clips[k - 1]
            assert served[s:e].count(pad) == (b - a) // 2 * v.tokens_per_pair
            assert tok.decode(served[s:s + 8]).startswith(f"Clip {k} (")
        assert tok.decode(served[spans["tail"][0]:]).lstrip().startswith("**Question**")
    if kind == "policy":
        pol = load_policy(policy)
        sm = pol.new_state_machine(layout)
        assert pol.visible_prompt_spans(sm.state, layout) == [(0, layout["prompt_len"])]


def test_render_rejects_lossy_delivery(tok):
    v = make_video(duration_s=300.0)
    q = "Q?\n(A) a\n(B) b"
    r = VP.render_clips_cot(tok, v, q)
    r.clips = r.clips[:-1] + [(r.clips[-1][0], r.clips[-1][1] - 2)]
    with pytest.raises(ValueError):
        VP.render_checked(r, tok, v, q)


def test_siglip_rank_and_arm():
    from lookaway.video.harness import parse_varm, siglip_rank

    sims = [0.1, 0.2, 0.9, 0.0, 0.3, 0.3, 0.5, 0.1]
    assert siglip_rank(sims, [(0, 2), (2, 4), (4, 6), (6, 8)]) == [2, 4, 3, 1]
    assert siglip_rank([0.0] * 4, [(0, 2), (2, 4)]) == [1, 2]
    policy = str(Path(__file__).resolve().parents[1] / "policies" / "video_notes_tool_think.py")
    arm = parse_varm(f"swap:siglip:{policy}#keep=1")
    assert arm.masked and arm.id.startswith("video-notes-tool-think@") and arm.id.endswith("+swap-siglip")


def test_choice():
    assert VP.choice("reasoning <answer>B</answer>", 4) == "B"
    assert VP.choice("<answer>(C) the dog</answer>", 4) == "C"
    assert VP.choice("<answer>A</answer> then <answer>D.</answer>", 4) == "D"
    assert VP.choice("<answer>E</answer>", 4) is None
    assert VP.choice("B", 4) is None
    assert VP.choice("B", 4, tagged=False) == "B"
    assert VP.choice("(A) apples", 4, tagged=False) == "A"
    assert VP.choice("Apples.", 4, tagged=False) is None


def test_grounding():
    windows = [(0, 60), (60, 120), (120, 180)]
    g = VP.grounding([2], windows, ((70, 80),))
    assert g["hit"] and g["recall"] == 1.0 and g["precision"] == pytest.approx(10 / 60) and g["evidence_clips"] == [2]
    g = VP.grounding([1, 3], windows, ((115, 125),))
    assert g["hit"] and g["overlap_s"] == pytest.approx(5) and g["evidence_clips"] == [2, 3]
    assert not VP.grounding([1], windows, ((150, 150),))["hit"]
    assert VP.grounding([1], windows, ()) is None


def test_fixed_arms(tok):
    from lookaway.accounting import replay_policy
    from lookaway.policy_api import load_policy
    from lookaway.video.bench import Item
    from lookaway.video.harness import FIXED_POLICY, fixed_clips, parse_varm, render

    info = {"num_clips": 10, "clip_windows": [(60 * i, 60 * i + 60) for i in range(10)]}
    it = Item("lvbench", "1", "v", "q", ("a", "b"), "A", ((130, 150),))
    assert fixed_clips("oracle", 0, it, info) == [3]
    assert fixed_clips("oracle", 1, it, info) == [2, 3, 4]
    assert fixed_clips("uniform", 4, it, info) == [1, 4, 7, 10]
    r = fixed_clips("random", 4, it, info)
    assert len(r) == 4 and r == fixed_clips("random", 4, it, info)
    assert fixed_clips("oracle", 0, Item("lvbench", "2", "v", "q", ("a",), "A"), info) == list(range(1, 11))
    assert fixed_clips("none", 0, it, info) == []
    arm = parse_varm("fixed:oracle:1")
    assert arm.kind == "fixed" and arm.k == 1 and arm.masked and arm.id.startswith("fixed-oracle1@")
    assert parse_varm("fixed:none").id.startswith("fixed-none0@")
    v = make_video(duration_s=600.0)
    _, served, layout = render(tok, "fixed", str(FIXED_POLICY), None, v, "Q?\n(A) a\n(B) b")
    layout["info"]["fixed_clips"] = [3]
    pol = load_policy(FIXED_POLICY)
    out = tok("Some reasoning. <answer>A</answer>", add_special_tokens=False)["input_ids"]
    rec = replay_policy(pol, out, {t: tok.decode([t]).encode() for t in out}, layout, 16, mask=True)
    spans, P = layout["spans"], layout["prompt_len"]
    visible = sum(e - s for s, e in (spans["head"], spans["tail"], spans["clip:3"]))
    n = len(out)
    assert rec["attended_decode"] == P + (n - 1) * visible + n * (n - 1) // 2


def test_verify_unfinished_session(tmp_path, monkeypatch):
    import json

    from lookaway.video import harness as H

    monkeypatch.setattr(H, "OUT", tmp_path)
    H._session_checked.__defaults__[0].clear()
    sess = tmp_path / "M" / "_sessions" / "lost"
    sess.mkdir(parents=True)
    done = [{"event": "request_done", "req_id": f"{rid}-0123abcd", "attended": a, "attended_blocks": b, "steps": 3}
            for rid, a, b in (("ok", 10, 16), ("off", 11, 16))]
    (sess / "events.1.jsonl").write_text("".join(json.dumps(e) + "\n" for e in done))
    run = tmp_path / "M" / "lvbench-dev" / "f" / "arm" / "s0"
    run.mkdir(parents=True)
    recs = [{"model": "M", "kind": "policy", "session": "lost", "id": i, "request_id": rid, "prompt_tokens": 100,
             "attended": 110, "attended_block_tokens": 116} for i, rid in (("1", "ok"), ("2", "off"), ("3", "gone"))]
    recs.append({"model": "M", "kind": "clips-cot", "session": "lost", "id": "4", "request_id": "cot"})
    (run / "generations.s0of2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert H.verify("M") == {"verified": 1, "unverified": 1, "mismatched": 1}
    kept = [json.loads(line) for line in open(run / "generations.s0of2.jsonl")]
    assert [(r["id"], r.get("verified")) for r in kept] == [("1", "offline"), ("2", None), ("4", None)]
    assert [json.loads(line)["id"] for line in open(run / "unverified.s0of2.jsonl")] == ["3"]
    assert (run / "CHECK_FAILED").exists()
    with pytest.raises(SystemExit):
        H.load_run("M", "lvbench", "dev", "f", "arm", [0])
    (run / "CHECK_FAILED").unlink()
    with pytest.raises(SystemExit, match="no plugin accounting check"):
        H.load_run("M", "lvbench", "dev", "f", "arm", [0])


def _fake_runs(root, arms, n_videos=20, per_video=15, seeds=(0, 1, 2)):
    """Synthetic checked records: arms maps arm id -> (accuracy by item index, reads, clips shown)."""
    import json
    import random

    for arm_id, (acc_of, reads, shown) in arms.items():
        for s in seeds:
            d = root / "M" / "lvbench-dev" / "f" / arm_id / f"s{s}"
            d.mkdir(parents=True)
            rows = []
            for v in range(n_videos):
                for j in range(per_video):
                    i = v * per_video + j
                    rows.append({"model": "M", "kind": "swap", "verified": "offline", "id": str(i), "video": f"v{v}",
                                 "correct": acc_of(i, s), "attended_block_tokens": reads, "choice": "A", "num_output": 100,
                                 "grounding": {"evidence_clips": [1]}, "policy_stats": {"focus_valid": 1, "focused": [1],
                                                                                        "shown": shown, "locked": "focus"}})
            (d / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


# ---- closed-book thinking over a video ------------------------------------------------------------

QWEN36 = Path(__file__).resolve().parents[1] / "models" / "Qwen3.6-27B"
NOTES_POLICY = Path(__file__).resolve().parents[1] / "policies" / "video_notes_tool_think.py"
VANILLA_POLICY = Path(__file__).resolve().parents[1] / "policies" / "video_vanilla_think.py"


@pytest.fixture(scope="module")
def tok36():
    from transformers import AutoTokenizer

    if not QWEN36.exists():
        pytest.skip(f"no tokenizer at {QWEN36}")
    return AutoTokenizer.from_pretrained(QWEN36)


def _notes_case(tok, options, response_after_start):
    """Render the closed-book policy, then build the response a run would produce: the forced start, the model's
    text, the forced tool response after the first completed call, and the rest."""
    from lookaway.policy_api import load_policy
    from lookaway.video.harness import render

    v = make_video(duration_s=600.0)
    q = "What is written on the board?\n(A) x\n(B) y"
    _, served, layout = render(tok, "policy", str(NOTES_POLICY), None, v, q, options)
    pol = load_policy(NOTES_POLICY, None, options)
    info = layout["info"]
    start = list(info["start_ids"])
    return v, served, layout, pol, info, start


def test_notes_render_and_forced_start(tok36):
    for options, expect_end in (({}, "<parameter=notes>\n"), ({"keep": 1}, "<parameter=notes>\n"),
                                ({"blind": 1, "keep": 1}, "<parameter=clips>\n")):
        v, served, layout, pol, info, start = _notes_case(tok36, options, "")
        text = tok36.decode(served)
        assert "put_away_video" in text and text.endswith("<think>\n")
        assert ("clips" in text.split("# Tools")[1].split("</tools>")[0]) == bool(options.get("keep"))
        assert tok36.decode(start).startswith("</think>") and tok36.decode(start).endswith(expect_end)
        assert info["family"] == "qwen" and tok36.convert_tokens_to_ids("<|im_end|>") in info["nonstop_ids"]
        n = info["num_clips"]
        assert n == -(-v.num_frames // (2 * VP.CLIP_PAIRS))
        assert layout["question_start"] == layout["spans"]["tail"][0] and len(layout["content"]) == n


def test_notes_blind_forces_whole_call(tok36):
    _, served, layout, pol, info, start = _notes_case(tok36, {"blind": 1}, "")
    s = tok36.decode(start)
    assert "<tool_response>" in s and s.rstrip().endswith("<think>") and "</tool_call>" in s
    from lookaway.tokens import token_bytes_table

    table = token_bytes_table(tok36, len(tok36))
    sm = pol.new_state_machine(layout)
    for t in start:
        sm.feed(table[t])
    assert sm.state.mode == "hidden" and sm.state.chunks == () and sm.stats()["notes_chars"] == 0


def test_notes_controller_and_accounting(tok36):
    """The controller forces the start, then the tool response after the completed call; after the call only the
    head, the pinned clips and the tail are read; the plugin accounting of every step is replayable."""
    import torch

    from lookaway.accounting import replay_policy
    from lookaway.tokens import token_bytes_table

    v, served, layout, pol, info, start = _notes_case(tok36, {"keep": 1}, "")
    table = token_bytes_table(tok36, len(tok36))
    model_call = tok36("00:30: board reads x\n</parameter>\n<parameter=clips>\n3, 00:05-00:20, 99\n</parameter>\n"
                       "</function>\n</tool_call>", add_special_tokens=False)["input_ids"]
    after = tok36("The notes say x.\n</think>\n\n<answer>A</answer>", add_special_tokens=False)["input_ids"]
    ctrl = pol.new_controller(layout, table)
    vocab = len(tok36)
    out = []

    def step(sampled):
        logits = torch.zeros(vocab)
        logits = ctrl(out, logits)
        forced = int(torch.argmax(logits)) if torch.isinf(logits).any() else None
        out.append(forced if forced is not None else sampled)
        return forced

    for t in start:
        assert step(-1) == t
    for t in model_call:
        assert step(t) is None
    resp = info["responses"]["put_away_video"]
    for t in resp:
        assert step(-1) == t
    for t in after:
        assert step(t) is None
    sm = pol.new_state_machine(layout)
    for t in out:
        sm.feed(table[t])
    st = sm.stats()
    assert st["calls"] == 1 and st["hidden_at"] == len(start) + len(model_call)
    windows = info["clip_windows"]
    expect = sorted(set([3] + [k for k, (s, e) in enumerate(windows, 1) if s < 20 and 5 < e]))[:4]
    assert sorted(st["shown"]) == expect and 99 not in st["shown"]
    rec = replay_policy(pol, out, table, layout, 16, mask=True)
    spans = layout["spans"]
    visible = sum(e - s for s, e in [spans["head"], spans["tail"]] + [spans[f"clip:{k}"] for k in expect])
    h = st["hidden_at"]
    P = layout["prompt_len"]
    # Step t reads the state after t tokens: steps 0..h-1 read the whole prompt, steps h.. the visible part.
    assert rec["attended_decode"] == sum(P + t for t in range(h)) + sum(visible + t for t in range(h, len(out)))
    assert VP.choice(tok36.decode(after), 2) == "A"


def test_notes_prompt_differs_from_vanilla_only_in_tool_and_instruction(tok36):
    from lookaway.video.harness import render

    v = make_video(duration_s=300.0)
    q = "Q?\n(A) a\n(B) b"
    _, s_notes, lay_n = render(tok36, "policy", str(NOTES_POLICY), None, v, q, {})
    _, s_van, lay_v = render(tok36, "policy", str(VANILLA_POLICY), None, v, q, {})
    t_notes, t_van = tok36.decode(s_notes), tok36.decode(s_van)
    assert t_van.endswith("<think>\n") and "put_away_video" not in t_van
    assert VP.COT_SENTENCE in t_van and VP.COT_SENTENCE not in t_notes
    body = lambda t: t[t.index("The video is delivered below"):t.index("**Question**")]
    assert body(t_notes) == body(t_van)
    _, s_off, _ = render(tok36, "policy", str(VANILLA_POLICY), None, v, q, {"think": 0})
    assert tok36.decode(s_off).endswith("<think>\n\n</think>\n\n")


def test_notes_clip_references():
    """Clip references as models write them in the clips argument: numbers, ranges, clock times, and "Clip k",
    quoted, bracketed or joined by "and"/"to"; order of naming kept, repeats and out-of-range numbers dropped."""
    from lookaway.policy_api import load_policy

    pol = sys.modules[type(load_policy(NOTES_POLICY)).__module__]
    W = [(16 * i, 16 * (i + 1)) for i in range(40)]
    cases = {"3": [3], "3,7": [3, 7], "4-5": [4, 5], "Clip 8": [8], "Clip 12, Clip 13": [12, 13], "Clips 4-6": [4, 5, 6],
             "[3, 5]": [3, 5], '"1:20-1:35"': [6], "3 and 5": [3, 5], "3 to 5": [3, 4, 5], "50, 51": [],
             "00:05-00:20": [1, 2], "2; 9\n11": [2, 9, 11], "": [], "clip #7": [7], "7, 3, 7": [7, 3]}
    for value, want in cases.items():
        assert pol.named_clips(value, W) == want, value


NOTHINK_POLICY = Path(__file__).resolve().parents[1] / "policies" / "video_notes_tool_nothink.py"


def test_nothink_notes_render(tok36):
    """Thinking off: the prompt ends in the template's empty closed thinking block, the forced start is the call's
    opening alone, the forced response ends in the next turn's closed thinking block, and the two non-thinking prompts
    (closed-book and vanilla think=0) differ only in the tool and the instruction paragraph."""
    from lookaway.video.harness import render

    v = make_video(duration_s=600.0)
    q = "What is written on the board?\n(A) x\n(B) y"
    for options in ({}, {"keep": 1}, {"blind": 1}, {"blind": 1, "keep": 1}):
        _, served, layout = render(tok36, "policy", str(NOTHINK_POLICY), None, v, q, options)
        text, info = tok36.decode(served), layout["info"]
        assert text.endswith("<think>\n\n</think>\n\n") and "put_away_video" in text
        start = tok36.decode(info["start_ids"])
        assert start.startswith("<tool_call>") and "</think>" not in start.split("<tool_response>")[0]
        assert tok36.decode(info["responses"]["put_away_video"]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert "After the call, reply with the `<answer>` block." in text and "remaining thinking" not in text
    _, s_van, _ = render(tok36, "policy", str(VANILLA_POLICY), None, v, q, {"think": 0})
    _, s_cb, _ = render(tok36, "policy", str(NOTHINK_POLICY), None, v, q, {})
    body = lambda t: t[t.index("The video is delivered below"):t.index("**Question**")]
    assert body(tok36.decode(s_van)) == body(tok36.decode(s_cb))


def test_nothink_notes_controller_and_accounting(tok36):
    import torch

    from lookaway.accounting import replay_policy
    from lookaway.policy_api import load_policy
    from lookaway.tokens import token_bytes_table
    from lookaway.video.harness import render

    v = make_video(duration_s=600.0)
    q = "What is written on the board?\n(A) x\n(B) y"
    _, served, layout = render(tok36, "policy", str(NOTHINK_POLICY), None, v, q, {"keep": 1})
    pol = load_policy(NOTHINK_POLICY, None, {"keep": 1})
    info, table = layout["info"], token_bytes_table(tok36, len(tok36))
    call = tok36("00:30: board reads x\n</parameter>\n<parameter=clips>\nClip 3\n</parameter>\n</function>\n</tool_call>",
                 add_special_tokens=False)["input_ids"]
    after = tok36("The board reads x.\n\n<answer>A</answer>", add_special_tokens=False)["input_ids"]
    ctrl, out = pol.new_controller(layout, table), []

    def step(sampled):
        logits = ctrl(out, torch.zeros(len(tok36)))
        forced = int(torch.argmax(logits)) if torch.isinf(logits).any() else None
        out.append(forced if forced is not None else sampled)
        return forced

    for t in info["start_ids"]:
        assert step(-1) == t
    for t in call:
        assert step(t) is None
    for t in info["responses"]["put_away_video"]:
        assert step(-1) == t
    for t in after:
        assert step(t) is None
    sm = pol.new_state_machine(layout)
    for t in out:
        sm.feed(table[t])
    st = sm.stats()
    assert st["calls"] == 1 and st["shown"] == [3] and st["hidden_at"] == len(info["start_ids"]) + len(call)
    rec = replay_policy(pol, out, table, layout, 16, mask=True)
    spans, P, h = layout["spans"], layout["prompt_len"], st["hidden_at"]
    visible = sum(e - s for s, e in (spans["head"], spans["tail"], spans["clip:3"]))
    assert rec["attended_decode"] == sum(P + t for t in range(h)) + sum(visible + t for t in range(h, len(out)))
    assert VP.choice(tok36.decode(after), 2) == "A"

"""CPU tests of the training side of the video items (lookaway.train.video_items): the actor sees what vLLM saw.

- the served prompt is the submitted one with each clip's token expanded by vLLM's rule;
- the actor's vision inputs, computed per clip with the engine's processor settings, cost exactly the expanded tokens;
- M-RoPE positions from the model's get_rope_index on the served ids equal vLLM's _get_mrope_input_positions.
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_video import NOTES_POLICY, QWEN36, make_video  # noqa: E402

from lookaway.video import prompt as VP  # noqa: E402


@pytest.fixture(scope="module")
def stack():
    if not QWEN36.exists():
        pytest.skip(f"no model files at {QWEN36}")
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    return (AutoTokenizer.from_pretrained(QWEN36), AutoProcessor.from_pretrained(QWEN36),
            AutoConfig.from_pretrained(QWEN36))


def _case(tok, duration_s=150.0):
    from lookaway.video.harness import render

    v = make_video(duration_s=duration_s)
    v.frames = np.random.default_rng(0).integers(0, 255, (v.num_frames, v.meta["height"], v.meta["width"], 3), dtype=np.uint8)
    ids, served, layout = render(tok, "policy", str(NOTES_POLICY), None, v, "Q?\n(A) a\n(B) b", {"keep": 1})
    return v, ids, served, layout


def test_vision_inputs_match_expansion(stack, monkeypatch):
    from lookaway.train import video_items as VI

    tok, proc, _ = stack
    v, ids, served, layout = _case(tok)
    clips = layout["info"]["clips"]
    monkeypatch.setattr(VI, "clip_items", lambda bench, video_id, cl: VP.mm_items(v, cl))
    vis = VI.vision_inputs(proc, "test", "v", clips)
    pad = tok.convert_tokens_to_ids("<|video_pad|>")
    per_clip = [int(t * h * w // 4) for t, h, w in vis["video_grid_thw"].tolist()]
    assert per_clip == [VP.item_token_ids(tok, v, c).count(pad) for c in clips]
    assert sum(per_clip) == list(served).count(pad) and list(ids).count(pad) == len(clips)
    assert vis["pixel_values_videos"].shape[0] == 4 * sum(per_clip)


def test_rope_positions_match_vllm(stack):
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    vllm_qwen3_vl = pytest.importorskip("vllm.model_executor.models.qwen3_vl")
    from lookaway.train import video_items as VI

    tok, _, cfg = stack
    v, _, served, layout = _case(tok)
    clips = layout["info"]["clips"]
    H, W = v.meta["height"] // 16, v.meta["width"] // 16
    grid = torch.tensor([[(b - a) // 2, H, W] for a, b in clips])
    ours = VI.rope_positions(M.Qwen3_5Model, cfg, served, grid, tok.convert_tokens_to_ids("<|video_pad|>"))
    start = tok.convert_tokens_to_ids("<|vision_start|>")
    feats = []
    for k, ((a, b), g) in enumerate(zip(clips, grid.tolist()), 1):
        # A clip is "<|vision_start|>" + per pair "<t seconds><|vision_start|> pads <|vision_end|>" + "<|vision_end|>":
        # vLLM's mm_position of the item is the outer start; its frame iterator searches from there.
        s, _ = layout["spans"][f"clip:{k}"]
        offset = served.index(start, s)
        feats.append(NS(mm_position=NS(offset=offset), modality="video", data={"video_grid_thw": NS(data=torch.tensor(g))}))
    theirs, _ = vllm_qwen3_vl.Qwen3VLForConditionalGeneration._get_mrope_input_positions(list(served), feats, cfg)
    assert torch.equal(ours, theirs)


def test_processor_kwargs_match_installed_processor(stack):
    from lookaway.train import video_items as VI

    _, proc, _ = stack
    kw = VI.processor_kwargs(proc)
    supported = proc.video_processor.valid_kwargs.__annotations__
    assert ("cap_pixels_per_frame" in kw) == ("cap_pixels_per_frame" in supported)
    assert kw["do_sample_frames"] is False
    assert kw["size"]["longest_edge"] == 768 * 230400


@pytest.fixture
def video_row(stack, monkeypatch):
    from lookaway.train import video_items as VI
    from lookaway.video.bench import Item
    from lookaway.video.harness import render

    tok, _, _ = stack
    v, _, _, _ = _case(tok, duration_s=8.0)
    it = Item("toy", "question", "video", "Q?", ("a", "b"), "A")
    monkeypatch.setattr(VI, "item", lambda bench, item_id: it)
    monkeypatch.setattr(VI, "video", lambda *args, **kwargs: v)
    monkeypatch.setattr(VI, "rendered", lambda tokenizer, path, sha, options, bench, item_id:
                        render(tokenizer, "policy", path, sha, v, it.mcq(), dict(options)))
    _, served, layout = render(tok, "policy", str(NOTES_POLICY), None, v, it.mcq(), {})
    info = layout["info"]
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    out = (list(info["start_ids"]) +
           encode("The board shows a.\n</parameter>\n</function>\n</tool_call>") +
           list(info["responses"]["put_away_video"]) +
           encode("The notes establish a.</think>\n\n<answer>A</answer>"))
    row = {"extra_info": {"modality": "video", "source": "toy", "id": "question",
                          "arm": str(NOTES_POLICY), "protocol": "t2s", "kernel_block": 16},
           "response_ids": out}
    return row, v, served, layout


def test_sft_video_replay_uses_expanded_prompt_and_masks_forced_tokens(stack, video_row):
    from lookaway.train.sft import build
    from lookaway.accounting import replay_policy
    from lookaway.policy_api import load_policy
    from lookaway.tokens import token_bytes_table

    tok, _, cfg = stack
    row, _, served, layout = video_row
    got = build(tok, "qwen", cfg.get_text_config().vocab_size, row)
    P = len(served)
    assert got["input_ids"] == list(served) + row["response_ids"]
    assert sum(got["loss_mask"][:P]) == 0
    assert sum(got["loss_mask"][P:P + len(layout["info"]["start_ids"])]) == 0
    assert 0 < sum(got["loss_mask"]) < len(row["response_ids"])
    reference = replay_policy(load_policy(NOTES_POLICY), row["response_ids"],
                              token_bytes_table(tok, cfg.get_text_config().vocab_size), layout, 16, mask=True)
    assert got["stats"]["attended"] == reference["attended_decode"]


def test_sft_video_dataset_emits_pixels_and_four_position_rows(stack, video_row, tmp_path):
    import pandas as pd
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    from lookaway.train import video_items as VI
    from lookaway.train.sft import DASFTDataset

    tok, proc, cfg = stack
    row, _, _, _ = video_row
    path = tmp_path / "train.parquet"
    pd.DataFrame([row]).to_parquet(path)
    ds = DASFTDataset(str(path), tok, NS(max_length=16384), processor=proc)
    got = ds[0]
    pixels = got["multi_modal_inputs"]
    assert set(pixels) == {"pixel_values_videos", "video_grid_thw"}
    pos = VI.rope_positions(M.Qwen3_5Model, cfg, got["input_ids"].tolist(),
                            pixels["video_grid_thw"], cfg.video_token_id)
    assert got["position_ids"].shape == (4, len(got["input_ids"]))
    assert torch.equal(got["position_ids"][0], torch.arange(len(got["input_ids"])))
    assert torch.equal(got["position_ids"][1:], pos)
    assert not torch.equal(pos[0], got["position_ids"][0])
    assert pixels["pixel_values_videos"].shape[0] // 4 == int((got["input_ids"] == cfg.video_token_id).sum())


def test_video_dataset_requires_a_processor(stack, video_row, tmp_path):
    import pandas as pd

    from lookaway.train.sft import DASFTDataset

    tok, _, _ = stack
    path = tmp_path / "train.parquet"
    pd.DataFrame([video_row[0]]).to_parquet(path)
    with pytest.raises(ValueError, match="processor"):
        DASFTDataset(str(path), tok, NS(max_length=16384))[0]


@pytest.mark.parametrize(("response", "correct", "format_ok"), [
    ("<answer>A</answer>", 1.0, 1.0),
    ("<answer>B</answer>", 0.0, 1.0),
    ("<answer>N</answer>", 0.0, 0.0),
    ("A", 0.0, 0.0),
])
def test_video_reward_scores_only_post_think_mc_answer(video_row, response, correct, format_ok):
    from lookaway.train.reward import compute_score

    info = {**video_row[0]["extra_info"], "judged_text": response}
    got = compute_score("toy", "<answer>A</answer>", "A", extra_info=info)
    assert got["score"] == correct and got["format_ok"] == format_ok
    assert got["judge_error"] == 0.0 and got["judge_retries"] == 0.0


def test_visual_freeze_matches_modules_not_similar_names(monkeypatch):
    import torch

    import lookaway.train.verl_ext as ext
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    module = torch.nn.Module()
    module.model = torch.nn.Module()
    module.model.visual = torch.nn.Linear(2, 2)
    module.model.visual_projection = torch.nn.Linear(2, 2)
    module.model.A_log = torch.nn.Parameter(torch.ones(2))
    monkeypatch.setattr(FSDPEngine, "_build_module", lambda self: module)
    monkeypatch.setenv("DA_FREEZE", "visual.,A_log,dt_bias")
    ext._patch_freeze()
    got = FSDPEngine._build_module(NS())
    assert not got.model.visual.weight.requires_grad
    assert not got.model.visual.bias.requires_grad
    assert not got.model.A_log.requires_grad
    assert got.model.visual_projection.weight.requires_grad



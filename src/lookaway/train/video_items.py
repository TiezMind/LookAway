"""Video items for training: what a video arm's prompt is, as the rollout server and the actor each need it.

An item names a video benchmark question by (bench, id) (lookaway.video.bench). Its prompt is rendered by the arm's policy
with lookaway.video.harness.render (the code of the gate experiment), which gives two forms of the same prompt:
  submitted  one bare video token per clip, what vLLM receives with the clips as video items (multi_modal_data); vLLM
             expands each into the clip's frame tokens;
  served     that expansion, done offline with vLLM's rule (lookaway.video.prompt.item_token_ids); the layout's spans index
             it, and the actor trains on it (its positions are the response's positions in vLLM).
The actor's vision inputs (pixel_values_videos, video_grid_thw) are computed here with the model's processor from the
same frames and per-clip metadata vLLM receives (lookaway.video.prompt.mm_items) and the engine's processor settings
(lookaway.video.harness.engine_kwargs), so both run the vision tower on the same pixels; M-RoPE positions come from the
model's get_rope_index on the served ids (identical to vLLM's _get_mrope_input_positions, tests/test_video_train.py).
verl's own path decodes the prompt with skip_special_tokens=True and re-runs the processor, which strips Qwen3.6's
video placeholders; this module replaces it for video items.
"""
import functools
import threading

import numpy as np

from lookaway.video import bench as B
from lookaway.video import frames as F
from lookaway.video import prompt as VP
from lookaway.video.harness import engine_kwargs, load_video, render

FRAMES = F.FrameConfig().tag  # f768-fps2-px230400, the gate's frame plan
META_KEYS = ("fps", "frames_indices", "total_num_frames", "duration", "width", "height", "video_backend")
_lock = threading.Lock()


@functools.lru_cache(maxsize=None)
def _items(bench):
    items = B.load(bench)
    indexed = {it.id: it for it in items}
    if len(indexed) != len(items):
        raise ValueError(f"{bench}: duplicate question ids")
    return indexed


def item(bench, item_id):
    return _items(bench)[item_id]


@functools.lru_cache(maxsize=64)
def video(bench, video_id, with_frames=False):
    return load_video(F.FrameConfig.parse(FRAMES), bench, video_id, with_frames=with_frames)


@functools.lru_cache(maxsize=512)
def rendered(tokenizer, policy_file, policy_sha, options, bench, item_id):
    """(submitted ids, served ids, layout) of an item under a policy (options: sorted (key, value) pairs)."""
    it = item(bench, item_id)
    v = video(bench, it.video)
    ids, served, layout = render(tokenizer, "policy", policy_file, policy_sha, v, it.mcq(), dict(options) or None)
    return tuple(int(i) for i in ids), tuple(int(i) for i in served), layout


def clip_items(bench, video_id, clips):
    """vLLM's multi_modal_data["video"] and multi_modal_uuids["video"] of a prompt's clips."""
    return VP.mm_items(video(bench, video_id, with_frames=True), clips)


def processor_kwargs(processor=None):
    """The engine's video processor settings (lookaway.video.harness.engine_kwargs), for the actor's processor call."""
    kw = dict(engine_kwargs(F.FrameConfig.parse(FRAMES))["mm_processor_kwargs"])
    # Before this option was introduced, Qwen3-VL only applied the total-pixel cap.
    if processor is not None and "cap_pixels_per_frame" not in processor.video_processor.valid_kwargs.__annotations__:
        kw.pop("cap_pixels_per_frame")
    return {**kw, "do_sample_frames": False}


def vision_inputs(processor, bench, video_id, clips):
    """{"pixel_values_videos", "video_grid_thw"} of a prompt's clips, as the actor's forward takes them."""
    frames_and_meta, _ = clip_items(bench, video_id, clips)
    with _lock:  # the processor is not safe across threads
        out = processor.video_processor(videos=[f for f, _ in frames_and_meta],
                                        video_metadata=[{k: m[k] for k in META_KEYS} for _, m in frames_and_meta],
                                        return_tensors="pt", **processor_kwargs(processor))
    return {"pixel_values_videos": out["pixel_values_videos"], "video_grid_thw": out["video_grid_thw"]}


def rope_positions(model_cls, config, served_ids, video_grid_thw, video_token_id):
    """M-RoPE positions [3, L] of the served ids (Qwen3.5/3.6 get_rope_index; the model is not built)."""
    import torch

    ids = torch.as_tensor(np.asarray(served_ids), dtype=torch.long).unsqueeze(0)
    mtt = (ids == video_token_id).int() * 2
    model = model_cls.__new__(model_cls)
    model.config = config
    pos, _ = model_cls.get_rope_index(model, ids, mtt, None, video_grid_thw, None)
    return pos[:, 0]

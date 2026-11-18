"""Video actor inputs through verl's worker, without decoding expanded prompt IDs."""
import asyncio
import os
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps

from . import video_items
from . import video_transport


@dataclass
class _VideoContext:
    output: object
    pixels: dict
    positions: object


_video_context = ContextVar("da_video_worker", default=None)


def install_worker_hooks():
    """Install once per worker process. Concurrent postprocess tasks carry their own context."""
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

    if getattr(AgentLoopWorker._agent_loop_postprocess, "_da_video", False):
        return
    postprocess = AgentLoopWorker._agent_loop_postprocess
    compute_pixels = AgentLoopWorker._compute_multi_modal_inputs
    compute_positions = AgentLoopWorker._compute_position_ids

    @wraps(postprocess)
    async def video_postprocess(self, output, validate, **kwargs):
        data = output.multi_modal_data or {}
        descriptor = data.get("da_video")
        lazy = video_transport.lazy_inputs_enabled()
        if lazy and "da_video" in data:
            if (set(data) != {"da_video"} or not isinstance(descriptor, dict)
                    or set(descriptor) != {"source", "video", "clips"}):
                raise ValueError("invalid or mixed da_video descriptor")
        if descriptor is None:
            return await postprocess(self, output, validate, **kwargs)
        if os.environ.get("DA_VIDEO_TRAIN") != "1" or self.processor is None:
            raise ValueError("video worker needs DA_VIDEO_TRAIN=1 and a multimodal processor")
        if getattr(self, "distillation_enabled", False):
            raise NotImplementedError("DA video rollouts do not support a separate distillation teacher")
        if (len(output.prompt_ids) > self.rollout_config.prompt_length
                or len(output.response_ids) > self.rollout_config.response_length):
            raise ValueError("expanded video rollout exceeds configured prompt/response padding")
        config = self.model_config.hf_config
        if config.model_type != "qwen3_5":
            raise NotImplementedError(f"video rollout positions are not verified for {config.model_type}")
        import torch
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

        loop = asyncio.get_running_loop()
        transport = None
        if lazy:
            def prepare_video():
                row = video_transport.describe(
                    self.processor, descriptor["source"], descriptor["video"], descriptor["clips"])
                return row, video_transport.materialize(self.processor, row, grid_only=True)

            transport, pixels = await loop.run_in_executor(None, prepare_video)
        else:
            pixels = await loop.run_in_executor(
                None, video_items.vision_inputs, self.processor,
                descriptor["source"], descriptor["video"], descriptor["clips"])
        ids = [*output.prompt_ids, *output.response_ids]
        rope = await loop.run_in_executor(None, video_items.rope_positions, Qwen3_5Model, config,
                                          ids, pixels["video_grid_thw"], config.video_token_id)
        positions = torch.cat((torch.arange(len(ids)).unsqueeze(0), rope), dim=0)
        token = _video_context.set(_VideoContext(output, pixels, positions))
        try:
            result = await postprocess(self, output, validate, **kwargs)
            if transport is not None:
                # Installed postprocess constructs its tensor-typed result first.
                # Replace only after reward/position processing, before worker batching/Ray.
                result.multi_modal_inputs = transport
            return result
        finally:
            _video_context.reset(token)

    @wraps(compute_pixels)
    def video_pixels(self, output, input_ids):
        context = _video_context.get()
        if context is not None and context.output is output:
            return context.pixels
        return compute_pixels(self, output, input_ids)

    @wraps(compute_positions)
    def video_positions(self, input_ids, attention_mask, multi_modal_inputs, mm_processor_kwargs=None):
        context = _video_context.get()
        if context is None or multi_modal_inputs is not context.pixels:
            return compute_positions(self, input_ids, attention_mask, multi_modal_inputs, mm_processor_kwargs)
        import torch

        valid = attention_mask[0].bool()
        expected = torch.tensor([*context.output.prompt_ids, *context.output.response_ids],
                                device=input_ids.device, dtype=input_ids.dtype)
        if not torch.equal(input_ids[0, valid], expected):
            raise ValueError("worker's unpadded video IDs differ from the expanded rollout")
        positions = context.positions.new_zeros((1, 4, input_ids.shape[-1]))
        positions[0, :, valid] = context.positions
        return positions

    video_postprocess._da_video = True
    AgentLoopWorker._agent_loop_postprocess = video_postprocess
    AgentLoopWorker._compute_multi_modal_inputs = video_pixels
    AgentLoopWorker._compute_position_ids = video_positions

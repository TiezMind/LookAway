"""CPU contracts at the installed verl server and worker boundaries."""
import asyncio
import itertools
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

OmegaConf = pytest.importorskip("omegaconf").OmegaConf  # the training environment (verl)


@pytest.fixture
def server(monkeypatch):
    from lookaway.train.verl_server import DAvLLMHttpServer, record_requests
    from lookaway.harness import Admission
    import ray

    monkeypatch.setenv("DA_VIDEO_TRAIN", "1")
    monkeypatch.setattr(ray, "get_runtime_context", lambda: NS(get_actor_name=lambda: "cpu-test"))
    s = object.__new__(DAvLLMHttpServer)
    s.config = OmegaConf.create({"max_model_len": 128, "prompt_length": 96, "response_length": 4,
                                 "full_determinism": False, "enable_rollout_routing_replay": False, "mtp": None})
    s.model_config = NS(processor=None, tokenizer=NS(encode=lambda *a, **k: [9]), lora_rank=0, lora={})
    s._disaggregation_role, s._pd_decode_peers = None, []
    s.global_steps, s._admitting = 3, 0
    s.kernel_block, s._warm, s._ids = 16, {}, itertools.count()
    s._masked, s._done, s._recomputed, s._final = set(), {}, set(), {}
    s._admit, s._flushing = asyncio.Condition(), None
    s._admission = Admission({"num_blocks": 256, "groups": [{"kind": "full", "block_size": 2}]}, 4, 8, 128)
    s._events = NS(poll=lambda: [], records=[])
    s.da_log_dir = "/unused"
    calls, lengths = [], []
    reserve = s._admission.reserve

    def reserved(length, max_new=None):
        lengths.append((length, max_new))
        return reserve(length, max_new)

    s._admission.reserve = reserved

    async def park(request_id):
        s._admitting += 1

    s._park_until_admitted = park
    engine = NS(_da_video_requests={}, drift=None, preempt=False, abort=None, recompute=False, hold=None,
                delay_done=False)

    async def generate(prompt, sampling_params, request_id, **kwargs):
        calls.append((request_id, prompt, sampling_params))
        await asyncio.sleep(0)  # overlap requests on the same server
        if engine.hold is not None and not request_id.endswith(".warm"):
            await engine.hold.wait()
        served = [1, 20, 20, 20, 20, 20, 2] if prompt.get("multi_modal_data", {}).get("video") else prompt["prompt_token_ids"]
        if engine.drift == "all" or engine.drift == "decode" and not request_id.endswith(".warm"):
            served = [*served[:-1], 99]
        preempted = int(engine.preempt and not request_id.endswith(".warm"))
        engine.preempt = False if preempted else engine.preempt
        if request_id in s._masked:
            if not engine.delay_done:
                s._done[request_id] = {"attended": 4, "attended_blocks": 6, "steps": 1}
            if engine.recompute:
                s._recomputed.add(request_id)
                engine.recompute = False
        if request_id.startswith("flush."):
            s._done.update({rid: {"attended": 4, "attended_blocks": 6, "steps": 1} for rid in s._masked})
        aborted = engine.abort == "all" or engine.abort == "decode" and not request_id.endswith(".warm")
        yield NS(prompt_token_ids=served, finished=True, metrics=None, num_cached_tokens=0,
                 outputs=[] if aborted else [
                     NS(token_ids=[5], finish_reason="stop", stop_reason=None, num_preempted=preempted)])

    engine.generate = generate
    s.engine = engine
    record_requests(engine, s._final)
    return s, calls, lengths


def request(uuid="clip-a", **overrides):
    return {"prompt_ids": [1, 20, 2],
            "sampling_params": {"max_tokens": 4, "extra_args": {"da": {"mask": False, "layout": {"prompt_len": 7}}}},
            "request_id": uuid, "video_data": [(np.zeros((2, 2, 2, 3), dtype=np.uint8), {"fps": 2})],
            "multi_modal_uuids": {"video": [uuid]}, "expected_prompt_ids": [1, 20, 20, 20, 20, 20, 2],
            "mm_processor_kwargs": {"do_sample_frames": False, "size": {"longest_edge": 768 * 230400}},
            **overrides}


@pytest.mark.parametrize("enabled", [False, True])
def test_engine_video_is_opt_in_and_keeps_rl_context_size(server, monkeypatch, enabled):
    from lookaway.train.video_items import processor_kwargs
    from lookaway.video.frames import FrameConfig
    from lookaway.video.harness import engine_kwargs

    s, _, _ = server
    monkeypatch.setenv("DA_VIDEO_TRAIN", "1" if enabled else "0")
    kw = {"max_model_len": 128}
    s._preprocess_engine_kwargs(kw)
    assert kw["language_model_only"] is (not enabled)
    assert kw["max_model_len"] == 128
    assert kw["async_scheduling"] is False and kw["disable_cascade_attn"] is True
    if enabled:
        fixed = engine_kwargs(FrameConfig())
        for key in ("limit_mm_per_prompt", "mm_processor_cache_gb"):
            assert kw[key] == fixed[key]
        assert kw["mm_processor_kwargs"] == processor_kwargs(s.model_config.processor)
    else:
        assert "limit_mm_per_prompt" not in kw


def test_engine_processor_kwargs_match_installed_training_processor(server, worker_stack):
    from lookaway.train import video_items as VI
    from lookaway.video.prompt import mm_items
    from test_video_train import _case

    s, _, _ = server
    tok, proc, _ = worker_stack
    s.model_config.processor = proc
    kw = {}
    s._preprocess_engine_kwargs(kw)
    expected = VI.processor_kwargs(proc)
    assert kw["mm_processor_kwargs"] == expected
    assert expected["do_sample_frames"] is False
    assert ("cap_pixels_per_frame" in expected) == (
        "cap_pixels_per_frame" in proc.video_processor.valid_kwargs.__annotations__)
    v, _, _, layout = _case(tok, duration_s=2)
    frames, _ = mm_items(v, layout["info"]["clips"])
    pixels = proc.video_processor(
        videos=[f for f, _ in frames], video_metadata=[{k: m[k] for k in VI.META_KEYS} for _, m in frames],
        return_tensors="pt", **kw["mm_processor_kwargs"])
    assert pixels["pixel_values_videos"].numel() > 0


def test_installed_launch_applies_engine_overrides_after_rollout_fields(server, worker_stack, monkeypatch):
    from lookaway.train.video_items import processor_kwargs
    from verl.workers.config import RolloutConfig
    from verl.workers.rollout.vllm_rollout import vllm_async_server as V

    s, _, _ = server
    _, proc, _ = worker_stack
    s.config = RolloutConfig(name="vllm", max_model_len=32768, max_num_batched_tokens=8192,
                             load_format="auto", enable_chunked_prefill=True)
    s.model_config.processor = proc
    s.model_config.local_path, s.model_config.trust_remote_code = "/unused/model", False
    s.node_rank, s.replica_rank, s.nnodes = 0, 0, 1
    s._disaggregation_role = "null"
    monkeypatch.setattr(s, "_should_profile", lambda: False)
    monkeypatch.setattr(s, "_apply_quantization", lambda: (None, {}))
    captured = {}

    class CapturedLaunch(Exception):
        pass

    def capture(args):
        captured.update(args)
        raise CapturedLaunch

    # Stop at the final CLI argument boundary, before any engine or GPU is constructed.
    monkeypatch.setattr(V, "build_cli_args_from_config", capture)
    with pytest.raises(CapturedLaunch):
        asyncio.run(V.vLLMHttpServer.launch_server(s))
    assert captured["max_num_batched_tokens"] == 16384
    assert captured["max_model_len"] == 32768
    assert captured["load_format"] == "auto" and captured["tensor_parallel_size"] == 2
    assert captured["enable_chunked_prefill"] is True
    assert captured["mm_processor_kwargs"] == processor_kwargs(proc)


def test_server_warmup_and_decode_forward_identical_video_and_reserve_expanded_length(server):
    s, calls, lengths = server
    req = request()
    out = asyncio.run(s.generate(**req))
    assert len(calls) == 2 and calls[0][0].endswith(".warm")
    for _, prompt, _ in calls:
        assert prompt["prompt_token_ids"] == req["prompt_ids"]
        assert prompt["multi_modal_data"]["video"] is req["video_data"]
        assert prompt["multi_modal_uuids"] == req["multi_modal_uuids"]
        assert prompt["mm_processor_kwargs"] == req["mm_processor_kwargs"]
    assert lengths == [(7, 1), (7, 4)]
    assert out.token_ids == [5] and out.extra_fields["da_attempts"] == 1
    assert not s.engine._da_video_requests and s._admission.used == 0 and not s._final


def test_server_concurrent_cache_keys_include_video_uuids_and_processor_settings(server):
    s, calls, _ = server
    a, b = request("a"), request("b")
    changed = request("a", mm_processor_kwargs={"do_sample_frames": False, "size": {"longest_edge": 42}})

    async def run():
        await asyncio.gather(s.generate(**a), s.generate(**b), s.generate(**a), s.generate(**changed))

    asyncio.run(run())
    warms = [p for rid, p, _ in calls if rid.endswith(".warm")]
    assert len(warms) == 3
    assert sorted(p["multi_modal_uuids"]["video"][0] for p in warms) == ["a", "a", "b"]
    assert len(calls) == 7 and not s.engine._da_video_requests


@pytest.mark.parametrize("drift", ["all", "decode"])
def test_server_rejects_served_prompt_drift_including_warmup(server, drift):
    s, calls, _ = server
    s.engine.drift = drift
    with pytest.raises(RuntimeError, match="served prompt"):
        asyncio.run(s.generate(**request()))
    assert len(calls) == (1 if drift == "all" else 2)
    assert not s.engine._da_video_requests and s._admission.used == 0
    if drift == "all":
        assert not s._warm


def test_server_rejects_video_without_expansion_or_opt_in(server, monkeypatch):
    s, calls, _ = server
    req = request()
    req.pop("expected_prompt_ids")
    with pytest.raises(ValueError, match="expected_prompt_ids"):
        asyncio.run(s.generate(**req))
    monkeypatch.setenv("DA_VIDEO_TRAIN", "0")
    with pytest.raises(ValueError, match="DA_VIDEO_TRAIN"):
        asyncio.run(s.generate(**request()))
    assert not calls


@pytest.mark.parametrize("uuids", [{}, {"video": []}, {"video": [None]}, {"video": ["a", "b"]}])
def test_server_requires_a_uuid_for_every_clip(server, uuids):
    s, calls, _ = server
    with pytest.raises(ValueError, match="UUID"):
        asyncio.run(s.generate(**request(multi_modal_uuids=uuids)))
    assert not calls


def test_server_requires_video_data_for_expansion_metadata(server):
    s, calls, _ = server
    req = request(video_data=None)
    with pytest.raises(ValueError, match="video_data"):
        asyncio.run(s.generate(**req))
    assert not calls


def test_expanded_context_must_leave_full_guard_budget(server):
    s, calls, _ = server
    s.config.max_model_len = 10
    with pytest.raises(ValueError, match="expanded prompt"):
        asyncio.run(s.generate(**request()))
    assert not calls


def test_expanded_context_checks_max_new_tokens_alias(server):
    s, calls, _ = server
    s.config.max_model_len = 12
    req = request()
    req["sampling_params"]["max_new_tokens"] = 6
    req["sampling_params"].pop("max_tokens")
    with pytest.raises(ValueError, match="expanded prompt"):
        asyncio.run(s.generate(**req))
    assert not calls


@pytest.mark.parametrize("cause", ["preempt", "recompute"])
def test_masked_video_retries_and_keeps_plugin_totals(server, cause):
    s, calls, _ = server
    setattr(s.engine, cause, True)
    req = request()
    req["sampling_params"]["extra_args"]["da"]["mask"] = True
    out = asyncio.run(s.generate(**req))
    assert len(calls) == 3 and out.extra_fields["da_attempts"] == 2
    assert out.extra_fields["da_plugin"] == {"attended": 4, "attended_blocks": 6, "steps": 1}
    assert not s._masked


def test_masked_abort_releases_tracking_and_admission(server):
    s, _, _ = server
    s.engine.abort = "decode"
    req = request()
    req["sampling_params"]["extra_args"]["da"]["mask"] = True
    out = asyncio.run(s.generate(**req))
    assert out.stop_reason == "aborted"
    assert not s._masked and not s._done and not s.engine._da_video_requests
    assert s._admission.used == 0


def test_aborted_warmup_is_not_cached(server):
    s, _, _ = server
    s.engine.abort = "all"
    with pytest.raises(RuntimeError, match="warmup aborted"):
        asyncio.run(s.generate(**request()))
    assert not s._warm and not s.engine._da_video_requests and s._admission.used == 0


def test_cancelled_video_request_releases_tracking_and_admission(server):
    s, calls, _ = server

    async def run():
        s.engine.hold = asyncio.Event()
        task = asyncio.create_task(s.generate(**request()))
        while len(calls) < 2:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(asyncio.wait_for(run(), 5))
    assert not s.engine._da_video_requests and not s._masked and not s._done
    assert s._admission.used == 0


def test_installed_verl_client_forwards_video_request_contract(server, monkeypatch):
    from verl.workers.rollout.llm_server import LLMServerClient

    s, calls, _ = server
    client = object.__new__(LLMServerClient)
    client.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"name": "vllm", "full_determinism": True}}})
    released = []

    async def acquire(*args, **kwargs):
        return "server", NS(generate=NS(remote=s.generate))

    monkeypatch.setattr(client, "_acquire_server", acquire)
    monkeypatch.setattr(client, "_release_server", lambda *args, **kwargs: released.append(args))
    out = asyncio.run(client.generate(**request()))
    assert out.token_ids == [5] and len(released) == 1
    assert all(prompt["multi_modal_uuids"] == {"video": ["clip-a"]} for _, prompt, _ in calls)


def test_video_plugin_flush_is_plain_text_without_dangling_video_tokens(server, monkeypatch):
    import lookaway.train.verl_server as S

    s, calls, _ = server
    s.engine.delay_done = True
    monkeypatch.setattr(S, "FLUSH_AFTER_S", 0)
    req = request()
    req["sampling_params"]["extra_args"]["da"]["mask"] = True
    out = asyncio.run(s.generate(**req))
    flush = next(prompt for rid, prompt, _ in calls if rid.startswith("flush."))
    assert flush == {"prompt_token_ids": [9], "multi_modal_data": {}}
    assert out.extra_fields["da_plugin"]["steps"] == 1
    assert not s._masked and s._flushing.done()


def test_text_server_path_does_not_need_video_opt_in(server, monkeypatch):
    s, calls, lengths = server
    monkeypatch.delenv("DA_VIDEO_TRAIN")
    out = asyncio.run(s.generate([1, 2, 3], {"max_tokens": 4, "extra_args": {"da": {"mask": False}}}, "text"))
    assert out.token_ids == [5] and lengths == [(3, 1), (3, 4)]
    assert all(prompt == {"prompt_token_ids": [1, 2, 3], "multi_modal_data": {}} for _, prompt, _ in calls)


def test_video_warmup_invalidates_on_sleep_and_wake(server, monkeypatch):
    from lookaway.train.verl_server import vLLMHttpServer

    s, calls, _ = server

    async def noop(*args, **kwargs):
        pass

    monkeypatch.setattr(vLLMHttpServer, "sleep", noop)
    monkeypatch.setattr(vLLMHttpServer, "wake_up", noop)

    async def run():
        await s.generate(**request())
        await s.sleep()
        assert not s._warm
        await s.generate(**request())
        await s.wake_up()
        assert not s._warm
        await s.generate(**request())

    asyncio.run(run())
    assert len(calls) == 6


def test_video_agent_submits_collapsed_ids_but_replays_and_returns_expanded(monkeypatch, tmp_path):
    import lookaway.train.verl_agent as A
    import lookaway.train.replay as R
    from lookaway.train import video_items as VI
    from lookaway.rules import get_protocol
    from test_bda_rl import BYTES, EOS
    from verl.workers.rollout.replica import TokenOutput

    monkeypatch.setenv("DA_VIDEO_TRAIN", "1")
    monkeypatch.setenv("DA_INCONSISTENT_LOG", str(tmp_path / "inconsistent.jsonl"))
    submitted, expanded = (7, 20, 9), (7, 20, 20, 20, 9)
    layout = {"prompt_len": len(expanded), "info": {"clips": [(0, 2)]}}
    monkeypatch.setattr(A, "load_arm", lambda _: (NS(masked=True, policy_sha="s", options=(), id="arm"), object()))
    monkeypatch.setattr(R, "video_rendered", lambda *args: (submitted, expanded, layout))
    monkeypatch.setattr(VI, "item", lambda *args: NS(video="video"))
    frames = [(np.zeros((2, 2, 2, 3), dtype=np.uint8), {"fps": 2})]
    monkeypatch.setattr(VI, "clip_items", lambda *args: (frames, ["clip"]))
    monkeypatch.setattr(VI, "processor_kwargs", lambda *args: {"do_sample_frames": False})
    monkeypatch.setattr(A, "token_bytes", lambda *args: BYTES)
    monkeypatch.setattr(A, "settings", lambda *args: ({"mask": True}, None, None))
    monkeypatch.setattr(A, "continuation_stops", lambda *args: {})
    attempts, calls = iter([False, True]), []

    def replay(*args):
        assert args[2] is layout
        return (NS(to_json=lambda: "{}"), {"reads": []}, [False, True, False, False],
                {"guard_consistent": next(attempts), "attended": 7, "attended_block_tokens": 8})

    monkeypatch.setattr(A, "replay", replay)
    monkeypatch.setattr(A, "inconsistency", lambda *args: {"mismatches": []})

    async def generate(**kwargs):
        calls.append(kwargs)
        return TokenOutput(token_ids=[1, 2, 3, EOS], log_probs=[-0.1] * 4, stop_reason="completed", num_preempted=0,
                           extra_fields={"da_kernel_block": 16, "da_attempts": 1,
                                         "da_plugin": {"attended": 2, "attended_blocks": 3}})

    loop = object.__new__(A.DAAgentLoop)
    loop.response_length, loop.family, loop.vocab_size = get_protocol("t2s").max_tokens, "qwen", 256
    loop.tokenizer, loop.processor = NS(decode=lambda *args, **kwargs: "text"), object()
    loop.rollout_config = NS(prompt_length=16)
    loop.server_manager = NS(generate=generate)
    info = {"modality": "video", "source": "toy", "id": "question", "arm": "a", "protocol": "t2s", "a_ref": 42}
    out = asyncio.run(loop.run({"temperature": 1.0}, extra_info=info))
    assert out.prompt_ids == list(expanded) and out.response_mask == [1, 0, 1, 1]
    assert out.extra_fields["da_stats"]["regenerated"] == 1
    for call in calls:
        assert call["prompt_ids"] == list(submitted) and call["expected_prompt_ids"] == list(expanded)
        assert call["video_data"] is frames and call["multi_modal_uuids"] == {"video": ["clip"]}
    assert out.multi_modal_data == {"da_video": {"source": "toy", "video": "video", "clips": [(0, 2)]}}
    json.dumps(out.extra_fields)  # pixel tensors must never enter reward metadata


def test_worker_hooks_are_registered_by_external_module():
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).resolve().parents[1] / "src/lookaway/train/verl_ext.py").read_text())
    assert any(isinstance(n, ast.ImportFrom) and n.module == "video_rollout" for n in ast.walk(tree))


@pytest.fixture
def worker_stack(monkeypatch):
    from test_video import QWEN36
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    if not QWEN36.exists():
        pytest.skip(f"no local model config at {QWEN36}")
    monkeypatch.setenv("DA_VIDEO_TRAIN", "1")
    return (AutoTokenizer.from_pretrained(QWEN36), AutoProcessor.from_pretrained(QWEN36),
            AutoConfig.from_pretrained(QWEN36))


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("fail_reward", [False, True])
def test_actual_worker_postprocessing_keeps_pixels_out_of_rewards_and_pads_mrope(
        worker_stack, monkeypatch, fail_reward, lazy):
    import importlib.util
    from lookaway.train import video_items as VI
    from test_video_train import _case
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, AgentLoopWorker
    from verl.utils.model import extract_multi_modal_inputs
    from lookaway.video.prompt import mm_items

    monkeypatch.setenv("DA_VIDEO_LAZY_INPUTS", "1" if lazy else "0")
    if lazy:
        from lookaway.train import video_transport
        import threading

        monkeypatch.setattr(video_transport, "_cache", video_transport.VideoInputCache())
        describe = video_transport.describe
        event_loop_thread = threading.get_ident()

        def off_loop(*args):
            assert threading.get_ident() != event_loop_thread, "descriptor lock blocks the worker event loop"
            return describe(*args)

        monkeypatch.setattr(video_transport, "describe", off_loop)
    assert importlib.util.find_spec("lookaway.train.video_rollout") is not None, "video worker integration is missing"
    from lookaway.train.video_rollout import install_worker_hooks

    # Restore the stable class hooks after this test, without importing the other FSDP hooks.
    for name in ("_agent_loop_postprocess", "_compute_multi_modal_inputs", "_compute_position_ids"):
        monkeypatch.setattr(AgentLoopWorker, name, getattr(AgentLoopWorker, name))
    install_worker_hooks()
    original_hook = AgentLoopWorker._agent_loop_postprocess
    install_worker_hooks()
    assert AgentLoopWorker._agent_loop_postprocess is original_hook
    tok, proc, cfg = worker_stack
    v, _, served, layout = _case(tok, duration_s=4)

    def clips(source, video, indices):
        frames, uuids = mm_items(v, indices)
        return (frames if video == "a" else [(255 - f, m) for f, m in frames]), uuids

    monkeypatch.setattr(VI, "clip_items", clips)
    vision = VI.vision_inputs
    pixel_calls = []

    def pixels(*args):
        pixel_calls.append(args[2])
        return vision(*args)

    monkeypatch.setattr(VI, "vision_inputs", pixels)
    monkeypatch.setattr(tok, "decode", lambda *a, **k: pytest.fail("worker must not decode expanded video IDs"))
    worker = object.__new__(AgentLoopWorker)
    worker.tokenizer, worker.processor, worker.model_config = tok, proc, NS(hf_config=cfg)
    worker.rollout_config = NS(prompt_length=len(served) + 3, response_length=5)
    worker.mm_processor_kwargs, worker.distillation_enabled = {}, False
    rewards = []

    async def score(data):
        if lazy:
            from lookaway.train.video_rollout import _video_context

            assert set(_video_context.get().pixels) == {"video_grid_thw"}
        rewards.append(data)
        await asyncio.sleep(0)
        if fail_reward:
            raise RuntimeError("reward unavailable")
        return {"reward_score": 1.0, "reward_extra_info": {}}

    worker.reward_loop_worker_handles = [NS(compute_score=NS(remote=score))]
    responses = [tok.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
    assert all(len(response) == 1 for response in responses)
    outputs = [AgentLoopOutput(prompt_ids=list(served), response_ids=response, response_mask=[mask],
                               response_logprobs=[-0.2], metrics={}, extra_fields={"da_spec": "{}"},
                               multi_modal_data={"da_video": {"source": "toy", "video": name,
                                                            "clips": layout["info"]["clips"]}})
               for name, mask, response in zip(("a", "b"), (0, 1), responses, strict=True)]

    async def run():
        async def one(output):
            from lookaway.train.video_rollout import _video_context

            try:
                return await worker._agent_loop_postprocess(
                    output, False, raw_prompt=[], extra_info={"modality": "video"})
            finally:
                assert _video_context.get() is None

        return await asyncio.gather(*(one(output) for output in outputs), return_exceptions=fail_reward)

    results = asyncio.run(run())
    if fail_reward:
        assert all(isinstance(result, RuntimeError) and str(result) == "reward unavailable" for result in results)
        return
    assert sorted(pixel_calls) == ["a", "b"]  # reward postprocessing reuses each request's pixels
    if lazy:
        assert all("pixel_values_videos" not in result.multi_modal_inputs for result in results), (
            "lazy worker still transports pixel tensors")
        from lookaway.train.video_transport import LAZY_VIDEO_KEY, VideoInputCache, materialize

        actor_cache = VideoInputCache()
        transported = [result.multi_modal_inputs for result in results]
        assert all(list(row) == [LAZY_VIDEO_KEY] for row in transported)
        transport_batch = worker._postprocess(results)
        assert all(set(row) == {LAZY_VIDEO_KEY}
                   for row in transport_batch.non_tensor_batch["multi_modal_inputs"])
        json.dumps(transport_batch.non_tensor_batch["multi_modal_inputs"].tolist())
        for result in results:
            result.multi_modal_inputs = materialize(proc, result.multi_modal_inputs, cache=actor_cache)
        assert sorted(pixel_calls) == ["a", "a", "b", "b"]  # separate worker/actor caches
    for result, mask, response in zip(results, (0, 1), responses, strict=True):
        assert result.position_ids.shape == (1, 4, len(served) + 8)
        valid = result.attention_mask[0].bool()
        assert valid.tolist() == [False] * 3 + [True] * (len(served) + 1) + [False] * 4
        expected = VI.rope_positions(Qwen3_5Model, cfg, [*served, *response],
                                     result.multi_modal_inputs["video_grid_thw"], cfg.video_token_id)
        assert torch.equal(result.position_ids[0, 0, valid], torch.arange(len(served) + 1))
        assert torch.equal(result.position_ids[0, 1:, valid], expected)
        assert not result.position_ids[:, :, ~valid].any()
        assert result.response_mask.tolist() == [[mask, 0, 0, 0, 0]]
        assert set(result.multi_modal_inputs) == {"pixel_values_videos", "video_grid_thw"}
        eager = vision(proc, "toy", "a" if mask == 0 else "b", layout["info"]["clips"])
        for key, value in eager.items():
            assert torch.equal(result.multi_modal_inputs[key], value)
            assert result.multi_modal_inputs[key].dtype == value.dtype
        json.dumps(result.extra_fields)
    assert len(rewards) == 2
    for reward in rewards:
        assert "multi_modal_inputs" not in reward.non_tensor_batch
        json.dumps(reward.non_tensor_batch["tool_extra_fields"].tolist())
    batch = worker._postprocess(results)
    assert batch.batch["position_ids"].shape == (2, 4, len(served) + 8)
    vis = extract_multi_modal_inputs(batch.non_tensor_batch["multi_modal_inputs"])
    assert torch.equal(vis["pixel_values_videos"], torch.cat([
        result.multi_modal_inputs["pixel_values_videos"] for result in results]))
    assert not torch.equal(results[0].multi_modal_inputs["pixel_values_videos"],
                           results[1].multi_modal_inputs["pixel_values_videos"])


@pytest.mark.parametrize("data", [
    {"da_video": None},
    {"da_video": {}},
    {"da_video": {"source": "toy", "video": "a", "clips": [[0, 2]]}, "images": [object()]},
])
def test_lazy_worker_rejects_malformed_or_mixed_video_descriptors(monkeypatch, data):
    from lookaway.train.video_rollout import install_worker_hooks
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

    for name in ("_agent_loop_postprocess", "_compute_multi_modal_inputs", "_compute_position_ids"):
        monkeypatch.setattr(AgentLoopWorker, name, getattr(AgentLoopWorker, name))
    install_worker_hooks()
    monkeypatch.setenv("DA_VIDEO_TRAIN", "1")
    monkeypatch.setenv("DA_VIDEO_LAZY_INPUTS", "1")
    worker = object.__new__(AgentLoopWorker)
    worker.processor = object()
    worker.model_config = NS(hf_config=NS(model_type="qwen3_5"))
    worker.rollout_config = NS(prompt_length=8, response_length=8)
    output = NS(multi_modal_data=data, prompt_ids=[1], response_ids=[2])
    with pytest.raises(ValueError, match="descriptor"):
        asyncio.run(worker._agent_loop_postprocess(output, False, raw_prompt=[]))

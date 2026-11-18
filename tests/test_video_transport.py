"""CPU transport contracts, including the installed verl packing boundary."""
import copy
import importlib
import importlib.util
import json
import multiprocessing
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def transport(monkeypatch):
    assert importlib.util.find_spec("lookaway.train.video_transport") is not None, "lazy transport module is missing"
    module = importlib.import_module("lookaway.train.video_transport")
    monkeypatch.setenv("DA_VIDEO_TRAIN", "1")
    monkeypatch.setenv("DA_VIDEO_LAZY_INPUTS", "1")
    monkeypatch.setattr(module, "_cache", module.VideoInputCache())
    return module


class VideoProcessor:
    def __init__(self, scale=1):
        self.scale = scale
        self.valid_kwargs = NS(__annotations__={})

    def to_dict(self):
        return {"scale": self.scale, "image_mean": (0.5, 0.5, 0.5)}


@pytest.fixture
def pixels(monkeypatch):
    from lookaway.train import video_items as VI

    calls = []
    state = NS(active=0, peak=0, fail=False)
    lock = threading.Lock()

    def vision(processor, source, video, clips):
        with lock:
            state.active += 1
            state.peak = max(state.peak, state.active)
            calls.append((source, video, copy.deepcopy(clips)))
        try:
            time.sleep(0.005)
            if state.fail:
                raise RuntimeError("processor failed")
            value = sum(map(ord, source + video)) * processor.video_processor.scale
            grid = torch.tensor([[(b - a) // 2, 2, 2] for a, b in clips], dtype=torch.int64)
            count = int(grid.prod(dim=1).sum())
            return {"pixel_values_videos": torch.arange(count * 3, dtype=torch.float32).reshape(count, 3) + value,
                    "video_grid_thw": grid}
        finally:
            with lock:
                state.active -= 1

    monkeypatch.setattr(VI, "vision_inputs", vision)
    return NS(processor=NS(video_processor=VideoProcessor()), vision=vision, calls=calls, state=state)


def descriptor(transport, pixels, **kwargs):
    return transport.describe(pixels.processor, kwargs.get("source", "toy"), kwargs.get("video", "a"),
                              kwargs.get("clips", [(0, 2)]))


def assert_pixels(actual, expected):
    assert set(actual) == set(expected) == {"pixel_values_videos", "video_grid_thw"}
    for key in actual:
        assert actual[key].device.type == "cpu"
        assert actual[key].dtype == expected[key].dtype
        assert torch.equal(actual[key], expected[key])


def test_descriptor_is_small_immutable_serializable_and_pixels_are_exact(transport, pixels):
    clips = [[0, 2], [2, 6]]
    row = descriptor(transport, pixels, clips=clips)
    assert list(row) == [transport.LAZY_VIDEO_KEY]
    assert isinstance(row[transport.LAZY_VIDEO_KEY], str)
    assert len(pickle.dumps(row)) < 4096
    clips[0][1] = 200
    expected = pixels.vision(pixels.processor, "toy", "a", [(0, 2), (2, 6)])
    got = transport.materialize(pixels.processor, pickle.loads(pickle.dumps(row)))
    assert_pixels(got, expected)
    assert json.loads(row[transport.LAZY_VIDEO_KEY])["clips"] == [[0, 2], [2, 6]]


def test_cache_deduplicates_eight_rollouts_and_never_exposes_mutable_storage(transport, pixels):
    cache = transport.VideoInputCache(max_bytes=4096, max_entries=4)
    row = descriptor(transport, pixels)
    outputs = [transport.materialize(pixels.processor, row, cache=cache) for _ in range(8)]
    assert len(pixels.calls) == 1
    expected = {key: value.clone() for key, value in outputs[1].items()}
    outputs[0]["pixel_values_videos"].zero_()
    outputs[0]["video_grid_thw"].zero_()
    outputs[0].clear()
    assert_pixels(transport.materialize(pixels.processor, row, cache=cache), expected)
    assert len({out["pixel_values_videos"].data_ptr() for out in outputs[1:]}) == 7
    assert cache.nbytes == 72 and len(cache) == 1


def test_identity_covers_video_source_clips_processor_and_frames(transport, pixels, monkeypatch):
    from lookaway.train import video_items as VI

    cache = transport.VideoInputCache(max_bytes=4096)
    rows = [descriptor(transport, pixels), descriptor(transport, pixels, source="other"),
            descriptor(transport, pixels, video="b"), descriptor(transport, pixels, clips=[(2, 4)])]
    assert len({row[transport.LAZY_VIDEO_KEY] for row in rows}) == len(rows)
    for row in rows:
        transport.materialize(pixels.processor, row, cache=cache)
    pixels.processor.video_processor.scale = 2
    changed = descriptor(transport, pixels)
    assert changed != rows[0]
    with pytest.raises(ValueError, match="processor"):
        transport.materialize(pixels.processor, rows[0], cache=cache)
    transport.materialize(pixels.processor, changed, cache=cache)
    monkeypatch.setattr(VI, "FRAMES", "f32-fps1-px1024")
    assert descriptor(transport, pixels) != changed
    with pytest.raises(ValueError, match="frame"):
        transport.materialize(pixels.processor, changed, cache=cache)
    assert len(pixels.calls) == 5


def test_effective_processor_kwargs_are_part_of_identity(transport, pixels, monkeypatch):
    from lookaway.train import video_items as VI

    old = descriptor(transport, pixels)
    monkeypatch.setattr(VI, "processor_kwargs", lambda _: {"do_sample_frames": False, "size": {"longest_edge": 32}})
    assert old != descriptor(transport, pixels)
    with pytest.raises(ValueError, match="processor"):
        transport.materialize(pixels.processor, old)
    assert not pixels.calls


@pytest.mark.parametrize(("max_bytes", "max_entries"), [(144, 4), (4096, 2)])
def test_cache_lru_is_bounded_by_bytes_and_count(transport, pixels, max_bytes, max_entries):
    cache = transport.VideoInputCache(max_bytes=max_bytes, max_entries=max_entries)
    rows = [descriptor(transport, pixels, video=v) for v in ("a", "b", "c")]
    for index in (0, 1, 0, 2, 0, 1):
        transport.materialize(pixels.processor, rows[index], cache=cache)
        assert cache.nbytes <= max_bytes and len(cache) <= max_entries
    assert [call[1] for call in pixels.calls] == ["a", "b", "c", "b"]
    cache.clear()
    assert len(cache) == 0 and cache.nbytes == 0


@pytest.mark.parametrize("max_bytes", [0, 71])
def test_oversized_inputs_are_not_retained(transport, pixels, max_bytes):
    cache = transport.VideoInputCache(max_bytes=max_bytes)
    row = descriptor(transport, pixels)
    for _ in range(2):
        transport.materialize(pixels.processor, row, cache=cache)
    assert len(pixels.calls) == 2 and cache.nbytes == len(cache) == 0


def test_concurrent_cache_misses_are_single_flight_and_processor_is_serial(transport, pixels):
    cache = transport.VideoInputCache(max_bytes=4096)
    rows = [descriptor(transport, pixels, video=v) for v in ("a", "b")]

    def run(index):
        return transport.materialize(pixels.processor, rows[index % 2], cache=cache)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(run, range(16)))
    assert len(pixels.calls) == 2 and pixels.state.peak == 1
    for i, result in enumerate(results):
        assert_pixels(result, results[i % 2])


def test_failed_load_is_not_cached_and_lock_is_released(transport, pixels):
    cache = transport.VideoInputCache(max_bytes=4096)
    row = descriptor(transport, pixels)
    pixels.state.fail = True
    with pytest.raises(RuntimeError, match="processor failed"):
        transport.materialize(pixels.processor, row, cache=cache)
    assert cache.nbytes == len(cache) == 0
    pixels.state.fail = False
    transport.materialize(pixels.processor, row, cache=cache)
    assert len(pixels.calls) == 2


@pytest.mark.parametrize(("name", "value"), [
    ("DA_VIDEO_TRAIN", None), ("DA_VIDEO_TRAIN", "0"),
    ("DA_VIDEO_LAZY_INPUTS", None), ("DA_VIDEO_LAZY_INPUTS", "0"), ("DA_VIDEO_LAZY_INPUTS", "true"),
])
def test_descriptors_fail_closed_without_exact_opt_in(transport, pixels, monkeypatch, name, value):
    row = descriptor(transport, pixels)
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        transport.materialize(pixels.processor, row)
    with pytest.raises(ValueError, match=name):
        descriptor(transport, pixels)
    assert not pixels.calls


def test_eager_text_and_video_remain_noops_without_opt_in(transport, pixels, monkeypatch):
    monkeypatch.delenv("DA_VIDEO_TRAIN")
    monkeypatch.delenv("DA_VIDEO_LAZY_INPUTS")
    for row in (None, {}, {"pixel_values_videos": torch.ones(1), "video_grid_thw": torch.ones(1)}):
        assert transport.materialize(None, row) is row
    assert transport.lazy_inputs_enabled() is False


@pytest.mark.parametrize("mutation", [
    lambda row, key: row.update({key: "{"}),
    lambda row, key: row.update({key: "{}"}),
    lambda row, key: row.update({key: "null"}),
    lambda row, key: row.update({key: "x" * 65537}),
    lambda row, key: row.update({key: {"source": "toy"}}),
    lambda row, key: row.update(pixel_values_videos=torch.zeros(1)),
    lambda row, key: row.update({key: row[key].replace('"version":1', '"version":2')}),
    lambda row, key: row.update({key: row[key].replace('"source":"toy"', '"source":"other"')}),
    lambda row, key: row.update({key: row[key].replace('"clips":[[0,2]]', '"clips":[[0,3]]')}),
])
def test_malformed_descriptors_fail_before_processor(transport, pixels, mutation):
    row = descriptor(transport, pixels)
    mutation(row, transport.LAZY_VIDEO_KEY)
    with pytest.raises(ValueError, match="descriptor"):
        transport.materialize(pixels.processor, row)
    assert not pixels.calls


@pytest.mark.parametrize("clips", [[], [(0, 0)], [(-2, 2)], [(0, 3)], [(False, 2)], [(0, 2, 4)]])
def test_invalid_clip_plans_are_rejected(transport, pixels, clips):
    with pytest.raises(ValueError, match="clip"):
        descriptor(transport, pixels, clips=clips)


def test_missing_processor_is_rejected(transport, pixels):
    row = descriptor(transport, pixels)
    with pytest.raises(ValueError, match="processor"):
        transport.materialize(None, row)


@pytest.mark.parametrize("dynamic", [False, True])
def test_installed_tensordict_reordering_materializes_mixed_rows_before_cat(transport, pixels, dynamic):
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.utils.model import extract_multi_modal_inputs
    from verl.workers.engine.utils import prepare_micro_batches

    lazy = [descriptor(transport, pixels, video=v) for v in ("a", "b")]
    eager = [pixels.vision(pixels.processor, "toy", v, [(0, 2)]) for v in ("a", "b")]
    rows = [lazy[0], None, lazy[1], {}, lazy[0], eager[1]]
    expected = [eager[0], None, eager[1], {}, eager[0], eager[1]]
    ids = torch.nested.as_nested_tensor([torch.arange(n) for n in (7, 3, 11, 2, 5, 4)], layout=torch.jagged)
    batch = TensorDict({"input_ids": ids, "row_id": torch.arange(6)}, batch_size=[6])
    tu.assign_non_tensor_stack(batch, "multi_modal_inputs", rows)
    batch = tu.index_select_tensor_dict(batch, [2, 3, 0, 5, 1, 4])
    tu.assign_non_tensor(batch, use_dynamic_bsz=dynamic, micro_batch_size_per_gpu=2,
                         max_token_len_per_gpu=12)
    micro_batches, _ = prepare_micro_batches(batch)
    for micro in micro_batches:
        row_ids = micro["row_id"].tolist()
        before = tu.get(micro, "multi_modal_inputs")
        actual_rows = [transport.materialize(pixels.processor, row) for row in pickle.loads(pickle.dumps(before))]
        tu.assign_non_tensor_stack(micro, "multi_modal_inputs", actual_rows)
        actual = extract_multi_modal_inputs(micro.get("multi_modal_inputs"))
        want = extract_multi_modal_inputs([expected[index] for index in row_ids])
        if want:
            assert_pixels(actual, want)
        else:
            assert actual == {}
        assert all(row is None or transport.LAZY_VIDEO_KEY not in row
                   for row in tu.get(micro, "multi_modal_inputs"))
    assert rows[0] == lazy[0] and len(rows) == 6


def test_worker_grid_only_does_not_return_pixels_and_reuses_full_cache(transport, pixels):
    cache = transport.VideoInputCache()
    row = descriptor(transport, pixels)
    grid = transport.materialize(pixels.processor, row, cache=cache, grid_only=True)
    assert set(grid) == {"video_grid_thw"}
    grid["video_grid_thw"].zero_()
    full = transport.materialize(pixels.processor, row, cache=cache)
    assert full["video_grid_thw"].tolist() == [[1, 2, 2]]
    assert len(pixels.calls) == 1


def test_processor_configuration_mutation_during_load_is_rejected(transport, pixels, monkeypatch):
    from lookaway.train import video_items as VI

    cache = transport.VideoInputCache()
    row = descriptor(transport, pixels)

    def changed(*args):
        result = pixels.vision(*args)
        pixels.processor.video_processor.scale = 3
        return result

    monkeypatch.setattr(VI, "vision_inputs", changed)
    with pytest.raises(ValueError, match="processor configuration"):
        transport.materialize(pixels.processor, row, cache=cache)
    assert len(cache) == cache.nbytes == 0


def test_equivalent_processor_objects_share_content_cache(transport, pixels):
    cache = transport.VideoInputCache()
    row = descriptor(transport, pixels)
    expected = transport.materialize(pixels.processor, row, cache=cache)
    other = NS(video_processor=VideoProcessor())
    assert_pixels(transport.materialize(other, row, cache=cache), expected)
    assert len(pixels.calls) == 1


@pytest.mark.parametrize("bad", [
    lambda good: {**good, "unexpected": torch.ones(1)},
    lambda good: {**good, "pixel_values_videos": good["pixel_values_videos"][:-1]},
    lambda good: {**good, "video_grid_thw": good["video_grid_thw"].float()},
    lambda good: {**good, "pixel_values_videos": torch.empty(good["pixel_values_videos"].shape, device="meta")},
])
def test_invalid_processor_outputs_never_enter_cache(transport, pixels, monkeypatch, bad):
    from lookaway.train import video_items as VI

    cache = transport.VideoInputCache()
    row = descriptor(transport, pixels)
    monkeypatch.setattr(VI, "vision_inputs", lambda *args: bad(pixels.vision(*args)))
    with pytest.raises(ValueError, match="processor|CPU"):
        transport.materialize(pixels.processor, row, cache=cache)
    assert len(cache) == cache.nbytes == 0


def test_fork_discards_parent_cache_and_inherited_processor_lock(transport, pixels):
    from lookaway.train import video_items as VI

    row = descriptor(transport, pixels)
    transport.materialize(pixels.processor, row)
    assert len(transport._cache) == 1
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe(duplex=False)

    def run():
        child.send((len(transport._cache), transport._cache.nbytes))
        transport.materialize(pixels.processor, row)
        child.send(len(transport._cache))
        child.close()

    with VI._lock:
        process = context.Process(target=run)
        process.start()
        child.close()
    try:
        assert parent.poll(5), "fork retained a locked cache"
        assert parent.recv() == (0, 0)
        assert parent.poll(5), "fork retained the parent processor lock"
        assert parent.recv() == 1
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        parent.close()
    assert len(transport._cache) == 1 and len(pixels.calls) == 1


def test_exact_installed_prepare_boundary_preserves_inputs_without_loss_metadata(transport, pixels):
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    engine = object.__new__(FSDPEngineWithLMHead)
    engine.pad_to_length, engine.use_ulysses_sp = False, False
    engine.model_config = NS(processor=pixels.processor)
    sequences = [torch.arange(n) for n in (5, 3, 7)]
    ids = tu.nested_tensor_from_tensor_list(sequences)
    positions = tu.nested_tensor_from_tensor_list([x.repeat(4, 1) for x in sequences], ragged_idx=2)
    data = TensorDict({"input_ids": ids, "position_ids": positions}, batch_size=[3])
    tu.assign_non_tensor(data, temperature=1.0)
    rows = [descriptor(transport, pixels, video="a"), None, descriptor(transport, pixels, video="b")]
    tu.assign_non_tensor_stack(data, "multi_modal_inputs", rows)
    eager = data.copy()
    eager_rows = [pixels.vision(pixels.processor, "toy", "a", [(0, 2)]), None,
                  pixels.vision(pixels.processor, "toy", "b", [(0, 2)])]
    tu.assign_non_tensor_stack(eager, "multi_modal_inputs", eager_rows)
    expected, expected_args = engine.prepare_model_inputs(eager)

    # Match forward_step's local microbatch and the proposed main-owned wrapper.
    micro = data.copy()
    prepare = micro.copy()
    tu.assign_non_tensor_stack(prepare, "multi_modal_inputs", [
        transport.materialize(engine.model_config.processor, row) for row in tu.get(micro, "multi_modal_inputs")])
    micro.pop("multi_modal_inputs")
    actual, actual_args = engine.prepare_model_inputs(prepare)
    assert "multi_modal_inputs" not in micro  # this is what the loss receives
    assert tu.get(data, "multi_modal_inputs") == rows  # full batch stays descriptor-only
    assert actual.keys() == expected.keys() and actual_args.keys() == expected_args.keys()
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(actual[key], value)
            assert actual[key].dtype == value.dtype
        else:
            assert actual[key] == value
    for key, value in expected_args.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(actual_args[key], value)
        else:
            assert actual_args[key] == value


def test_actual_da_engine_hook_resolves_descriptors_and_preserves_parent(transport, pixels):
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    import lookaway.train.verl_ext  # noqa: F401

    engine = object.__new__(FSDPEngineWithLMHead)
    engine.pad_to_length, engine.use_ulysses_sp = False, False
    engine.model_config = NS(processor=pixels.processor, hf_config=NS(model_type="qwen3_5"))
    seq = [torch.arange(5), torch.arange(3)]
    parent = TensorDict({
        "input_ids": tu.nested_tensor_from_tensor_list(seq),
        "position_ids": tu.nested_tensor_from_tensor_list([x.repeat(4, 1) for x in seq], ragged_idx=2),
    }, batch_size=[2])
    tu.assign_non_tensor(parent, temperature=1.0)
    rows = [descriptor(transport, pixels), None]
    tu.assign_non_tensor_stack(parent, "multi_modal_inputs", rows)
    local = parent.copy()
    inputs, _ = engine.prepare_model_inputs(local)
    expected = pixels.vision(pixels.processor, "toy", "a", [(0, 2)])
    assert set(expected) <= inputs.keys()
    for key, value in expected.items():
        assert torch.equal(inputs[key], value)
    assert "multi_modal_inputs" not in local
    assert tu.get(parent, "multi_modal_inputs") == rows


@pytest.fixture
def actual_forward(transport, pixels, monkeypatch):
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp import transformer_impl as engine_module
    import lookaway.train.verl_ext  # noqa: F401

    monkeypatch.setattr(engine_module, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(engine_module, "get_device_name", lambda: "cpu")
    engine = object.__new__(engine_module.FSDPEngineWithLMHead)
    engine.pad_to_length, engine.use_ulysses_sp = False, False
    engine._autocast_dtype = torch.float32
    engine.model_config = NS(processor=pixels.processor, hf_config=NS(model_type="qwen3_5"))
    seq = [torch.arange(5), torch.arange(3)]
    parent = TensorDict({
        "input_ids": tu.nested_tensor_from_tensor_list(seq),
        "position_ids": tu.nested_tensor_from_tensor_list([x.repeat(4, 1) for x in seq], ragged_idx=2),
    }, batch_size=[2], device="cpu")
    tu.assign_non_tensor(parent, temperature=1.0)
    tu.assign_non_tensor_stack(parent, "multi_modal_inputs", [descriptor(transport, pixels), None])
    # Exercise TensorDict's actual no-op transfer, which cannot protect the parent.
    assert parent.to(engine_module.get_device_id()) is parent
    snapshot = parent.clone()
    expected_pixels = pixels.vision(pixels.processor, "toy", "a", [(0, 2)])
    packed_ids = torch.cat(seq).unsqueeze(0)
    packed_positions = torch.cat([x.repeat(4, 1) for x in seq], dim=1).unsqueeze(1)
    state = NS(calls=[], fail_at=None, output_batch=None, loss_batches=[])

    def reached(stage):
        state.calls.append(stage)
        if state.fail_at == stage:
            raise RuntimeError(f"{stage} failed")

    def module(**inputs):
        assert set(inputs) == {
            "input_ids", "attention_mask", "position_ids", "pixel_values_videos", "video_grid_thw", "use_cache",
        }
        assert inputs["attention_mask"] is None and inputs["use_cache"] is False
        assert torch.equal(inputs["input_ids"], packed_ids)
        assert torch.equal(inputs["position_ids"], packed_positions)
        assert_pixels({key: inputs[key] for key in expected_pixels}, expected_pixels)
        reached("module")
        return torch.tensor(2.0, requires_grad=True)

    def prepare_outputs(*, output, output_args, micro_batch, logits_processor_func):
        assert "multi_modal_inputs" not in micro_batch
        assert transport.LAZY_VIDEO_KEY not in micro_batch
        assert logits_processor_func is loss
        assert output_args["pad_size"] == 0
        state.output_batch = micro_batch
        reached("outputs")
        return {"log_probs": output}

    def loss(*, model_output, data, dp_group):
        assert data is state.output_batch
        assert "multi_modal_inputs" not in data and transport.LAZY_VIDEO_KEY not in data
        assert set(model_output) == {"log_probs"} and dp_group is None
        state.loss_batches.append(data)
        reached("loss")
        return model_output["log_probs"].square(), {"cpu": 1}

    def assert_parent():
        assert set(parent.keys()) == set(snapshot.keys()), "forward modified parent keys"
        tu.assert_tensordict_eq(parent, snapshot)

    def run():
        value, result = engine.forward_step(parent, loss_function=loss, forward_only=False)
        assert value.item() == result["loss"] == 4.0
        assert result["metrics"] == {"cpu": 1}
        assert not result["model_output"]["log_probs"].requires_grad

    engine.module = module
    engine.prepare_model_outputs = prepare_outputs
    engine.get_data_parallel_group = lambda: None
    return NS(engine=engine, parent=parent, state=state, run=run, assert_parent=assert_parent)


def test_actual_da_forward_preserves_same_device_parent_and_strips_loss_metadata(actual_forward):
    case = actual_forward
    for _ in range(2):
        case.run()
        case.assert_parent()
    assert case.state.calls == ["module", "outputs", "loss"] * 2
    assert all(batch is not case.parent for batch in case.state.loss_batches)
    assert case.state.loss_batches[0] is not case.state.loss_batches[1]


@pytest.mark.parametrize("stage", ["module", "outputs", "loss"])
def test_actual_da_forward_preserves_parent_on_failure(actual_forward, stage):
    case = actual_forward
    case.state.fail_at = stage
    with pytest.raises(RuntimeError, match=f"^{stage} failed$"):
        case.run()
    case.assert_parent()
    stages = ["module", "outputs", "loss"]
    assert case.state.calls == stages[:stages.index(stage) + 1]
    case.state.fail_at = None
    case.run()
    case.assert_parent()
    assert case.state.calls[-3:] == stages


@pytest.mark.parametrize("stage", [None, "module", "outputs", "loss"],
                         ids=["success", "module-failure", "outputs-failure", "loss-failure"])
def test_actual_da_forward_negative_control_without_copy(actual_forward, monkeypatch, stage):
    from inspect import getclosurevars
    from types import MethodType

    case = actual_forward
    forward = type(case.engine).forward_step
    base_forward = getclosurevars(forward).nonlocals["base_forward"]
    assert base_forward.__module__ == "verl.workers.engine.fsdp.transformer_impl"
    # Bypass only the copy wrapper on this test instance; keep the real prepare hook.
    with monkeypatch.context() as patch:
        patch.setattr(case.engine, "forward_step", MethodType(base_forward, case.engine))
        case.state.fail_at = stage
        if stage is None:
            case.run()
        else:
            with pytest.raises(RuntimeError, match=f"^{stage} failed$"):
                case.run()
        assert "multi_modal_inputs" not in case.parent
        with pytest.raises(AssertionError, match="forward modified parent keys"):
            case.assert_parent()
    assert case.engine.forward_step.__func__ is forward

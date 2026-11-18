import importlib
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def head():
    assert importlib.util.find_spec("lookaway.train.video_response_head"), "response-head helper missing"
    return importlib.import_module("lookaway.train.video_response_head")


def specs():
    return [{"prompt_len": 5, "num_response": 3}, {"prompt_len": 4, "num_response": 2}]


def test_prediction_positions_include_first_response_exclude_last_input_and_padding(head):
    assert head.local_positions(specs(), [8, 6], 14, 1, 0) == [4, 5, 6, 11, 12]
    assert head.local_positions(specs(), [8, 6], 16, 2, 0) == [4, 5, 6]
    assert head.local_positions(specs(), [8, 6], 16, 2, 1) == [3, 4]
    assert head.local_positions([{"prompt_len": 10, "num_response": 2}], [12], 12, 2, 0) == []


@pytest.mark.parametrize("lengths,total,sp,rank", [
    ([7, 6], 14, 1, 0), ([8, 6], 13, 1, 0), ([8, 6], 15, 2, 0), ([8, 6], 16, 2, 2),
    ([8], 16, 2, 0),
])
def test_invalid_packing_is_rejected(head, lengths, total, sp, rank):
    with pytest.raises(ValueError):
        head.local_positions(specs(), lengths, total, sp, rank)


def dense(hidden, weight, labels, temperature=1.0):
    logits = hidden @ weight.T / temperature
    probs = logits.softmax(-1)
    return logits.log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1), -(probs * logits.log_softmax(-1)).sum(-1)


@pytest.mark.parametrize("positions", [[1, 3, 6], [], list(range(8))])
@pytest.mark.parametrize("entropy_coef", [0.0, 0.02])
def test_selected_head_preserves_requested_outputs_and_gradients(head, positions, entropy_coef):
    torch.manual_seed(19)
    hidden = torch.randn(1, 8, 5, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(11, 5, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(0, 11, (1, 8))
    reference = dense(hidden, weight, labels, .7)
    mask = torch.zeros(1, 8, dtype=torch.float64)
    mask[:, positions] = 1
    loss = ((reference[0] + entropy_coef * reference[1]) * mask).sum()
    expected_grad = torch.autograd.grad(loss, (hidden, weight))
    calls = []

    def original(h, w, ids, t):
        calls.append(h.shape[1])
        return dense(h, w, ids, t)

    actual = head.select_head(original, hidden, weight, labels, .7, positions)
    actual_grad = torch.autograd.grad(((actual[0] + entropy_coef * actual[1]) * mask).sum(), (hidden, weight))
    assert actual[0].shape == reference[0].shape
    assert actual[1].shape == reference[1].shape
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a[:, positions], b[:, positions], check_dtype=bool(positions))
        assert torch.equal(a[:, mask[0] == 0], torch.zeros_like(a[:, mask[0] == 0]))
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    assert calls == ([8] if positions else [])
    if not positions:
        assert actual[0].dtype == torch.float32


def test_scope_is_restored_on_exception(head):
    assert head.current_selection() is None
    with head.selection_scope([1, 2], 4):
        assert head.current_selection() == ([1, 2], 4)
        with pytest.raises(RuntimeError):
            with head.selection_scope([], 4):
                raise RuntimeError("inner")
        assert head.current_selection() == ([1, 2], 4)
    assert head.current_selection() is None


def test_selected_head_keeps_original_chunk_rows_and_last_partial_chunk(head):
    hidden = torch.arange(1640., dtype=torch.float64).reshape(1, 1640, 1).requires_grad_()
    weight = torch.ones(2, 1, dtype=torch.float64, requires_grad=True)
    labels = torch.zeros(1, 1640, dtype=torch.long)
    calls = []

    def original(h, w, ids, temperature):
        calls.append(h.detach().clone())
        return dense(h, w, ids, temperature)

    lp, entropy = head.select_head(original, hidden, weight, labels, 1., [15, 1599])
    expected = torch.cat((hidden[:, :512], hidden[:, 1536:]), dim=1)
    torch.testing.assert_close(calls[0], expected)
    assert torch.count_nonzero(lp).item() == 2
    (lp.sum() + .02 * entropy.sum()).backward()
    assert torch.isfinite(hidden.grad).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("size,chunk,positions", [
    (37, 8, [1, 3, 25, 36]), (37, 8, [36]), (37, 8, []),
    (37, 8, list(range(37))), (41, 7, [0, 17, 18, 39]),
])
def test_installed_torch_head_preserves_chunked_outputs_and_nonzero_gradients(
        head, monkeypatch, dtype, size, chunk, positions):
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    monkeypatch.delenv("DA_VIDEO_RESPONSE_HEAD", raising=False)
    torch.manual_seed(731)
    hidden = torch.randn(1, size, 16, dtype=dtype).requires_grad_()
    weight = torch.randn(29, 16, dtype=dtype).requires_grad_()
    labels = torch.randint(0, 29, (1, size))
    factors = torch.randn(1, len(positions), dtype=torch.float32)
    module = FusedLinearForPPO(chunk_size=chunk)
    lp, entropy = module(hidden, weight, labels, .7)
    reference = (lp[:, positions].detach(), entropy[:, positions].detach())
    ((lp[:, positions] + .02 * entropy[:, positions]) * factors).sum().backward()
    gradients = (hidden.grad.clone(), weight.grad.clone())
    hidden.grad = weight.grad = None
    lp, entropy = head.select_head(module.forward, hidden, weight, labels, .7, positions, chunk)
    ((lp[:, positions] + .02 * entropy[:, positions]) * factors).sum().backward()
    for actual, expected in zip((lp[:, positions], entropy[:, positions]), reference):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_dtype=bool(positions))
    for actual, expected in zip((hidden.grad, weight.grad), gradients):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    unselected = sorted(set(range(size)) - set(positions))
    assert torch.count_nonzero(hidden.grad[:, unselected]) == 0
    if positions:
        assert torch.count_nonzero(hidden.grad[:, positions]) > 0


def test_patch_leaves_unscoped_and_disabled_head_unchanged(head, monkeypatch):
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    calls = []
    def original(self, hidden_states, vocab_weights, input_ids, temperature=1.0):
        calls.append(hidden_states.shape[1])
        return dense(hidden_states, vocab_weights, input_ids, temperature)
    monkeypatch.setattr(FusedLinearForPPO, "forward", original)
    head.install()
    h, w, ids = torch.randn(1, 6, 4), torch.randn(7, 4), torch.zeros(1, 6, dtype=torch.long)
    module = FusedLinearForPPO()
    reference = module(h, w, ids)
    monkeypatch.setenv("DA_VIDEO_RESPONSE_HEAD", "1")
    monkeypatch.setenv("DA_VIDEO_TRAIN", "1")
    assert torch.equal(module(h, w, ids)[0], reference[0])
    with head.selection_scope([4], 6):
        actual = module(h, w, ids)
        torch.testing.assert_close(actual[0][:, 4], reference[0][:, 4])
        monkeypatch.delenv("DA_VIDEO_RESPONSE_HEAD")
        assert torch.equal(module(h, w, ids)[0], reference[0])
    assert calls == [6, 6, 6, 6]


def test_engine_scope_uses_da_specs_and_sp_rank(head):
    engine = SimpleNamespace(use_ulysses_sp=True, ulysses_sequence_parallel_size=2,
                             model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5")),
                             _get_packed_pad_size=lambda total: 2)
    assert head.engine_selection(engine, specs(), [8, 6], rank=1) == ([3, 4], 8)


def test_actual_engine_forward_scopes_head_and_resets_on_failure(head, monkeypatch):
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp import transformer_impl as module
    import lookaway.train.verl_ext  # noqa: F401

    monkeypatch.setenv("DA_VIDEO_RESPONSE_HEAD", "1")
    monkeypatch.setenv("DA_VIDEO_TRAIN", "1")
    monkeypatch.setattr(module, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(module, "get_device_id", lambda: "cpu")
    engine = object.__new__(module.FSDPEngineWithLMHead)
    engine.use_ulysses_sp, engine.pad_to_length = False, False
    engine._autocast_dtype = torch.float32
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5"))
    data = TensorDict({"input_ids": tu.nested_tensor_from_tensor_list([torch.arange(8), torch.arange(6)]),
                      "responses": tu.nested_tensor_from_tensor_list([torch.arange(3), torch.arange(2)])},
                     batch_size=[2])
    tu.assign_non_tensor_stack(data, "da_spec", specs())
    tu.assign_non_tensor(data, use_fused_kernels=True)
    engine.prepare_model_inputs = lambda micro_batch: ({}, {})

    def body(**kwargs):
        assert head.current_selection() == ([4, 5, 6, 11, 12], 14)
        raise RuntimeError("intentional body failure")

    engine.module = body
    with pytest.raises(RuntimeError, match="intentional body failure"):
        engine.forward_step(data, loss_function=None, forward_only=True)
    assert head.current_selection() is None

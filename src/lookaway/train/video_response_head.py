"""Opt-in vocabulary projection at response-predicting positions only.

Transformer/vision computation is unchanged. The original packed output shape
is retained, with zero placeholders at positions no PPO consumer reads.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import functools
import os

_selection = ContextVar("video_response_head", default=None)


def enabled():
    return os.environ.get("DA_VIDEO_RESPONSE_HEAD") == "1" and os.environ.get("DA_VIDEO_TRAIN") == "1"


def local_positions(specs, lengths, total, sp, rank):
    if (type(sp) is not int or sp < 1 or type(rank) is not int or not 0 <= rank < sp
            or type(total) is not int or total <= 0 or total % sp
            or len(specs) != len(lengths) or sum(lengths) > total):
        raise ValueError("invalid packed response-head topology")
    width, offset, positions = total // sp, 0, []
    start, stop = rank * width, (rank + 1) * width
    for spec, length in zip(specs, lengths, strict=True):
        prompt, response = spec["prompt_len"], spec["num_response"]
        if (type(prompt) is not int or type(response) is not int or prompt < 1 or response < 0
                or type(length) is not int or length != prompt + response):
            raise ValueError("DA spec does not match packed sequence")
        left, right = max(start, offset + prompt - 1), min(stop, offset + length - 1)
        positions.extend(range(left - start, max(left, right) - start))
        offset += length
    return positions


def engine_selection(engine, specs, lengths, rank=None):
    if engine.model_config.hf_config.model_type != "qwen3_5":
        raise ValueError("response head supports only the checked qwen3_5 video model")
    sp = engine.ulysses_sequence_parallel_size if engine.use_ulysses_sp else 1
    if rank is None:
        from verl.utils.ulysses import get_ulysses_sequence_parallel_rank

        rank = get_ulysses_sequence_parallel_rank() if sp > 1 else 0
    total = sum(lengths)
    total += engine._get_packed_pad_size(total)
    total = ((total + sp - 1) // sp) * sp
    return local_positions(specs, lengths, total, sp, rank), total // sp


def current_selection():
    return _selection.get()


@contextmanager
def selection_scope(positions, local_length):
    token = _selection.set((positions, local_length))
    try:
        yield
    finally:
        _selection.reset(token)


def select_head(original, hidden, weight, labels, temperature, positions, chunk_size=512):
    import torch

    if hidden.ndim not in (2, 3) or labels.shape != hidden.shape[:-1]:
        raise ValueError("response head input shape mismatch")
    if hidden.ndim == 3 and hidden.shape[0] != 1:
        raise ValueError("response head requires one packed sequence")
    size = labels.numel()
    if any(type(i) is not int or not 0 <= i < size for i in positions) or positions != sorted(set(positions)):
        raise ValueError("response head positions must be unique and increasing")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("response head chunk size must be positive")
    if not positions:
        # Preserve zero-gradient edges on empty SP ranks, including the head's
        # full_tensor backward collective. Do not sum potentially nonfinite data.
        zero = hidden.reshape(-1)[:0].sum() + weight.reshape(-1)[:0].sum()
        return (torch.zeros_like(labels, dtype=torch.float32) + zero,
                torch.zeros_like(labels, dtype=hidden.dtype) + zero)
    # Keep each surviving original chunk intact: changing GEMM row shapes can
    # perturb the head gradient before its cast back into the BF16 body.
    chunks = sorted({i // chunk_size for i in positions})
    rows = [i for chunk in chunks for i in range(chunk * chunk_size, min((chunk + 1) * chunk_size, size))]
    indices = torch.tensor(rows, dtype=torch.long, device=hidden.device)
    offsets = {row: i for i, row in enumerate(rows)}
    selected_indices = torch.tensor([offsets[i] for i in positions], dtype=torch.long, device=hidden.device)
    output_indices = torch.tensor(positions, dtype=torch.long, device=hidden.device)
    dim = hidden.ndim - 2
    selected = hidden.index_select(dim, indices)
    selected_labels = labels.index_select(dim, indices)
    lp, entropy = original(selected, weight, selected_labels, temperature)
    if lp.shape != selected_labels.shape or entropy.shape != selected_labels.shape:
        raise ValueError("original response head changed output shape")
    return (lp.new_zeros(labels.shape).index_copy(dim, output_indices, lp.index_select(dim, selected_indices)),
            entropy.new_zeros(labels.shape).index_copy(dim, output_indices,
                                                      entropy.index_select(dim, selected_indices)))


def install():
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    original = FusedLinearForPPO.forward
    if getattr(original, "_da_video_response_head", False):
        return

    @functools.wraps(original)
    def forward(self, hidden_states, vocab_weights, input_ids, temperature=1.0):
        selection = current_selection()
        if not enabled() or selection is None:
            return original(self, hidden_states, vocab_weights, input_ids, temperature)
        positions, expected = selection
        if input_ids.numel() != expected:
            raise ValueError("response head SP-local sequence length mismatch")
        if self.impl_backend != "torch":
            raise ValueError("response head is verified only with the existing torch backend")
        return select_head(lambda h, w, ids, t: original(self, h, w, ids, t),
                           hidden_states, vocab_weights, input_ids, temperature, positions, self.chunk_size)

    forward._da_video_response_head = True
    FusedLinearForPPO.forward = forward

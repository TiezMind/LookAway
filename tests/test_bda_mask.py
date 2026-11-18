from pathlib import Path

import numpy as np
import pytest

from lookaway.accounting import replay_policy
from lookaway.policy_api import load_policy
from lookaway.train.mask import DASpec, da_mask_mod, pack, reference_response_rows, replay_spec, sliding_mask_mod, step_reads

torch = pytest.importorskip("torch")

POLICY_FILE = Path(__file__).resolve().parents[1] / "tests/fixtures/policies/da_v2.py"
BYTES = [bytes([i]) for i in range(256)]
RESPONSE = ('<global>\nplan</global>\n<focus magic_chunks="2">look</focus>\n<local>note</local>\n'
            '<focus magic_chunks="1,3">x</focus><focus magic_chunks="9">bad</focus>\n<answer>42</answer>')
VARIANTS = [{}, {"global_view": "landmark", "landmark_tokens": 24}, {"global_view": "tail"}]


def layout(prompt_len=333, chunks=((40, 130), (130, 207), (207, 300)), sealed=False):
    spans = {f"chunk:{k}": list(s) for k, s in enumerate(chunks, 1)}
    spans["tail"] = [chunks[-1][1], prompt_len]
    if sealed:
        spans["head"] = [0, chunks[0][0]]
    return {"prompt_len": prompt_len, "spans": spans, "info": {"num_chunks": len(chunks)},
            "content": [list(c) for c in chunks], "question_start": 0 if sealed else chunks[-1][1]}


LAYOUTS = [layout(), layout(310, ((70, 150), (150, 240), (240, 302)), sealed=True)]


def ids(text=RESPONSE):
    return list(text.encode("latin-1"))


def cases():
    return [(o, lay, bs) for o in VARIANTS for lay in LAYOUTS for bs in (16, 32)]


@pytest.mark.parametrize("options,lay,block_size", cases())
def test_step_reads_match_harness_accounting(options, lay, block_size):
    policy, out = load_policy(POLICY_FILE, options=options), ids()
    spec = replay_spec(policy, lay, out, BYTES, block_size)
    reads = step_reads(spec)
    assert len(reads) == len(out) and reads[0] == lay["prompt_len"]
    ref = replay_policy(policy, out, BYTES, lay, block_size)
    assert int(reads.sum()) == ref["attended_block_tokens"]


def test_spec_json_roundtrip_and_modes_switch():
    spec = replay_spec(load_policy(POLICY_FILE), layout(), ids(), BYTES, 16)
    assert DASpec.from_json(spec.to_json()) == spec
    assert len(spec.starts) >= 5 and spec.starts[0] == 0


@pytest.mark.parametrize("options,lay,block_size", cases())
def test_mask_rows_equal_reference(options, lay, block_size):
    policy, out = load_policy(POLICY_FILE, options=options), ids()
    P, T = lay["prompt_len"], len(out)
    spec = replay_spec(policy, lay, out, BYTES, block_size)
    p = pack([spec], [P + T], P + T, "cpu", block_size)
    got = da_mask_mod(p)(0, 0, torch.arange(P + T)[:, None], torch.arange(P + T)[None, :]).numpy()
    assert (got[:P] == np.tril(np.ones((P, P + T), dtype=bool))).all()
    ref = reference_response_rows(policy, lay, out, BYTES, block_size)
    assert (got[P : P + T - 1] == ref).all()
    assert (ref.sum(1) < np.arange(P + 1, P + T)).any()  # some rows are actually masked


def test_landmark_global_reads_less_than_full():
    out, lay = ids(), layout()
    full = step_reads(replay_spec(load_policy(POLICY_FILE), lay, out, BYTES, 16)).sum()
    landmark = step_reads(replay_spec(load_policy(POLICY_FILE, options=VARIANTS[1]), lay, out, BYTES, 16)).sum()
    assert landmark < full


def test_nomask_spec_is_causal():
    lay, out = layout(), ids()
    P, T = lay["prompt_len"], len(out)
    spec = replay_spec(load_policy(POLICY_FILE), lay, out, BYTES, 16, mask=False)
    got = da_mask_mod(pack([spec], [P + T], P + T, "cpu", 16))(0, 0, torch.arange(P + T)[:, None],
                                                               torch.arange(P + T)[None, :]).numpy()
    assert (got == np.tril(np.ones((P + T, P + T), dtype=bool))).all()


def test_packing_isolates_sequences():
    policy = load_policy(POLICY_FILE)
    lay_a, out_a = layout(), ids()
    lay_b, out_b = layout(250, ((20, 100), (100, 180), (180, 230))), ids(RESPONSE[::-1][:60] + RESPONSE)
    specs = [replay_spec(policy, lay_a, out_a, BYTES, 16), None, replay_spec(policy, lay_b, out_b, BYTES, 16)]
    lens = [lay_a["prompt_len"] + len(out_a), 77, lay_b["prompt_len"] + len(out_b)]
    total = sum(lens) + 13  # trailing padding
    p = pack(specs, lens, total, "cpu", 16)
    got = da_mask_mod(p)(0, 0, torch.arange(total)[:, None], torch.arange(total)[None, :]).numpy()
    offs = np.cumsum([0] + lens)
    for i, (spec, L) in enumerate(zip(specs, lens)):
        o = offs[i]
        block = got[o : o + L, o : o + L]
        alone = da_mask_mod(pack([spec], [L], L, "cpu", 16))(0, 0, torch.arange(L)[:, None],
                                                            torch.arange(L)[None, :]).numpy()
        assert (block == alone).all()
        assert not got[o : o + L, :o].any() and not got[o : o + L, o + L :].any()


def test_sliding_window_is_document_local():
    p = pack([None, None], [10, 12], 25, "cpu", 16)
    got = sliding_mask_mod(p, 4)(0, 0, torch.arange(25)[:, None], torch.arange(25)[None, :]).numpy()
    assert got[15].nonzero()[0].tolist() == [12, 13, 14, 15]
    assert got[10].nonzero()[0].tolist() == [10]


def test_bidirectional_modules_take_sdpa():
    from lookaway.train.mask import da_flex_attention

    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 2, 16, 8, generator=g) for _ in range(3))
    encoder = torch.nn.Module()
    encoder.is_causal = False
    out, _ = da_flex_attention(encoder, q, k, v, None, scaling=0.5, is_causal=False)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=0.5).transpose(1, 2)
    torch.testing.assert_close(out, ref)
    decoder = torch.nn.Module()
    decoder.is_causal = True
    with pytest.raises(KeyError):
        da_flex_attention(decoder, q, k, v, None)

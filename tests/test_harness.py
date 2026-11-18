import hashlib
import json
import os
import random

import pytest

from lookaway import harness, policy_api, rules
from lookaway.accounting import replay, replay_policy
from lookaway.protocol import DAStateMachine, PromptLayout, kept_block_tokens, kept_blocks

HERE = os.path.dirname(__file__)
BASELINE = os.path.join(HERE, "fixtures", "policies", "da_v2.py")
MODELS_DIR = os.path.join(HERE, "..", "models")
MODELS = [m for m in ("Qwen3.6-27B",) if os.path.isfile(os.path.join(MODELS_DIR, m, "tokenizer.json"))]
PIECES = [b"<", b"focus", b" magic_chunks=\"", b"3", b",", b"7", b"\">", b"</focus>", b"<local>", b"</local>", b"<global>",
          b"</global>", b"<answer>", b"x", b" the ", b"\n", b"12", b"\"", b"'", b">", b"</", b"loc", b"al>", b"99"]


@pytest.fixture(scope="module")
def policy():
    return policy_api.load_policy(BASELINE)


def random_layout(rng, n_chunks=10, chunk=40):
    first = rng.randint(4, 30)
    edges = [first + k * chunk for k in range(n_chunks + 1)]
    P = edges[-1] + rng.randint(20, 60)
    old = PromptLayout(P, min(16, first), edges[-1], tuple(zip(edges, edges[1:])))
    spans = {f"chunk:{k + 1}": [a, b] for k, (a, b) in enumerate(old.chunk_spans)}
    spans["tail"] = [old.tail_start, P]
    return old, {"prompt_len": P, "spans": spans, "info": {"num_chunks": n_chunks},
                 "content": [[a + 2, b] for a, b in old.chunk_spans], "question_start": old.tail_start}


def test_state_machine_matches_reference(policy):
    rng = random.Random(0)
    for _ in range(300):
        stream = [rng.choice(PIECES) for _ in range(rng.randint(1, 60))]
        ref, new = DAStateMachine(8), policy.new_state_machine({"info": {"num_chunks": 8}})
        for piece in stream:
            a, b = ref.feed(piece), new.feed(piece)
            assert (a.mode, a.chunks) == (b.mode, b.chunks)
        assert [(f.tag, f.chunks, f.valid) for f in ref.focus_attempts] == new.focus_attempts


def test_replay_matches_reference(policy):
    rng = random.Random(1)
    token_bytes = PIECES
    for _ in range(100):
        old, layout = random_layout(rng)
        ids = [rng.randrange(len(PIECES)) for _ in range(rng.randint(1, 120))]
        for block in (1, 16, 32):
            a = replay(ids, token_bytes, old, "da", block_size=block)
            b = replay_policy(policy, ids, token_bytes, layout, block)
            assert a["attended"] == b["attended_decode"]
            assert a["attended_block_tokens"] == b["attended_block_tokens"]
            assert a["attended_vanilla_equiv"] == b["attended_vanilla_equiv"]
            assert {k: v for k, v in a["mode_tokens"].items() if v} == b["mode_tokens"]
            assert (a["focus_attempts"], a["focus_valid"]) == tuple(b["policy_stats"].values())
        nomask = replay_policy(policy, ids, token_bytes, layout, 16, mask=False)
        assert nomask["attended_decode"] == nomask["attended_vanilla_equiv"] == replay(ids, token_bytes, old, "none")["attended"]


def test_kept_block_tokens_matches_kept_blocks():
    rng = random.Random(2)
    for _ in range(2000):
        P, B = rng.randint(1, 400), rng.choice([1, 3, 16, 32])
        n = P + rng.randint(1, 50)
        spans = sorted({(s := rng.randrange(P), rng.randint(s + 1, P)) for _ in range(rng.randint(0, 5))})
        spans = policy_api.check_spans(spans, P)
        kept = kept_blocks(spans, n, P, B)
        assert kept_block_tokens(spans, n, P, B) == (len(kept) - 1) * B + (n - 1) % B + 1


def test_plugin_tracker_matches_replay(policy):
    from lookaway.vllm_plugin import _Tracker

    rng = random.Random(3)
    sha = policy_api.file_sha(BASELINE)
    for _ in range(50):
        _, layout = random_layout(rng)
        ids = [rng.randrange(len(PIECES)) for _ in range(rng.randint(2, 80))]
        tr = _Tracker({"policy_file": BASELINE, "policy_sha": sha, "layout": layout}, PIECES)
        P = layout["prompt_len"]
        for t in range(1, len(ids)):  # decode steps: the query is output token t-1
            state = tr.advance(ids[:t])
            tr.account(policy_api.check_spans(policy.visible_prompt_spans(state, layout), P), P + t, 16)
        ref = replay_policy(policy, ids, PIECES, layout, 16)
        assert (P + tr.attended, P + tr.attended_blocks, tr.steps) == (ref["attended_decode"], ref["attended_block_tokens"],
                                                                       len(ids) - 1)


@pytest.fixture(scope="module", params=MODELS)
def tok(request):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.path.join(MODELS_DIR, request.param))


def make_context(rng, n_paras=30):
    words = ["river", "castle", "1997", "Acme", "déjà", "中文", "{question}", "<b>", "\t"]
    return "\n\n".join(" ".join(rng.choice(words) for _ in range(rng.randint(100, 600))) + "." for _ in range(n_paras))


def test_baseline_renders_like_the_reproduction(tok, policy):
    from lookaway.transcript import render_da

    context = make_context(random.Random(4))
    question = "When was Acme founded? {context}"
    ids, layout = policy_api.render_checked(policy, tok, context, question)
    old = render_da(tok, context, question, prompt_version="v2")
    assert ids == old.token_ids
    L = old.layout
    assert layout["prompt_len"] == L.prompt_len and layout["spans"]["tail"] == [L.tail_start, L.prompt_len]
    assert [tuple(layout["spans"][f"chunk:{k + 1}"]) for k in range(L.num_chunks)] == list(L.chunk_spans)


class _Broken:
    """The baseline policy with one defect."""

    def __init__(self, base, defect):
        self.base, self.defect, self.name = base, defect, "broken"

    def render(self, tok, context, question):
        r = self.base.render(tok, context, question)
        if self.defect == "drop_segment":
            seg = r.segments[1].strip()
            r.text = r.text.replace(seg, "")
        elif self.defect == "no_answer_spec":
            r.text = r.text.replace(policy_api.ANSWER_SPEC, "Answer briefly.")
        elif self.defect == "split_token":
            s, e = r.spans["chunk:2"]
            word = r.text.index("castle", s)
            r.spans["chunk:2"] = (word + 3, e)
        return r


@pytest.mark.parametrize("defect", ["drop_segment", "no_answer_spec", "split_token"])
def test_render_checked_rejects(tok, policy, defect):
    context = make_context(random.Random(5))
    with pytest.raises(ValueError):
        policy_api.render_checked(_Broken(policy, defect), tok, context, "When was Acme founded?")


def test_admission_budget_and_reservation():
    kv = {"num_blocks": 1000, "max_in_flight_tokens": 8192,
          "groups": [{"kind": "full", "block_size": 16}, {"kind": "sliding", "block_size": 16, "sliding_window": 1024},
                     {"kind": "other", "cap_blocks": 2}]}
    adm = harness.Admission(kv, max_new_tokens=8192, max_seqs=3, max_model_len=20000)
    assert adm.budget == 1000 - 1 - (8192 // 16 + 1)
    assert adm.reserve(100) == -(-(100 + 8192) // 16) + (-(-1023 // 16) + 1) + 2
    assert adm.reserve(19000) == -(-20000 // 16) + 65 + 2  # capped at max_model_len
    assert adm.fits(10**6)  # an empty engine takes any request
    adm.admit(400)
    assert adm.fits(86) and not adm.fits(87)
    adm.admit(10), adm.admit(10)
    assert not adm.fits(1)  # max_seqs
    adm.release(10)
    assert adm.fits(1) and adm.used == 410


def test_events_reader_waits_for_complete_lines(tmp_path):
    p = tmp_path / "events.1.jsonl"
    p.write_text(json.dumps({"event": "a"}) + "\n" + '{"event": "b"')
    ev = harness.Events(tmp_path)
    assert [e["event"] for e in ev.poll()] == ["a"]
    with open(p, "a") as f:
        f.write("}\n")
    assert [e["event"] for e in ev.poll()] == ["b"]
    assert ev.first("b") == {"event": "b"} and ev.poll() == []


def test_external_id_and_seeds():
    assert harness.external_id("da-v2@0123456789|s0|RULER/x|7#0-1a2b3c4d") == "da-v2@0123456789|s0|RULER/x|7#0"
    assert harness.external_id("vanilla|s1|a|b#2") == "vanilla|s1|a|b#2"
    expected = int.from_bytes(hashlib.sha256(b"LBv1/qmsum/42").digest()[:4], "little")
    assert harness.seed_for("LBv1/qmsum", "42", 0) == expected != harness.seed_for("LBv1/qmsum", "42", 1)


def test_parse_arm_snapshots_the_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "POLICY_STORE", tmp_path / "store")
    src = tmp_path / "policy.py"
    src.write_text(open(BASELINE).read())
    arm = harness.parse_arm(str(src))
    sha = policy_api.file_sha(src)
    assert arm.id == f"da-v2@{sha[:10]}" and arm.masked and open(arm.policy_file).read() == src.read_text()
    assert harness.parse_arm(f"{src}:nomask").id == arm.id + "+nomask"
    src.write_text(src.read_text().replace('name = "da-v2"', 'name = "da-v2-edit"'))
    edited = harness.parse_arm(str(src))
    assert edited.id.startswith("da-v2-edit@") and open(arm.policy_file).read() == open(BASELINE).read()
    with pytest.raises(ValueError):
        harness.parse_arm(f"{src}:bogus")


def rules_state(mode, chunks=()):
    import types

    return types.SimpleNamespace(mode=mode, chunks=chunks)


def test_global_views(tok):
    from lookaway.protocol import span_tokens

    context = make_context(random.Random(8))
    base = policy_api.load_policy(BASELINE)
    sizes = {}
    for view in ("full", "landmark", "index", "tail"):
        pol = base.with_options(global_view=view)
        ids, layout = policy_api.render_checked(pol, tok, context, "When was Acme founded?")
        P = layout["prompt_len"]
        sizes[view] = span_tokens(policy_api.check_spans(pol.visible_prompt_spans(rules_state("global"), layout), P))
        local = span_tokens(policy_api.check_spans(pol.visible_prompt_spans(rules_state("local"), layout), P))
        if view == "index":
            s, e = layout["spans"]["~index"]
            assert "Index of the magic chunks" in tok.decode(ids[s:e]) and sizes[view] == local + e - s
    n = layout["info"]["num_chunks"]
    assert sizes["full"] == P and sizes["tail"] == local
    assert sizes["tail"] + n * 64 >= sizes["landmark"] > sizes["tail"]


class _Counter:
    """Minimal state machine: mode "local" after the byte L, else "global"."""

    def __init__(self):
        self.state = rules_state("global")

    def feed(self, data):
        if b"L" in data:
            self.state = rules_state("local")
        return self.state


class _Pol:
    def new_state_machine(self, layout):
        return _Counter()

    def visible_prompt_spans(self, state, layout):
        return [(0, layout["prompt_len"])] if state.mode == "global" else [(0, 10)]


TB = [b"a", b"b", b"L", b"<", b">", b"c"]  # token id -> bytes


def _layout(P):
    """All prompt tokens but the last are document content: the prompt charge is P (step 0)."""
    return {"prompt_len": P, "content": [[0, P - 1]], "question_start": P - 1}


def _meta(P=1000, budget=None):
    return {"prompt_len": P, "layout": _layout(P), "mask": True, "exit_ids": [2, 3], "close_ids": [4],
            "prefix_ids": [], "budget_tokens": budget}


def _drive(protocol, meta, free, n):
    """Generate n tokens: forced ones where the guard says, else free(t)."""
    g, out = rules.Guard(protocol, meta, TB, _Pol()), []
    for t in range(n):
        f = g.step(out)
        out.append(free(t) if f is None else f)
    return out, g


def test_loop_guard_forces_exit_answer_and_close():
    proto = rules.get_protocol("g1")
    out, g = _drive(proto, _meta(), lambda t: t % 2, 64 + 64 * 2 + 2 + proto.answer_tokens + 3)
    assert g.fired[0] == "loop"
    at = g.fired[1]
    assert out[at: at + 2] == [2, 3] and out[at + 2 + proto.answer_tokens] == 4
    assert rules.replay_guard(proto, _meta(), TB, out, _Pol())["guard_consistent"]
    assert not rules.replay_guard(proto, _meta(), TB, out[:at] + [0, 0] + out[at + 2:], _Pol())["guard_consistent"]


def test_budget_guard_accounts_like_replay():
    from lookaway.accounting import replay_policy

    P = 1000
    proto = rules.get_protocol("g1-b0.5")
    rng = random.Random(0)
    out, g = _drive(proto, _meta(P, budget=150_000), lambda t: rng.choice([0, 1, 5]), 200)
    assert g.fired[0] == "budget" and out[g.fired[1]: g.fired[1] + 2] == [2, 3]
    acc = replay_policy(_Pol(), out, TB, _layout(P), 16)
    assert acc["attended"] <= 150_000 * 1.02  # the reserve keeps the overshoot small
    g2 = rules.Guard(proto, _meta(P, budget=150_000), TB, _Pol())
    g2.step(out, len(out))
    assert g2.attended == replay_policy(_Pol(), out + [0], TB, _layout(P), 16)["attended"]  # through the next step


def test_length_guard_and_prefix():
    proto = rules.Protocol("t", length_exit=True, max_tokens=100, answer_tokens=5)
    out, g = _drive(proto, _meta(), lambda t: 5, 100)
    assert g.fired == ("length", 100 - (2 + 5 + 1)) and out[-1] == 4
    probe = rules.get_protocol("probe")
    m = {**_meta(), "prefix_ids": [3, 0, 1]}
    out, g = _drive(probe, m, lambda t: 5, 6)
    assert out == [3, 0, 1, 5, 5, 5] and g.fired is None


def test_stop_at_answer_forces_end_of_turn():
    proto = rules.get_protocol("g1")
    tb = [b"a", b"</answer>", b"<", b"/answer", b">", b"E"]
    meta = {**_meta(), "eos_id": 5}
    g, out = rules.Guard(proto, meta, tb, _Pol()), []
    for t, free in enumerate([0, 2, 3, 4, 0]):
        f = g.step(out)
        out.append(free if f is None else f)
    assert out == [0, 2, 3, 4, 5]  # "</answer>" split over tokens, then the forced end of turn


def test_guard_step_is_idempotent_per_position():
    """vLLM may call a logits processor more than once for the same position; the forced
    sequence must not advance on repeated calls."""
    probe = rules.get_protocol("probe")
    m = {**_meta(), "prefix_ids": [3, 0, 1]}
    g, out = rules.Guard(probe, m, TB, _Pol()), []
    for t in range(5):
        f = g.step(out)
        assert g.step(out) == f and g.step(list(out)) == f
        out.append(5 if f is None else f)
    assert out == [3, 0, 1, 5, 5]
    proto = rules.get_protocol("g1-b0.5")
    g = rules.Guard(proto, _meta(1000, budget=10), TB, _Pol())
    assert g.step([]) == 2 and g.step([]) == 2 and g.step([2]) == 3


def test_visible_module_matches_accounting(tok):
    from lookaway import visible
    from lookaway.protocol import span_tokens
    from lookaway.tokens import token_bytes_table

    pol = visible.load(BASELINE, {"layout": "sealed"})
    ids, layout = visible.render(pol, tok, make_context(random.Random(10)), "When was Acme founded?")
    tb = token_bytes_table(tok, len(tok))
    text = '<local>plan</local><focus magic_chunks="2">Acme 1997</focus><local>done</local><answer>1997</answer>'
    resp = tok(text, add_special_tokens=False)["input_ids"]
    spans = visible.response_spans(pol, layout, resp, tb)
    P = layout["prompt_len"]
    assert spans[0] == [(0, P)] and len(spans) == len(resp)
    acc = replay_policy(pol, resp, tb, layout, 16)
    assert acc["attended_decode"] == sum(span_tokens(s) + t for t, s in enumerate(spans))
    assert acc["attended_block_tokens"] == sum(
        (len(visible.visible_blocks(s, P + t, P, 16)) - 1) * 16 + (P + t - 1) % 16 + 1 for t, s in enumerate(spans))
    c2 = tuple(layout["spans"]["chunk:2"])
    assert any(c2 in s for s in spans) and min(span_tokens(s) for s in spans) < P // 5


def test_require_answer_bans_stop_tokens_until_the_answer_closes():
    proto = rules.get_protocol("g1r")
    tb = [b"a", b"</answer>", b"E", b"S"]
    meta = {**_meta(), "eos_id": 2, "stop_ids": [2, 3]}
    g, out = rules.Guard(proto, meta, tb, _Pol()), []
    assert g.step(out) is None and g.banned() == [2, 3]
    out = [0, 0]
    assert g.step(out) is None and g.banned() == [2, 3]
    out.append(1)
    assert g.step(out) == 2 and g.banned() == []
    assert rules.replay_guard(proto, meta, tb, [0, 1, 2], _Pol())["guard_consistent"]
    assert not rules.replay_guard(proto, meta, tb, [0, 3], _Pol())["guard_consistent"]
    assert rules.replay_guard(rules.get_protocol("g1"), meta, tb, [0, 3], _Pol())["guard_consistent"]


def test_stop_ids(tok):
    ids = harness.stop_ids(tok, "qwen" if "<|im_start|>" in (tok.chat_template or "") else "gemma4")
    assert tok.eos_token_id in ids and len(ids) >= 1

"""Teacher-forced scoring engine for the mechanism analyses: Qwen3.6 run layer by layer.

The language model is the HF Qwen3.6 checkpoint executed by an explicit layer loop, so that each pass controls what
the 16 full-attention layers read and keeps state between passes:

  prefill   the prompt in chunks with causal attention (SDPA, lower-right causal mask), as vLLM's prefill: never masked;
  passes    response tokens (and probe suffixes) appended at their absolute positions; their full-attention rows read
            the prompt keys an Access allows (block-rounded spans of lookaway.visible, as the vLLM plugin) and every response
            key before them; attention is computed exactly in fp32 scores, which also yields its statistics;
  state     the KV of the full-attention layers lives in preallocated buffers (cropping = moving the length), the Gated
            DeltaNet layers' conv/recurrent states are snapshotted and restored by value, never reset by a mask: hiding
            the video acts on the full-attention layers only, as in the engine.

Row convention (lookaway.visible): the row at absolute position P+j holds response token r_j and predicts r_{j+1}. Hiding the
video "from step k" (k response tokens written with it) masks rows P+k-1 onward.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as Fn

from lookaway.protocol import kept_blocks

PREFILL_CHUNK = 8192
ROW_CHUNK = 256


class GDNCache:
    """The cache API the HF Gated DeltaNet layer uses (has_previous_state, layers[i].*_states, update_*)."""

    def __init__(self):
        self.layers = {}

    def has_previous_state(self, layer_idx=None):
        return layer_idx in self.layers if layer_idx is not None else bool(self.layers)

    def update_conv_state(self, s, layer_idx, **kw):
        self.layers.setdefault(layer_idx, SimpleNamespace()).conv_states = s
        return s

    def update_recurrent_state(self, s, layer_idx, **kw):
        self.layers[layer_idx].recurrent_states = s
        return s

    def snapshot(self):
        return {i: (ns.conv_states.clone(), ns.recurrent_states.clone()) for i, ns in self.layers.items()}

    def restore(self, snap):
        self.layers = {i: SimpleNamespace(conv_states=c.clone(), recurrent_states=r.clone()) for i, (c, r) in snap.items()}


class KVStore:
    def __init__(self, n_layers, kv_heads, head_dim, cap, device, dtype=torch.bfloat16):
        self.K = torch.empty(n_layers, 1, kv_heads, cap, head_dim, device=device, dtype=dtype)
        self.V = torch.empty_like(self.K)
        self.cap, self.len = cap, 0

    def write(self, layer, k, v):
        n = k.shape[2]
        if self.len + n > self.cap:
            raise ValueError(f"KV store full: {self.len} + {n} > {self.cap}")
        self.K[layer, :, :, self.len:self.len + n] = k
        self.V[layer, :, :, self.len:self.len + n] = v
        return self.K[layer, :, :, :self.len + n], self.V[layer, :, :, :self.len + n]


def prompt_visibility(spans, P, block, device):
    """Boolean [P]: prompt keys a hidden-mode row reads, the spans rounded outward to kernel blocks (lookaway.protocol)."""
    vis = torch.zeros(P, dtype=torch.bool)
    for b in kept_blocks(spans, P + 1, P, block):
        if b * block >= P:
            break
        vis[b * block:min((b + 1) * block, P)] = True
    return vis.to(device)


@dataclass
class Access:
    """Prompt visibility of response rows: segments (first absolute row, bool [P] or None = whole prompt)."""
    P: int
    segments: tuple = ()

    def rows_mask(self, r0, r1, L, device):
        """Bool [r1-r0, L] for absolute rows r0..r1-1 over keys 0..L-1 (causal over response keys)."""
        m = torch.empty(r1 - r0, L, dtype=torch.bool, device=device)
        m[:, :self.P] = True
        rows = torch.arange(r0, r1, device=device)
        for k, (s, vis) in enumerate(self.segments):
            e = self.segments[k + 1][0] if k + 1 < len(self.segments) else r1
            a, b = max(s, r0), min(e, r1)
            if a < b and vis is not None:
                m[a - r0:b - r0, :self.P] = vis
        m[:, self.P:] = torch.arange(self.P, L, device=device)[None] <= rows[:, None]
        return m


VISIBLE = None


def access(P, *segments):
    return Access(P, tuple(segments))


class Capture:
    """Attention statistics of response rows in one pass: per full-attention layer, the head-averaged attention mass of
    every key bin, each head's mass on pixel keys, and the norm of what each key category contributes to the layer's
    output (o_proj of the gated, attention-weighted values of that category alone; the last entry is the whole)."""

    def __init__(self, key_bins, n_bins, key_cat, n_cat, pixel, P, rows, n_layers, n_heads, device, dump=None):
        L = len(key_bins)
        self.onehot = torch.zeros(L, n_bins, device=device)
        self.onehot[torch.arange(L, device=device), torch.as_tensor(key_bins, device=device).long()] = 1
        self.catmask = torch.zeros(n_cat, L, device=device, dtype=torch.bfloat16)
        self.catmask[torch.as_tensor(key_cat, device=device).long(), torch.arange(L, device=device)] = 1
        self.pixel = torch.as_tensor(pixel, device=device).float()
        self.P, self.rows, self.n_cat = P, rows, n_cat
        self.bins = torch.zeros(rows, n_layers, n_bins, device=device)
        self.pixhead = torch.zeros(rows, n_layers, n_heads, device=device)
        self.contrib = torch.zeros(rows, n_layers, n_cat + 1, device=device)
        self.dump = dump  # (first absolute row, last row + 1): head- and layer-summed attention over prompt keys
        self.dumped = torch.zeros(dump[1] - dump[0], P, device=device) if dump else None


def _attn_exact(q, K, V, mask, scale, cap=None, layer=None, r0=None):
    """softmax(q K^T * scale) V over keys allowed by mask, fp32 scores; q [1,H,n,d], K/V [1,KH,L,d], mask [n,L]."""
    H, n, d = q.shape[1], q.shape[2], q.shape[3]
    KH, L = K.shape[1], K.shape[2]
    g = H // KH
    out = torch.empty(1, H, n, d, device=q.device, dtype=q.dtype)
    cat_out = torch.zeros(cap.n_cat, 1, H, n, d, device=q.device, dtype=q.dtype) if cap is not None else None
    neg = torch.finfo(torch.float32).min
    for h in range(KH):
        Kh, Vh = K[0, h].float(), V[0, h]
        hs = slice(h * g, (h + 1) * g)
        Vc = Vh[None] * cap.catmask[:, :L, None] if cap is not None else None  # [n_cat, L, d]
        for i in range(0, n, ROW_CHUNK):
            j = min(n, i + ROW_CHUNK)
            s = torch.matmul(q[0, hs, i:j].float(), Kh.T) * scale  # [g, r, L]
            s.masked_fill_(~mask[i:j][None], neg)
            p = torch.softmax(s, dim=-1)
            del s
            pb = p.to(Vh.dtype)
            out[0, hs, i:j] = pb @ Vh
            if cap is not None:
                a = r0 + i - cap.P  # capture row index
                rr = slice(a, a + (j - i))
                psum = p.sum(0)  # [r, L]
                cap.bins[rr, layer] += psum @ cap.onehot[:L]
                cap.pixhead[rr, layer, hs] += (p @ cap.pixel[:L]).T
                for c in range(cap.n_cat):
                    cat_out[c, 0, hs, i:j] = pb @ Vc[c]
                if cap.dump is not None:
                    d0, d1 = cap.dump
                    a0, a1 = max(d0, r0 + i), min(d1, r0 + j)
                    if a0 < a1:
                        cap.dumped[a0 - d0:a1 - d0] += psum[a0 - r0 - i:a1 - r0 - i, :cap.P]
            del p, pb
    return out, cat_out


class Engine:
    def __init__(self, model_dir, device="cuda", kv_cap=102400):
        import transformers
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

        if transformers.__version__ != "5.12.1":  # GDNCache mirrors this version's cache API (5.17 changed it)
            raise RuntimeError(f"transformers {transformers.__version__}: the engine is written for 5.12.1 (training env)")

        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.config = AutoConfig.from_pretrained(model_dir)
        self.model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, device_map=device,
                                                                 attn_implementation="sdpa").eval()
        self.lm = self.model.model.language_model
        tc = self.config.get_text_config()
        self.attn_layers = [i for i, t in enumerate(tc.layer_types) if t == "full_attention"]
        self.attn_index = {i: k for k, i in enumerate(self.attn_layers)}
        self.n_heads, self.kv_heads, self.head_dim = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        self.kv = KVStore(len(self.attn_layers), self.kv_heads, self.head_dim, kv_cap, self.device)
        self.cache = GDNCache()
        self.W = self.model.lm_head.weight

    # ---- inputs ------------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def video_embeds(self, vis):
        out = self.model.model.get_video_features(vis["pixel_values_videos"].to(self.device),
                                                  vis["video_grid_thw"].to(self.device), return_dict=True)
        return torch.cat(out.pooler_output, dim=0).to(torch.bfloat16)

    def embed(self, ids, vembeds=None):
        ids = torch.as_tensor(np.asarray(ids), device=self.device).long()
        e = self.lm.embed_tokens(ids)[None]
        if vembeds is not None:
            m = (ids == self.config.video_token_id)
            if int(m.sum()) != vembeds.shape[0]:
                raise ValueError(f"{int(m.sum())} video tokens, {vembeds.shape[0]} embeddings")
            e[0, m] = vembeds
        return e

    # ---- layers ------------------------------------------------------------------------------------------------

    def _attention(self, attn, x, cos, sin, li, mode):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        n, hd = x.shape[1], self.head_dim
        q, gate = torch.chunk(attn.q_proj(x).view(1, n, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(1, n, -1)
        q = attn.q_norm(q.reshape(1, n, -1, hd)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(x).view(1, n, -1, hd)).transpose(1, 2)
        v = attn.v_proj(x).view(1, n, -1, hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        r0 = self.kv.len
        K, V = self.kv.write(li, k, v)
        L = K.shape[2]
        if mode["kind"] == "causal":
            from torch.nn.attention.bias import causal_lower_right

            g = self.n_heads // self.kv_heads
            o = Fn.scaled_dot_product_attention(q, K.repeat_interleave(g, 1), V.repeat_interleave(g, 1),
                                                attn_mask=causal_lower_right(n, L), scale=attn.scaling)
            cat_out, cap = None, None
        else:
            cap = mode.get("capture")
            mask = mode["access"].rows_mask(r0, r0 + n, L, self.device)
            o, cat_out = _attn_exact(q, K, V, mask, attn.scaling, cap, self.attn_index[attn.layer_idx], r0)
        sg = torch.sigmoid(gate)
        out = attn.o_proj(o.transpose(1, 2).reshape(1, n, -1) * sg)
        if cap is not None:
            li_ = self.attn_index[attn.layer_idx]
            rr = slice(r0 - cap.P, r0 - cap.P + n)
            for c in range(cap.n_cat):
                cap.contrib[rr, li_, c] = attn.o_proj(cat_out[c].transpose(1, 2).reshape(1, n, -1) * sg)[0].float().norm(dim=-1)
            cap.contrib[rr, li_, cap.n_cat] = out[0].float().norm(dim=-1)
        return out

    def _layers(self, h, pos3, mode):
        cos, sin = self.lm.rotary_emb(h, pos3)
        for i, layer in enumerate(self.lm.layers):
            r = h
            x = layer.input_layernorm(h)
            if layer.layer_type == "linear_attention":
                x = layer.linear_attn(hidden_states=x, cache_params=self.cache, attention_mask=None)
            else:
                x = self._attention(layer.self_attn, x, cos, sin, self.attn_index[i], mode)
            h = r + x
            r = h
            h = r + layer.mlp(layer.post_attention_layernorm(h))
        self.kv.len += h.shape[1]
        return self.lm.norm(h)

    # ---- passes ------------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def prefill(self, ids, pos3, vembeds=None):
        """Encode a prompt from scratch; returns the GDN snapshot after it and the last row's hidden state."""
        self.kv.len, self.cache = 0, GDNCache()
        e = self.embed(ids, vembeds)
        P = e.shape[1]
        pos3 = torch.as_tensor(pos3, device=self.device)
        last = None
        for a in range(0, P, PREFILL_CHUNK):
            b = min(P, a + PREFILL_CHUNK)
            h = self._layers(e[:, a:b], pos3[:, None, a:b], {"kind": "causal"})
            last = h[0, -1].clone()
        return {"gdn": self.cache.snapshot(), "P": P, "last": last}

    def restore(self, snap, length):
        self.cache.restore(snap)
        self.kv.len = length

    @torch.inference_mode()
    def run(self, ids, delta, acc, capture=None, boundaries=()):
        """Append response-side tokens at absolute positions kv.len...; rows read what `acc` allows. Returns the final
        hidden states [n, d] and GDN snapshots after the given absolute positions (exclusive ends of segments)."""
        start = self.kv.len
        ids = np.asarray(ids)
        cuts = sorted({b for b in boundaries if start < b < start + len(ids)}) + [start + len(ids)]
        hs, snaps, a = [], {}, start
        for b in cuts:
            seg = ids[a - start:b - start]
            pos = torch.arange(a, b, device=self.device) + delta
            h = self._layers(self.embed(seg), pos[None, None].expand(3, 1, -1),
                             {"kind": "exact", "access": acc, "capture": capture})
            hs.append(h[0])
            if b != start + len(ids) or b in boundaries:
                snaps[b] = self.cache.snapshot()
            a = b
        return torch.cat(hs), snaps

    # ---- readouts ----------------------------------------------------------------------------------------------

    def logits(self, h):
        return torch.mm(h, self.W.T, out_dtype=torch.float32)

    @torch.inference_mode()
    def token_stats(self, hv, hx, targets, chunk=256):
        """Per row: log p_V(target), log p_X(target), KL(p_V || p_X), H(p_V); hv/hx [n, d] rows predicting targets."""
        out = []
        t = torch.as_tensor(np.asarray(targets), device=self.device).long()
        for i in range(0, len(t), chunk):
            lv = self.logits(hv[i:i + chunk]).log_softmax(-1)
            lx = self.logits(hx[i:i + chunk]).log_softmax(-1) if hx is not None else lv
            tt = t[i:i + chunk, None]
            pv = lv.exp()
            out.append(torch.stack([lv.gather(1, tt)[:, 0], lx.gather(1, tt)[:, 0], (pv * (lv - lx)).sum(-1),
                                    -(pv * lv).sum(-1)], dim=1))
        return torch.cat(out).cpu().numpy()

    @torch.inference_mode()
    def letter_logprobs(self, h, letter_ids):
        lp = self.logits(h[None]).log_softmax(-1)[0]
        return lp[torch.as_tensor(letter_ids, device=self.device)].cpu().numpy()

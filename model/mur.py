# -*- coding: utf-8 -*-
"""Kotik Mur — clean-room hybrid decoder-only LM.

Pure PyTorch (no CUDA-only / Triton-only kernels), fp16-friendly for AMD ROCm.
All modules are original implementations of published ideas (see ARCHITECTURE.md).

Layer layout (default: 3 linear : 1 full):
    index % full_attention_interval == interval - 1  -> FullAttention (GQA + RoPE + QK-norm)
    otherwise                                        -> LinearRecurrent (chunked Gated Linear Attention)
FFN: SwiGLU, or MoE (shared + routed experts, top-k).
Optional hashed n-gram PLE table added to token embeddings.
"""
import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MurConfig

# Опционально: FlashAttention (если установлен; на RDNA2 — fable_attn/flash-attention-rdna2)
try:
    from flash_attn import flash_attn_func as _flash_attn_func
except Exception:
    _flash_attn_func = None


# --------------------------------------------------------------------------- #
#  Basic building blocks
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fused RMSNorm (ATen) — быстрее исходного fp32-варианта на ~2-3x, градиент совместим
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def _rope_cache(seq_len: int, head_dim: int, theta: float, device, scaling=None, offset: int = 0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    factor = 1.0
    if scaling:
        if scaling.get("type") == "yarn":
            factor = float(scaling.get("factor", 1.0))
            # simple NTK-by-parts style: scale low frequencies
            inv_freq = inv_freq / factor
    pos = torch.arange(offset, offset + seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D], cos/sin: [T, D/2] (float32)."""
    dtype = x.dtype
    xf = x.float()
    x1, x2 = xf[..., ::2], xf[..., 1::2]
    c = cos[None, None, : xf.shape[2], :]
    s = sin[None, None, : xf.shape[2], :]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    out = torch.stack((o1, o2), dim=-1).flatten(-2)
    return out.to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.w1 = nn.Linear(hidden, intermediate, bias=False)
        self.w3 = nn.Linear(hidden, intermediate, bias=False)
        self.w2 = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# --------------------------------------------------------------------------- #
#  Full GQA attention (1 of 4 layers)
# --------------------------------------------------------------------------- #
class FullAttention(nn.Module):
    def __init__(self, cfg: MurConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv
        assert self.n_heads % self.n_kv == 0

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        if cfg.attention_sink:
            self.sink = nn.Parameter(torch.zeros(self.n_heads))
        else:
            self.sink = None

    def forward(self, x: torch.Tensor, cache: Optional[dict] = None) -> torch.Tensor:
        B, T, _ = x.shape
        offset = int(cache.get("len", 0)) if cache is not None else 0
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = _rope_cache(T, self.head_dim, self.cfg.rope_theta, x.device, self.cfg.rope_scaling,
                               offset=offset)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        if cache is not None:
            if cache.get("k") is not None:
                k_all = torch.cat([cache["k"], k], dim=2)
                v_all = torch.cat([cache["v"], v], dim=2)
            else:
                k_all, v_all = k, v
            cache["k"], cache["v"] = k_all, v_all
            cache["len"] = offset + T
        else:
            k_all, v_all = k, v

        if self.n_rep > 1:
            k_all = k_all.repeat_interleave(self.n_rep, dim=1)
            v_all = v_all.repeat_interleave(self.n_rep, dim=1)

        if self.sink is not None:
            # learnable attention sink: one extra key/value slot per head, always attended
            Bn, Hn, Tn, D = q.shape
            sk = self.sink.view(1, Hn, 1, 1).expand(Bn, Hn, 1, D).to(q.dtype)
            sv = torch.zeros(Bn, Hn, 1, D, dtype=v_all.dtype, device=v_all.device)
            kk = torch.cat([sk, k_all], dim=2)
            vv = torch.cat([sv, v_all], dim=2)
            # manual causal mask needed because of the extra prefix slot: recompute
            # (kept simple: sink disabled by default)
            raise NotImplementedError("attention_sink path is reserved")

        if cache is None and _flash_attn_func is not None:
            qt = q.transpose(1, 2).contiguous()
            kt = k_all.transpose(1, 2).contiguous()
            vt = v_all.transpose(1, 2).contiguous()
            out = _flash_attn_func(qt, kt, vt, causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
            return self.o_proj(out)
        if cache is None or offset == 0:
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        elif T == 1:
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        else:
            qpos = torch.arange(T, device=x.device)[:, None] + offset
            kpos = torch.arange(offset + T, device=x.device)[None, :]
            mask = kpos <= qpos
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)


# --------------------------------------------------------------------------- #
#  Linear recurrent layer (chunked Gated Linear Attention, pure PyTorch)
# --------------------------------------------------------------------------- #
def chunk_gla(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
              scale: float, chunk_size: int = 64, init_state: Optional[torch.Tensor] = None,
              return_state: bool = False):
    """Causal gated linear attention (vectorized across chunks, no Python loop over T).

    q, k, v: [B, H, T, D], g: [B, H, T] log-decay per token (<= 0)
    S_t = a_t S_{t-1} + k_t v_t^T,  a_t = exp(g_t);  o_t = (q_t S_t) * scale
    Intra-chunk part is fully batched; inter-chunk states are obtained by a closed-form
    weighted sum of chunk updates (W[c,j] = exp(L_c - L_j), j <= c) instead of a loop.
    """
    B, H, T, D = q.shape
    C = max(1, int(chunk_size))
    dt = q.dtype
    pad = (C - T % C) % C
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
    Tp = T + pad
    N = Tp // C
    q = q * scale
    g = g.to(dt)
    qr = q.reshape(B, H, N, C, D)
    kr = k.reshape(B, H, N, C, D)
    vr = v.reshape(B, H, N, C, D)
    gr = g.reshape(B, H, N, C)
    G = gr.cumsum(dim=-1)                               # inclusive cumsum in dt (as in original)
    diff = G.unsqueeze(-1) - G.unsqueeze(-2)            # [B,H,N,C,C]
    tri = torch.tril(torch.ones(C, C, dtype=torch.bool, device=q.device))
    A = torch.exp(diff.masked_fill(~tri, float("-inf")))
    o_intra = torch.matmul(torch.matmul(qr, kr.transpose(-1, -2)) * A, vr)
    # inter-chunk: same recurrence as original (exact fp16/fp32 rounding), but only the
    # tiny state update is looped over N chunks; intra-chunk math is fully batched.
    kr_dec = kr * torch.exp(G[..., -1:] - G).unsqueeze(-1)
    B_c = torch.matmul(kr_dec.transpose(-1, -2), vr).float()       # [B,H,N,D,D]
    dec = torch.exp(G[..., -1]).float()                            # [B,H,N]
    state = (init_state.to(device=q.device, dtype=torch.float32) if init_state is not None
             else torch.zeros(B, H, D, D, dtype=torch.float32, device=q.device))
    states = []
    for c in range(N):
        states.append(state)
        state = state * dec[:, :, c].unsqueeze(-1).unsqueeze(-1) + B_c[:, :, c]
    S_before = torch.stack(states, dim=2)
    S_after = state.unsqueeze(2)
    st = S_before.to(dt)
    o_inter = torch.matmul(qr * torch.exp(G.unsqueeze(-1)), st)
    out = (o_intra + o_inter).reshape(B, H, Tp, D)
    if pad:
        out = out[:, :, :T]
    if return_state:
        return out, S_after[:, :, -1]
    return out


class LinearRecurrent(nn.Module):
    """Gated linear attention with short causal depthwise conv (kernel 4) and per-head decay."""

    def __init__(self, cfg: MurConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_heads = cfg.linear_attention_heads
        self.head_dim = cfg.linear_head_dim
        self.conv_k = cfg.linear_conv_kernel
        self.chunk = cfg.linear_chunk_size
        H, D = self.n_heads, self.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, H * D, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, H * D, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, H * D, bias=False)
        self.o_proj = nn.Linear(H * D, cfg.hidden_size, bias=False)
        # per-head log-decay gate: g = -softplus(W_g x + dt_bias)
        self.gate_proj = nn.Linear(cfg.hidden_size, H, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        # log-spaced memory lengths ~ from ~e^2 to ~e^7 tokens
        bias = torch.linspace(-2.0, -7.0, H) if H > 1 else torch.tensor([-5.0])
        with torch.no_grad():
            self.gate_proj.bias.copy_(bias)

        if self.conv_k > 1:
            self.conv = nn.Conv1d(3 * H * D, 3 * H * D, kernel_size=self.conv_k,
                                  groups=3 * H * D, bias=True)
        else:
            self.conv = None
        self.q_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(D, cfg.rms_norm_eps)
        self.scale = 1.0 / math.sqrt(D)

    def _conv_depthwise(self, inp: torch.Tensor) -> torch.Tensor:
        # ручной causal depthwise conv1d через сдвиги: быстрее nn.Conv1d (без im2col/GEMM) на gfx1030
        K = self.conv_k
        C = inp.shape[1]
        ww = self.conv.weight.view(C, K)
        bb = self.conv.bias
        L = inp.shape[2] - K + 1
        out = inp[:, :, 0:L] * ww[:, 0].view(1, C, 1)
        for j in range(1, K):
            out = out + inp[:, :, j:j + L] * ww[:, j].view(1, C, 1)
        return out + bb.view(1, C, 1)

    def forward(self, x: torch.Tensor, cache: Optional[dict] = None) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, D)
        k = self.k_proj(x).view(B, T, H, D)
        v = self.v_proj(x).view(B, T, H, D)

        if self.conv is not None:
            qkv = torch.cat([q, k, v], dim=-1).reshape(B, T, 3 * H * D).transpose(1, 2)
            tail = cache.get("conv_tail") if cache is not None else None
            if tail is not None:
                inp = torch.cat([tail, qkv], dim=2)
            else:
                # causal left padding
                inp = F.pad(qkv, (self.conv_k - 1, 0))
            if cache is not None:
                cache["conv_tail"] = inp[:, :, -(self.conv_k - 1):].contiguous()
            qkv = self._conv_depthwise(inp)
            qkv = F.gelu(qkv.transpose(1, 2)).reshape(B, T, 3, H, D)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        q = self.q_norm(q).transpose(1, 2)   # [B,H,T,D]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        g = -F.softplus(self.gate_proj(x).float())          # [B,T,H], <= 0
        g = g.transpose(1, 2)                                # [B,H,T]

        state = cache.get("state") if cache is not None else None
        if cache is not None and T == 1:
            # single-token recurrence (fast decode step)
            if state is None:
                state = q.new_zeros(B, H, D, D, dtype=torch.float32)
            a = torch.exp(g[:, :, 0]).float()                          # [B,H]
            state = (state * a[:, :, None, None]
                     + k[:, :, 0].float().unsqueeze(-1) * v[:, :, 0].float().unsqueeze(-2))
            out = (q[:, :, 0:1].float() * self.scale) @ state          # [B,H,1,D]
            cache["state"] = state
        elif cache is not None:
            out, state = chunk_gla(q, k, v, g, self.scale, self.chunk,
                                   init_state=state, return_state=True)
            cache["state"] = state
        else:
            out = chunk_gla(q, k, v, g, self.scale, self.chunk)  # [B,H,T,D]
        out = out.to(x.dtype).transpose(1, 2).contiguous().view(B, T, H * D)
        return self.o_proj(out)


# --------------------------------------------------------------------------- #
#  FFN / MoE
# --------------------------------------------------------------------------- #
class MoE(nn.Module):
    def __init__(self, cfg: MurConfig):
        super().__init__()
        self.cfg = cfg
        self.n_experts = cfg.moe_num_experts
        self.top_k = cfg.moe_top_k
        D = cfg.hidden_size
        self.gate = nn.Linear(D, self.n_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLU(D, cfg.moe_intermediate_size) for _ in range(self.n_experts)
        ])
        self.shared = (SwiGLU(D, cfg.moe_shared_intermediate_size)
                       if cfg.moe_shared_intermediate_size > 0 else None)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        N, D = flat.shape
        router_logits = self.gate(flat)                       # [N, E]
        probs = F.softmax(router_logits.float(), dim=-1)
        top_w, top_i = probs.topk(self.top_k, dim=-1)         # [N, k]
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        top_w = top_w.to(flat.dtype)

        out = flat.new_zeros(N, D)
        for e in range(self.n_experts):
            mask = top_i == e
            if not mask.any():
                continue
            tok_idx, slot = mask.nonzero(as_tuple=True)
            y = self.experts[e](flat[tok_idx])
            out.index_add_(0, tok_idx, y * top_w[tok_idx, slot].unsqueeze(-1))

        if self.shared is not None:
            out = out + self.shared(flat)

        # switch-style load balancing auxiliary loss
        with torch.no_grad():
            one_hot = torch.zeros_like(probs).scatter_(1, top_i, 1.0)
            f = one_hot.mean(dim=0)          # fraction routed to expert
            p = probs.mean(dim=0)            # mean router prob
        aux = self.n_experts * (f * p).sum()
        return out.view(*orig_shape), aux


# --------------------------------------------------------------------------- #
#  Hashed n-gram PLE
# --------------------------------------------------------------------------- #
class NgramPLE(nn.Module):
    """Hashed n-gram embedding table: sum of hashed n-gram lookups -> hidden, added to embeddings."""

    HASH_MUL = 1_000_003

    def __init__(self, cfg: MurConfig):
        super().__init__()
        p = cfg.ngram_ple
        self.max_n = int(p.get("max_n", 3))
        self.heads = int(p.get("heads", 8))
        self.buckets = int(p.get("buckets", 65536))
        self.dim = int(p.get("dim", 16))
        self.table = nn.Embedding(self.heads * self.buckets, self.dim)
        self.proj = nn.Linear(self.heads * self.dim, cfg.hidden_size, bias=False)
        nn.init.normal_(self.table.weight, std=0.02)
        # per-head / per-n offsets so different heads hash differently
        head_seed = torch.arange(self.heads) * 7919 + 17
        n_seed = torch.arange(self.max_n + 1) * 104_729 + 3
        self.register_buffer("head_seed", head_seed, persistent=False)
        self.register_buffer("n_seed", n_seed, persistent=False)

    def forward(self, input_ids: torch.Tensor, past: Optional[torch.Tensor] = None):
        B, T = input_ids.shape
        dev = input_ids.device
        m = self.max_n - 1
        if past is not None and m > 0:
            ids = torch.cat([past, input_ids], dim=1)
        else:
            ids = F.pad(input_ids, (m, 0), value=0)
        new_past = ids[:, -m:].contiguous() if m > 0 else None
        total = input_ids.new_zeros(B, T, self.heads, self.dim, dtype=self.table.weight.dtype)
        head_off = (torch.arange(self.heads, device=dev) * self.buckets)[None, None, :]
        for n in range(2, self.max_n + 1):
            h = input_ids.new_zeros(B, T, self.heads, dtype=torch.long)
            for pos in range(n):
                # token at position (t - n + 1 + pos) in ids coordinates
                start = self.max_n - 1 - (n - 1) + pos
                tok = ids[:, start:start + T].unsqueeze(-1).long()
                h = (h * self.HASH_MUL + tok + self.n_seed[n] + self.head_seed.view(1, 1, -1)) % self.buckets
            idx = head_off + h
            total = total + self.table(idx)
        # sum heads -> project
        flat = total.reshape(B, T, self.heads * self.dim)
        return self.proj(flat), new_past


# --------------------------------------------------------------------------- #
#  Block / Model / LM head
# --------------------------------------------------------------------------- #
def mur_new_cache() -> dict:
    """Fresh incremental decoding cache: GQA KV for full layers, recurrent state for linear layers."""
    return {"full": {}, "linear": {}, "ple_tail": None}


def is_full_attention_layer(cfg: MurConfig, layer_idx: int) -> bool:
    iv = max(1, cfg.full_attention_interval)
    return (layer_idx % iv) == (iv - 1)


class MurBlock(nn.Module):
    def __init__(self, cfg: MurConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_full = is_full_attention_layer(cfg, layer_idx)
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps * (768.0 / 2048.0))
        if self.is_full:
            self.attn = FullAttention(cfg, layer_idx)
        else:
            self.attn = LinearRecurrent(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps * (768.0 / 2048.0))
        self.block_scale = nn.Parameter(torch.ones(1))
        if cfg.ffn_type == "moe":
            self.ffn = MoE(cfg)
        else:
            self.ffn = SwiGLU(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x: torch.Tensor, cache: Optional[dict] = None):
        attn_cache = None
        if cache is not None:
            key = "full" if self.is_full else "linear"
            attn_cache = cache[key].setdefault(self.layer_idx, {})
        h_in = x
        dx = self.attn(self.attn_norm(x), attn_cache)
        x = x + dx
        aux = x.new_zeros(())
        h = self.ffn_norm(x)
        if isinstance(self.ffn, MoE):
            y, aux = self.ffn(h)
        else:
            y = self.ffn(h)
        return h_in + (dx + y) * self.block_scale, aux


class MurModel(nn.Module):
    def __init__(self, cfg: MurConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.ngram_ple = NgramPLE(cfg) if cfg.ngram_ple else None
        self.layers = nn.ModuleList([MurBlock(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps * (768.0 / 2048.0))
        self._init_weights()

    def _init_weights(self):
        r = self.cfg.initializer_range
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=r)
                if m.bias is not None:
                    if "gate_proj" in name and m is not None:
                        continue  # keep dt_bias init
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=r)
        # residual scaling: output projections init scaled by 1/sqrt(2*L) for stability
        depth_scale = 1.0 / math.sqrt(2.0 * self.cfg.num_hidden_layers)
        for layer in self.layers:
            with torch.no_grad():
                if hasattr(layer.attn, "o_proj"):
                    layer.attn.o_proj.weight.mul_(depth_scale)
                if hasattr(layer.ffn, "w2"):
                    layer.ffn.w2.weight.mul_(depth_scale)

    def forward(self, input_ids: torch.Tensor, cache: Optional[dict] = None):
        x = self.embed_tokens(input_ids) * self.cfg.embedding_scale
        if self.ngram_ple is not None:
            if cache is not None:
                ple_out, cache["ple_tail"] = self.ngram_ple(input_ids, cache.get("ple_tail"))
                x = x + ple_out
            else:
                ple_out, _ = self.ngram_ple(input_ids)
                x = x + ple_out
        aux_total = x.new_zeros(())
        for layer in self.layers:
            x, aux = layer(x, cache)
            aux_total = aux_total + aux
        x = self.norm(x)
        return x, aux_total


# --------------------------------------------------------------------------- #
#  Multi-Token Prediction (MTP) modules
# --------------------------------------------------------------------------- #
class MTPModule(nn.Module):
    """Один MTP-модуль (глубина d = 1..num_mtp).

    Вход: скрытое состояние предыдущего уровня (основной модели или MTP d-1)
    и эмбеддинг токена t+d. Выход: скрытое состояние для предсказания токена t+d+1
    (через общую lm_head). Свои веса: нормы, проекция 2D->D, один GLA-блок (Mur) и SwiGLU.
    """

    def __init__(self, cfg: MurConfig, depth: int):
        super().__init__()
        self.cfg = cfg
        self.depth = depth
        D = cfg.hidden_size
        eps = cfg.rms_norm_eps
        self.h_norm = RMSNorm(D, eps)
        self.e_norm = RMSNorm(D, eps)
        self.proj = nn.Linear(2 * D, D, bias=False)
        self.attn_norm = RMSNorm(D, eps)
        self.attn = LinearRecurrent(cfg, -1)   # всегда GLA-слой (дешёвый O(1) кэш)
        self.ffn_norm = RMSNorm(D, eps)
        self.ffn = SwiGLU(D, cfg.intermediate_size)
        self.block_scale = nn.Parameter(torch.ones(1))
        r = cfg.initializer_range
        nn.init.normal_(self.proj.weight, mean=0.0, std=r)
        depth_scale = 1.0 / math.sqrt(2.0 * max(1, cfg.num_hidden_layers))
        with torch.no_grad():
            self.attn.o_proj.weight.mul_(depth_scale)
            self.ffn.w2.weight.mul_(depth_scale)

    def forward(self, h_prev: torch.Tensor, tok_emb: torch.Tensor, cache: Optional[dict] = None):
        z = self.proj(torch.cat([self.h_norm(h_prev), self.e_norm(tok_emb)], dim=-1))
        attn_cache = None
        if cache is not None:
            attn_cache = cache.setdefault("mtp", {}).setdefault(self.depth, {})
        dx = self.attn(self.attn_norm(z), attn_cache)
        x = z + dx
        y = self.ffn(self.ffn_norm(x))
        return z + (dx + y) * self.block_scale


class MurForCausalLM(nn.Module):
    def __init__(self, cfg: MurConfig):
        super().__init__()
        self.cfg = cfg
        self.model = MurModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=cfg.initializer_range)
        self.mtp = nn.ModuleList([MTPModule(cfg, d) for d in range(1, cfg.num_mtp + 1)]) if cfg.num_mtp > 0 else None

    def mtp_step(self, h: torch.Tensor, tok_emb: torch.Tensor, depth: int = 1, cache: Optional[dict] = None):
        """h: [B,T,D] скрытое состояние предыдущего уровня; tok_emb: [B,T,D] эмбеддинг токена t+depth."""
        mod = self.mtp[depth - 1]
        return mod(h, tok_emb, cache)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None,
                cache: Optional[dict] = None):
        hidden, aux = self.model(input_ids, cache)
        logits = self.lm_head(hidden).float()
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            if self.cfg.ffn_type == "moe":
                loss = loss + self.cfg.moe_aux_loss_coef * aux
        return {"logits": logits, "loss": loss, "aux_loss": aux}

    def num_parameters(self, non_embedding: bool = False):
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        if not non_embedding:
            return total
        emb = self.model.embed_tokens.weight
        ple = 0
        if self.model.ngram_ple is not None:
            ple = sum(p.numel() for p in self.model.ngram_ple.parameters())
        return total - emb.numel() - (0 if self.cfg.tie_word_embeddings else self.lm_head.weight.numel()) - ple

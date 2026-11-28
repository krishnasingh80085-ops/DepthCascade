"""L=6 proxy decoder used to validate the LayerSkip *algorithm* on this machine.

Why a proxy exists at all: the repository holds no model source code and no
trainable checkpoint for LFM3-Omni-2B (see ../gate1_architecture_audit.json).
Layer dropout and the early-exit loss are `forward()`-level mechanisms, so they
cannot be exercised against a GGUF + closed binary. The proxy reproduces the
target's *structurally consequential* properties so that the recipe is validated
against the right shape of model, never so that its numbers can stand in for the
target's:

  * 6 blocks, pre-norm RMSNorm, residual stream, SwiGLU FFN
  * block kinds alternate attention / short-conv, exactly like the target's
    interleaving (LFM3: attn at even indices, shortconv at odd indices). This
    matters: exits at depth 2/4/6 land on short-conv blocks, the same
    structural issue Gate 1 found on the real model.
  * a single output norm + TIED LM head (no separate output matrix), which is
    the target's most consequential property for early-exit loss
  * causal attention with an optional KV cache, so later phases can reuse it

Everything produced from this file is labelled `algorithm validated — proxy`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Pre-norm RMSNorm, computed in fp32 as the target's backend does."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return (h * self.weight.float()).to(dtype)


def rope_cache(seq_len: int, head_dim: int, theta: float, device, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0):
    # x: [B, H, T, D]
    T = x.shape[-2]
    cos = cos[offset:offset + T].unsqueeze(0).unsqueeze(0)
    sin = sin[offset:offset + T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Causal multi-head attention with an optional single-step KV cache."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, theta: float = 1e4):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.rep = n_heads // n_kv_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.theta = theta

    def forward(self, x, past=None, use_cache=False):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # The RoPE positions of a decode step are NOT 0: a single new token at absolute
        # position t must be rotated with cos/sin[t]. Applying the cache is done after
        # rotation because cached keys are already rotated at their own positions.
        offset = 0 if past is None else past[0].shape[-2]
        cos, sin = rope_cache(offset + T, self.head_dim, self.theta, x.device, x.dtype)
        q = apply_rope(q, cos, sin, offset)
        k = apply_rope(k, cos, sin, offset)

        if past is not None:
            pk, pv = past
            k = torch.cat([pk, k], dim=-2)
            v = torch.cat([pv, v], dim=-2)
        cache = (k, v) if use_cache else None

        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)

        # Explicit mask instead of is_causal: with a KV cache the query length is 1
        # while the key length is offset+1, and is_causal would be the wrong triangle.
        S = k.shape[-2]
        qi = torch.arange(T, device=x.device).unsqueeze(1) + offset
        ki = torch.arange(S, device=x.device).unsqueeze(0)
        mask = ki <= qi
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(out), cache


class ShortConv(nn.Module):
    """Depthwise causal convolution, kernel 7 — the target's shortconv block.

    13 of the target's 24 blocks are this kind, including every fractional exit
    point. It carries a 7-token recurrent state instead of a KV cache; that gap
    is what blocks the paper's speculative cache reuse on the real model.
    """

    def __init__(self, d_model: int, kernel: int = 7):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(d_model, d_model, kernel, groups=d_model, bias=True)

    def forward(self, x, past=None, use_cache=False):
        B, T, D = x.shape
        h = x.transpose(1, 2)
        if past is not None:
            h = torch.cat([past, h], dim=-1)
        cache = h[..., -(self.kernel - 1):] if use_cache else None
        # `-T:` and not `:T`: with a cache the input is (kernel-1) past steps plus the
        # new ones, and the output aligned to the newest token is the LAST T of the
        # convolution, not the first T. Slicing the head returned the output for the
        # oldest cached step, which made every cached decode silently wrong.
        out = self.conv(F.pad(h, (self.kernel - 1, 0)))[..., -T:]
        return out.transpose(1, 2), cache


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """LFM3-shaped block: pre-norm -> mixer -> post-norm -> residual, same for FFN."""

    def __init__(self, d_model: int, kind: str, n_heads: int, n_kv_heads: int, ffn: int):
        super().__init__()
        self.kind = kind
        self.mix_norm = RMSNorm(d_model)
        self.mixer = (
            Attention(d_model, n_heads, n_kv_heads) if kind == "attn" else ShortConv(d_model)
        )
        self.post_mix_norm = RMSNorm(d_model)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn)
        self.post_ffn_norm = RMSNorm(d_model)

    def forward(self, x, past=None, use_cache=False):
        """Returns the block DELTA f_l(x), not the residual output.

        Returning x + f(x) here and then adding again in ProxyLM.forward made the
        model compute x <- 2x + f(x) and made LayerSkip dropout mask the residual
        stream instead of the layer's contribution. Found during the Phase-2 entry
        audit; Phase-1 artifacts produced before 2026-11-23 18:00 are labelled
        'pre-fix' and are not reproducible from this file.
        """
        m, cache = self.mixer(self.mix_norm(x), past, use_cache)
        h = x + self.post_mix_norm(m)
        delta = self.post_mix_norm(m) + self.post_ffn_norm(self.ffn(self.ffn_norm(h)))
        return delta, cache


class ProxyLM(nn.Module):
    """6-layer proxy with a tied head and instrumented exit points.

    `forward(ids, exits=[...])` returns the hidden state after each requested
    depth and the logits produced by the *shared* head (output_norm + tied
    embedding). No auxiliary head, no per-exit norm — the paper's `g`.
    """

    def __init__(self, vocab=1024, d_model=128, n_layers=6, n_heads=4, n_kv_heads=2,
                 ffn=384, tie_head=True):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.n_layers = n_layers
        self.tie_head = tie_head
        self.embed = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList(
            Block(d_model, "attn" if i % 2 == 0 else "conv", n_heads, n_kv_heads, ffn)
            for i in range(n_layers)
        )
        self.out_norm = RMSNorm(d_model)
        if not tie_head:
            self.lm_head = nn.Linear(d_model, vocab, bias=False)
        nn.init.normal_(self.embed.weight, std=0.02)

    # ---- the paper's shared head `g` -------------------------------------
    def head(self, h: torch.Tensor) -> torch.Tensor:
        h = self.out_norm(h)
        w = self.embed.weight if self.tie_head else self.lm_head.weight
        # logits in fp32: the target computes its head in fp32, and CE on fp16
        # logits over a 128k vocab is exactly the numeric trap Gate 2 hit.
        return (h.float() @ w.float().t())

    # ---- exit points ------------------------------------------------------
    def forward(self, ids, exits=(), use_cache=False, past=None, layer_keep=None,
                capture_hidden=False):
        """Run the stack once, collecting logits at each exit depth.

        Layer dropout is eq. 1: x_{l+1} = x_l + M(p_{l,t}) f_l(x_l), applied per
        sample. We multiply the block output by a per-sample 0/1 mask, which is
        the same arithmetic as the paper's remove/re-concatenate. The paper's
        *throughput* trick (physically removing dropped rows from the matmul) is
        NOT implemented — see the report's deviation table.
        """
        x = self.embed(ids)
        out = {}
        hiddens = {}
        caches = []
        L = self.n_layers
        for i, blk in enumerate(self.blocks):
            p = past[i] if past is not None else None
            y, cache = blk(x, p, use_cache)
            if layer_keep is not None:
                y = y * layer_keep[:, i].view(-1, 1, 1)
            x = x + y
            if use_cache:
                caches.append(cache)
            depth = i + 1
            if depth in exits:
                out[depth] = self.head(x)
            if capture_hidden and depth in exits:
                hiddens[depth] = x
        if L in exits and L not in out:  # pragma: no cover - exits always <= L
            out[L] = self.head(x)
        result = {"logits": out, "caches": caches if use_cache else None}
        if capture_hidden:
            result["hidden"] = hiddens
        return result

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_proxy(cfg: dict) -> ProxyLM:
    return ProxyLM(
        vocab=cfg.get("vocab", 1024),
        d_model=cfg.get("d_model", 128),
        n_layers=cfg.get("n_layers", 6),
        n_heads=cfg.get("n_heads", 4),
        n_kv_heads=cfg.get("n_kv_heads", 2),
        ffn=cfg.get("ffn", 384),
        tie_head=cfg.get("tie_head", True),
    )

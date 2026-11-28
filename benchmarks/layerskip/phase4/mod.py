"""Phase 4: Mixture-of-Depths (MoD) on top of the Phase-3 adaptive-depth stack.

Cumulative hierarchy, ONE mask per layer (no duplicated decisions):

    alive?            token has not exited                     (Phase 3, CALM/adaptive depth)
    more compute?     the exit controller wants to stop here   (Phase 3)
    layer executes?   Learning-to-Skip router p >= 0.5         (Phase 2)
    MoD selected?     this token is in the block's top-k set    (Phase 4)

    execute(l, t) = alive_t AND layer_exec(l, t) AND mod_selected(l, t)

MoD implements the paper (arXiv:2404.02258) as follows:

  * expert-choice routing: each block keeps the top-k tokens *per sequence*, ranked by a
    scalar router score, and k = capacity * T is fixed a priori, so the packed tensor is
    [B, k, D] and the computation graph is static (paper §3.1, §3.3, eq. 1)
  * the unselected tokens take the residual path: their block delta is exactly zero
  * self-attention for a block is computed over the selected subset only (the paper routes
    "both attention and MLP", so unselected tokens are neither updated nor attended to by
    that block), with each selected token keeping its ORIGINAL position for RoPE and the
    causal mask — no re-indexing
  * `router_weight`: the paper multiplies the block output by the router weight so the
    router sits on the gradient path. Two router modes are provided:
        "shared"  reuse the Phase-2 Learning-to-Skip probability as the ranking score AND
                  as the gate; the multiplicative weight is folded into that gate (documented
                  deviation, it is the same scalar already deciding execution)
        "indep"   a second scalar router w^T x per block, exactly the paper's r_l^i, whose
                  sigmoid multiplies the block output
  * capacity applies to the candidate set: tokens that already exited are not candidates,
    so MoD never spends budget on tokens that no longer compute (paper-consistent: exited
    tokens are not part of the sequence's compute)

Unlike Phase 2's `_routed_delta`, which loops over batch rows in Python, the packed path
here is vectorised over the batch: one gather per block, one scatter per block. That is
what makes its wall-clock measurable at all.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import rope_cache


# ------------------------------------------------------------------ routing


def topk_per_sequence(scores: torch.Tensor, candidates: torch.Tensor, k: int):
    """Expert-choice top-k, applied per sequence (paper: capacity C per batch element).

    Returns (mask [B,T] bool, idx [B,k] long of original positions, k used). A row with
    fewer candidates than k selects all of them; k is clamped so every row supplies k.
    """
    counts = candidates.sum(1)
    k = int(min(k, int(counts.min().item()))) if counts.numel() else 0
    if k <= 0:
        return torch.zeros_like(candidates), None, 0
    masked = scores.masked_fill(~candidates, float("-inf"))
    idx = masked.topk(k, dim=-1).indices
    idx, _ = torch.sort(idx, dim=-1)                 # keep causal order for attention
    mask = torch.zeros_like(candidates)
    mask.scatter_(1, idx, True)
    return mask & candidates, idx, k


def threshold_per_sequence(score: torch.Tensor, candidates: torch.Tensor, tau: float):
    """Causal decode-time rule: keep candidates whose score clears a calibrated tau."""
    mask = candidates & (score >= tau)
    return mask, None, int(mask.sum(1).max().item()) if mask.numel() else 0


def ragged_topk(scores: torch.Tensor, candidates: torch.Tensor, capacity: float):
    """Per-sequence expert-choice top-k with a budget that follows each row's candidates.

    Row b keeps k_b = round(capacity * |candidates_b|) tokens, i.e. capacity is a fraction
    of that row's CANDIDATE set (alive AND LTS-gated), which is the documented meaning of
    capacity in this file. The earlier single-k version clamped k to the batch's minimum
    candidate count, so the most-skipped sequence in the batch silently set the budget for
    every row and capacity 0.9 / 0.75 became indistinguishable.

    The packed tensor is still one rectangular [B, k_max] gather: rows that keep fewer
    tokens carry a validity mask, are excluded from the block's attention keys and get a
    zero delta, so the vectorised fast path is preserved.

    Returns (mask [B,T] bool, (idx [B,k_max], valid [B,k_max]) or (None, None), k_max).
    """
    if not candidates.is_floating_point():
        candidates = candidates.bool()
    counts = candidates.sum(1)
    if counts.numel() == 0 or int(counts.max().item()) == 0:
        return torch.zeros_like(candidates), (None, None), 0
    k_b = (capacity * counts.to(torch.float32)).round().to(torch.long)
    k_b = torch.where(counts > 0, k_b.clamp(min=1, max=int(counts.max().item())),
                      torch.zeros_like(k_b))
    k_max = int(k_b.max().item())
    masked = scores.masked_fill(~candidates, float("-inf"))
    idx = masked.topk(k_max, dim=-1).indices
    valid = torch.arange(k_max, device=scores.device).unsqueeze(0) < k_b.unsqueeze(1)
    valid = valid & candidates.gather(1, idx)
    # Build the mask from valid slots ONLY, into a spare column that is dropped. Scattering
    # `valid` over raw indices let the padded duplicates below land on a row's top-1 index
    # and overwrite its True with False, so a row whose k_b was below k_max silently lost a
    # token and realised capacity sat under the requested budget.
    mask_pad = torch.zeros(candidates.shape[0], candidates.shape[1] + 1,
                           dtype=torch.bool, device=candidates.device)
    mask_pad.scatter_(1, torch.where(valid, idx, torch.full_like(idx, candidates.shape[1])), True)
    mask = mask_pad[:, :candidates.shape[1]]
    # padding slots reuse the row's first real selection: they are zeroed and masked out of
    # attention, and pointing them at a REAL index keeps gather/scatter in range
    fill = idx[:, :1].expand(-1, k_max)
    idx = torch.where(valid, idx, fill)
    idx, order = torch.sort(idx, dim=-1)
    valid = valid.gather(1, order)
    return mask, (idx, valid), k_max


def scatter_delta(x: torch.Tensor, idx: torch.Tensor, delta_sel: torch.Tensor,
                  valid: torch.Tensor | None = None) -> torch.Tensor:
    """Merge packed deltas back to [B,T,D] without letting a padding slot overwrite a real one.

    Padding is scattered into a spare column T and dropped, so two slots can never target the
    same position (a plain `scatter_` with padded index 0 zeroed position 0's delta).
    """
    B, T, D = x.shape
    if valid is None:
        valid = torch.ones_like(idx, dtype=torch.bool)
    idx_sc = torch.where(valid, idx, torch.full_like(idx, T))
    gather = idx_sc.unsqueeze(-1).expand(-1, -1, D)
    out = x.new_zeros(B, T + 1, D)
    out.scatter_(1, gather, delta_sel)
    return out[:, :T]


# ------------------------------------------------------------------ packing


def _rope_gathered(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                   pos: torch.Tensor) -> torch.Tensor:
    """RoPE at each token's own position. x [B,H,k,D], pos [B,k]."""
    c = cos[pos].unsqueeze(1)
    s = sin[pos].unsqueeze(1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


def _attn_packed(mixer, hs: torch.Tensor, pos: torch.Tensor, cos, sin,
                 key_valid: torch.Tensor | None = None) -> torch.Tensor:
    """Attention over the SELECTED tokens only, at their original positions."""
    B, k, _ = hs.shape
    hd, nh = mixer.head_dim, mixer.n_heads
    q = mixer.q_proj(hs).view(B, k, nh, hd).transpose(1, 2)
    kk = mixer.k_proj(hs).view(B, k, mixer.n_kv_heads, hd).transpose(1, 2)
    v = mixer.v_proj(hs).view(B, k, mixer.n_kv_heads, hd).transpose(1, 2)
    q = _rope_gathered(q, cos, sin, pos)
    kk = _rope_gathered(kk, cos, sin, pos)
    if mixer.rep > 1:
        kk = kk.repeat_interleave(mixer.rep, dim=1)
        v = v.repeat_interleave(mixer.rep, dim=1)
    att = (q @ kk.transpose(-1, -2)) / math.sqrt(hd)
    allowed = pos.unsqueeze(2) >= pos.unsqueeze(1)         # [B,k,k] causal by position
    if key_valid is not None:
        # a padding slot is not part of the sequence: it is not a key. Padding queries would
        # otherwise attend only to -inf and produce NaN, so each row always allows itself.
        eye = torch.eye(k, dtype=torch.bool, device=hs.device).unsqueeze(0)
        allowed = (allowed & key_valid.unsqueeze(1)) | (eye & ~key_valid.unsqueeze(-1))
    att = att.masked_fill(~allowed.unsqueeze(1), float("-inf")).softmax(-1)
    o = (att @ v).transpose(1, 2).reshape(B, k, -1)
    return mixer.o_proj(o)


def packed_block_delta(blk, x: torch.Tensor, idx: torch.Tensor,
                       attn_mode: str = "packed",
                       valid: torch.Tensor | None = None) -> torch.Tensor:
    """Block delta for the selected tokens of each sequence.

    x [B,T,D], idx [B,k] (sorted original positions) -> delta_sel [B,k,D].

    attn_mode controls the mixer's key/value set:
      "packed"  paper §3.1: the block computes attention over the SELECTED tokens only,
                so an unselected token is neither updated nor attended to. This is what
                makes MoD save attention FLOPs as well as FFN FLOPs, and it is the mode
                the grid reports as "paper-faithful".
      "dense"   attention is computed over the full sequence (so every token, including a
                token frozen by an earlier exit, still contributes keys and values) and
                only the selected queries take the result; the FFN stays packed. This is
                the "route the MLP" variant, and it is the one that matches the parent's
                training distribution, where a LayerSkip-dropped token stays in the key
                set and only its residual is frozen.

    Short-conv blocks keep the (depthwise, cheap) convolution over the full sequence in
    both modes, because gathering before a kernel-7 depthwise conv would span the previous
    7 SELECTED tokens instead of the previous 7 positions and silently change the operator
    (the Phase-2 finding). Only the FFN, which is the expensive part, is restricted to the
    packed tokens.
    """
    B, T, D = x.shape
    k = idx.shape[1]
    gather = idx.unsqueeze(-1).expand(-1, -1, D)
    x_sel = x.gather(1, gather)
    if blk.kind == "attn" and attn_mode == "packed":
        cos, sin = rope_cache(T, blk.mixer.head_dim, blk.mixer.theta, x.device, x.dtype)
        pm_sel = blk.post_mix_norm(_attn_packed(blk.mixer, blk.mix_norm(x_sel), idx, cos, sin,
                                              key_valid=valid))
    elif blk.kind == "attn":
        pm_sel = blk.post_mix_norm(blk.mixer(blk.mix_norm(x))[0]).gather(1, gather)
    else:
        mixed, _ = blk.mixer(blk.mix_norm(x))              # full sequence, cheap depthwise
        pm_sel = blk.post_mix_norm(mixed).gather(1, gather)
    h = x_sel + pm_sel
    f = blk.ffn(blk.ffn_norm(h))
    out = pm_sel + blk.post_ffn_norm(f)
    if valid is not None:
        out = out * valid.unsqueeze(-1).to(out.dtype)      # padding slot: exactly zero delta
    return out


# ------------------------------------------------------------------ state


@dataclass
class ModResult:
    readout: torch.Tensor
    exit_depth: torch.Tensor
    exit_hist: dict
    execute: torch.Tensor                 # [B,L,T] bool: this token ran this block
    mod_selected: torch.Tensor            # [B,L,T] bool: MoD's own choice
    active_layers_per_token: float
    token_skip_rate: float
    block_tokens: list                    # tokens computed per block (packed size * B)
    router_scores: torch.Tensor           # [B,L,T]
    capacity_realised: float
    mod_block_pct: float                  # share of blocks that were not fully dense
    gate: torch.Tensor                    # [B,L,T] bool: passed the LTS gate (the candidate set)
    alive: torch.Tensor                   # [B,L,T] bool: token was still alive entering the block


class ModRouter(nn.Module):
    """Paper's scalar router r = w^T x, one per block. Used in "indep" mode only."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, 1, bias=False)
        nn.init.zeros_(self.proj.weight)

    def score(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.float()).squeeze(-1)            # [B,T] (sigmoid applied by caller)


class ModLM:
    """Phase-3 adaptive-depth forward with MoD blocks wired into the same mask."""

    def __init__(self, model, head=None, mod_routers: nn.ModuleList | None = None):
        self.model = model
        self.head = head
        self.mod_routers = mod_routers

    @torch.no_grad()
    def forward_mod(self, ids, exits=(2, 4, 6), controller=None, token_skip: bool = True,
                    capacity: float | None = None, router: str = "shared",
                    selection: str = "topk", tau_mod: float | None = None,
                    layer_keep=None, attn_mode: str = "packed") -> ModResult:
        model = self.model
        x = model.embed(ids)
        B, T, _ = x.shape
        dev = ids.device
        alive = torch.ones(B, T, dtype=torch.bool, device=dev)
        exit_depth = torch.full((B, T), exits[-1], dtype=torch.long, device=dev)
        readout = torch.zeros(B, T, model.vocab, device=dev)
        execute = torch.zeros(B, model.n_layers, T, dtype=torch.bool, device=dev)
        selected = torch.zeros(B, model.n_layers, T, dtype=torch.bool, device=dev)
        scores_all = torch.zeros(B, model.n_layers, T, device=dev)
        block_tokens, p_sum, n_acc = [], torch.zeros(B, T, device=dev), 0
        gate_mask = torch.zeros(B, model.n_layers, T, dtype=torch.bool, device=dev)
        alive_mask = torch.zeros(B, model.n_layers, T, dtype=torch.bool, device=dev)
        skip_slots = alive_slots = 0.0
        prev_lg = None

        for i, blk in enumerate(model.blocks):
            d = i + 1
            p_lts = model.routers[i].soft_prob(x)
            p_sum = p_sum + p_lts
            n_acc += 1
            gate = alive & (p_lts >= 0.5) if token_skip else alive
            skip_slots += float((alive & ~gate).sum())
            alive_slots += float(alive.sum())

            if router == "indep":
                raw = self.mod_routers[i].score(x)
                score = torch.sigmoid(raw)
            else:
                score = p_lts
            scores_all[:, i] = score

            if capacity is None or capacity >= 1.0:
                sel, idx, valid = gate, None, None
            elif selection == "topk":
                sel, (idx, valid), _ = ragged_topk(score, gate, capacity)
            else:
                sel, _, _ = threshold_per_sequence(score, gate, tau_mod if tau_mod is not None else 0.5)
                idx, valid = None, None

            n_sel = int(sel.sum())
            block_tokens.append(n_sel)
            if n_sel > 0:
                if idx is None:
                    # threshold/uncapped modes: build per-row index lists and pad to the max
                    rows = [sel[b].nonzero(as_tuple=False).squeeze(1) for b in range(B)]
                    k = int(max(r.numel() for r in rows))
                    idx = torch.zeros(B, k, dtype=torch.long, device=dev)
                    valid = torch.zeros(B, k, dtype=torch.bool, device=dev)
                    for b, r in enumerate(rows):
                        idx[b, :r.numel()] = r
                        valid[b, :r.numel()] = True
                else:
                    valid = torch.ones_like(idx, dtype=torch.bool)
                gather = idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
                delta_sel = packed_block_delta(blk, x, idx, attn_mode=attn_mode, valid=valid)
                if layer_keep is not None:
                    delta_sel = delta_sel * layer_keep[:, i].view(-1, 1, 1)
                if router == "indep":
                    r_sel = score.gather(1, idx)                     # paper eq. 1 weight
                    delta_sel = delta_sel * r_sel.unsqueeze(-1).to(delta_sel.dtype)
                delta_sel = delta_sel * valid.unsqueeze(-1).to(delta_sel.dtype)
                x = x + scatter_delta(x, idx, delta_sel, valid)
            execute[:, i] = sel
            selected[:, i] = sel & gate
            gate_mask[:, i] = gate
            alive_mask[:, i] = alive

            if d in exits:
                lg = model.head(x)
                if controller is None:
                    exit_now = alive & (d == exits[-1])
                elif d == exits[-1]:
                    exit_now = alive
                else:
                    from adaptive import exit_signals
                    sig = exit_signals(lg, prev_lg, p_sum / n_acc)
                    hidden = x if hasattr(controller, "head") else None
                    exit_now = controller.decide(d, sig, alive, hidden=hidden)
                if bool(exit_now.any()):
                    readout[exit_now] = lg[exit_now]
                    exit_depth[exit_now] = d
                    alive = alive & ~exit_now
                prev_lg = lg

        exe_f = execute.float()
        total_blocks = float(B * model.n_layers * T)
        return ModResult(
            readout=readout,
            exit_depth=exit_depth,
            exit_hist={int(d): int((exit_depth == d).sum()) for d in exits},
            execute=execute,
            mod_selected=selected,
            active_layers_per_token=float(exe_f.sum(1).mean()),
            token_skip_rate=(skip_slots / alive_slots) if alive_slots > 0 else 0.0,
            block_tokens=block_tokens,
            router_scores=scores_all,
            capacity_realised=float(exe_f.mean()),
            mod_block_pct=100.0 * sum(1 for n in block_tokens if n < B * T) / max(1, len(block_tokens)),
            gate=gate_mask,
            alive=alive_mask,
        )


# ------------------------------------------------------------------ profiling


def profile_routing(model, ids, capacity: float = 0.5, reps: int = 20,
                    attn_mode: str = "packed") -> dict:
    """Cost of the routing machinery itself, batched, one block, no exits.

    The question the brief asks is wall-clock, not FLOPs, so every stage is timed:
    router projection, top-k + index generation, gather, block, scatter, residual merge.
    """
    x = model.embed(ids)
    B, T, D = x.shape
    blk = model.blocks[0]
    router = model.routers[0]
    times = {}

    def timed(name, fn, n=reps):
        fn()
        t0 = time.perf_counter()
        for _ in range(n):
            out = fn()
        times[name] = round(1000.0 * (time.perf_counter() - t0) / n, 4)
        return out

    p = timed("router_projection_ms", lambda: router.soft_prob(x))
    cand = torch.ones_like(p, dtype=torch.bool)
    sel = timed("topk_index_ms", lambda: ragged_topk(p, cand, capacity))
    _, (idx, valid), k = sel
    gather = idx.unsqueeze(-1).expand(-1, -1, D)
    x_sel = timed("gather_ms", lambda: x.gather(1, gather))
    d_sel = timed("block_packed_ms", lambda: packed_block_delta(blk, x, idx, attn_mode=attn_mode,
                                                               valid=valid))
    def scatter():
        return x + scatter_delta(x, idx, d_sel, valid)
    timed("scatter_merge_ms", scatter)
    timed("block_dense_ms", lambda: blk(x)[0])
    busy = times["router_projection_ms"] + times["topk_index_ms"] + times["gather_ms"] + \
        times["scatter_merge_ms"]
    times["routing_overhead_ms"] = round(busy, 4)
    times["routing_pct_of_dense_block"] = round(100.0 * busy / max(times["block_dense_ms"], 1e-9), 3)
    times["packed_vs_dense_block"] = round(times["block_packed_ms"] / max(times["block_dense_ms"], 1e-9), 3)
    times["end_to_end_speedup_one_block"] = round(
        times["block_dense_ms"] / max(times["block_packed_ms"] + busy, 1e-9), 3)
    times["capacity"] = capacity
    times["attn_mode"] = attn_mode
    times["tokens_per_sequence_k"] = float((cand.sum(1) * capacity).round().float().mean())
    times["padded_width"] = int(idx.shape[1])
    return times


def decode_agreement(lm: ModLM, ids, capacity: float, tau_mod: float,
                     router: str = "shared") -> dict:
    """MoD's top-k is non-causal, so sampling must use a threshold instead (paper §3.5).

    Measure what that costs: how many of the teacher-forced top-k decisions a calibrated
    per-token threshold reproduces, and what capacity it actually produces.
    """
    res_topk = lm.forward_mod(ids, exits=(6,), controller=None, token_skip=False,
                              capacity=capacity, router=router, selection="topk")
    res_thr = lm.forward_mod(ids, exits=(6,), controller=None, token_skip=False,
                             capacity=capacity, router=router, selection="threshold", tau_mod=tau_mod)
    a = res_topk.mod_selected
    b = res_thr.mod_selected
    return {
        "agreement_pct": round(100.0 * float((a == b).float().mean()), 3),
        "iou": round(float((a & b).sum()) / max(1.0, float((a | b).sum())), 3),
        "capacity_topk": round(float(a.float().mean()), 4),
        "capacity_threshold": round(float(b.float().mean()), 4),
        "tau_mod": round(tau_mod, 4),
    }


def calibrate_mod_tau(lm: ModLM, ids, capacity: float, router: str = "shared",
                      iters: int = 14) -> tuple[float, float]:
    """Bisect the decode-time threshold on a held-out stream to hit the trained capacity."""
    lo, hi, best = 0.0, 1.0, None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        res = lm.forward_mod(ids, exits=(6,), controller=None, token_skip=False,
                             capacity=capacity, router=router, selection="threshold", tau_mod=mid)
        cap = res.capacity_realised
        if best is None or abs(cap - capacity) < abs(best[0] - capacity):
            best = (cap, mid)
        if cap > capacity:
            lo = mid                     # too many selected -> raise the bar
        else:
            hi = mid
    return best[1], best[0]

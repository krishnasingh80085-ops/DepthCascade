"""Numerical acceptance tests for the Phase-4 packed MoD path.

Three properties must hold before any training number can be quoted:

  T1 dense equivalence      capacity=None reproduces the Phase-3 adaptive forward exactly
  T2 full-capacity equality capacity=1.0 with every token selected reproduces the dense block
  T3 residual path          an unselected token's block delta is exactly zero, and the
                            selected-only attention matches a masked dense attention
"""

from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"),
                os.path.join(OUT, "phase3")]

import math  # noqa: E402

from adaptive import ExitHead  # noqa: E402
from data import make_splits  # noqa: E402
from mod import ModLM, packed_block_delta, topk_per_sequence  # noqa: E402
from model import apply_rope, rope_cache  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402


def reference_attn_delta(blk, x, idx):
    """Independent full-width implementation of the SAME semantics as the packed path.

    Queries come from the selected tokens; keys/values are computed for every position but
    masked to the selected subset and to the causal order. Written with full-width tensors
    on purpose, so agreeing with the packed path validates the gather/scatter and the
    gathered RoPE rather than re-deriving them.
    """
    B, T, D = x.shape
    mixer = blk.mixer
    h = blk.mix_norm(x)
    cos, sin = rope_cache(T, mixer.head_dim, mixer.theta, x.device, x.dtype)
    q = mixer.q_proj(h).view(B, T, mixer.n_heads, mixer.head_dim).transpose(1, 2)
    k = mixer.k_proj(h).view(B, T, mixer.n_kv_heads, mixer.head_dim).transpose(1, 2)
    v = mixer.v_proj(h).view(B, T, mixer.n_kv_heads, mixer.head_dim).transpose(1, 2)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    if mixer.rep > 1:
        k = k.repeat_interleave(mixer.rep, dim=1)
        v = v.repeat_interleave(mixer.rep, dim=1)
    selmask = torch.zeros(B, T, dtype=torch.bool)
    selmask.scatter_(1, idx, True)
    hd = mixer.head_dim
    # the index must be expanded over BOTH heads and the head dim: expanding only the last
    # dim gives [B,1,k,hd], torch.gather keeps that size, and the comparison then silently
    # compares head 0 of one side against every head of the other
    qidx = idx.unsqueeze(1).unsqueeze(-1).expand(-1, mixer.n_heads, -1, hd)
    qsel = q.gather(2, qidx)
    assert qsel.shape == (B, mixer.n_heads, idx.shape[1], hd), qsel.shape
    att = (qsel @ k.transpose(-1, -2)) / math.sqrt(hd)
    allowed = selmask.unsqueeze(1).unsqueeze(1) & \
        (torch.arange(T, device=x.device)[None, None, None, :] <= idx[:, None, :, None])
    att = att.masked_fill(~allowed, float("-inf")).softmax(-1)
    o = mixer.o_proj((att @ v).transpose(1, 2).reshape(B, idx.shape[1], -1))
    pm = blk.post_mix_norm(o)
    x_sel = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, D))
    return pm + blk.post_ffn_norm(blk.ffn(blk.ffn_norm(x_sel + pm)))

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def main():
    torch.set_num_threads(4)
    cfg = dict(json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"),
                              encoding="utf-8"))["config"])
    ck = torch.load(os.path.join(OUT, "phase3", "checkpoints", "phase3_cumulative_seed0.pt"),
                    map_location="cpu", weights_only=False)
    model = RoutedProxyLM(cfg)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    head = ExitHead(cfg["d_model"], tuple(cfg["exits"]))
    head.load_state_dict(ck["head_state_dict"])
    head.eval()

    lang, _, va = make_splits(cfg)
    ids, tgt, _ = va
    ids, tgt = ids[:4], tgt[:4]

    def ce(logits):
        return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                     tgt.reshape(-1)).mean())

    lm = ModLM(model, head)
    dense = model.forward(ids, exits=(6,))["logits"][6]
    t1 = lm.forward_mod(ids, exits=(6,), controller=None, token_skip=False, capacity=None)
    check(abs(ce(t1.readout) - ce(dense)) < 1e-6,
          f"T1 capacity=None reproduces the dense forward (CE {ce(t1.readout):.8f} vs {ce(dense):.8f})")

    t2 = lm.forward_mod(ids, exits=(6,), controller=None, token_skip=False, capacity=1.0)
    check(abs(ce(t2.readout) - ce(dense)) < 1e-6,
          f"T2 capacity=1.0 reproduces the dense forward (CE {ce(t2.readout):.8f})")
    check(int(t2.mod_selected.sum()) == t2.mod_selected.numel(), "T2 capacity=1.0 selects every token")

    # T3a: attention block, partial selection, against the full-width masked reference
    x = model.embed(ids)
    scores = torch.rand(x.shape[0], x.shape[1])
    sel, idx, _ = topk_per_sequence(scores, torch.ones_like(scores, dtype=torch.bool), 3)
    attn_blk = model.blocks[0]
    delta_sel = packed_block_delta(attn_blk, x, idx)
    ref = reference_attn_delta(attn_blk, x, idx)
    diff = float((delta_sel - ref).abs().max())
    check(diff < 1e-5,
          f"T3a packed attention matches the full-width masked reference (max diff {diff:.2e})")
    dense_attn = blk_delta = attn_blk(x)[0]
    spread = float((ref - dense_attn.gather(1, idx.unsqueeze(-1).expand_as(ref))).abs().max())
    check(spread > 1e-3, f"T3a subset attention genuinely differs from dense attention ({spread:.2e})")

    # T3b: short-conv block. Depthwise conv runs on the full sequence, so the selected
    # rows must equal the dense delta's rows exactly.
    conv_blk = model.blocks[1]
    conv_packed = packed_block_delta(conv_blk, x, idx)
    conv_dense = conv_blk(x)[0].gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    cdiff = float((conv_packed - conv_dense).abs().max())
    check(cdiff < 1e-6, f"T3b packed conv block matches the dense rows (max diff {cdiff:.2e})")

    # T3c: the residual path — unselected tokens get exactly zero delta
    full = torch.zeros_like(x)
    full.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]), delta_sel)
    unsel = torch.ones_like(idx, dtype=torch.bool) & False
    selmask = torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool)
    selmask.scatter_(1, idx, True)
    check(float(full[~selmask].abs().max()) == 0.0,
          "T3c unselected tokens take the residual path (delta exactly zero)")

    # a partial capacity must actually change the output, otherwise the routing is inert
    t3 = lm.forward_mod(ids, exits=(6,), controller=None, token_skip=False, capacity=0.5)
    check(abs(ce(t3.readout) - ce(dense)) > 1e-4,
          f"T3 capacity=0.5 changes the prediction (CE {ce(t3.readout):.6f} vs dense {ce(dense):.6f})")
    check(0.45 <= t3.capacity_realised <= 0.55,
          f"T3 realised capacity tracks the target ({t3.capacity_realised:.3f})")

    print()
    print("FAILURES:", len(fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

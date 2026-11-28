"""Phase 2 routed model: Learning-to-Skip on top of the Phase-1 LayerSkip model.

Nothing from Phase 1 is replaced. `RoutedProxyLM` subclasses the Phase-1 `ProxyLM`,
keeps its blocks, tied head, exits and its LayerSkip dropout, and adds one binary
router per block. With no routing state supplied the forward path is the Phase-1
path, so Phase-1 numbers stay reproducible from this class.

Per the paper (§2.3, Algorithm 1):
  * attention blocks: K and V are ALWAYS computed (they are context for the tokens
    that do run); query projection, attention and FFN are computed only for
    selected tokens
  * short-conv blocks carry no KV: a skipped token simply keeps its residual
  * causal masking is preserved because each selected query keeps its original
    position through the gather instead of being re-indexed
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1"))

from model import ProxyLM, rope_cache  # noqa: E402

from routing import BinaryRouter, RoutingState, STGumbel  # noqa: E402


class RoutedProxyLM(ProxyLM):
    def __init__(self, cfg: dict):
        super().__init__(
            vocab=cfg.get("vocab", 1024),
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 6),
            n_heads=cfg.get("n_heads", 4),
            n_kv_heads=cfg.get("n_kv_heads", 2),
            ffn=cfg.get("ffn", 384),
            tie_head=cfg.get("tie_head", True),
        )
        self.routers = nn.ModuleList(BinaryRouter(cfg.get("d_model", 128))
                                     for _ in range(self.n_layers))

    # ---------------------------------------------------------------- forward
    # --------------------------------------------------- training path (paper basic impl)
    def forward_train(self, ids, exits=(), tau: float = 1.0, generator=None,
                      layer_keep=None):
        """Forward with routers sampled per layer (straight-through Gumbel).

        Routing decisions must be made layer by layer because layer l's router sees
        the state produced by layer l-1, so this cannot be a mask applied from
        outside. Compute is dense-with-mask — the paper's *basic* implementation
        (§2.2): the layer runs on the whole batch and the output is multiplied by
        the mask. The packed gather/scatter path is used for measurement, not for
        training, and both are checked to agree numerically.
        """
        x = self.embed(ids)
        hard_masks, ste_masks, probs, out = [], [], [], {}
        for i, blk in enumerate(self.blocks):
            lg = self.routers[i].logits(x)                    # [B,T,2]
            p = torch.softmax(lg.float(), dim=-1)[..., 1].to(x.dtype)
            hard = STGumbel.apply(lg, tau, generator).to(x.dtype)
            m = hard - p.detach() + p                         # straight-through
            y, _ = blk(x)
            y = y * m.unsqueeze(-1)
            if layer_keep is not None:
                y = y * layer_keep[:, i].view(-1, 1, 1)
            x = x + y
            hard_masks.append(hard)
            ste_masks.append(m)
            probs.append(p)
            if (i + 1) in exits:
                out[i + 1] = self.head(x)
        # `masks` are the sampled 0/1 decisions (for reporting capacity); `ste_masks`
        # are the same values forward but carry the straight-through gradient, so the
        # capacity loss can actually train the routers.
        return {"logits": out, "masks": hard_masks, "ste_masks": ste_masks, "probs": probs}

    def forward(self, ids, exits=(), routing: RoutingState | None = None,
                layer_keep=None, collect_scores=False, capture_hidden=False,
                return_state=False, sparse: bool = True):
        """Run the stack; return logits at `exits` plus the routing state used.

        `layer_keep` is Phase 1's LayerSkip dropout ([B,L] 0/1 scalars). It is
        applied to the block's *delta* after routing, so the two mechanisms
        compose instead of one silently replacing the other.
        """
        x = self.embed(ids)
        B, T, _ = x.shape
        out, hiddens, gaps = {}, {}, []
        for i, blk in enumerate(self.blocks):
            mask = routing.mask_for_layer(i) if routing is not None else None
            if collect_scores:
                gaps.append(self.routers[i].gap(x))
            if mask is None:
                y, _ = blk(x)
            elif sparse:
                y = self._routed_delta(blk, x, mask)
            else:
                # paper §2.2 basic implementation: compute densely, then mask
                y, _ = blk(x)
                y = y * mask.unsqueeze(-1).to(y.dtype)
            if layer_keep is not None:
                y = y * layer_keep[:, i].view(-1, 1, 1)
            x = x + y
            depth = i + 1
            if depth in exits:
                out[depth] = self.head(x)
                if capture_hidden:
                    hiddens[depth] = x
        res = {"logits": out}
        if collect_scores:
            res["scores"] = torch.stack(gaps, dim=1)          # [B,L,T]
        if capture_hidden:
            res["hidden"] = hiddens
        if return_state:
            res["state"] = routing
        return res

    # ------------------------------------------------ sequential policy (deployment)
    def forward_with_policy(self, ids, exits=(), policy=None, layer_keep=None):
        """Route layer by layer using a policy(i, p) -> bool mask [B,T].

        This is the deployment path: layer l's decision is made from the state that
        layers < l actually produced, not from a dense reference pass. `policy=None`
        means dense (no skipping).
        """
        x = self.embed(ids)
        out, masks, probs = {}, [], []
        for i, blk in enumerate(self.blocks):
            p = self.routers[i].soft_prob(x)
            m = None if policy is None else policy(i, p)
            y, _ = blk(x)
            if m is not None:
                y = y * m.unsqueeze(-1).to(y.dtype)
            if layer_keep is not None:
                y = y * layer_keep[:, i].view(-1, 1, 1)
            x = x + y
            masks.append(torch.ones_like(p, dtype=torch.bool) if m is None else m)
            probs.append(p)
            if (i + 1) in exits:
                out[i + 1] = self.head(x)
        return {"logits": out, "masks": torch.stack(masks, 1),
                "probs": torch.stack(probs, 1)}

    # -------------------------------------------------------------- internals
    def _routed_delta(self, blk, x, mask: torch.Tensor) -> torch.Tensor:
        """Per-token block delta. Unselected tokens get exactly 0 (residual only)."""
        if not bool(mask.any()):
            return torch.zeros_like(x)
        if bool(mask.all()):
            y, _ = blk(x)
            return y

        B, T, D = x.shape
        delta = torch.zeros_like(x)
        for b in range(B):
            sel = mask[b].nonzero(as_tuple=False).squeeze(1)
            if sel.numel() == 0:
                continue
            xb = x[b:b + 1]
            if blk.kind == "attn":
                delta[b] = self._routed_attn_delta(blk, xb, sel)[0]
            else:
                delta[b] = self._routed_conv_delta(blk, xb, sel)[0]
        return delta

    def _routed_conv_delta(self, blk, xb, sel):
        """Short-conv block: the conv must see the real sequence, the FFN need not.

        Gathering tokens *before* a depthwise conv would make the kernel span the
        previous 7 SELECTED tokens instead of the previous 7 positions, which
        silently changes the operator. The conv therefore runs over the full
        sequence (it is depthwise, O(T*d*k), no d x d matmul) and only the FFN —
        the expensive part — is restricted to selected tokens.
        """
        T = xb.shape[1]
        mixed, _ = blk.mixer(blk.mix_norm(xb))                # full sequence, causal
        h = xb[0, sel] + blk.post_mix_norm(mixed)[0, sel]
        f = blk.ffn(blk.ffn_norm(h.unsqueeze(0)))
        block_out = h + blk.post_ffn_norm(f)[0]
        d = torch.zeros(1, T, xb.shape[-1], dtype=xb.dtype, device=xb.device)
        d[0, sel] = block_out - xb[0, sel]
        return d

    def _routed_attn_delta(self, blk, xb, sel):
        """Attention for selected queries; keys/values computed for all tokens."""
        mixer = blk.mixer
        T = xb.shape[1]
        n = sel.numel()
        h = blk.mix_norm(xb)                                   # [1,T,D]
        hd, nh = mixer.head_dim, mixer.n_heads
        cos, sin = rope_cache(T, hd, mixer.theta, xb.device, xb.dtype)
        k = mixer.k_proj(h).view(1, T, mixer.n_kv_heads, hd).transpose(1, 2)
        v = mixer.v_proj(h).view(1, T, mixer.n_kv_heads, hd).transpose(1, 2)
        cos_k, sin_k = cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
        k1, k2 = k[..., ::2], k[..., 1::2]
        k = torch.stack((k1 * cos_k - k2 * sin_k, k1 * sin_k + k2 * cos_k), dim=-1).flatten(-2)

        hs = h[0, sel].unsqueeze(0)                            # [1,n,D]
        q = mixer.q_proj(hs).view(1, n, nh, hd).transpose(1, 2)
        cos_q, sin_q = cos[sel].unsqueeze(0).unsqueeze(0), sin[sel].unsqueeze(0).unsqueeze(0)
        q1, q2 = q[..., ::2], q[..., 1::2]
        q = torch.stack((q1 * cos_q - q2 * sin_q, q1 * sin_q + q2 * cos_q), dim=-1).flatten(-2)

        if mixer.rep > 1:
            kk = k.repeat_interleave(mixer.rep, dim=1)
            vv = v.repeat_interleave(mixer.rep, dim=1)
        else:
            kk, vv = k, v
        att = (q @ kk.transpose(-1, -2)) / (hd ** 0.5)
        allowed = torch.arange(T, device=xb.device).unsqueeze(0) <= sel.unsqueeze(-1)
        att = att.masked_fill(~allowed, float("-inf")).softmax(-1)
        o = mixer.o_proj((att @ vv).transpose(1, 2).reshape(1, n, -1))

        hsel = xb[0, sel] + blk.post_mix_norm(o)[0]
        f = blk.ffn(blk.ffn_norm(hsel.unsqueeze(0)))
        block_out = hsel + blk.post_ffn_norm(f)[0]
        d = torch.zeros(1, T, xb.shape[-1], dtype=xb.dtype, device=xb.device)
        d[0, sel] = block_out - xb[0, sel]
        return d

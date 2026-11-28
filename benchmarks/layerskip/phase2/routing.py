"""Routing abstraction shared by Phase 2 (skip) and later phases (exit, MoD).

The cumulative model has three conditional-computation decisions that must compose
rather than fight, so they live in one object with one mask:

    alive?                      -> token has not exited (Phase 3: CALM)
    layer_execute?              -> this token runs this layer (Phase 2: Learning-to-Skip)
    mod_selected?               -> this token is in the expensive MoD subset (Phase 4)

    final_mask(l) = alive AND layer_execute(l) AND mod_selected(l)

Phase 2 fills `alive` with all-True (Phase-1 exits are whole-prefix, not per token) and
leaves `mod_selected` as None, which the combination treats as "no filtering". Phase 4
sets it later without changing any call site.

Paper (arXiv:2311.15436 §2.1):
    G(X|W_G) in {0,1}, mask M = G(X|W_G) in {0,1}^{B x T}, W_G in R^{d x 2}
    X_SL = F(X) * G(X) + X * (1 - G(X))                      (eq. 1-2)
    r = sum(M) / (B*T);  l_aux = sum_l (r_l - P)^2            (capacity loss)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- state


@dataclass
class RoutingState:
    """One routing decision set, shared by every layer of a forward pass."""

    alive: torch.Tensor | None = None            # [B,T] bool, None = all alive
    exit_depth: int | None = None                # whole-prefix exit (Phase 1/3)
    layer_exec: torch.Tensor | None = None       # [B,L,T] bool, 1 = execute
    mod_selected: torch.Tensor | None = None     # [B,L,T] bool, reserved for Phase 4
    scores: torch.Tensor | None = None           # [B,L,T] float, router logit gap
    target_capacity: float | None = None         # P from the paper

    def mask_for_layer(self, l: int) -> torch.Tensor | None:
        """Final per-token mask for layer l, or None when nothing is being skipped.

        `None` matters: the dense path must stay byte-identical to Phase 1 when no
        routing is active, otherwise Phase-1 numbers would stop being comparable.
        """
        parts = []
        if self.alive is not None:
            parts.append(self.alive)
        if self.layer_exec is not None:
            parts.append(self.layer_exec[:, l, :])
        if self.mod_selected is not None:
            parts.append(self.mod_selected[:, l, :])
        if not parts:
            return None
        out = parts[0]
        for p in parts[1:]:
            out = out & p
        return out

    def effective_layers_per_token(self) -> float | None:
        """Mean number of executed layers per token — the honest compute measure."""
        if self.layer_exec is None:
            return None
        m = self.layer_exec.float()
        if self.alive is not None:
            m = m * self.alive.float().unsqueeze(1)
        if self.mod_selected is not None:
            m = m * self.mod_selected.float()
        return float(m.sum(-2).mean())


# ------------------------------------------------------------------------- router


class STGumbel(torch.autograd.Function):
    """Straight-through Gumbel-Softmax: hard sample forward, soft gradient back.

    Paper Figure 1(b): binary variables are sampled in the forward pass and the soft
    probabilities carry the gradient. Implemented as the standard straight-through
    estimator `hard - p.detach() + p`, which is numerically identical forward and
    gives d/dlogits of the softmax backward.
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, tau: float, generator=None):
        # Gumbel argmax == argmax(logits + gumbel noise)
        u = torch.rand(logits.shape, generator=generator, device=logits.device)
        # Written as two statements on purpose: `-log(u).clamp_min(e)` parses as
        # `-(log(u).clamp_min(e))`, i.e. the negation happens BEFORE the clamp, the
        # second log then receives a negative number, returns NaN, and argmax over NaN
        # silently returns 0 for every token — a router that skips the entire batch.
        inner = (-torch.log(u.clamp_min(1e-10))).clamp_min(1e-10)
        g = -torch.log(inner)
        hard = torch.argmax(logits + g * tau, dim=-1)
        ctx.save_for_backward(logits)
        ctx.tau = tau
        return hard

    @staticmethod
    def backward(ctx, grad_hard):
        (logits,) = ctx.saved_tensors
        p = F.softmax(logits, dim=-1)
        # d p / d logits for cross-entropy-style use of p: p (e_j - p)
        grad = p * grad_hard.unsqueeze(-1)
        grad = grad - p * grad.sum(-1, keepdim=True)
        return grad / ctx.tau, None, None


class BinaryRouter(nn.Module):
    """One router per layer: W_G in R^{d x 2} applied to the layer's input state."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, 2, bias=False)
        nn.init.zeros_(self.proj.weight)   # start neutral: p=0.5, no early collapse

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.float()).to(x.dtype)

    def gap(self, x: torch.Tensor) -> torch.Tensor:
        """logit(execute) - logit(skip): the ranking signal used for top-k budgets."""
        lg = self.logits(x)
        return lg[..., 1] - lg[..., 0]

    def sample_mask(self, x: torch.Tensor, generator=None, tau: float = 1.0):
        """Hard 0/1 mask via straight-through Gumbel-Softmax (training path)."""
        lg = self.logits(x)
        hard = STGumbel.apply(lg, tau, generator)
        p = F.softmax(lg, dim=-1)
        # straight-through: forward is `hard`, backward sees `p`
        soft1 = p[..., 1]
        mask = hard.to(soft1.dtype) - soft1.detach() + soft1
        return mask, lg

    def soft_prob(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.logits(x), dim=-1)[..., 1]


def topk_mask(scores: torch.Tensor, capacity: float) -> torch.Tensor:
    """Exactly `capacity` fraction of tokens per layer, ranked by router score.

    Used for the *budget-controlled* evaluation: the learned aux loss only pushes the
    average towards P, so measuring quality at exactly P requires selection.
    """
    B, L, T = scores.shape
    # capacity is a fraction of ALL tokens in the batch for each layer, so the
    # ranking is over the flattened (B x T) set, not per batch row.
    n = max(1, min(B * T, int(round(capacity * B * T))))
    flat = scores.permute(1, 0, 2).reshape(L, B * T)
    idx = flat.argsort(dim=-1, descending=True)[:, :n]
    mask = torch.zeros(L, B * T, dtype=torch.bool, device=scores.device)
    mask.scatter_(1, idx, True)
    return mask.view(L, B, T).permute(1, 0, 2)


def capacity_loss(masks: list[torch.Tensor], target: float) -> torch.Tensor:
    """Paper §2.1: l_aux = sum_l (r_l - P)^2, one term per layer."""
    terms = []
    for m in masks:
        terms.append((m.float().mean() - target) ** 2)
    return torch.stack(terms).sum()


# --------------------------------------------------------------- compute accounting


def layer_flops(d_model: int, ffn: int, seq: int, kind: str, skipped: bool) -> float:
    """Analytic FLOPs for one layer, for one token — the *theoretical* quantity.

    Not a measurement. Split out so the report can never present it as speed.
    """
    # FFN: gate+up (2*d*ffn) + down (ffn*d), x2 for MAC->FLOP
    ffn_f = 2 * (2 * d_model * ffn + ffn * d_model)
    if kind == "attn":
        q = 2 * d_model * d_model
        kv = 2 * (2 * d_model * d_model)          # k and v are always computed
        o = 2 * d_model * d_model
        attn = 2 * 2 * seq * d_model              # scores + weighted sum, per head summed
        if skipped:
            return kv                             # paper Algorithm 1 line 2
        return q + kv + o + attn + ffn_f
    # short-conv block: in/out projections + depthwise conv over kernel 7
    conv = 2 * (d_model * d_model * 2) + 2 * 7 * d_model
    if skipped:
        return 0.0
    return conv + ffn_f

"""Early-exit loss and curricula — paper eq. 5-7.

Paper (arXiv:2404.16710 §4.1.2):
    eq. 5  J(X,Y,t) = sum_l  etilde(t,l) * J_CE(g(x_{l+1}), Y)       sum_l etilde = 1
    eq. 6  etilde(t,l) = C(t,l) e(l) / sum_i C(t,i) e(i)
    eq. 7  e(l) = e_scale * sum_{i=0}^{l} i                       for l < L-1
           e(L-1) = (L-1) + e_scale * sum_{i=0}^{L-2} i

Two curriculum functions are defined by the paper:
    C_rot,R   enable every R-th layer, rotate each iteration
    C_grad    enable from layer L-1 down to 0, one layer every T/(2L) steps

E2 replaces eq. 7 with an explicit final-depth anchor + equal split over the
remaining exits. That is a deliberate deviation, tested rather than assumed: with
a *tied* head the early-exit gradient flows into the embedding matrix, so the
weighting question here is not the same one the paper answered on untied Llama.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def e_of_l(L: int, e_scale: float = 1.0) -> list[float]:
    """Paper eq. 7, verbatim, for l = 0 .. L-1."""
    out = []
    for l in range(L):
        if l < L - 1:
            out.append(e_scale * sum(range(0, l + 1)))
        else:
            out.append((L - 1) + e_scale * sum(range(0, L - 1)))
    return out


def C_grad(t: int, T: int, L: int, l: int) -> int:
    """Paper's gradual curriculum: layer l enabled at t >= (L-1-l) * T/(2L).

    All layers are enabled by t = T/2, which is what "one layer at a time every
    T/2L iterations" over L layers implies.
    """
    if T <= 0:
        return 1
    return int(t >= (L - 1 - l) * (T / (2.0 * L)))


def C_rot(t: int, L: int, l: int, R: int = 2) -> int:
    """Paper's rotational curriculum C_rot,R."""
    return int((l % R) == (t % R))


def exit_weights(t: int, T: int, L: int, exits: list[int], scheme: str,
                 e_scale: float = 1.0, curriculum: str = "none",
                 final_anchor: float = 0.5) -> dict[int, float]:
    """Normalised per-exit weights etilde(t, .) over the configured exit set.

    `scheme`:
      "paper_eq7"  -> eq. 7 e(l), normalised over enabled exits (eq. 6)
      "anchor"     -> final depth gets `final_anchor`, the rest split equally
                      (E2's "improved intermediate loss weighting")
    Depth d in `exits` means "after executing d blocks", so its zero-based layer
    index is d-1 and e(l) is evaluated at l = d-1.
    """
    enabled = []
    for d in exits:
        l = d - 1
        if curriculum == "none":
            on = 1
        elif curriculum == "grad":
            on = C_grad(t, T, L, l)
        elif curriculum.startswith("rot"):
            R = int(curriculum.split(":")[1]) if ":" in curriculum else 2
            on = C_rot(t, L, l, R)
        else:
            raise ValueError(curriculum)
        if on:
            enabled.append(d)

    if not enabled:
        enabled = [max(exits)]
    if scheme == "none":  # control: plain CE at the deepest configured exit only
        return {max(enabled): 1.0}

    if scheme == "paper_eq7":
        raw = {d: e_of_l(L, e_scale)[d - 1] for d in enabled}
    elif scheme == "anchor":
        inter = [d for d in enabled if d != L]
        if L in enabled:
            raw = {L: final_anchor}
            for d in inter:
                raw[d] = (1.0 - final_anchor) / len(inter) if inter else 0.0
        else:
            raw = {d: 1.0 / len(enabled) for d in enabled}
    else:
        raise ValueError(scheme)

    total = sum(raw.values())
    if total <= 0:  # e(0) == 0 under eq.7: fall back to the deepest enabled exit
        return {max(enabled): 1.0}
    return {d: w / total for d, w in raw.items()}


def pooled_exit_loss(logits_by_depth: dict[int, torch.Tensor], targets: torch.Tensor,
                     weights: dict[int, float]) -> tuple[torch.Tensor, dict[int, float]]:
    """Paper eq. 5. Returns the weighted total and the per-exit unweighted CE."""
    per_exit = {}
    total = None
    for d, logits in logits_by_depth.items():
        w = weights.get(d, 0.0)
        ce_per_pos = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            targets.reshape(-1),
            reduction="none",
        ).view(targets.shape)
        per_exit[d] = ce_per_pos.mean().item()
        if w <= 0:
            continue
        term = ce_per_pos.mean() * w
        total = term if total is None else total + term
    if total is None:  # pragma: no cover - every condition has a weighted exit
        total = torch.zeros((), requires_grad=True)
    return total, per_exit

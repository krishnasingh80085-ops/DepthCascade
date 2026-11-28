"""Layer-dropout schedules — paper eq. 1-4, plus the suffix variant used in E4.

Paper (arXiv:2404.16710 §4.1.1):
    eq. 1  x_{l+1,t} = x_{l,t} + M(p_{l,t}) f_l(x_{l,t})       (per sample)
    eq. 2  p_{l,t}   = S(t) D(l) p_max
    eq. 3  D(l)      = exp(l ln2 / (L-1)) - 1                  (0 at layer 0, 1 at L-1)
    eq. 4  S_exp(t)  = exp(t ln2 / T) - 1                      (from-scratch curriculum)

Finetuning / continual pretraining uses S(t) = 1; pretraining from scratch uses
S_exp(t). This project *would* be a finetune of LFM3, so S(t)=1 is the
paper-correct regime for the target. The proxy is trained from scratch, so both
regimes exist as conditions: E1/E2 use S=1 (the project's real regime), E3 uses
S_exp (the paper's from-scratch regime).
"""

from __future__ import annotations

import math

import torch


def D_of_l(l: int, L: int) -> float:
    """Paper eq. 3, verbatim. Uses exp(l*ln2/(L-1)) - 1, i.e. 2^(l/(L-1)) - 1."""
    if L <= 1:
        return 0.0
    return math.exp(l * math.log(2) / (L - 1)) - 1.0


def S_exp(t: int, T: int) -> float:
    """Paper eq. 4, verbatim."""
    if T <= 0:
        return 1.0
    return math.exp(min(t, T) * math.log(2) / T) - 1.0


def p_of_l(l: int, L: int, p_max: float, S: float) -> float:
    """Paper eq. 2."""
    return max(0.0, min(1.0, S * D_of_l(l, L) * p_max))


def layer_keep_masks(batch: int, L: int, p_max: float, S: float, generator,
                     dtype=torch.float32) -> torch.Tensor:
    """Per-sample Bernoulli keep mask, shape [B, L].

    Returns 1.0 where the layer's output is kept. Drawing the mask per layer with
    shape [B] (then broadcasting over the hidden dim) matches "apply the dropout
    operation on each sample separately within a batch".
    """
    keep = torch.ones(batch, L, dtype=dtype)
    if p_max <= 0:
        return keep
    for l in range(L):
        p = p_of_l(l, L, p_max, S)
        if p <= 0:
            continue
        u = torch.rand(batch, generator=generator)
        keep[:, l] = (u >= p).to(dtype)
    return keep


def suffix_keep_masks(batch: int, L: int, p_suffix: float, exits: list[int],
                      generator, dtype=torch.float32) -> torch.Tensor:
    """E4: stochastic-depth-style *suffix* dropout.

    For each sample, with probability p_suffix, draw an exit depth d from `exits`
    and drop every block at index >= d. Each row of the resulting mask is a
    prefix, so the sample is evaluated as a genuinely shorter stack — the
    property a per-token router actually needs. Standard per-layer stochastic
    depth (drop i.i.d. interior layers) is deliberately not used: with only 6
    blocks it mostly destroys the stream instead of training an exit.
    """
    keep = torch.ones(batch, L, dtype=dtype)
    if p_suffix <= 0:
        return keep
    exits = [e for e in exits if 0 < e < L]
    if not exits:
        return keep
    for b in range(batch):
        if float(torch.rand(1, generator=generator)) < p_suffix:
            d = int(exits[int(torch.randint(0, len(exits), (1,), generator=generator))])
            keep[b, d:] = 0.0
    return keep


def expected_keep_fraction(L: int, p_max: float, S: float = 1.0) -> float:
    """Unused-at-runtime diagnostic: E[M] for one sample, for report sanity."""
    frac = 1.0
    for l in range(L):
        frac *= 1.0 - p_of_l(l, L, p_max, S)
    return frac


def schedule_table(L: int, p_max: float, T: int) -> list[dict]:
    """Per-depth dropout at t=0 and t=T, for the report's schedule section."""
    rows = []
    for l in range(L):
        rows.append({
            "layer_index_zero_based": l,
            "exit_depth_if_used_here": l + 1,
            "D_of_l_eq3": round(D_of_l(l, L), 6),
            "p_finetune_S1": round(p_of_l(l, L, p_max, 1.0), 6),
            "p_from_scratch_t0": round(p_of_l(l, L, p_max, S_exp(0, T)), 6),
            "p_from_scratch_tT": round(p_of_l(l, L, p_max, S_exp(T, T)), 6),
        })
    return rows

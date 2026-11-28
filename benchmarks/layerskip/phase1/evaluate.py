"""Per-depth quality / compute / latency measurement for the proxy.

Every number this module returns is produced by running the model. The one
analytic quantity is `theoretical_compute_fraction`, and it is kept in its own
field so it can never be mistaken for measured speed.
"""

from __future__ import annotations

import statistics
import time

import torch
import torch.nn.functional as F


@torch.no_grad()
def depth_metrics(model, ids, tgt, hard, exits, batch_chunk=16):
    """CE / PPL / top-1 / top-5 / agreement / entropy / margin / first divergence.

    `hard` marks positions whose target was randomly injected and is therefore
    unpredictable by construction — the honest "difficult token" split.
    """
    model.eval()
    L = model.n_layers
    n_pos = ids.shape[0] * ids.shape[1]
    per_depth = {}
    argmax_by_depth = {}
    first_div = torch.full((ids.shape[0], ids.shape[1]), 0, dtype=torch.long)
    max_depth_logits = None

    for start in range(0, ids.shape[0], batch_chunk):
        bi = ids[start:start + batch_chunk]
        bt = tgt[start:start + batch_chunk]
        bh = hard[start:start + batch_chunk]
        out = model(bi, exits=tuple(exits))["logits"]
        for d in exits:
            lg = out[d].float()
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), bt.reshape(-1),
                                 reduction="none").view(bt.shape)
            top5 = lg.topk(5, dim=-1).indices
            top1 = top5[..., 0]
            am = top1
            argmax_by_depth[d] = am
            p = lg.softmax(-1)
            ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
            srt = lg.topk(2, dim=-1).values
            margin = srt[..., 0] - srt[..., 1]
            acc = (top1 == bt)
            acc5 = (top5 == bt.unsqueeze(-1)).any(-1)
            rec = per_depth.setdefault(d, {
                "ce_sum": 0.0, "n": 0,
                "acc_sum": 0, "acc5_sum": 0,
                "ent_sum": 0.0, "margin_sum": 0.0, "conf_sum": 0.0,
                "ce_easy": 0.0, "n_easy": 0, "acc_easy": 0,
                "ce_hard": 0.0, "n_hard": 0, "acc_hard": 0,
                "ce_conf_hi": 0.0, "n_conf_hi": 0, "acc_conf_hi": 0,
            })
            rec["ce_sum"] += float(ce.sum())
            rec["n"] += ce.numel()
            rec["acc_sum"] += int(acc.sum())
            rec["acc5_sum"] += int(acc5.sum())
            rec["ent_sum"] += float(ent.sum())
            rec["margin_sum"] += float(margin.sum())
            rec["conf_sum"] += float(p.max(-1).values.sum())
            easy = bh == 0
            hh = bh == 1
            if easy.any():
                rec["ce_easy"] += float(ce[easy].sum())
                rec["n_easy"] += int(easy.sum())
                rec["acc_easy"] += int(acc[easy].sum())
            if hh.any():
                rec["ce_hard"] += float(ce[hh].sum())
                rec["n_hard"] += int(hh.sum())
                rec["acc_hard"] += int(acc[hh].sum())
            hi = p.max(-1).values >= 0.9
            if hi.any():
                rec["ce_conf_hi"] += float(ce[hi].sum())
                rec["n_conf_hi"] += int(hi.sum())
                rec["acc_conf_hi"] += int(acc[hi].sum())
        max_depth_logits = out[L]

    # first depth whose argmax differs from the full-depth argmax, per position
    full_am = argmax_by_depth[L]
    first_div = torch.full(full_am.shape, 0, dtype=torch.long)
    for d in sorted(exits):
        if d == L:
            continue
        differs = argmax_by_depth[d] != full_am
        first_div = torch.where((first_div == 0) & differs, torch.full_like(first_div, d), first_div)
    first_div = torch.where(first_div == 0, torch.full_like(first_div, L), first_div)

    rows = []
    for d in exits:
        r = per_depth[d]
        ppl = None
        ce = r["ce_sum"] / r["n"]
        rows.append({
            "depth": d,
            "depth_pct": round(100.0 * d / L, 3),
            "ce": round(ce, 6),
            "ppl": round(float(torch.tensor(ce).exp()), 6),
            "top1_pct": round(100.0 * r["acc_sum"] / r["n"], 4),
            "top5_pct": round(100.0 * r["acc5_sum"] / r["n"], 4),
            "agreement_with_full_pct": round(
                100.0 * float((argmax_by_depth[d] == full_am).float().mean()), 4),
            "entropy_nats": round(r["ent_sum"] / r["n"], 6),
            "logit_margin_mean": round(r["margin_sum"] / r["n"], 6),
            "mean_max_prob": round(r["conf_sum"] / r["n"], 6),
            "ce_easy": round(r["ce_easy"] / r["n_easy"], 6) if r["n_easy"] else None,
            "ce_hard": round(r["ce_hard"] / r["n_hard"], 6) if r["n_hard"] else None,
            "top1_easy_pct": round(100.0 * r["acc_easy"] / r["n_easy"], 4) if r["n_easy"] else None,
            "top1_hard_pct": round(100.0 * r["acc_hard"] / r["n_hard"], 4) if r["n_hard"] else None,
            "acc_when_conf_ge_0.9_pct": (
                round(100.0 * r["acc_conf_hi"] / r["n_conf_hi"], 4) if r["n_conf_hi"] else None),
            "frac_conf_ge_0.9_pct": round(100.0 * r["n_conf_hi"] / r["n"], 4),
        })

    fd_hist = {}
    for d in exits:
        fd_hist[str(d)] = round(100.0 * float((first_div == d).float().mean()), 4)
    positions = int(n_pos)

    return {
        "per_depth": rows,
        "first_divergence_depth_hist_pct": fd_hist,
        "mean_first_divergence_depth": round(float(first_div.float().mean()), 4),
        "positions_total": positions,
        "positions_per_depth": int(n_pos),
    }


@torch.no_grad()
def latency(model, exits, seq_len=64, batch=1, reps=30, warmup=5):
    """Measured forward latency at each exit depth, batch 1, fixed seq.

    Reports both the latency and the *executed* fraction of the stack. FLOP ratio
    is reported separately because it is not a measurement.
    """
    model.eval()
    L = model.n_layers
    ids = torch.zeros(batch, seq_len, dtype=torch.long) + 42
    rows = []
    for d in exits:
        for _ in range(warmup):
            model(ids, exits=(d,))
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            model(ids, exits=(d,))
            times.append((time.perf_counter() - t0) * 1e3)
        med = statistics.median(times)
        rows.append({
            "depth": d,
            "executed_layers": d,
            "executed_fraction": round(d / L, 4),
            "theoretical_compute_fraction": round((d / L) ** 1.0, 4),
            "median_ms_per_forward": round(med, 4),
            "tokens_per_s_prefill": round(batch * seq_len / (med / 1e3), 2),
            "ms_per_token_prefill": round(med / (batch * seq_len), 6),
        })
    full = next((r for r in rows if r["depth"] == L), rows[-1])
    for r in rows:
        r["measured_speedup_vs_full"] = round(full["median_ms_per_forward"] / r["median_ms_per_forward"], 4)
    return rows


@torch.no_grad()
def generation_quality(model, lang, exits, n_prompts=8, prompt_len=16, new_tokens=24, seed=99):
    """Greedy generation from each exit, compared with full-depth generation.

    Simple loop without a KV cache: correctness over speed, and it is cheap at
    this scale. `exact_match_pct` is the fraction of prompts whose continuation is
    token-identical to the full-depth continuation.
    """
    model.eval()
    L = model.n_layers
    ids, _ = lang.stream(n_prompts, prompt_len + new_tokens, seed + 977)
    prompts = ids[:, :prompt_len]
    reference = {L: prompts.clone()}
    for d in exit_depths_sorted(exits):
        cur = prompts.clone()
        for _ in range(new_tokens):
            out = model(cur, exits=(d,))["logits"][d]
            nxt = out[:, -1].argmax(-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        reference[d] = cur
    full = reference[L]
    rows = []
    for d in exit_depths_sorted(exits):
        gen = reference[d]
        same_cont = (gen[:, prompt_len:] == full[:, prompt_len:]).all(-1)
        token_match = (gen[:, prompt_len:] == full[:, prompt_len:]).float().mean()
        # a generated sequence is "well-formed" if it stays inside the active set
        in_vocab = bool((gen < lang.active).all())
        rows.append({
            "depth": d,
            "prompts": n_prompts,
            "new_tokens": new_tokens,
            "exact_continuation_match_pct": round(100.0 * float(same_cont.float().mean()), 4),
            "token_level_match_with_full_pct": round(100.0 * float(token_match), 4),
            "all_tokens_in_active_set": in_vocab,
        })
    return rows


def exit_depths_sorted(exits):
    return sorted(exits)

"""Phase-2 fine-tune: Learning-to-Skip added on top of the Phase-1 LayerSkip model.

Continues from the Phase-1 cumulative checkpoint (post-fix backbone). Nothing is
reinitialised: blocks, tied head and exits are loaded verbatim; only six binary
routers are new (one per block, zero-initialised so training starts neutral).

Loss (paper §2.1):  L = l_nll + lambda * l_aux,  l_aux = sum_l (r_l - P)^2
Phase 1's LayerSkip losses stay active in condition C and are switched off in B,
which is the only difference between them.
"""

from __future__ import annotations

import math
import time

import torch

from data import sample_batch
from dropout import S_exp, layer_keep_masks, suffix_keep_masks
from losses import exit_weights, pooled_exit_loss
from model_routed import RoutedProxyLM
from routing import capacity_loss


PHASE2_CONDITIONS = {
    "P2_B": {"label": "lts_only_diagnostic", "layerskip": False, "P": 0.5, "lam": 10.0},
    "P2_C": {"label": "layerskip_plus_lts", "layerskip": True, "P": 0.5, "lam": 10.0},
    "P2_C25": {"label": "layerskip_plus_lts_budget25", "layerskip": True, "P": 0.25, "lam": 10.0},
    # lambda sensitivity, measured with a differentiable capacity loss. Use only one
    # budget here: the lambda question is about constraint strength, not about P.
    "P2_C_lam1": {"label": "layerskip_plus_lts_lam1", "layerskip": True, "P": 0.5, "lam": 1.0},
}


def train_routed(name, cond, cfg, data, seed, init_state_dict, log=print):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)
    model = RoutedProxyLM(cfg)
    missing, unexpected = model.load_state_dict(init_state_dict, strict=False)
    router_keys = [k for k in missing if k.startswith("routers.")]
    assert len(router_keys) == cfg["n_layers"] and not unexpected, (missing, unexpected)

    L = cfg["n_layers"]
    steps = cfg["steps2"]
    exits = tuple(cfg["exits"]) if cond["layerskip"] else (L,)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr2"], weight_decay=cfg["weight_decay"],
                            betas=(0.9, 0.95))
    warmup = max(1, int(0.03 * steps))

    def lr_lambda(s):
        w = min(1.0, (s + 1) / warmup)
        return w * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / steps)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    hist, t0, tokens = [], time.perf_counter(), 0
    model.train()
    for step in range(steps):
        ids, tgt = sample_batch(data["train"], cfg["batch"], cfg["seq_len"], g,
                                data.get("on_the_fly_lang"))
        keep = None
        if cond["layerskip"]:
            keep = layer_keep_masks(ids.shape[0], L, cfg["p_max"], S_exp(step, steps), g)
            sk = suffix_keep_masks(ids.shape[0], L, 0.15, list(cfg["exits"]), g)
            keep = keep * sk

        out = model.forward_train(ids, exits=exits, tau=cfg["tau"], generator=g, layer_keep=keep)
        weights = exit_weights(step, steps, L, list(exits), "anchor", 1.0,
                              "grad" if cond["layerskip"] else "none", 0.5)
        ce, per_exit = pooled_exit_loss(out["logits"], tgt, weights)
        # The auxiliary capacity loss MUST be applied to the straight-through mask.
        # Applied to the sampled 0/1 mask it is a constant as far as autograd is
        # concerned (no gradient path to the router), which is exactly what the first
        # matrix run did: identical capacity trajectories for lambda=1 and lambda=10.
        aux = capacity_loss(out["ste_masks"], cond["P"])
        loss = ce + cond["lam"] * aux

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        tokens += ids.numel()

        if step % 50 == 0 or step == steps - 1:
            caps = [float(m.detach().mean()) for m in out["masks"]]
            rec = {"step": step, "loss": round(float(loss.item()), 6),
                   "ce": round(float(ce.item()), 6), "aux": round(float(aux.item()), 6),
                   "capacity_mean": round(sum(caps) / len(caps), 4),
                   "capacity_by_layer": [round(c, 4) for c in caps],
                   "per_exit_ce": {k: round(v, 6) for k, v in per_exit.items()},
                   "elapsed_s": round(time.perf_counter() - t0, 2)}
            hist.append(rec)
            log(f"  [{name} s{seed}] step {step:4d} ce {rec['ce']:.4f} aux {rec['aux']:.4f} "
                f"cap {rec['capacity_mean']:.3f} {rec['elapsed_s']:.0f}s")

    wall = time.perf_counter() - t0
    return {
        "model": model,
        "state_dict": model.state_dict(),
        "history": hist,
        "train": {
            "steps": steps, "tokens": tokens, "wall_s": round(wall, 2),
            "tok_per_s": round(tokens / wall, 2),
            "final_ce": hist[-1]["ce"], "final_aux": hist[-1]["aux"],
            "final_capacity_mean": hist[-1]["capacity_mean"],
        },
    }

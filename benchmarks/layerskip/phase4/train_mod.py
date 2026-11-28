"""Phase-4 fine-tune: Mixture-of-Depths over the Phase-3 cumulative stack.

Continues from the Phase-3 cumulative checkpoint. Nothing from Phases 1-3 is replaced:
the LTS routers, the exit heads and the dropout masks all stay, and the Phase-3 objective
is kept VERBATIM so that any quality change is attributable to MoD and not to a rewritten
loss.

What is new is one coherent execution mask (see mod.py):

    execute(l, t) = alive(t) AND lts_gate(l, t) AND mod_selected(l, t)

`alive` and `lts_gate` are Phase 3's; `mod_selected` is MoD's expert-choice top-k over the
candidate set {tokens that are alive and whose LTS gate fired}. MoD never spends budget on
a token that no longer computes, and it never re-decides a token the LTS router already
dropped: it ranks the survivors. With router_mode="shared" the ranking score IS the LTS
probability, so the two decisions it makes (execute? rank where?) inspect one projection.

Staged training (two stages, both measured in the log):

  stage 1  parent FROZEN, only the MoD router trains ("indep" only). Purpose: give the
           scalar router a calibrated start on top of the already-converged parent instead
           of letting it drift while the backbone re-adapts. For "shared" there is nothing
           to train in stage 1 (the ranking score is the LTS probability), so steps1 = 0.
  stage 2  JOINT: backbone, LTS routers, exit heads and the MoD router all train, with
           MoD in the forward.

The objective is Phase 3's, unmodified:

    CE at the token's own exit + CE at the final depth + 0.5*BCE(exit heads) + 10*l_aux

l_aux is the Phase-2 capacity loss on the LTS masks (P = 0.5). Nothing is optimised at
"full strength simultaneously" in the sense the brief warns about: stage 1 optimises the
router against a frozen parent, stage 2 resumes the same single objective the parent was
trained with.

Training capacity is fixed at 0.75 of the candidate set (mid-grid). The Phase-4 grid
evaluates 0.9 / 0.75 / 0.5 / 0.25, all against that one trained router, which is the
paper's own protocol (train at one capacity, sweep at inference).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"), os.path.join(OUT, "phase3")):
    sys.path.insert(0, p)

from adaptive import ExitHead  # noqa: E402
from data import make_splits, sample_batch  # noqa: E402
from dropout import S_exp, layer_keep_masks, suffix_keep_masks  # noqa: E402
from mod import ModRouter, packed_block_delta, ragged_topk, scatter_delta  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402
from routing import STGumbel, capacity_loss  # noqa: E402
from train_adaptive import sampled_exit_depths  # noqa: E402

TRAIN_CAPACITY = 0.75
LTS_TARGET = 0.5

CONDITIONS = {
    # one mask, one projection: the LTS probability ranks the LTS survivors. No new router.
    "P4_SHARED": {"label": "mod_hierarchical_shared_mask", "router": "shared", "steps1": 0,
                  "attn": "dense"},
    # paper eq. 1: a second scalar router r = w^T x whose sigmoid multiplies the block
    # output. Ablation that answers "is a second router worth its projection and its
    # duplicated decision?"
    "P4_INDEP": {"label": "mod_independent_router_ablation", "router": "indep", "steps1": 150,
                 "attn": "dense"},
}


def forward_mod_train(model, head, mod_routers, ids, exits, keep, gen, probs,
                      capacity, router_mode, tau=1.0, attn_mode="packed"):
    """One training forward with MoD inside the cumulative mask.

    The packed path is vectorised over the batch (one gather + one scatter per block), the
    same operator the inference forward uses, so what the router learns is what runs.
    """
    x = model.embed(ids)
    B, T, _ = x.shape
    exit_depth = (sampled_exit_depths(B, T, exits, gen, probs["p_shallow"])
                  if probs["mixed"] else torch.full((B, T), exits[-1], dtype=torch.long))
    out, hard, ste, head_out, sel_layers, blk_tokens = {}, [], [], {}, [], []
    for i, blk in enumerate(model.blocks):
        d = i + 1
        lg = model.routers[i].logits(x)
        p = torch.softmax(lg.float(), dim=-1)[..., 1].to(x.dtype)
        h = STGumbel.apply(lg, tau, gen).to(x.dtype)
        m = h - p.detach() + p
        gate = (h > 0.5) & (exit_depth >= d)
        score = (torch.sigmoid(mod_routers[i].score(x)).to(x.dtype)
                 if router_mode == "indep" else p.detach())
        sel, (idx, valid), _ = ragged_topk(score, gate, capacity)
        blk_tokens.append(int(sel.sum()))
        if idx is not None and int(sel.sum()) > 0:
            delta_sel = packed_block_delta(blk, x, idx, attn_mode=attn_mode, valid=valid)
            if keep is not None:
                delta_sel = delta_sel * keep[:, i].view(-1, 1, 1)
            if router_mode == "indep":
                # paper eq. 1: the router weight sits on the block output, so the router
                # is on the gradient path even though top-k itself is not differentiable.
                delta_sel = delta_sel * score.gather(1, idx).unsqueeze(-1).to(delta_sel.dtype)
            # the LTS gate's straight-through estimator, evaluated on the selected tokens
            delta_sel = delta_sel * m.gather(1, idx).unsqueeze(-1)
            delta_sel = delta_sel * valid.unsqueeze(-1).to(delta_sel.dtype)
            x = x + scatter_delta(x, idx, delta_sel, valid)
        sel_layers.append(sel)
        hard.append(h)
        ste.append(m)
        if d in exits:
            out[d] = model.head(x)
            if head is not None and d in head.exits:
                head_out[d] = head(d, x)
    return {"logits": out, "masks": hard, "ste_masks": ste, "head_logits": head_out,
            "exit_depth": exit_depth, "mod_selected": sel_layers, "block_tokens": blk_tokens}


def objective(out, tgt, exits):
    """Phase-3 objective, unchanged."""
    ce_all = {d: F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1),
                                 reduction="none").view(tgt.shape)
              for d, lg in out["logits"].items()}
    ed = out["exit_depth"]
    # masked SUM over tokens / token count: an empty exit bucket must not produce NaN
    # (Phase-3 bug, kept fixed here because the curriculum starts with p_shallow = 0)
    exit_num = sum((ce_all[d] * (ed == d).to(ce_all[d].dtype)).sum() for d in exits)
    ce_exit = exit_num / float(ed.numel())
    ce_full = ce_all[exits[-1]].mean()
    bce = torch.zeros((), device=ce_full.device)
    for d, logit in out["head_logits"].items():
        target = (ce_all[d].detach() <= ce_all[exits[-1]].detach()).float()
        bce = bce + F.binary_cross_entropy_with_logits(logit, target)
    bce = bce / max(1, len(out["head_logits"]))
    aux = capacity_loss(out["ste_masks"], LTS_TARGET)
    loss = ce_exit + ce_full + 0.5 * bce + 10.0 * aux
    return loss, ce_exit, ce_full, bce


def train(name, cond, cfg, data, seed, init_sd, head_sd, steps1, steps2, lr, log=print):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 404)
    model = RoutedProxyLM(cfg)
    model.load_state_dict(init_sd, strict=True)
    exits = tuple(cfg["exits"])
    head = ExitHead(cfg["d_model"], exits)
    head.load_state_dict(head_sd, strict=True)
    mod_routers = nn.ModuleList([ModRouter(cfg["d_model"]) for _ in range(cfg["n_layers"])])

    all_params = list(model.parameters()) + list(head.parameters()) + list(mod_routers.parameters())
    hist, t0, tokens = [], time.perf_counter(), 0
    total = max(1, steps1 + steps2)
    gstep = 0
    stages = []

    for stage, n_steps in ((1, steps1), (2, steps2)):
        if n_steps <= 0:
            stages.append({"stage": stage, "steps": 0, "frozen_parent": stage == 1,
                           "trainable_params": 0, "wall_s": 0.0,
                           "first_ce_full": None, "last_ce_full": None})
            continue
        frozen = stage == 1
        for prm in model.parameters():
            prm.requires_grad_(not frozen)
        for prm in head.parameters():
            prm.requires_grad_(not frozen)
        for prm in mod_routers.parameters():
            prm.requires_grad_(True)
        params = [prm for prm in all_params if prm.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg["weight_decay"],
                                betas=(0.9, 0.95))
        warmup = max(1, int(0.03 * n_steps))

        def lr_lambda(s, _n=n_steps, _w=warmup):
            return min(1.0, (s + 1) / _w) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / _n)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        model.train()
        head.train()
        mod_routers.train()
        s0, tk0 = time.perf_counter(), tokens

        for step in range(n_steps):
            ids, tgt = sample_batch(data["train"], cfg["batch"], cfg["seq_len"], g,
                                    data.get("on_the_fly_lang"))
            L = cfg["n_layers"]
            keep = layer_keep_masks(ids.shape[0], L, cfg["p_max"], S_exp(gstep, total), g)
            keep = keep * suffix_keep_masks(ids.shape[0], L, 0.15, list(exits), g)

            # mixed histories: same curriculum shape as Phase 3, driven by the GLOBAL step
            # so stage 2 resumes where stage 1 left the sampled depth distribution.
            p_shallow = (0.55 * min(1.0, gstep / max(1.0, 0.4 * total))
                         if cond["mixed"] else 0.0)
            out = forward_mod_train(model, head, mod_routers, ids, exits, keep, g,
                                   {"mixed": cond["mixed"], "p_shallow": p_shallow},
                                   TRAIN_CAPACITY, cond["router"], cfg["tau"],
                                   attn_mode=cond.get("attn", "packed"))
            loss, ce_exit, ce_full, bce = objective(out, tgt, exits)
            assert torch.isfinite(loss), f"non-finite loss at step {step}: {loss.item()}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tokens += ids.numel()
            ed = out["exit_depth"]

            if step % 25 == 0 or step == n_steps - 1:
                sel = torch.stack([s.float().mean() for s in out["mod_selected"]])
                rec = {"step": step, "global_step": gstep, "stage": stage,
                       "loss": round(float(loss.item()), 6),
                       "ce_exit": round(float(ce_exit.item()), 6),
                       "ce_full": round(float(ce_full.item()), 6),
                       "bce": round(float(bce.item()), 5),
                       "p_shallow": round(p_shallow, 3),
                       "mod_sel_frac": round(float(sel.mean()), 4),
                       "capacity_realised": round(
                           float(sum(out["block_tokens"]) / (len(out["block_tokens"]) * ids.shape[1])), 4),
                       "exit_mix": {str(d): round(float((ed == d).float().mean()), 3) for d in exits},
                       "frozen_parent": frozen,
                       "elapsed_s": round(time.perf_counter() - t0, 2)}
                hist.append(rec)
                log(f"  [{name} s{seed} st{stage}] step {step:4d} ce_full {rec['ce_full']:.4f} "
                    f"ce_exit {rec['ce_exit']:.4f} bce {rec['bce']:.3f} "
                    f"sel {rec['mod_sel_frac']:.2f} shallow {p_shallow:.2f} {rec['elapsed_s']:.0f}s")
            gstep += 1

        stage_hist = [r for r in hist if r["stage"] == stage]
        stages.append({"stage": stage, "steps": n_steps, "frozen_parent": frozen,
                       "trainable_params": int(sum(p.numel() for p in params)),
                       "wall_s": round(time.perf_counter() - s0, 2),
                       "tokens": tokens - tk0,
                       "first_ce_full": stage_hist[0]["ce_full"],
                       "last_ce_full": stage_hist[-1]["ce_full"]})

    wall = time.perf_counter() - t0
    final = hist[-1]
    return {"model": model, "head": head, "mod_routers": mod_routers, "history": hist,
            "stages": stages,
            "train": {"steps": steps1 + steps2, "steps1": steps1, "steps2": steps2,
                      "tokens": tokens, "wall_s": round(wall, 2),
                      "tok_per_s": round(tokens / wall, 2),
                      "train_capacity": TRAIN_CAPACITY,
                      "final_ce_full": final["ce_full"], "final_ce_exit": final["ce_exit"],
                      "final_bce": final["bce"],
                      "final_mod_sel_frac": final["mod_sel_frac"],
                      "mod_router_params": sum(p.numel() for p in mod_routers.parameters())}}


def main():
    global TRAIN_CAPACITY
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps1", type=int, default=150)
    ap.add_argument("--capacity", type=float, default=TRAIN_CAPACITY,
                    help="training capacity; 1.0 turns MoD off and is the same-script control")
    ap.add_argument("--steps2", type=int, default=350)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--conditions", default="P4_SHARED,P4_INDEP")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="",
                    help="suffix on checkpoint names, so a control run cannot overwrite")
    ap.add_argument("--out", default="phase4_train_raw.json")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    TRAIN_CAPACITY = args.capacity
    torch.set_num_threads(args.threads)

    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(p2["config"])
    lang, tr, va = make_splits(cfg)
    data = {"train": tr, "val": va, "on_the_fly_lang": lang}
    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)

    def parent_for(seed):
        rel = f"phase3/checkpoints/phase3_cumulative_seed{seed}.pt"
        path = os.path.join(OUT, rel)
        if not os.path.exists(path):
            raise SystemExit(f"no Phase-3 cumulative parent for seed {seed}: {path}")
        return path, rel

    results = []
    for name in args.conditions.split(","):
        base = CONDITIONS[name]
        for seed in [int(s) for s in args.seeds.split(",")]:
            parent_path, parent_rel = parent_for(seed)
            ck = torch.load(parent_path, map_location="cpu", weights_only=False)
            steps1 = args.steps1 if base["steps1"] > 0 else 0
            cond = {"mixed": True, "router": base["router"], "label": base["label"],
                    "attn": base.get("attn", "packed")}
            res = train(name, cond, cfg, data, seed, ck["state_dict"],
                        ck["head_state_dict"], steps1, args.steps2, args.lr)
            path = os.path.join(HERE, "checkpoints", f"phase4_{name}{args.tag}_seed{seed}.pt")
            torch.save({"state_dict": res["model"].state_dict(),
                        "head_state_dict": res["head"].state_dict(),
                        "mod_router_state_dict": res["mod_routers"].state_dict(),
                        "config": cfg, "condition": name, "cond": cond, "seed": seed,
                        "parent": parent_rel, "train_capacity": TRAIN_CAPACITY,
                        "steps1": steps1, "steps2": args.steps2, "lr": args.lr,
                        "label": "algorithm validated — proxy"}, path)
            results.append({"condition": name, "label": base["label"], "seed": seed,
                            "router": base["router"],
                            "checkpoint": os.path.relpath(path, OUT).replace("\\", "/"),
                            "train": res["train"], "stages": res["stages"],
                            "history": res["history"]})
            print(f"[done] {name} s{seed} ce_full {res['train']['final_ce_full']:.4f} "
                  f"sel {res['train']['final_mod_sel_frac']:.2f} "
                  f"({res['train']['wall_s']:.0f}s)")
    out_path = os.path.join(HERE, args.out)
    if args.append and os.path.exists(out_path):
        old = json.load(open(out_path, encoding="utf-8"))
        fresh = {(r["condition"], r["seed"]) for r in results}
        results = [r for r in old["runs"] if (r["condition"], r["seed"]) not in fresh] + results
        results.sort(key=lambda r: (r["condition"], r["seed"]))
    json.dump({"runs": results,
               "config": {"steps1": args.steps1, "steps2": args.steps2, "lr": args.lr,
                          "train_capacity": TRAIN_CAPACITY, "lts_target": LTS_TARGET,
                          "label": "algorithm validated — proxy"}},
              open(out_path, "w", encoding="utf-8"), indent=2)
    print(f"[write] phase4/{args.out} ({len(results)} runs)")


if __name__ == "__main__":
    main()

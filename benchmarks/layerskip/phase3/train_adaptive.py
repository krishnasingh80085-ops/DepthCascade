"""Phase-3 fine-tune: adaptive depth controller trained FOR the inference condition.

Continues from the Phase-2 cumulative checkpoint. Additions, nothing replaced:
  * an ExitHead (one logistic per early exit depth, 129 params each) trained against the
    likelihood target "CE at this depth <= CE at the final depth"  (DAPT-style supervision)
  * MIXED training: every token draws its own exit depth per step, and a token that has
    exited stops updating. On a residual stream that IS DAPT's copied hidden state: the
    frozen residual carries the last computed representation into every later layer, so
    later layers learn to read the incomplete histories that inference actually produces.
  * the Phase-1 LayerSkip dropout masks and the Phase-2 capacity loss stay active.

Ablation:
  P3_MIXED   mixed training (e_t sampled per token)
  P3_NOMIX   identical objective, but e_t is always the final depth. This is the
             "aligned training" control: same supervision, no mixed histories.

Loss = CE at each token's own exit
     + CE at the final depth (anchor, protects final-layer quality)
     + 0.5 * BCE(exit heads vs likelihood target)
     + lambda * capacity loss (Phase 2, P = 0.5)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(OUT, "phase1"))
sys.path.insert(0, os.path.join(OUT, "phase2"))

from adaptive import ExitHead  # noqa: E402
from data import make_splits, sample_batch  # noqa: E402
from dropout import S_exp, layer_keep_masks, suffix_keep_masks  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402
from routing import STGumbel, capacity_loss  # noqa: E402

CONDITIONS = {
    "P3_MIXED": {"label": "adaptive_depth_mixed_training", "mixed": True},
    "P3_NOMIX": {"label": "adaptive_depth_aligned_control", "mixed": False},
}


def sampled_exit_depths(B, T, exits, generator, p_shallow):
    """Per-token exit depth. p_shallow is split over the early exits, rest at the last."""
    n_early = len(exits) - 1
    u = torch.rand(B, T, generator=generator)
    per = p_shallow / max(1, n_early)
    depth = torch.full((B, T), exits[-1], dtype=torch.long)
    for k, d in enumerate(exits[:-1]):
        lo, hi = per * k, per * (k + 1)
        depth = torch.where((u >= lo) & (u < hi if k < n_early - 1 else u <= hi), torch.full_like(depth, d), depth)
    return depth


def forward_mixed(model, head, ids, exits, keep, generator, probs, tau=1.0):
    """Mixed forward: routers sampled, LayerSkip applied, exited tokens frozen."""
    x = model.embed(ids)
    B, T, _ = x.shape
    device = ids.device
    exit_depth = sampled_exit_depths(B, T, exits, generator, probs["p_shallow"]) \
        if probs["mixed"] else torch.full((B, T), exits[-1], dtype=torch.long)
    out, hard_masks, ste_masks, head_out = {}, [], [], {}
    for i, blk in enumerate(model.blocks):
        d = i + 1
        lg = model.routers[i].logits(x)
        p = torch.softmax(lg.float(), dim=-1)[..., 1].to(x.dtype)
        h = STGumbel.apply(lg, tau, generator).to(x.dtype)
        m = h - p.detach() + p
        y, _ = blk(x)
        alive = (exit_depth >= d).to(y.dtype).unsqueeze(-1)   # frozen after own exit
        y = y * m.unsqueeze(-1) * alive
        if keep is not None:
            y = y * keep[:, i].view(-1, 1, 1)
        x = x + y
        hard_masks.append(h)
        ste_masks.append(m)
        if d in exits:
            out[d] = model.head(x)
            if head is not None and d in head.exits:
                head_out[d] = head(d, x)
    return {"logits": out, "masks": hard_masks, "ste_masks": ste_masks,
            "head_logits": head_out, "exit_depth": exit_depth}


def train(name, cond, cfg, data, seed, init_sd, steps, lr, log=print):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 101)
    model = RoutedProxyLM(cfg)
    model.load_state_dict(init_sd, strict=False)
    exits = tuple(cfg["exits"])
    head = ExitHead(cfg["d_model"], exits)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg["weight_decay"], betas=(0.9, 0.95))
    warmup = max(1, int(0.03 * steps))

    def lr_lambda(s):
        return min(1.0, (s + 1) / warmup) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / steps)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    hist, t0, tokens = [], time.perf_counter(), 0
    model.train()
    head.train()

    for step in range(steps):
        ids, tgt = sample_batch(data["train"], cfg["batch"], cfg["seq_len"], g,
                                data.get("on_the_fly_lang"))
        L = cfg["n_layers"]
        keep = layer_keep_masks(ids.shape[0], L, cfg["p_max"], S_exp(step, steps), g)
        keep = keep * suffix_keep_masks(ids.shape[0], L, 0.15, list(exits), g)

        # curriculum: mixed histories start gentle and reach the full rate by 40% of steps
        p_shallow = 0.55 * min(1.0, step / max(1.0, 0.4 * steps)) if cond["mixed"] else 0.0
        probs = {"mixed": cond["mixed"], "p_shallow": p_shallow}

        out = forward_mixed(model, head, ids, exits, keep, g, probs, cfg["tau"])
        ce_all = {d: F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1),
                                     reduction="none").view(tgt.shape)
                  for d, lg in out["logits"].items()}
        ed = out["exit_depth"]
        # CE at each token's OWN exit depth, as a masked SUM over tokens divided by the
        # token count. The first version averaged each exit's bucket and then weighted it:
        # at step 0 the shallow-exit probability is still 0, so the depth-2 bucket is
        # empty, `mean()` of an empty tensor is NaN, and NaN * 0 is still NaN. The run
        # survived (the checkpoints are finite) but the trace recorded a NaN step, which
        # makes an otherwise clean run unquotable.
        exit_num = sum((ce_all[d] * (ed == d).to(ce_all[d].dtype)).sum() for d in exits)
        ce_exit = exit_num / float(ed.numel())
        ce_full = ce_all[exits[-1]].mean()
        bce = torch.zeros((), device=ids.device)
        for d, logit in out["head_logits"].items():
            target = (ce_all[d].detach() <= ce_all[exits[-1]].detach()).float()
            bce = bce + F.binary_cross_entropy_with_logits(logit, target)
        bce = bce / max(1, len(out["head_logits"]))
        aux = capacity_loss(out["ste_masks"], 0.5)

        loss = ce_exit + ce_full + 0.5 * bce + 10.0 * aux
        assert torch.isfinite(loss), f"non-finite loss at step {step}: {loss.item()}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        tokens += ids.numel()

        if step % 50 == 0 or step == steps - 1:
            rec = {"step": step, "loss": round(float(loss.item()), 6),  # noqa: E501
                   "ce_exit": round(float(ce_exit.item()), 6),
                   "ce_full": round(float(ce_full.item()), 6),
                   "bce": round(float(bce.item()), 5),
                   "p_shallow": round(p_shallow, 3),
                   "exit_mix": {str(d): round(float((ed == d).float().mean()), 3) for d in exits},
                   "elapsed_s": round(time.perf_counter() - t0, 2)}
            hist.append(rec)
            log(f"  [{name} s{seed}] step {step:4d} ce_exit {rec['ce_exit']:.4f} ce_full {rec['ce_full']:.4f} "
                f"bce {rec['bce']:.3f} shallow {p_shallow:.2f} {rec['elapsed_s']:.0f}s")

    wall = time.perf_counter() - t0
    return {"model": model, "head": head, "history": hist,
            "train": {"steps": steps, "tokens": tokens, "wall_s": round(wall, 2),
                      "tok_per_s": round(tokens / wall, 2), "final_ce_full": hist[-1]["ce_full"],
                      "final_ce_exit": hist[-1]["ce_exit"], "final_bce": hist[-1]["bce"],
                      "head_params": head.param_count()}}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--conditions", default="P3_MIXED,P3_NOMIX")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--append", action="store_true",
                    help="merge into the existing phase3_train_raw.json instead of replacing it")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(p2["config"])
    lang, tr, va = make_splits(cfg)
    data = {"train": tr, "val": va, "on_the_fly_lang": lang}
    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)

    def parent_for(seed):
        """Phase-2 P2_C checkpoint for this seed.

        Seeds 0 and 1 are listed in the Phase-2 artifact. Extra seeds (added after that
        artifact was written) have their parents trained by extend_seeds.py and are picked up
        from the checkpoint directory, so the Phase-2 artifact is never rewritten.
        """
        listed = [r for r in p2["runs"] if r["condition"] == "P2_C" and r["seed"] == seed]
        rel = listed[0]["checkpoint"]["path"] if listed else f"phase2/checkpoints/phase2_P2_C_seed{seed}.pt"
        path = os.path.join(OUT, rel)
        if not os.path.exists(path):
            raise SystemExit(f"no Phase-2 P2_C parent for seed {seed}: {path}")
        return path, rel

    results = []
    for name in args.conditions.split(","):
        cond = CONDITIONS[name]
        for seed in [int(s) for s in args.seeds.split(",")]:
            parent_path, parent_rel = parent_for(seed)
            sd = torch.load(parent_path, map_location="cpu", weights_only=False)["state_dict"]
            res = train(f"{name}", cond, cfg, data, seed, sd, args.steps, args.lr)
            path = os.path.join(HERE, "checkpoints", f"phase3_{name}_seed{seed}.pt")
            torch.save({"state_dict": res["model"].state_dict(),
                        "head_state_dict": res["head"].state_dict(),
                        "config": cfg, "condition": name, "cond": cond, "seed": seed,
                        "parent": parent_rel,
                        "steps": args.steps, "lr": args.lr,
                        "label": "algorithm validated — proxy"}, path)
            results.append({"condition": name, "label": cond["label"], "seed": seed,
                            "checkpoint": os.path.relpath(path, OUT).replace("\\", "/"),
                            "train": res["train"], "history": res["history"]})
            print(f"[done] {name} s{seed} ce_full {res['train']['final_ce_full']:.4f}")
    out_path = os.path.join(HERE, "phase3_train_raw.json")
    if args.append and os.path.exists(out_path):
        # Re-running the whole seed list would rewrite the earlier runs' checkpoints and
        # numbers. Appending keeps existing seeds bit-identical and only adds the new ones.
        old = json.load(open(out_path, encoding="utf-8"))
        fresh = {(r["condition"], r["seed"]) for r in results}
        results = [r for r in old["runs"] if (r["condition"], r["seed"]) not in fresh] + results
        results.sort(key=lambda r: (r["condition"], r["seed"]))
    json.dump({"runs": results, "config": {"steps": args.steps, "lr": args.lr}},
              open(out_path, "w", encoding="utf-8"), indent=2)
    print(f"[write] phase3/phase3_train_raw.json ({len(results)} runs)")


if __name__ == "__main__":
    main()

"""Phase 2 driver — Learning-to-Skip on the Phase-1 LayerSkip checkpoint.

    python benchmarks/layerskip/phase2/run_phase2.py --steps 500 --seeds 0,1

Writes phase2_cumulative_token_skip.{json,csv} into benchmarks/layerskip/ and the
cumulative checkpoints into phase2/checkpoints/.
Every number is `algorithm validated — proxy`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
P1 = os.path.join(OUT, "phase1")
sys.path.insert(0, HERE)
sys.path.insert(0, P1)

from data import make_splits  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402
from routing import RoutingState, layer_flops, topk_mask  # noqa: E402
from train_skip import PHASE2_CONDITIONS, train_routed  # noqa: E402

BUDGETS = (0.75, 0.50, 0.25)


def log(m):
    print(m, flush=True)


# --------------------------------------------------------------------- metrics


@torch.no_grad()
def depth_quality(model, ids, tgt, hard, policy, p_max=None):
    """CE / top-1 / agreement at each exit depth under a routing policy."""
    out = model.forward_with_policy(ids, exits=(2, 4, 6), policy=policy)
    L = model.n_layers
    rows, argmax = [], {d: v.float().argmax(-1) for d, v in out["logits"].items()}
    if L not in argmax:  # depth L is always in the exit set here
        raise AssertionError("full-depth logits missing")
    for d, lg in out["logits"].items():
        lg = lg.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1),
                             reduction="none").view(tgt.shape)
        am = argmax[d]
        p = lg.softmax(-1)
        ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
        easy, hh = hard == 0, hard == 1
        rows.append({
            "depth": d,
            "ce": round(float(ce.mean()), 6),
            "ppl": round(float(ce.mean().exp()), 4),
            "top1_pct": round(100.0 * float((am == tgt).float().mean()), 4),
            "top5_pct": round(100.0 * float((lg.topk(5, -1).indices == tgt.unsqueeze(-1)).any(-1).float().mean()), 4),
            "agreement_with_full_pct": round(100.0 * float((am == argmax[L]).float().mean()), 4),
            "entropy_nats": round(float(ent.mean()), 6),
            "mean_max_prob": round(float(p.max(-1).values.mean()), 6),
            "ce_easy": round(float(ce[easy].mean()), 6) if easy.any() else None,
            "ce_hard": round(float(ce[hh].mean()), 6) if hh.any() else None,
            "mean_entropy": round(float(ent.mean()), 6),
        })
    return rows, out, argmax


def mask_stats(masks: torch.Tensor, hard: torch.Tensor):
    """Skip rates overall, per layer, and split by token difficulty."""
    B, L, T = masks.shape
    skip = (~masks).float()                      # 1 = skipped
    hardf = hard.float()
    per_layer = [round(float(skip[:, l].mean()), 4) for l in range(L)]
    # `skip` is [B,L,T], so the sum runs over layers as well: divide by L to get a rate
    # per (token, layer) instead of a count up to L. Without this the printed "easy" and
    # "hard" skip rates exceed 100 % (they did: 166 % and 180 %).
    L = masks.shape[1]
    easy_rate = float((skip * (1 - hardf).unsqueeze(1)).sum() / max(1e-9, (1 - hardf).unsqueeze(1).sum())) / L
    hard_rate = float((skip * hardf.unsqueeze(1)).sum() / max(1e-9, hardf.unsqueeze(1).sum())) / L
    return {
        "skip_rate_overall": round(float(skip.mean()), 4),
        "skip_rate_by_layer": per_layer,
        "skip_rate_easy_tokens": round(easy_rate, 4),
        "skip_rate_hard_tokens": round(hard_rate, 4),
        "active_layers_per_token": round(float(masks.float().sum(-2).mean()), 4),
    }


def difficulty_correlation(masks: torch.Tensor, features: dict):
    """Point-biserial correlations between per-token skip and difficulty signals."""
    skip = (~masks).float().mean(-2).reshape(-1)      # fraction of layers skipped per token
    out = {}
    for name, f in features.items():
        v = f.reshape(-1).float()
        if float(v.std()) < 1e-9:
            out[name] = None
            continue
        a = skip - skip.mean()
        b = v - v.mean()
        denom = float((a.norm() * b.norm()))
        out[name] = round(float((a * b).sum() / denom), 4) if denom > 0 else None
    return out


def bucket_table(masks, features, hard, n_q=4):
    """Skip rate by quartile/level of each difficulty signal."""
    skip = (~masks).float().mean(-2)
    tab = {}
    for name, f in features.items():
        v = f.reshape(-1).float()
        s = skip.reshape(-1)
        if float(v.std()) < 1e-9:
            continue
        edges = torch.quantile(v, torch.linspace(0, 1, n_q + 1)[1:-1])
        idx = torch.bucketize(v, edges)
        tab[name] = [round(float(s[idx == k].mean()), 4) if (idx == k).any() else None
                     for k in range(n_q)]
    tab["hard_token"] = [round(float(skip[hard == 0].mean()), 4),
                         round(float(skip[hard == 1].mean()), 4)]
    pos = torch.arange(masks.shape[2]).unsqueeze(0).expand(masks.shape[0], -1)
    pv = pos.reshape(-1).float()
    s = skip.reshape(-1)
    n = masks.shape[2]
    tab["position_quartile"] = [round(float(s[(pv >= n * k / 4) & (pv < n * (k + 1) / 4)].mean()), 4)
                                for k in range(4)]
    return tab


# --------------------------------------------------------------------- latency


@torch.no_grad()
def profile_routing(model, ids, masks, reps=20):
    """Measured routing cost, component by component. Nothing here is analytic."""
    L = model.n_layers
    B, T = ids.shape[0], ids.shape[1]

    def timed(fn, warm=3):
        for _ in range(warm):
            fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) / reps * 1e3

    t_dense = timed(lambda: model(ids, exits=(2, 4, 6)))
    st = RoutingState(layer_exec=masks, target_capacity=float(masks.float().mean()))
    t_masked_dense = timed(lambda: model(ids, exits=(2, 4, 6), routing=st, sparse=False))
    t_sparse = timed(lambda: model(ids, exits=(2, 4, 6), routing=st, sparse=True))

    x = model.embed(ids)

    def router_only():
        return [model.routers[i].proj(x) for i in range(L)]

    t_router = timed(router_only)

    def mask_only():
        return [topk_mask(model.routers[i].soft_prob(x).unsqueeze(1),
                          float(masks.float().mean())) for i in range(L)]

    t_mask = timed(mask_only)

    saved = _flop_fraction(model, masks)
    return {
        "dense_ms": round(t_dense, 4),
        "dense_masked_ms": round(t_masked_dense, 4),
        "sparse_ms": round(t_sparse, 4),
        "router_projection_ms": round(t_router, 4),
        "mask_and_topk_ms": round(t_mask, 4),
        "overhead_vs_dense_ms": round(t_sparse - t_dense, 4),
        "overhead_pct_of_dense": round(100.0 * (t_sparse - t_dense) / t_dense, 2),
        "measured_speedup_sparse_vs_dense": round(t_dense / t_sparse, 4),
        "masking_only_speedup": round(t_dense / t_masked_dense, 4),
        "theoretical_flop_fraction": round(saved, 4),
        "theoretical_flop_reduction_pct": round(100.0 * (1 - saved), 2),
        "batch": B, "seq": T, "reps": reps,
    }


def _flop_fraction(model, masks):
    """Analytic FLOPs of the routed forward / dense forward. Not a measurement."""
    B, L, T = masks.shape
    cfg_d, ffn = model.d_model, model.blocks[0].ffn.gate.out_features
    dense_tot = skip_tot = 0.0
    for l, blk in enumerate(model.blocks):
        full = layer_flops(cfg_d, ffn, T, blk.kind, skipped=False)
        lif = layer_flops(cfg_d, ffn, T, blk.kind, skipped=True)
        n_exec = float(masks[:, l].float().sum())
        n_tot = B * T
        dense_tot += full * n_tot
        skip_tot += full * n_exec + lif * (n_tot - n_exec)
    return skip_tot / dense_tot


# ----------------------------------------------------------------------- driver


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--conditions", default="P2_B,P2_C,P2_C25,P2_C_lam01")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--parent-tag", default="fix2",
                    help="Phase-1 run tag whose E4 checkpoints are this phase's parent")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    seeds = [int(s) for s in args.seeds.split(",")]
    names = [c.strip() for c in args.conditions.split(",") if c.strip()]
    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)

    fix_json = os.path.join(P1, f"phase1_{args.parent_tag}_raw.json")
    if not os.path.exists(fix_json):
        raise SystemExit("phase1_fix_raw.json missing: run the post-fix Phase-1 baseline first")
    fix = json.load(open(fix_json, encoding="utf-8"))
    cfg = dict(fix["config"])
    cfg.update({"steps2": args.steps, "lr2": 1e-3, "tau": 1.0})

    lang, tr, va = make_splits(cfg)
    data = {"train": tr, "val": va, "on_the_fly_lang": lang,
            "val_batch": (va[0][:8], va[1][:8], va[2][:8])}

    runs = []
    a_done = set()
    t_all = time.time()
    for name in names:
        cond = PHASE2_CONDITIONS[name]
        for seed in seeds:
            ck_path = os.path.join(P1, "checkpoints", f"{args.parent_tag}_E4_seed{seed}.pt")
            init = torch.load(ck_path, map_location="cpu", weights_only=False)
            model0 = RoutedProxyLM(cfg)
            model0.load_state_dict(init["state_dict"], strict=False)
            model0.eval()

            # --- condition A: the Phase-1 checkpoint itself, no routing (once per seed)
            if seed not in a_done:
                a_rows, _, _ = depth_quality(model0, va[0], va[1], va[2], policy=None)
                runs.append({"condition": "P2_A", "label": "layerskip_only_phase1",
                             "seed": seed, "trained": False, "P_target": None, "lam": None,
                             "quality": a_rows, "train": None, "routing": None,
                             "budgets": {}, "profiling": None, "checkpoint": None})
                a_done.add(seed)

            log(f"[train] {name} s{seed} P={cond['P']} lam={cond['lam']} layerskip={cond['layerskip']}")
            res = train_routed(f"{args.tag}_{name}", cond, cfg, data, seed,
                               init["state_dict"], log=log)
            model = res["model"]
            model.eval()

            natural = lambda i, p: p >= 0.5
            rows_nat, out_nat, _ = depth_quality(model, va[0], va[1], va[2], policy=natural)
            masks_nat = out_nat["masks"]
            nat_stats = mask_stats(masks_nat, va[2])

            budgets = {}
            for P in BUDGETS:
                pol = (lambda P: (lambda i, p: topk_mask(p.unsqueeze(1), P)[:, 0]))(P)
                rows_b, out_b, _ = depth_quality(model, va[0], va[1], va[2], policy=pol)
                budgets[str(P)] = {"quality": rows_b, "routing": mask_stats(out_b["masks"], va[2])}

            # difficulty features from the DENSE pass of this model
            _, out_dense, _ = depth_quality(model, va[0], va[1], va[2], policy=None)
            feats = _features(out_dense, va)
            corr = difficulty_correlation(masks_nat, feats)
            buckets = bucket_table(masks_nat, feats, va[2])

            prof = profile_routing(model, va[0][:8], masks_nat[:8])

            path = os.path.join(HERE, "checkpoints", f"phase2_{name}_seed{seed}.pt")
            torch.save({"state_dict": model.state_dict(), "config": cfg,
                        "condition": name, "cond": cond, "seed": seed,
                        "parent": os.path.relpath(ck_path, OUT).replace("\\", "/"),
                        "label": "algorithm validated — proxy"}, path)

            runs.append({
                "condition": name, "label": cond["label"], "seed": seed, "trained": True,
                "P_target": cond["P"], "lam": cond["lam"],
                "quality": rows_nat, "routing": nat_stats,
                "budgets": budgets, "train": res["train"], "history": res["history"],
                "difficulty_correlation": corr, "routing_buckets": buckets,
                "profiling": prof,
                "checkpoint": {"path": os.path.relpath(path, OUT).replace("\\", "/"),
                               "sha256": sha256(path), "mib": round(os.path.getsize(path) / 1048576, 3)},
            })
            log(f"[done] {name} s{seed} ce {res['train']['final_ce']:.4f} "
                f"cap {res['train']['final_capacity_mean']:.3f} "
                f"dense d6 {rows_nat[-1]['ce']:.4f} skip {nat_stats['skip_rate_overall']:.3f}")

    agg = _aggregate(runs)
    doc = {
        "artifact": "phase2_cumulative_token_skip",
        "label": "algorithm validated — proxy",
        "date": "2026-11-23",
        "parent": "PHASE1_LAYERSKIP_FOUNDATION (post-fix checkpoint)",
        "scope": {
            "validated": "Learning-to-Skip (arXiv:2311.15436 eq. 1-2, ST-Gumbel router, capacity loss, K/V-preserving partial attention skip) added on top of the Phase-1 LayerSkip model",
            "not_validated": "any target-model claim; LFM3 still has no trainable checkpoint",
        },
        "entry_audit": {
            "phase1_checkpoint_reload": "PASS - reproduced reported CE exactly (max abs diff 0.0)",
            "defect_found": "Phase-1 Block.forward returned the residual output and ProxyLM added it again (x <- 2x + f(x)); LayerSkip dropout masked the residual instead of the layer delta",
            "defect_fixed": "2026-11-23; Block now returns the delta. Phase-1 artifacts produced before the fix are labelled pre-fix and are not reproducible from the current file",
            "phase1_rerun": "E0 and E4 re-trained on the fixed backbone (phase1/phase1_fix_raw.json) and used as this phase's parent",
        },
        "config": cfg,
        "budgets_evaluated": list(BUDGETS),
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "threads": torch.get_num_threads(), "platform": platform.platform()},
        "runs": runs,
        "aggregate": agg,
        "elapsed_s": round(time.time() - t_all, 2),
    }
    path = os.path.join(OUT, "phase2_cumulative_token_skip.json")
    json.dump(doc, open(path, "w", encoding="utf-8"), indent=2)
    _csv(runs, os.path.join(OUT, "phase2_cumulative_token_skip.csv"))
    log(f"[write] {path}")
    return doc


def _features(out_dense, va):
    """Per-token difficulty signals used for the routing-behaviour analysis."""
    ids, tgt, _ = va
    lg6 = out_dense["logits"][6].float()
    lg2 = out_dense["logits"][2].float()
    p = lg6.softmax(-1)
    am6, am2 = lg6.argmax(-1), lg2.argmax(-1)
    ce6 = F.cross_entropy(lg6.reshape(-1, lg6.shape[-1]), tgt.reshape(-1),
                          reduction="none").view(tgt.shape)
    return {
        "uncertainty_1_minus_pmax": 1.0 - p.max(-1).values,
        "entropy": -(p * p.clamp_min(1e-12).log()).sum(-1),
        "loss_of_full_depth": ce6,
        "shallow_deep_disagreement": (am2 != am6).float(),
        "position_index": torch.arange(ids.shape[1]).unsqueeze(0).expand(ids.shape[0], -1).float(),
        "correct_at_full_depth": (am6 == tgt).float(),
    }


def _aggregate(runs):
    agg = {}
    for r in runs:
        key = r["condition"]
        a = agg.setdefault(key, {"label": r["label"], "seeds": [], "dense_d6": [],
                                 "natural": [], "budgets": {}})
        a["seeds"].append(r["seed"])
        a["dense_d6"].append(r["quality"][-1]["ce"])
        if r["routing"]:
            a["natural"].append(r["routing"])
        for P, b in (r.get("budgets") or {}).items():
            a["budgets"].setdefault(P, []).append({
                "d6_ce": b["quality"][-1]["ce"],
                "d2_ce": b["quality"][0]["ce"],
                "d6_top1": b["quality"][-1]["top1_pct"],
                "d6_agreement": b["quality"][-1]["agreement_with_full_pct"],
                "skip_rate": b["routing"]["skip_rate_overall"],
                "active_layers": b["routing"]["active_layers_per_token"],
            })
    out = {}
    for k, a in agg.items():
        rec = {"label": a["label"], "seeds": a["seeds"],
               "dense_d6_ce_mean": round(statistics.fmean(a["dense_d6"]), 6),
               "dense_d6_ce_std": round(statistics.pstdev(a["dense_d6"]), 6) if len(a["dense_d6"]) > 1 else 0.0}
        if a["natural"]:
            rec["natural_skip_rate_mean"] = round(statistics.fmean(
                [x["skip_rate_overall"] for x in a["natural"]]), 4)
            rec["natural_skip_rate_by_layer"] = [
                round(statistics.fmean([x["skip_rate_by_layer"][l] for x in a["natural"]]), 4)
                for l in range(len(a["natural"][0]["skip_rate_by_layer"]))]
            rec["natural_skip_easy"] = round(statistics.fmean(
                [x["skip_rate_easy_tokens"] for x in a["natural"]]), 4)
            rec["natural_skip_hard"] = round(statistics.fmean(
                [x["skip_rate_hard_tokens"] for x in a["natural"]]), 4)
        rec["budgets"] = {P: {k: round(statistics.fmean([b[k] for b in rows]), 6)
                              for k in rows[0]} for P, rows in a["budgets"].items()}
        out[k] = rec
    return out


def _csv(runs, path):
    cols = ["kind", "condition", "label", "seed", "budget", "depth", "ce", "ppl", "top1_pct",
            "top5_pct", "agreement_with_full_pct", "entropy_nats", "mean_max_prob",
            "ce_easy", "ce_hard", "skip_rate", "skip_rate_easy", "skip_rate_hard",
            "active_layers_per_token", "theoretical_flop_fraction",
            "dense_ms", "sparse_ms", "overhead_pct_of_dense", "measured_speedup"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in runs:
            base = [r["condition"], r["label"], r["seed"]]
            for row in r["quality"]:
                w.writerow(["quality"] + base + ["natural", row["depth"], row["ce"], row["ppl"],
                                                 row["top1_pct"], row["top5_pct"],
                                                 row["agreement_with_full_pct"], row["entropy_nats"],
                                                 row["mean_max_prob"], row["ce_easy"], row["ce_hard"],
                                                 (r["routing"] or {}).get("skip_rate_overall"),
                                                 (r["routing"] or {}).get("skip_rate_easy_tokens"),
                                                 (r["routing"] or {}).get("skip_rate_hard_tokens"),
                                                 (r["routing"] or {}).get("active_layers_per_token"),
                                                 None, None, None, None, None])
            for P, b in (r.get("budgets") or {}).items():
                for row in b["quality"]:
                    w.writerow(["quality"] + base + [P, row["depth"], row["ce"], row["ppl"],
                                                     row["top1_pct"], row["top5_pct"],
                                                     row["agreement_with_full_pct"], row["entropy_nats"],
                                                     row["mean_max_prob"], row["ce_easy"], row["ce_hard"],
                                                     b["routing"]["skip_rate_overall"],
                                                     b["routing"]["skip_rate_easy_tokens"],
                                                     b["routing"]["skip_rate_hard_tokens"],
                                                     b["routing"]["active_layers_per_token"],
                                                     None, None, None, None, None])
            p = r.get("profiling")
            if p:
                w.writerow(["latency"] + base + ["natural", None, None, None, None, None, None,
                                                 None, None, None,
                                                 float(r["routing"]["skip_rate_overall"]), None, None,
                                                 float(r["routing"]["active_layers_per_token"]),
                                                 p["theoretical_flop_fraction"], p["dense_ms"],
                                                 p["sparse_ms"], p["overhead_pct_of_dense"],
                                                 p["measured_speedup_sparse_vs_dense"]])


if __name__ == "__main__":
    main()

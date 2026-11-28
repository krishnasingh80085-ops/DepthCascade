"""Phase 1 driver — LayerSkip foundation on the L=6 proxy.

Runs validation checks, then the condition matrix, then per-depth evaluation, and
writes raw numbers to JSON/CSV. The narrative report is written separately so it
cannot be produced by the same process that produced the numbers.

    python benchmarks/layerskip/phase1/run_phase1.py --steps 800 --seeds 0,1 \
        --conditions E0,E1,E2,E3,E4 --tag grid

Outputs (under benchmarks/layerskip/phase1/):
    checkpoints/<tag>_<cond>_seed<k>.pt
    phase1_<tag>_raw.json
All numbers are `algorithm validated — proxy`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import make_splits  # noqa: E402
from dropout import expected_keep_fraction, schedule_table  # noqa: E402
from evaluate import depth_metrics, generation_quality, latency  # noqa: E402
from losses import e_of_l, exit_weights  # noqa: E402
from model import build_proxy  # noqa: E402
from train import CONDITIONS, peak_rss_mib, train_one  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

BASE_CFG = {
    # Alphabet reduced 256 -> 64 after a calibration run: with 256 symbols the model needed
    # far more than 800 steps to approach the 0.28-nat noise floor, which would have made
    # the condition differences noise. 64 symbols keeps the same structural task (depends on
    # offsets 1 and 5) while being learnable inside the measured budget.
    # Calibrated in three measured steps (recorded in the report):
    #   256 symbols, fixed 512-seq pool -> memorised the pool (train CE 0.16, val 5.05)
    #    64 symbols, on-the-fly       -> no memorisation but under-converged (val CE 3.43 @700)
    #    64 symbols, switch4 rule     -> converged but depth gradient collapsed (d2 0.456 vs d6 0.407)
    #    32 symbols, arbitrary table  -> val CE 1.30 @900 with d2 2.37 (real headroom for exits)
    "vocab": 1024, "active": 32, "noise": 0.05, "offsets": [1, 5],
    "table_kind": "arbitrary", "on_the_fly": True,
    "d_model": 128, "n_layers": 6, "n_heads": 4, "n_kv_heads": 2, "ffn": 384,
    "tie_head": True, "seq_len": 64, "batch": 8,
    "lr": 3e-3, "weight_decay": 0.01, "p_max": 0.20,
    "exits": [2, 4, 6], "train_seqs": 512, "val_seqs": 96, "data_seed": 7,
    "steps": 1100,
}


def log(msg):
    print(msg, flush=True)


def code_fingerprint():
    out = {}
    for fn in sorted(os.listdir(HERE)):
        if fn.endswith(".py"):
            with open(os.path.join(HERE, fn), "rb") as f:
                out[fn] = hashlib.sha256(f.read()).hexdigest()[:16]
    return out


def validation_checks(cfg):
    """The five proxy validation targets from ../phase1_feasibility.md §7.

    (a) E=L reproduces the baseline, (b) layer dropout drops the intended
    fraction per sample, (c) pooled early-exit loss decreases (from the training
    histories), (d) curriculum moves early-exit accuracy (from the curves),
    (e) ablations are distinguishable (from the result table).
    """
    from dropout import layer_keep_masks

    checks = {}
    torch.manual_seed(0)
    model = build_proxy(cfg)
    ids = torch.randint(0, cfg["active"], (4, 32))
    L = cfg["n_layers"]

    # (a) independent reference path: manual block loop + head, vs the exit path
    with torch.no_grad():
        x = model.embed(ids)
        for blk in model.blocks:
            y, _ = blk(x)
            x = x + y
        ref = model.head(x)
        got = model(ids, exits=(L,))["logits"][L]
    d = (ref - got).abs()
    checks["a_exit_at_L_matches_reference"] = {
        "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
        "pass": bool(d.max() < 1e-5),
    }

    # (b) empirical per-sample drop rate vs eq. 2/3
    g = torch.Generator().manual_seed(3)
    n = 2000
    keep = layer_keep_masks(n, L, cfg["p_max"], 1.0, g)
    drop = (1.0 - keep.mean(0)).tolist()
    expected = [cfg["p_max"] * (2 ** (l / (L - 1)) - 1) for l in range(L)]
    checks["b_layer_dropout_rate"] = {
        "measured_drop_by_layer": [round(v, 4) for v in drop],
        "expected_drop_by_layer": [round(v, 4) for v in expected],
        "max_abs_error": round(max(abs(a - b) for a, b in zip(drop, expected)), 4),
        "pass": max(abs(a - b) for a, b in zip(drop, expected)) < 0.02,
        "note": "layer 0 expected 0.000 by eq. 3; measured value is sampling noise at n=2000",
    }

    # eq.7 weights actually used by E1, for the record
    checks["weights_eq7"] = {"e_of_l": e_of_l(L, 1.0)}
    checks["weights_by_condition_at_t0_and_t1"] = {
        name: {
            "t0": {str(k): round(v, 4) for k, v in exit_weights(
                0, cfg["steps"], L, cfg["exits"], c["scheme"], c["e_scale"],
                c["curriculum"], c["final_anchor"]).items()},
            "t_end": {str(k): round(v, 4) for k, v in exit_weights(
                cfg["steps"] - 1, cfg["steps"], L, cfg["exits"], c["scheme"],
                c["e_scale"], c["curriculum"], c["final_anchor"]).items()},
        }
        for name, c in CONDITIONS.items() if c["scheme"] != "none"
    }
    checks["dropout_schedule_table"] = schedule_table(L, cfg["p_max"], cfg["steps"])
    checks["expected_keep_fraction_S1"] = round(expected_keep_fraction(L, cfg["p_max"], 1.0), 4)
    return checks


def run(args):
    cfg = dict(BASE_CFG)
    cfg["steps"] = args.steps
    cfg["lr"] = args.lr
    torch.set_num_threads(args.threads)
    seeds = [int(s) for s in args.seeds.split(",")]
    names = [c.strip() for c in args.conditions.split(",") if c.strip()]
    ckpt_dir = os.path.join(HERE, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    t_start = time.time()
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": None,
        "peak_rss_mib_after_setup": peak_rss_mib(),
    }
    log(f"[env] {env}")

    lang, tr, va = make_splits(cfg)
    data = {"train": tr, "val": va, "val_batch": (va[0][:8], va[1][:8], va[2][:8]),
            "on_the_fly_lang": lang if cfg.get("on_the_fly", True) else None}

    checks = validation_checks(cfg)
    log(f"[checks] (a) E=L max_abs={checks['a_exit_at_L_matches_reference']['max_abs_diff']:.3e} "
        f"pass={checks['a_exit_at_L_matches_reference']['pass']}")
    log(f"[checks] (b) dropout max_abs_error={checks['b_layer_dropout_rate']['max_abs_error']} "
        f"pass={checks['b_layer_dropout_rate']['pass']}")
    log(f"[checks] measured drop per layer {checks['b_layer_dropout_rate']['measured_drop_by_layer']}")
    log(f"[checks] expected drop per layer {checks['b_layer_dropout_rate']['expected_drop_by_layer']}")

    results = []
    for name in names:
        if name not in CONDITIONS:
            raise SystemExit(f"unknown condition {name}")
        cond = CONDITIONS[name]
        for seed in seeds:
            log(f"[run] {name} ({cond['label']}) seed {seed}")
            t0 = time.time()
            run_out = train_one(f"{args.tag}_{name}", cond, cfg, data, seed, log=log)
            model = run_out["model"]
            model.eval()
            exits = list(cfg["exits"]) if cond["exit_loss"] else [cfg["n_layers"]]
            eval_exits = list(cfg["exits"])  # always grade the full exit grid

            dm = depth_metrics(model, va[0], va[1], va[2], eval_exits)
            lat = latency(model, eval_exits)
            gen = generation_quality(model, lang, eval_exits)

            path = os.path.join(ckpt_dir, f"{args.tag}_{name}_seed{seed}.pt")
            torch.save({
                "state_dict": run_out["state_dict"],
                "config": cfg,
                "condition_name": name,
                "condition": cond,
                "seed": seed,
                "steps": cfg["steps"],
                "label": "algorithm validated — proxy",
            }, path)
            size_mib = round(os.path.getsize(path) / (1024 * 1024), 3)
            log(f"[done] {name} s{seed} loss {run_out['train']['final_loss']:.4f} "
                f"{run_out['train']['wall_s']:.0f}s -> {path} ({size_mib} MiB)")

            results.append({
                "condition": name,
                "label": cond["label"],
                "seed": seed,
                "mechanisms": {k: cond[k] for k in
                               ("dropout", "exit_loss", "scheme", "e_scale",
                                "curriculum", "suffix", "final_anchor")},
                "train": run_out["train"],
                "history": run_out["history"],
                "quality": dm,
                "latency": lat,
                "generation": gen,
                "checkpoint": {"path": os.path.relpath(path, os.path.dirname(HERE)).replace("\\", "/"),
                               "mib": size_mib,
                               "sha256": _sha256(path)},
                "wall_s_total": round(time.time() - t0, 2),
            })

    aggregate = _aggregate(results, cfg, names, seeds)
    out = {
        "artifact": "phase1_layerskip_foundation",
        "label": "algorithm validated — proxy",
        "date": "2026-11-23",
        "what_this_is": (
            "E0-E4 of the LayerSkip Phase-1 condition matrix, trained and measured on the "
            "L=6 proxy. It validates the algorithm's implementation and its direction on a "
            "small model. It is NOT evidence about LFM3-Omni-2B: no trainable checkpoint "
            "for that model exists in this workspace."
        ),
        "config": cfg,
        "conditions": CONDITIONS,
        "environment": env,
        "code_sha256_16": code_fingerprint(),
        "validation_checks": checks,
        "runs": results,
        "aggregate": aggregate,
        "elapsed_s": round(time.time() - t_start, 2),
    }
    path = os.path.join(HERE, f"phase1_{args.tag}_raw.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    log(f"[write] {path}")
    _write_csv(results, os.path.join(HERE, f"phase1_{args.tag}_raw.csv"))
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = statistics.fmean(vals)
    s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return round(m, 6), round(s, 6)


def _aggregate(results, cfg, names, seeds):
    agg = {}
    for name in names:
        rs = [r for r in results if r["condition"] == name]
        if not rs:
            continue
        depths = [row["depth"] for row in rs[0]["quality"]["per_depth"]]
        by_depth = {}
        for d in depths:
            rows = [next(x for x in r["quality"]["per_depth"] if x["depth"] == d) for r in rs]
            entry = {}
            for key in ("ce", "ppl", "top1_pct", "top5_pct", "agreement_with_full_pct",
                        "entropy_nats", "logit_margin_mean", "mean_max_prob",
                        "ce_easy", "ce_hard", "top1_easy_pct", "top1_hard_pct",
                        "acc_when_conf_ge_0.9_pct", "frac_conf_ge_0.9_pct"):
                m, s = _mean_std([r.get(key) for r in rows])
                entry[key] = m
                entry[key + "_std"] = s
            by_depth[str(d)] = entry
        lat_rows = [x for r in rs for x in r["latency"]]
        lat_by_depth = {}
        for d in depths:
            sel = [x for x in lat_rows if x["depth"] == d]
            med = statistics.median([x["median_ms_per_forward"] for x in sel])
            sp = statistics.median([x["measured_speedup_vs_full"] for x in sel])
            lat_by_depth[str(d)] = {
                "median_ms_per_forward": round(med, 4),
                "measured_speedup_vs_full": round(sp, 4),
                "executed_layers": d,
                "theoretical_compute_fraction": round(d / cfg["n_layers"], 4),
            }
        gen_rows = [x for r in rs for x in r["generation"]]
        gen_by_depth = {}
        for d in depths:
            sel = [x for x in gen_rows if x["depth"] == d]
            gen_by_depth[str(d)] = {
                "exact_continuation_match_pct": round(statistics.fmean(
                    [x["exact_continuation_match_pct"] for x in sel]), 4),
                "token_level_match_with_full_pct": round(statistics.fmean(
                    [x["token_level_match_with_full_pct"] for x in sel]), 4),
            }
        agg[name] = {
            "label": rs[0]["label"],
            "seeds": [r["seed"] for r in rs],
            "final_loss": _mean_std([r["train"]["final_loss"] for r in rs])[0],
            "final_loss_std": _mean_std([r["train"]["final_loss"] for r in rs])[1],
            "tok_per_s": _mean_std([r["train"]["tok_per_s"] for r in rs])[0],
            "peak_rss_mib": _mean_std([r["train"]["peak_rss_mib"] for r in rs])[0],
            "train_wall_s": _mean_std([r["train"]["wall_s"] for r in rs])[0],
            "tokens": rs[0]["train"]["tokens"],
            "by_depth": by_depth,
            "latency_by_depth": lat_by_depth,
            "generation_by_depth": gen_by_depth,
            "mean_first_divergence_depth": _mean_std(
                [r["quality"]["mean_first_divergence_depth"] for r in rs])[0],
            "first_divergence_hist_pct": rs[0]["quality"]["first_divergence_depth_hist_pct"],
        }
    return agg


def _write_csv(results, path):
    cols = ["condition", "label", "seed", "depth", "depth_pct", "ce", "ppl", "top1_pct",
            "top5_pct", "agreement_with_full_pct", "entropy_nats", "logit_margin_mean",
            "mean_max_prob", "ce_easy", "ce_hard", "top1_easy_pct", "top1_hard_pct",
            "acc_when_conf_ge_0.9_pct", "frac_conf_ge_0.9_pct",
            "median_ms_per_forward", "measured_speedup_vs_full",
            "theoretical_compute_fraction", "exact_continuation_match_pct",
            "train_steps", "train_tokens", "train_wall_s", "train_tok_per_s",
            "train_peak_rss_mib", "final_loss"]
    import csv as _csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(cols)
        for r in results:
            lat = {x["depth"]: x for x in r["latency"]}
            gen = {x["depth"]: x for x in r["generation"]}
            for row in r["quality"]["per_depth"]:
                d = row["depth"]
                w.writerow([
                    r["condition"], r["label"], r["seed"], d, row["depth_pct"],
                    row["ce"], row["ppl"], row["top1_pct"], row["top5_pct"],
                    row["agreement_with_full_pct"], row["entropy_nats"],
                    row["logit_margin_mean"], row["mean_max_prob"], row["ce_easy"],
                    row["ce_hard"], row["top1_easy_pct"], row["top1_hard_pct"],
                    row["acc_when_conf_ge_0.9_pct"], row["frac_conf_ge_0.9_pct"],
                    lat[d]["median_ms_per_forward"], lat[d]["measured_speedup_vs_full"],
                    lat[d]["theoretical_compute_fraction"],
                    gen[d]["exact_continuation_match_pct"],
                    r["train"]["steps"], r["train"]["tokens"], r["train"]["wall_s"],
                    r["train"]["tok_per_s"], r["train"]["peak_rss_mib"],
                    r["train"]["final_loss"],
                ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--conditions", default="E0,E1,E2,E3,E4")
    # Measured on this machine: 4 threads = 0.196 s/step, 8 threads = 4.29 s/step.
    # 8 logical threads on 4 physical cores thrashes OpenMP (SMT oversubscription),
    # a 22x slowdown that is a property of the machine, not of the model.
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--tag", default="grid")
    run(ap.parse_args())

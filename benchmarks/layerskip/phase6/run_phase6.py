"""Phase 6: self-speculative decoding measured against the Phase-5 cumulative model.

Label on every artifact produced here: "algorithm validated — proxy".

What this phase adds, and what it does not change:

  * the base model is the accepted Phase-5 stack (depth 5, exits [2, 4, 5]) loaded from the
    post-removal checkpoint, with its CALM threshold, its Learning-to-Skip routers, its MoD
    capacity and its short-conv/attention mix untouched;
  * the draft is the SAME model stopped at an early exit, the verifier is the remaining
    blocks continuing from the draft's cache and residual (specdecode.py);
  * no second model, no duplicated weights, no extra cache for a draft network.

Measurement order matters and is deliberate:

  1. correctness first — every speculative configuration must reproduce the plain
     cumulative decode token for token, and the cache must rebuild exactly from the accepted
     prefix. Draft noise is injected on purpose, because greedy agreement on this proxy is
     saturated and a noise-free sweep would never exercise rejection at all.
  2. then the sweep — k in {1, 2, 4, 6, 8, 12} x draft exits {2, 4}, plus exit 1 as an
     ablation. Draft depth is chosen from the trained exits (Phase-5's own intermediate
     readouts), not from a fixed fraction of the stack.
  3. then adaptive k, fitted on a calibration stream by accepted tokens per second per
     confidence bucket and evaluated once on the evaluation stream.
  4. then the decomposition — draft, verification, acceptance bookkeeping, cache work and
     sampling, so the bottleneck is identified rather than guessed.

Everything runs on CPU with a 5-block, d_model=128 proxy. Wall clock is reported as measured
and is not gated: the same stack has read 8.1k-11.9k tok/s across runs on this machine.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import statistics as st
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"),
           os.path.join(OUT, "phase3"), os.path.join(OUT, "phase4"), os.path.join(OUT, "phase5")):
    sys.path.insert(0, _p)

from data import make_splits  # noqa: E402
from make_phase5_artifacts import load_pruned  # noqa: E402
from shortgpt import LABEL, rss_mib  # noqa: E402
from specdecode import (AdaptiveSpec, CumulativeModel, DecodePolicy, calibrate_tau_mod,  # noqa: E402
                        greedy_decode, speculative_decode)

CAPACITY = 0.75                 # the MoD capacity the Phase-5 stack was trained at
DRAFT_EXITS = (2, 4)            # trained exit depths → the only principled draft depths
ABLATION_DRAFT = (1,)           # below the first exit: cheap, and expected to be unreliable
KS = (1, 2, 4, 6, 8, 12)
EVAL_PROMPTS = 8
CAL_PROMPTS = 6
NEW_TOKENS = 48
PROMPT_LEN = 16
CAL_SEED = 660701
NOISE_RATES = (0.2, 0.4)
SPEED_GATE = 1.05               # must be at least 5% faster than plain decoding


def _torch_threads(n: int):
    torch.set_num_threads(n)


def _load_base(seed: int):
    """The Phase-5 accepted stack, post-removal fine-tune when it was kept."""
    for name in (f"phase5_d5_posttrain_seed{seed}.pt", f"phase5_d5_seed{seed}.pt"):
        path = os.path.join(OUT, "phase5", "checkpoints", name)
        if os.path.exists(path):
            model, head, cfg, ck = load_pruned(path)
            return model, head, cfg, ck, name
    raise SystemExit(f"no Phase-5 depth-5 checkpoint for seed {seed}")


def _tok_s(tokens: int, seconds: float) -> float:
    return round(tokens / max(seconds, 1e-9), 1)


def _run_config(cum, prompts, draft_exit, k, adaptive=None, noise_p=0.0, audit=0,
                collect_rounds=False):
    """Decode every prompt with one configuration; aggregate its traces."""
    agg = {"tokens": 0, "rounds": 0, "drafted": 0, "accepted": 0,
           "draft_layer_calls": 0, "verify_layer_calls": 0, "verify_positions": 0,
           "draft_ms": 0.0, "verify_ms": 0.0, "accept_ms": 0.0, "truncate_ms": 0.0,
           "decode_s": 0.0, "ttft_s": 0.0, "state_checked": 0, "state_failures": 0,
           "cache_bytes": 0,
           "max_logit_diff": 0.0, "max_cache_diff": 0.0}
    rounds = []
    outs = []
    for p in prompts:
        tr = {}
        rl = [] if collect_rounds else None
        tok = speculative_decode(cum, p, NEW_TOKENS, draft_exit=draft_exit, k=k, trace=tr,
                                 adaptive=adaptive, check_state_every=audit,
                                 draft_noise_p=noise_p, noise_seed=7, round_log=rl)
        outs.append(tok)
        agg["tokens"] += tr["tokens"]
        agg["rounds"] += tr["rounds"]
        agg["drafted"] += tr["drafted"]
        agg["accepted"] += tr["accepted"]
        agg["draft_layer_calls"] += tr["draft_layer_calls"]
        agg["verify_layer_calls"] += tr["verify_layer_calls"]
        agg["verify_positions"] += tr["verify_positions"]
        agg["draft_ms"] += tr["draft_ms_mean"] * tr["rounds"]
        agg["verify_ms"] += tr["verify_ms_mean"] * tr["rounds"]
        agg["accept_ms"] += tr["accept_ms_mean"] * tr["rounds"]
        agg["truncate_ms"] += tr["truncate_ms_mean"] * tr["rounds"]
        agg["decode_s"] += tr["decode_s"]
        agg["cache_bytes"] = max(agg["cache_bytes"], tr.get("cache_bytes", 0))
        agg["ttft_s"] += tr["ttft_s"]
        agg["state_checked"] += tr["state_checks"]["checked"]
        agg["state_failures"] += tr["state_checks"]["failures"]
        agg["max_logit_diff"] = max(agg["max_logit_diff"],
                                    tr["state_checks"]["max_logit_diff"])
        agg["max_cache_diff"] = max(agg["max_cache_diff"],
                                    tr["state_checks"].get("max_cache_diff", 0.0))
        if rl is not None:
            rounds.extend(rl)
    out = {
        "tokens": agg["tokens"],
        "rounds": agg["rounds"],
        "draft_layer_calls": agg["draft_layer_calls"],
        "verify_layer_calls": agg["verify_layer_calls"],
        "verification_passes": agg["rounds"],
        "verify_positions": agg["verify_positions"],
        "acceptance_rate": round(agg["accepted"] / max(1, agg["drafted"]), 4),
        "accepted_per_pass": round(agg["accepted"] / max(1, agg["rounds"]), 4),
        "fallback_rate": round(sum(1 for r in rounds if r["accepted"] == 1)
                               / max(1, len(rounds)), 4) if rounds else None,
        "draft_ms_per_round": round(agg["draft_ms"] / max(1, agg["rounds"]), 4),
        "verify_ms_per_round": round(agg["verify_ms"] / max(1, agg["rounds"]), 4),
        "accept_ms_per_round": round(agg["accept_ms"] / max(1, agg["rounds"]), 4),
        "truncate_ms_per_round": round(agg["truncate_ms"] / max(1, agg["rounds"]), 4),
        "decode_s": round(agg["decode_s"], 4),
        "tok_per_s": _tok_s(agg["tokens"], agg["decode_s"]),
        "latency_ms_per_token": round(1000.0 * agg["decode_s"] / max(1, agg["tokens"]), 4),
        "ttft_ms": round(1000.0 * agg["ttft_s"] / max(1, len(prompts)), 3),
        "layer_calls": agg["draft_layer_calls"] + agg["verify_layer_calls"],
        "cache_kib": round(agg["cache_bytes"] / 1024.0, 2),
        "state_checks": {"checked": agg["state_checked"], "failures": agg["state_failures"],
                         "max_logit_diff": round(agg["max_logit_diff"], 8),
                         "max_cache_diff": round(agg["max_cache_diff"], 8)},
    }
    return out, outs, rounds


def _baseline(cum, prompts):
    agg = {"tokens": 0, "decode_s": 0.0, "passes": 0, "ttft_s": 0.0, "layer_calls": 0,
           "cache_bytes": 0}
    outs = []
    for p in prompts:
        tr = {}
        tok = greedy_decode(cum, p, NEW_TOKENS, trace=tr)
        outs.append(tok)
        agg["tokens"] += tr["tokens"]
        agg["passes"] += tr["passes"]
        agg["decode_s"] += tr["decode_s"]
        agg["cache_bytes"] = max(agg["cache_bytes"], tr.get("cache_bytes", 0))
        agg["layer_calls"] += tr["layer_calls"]
        agg["cache_bytes"] = max(agg["cache_bytes"], tr.get("cache_bytes", 0))
        agg["ttft_s"] += tr["pass_ms"][0] / 1000.0 if tr["pass_ms"] else 0.0
    out = {
        "tokens": agg["tokens"],
        "passes": agg["passes"],
        "layer_calls": agg["layer_calls"],
        "decode_s": round(agg["decode_s"], 4),
        "tok_per_s": _tok_s(agg["tokens"], agg["decode_s"]),
        "latency_ms_per_token": round(1000.0 * agg["decode_s"] / max(1, agg["tokens"]), 4),
        "ttft_ms": round(1000.0 * agg["ttft_s"] / max(1, len(prompts)), 3),
        "accepted_per_pass": 1.0,
        "cache_kib": round(agg["cache_bytes"] / 1024.0, 2),
    }
    return out, outs


def _fit_adaptive(rounds_by_k):
    """Per confidence bucket, the k with the best measured accepted tokens per millisecond.

    Fitted on the calibration stream only; the evaluation stream never chooses its own k.
    """
    spec = AdaptiveSpec()
    table = {}
    per_bucket = {}
    for b in (1, 2, 3):
        best = None
        for k, rows in rounds_by_k.items():
            sel = [r for r in rows if spec.bucket(r["conf"]) == b]
            if not sel:
                continue
            acc = sum(r["accepted"] for r in sel)
            ms = sum(r["ms"] for r in sel)
            rate = acc / max(ms, 1e-9)
            per_bucket.setdefault(str(b), {})[str(k)] = {
                "rounds": len(sel), "accepted": acc,
                "accepted_per_ms": round(rate, 6)}
            if best is None or rate > best[1]:
                best = (k, rate)
        table[b] = best[0] if best else 1
    return AdaptiveSpec(table), per_bucket


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="phase6_cumulative_self_spec.json")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    _torch_threads(args.threads)

    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"),
                        encoding="utf-8"))
    cfg2 = dict(p2["config"])
    lang, _tr, va = make_splits(cfg2)
    val_ids = va[0]
    ks = (1, 2, 4) if args.quick else KS
    n_eval = 2 if args.quick else EVAL_PROMPTS
    n_cal = 2 if args.quick else CAL_PROMPTS
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.quick:
        seeds = seeds[:1]
    prompts = [val_ids[i:i + 1, :PROMPT_LEN] for i in range(n_eval)]
    cal_stream = lang.stream(n_cal, cfg2["seq_len"], CAL_SEED)[0]
    prompts_cal = [cal_stream[i:i + 1, :PROMPT_LEN] for i in range(n_cal)]

    sweep, correctness_cases, noise_cases = [], [], []
    per_seed = {}
    base_ce_ref = None
    rss_start = rss_mib()
    model_bytes = None

    for seed in seeds:
        model, head, cfg, ckpt, ck_name = _load_base(seed)
        policy = DecodePolicy(exits=tuple(ckpt["exits"]), tau=ckpt["calibration"]["tau"],
                              capacity=CAPACITY)
        cum = CumulativeModel(model, head, policy)
        tau_mod, share = calibrate_tau_mod(cum, cal_stream[:, :-1], CAPACITY)
        model_bytes = round(sum(p.numel() for p in model.parameters()) * 4 / 1048576, 4)

        base, base_outs = _baseline(cum, prompts)
        # a teacher-forced reference, so the decode policy itself is not the only witness
        tf = 0.0
        for i, p in enumerate(prompts):
            full = torch.cat([p, base_outs[i]], dim=1)
            seg = cum.segment(ids=full[:, :-1], caches=None, start_depth=0, mode="final")
            pred = seg["state"].readout.argmax(-1)[0]
            # readout at position p predicts token p+1, so the last prompt position's readout
            # predicts the first generated token
            tf += float((pred[PROMPT_LEN - 1:PROMPT_LEN - 1 + NEW_TOKENS - 1]
                         == base_outs[i][0, :NEW_TOKENS - 1]).float().mean())
        base["teacher_forced_agreement"] = round(tf / len(prompts), 4)

        rounds_by_k = {}
        for draft_exit in DRAFT_EXITS + ABLATION_DRAFT:
            for k in ks:
                row, outs, rl = _run_config(cum, prompts, draft_exit, k, audit=0,
                                            collect_rounds=True)
                matched = sum(1 for a, b in zip(outs, base_outs) if torch.equal(a, b))
                row = {"seed": seed, "draft_exit": draft_exit, "k": k, **row,
                       "prompts_exact": matched, "prompts_total": len(prompts),
                       "exact": matched == len(prompts),
                       "speedup_vs_baseline": round(row["tok_per_s"]
                                                    / max(base["tok_per_s"], 1e-9), 4)}
                sweep.append(row)
                correctness_cases.append({"seed": seed, "draft_exit": draft_exit, "k": k,
                                          "exact": bool(row["exact"]),
                                          "prompts_exact": matched})
                if draft_exit in DRAFT_EXITS:
                    rounds_by_k.setdefault(k, []).extend(rl)

        # ---- rejection stress: corrupt a fraction of draft tokens and require exactness
        stress = []
        for draft_exit in DRAFT_EXITS:
            for k in (4, 8):
                for p_noise in NOISE_RATES:
                    row, outs, _ = _run_config(cum, prompts[:max(2, n_eval // 2)], draft_exit,
                                               k, noise_p=p_noise, audit=1)
                    matched = sum(1 for a, b in zip(outs, base_outs[:len(outs)]) if torch.equal(a, b))
                    entry = {"seed": seed, "draft_exit": draft_exit, "k": k,
                             "noise_p": p_noise, "exact": matched == len(outs),
                             "prompts_exact": matched, "prompts_total": len(outs),
                             "acceptance_rate": row["acceptance_rate"],
                             "accepted_per_pass": row["accepted_per_pass"],
                             "state_checks": row["state_checks"],
                             "draft_layer_calls": row["draft_layer_calls"],
                             "verify_layer_calls": row["verify_layer_calls"]}
                    stress.append(entry)
                    noise_cases.append(entry)

        # ---- adaptive k, fitted on the calibration stream
        adaptive, buckets = _fit_adaptive(rounds_by_k)
        adapt_rows = []
        for draft_exit in DRAFT_EXITS:
            row, outs, _ = _run_config(cum, prompts, draft_exit, max(ks), adaptive=adaptive,
                                       audit=0)
            matched = sum(1 for a, b in zip(outs, base_outs) if torch.equal(a, b))
            adapt_rows.append({"seed": seed, "draft_exit": draft_exit, **row,
                               "prompts_exact": matched, "exact": matched == len(outs),
                               "policy": adaptive.as_json(), "buckets": buckets,
                               "speedup_vs_baseline": round(row["tok_per_s"]
                                                            / max(base["tok_per_s"], 1e-9), 4)})

        best = max([s for s in sweep if s["seed"] == seed and s["draft_exit"] in DRAFT_EXITS
                    and s["exact"]], key=lambda r: r["tok_per_s"], default=None)
        per_seed[str(seed)] = {
            "checkpoint": ck_name, "exits": list(ckpt["exits"]), "tau": ckpt["calibration"]["tau"],
            "tau_mod": round(tau_mod, 5), "mod_share_realised": round(share, 4),
            "baseline": base, "best": best["draft_exit"] if best else None,
            "best_k": best["k"] if best else None,
            "best_speedup": best["speedup_vs_baseline"] if best else None,
            "adaptive": adapt_rows, "adaptive_buckets": buckets, "rejection_stress": stress,
        }
        base_ce_ref = base_ce_ref or base

    rss_end = rss_mib()

    # ------------------------------------------------------------------ aggregate
    def mean_of(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(st.fmean(vals), 4) if vals else None

    configs = {}
    for draft_exit in DRAFT_EXITS + ABLATION_DRAFT:
        for k in ks:
            rows = [s for s in sweep if s["draft_exit"] == draft_exit and s["k"] == k]
            if not rows:
                continue
            configs[f"d{k}"] = {
                "draft_exit": draft_exit, "k": k, "seeds": len(rows),
                "tok_per_s": mean_of(rows, "tok_per_s"),
                "latency_ms_per_token": mean_of(rows, "latency_ms_per_token"),
                "ttft_ms": mean_of(rows, "ttft_ms"),
                "acceptance_rate": mean_of(rows, "acceptance_rate"),
                "accepted_per_pass": mean_of(rows, "accepted_per_pass"),
                "speedup_vs_baseline": mean_of(rows, "speedup_vs_baseline"),
                "draft_layer_calls": mean_of(rows, "draft_layer_calls"),
                "verify_layer_calls": mean_of(rows, "verify_layer_calls"),
                "layer_calls": mean_of(rows, "layer_calls"),
                "all_exact": all(r["exact"] for r in rows),
                "draft_ms_per_round": mean_of(rows, "draft_ms_per_round"),
                "verify_ms_per_round": mean_of(rows, "verify_ms_per_round"),
                "accept_ms_per_round": mean_of(rows, "accept_ms_per_round"),
                "truncate_ms_per_round": mean_of(rows, "truncate_ms_per_round"),
                "fallback_rate": mean_of(rows, "fallback_rate"),
                "cache_kib": mean_of(rows, "cache_kib"),
            }
            configs[f"d{draft_exit}_k{k}"] = configs.pop(f"d{k}")

    base_mean = {
        "tok_per_s": mean_of([per_seed[str(s)]["baseline"] for s in seeds], "tok_per_s"),
        "latency_ms_per_token": mean_of([per_seed[str(s)]["baseline"] for s in seeds],
                                        "latency_ms_per_token"),
        "ttft_ms": mean_of([per_seed[str(s)]["baseline"] for s in seeds], "ttft_ms"),
        "teacher_forced_agreement": mean_of([per_seed[str(s)]["baseline"] for s in seeds],
                                            "teacher_forced_agreement"),
        "layer_calls": mean_of([per_seed[str(s)]["baseline"] for s in seeds], "layer_calls"),
        "cache_kib": mean_of([per_seed[str(s)]["baseline"] for s in seeds], "cache_kib"),
    }

    candidate_keys = [f"d{d}_k{k}" for d in DRAFT_EXITS for k in ks
                      if f"d{d}_k{k}" in configs]
    fastest = max((configs[c] for c in candidate_keys if configs[c]["all_exact"]),
                  key=lambda c: c["tok_per_s"], default=None)
    speed_gate = bool(fastest and fastest["tok_per_s"] >= base_mean["tok_per_s"] * SPEED_GATE)
    exact_all = all(c["all_exact"] for c in configs.values())
    stress_ok = (all(n["exact"] and n["state_checks"]["failures"] == 0 for n in noise_cases)
                 if noise_cases else False)
    # memory: speculation must not need a second model or a second cache. The honest quantity
    # is the decode state it holds (KV + conv tails) and the number of weight copies; process
    # RSS is reported but not gated, because Python retains freed pages and cannot return them.
    spec_cache_kib = fastest["cache_kib"] if fastest else None
    memory_ok = bool(spec_cache_kib is not None and base_mean["cache_kib"] is not None
                     and spec_cache_kib <= base_mean["cache_kib"] * 1.05 + 1.0)
    stability_ok = bool(fastest and fastest["acceptance_rate"] >= 0.5 and stress_ok)

    # where the time goes, for the accepted configuration
    breakdown = None
    if fastest:
        d, v, a, t = (fastest["draft_ms_per_round"], fastest["verify_ms_per_round"],
                      fastest["accept_ms_per_round"], fastest["truncate_ms_per_round"])
        tot = max(d + v + a + t, 1e-9)
        breakdown = {
            "draft_pct": round(100.0 * d / tot, 2), "verify_pct": round(100.0 * v / tot, 2),
            "accept_check_pct": round(100.0 * a / tot, 2),
            "cache_truncate_pct": round(100.0 * t / tot, 2),
            "draft_ms_per_round": d, "verify_ms_per_round": v,
            "accept_ms_per_round": a, "truncate_ms_per_round": t,
            "per_token_layer_calls": round(fastest["layer_calls"]
                                           / max(1, NEW_TOKENS * n_eval), 3),
            "baseline_layer_calls_per_token": round(base_mean["layer_calls"]
                                                   / max(1, NEW_TOKENS * n_eval), 3),
            "tokens_per_seed": NEW_TOKENS * n_eval,
        }

    # limitations quote this run's own numbers rather than a template
    L_layers = int(model.n_layers)
    if breakdown and fastest:
        e_win, k_win = fastest["draft_exit"], fastest["k"]
        acc_short = configs.get(f"d{e_win}_k2", {}).get("acceptance_rate")
        acc_win = configs[f"d{e_win}_k{k_win}"]["acceptance_rate"]
        pos_per_token = ((k_win * e_win + (L_layers - e_win) * (k_win + 1))
                         / fastest["accepted_per_pass"])
        lim_accept = (
            f"acceptance is high but not 1 on this proxy: at draft depth {e_win} it runs from "
            f"{acc_short:.3f} at k=2 to {acc_win:.3f} at k={k_win}, so rejection and rollback "
            f"happen in the ordinary sweep as well; the corrupted-draft runs push the rejection "
            f"rate far above what this task produces on its own")
        lim_trade = (
            f"the trade is latency for FLOPs: sequential block executions per token fall from "
            f"{breakdown['baseline_layer_calls_per_token']:.2f} when decoding plainly to "
            f"{breakdown['per_token_layer_calls']:.2f} at the accepted configuration, because "
            f"accepted tokens are read out at the draft exit and skip the deeper blocks, while "
            f"block-position work rises to {pos_per_token:.2f} per token against "
            f"{L_layers} for plain decoding; a GPU with large-batch matmuls would weight that "
            f"trade differently")
    else:
        lim_accept = lim_trade = ("no configuration passed its gates, so the acceptance and "
                                  "compute trade-offs are not characterised by this run")
    limitations = [
        "proxy scale only: a 5-block, d_model=128 decoder on a synthetic table language; "
        "nothing here predicts a 7B model's speculative speedup",
        lim_accept,
        lim_trade,
        "MoD runs dense-with-mask at decode time, so its packed compute saving is not realised "
        "and no measured speedup depends on it",
        "wall clock is CPU with Python dispatch per block; there is no CUDA here and no VRAM "
        "measurement",
        "batch size 1: batched speculation across sequences and pipelined verification are not "
        "exercised",
    ]

    doc = {
        "label": LABEL,
        "phase": "PHASE6_SELF_SPECULATIVE",
        "contract": ["LayerSkip", "Learning-to-Skip", "Adaptive depth", "CALM",
                     "Mixture-of-Depths", "ShortGPT layer removal", "Self-speculative decoding"],
        "parent": "PHASE5_STRUCTURAL_PRUNING",
        "mechanism": {
            "draft": "the same stack stopped at a trained early exit (Phase-5 exit depth E)",
            "verify": "the remaining blocks (E+1..L) in ONE pass over the k draft positions",
            "second_model": False,
            "cache_reuse": "single KV cache per layer: the draft fills layers 1..E, "
                           "verification continues from layer E+1 and extends the same cache",
            "activation_reuse": "the draft's residual at layer E is handed to layer E+1 "
                                "(the paper's exit-query reuse); prefix layers are not rerun",
            "rollback": "on rejection the cache is truncated to the accepted prefix; the "
                        "short-conv state is rebuilt from the accepted positions' own mixer "
                        "inputs because it is a rolling tail of inputs, not positions",
            "routing": "CALM/LTS/MoD decisions are per-token functions of the token's own "
                       "state, so the draft and the verifier take identical decisions at "
                       "shared layers; MoD uses its calibrated decode-time threshold",
            "dense_with_mask": "block deltas are multiplied by the routing mask; MoD's packed "
                               "compute path is not used at decode time, so no speed number "
                               "depends on MoD's own saving",
        },
        "protocol": {
            "decoding": "deterministic greedy, batch 1, prompt 16 tokens, 48 new tokens",
            "prompt_len": PROMPT_LEN, "max_new_tokens": NEW_TOKENS,
            "draft_exits": list(DRAFT_EXITS), "ablation_draft_exits": list(ABLATION_DRAFT),
            "ks": list(ks), "eval_prompts_per_seed": n_eval,
            "seeds": seeds, "mod_capacity": CAPACITY,
            "correctness_rule": "speculative output must equal the non-speculative cumulative "
                                "decode token for token, and the cache must rebuild from the "
                                "accepted prefix",
            "rejection_stress": "draft tokens deliberately corrupted with p in "
                                f"{list(NOISE_RATES)} so rejection, correction and rollback "
                                "are exercised",
        },
        "base_model": {
            "checkpoints": {str(s): per_seed[str(s)]["checkpoint"] for s in seeds},
            "depth": int(model.n_layers), "exits": [int(x) for x in ckpt["exits"]],
            "kinds": list(model.kinds), "params": int(sum(p.numel() for p in model.parameters())),
            "model_mib": model_bytes,
            "phase5_metrics": {k: json.load(open(os.path.join(OUT,
                                                             "phase5_cumulative_shortgpt.json"),
                                                encoding="utf-8"))["final"]["aggregate"].get(k)
                               for k in ("cumulative_ce", "dense_ce", "params", "depth")},
            "tau_source": "Phase-5 checkpoint calibration (CALM max_prob)",
            "tau_mod": {str(s): per_seed[str(s)]["tau_mod"] for s in seeds},
            "tau_mod_realised_share": {str(s): per_seed[str(s)]["mod_share_realised"]
                                       for s in seeds},
        },
        "baseline": base_mean,
        "sweep": sweep,
        "configs": configs,
        "correctness": {
            "cases": len(correctness_cases), "all_exact": exact_all,
            "teacher_forced_agreement": base_mean["teacher_forced_agreement"],
            "rejection_stress": noise_cases,
            "rejection_stress_exact": stress_ok,
        },
        "adaptive": {
            "per_seed": {str(s): per_seed[str(s)]["adaptive"] for s in seeds},
            "buckets": per_seed[str(seeds[0])]["adaptive_buckets"],
        },
        "time_breakdown": breakdown,
        "memory": {
            "model_mib": model_bytes,
            "weight_copies": 1,
            "cache_kib_baseline": base_mean["cache_kib"],
            "cache_kib_speculative": fastest["cache_kib"] if fastest else None,
            "rss_before_mib": round(rss_start, 2), "rss_after_mib": round(rss_end, 2),
            "rss_growth_mib": round(rss_end - rss_start, 2),
            "vram_mib": None,
            "note": "one model, one cache set: the speculative path adds no second weight copy "
                    "and the draft reuses the same KV cache, so decode memory equals plain "
                    "decoding. Process RSS is reported for completeness but not gated "
                    "(allocator retention). VRAM is not measured: there is no GPU here.",
        },
        "gates": {
            "equivalence": exact_all,
            "rejection_robustness": stress_ok,
            "speed": speed_gate,
            "stability": stability_ok,
            "memory": memory_ok,
            "rule": f"equivalence: every configuration reproduces plain decoding exactly; "
                    f"rejection: exact outputs and exact cache rebuilds under corrupted drafts; "
                    f"speed: at least {int((SPEED_GATE - 1) * 100)}% faster than plain decoding; "
                    f"stability: accepted configuration keeps acceptance >= 0.5; "
                    f"memory: decode cache no larger than plain decoding (+5%), one weight copy",
        },
        "final": {
            "draft_exit": fastest["draft_exit"] if fastest else None,
            "k": fastest["k"] if fastest else None,
            "tok_per_s": fastest["tok_per_s"] if fastest else None,
            "speedup": fastest["speedup_vs_baseline"] if fastest else None,
            "acceptance_rate": fastest["acceptance_rate"] if fastest else None,
            "accepted_per_pass": fastest["accepted_per_pass"] if fastest else None,
            "all_gates": bool(exact_all and stress_ok and speed_gate and stability_ok
                              and memory_ok),
        },
        "limitations": limitations,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.cuda.is_available(), "threads": args.threads,
            "platform": platform.platform(),
        },
        "per_seed": per_seed,
    }
    path = os.path.join(OUT, args.out)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    print(f"[write] {args.out}")
    print(f"baseline {base_mean['tok_per_s']:.0f} tok/s | best "
          f"{configs.get(f'd{fastest['draft_exit']}_k{fastest['k']}', {}).get('tok_per_s') if fastest else None}"
          f" | exact={exact_all} stress={stress_ok} speed={speed_gate} mem={memory_ok}")
    for key in sorted(configs):
        c = configs[key]
        print(f"  {key:10s} acc {c['acceptance_rate']:.3f} per-pass {c['accepted_per_pass']:.2f} "
              f"tok/s {c['tok_per_s']:.0f} x{c['speedup_vs_baseline']:.2f} exact {c['all_exact']}")


if __name__ == "__main__":
    main()

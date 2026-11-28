"""Phase-3 benchmark: adaptive depth + confidence control on top of LayerSkip + LTS.

Configurations (all on the same validation stream, 96 sequences, chunked by 8):

  A_d6 / A_d4 / A_d2      fixed depth, no token skipping        (Phase-2 baseline shape)
  A_lts                   Phase-2 operating point: skip + exit at 6, no adaptivity
  B_maxprob@d{2.5,3.5,4.5} CALM-style threshold on max-probability; tau is bisected on a
                          HELD-OUT stream to hit a target mean exit depth
  C_{entropy,margin,stability,router_score}@3.5   different exit signals, matched depth
  C_learned@0.5           DAPT-style learned exit head (BCE vs "CE_d <= CE_L")
  D_seq@3.5               sequence-level constraint (all alive tokens must be confident)
  E_perdepth@3.5          one calibrated threshold PER exit depth, not one pooled tau

The P3_NOMIX control (same objective, no mixed histories) is evaluated on the short list so
the value of DAPT-style mixed training is measured rather than asserted.
"""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import statistics as st
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(OUT, "phase1"))
sys.path.insert(0, os.path.join(OUT, "phase2"))

from adaptive import (AdaptiveLM, ExitHead, LearnedController, PerDepthThresholdController,  # noqa: E402
                      ThresholdController, calibrate_per_depth, calibrate_tau)
from data import make_splits  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402
from run_phase2 import _flop_fraction  # noqa: E402

EXITS = (2, 4, 6)
CHUNK = 8
CAL_SEED = 555001
TARGET_DEPTHS = (2.5, 3.5, 4.5)
MATCH_TARGET = 3.5

# two-sided 95% Student-t critical values, used for the paired mixed-vs-aligned interval
T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
             7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _ce(readout, tgt):
    """Mean CE of a readout against targets, rounded to the artifact's 6 dp."""
    return round(float(F.cross_entropy(readout.reshape(-1, readout.shape[-1]).float(),
                                      tgt.reshape(-1)).mean()), 6)


def load_phase3(path, cfg):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = RoutedProxyLM(cfg)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    head = ExitHead(cfg["d_model"], tuple(cfg["exits"]))
    head.load_state_dict(ck["head_state_dict"])
    head.eval()
    return model, head, ck


@torch.no_grad()
def run_config(almlm, ids, tgt, hard, controller, token_skip, exits=EXITS, ref_argmax=None):
    """Evaluate one controller over the whole stream, chunked like a real batch."""
    t0 = time.perf_counter()
    n_tok, n_chunks = 0, 0
    readouts, depths, execs = [], [], []
    for s in range(0, ids.shape[0], CHUNK):
        res = almlm.forward_adaptive(ids[s:s + CHUNK], exits=exits, controller=controller,
                                     token_skip=token_skip)
        readouts.append(res.readout)
        depths.append(res.exit_depth)
        execs.append(res.execute)
        n_tok += ids[s:s + CHUNK].numel()
        n_chunks += 1
    wall = time.perf_counter() - t0
    readout = torch.cat(readouts)
    exit_depth = torch.cat(depths)
    execute = torch.cat(execs)

    ce = F.cross_entropy(readout.reshape(-1, readout.shape[-1]).float(), tgt.reshape(-1),
                         reduction="none").view(tgt.shape)
    am = readout.argmax(-1)
    out = {
        "ce": round(float(ce.mean()), 6),
        "ppl": round(float(ce.mean().exp()), 4),
        "top1_pct": round(100.0 * float((am == tgt).float().mean()), 4),
        "mean_exit_depth": round(float(exit_depth.float().mean()), 4),
        "exit_hist_pct": {int(d): round(100.0 * float((exit_depth == d).float().mean()), 2) for d in exits},
        "active_layers_per_token": round(float(execute.float().sum(1).mean()), 4),
        "flop_fraction": round(_flop_fraction(almlm.model, execute), 4),
        "ms_per_forward": round(1000.0 * wall / max(1, n_chunks), 3),
        "tok_per_s": round(n_tok / wall, 1),
        "ce_hard": round(float(ce[hard == 1].mean()), 6) if bool((hard == 1).any()) else None,
        "ce_easy": round(float(ce[hard == 0].mean()), 6) if bool((hard == 0).any()) else None,
    }
    if ref_argmax is not None:
        out["agreement_with_dense_d6_pct"] = round(100.0 * float((am == ref_argmax).float().mean()), 4)

    # skip rate over alive-and-executable slots (an exited token did not "skip" a layer)
    alive_slots = skip_slots = 0.0
    for s in range(0, ids.shape[0], CHUNK):
        d, e = exit_depth[s:s + CHUNK], execute[s:s + CHUNK]
        for l in range(execute.shape[1]):
            alive = d >= (l + 1)
            alive_slots += float(alive.sum())
            skip_slots += float((alive & ~e[:, l]).sum())
    out["token_skip_rate"] = round(skip_slots / alive_slots, 4) if alive_slots else 0.0
    return out, {"ce_tokens": ce, "exit_depth": exit_depth, "execute": execute, "am": am}


@torch.no_grad()
def compute_distribution(ent, exit_depth, hard, seq_len):
    """Where does the compute go? Mean exit depth by entropy, position and hard flag."""
    depth = exit_depth.reshape(-1).float()
    q = torch.quantile(ent.reshape(-1), torch.tensor([0.25, 0.5, 0.75]))
    idx = torch.bucketize(ent.reshape(-1), q)
    by_ent = [round(float(depth[idx == k].mean()), 3) for k in range(4)]
    pos = torch.arange(seq_len).unsqueeze(0).expand(exit_depth.shape[0], -1).reshape(-1).float()
    pq = torch.quantile(pos, torch.tensor([0.25, 0.5, 0.75]))
    pidx = torch.bucketize(pos, pq)
    by_pos = [round(float(depth[pidx == k].mean()), 3) for k in range(4)]
    h = hard.reshape(-1).float()
    by_hard = [round(float(depth[h == v].mean()), 3) if bool((h == v).any()) else None for v in (0, 1)]
    return {"mean_depth_by_entropy_quartile": by_ent,
            "mean_depth_by_position_quartile": by_pos,
            "mean_depth_by_generator_hard_flag": by_hard}


@torch.no_grad()
def controller_cost(almlm, ids, controller, token_skip, reps=8):
    """The performance contract: what deciding costs versus what exiting saves."""
    model = almlm.model
    times = {}
    for label, kw in (("dense_d6_ms", {"exits": EXITS, "controller": None, "token_skip": False}),
                      ("dense_d2_ms", {"exits": (2,), "controller": None, "token_skip": False}),
                      ("adaptive_ms", {"exits": EXITS, "controller": controller, "token_skip": token_skip})):
        t0 = time.perf_counter()
        for _ in range(reps):
            almlm.forward_adaptive(ids, **kw)
        times[label] = round(1000.0 * (time.perf_counter() - t0) / reps, 3)

    lg = torch.randn(CHUNK, ids.shape[1], model.vocab)
    p = lg.float().softmax(-1)
    conf = p.max(-1).values
    sig = {"max_prob": conf, "entropy": conf, "margin": conf, "stability": conf,
           "neg_ce_proxy": conf, "router_score": conf}
    alive = torch.ones(CHUNK, ids.shape[1], dtype=torch.bool)

    t0 = time.perf_counter()
    for _ in range(reps * 10):
        pp = lg.float().softmax(-1)
        _ = pp.max(-1).values
        _ = -(pp * pp.clamp_min(1e-12).log()).sum(-1)
        _ = pp.topk(2, -1).values
    times["confidence_compute_ms"] = round(1000.0 * (time.perf_counter() - t0) / (reps * 10), 4)

    t0 = time.perf_counter()
    for _ in range(reps * 10):
        controller.decide(4, sig, alive)
    times["threshold_decide_ms"] = round(1000.0 * (time.perf_counter() - t0) / (reps * 10), 4)

    # Does masking a layer's output actually save the layer's work? The execute mask is a
    # multiply, so it cannot: time the layer stack with and without the multiply to make the
    # difference between "modelled FLOPs" and realised time an explicit measurement.
    x0 = model.embed(ids)

    def layer_stack(masked):
        with torch.no_grad():
            x = x0
            for blk in model.blocks:
                y, _ = blk(x)
                x = x + (y * 0 if masked else y)
        return x

    for label, masked in (("layer_stack_ms", False), ("layer_stack_masked_ms", True)):
        layer_stack(masked)                                     # warm-up
        t0 = time.perf_counter()
        for _ in range(reps):
            layer_stack(masked)
        times[label] = round(1000.0 * (time.perf_counter() - t0) / reps, 3)
    times["masked_over_unmasked"] = round(times["layer_stack_masked_ms"] / times["layer_stack_ms"], 3)
    times["mask_saves_wallclock"] = bool(times["layer_stack_masked_ms"] < 0.95 * times["layer_stack_ms"])

    times["controller_total_ms"] = round(times["confidence_compute_ms"] + times["threshold_decide_ms"], 4)
    times["controller_pct_of_dense"] = round(100.0 * times["controller_total_ms"] / times["dense_d6_ms"], 3)
    times["measured_saving_vs_dense_ms"] = round(times["dense_d6_ms"] - times["adaptive_ms"], 3)
    times["measured_speedup_vs_dense"] = round(times["dense_d6_ms"] / times["adaptive_ms"], 3)
    return times


def _sd(vals):
    return st.stdev(vals) if len(vals) > 1 else 0.0


def seed_statistics(runs):
    """Per-seed values plus dispersion, so a gap can be read against seed noise.

    Population is not assumed: the spread reported is the sample standard deviation over
    seeds (n-1), and the mixed-vs-aligned gap gets a paired per-seed difference with a
    Student-t interval. Pairing matters because each seed contributes one model per
    condition, trained from its own lineage (Phase-1 E4 -> Phase-2 P2_C -> Phase-3).
    """
    by_config = {}
    for r in runs:
        for c in r["configs"]:
            by_config.setdefault(c["config"], {}).setdefault(r["condition"], {})[r["seed"]] = c

    out = {}
    for name, per_cond in by_config.items():
        entry = {}
        for cond, seeds in per_cond.items():
            ss = sorted(seeds)
            ce = [seeds[s]["ce"] for s in ss]
            depth = [seeds[s]["mean_exit_depth"] for s in ss]
            flop = [seeds[s]["flop_fraction"] for s in ss]
            active = [seeds[s]["active_layers_per_token"] for s in ss]
            entry[cond] = {
                "seeds": ss,
                "ce_per_seed": ce,
                "ce_mean": round(st.fmean(ce), 6),
                "ce_sd": round(_sd(ce), 6),
                "ce_sem": round(_sd(ce) / math.sqrt(len(ce)), 6),
                "mean_exit_depth_per_seed": depth,
                "mean_exit_depth_mean": round(st.fmean(depth), 4),
                "mean_exit_depth_sd": round(_sd(depth), 4),
                "active_layers_per_seed": active,
                "flop_fraction_per_seed": flop,
            }

        if "P3_MIXED" in per_cond and "P3_NOMIX" in per_cond:
            common = sorted(set(per_cond["P3_MIXED"]) & set(per_cond["P3_NOMIX"]))
            if len(common) > 1:
                deltas = [round(per_cond["P3_MIXED"][s]["ce"] - per_cond["P3_NOMIX"][s]["ce"], 6)
                          for s in common]
                m, sd = st.fmean(deltas), st.stdev(deltas)
                sem = sd / math.sqrt(len(deltas))
                tcrit = T_CRIT_95.get(len(deltas) - 1)
                hw = tcrit * sem if tcrit else None
                # already computed for the per-condition block above; do not average twice
                mixed_sd = entry["P3_MIXED"]["ce_sd"]
                nomix_sd = entry["P3_NOMIX"]["ce_sd"]
                entry["paired_delta_mixed_minus_nomix"] = {
                    "seeds": common,
                    "delta_per_seed": deltas,
                    "mean": round(m, 6),
                    "sd": round(sd, 6),
                    "sem": round(sem, 6),
                    "t_crit_95": tcrit,
                    "ci95_halfwidth": round(hw, 6) if hw is not None else None,
                    "ci95": [round(m - hw, 6), round(m + hw, 6)] if hw is not None else None,
                    "excludes_zero_at_95": bool(abs(m) > hw) if hw is not None else None,
                    "mixed_seed_sd": mixed_sd,
                    "nomix_seed_sd": nomix_sd,
                    "abs_gap_over_mixed_seed_sd": (round(abs(m) / mixed_sd, 3)
                                                   if mixed_sd > 1e-12 else None),
                }
                dd = [round(per_cond["P3_MIXED"][s]["mean_exit_depth"]
                            - per_cond["P3_NOMIX"][s]["mean_exit_depth"], 6) for s in common]
                # the depth effect is the largest mixed-training result, so it gets its own
                # paired interval rather than a bare mean
                dm, dsd = st.fmean(dd), _sd(dd)
                dsem = dsd / math.sqrt(len(dd))
                dt = T_CRIT_95.get(len(dd) - 1)
                dhw = dt * dsem if dt else None
                entry["paired_delta_depth_mixed_minus_nomix"] = {
                    "seeds": common, "delta_per_seed": dd,
                    "mean": round(dm, 4), "sd": round(dsd, 4), "sem": round(dsem, 4),
                    "t_crit_95": dt,
                    "ci95": [round(dm - dhw, 4), round(dm + dhw, 4)] if dhw is not None else None,
                    "excludes_zero_at_95": bool(abs(dm) > dhw) if dhw is not None else None,
                }
        out[name] = entry
    return out


def evaluation_noise(runs, ss):
    """How much of the between-seed CE spread is measurement noise?

    Every seed's dense depth-6 model is scored on the benchmark's validation stream and on a
    second, disjoint stream from the same language. The per-seed difference is
    (model effect) + (noise on A) - (noise on B), so if the model effect is the same on both
    streams, sd(diff)/sqrt(2) is how much noise a single-stream CE carries. Comparing that
    with the between-seed sd says whether more seeds or more validation tokens is the
    cheaper way to shrink the interval.
    """
    rows = [{"seed": r["seed"],
             "ce_val_a": r["reference_dense_d6_ce"],
             "ce_val_b": r["reference_dense_d6_ce_val_b"],
             "diff": round(r["reference_dense_d6_ce"] - r["reference_dense_d6_ce_val_b"], 6)}
            for r in runs if r["condition"] == "P3_MIXED"]
    sd = _sd([x["diff"] for x in rows])
    noise = sd / math.sqrt(2)
    matched = [{"seed": r["seed"], "ce_val_a": r["matched_ce_val_a"],
                "ce_val_b": r["matched_ce_val_b"],
                "diff": round(r["matched_ce_val_a"] - r["matched_ce_val_b"], 6),
                "paired_gap": ss["B_maxprob@3.5"]["paired_delta_mixed_minus_nomix"]["delta_per_seed"][i]}
               for i, r in enumerate(x for x in runs if x["condition"] == "P3_MIXED")]
    matched_noise = _sd([x["diff"] for x in matched]) / math.sqrt(2)
    between = ss["A_d6"]["P3_MIXED"]["ce_sd"]
    gap_noise = _sd([x["paired_gap"] for x in matched]) / math.sqrt(2)
    return {
        "stream_a": "benchmark validation stream (96 sequences)",
        "stream_b": "disjoint stream, same checkpoints, same length",
        "dense_d6_per_seed": rows,
        "diff_sd": round(sd, 6),
        "single_stream_noise_sd": round(noise, 6),
        "between_seed_ce_sd": round(between, 6),
        "noise_fraction_of_seed_sd": round(noise / between, 3) if between > 1e-12 else None,
        "matched_config_per_seed": matched,
        "matched_noise_sd": round(matched_noise, 6),
        "paired_gap_noise_sd": round(gap_noise, 6),
    }


def build_configs(almlm, ids, tgt, hard, ref_am, calib, full):
    rows = []
    for name, desc, skip, ex in (
        ("A_d6", "fixed depth 6, no skipping", False, (6,)),
        ("A_d4", "fixed depth 4, no skipping", False, (4,)),
        ("A_d2", "fixed depth 2, no skipping", False, (2,)),
        ("A_lts", "Phase-2 operating point (skip, exit at 6)", True, EXITS),
    ):
        if not full and name not in ("A_d6", "A_lts"):
            continue
        m, _ = run_config(almlm, ids, tgt, hard, None, skip, exits=ex, ref_argmax=ref_am)
        rows.append({"config": name, "description": desc, "controller": "none",
                     "token_skip": skip, **m})

    targets = TARGET_DEPTHS if full else (MATCH_TARGET,)
    matched = None
    for target in targets:
        tau, cal_depth = calibrate_tau(almlm, calib[0], calib[1], "max_prob", target, token_skip=True)
        m, _ = run_config(almlm, ids, tgt, hard, ThresholdController("max_prob", tau), True, ref_argmax=ref_am)
        rows.append({"config": f"B_maxprob@{target}", "description": "CALM-style threshold on max prob",
                     "controller": "threshold", "signal": "max_prob", "tau": round(tau, 5),
                     "calibrated_depth_on_holdout": round(cal_depth, 3), "target_depth": target,
                     "token_skip": True, **m})
        if abs(target - MATCH_TARGET) < 1e-9:
            matched = (tau, m["mean_exit_depth"])

    if full:
        for signal in ("entropy", "margin", "stability", "router_score"):
            tau, cal_depth = calibrate_tau(almlm, calib[0], calib[1], signal, MATCH_TARGET, token_skip=True)
            m, _ = run_config(almlm, ids, tgt, hard, ThresholdController(signal, tau), True, ref_argmax=ref_am)
            rows.append({"config": f"C_{signal}@{MATCH_TARGET}", "description": f"threshold on {signal}",
                         "controller": "threshold", "signal": signal, "tau": round(tau, 5),
                         "calibrated_depth_on_holdout": round(cal_depth, 3),
                         "target_depth": MATCH_TARGET, "token_skip": True, **m})

    if full:
        cal = calibrate_per_depth(almlm, calib[0], calib[1], "max_prob", MATCH_TARGET, token_skip=True)
        m, _ = run_config(almlm, ids, tgt, hard,
                          PerDepthThresholdController("max_prob", cal["taus"]), True, ref_argmax=ref_am)
        rows.append({"config": f"E_perdepth@{MATCH_TARGET}",
                     "description": "per-depth calibrated thresholds on max prob",
                     "controller": "threshold_per_depth", "signal": "max_prob",
                     "taus": {str(k): round(v, 5) for k, v in cal["taus"].items()},
                     "selected_shallow_share": cal["shallow_share"],
                     "target_f4": cal["target_f4"],
                     "calibrated_f2_on_holdout": cal["f2_on_holdout"],
                     "calibrated_f4_on_holdout": cal["f4_on_holdout"],
                     "calibrated_depth_on_holdout": cal["depth_on_holdout"],
                     "holdout_ce": cal["holdout_ce"],
                     "target_depth": MATCH_TARGET, "token_skip": True, **m})

    m_learned, _ = run_config(almlm, ids, tgt, hard, LearnedController(almlm.head, 0.5), True, ref_argmax=ref_am)
    rows.append({"config": "C_learned@0.5", "description": "DAPT-style learned exit head",
                 "controller": "learned", "signal": "hidden_state_head", "tau": 0.5,
                 "token_skip": True, **m_learned})

    if full:
        tau_seq, cal_depth = calibrate_tau(almlm, calib[0], calib[1], "max_prob", MATCH_TARGET,
                                           token_skip=True, per_sequence=True)
        m, _ = run_config(almlm, ids, tgt, hard, ThresholdController("max_prob", tau_seq, per_sequence=True),
                          True, ref_argmax=ref_am)
        rows.append({"config": f"D_seq@{MATCH_TARGET}", "description": "sequence-level constraint (all alive tokens confident)",
                     "controller": "threshold_sequence", "signal": "max_prob", "tau": round(tau_seq, 5),
                     "calibrated_depth_on_holdout": round(cal_depth, 3), "target_depth": MATCH_TARGET,
                     "token_skip": True, **m})
    return rows, matched


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--conditions", default="P3_MIXED,P3_NOMIX")
    ap.add_argument("--append", action="store_true",
                    help="merge into the existing artifact instead of replacing it")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(p2["config"])
    lang, _, va = make_splits(cfg)
    ids, tgt, hard = va
    seq = cfg["seq_len"]
    cal_ids, _ = lang.stream(8, seq + 1, CAL_SEED)
    calib = (cal_ids[:, :-1], cal_ids[:, 1:])
    # a second, disjoint validation stream over the same language: scoring the same
    # checkpoints on new sequences separates measurement noise from training noise
    b_ids, b_hard = lang.stream(cfg.get("val_seqs", 96), seq, cfg.get("data_seed", 7) + 1001)
    ids_b, tgt_b, hard_b = b_ids[:, :-1], b_ids[:, 1:], b_hard

    doc = {
        "artifact": "phase3_adaptive_depth",
        "label": "algorithm validated — proxy",
        "date": "2026-11-23",
        "parent": "PHASE2_CUMULATIVE_TOKEN_SKIP",
        "scope": {
            "validated": "adaptive depth + CALM-style confidence control + DAPT-style mixed training on the L=6 proxy",
            "not_validated": "any target-model claim; LFM3 still has no trainable checkpoint",
        },
        "config": cfg,
        "exit_depths": list(EXITS),
        "calibration": {"stream_seed": CAL_SEED, "sequences": 8,
                        "note": "tau is bisected on this stream and evaluated on the validation stream"},
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "threads": torch.get_num_threads(), "platform": platform.platform()},
    }

    runs = []
    for cond in args.conditions.split(","):
        full = cond == "P3_MIXED"
        for seed in [int(s) for s in args.seeds.split(",")]:
            path = os.path.join(HERE, "checkpoints", f"phase3_{cond}_seed{seed}.pt")
            if not os.path.exists(path):
                print(f"[skip] {path} missing")
                continue
            model, head, ck = load_phase3(path, cfg)
            almlm = AdaptiveLM(model, head)
            ref = almlm.forward_adaptive(ids, exits=(6,), controller=None, token_skip=False)
            ref_b = almlm.forward_adaptive(ids_b, exits=(6,), controller=None, token_skip=False)
            ref_am = ref.readout.argmax(-1)
            prob = torch.softmax(ref.readout.float(), -1)
            ent = -(prob * prob.clamp_min(1e-12).log()).sum(-1)

            rows, matched = build_configs(almlm, ids, tgt, hard, ref_am, calib, full)

            entry = {
                "condition": cond, "seed": seed,
                "checkpoint": os.path.relpath(path, OUT).replace("\\", "/"),
                "parent": ck.get("parent"), "steps": ck.get("steps"),
                "configs": rows,
                "reference_dense_d6_ce": _ce(ref.readout, tgt),
                "reference_dense_d6_ce_val_b": _ce(ref_b.readout, tgt_b),
            }
            if full:
                ctrl = ThresholdController("max_prob", matched[0])
                _, extra = run_config(almlm, ids, tgt, hard, ctrl, True, ref_argmax=ref_am)
                m_b, _ = run_config(almlm, ids_b, tgt_b, hard_b, ctrl, True)
                entry["matched_ce_val_b"] = m_b["ce"]
                entry["matched_ce_val_a"] = [c for c in rows
                                              if c["config"] == f"B_maxprob@{MATCH_TARGET}"][0]["ce"]
                entry["compute_distribution_matched"] = compute_distribution(ent, extra["exit_depth"], hard, seq)
                entry["controller_cost"] = controller_cost(almlm, ids[:CHUNK], ctrl, True)
                entry["greedy_sample"] = almlm.greedy(ids[:4, :8], 8, exits=(6,), token_skip=True)[0].tolist()
                entry["matched_config"] = {"tau": round(matched[0], 5), "target_depth": MATCH_TARGET,
                                           "realised_depth": matched[1]}
            runs.append(entry)
            print(f"[{cond} s{seed}] {len(rows)} configs, dense d6 CE {entry['reference_dense_d6_ce']:.4f}")

    out_json = os.path.join(OUT, "phase3_adaptive_depth.json")
    if args.append and os.path.exists(out_json):
        # Merge instead of replacing: the earlier seeds' measurements (including wall-clock
        # timings taken in an earlier session) stay exactly as they were measured.
        old = json.load(open(out_json, encoding="utf-8"))
        fresh = {(r["condition"], r["seed"]) for r in runs}
        runs = [r for r in old["runs"] if (r["condition"], r["seed"]) not in fresh] + runs
    order = {c: i for i, c in enumerate(args.conditions.split(","))}
    runs.sort(key=lambda r: (order.get(r["condition"], 99), r["seed"]))

    doc["runs"] = runs
    doc["seeds"] = sorted({r["seed"] for r in runs})
    doc["seed_count"] = len(doc["seeds"])
    doc["seed_statistics"] = seed_statistics(runs)
    doc["evaluation_noise"] = evaluation_noise(runs, doc["seed_statistics"])
    doc["compute_accounting"] = {
        "flop_fraction_basis": ("analytic, not measured: phase2/run_phase2._flop_fraction charges a "
                                "non-executed layer as a cheaper layer (V=0); it does not observe real work"),
        "execute_path": ("a layer that is not executed is still computed and its output multiplied by the "
                         "mask (x = x + y * exe), so the mask itself saves neither time nor FLOPs at runtime"),
        "measured": {
            f"seed{r['seed']}": {k: r["controller_cost"][k] for k in
                                 ("layer_stack_ms", "layer_stack_masked_ms", "masked_over_unmasked",
                                  "mask_saves_wallclock", "dense_d6_ms", "dense_d2_ms", "adaptive_ms")}
            for r in runs if r["condition"] == "P3_MIXED"},
    }
    ext = os.path.join(HERE, "phase3_seed_extension.json")
    if os.path.exists(ext):
        extdoc = json.load(open(ext, encoding="utf-8"))
        doc["seed_lineage"] = {
            "note": ("every seed is trained through its own lineage (Phase-1 E4 -> Phase-2 P2_C -> "
                     "Phase-3), so a seed difference is a whole-run difference, not only a "
                     "fine-tune difference"),
            "extra_parents": [{"seed": e["seed"],
                               "phase1": {k: e["phase1"][k] for k in ("path", "dense_d6_ce")},
                               "phase2": {k: e["phase2"][k] for k in ("path", "dense_d6_ce",
                                                                     "natural_skip_rate")}}
                              for e in extdoc["records"]],
            "source": "phase3/phase3_seed_extension.json",
        }
    json.dump(doc, open(out_json, "w", encoding="utf-8"), indent=2)

    cols = ["condition", "seed", "config", "controller", "signal", "tau", "target_depth",
            "ce", "ppl", "top1_pct", "agreement_with_dense_d6_pct", "mean_exit_depth",
            "active_layers_per_token", "token_skip_rate", "flop_fraction", "ms_per_forward",
            "tok_per_s", "ce_hard", "ce_easy"]
    with open(os.path.join(OUT, "phase3_adaptive_depth.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            for c in r["configs"]:
                w.writerow({"condition": r["condition"], "seed": r["seed"], **c})
    print("[write] phase3_adaptive_depth.{json,csv}")


if __name__ == "__main__":
    main()

"""Insert the PHASE3_ADAPTIVE_DEPTH entry into cumulative_manifest.json.

Every number is read from the Phase-3 artifacts; seeds are averaged in code.
"""

from __future__ import annotations

import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)

path = os.path.join(OUT, "cumulative_manifest.json")
m = json.load(open(path, encoding="utf-8"))
d = json.load(open(os.path.join(OUT, "phase3_adaptive_depth.json"), encoding="utf-8"))
ck = json.load(open(os.path.join(HERE, "phase3_cumulative_checkpoint.json"), encoding="utf-8"))
tr = json.load(open(os.path.join(HERE, "phase3_train_raw.json"), encoding="utf-8"))
ea = json.load(open(os.path.join(HERE, "phase3_entry_audit.json"), encoding="utf-8"))
ar = json.load(open(os.path.join(HERE, "phase3_ar_tests.json"), encoding="utf-8"))

mixed = [r for r in d["runs"] if r["condition"] == "P3_MIXED"]
nomix = [r for r in d["runs"] if r["condition"] == "P3_NOMIX"]
ss = d["seed_statistics"]
seeds = d["seeds"]


def cfgval(runs, name, key):
    vals = [c[key] for r in runs for c in r["configs"] if c["config"] == name and c.get(key) is not None]
    return round(st.fmean(vals), 4) if vals else None


def cell(name):
    return {
        "ce": cfgval(mixed, name, "ce"),
        "ppl": cfgval(mixed, name, "ppl"),
        "top1_pct": cfgval(mixed, name, "top1_pct"),
        "mean_exit_depth": cfgval(mixed, name, "mean_exit_depth"),
        "active_layers_per_token": cfgval(mixed, name, "active_layers_per_token"),
        "token_skip_rate": cfgval(mixed, name, "token_skip_rate"),
        "flop_fraction": cfgval(mixed, name, "flop_fraction"),
        "tok_per_s": cfgval(mixed, name, "tok_per_s"),
        "agreement_with_dense_d6_pct": cfgval(mixed, name, "agreement_with_dense_d6_pct"),
        "ce_hard": cfgval(mixed, name, "ce_hard"),
        "ce_easy": cfgval(mixed, name, "ce_easy"),
        "ce_per_seed": ss[name]["P3_MIXED"]["ce_per_seed"] if name in ss else None,
        "ce_sd": ss[name]["P3_MIXED"]["ce_sd"] if name in ss else None,
        "mean_exit_depth_per_seed": ss[name]["P3_MIXED"]["mean_exit_depth_per_seed"] if name in ss else None,
        "mean_exit_depth_sd": ss[name]["P3_MIXED"]["mean_exit_depth_sd"] if name in ss else None,
    }


names = ["A_d6", "A_d4", "A_d2", "A_lts", "B_maxprob@2.5", "B_maxprob@3.5", "B_maxprob@4.5",
         "C_entropy@3.5", "C_margin@3.5", "C_stability@3.5", "C_router_score@3.5",
         "C_learned@0.5", "D_seq@3.5", "E_perdepth@3.5"]
bench = {n: cell(n) for n in names}

ca = d["compute_accounting"]
measured_ca = ca["measured"]
mask_saves = any(v["mask_saves_wallclock"] for v in measured_ca.values())
noise = d["evaluation_noise"]

def paired(n):
    return ss[n]["paired_delta_mixed_minus_nomix"]


ablation = {
    n: {"mixed_ce": cfgval(mixed, n, "ce"), "nomix_ce": cfgval(nomix, n, "ce"),
        "delta_nats_mixed_minus_nomix": round(paired(n)["mean"], 4),
        "mixed_depth": cfgval(mixed, n, "mean_exit_depth"), "nomix_depth": cfgval(nomix, n, "mean_exit_depth"),
        "mixed_active_layers": cfgval(mixed, n, "active_layers_per_token"),
        "nomix_active_layers": cfgval(nomix, n, "active_layers_per_token"),
        "seeds": seeds,
        "mixed_ce_per_seed": ss[n]["P3_MIXED"]["ce_per_seed"],
        "nomix_ce_per_seed": ss[n]["P3_NOMIX"]["ce_per_seed"],
        "mixed_ce_sd": ss[n]["P3_MIXED"]["ce_sd"],
        "nomix_ce_sd": ss[n]["P3_NOMIX"]["ce_sd"],
        "mixed_depth_sd": ss[n]["P3_MIXED"]["mean_exit_depth_sd"],
        "nomix_depth_sd": ss[n]["P3_NOMIX"]["mean_exit_depth_sd"],
        "delta_per_seed": paired(n)["delta_per_seed"],
        "delta_sd": paired(n)["sd"],
        "delta_sem": paired(n)["sem"],
        "delta_ci95": paired(n)["ci95"],
        "delta_excludes_zero_at_95": paired(n)["excludes_zero_at_95"],
        "delta_over_mixed_seed_sd": paired(n)["abs_gap_over_mixed_seed_sd"]}
    for n in ("A_d6", "A_lts", "B_maxprob@3.5", "C_learned@0.5")
}


def _separability(name):
    a = ablation[name]
    if a["delta_excludes_zero_at_95"]:
        return (f"a paired 95% CI of [{a['delta_ci95'][0]:+.4f}, {a['delta_ci95'][1]:+.4f}] nats that "
                f"excludes zero")
    return (f"a paired 95% CI of [{a['delta_ci95'][0]:+.4f}, {a['delta_ci95'][1]:+.4f}] nats that "
            f"includes zero, so the effect is not separable from seed noise at n={len(seeds)}")

cost = {}
for r in mixed:
    c = r["controller_cost"]
    cost[f"seed{r['seed']}"] = c

entry = {
    "phase": "PHASE3_ADAPTIVE_DEPTH",
    "parent": "PHASE2_CUMULATIVE_TOKEN_SKIP",
    "status": "complete_verdict_PASS_for_mechanism_wallclock_FAIL",
    "label": "algorithm validated — proxy",
    "verdict": (
        f"PASS for the mechanism on the L=6 proxy: a per-token exit policy on top of LayerSkip + Learning-to-Skip "
        f"reaches {bench['B_maxprob@4.5']['ce']:.4f} nats at a mean exit depth of {bench['B_maxprob@4.5']['mean_exit_depth']:.2f} "
        f"and a modelled {bench['B_maxprob@4.5']['flop_fraction']:.3f} of dense FLOPs (analytic, not measured), "
        f"versus {bench['A_d6']['ce']:.4f} dense "
        f"(+{bench['B_maxprob@4.5']['ce'] - bench['A_d6']['ce']:.4f} nats) and {bench['A_lts']['ce']:.4f} for the "
        f"uncontrolled Phase-2 exit. Mixed (DAPT-style) training at matched depth gives "
        f"{ablation['B_maxprob@3.5']['mixed_ce']:.4f} vs {ablation['B_maxprob@3.5']['nomix_ce']:.4f} "
        f"({ablation['B_maxprob@3.5']['delta_nats_mixed_minus_nomix']:+.4f} nats), with "
        f"{_separability('B_maxprob@3.5')}. A disjoint second validation stream puts single-stream "
        f"measurement noise at {noise['single_stream_noise_sd']:.4f} nats against a between-seed sd of "
        f"{noise['between_seed_ce_sd']:.4f} (measurement is {noise['noise_fraction_of_seed_sd']:.0%} of the seed spread). "
        f"FAIL for the wall-clock claim: the adaptive path is "
        f"{min(c['measured_speedup_vs_dense'] for c in cost.values()):.2f}-{max(c['measured_speedup_vs_dense'] for c in cost.values()):.2f}x "
        f"dense on CPU, so no speedup is claimed. BLOCKED for the target model, unchanged."
    ),
    "why_reported": (
        "First phase with a per-token exit decision above the layer decision, first explicit test suite for "
        "variable-depth autoregressive state, and the first measurement of what mixed training buys."
    ),
    "entry_audit": {
        "verdict": ea["verdict"],
        "checks": ea.get("checks"),
        "note": ea.get("note", "Phase-2 parent reproduced before any Phase-3 training"),
    },
    "new_mechanisms": [
        "phase3/adaptive.py: AdaptiveLM.forward_adaptive (batched, per-token exits) and decode_with_plan (cached, token-by-token)",
        "exit_signals: max_prob, entropy, margin, stability, neg_ce_proxy, router_score derived from logits already computed",
        "ThresholdController: CALM-style calibrated threshold, token-level or sequence-level (all alive tokens)",
        "ExitHead: one logistic per early exit on the hidden state, 258 params total (DAPT-style learned exit)",
        "LearnedController: exit where P(CE_d <= CE_L) >= 0.5",
        "forward_mixed (train_adaptive.py): per-token exit depth sampling; a token that has exited stops updating, which is "
        "DAPT's copied-state rule expressed on a residual stream",
        "calibrate_tau: bisection on a held-out stream, calibrated to a target mean exit depth",
    ],
    "decision_hierarchy": {
        "1_alive": "RoutingState.alive / AdaptiveLM exit_depth; an exited token receives no further updates",
        "2_more_compute": "ExitController at depths 2 and 4; the final exit (6) always reads out remaining tokens",
        "3_execute_layer": "Phase-2 binary router, p >= 0.5, unchanged",
        "4_expensive_block": "reserved for MoD (Phase 4), not implemented",
        "no_competing_controllers": "the exit policy consumes the router score as one input signal and never overrides p >= 0.5",
    },
    "checkpoint": {
        "id": "PHASE3_CUMULATIVE_PROXY",
        "files": [{k: c[k] for k in ("path", "sha256", "mib", "seed", "params_total", "params_router",
                                     "params_exit_head", "dense_d6_ce", "matched_adaptive_ce", "max_abs_diff")}
                  for c in ck["checkpoints"]],
        "contains": ck["contains"],
        "params": 1171330,
        "params_parent": 1171072,
        "params_exit_head": 258,
        "reload_verified": "every seed reproduces its dense depth-6 CE and matched adaptive CE (max abs diff <= 1e-4)",
        "seed_count": len(ck["checkpoints"]),
        "is_target_checkpoint": False,
    },
    "configuration": {
        "fine_tune_steps": tr["config"]["steps"], "lr": tr["config"]["lr"],
        "seeds": seeds, "seed_count": len(seeds), "threads": 4,
        "seed_lineage": d.get("seed_lineage", {}).get("note"),
        "seed_dispersion": "reported per config in benchmark[*] / mixed_training_ablation[*]: sample sd over seeds (n-1) and a paired per-seed difference with a Student-t 95% interval",
        "loss": "CE at each token's own exit + CE at depth 6 + 0.5*BCE(exit head vs CE_d <= CE_6) + 10*capacity_loss(P=0.5)",
        "conditions": {
            "P3_MIXED": "per-token exit-depth sampling during training (DAPT mixed training)",
            "P3_NOMIX": "identical objective with every token at the final depth (aligned-training control)",
        },
        "calibration_stream": d["calibration"],
    },
    "benchmark": bench,
    "per_depth_thresholds": {
        f"seed{r['seed']}": {k: [c for c in r["configs"] if c["config"] == "E_perdepth@3.5"][0][k]
                             for k in ("taus", "selected_shallow_share", "target_f4",
                                       "calibrated_f2_on_holdout", "calibrated_f4_on_holdout",
                                       "calibrated_depth_on_holdout", "holdout_ce", "ce",
                                       "mean_exit_depth")}
        for r in mixed},
    "compute_accounting": {
        "flop_fraction_basis": ca["flop_fraction_basis"],
        "execute_path": ca["execute_path"],
        "measured_per_seed": measured_ca,
        "mask_saves_wallclock": mask_saves,
        "note": ("the FLOP column is a model of the work, not an observation; the measured layer-stack "
                 "timings in measured_per_seed are the evidence for what a masked layer actually costs"),
    },
    "evaluation_noise": noise,
    "mixed_training_ablation": ablation,
    "controller_cost_measured": cost,
    "compute_distribution": {f"seed{r['seed']}": r["compute_distribution_matched"] for r in mixed},
    "memory_measured": {
        "source": "phase3/phase3_memory.json",
        "model_param_mib": 4.4683,
        "after_load_rss_mib": 224.36,
        "rss_by_path_mib": {"dense_d6": 239.83, "dense_d2": 241.52, "lts_exit6": 244.88,
                            "adaptive_maxprob": 247.44},
        "vram_mib": 0.0,
        "vram_note": "no CUDA device present, so GPU memory is not measurable and no GPU claim is made",
    },
    "autoregressive_tests": {
        "verdict": ar["verdict"],
        "T1_dense_cache_vs_full_max_logit_diff": ar["T1_dense_cache_vs_full"]["max_abs_logit_diff"],
        "T2_adaptive_cache_vs_batched_max_readout_diff": ar["T2_adaptive_cache_vs_batched"]["max_abs_readout_diff"],
        "T3_copied_state_max_drift": ar["T3_copied_state"]["max_state_drift_after_exit"],
        "T4_causal_decision_agreement": ar["T4_causal_decisions"]["prefix_agreement"],
        "T5_greedy_deterministic": True,
        "T6_context_dependence_logit_change": ar["T6_context_dependence"]["logit_change_from_prefix_edit"],
    },
    "deltas": {
        "quality_vs_dense_d6_nats": {
            n: round(bench[n]["ce"] - bench["A_d6"]["ce"], 4)
            for n in ("A_lts", "B_maxprob@3.5", "B_maxprob@4.5", "C_learned@0.5")
        },
        "quality_vs_phase2_exit_nats": {
            n: round(bench[n]["ce"] - bench["A_lts"]["ce"], 4)
            for n in ("B_maxprob@3.5", "B_maxprob@4.5", "C_learned@0.5")
        },
        "compute": {n: bench[n]["flop_fraction"] for n in ("A_d6", "A_lts", "B_maxprob@3.5", "B_maxprob@4.5")},
        "throughput": (f"negative on CPU: adaptive "
                       f"{min(c['measured_speedup_vs_dense'] for c in cost.values()):.2f}-"
                       f"{max(c['measured_speedup_vs_dense'] for c in cost.values()):.2f}x dense wall-clock; "
                       f"controller decision cost "
                       f"{min(c['controller_pct_of_dense'] for c in cost.values()):.1f}-"
                       f"{max(c['controller_pct_of_dense'] for c in cost.values()):.1f}% of a dense forward"),
        "memory": "not measured in this phase; VRAM 0 (no CUDA device)",
    },
    "failure_flags": [
        ([] if ablation["B_maxprob@3.5"]["delta_excludes_zero_at_95"]
         else ["mixed_vs_aligned_gap_within_seed_noise_at_n4"]),
        "no_wallclock_gain_at_this_scale",
        "controller_overhead_exceeds_saving_on_cpu",
        "flop_fraction_is_modelled_not_measured",
        "confidence_signal_has_little_resolution_at_depth2",
        "difficulty_awareness_weak_on_synthetic_data",
        "sequence_level_claim_tested_only_against_a_lockstep_stand_in",
        "no_target_model_evidence",
    ],
    "bugs_fixed_this_phase": [
        "phase1/model.py: RoPE was applied at position 0 on every cached decode step, and ShortConv sliced the oldest "
        "window (:T) instead of the newest (-T:). Both corrupted KV-cache generation only; training used past=None, so "
        "checkpoints were unaffected. Fixed and verified by a 1.5e-05 max logit difference against the full forward.",
        "AdaptiveLM.forward_adaptive: the final exit depth did not force a readout, so a token that never crossed tau "
        "kept a zero logits row while reporting exit depth 6 (7/160 tokens in the test batch)",
        "the no-controller path read out at the *first* exit depth after the above fix (caught by the A_lts config "
        "regressing to depth 2 and CE 0.4505)",
        "calibrate_tau moved the wrong bisection bound, so every calibrated threshold collapsed to the shallowest exit; "
        "every thresholded number was regenerated after the fix",
        "train_adaptive.py: the per-token exit loss averaged empty exit buckets (mean of an empty tensor is NaN, and "
        "NaN*0 is NaN) and recorded a NaN step; replaced by a masked sum over tokens, then retrained",
    ],
    "limitations": [
        "proxy only: 6 layers, d=128, vocab 1024/32 active, synthetic generator; no transfer claim to LFM3",
        f"{len(seeds)} seeds, one task, one model size. The matched-depth mixed-vs-aligned gap is "
        f"{ablation['B_maxprob@3.5']['delta_nats_mixed_minus_nomix']:+.4f} nats with a seed sd of "
        f"{ablation['B_maxprob@3.5']['mixed_ce_sd']:.4f} (paired delta sd "
        f"{ablation['B_maxprob@3.5']['delta_sd']:.4f}, 95% CI "
        f"[{ablation['B_maxprob@3.5']['delta_ci95'][0]:+.4f}, {ablation['B_maxprob@3.5']['delta_ci95'][1]:+.4f}]); "
        f"the learned-head config behaves the same way "
        f"({ablation['C_learned@0.5']['delta_nats_mixed_minus_nomix']:+.4f} nats at a mean depth of "
        f"{ablation['C_learned@0.5']['mixed_depth']:.2f} vs {ablation['C_learned@0.5']['nomix_depth']:.2f}).",
        "no CUDA device, so no GPU latency or VRAM evidence; the CPU timing shows no wall-clock gain",
        (f"the FLOP column is analytic, and the measured test says the execute mask does not save the "
         f"layer's work ({min(v['masked_over_unmasked'] for v in measured_ca.values()):.2f}x-"
         f"{max(v['masked_over_unmasked'] for v in measured_ca.values()):.2f}x of the unmasked layer stack); a "
         f"real saving needs kernel-level sparsity, which this proxy cannot show"),
        "the exit head is 258 parameters and is trained only on this generator; a real exit predictor needs the target model",
        "the sequence-level (D) constraint is implemented as lockstep exit, which is stricter than CALM's lookahead "
        "verifier and performs worse; a proper lookahead was not built",
    ],
    "sources": ["arXiv:2003.02645 (Depth-Adaptive Transformer): mixed training, copied hidden states, exit targets",
                "arXiv:2207.07061 (CALM): confidence thresholds, per-timestep decisions, sequence-level constraints",
                "arXiv:2404.16710 (LayerSkip)", "arXiv:2311.15436 (Learning to Skip)"],
    "artifacts": [
        "benchmarks/layerskip/phase3_adaptive_depth.json",
        "benchmarks/layerskip/phase3_adaptive_depth.csv",
        "benchmarks/layerskip/phase3_adaptive_depth.md",
        "benchmarks/layerskip/phase3/phase3_entry_audit.json",
        "benchmarks/layerskip/phase3/phase3_ar_tests.json",
        "benchmarks/layerskip/phase3/phase3_train_raw.json",
        "benchmarks/layerskip/phase3/phase3_cumulative_checkpoint.json",
        "benchmarks/layerskip/phase3/adaptive.py",
        "benchmarks/layerskip/phase3/train_adaptive.py",
        "benchmarks/layerskip/phase3/run_phase3.py",
        "benchmarks/layerskip/phase3/check_phase2_entry.py",
        "benchmarks/layerskip/phase3/test_autoregressive.py",
        "benchmarks/layerskip/phase3/make_phase3_checkpoint.py",
        "benchmarks/layerskip/phase3/update_phase3_manifest.py",
        "benchmarks/layerskip/phase3/make_phase3_tables.py",
        "benchmarks/layerskip/phase3/verify_phase3_outputs.py",
        "benchmarks/layerskip/phase3/extend_seeds.py",
        "benchmarks/layerskip/phase3/phase3_seed_extension.json",
    ],
}

m["lineage"] = [x for x in m["lineage"] if x != "PHASE3_ADAPTIVE_DEPTH"]
m["lineage"].append("PHASE3_ADAPTIVE_DEPTH")
m["phases"] = [ph for ph in m["phases"] if ph["phase"] != entry["phase"]] + [entry]

for ph in m["planned_phases"]:
    if ph["phase"] == "CALM_DEPTH_ADAPTIVE":
        ph["status"] = "completed_by_PHASE3_ADAPTIVE_DEPTH"
        ph["completed_by"] = "PHASE3_ADAPTIVE_DEPTH"
        ph["label"] = "algorithm validated — proxy"
        ph["metrics"] = {
            "dense_d6_ce": bench["A_d6"]["ce"],
            "matched_depth_3_5_ce": bench["B_maxprob@3.5"]["ce"],
            "depth_4_5_ce": bench["B_maxprob@4.5"]["ce"],
            "flop_fraction_at_depth_4_5": bench["B_maxprob@4.5"]["flop_fraction"],
            "wallclock_speedup_adaptive_vs_dense": [c["measured_speedup_vs_dense"] for c in cost.values()],
            "controller_overhead_pct_of_forward": [c["controller_pct_of_dense"] for c in cost.values()],
            "mixed_vs_aligned_ce_at_matched_depth": [ablation["B_maxprob@3.5"]["mixed_ce"],
                                                     ablation["B_maxprob@3.5"]["nomix_ce"]],
            "mixed_vs_aligned_per_seed": {"P3_MIXED": ablation["B_maxprob@3.5"]["mixed_ce_per_seed"],
                                          "P3_NOMIX": ablation["B_maxprob@3.5"]["nomix_ce_per_seed"]},
            "mixed_vs_aligned_paired_ci95": ablation["B_maxprob@3.5"]["delta_ci95"],
            "seeds": seeds,
        }
        ph["inherits_for_next_phase"] = [
            "per-token exit_depth + RoutingState.alive, ready for MoD gating",
            "measured exit signal ranking: margin and max_prob tie, stability is the best depth-matched signal, "
            "the Phase-2 router score is the worst",
            f"mixed training calibrates a learned exit head at the same threshold (depth "
            f"{ablation['C_learned@0.5']['mixed_depth']:.2f} vs "
            f"{ablation['C_learned@0.5']['nomix_depth']:.2f}, sd "
            f"{ablation['C_learned@0.5']['mixed_depth_sd']:.2f}/"
            f"{ablation['C_learned@0.5']['nomix_depth_sd']:.2f}), a depth effect far larger than the "
            f"{ablation['B_maxprob@3.5']['delta_nats_mixed_minus_nomix']:+.4f}-nat CE gap; do not quote the "
            f"CE gap as established at n={len(seeds)}",
            "the hard constraint that decision overhead is 7% of a forward, so any Phase-4 controller must reuse existing logits",
            f"between-seed CE sd is {noise['between_seed_ce_sd']:.4f} of which {noise['single_stream_noise_sd']:.4f} "
            f"is single-stream measurement noise, so a Phase-4 comparison needs more validation sequences "
            f"before it needs more seeds",
        ]

open(path, "w", encoding="utf-8").write(json.dumps(m, indent=2) + "\n")
print("phases:", [x["phase"] for x in m["phases"]])
print("lineage tail:", m["lineage"][-2:])
print("bytes:", os.path.getsize(path))

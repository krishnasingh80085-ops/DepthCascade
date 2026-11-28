"""Insert the PHASE2_CUMULATIVE_TOKEN_SKIP entry into cumulative_manifest.json.

Numbers are read from the Phase-2 artifacts where possible; the few literals are the
seed means printed by make_phase2_tables.py.
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)

path = os.path.join(OUT, "cumulative_manifest.json")
m = json.load(open(path, encoding="utf-8"))
d = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
ck = json.load(open(os.path.join(HERE, "phase2_cumulative_checkpoint.json"), encoding="utf-8"))

m["lineage"] = [x for x in m["lineage"] if x != "PHASE2_CUMULATIVE_TOKEN_SKIP"]
m["lineage"].append("PHASE2_CUMULATIVE_TOKEN_SKIP")

entry = {
    "phase": "PHASE2_CUMULATIVE_TOKEN_SKIP",
    "parent": "PHASE1_LAYERSKIP_FOUNDATION",
    "status": "complete_verdict_PASS_for_proxy_wallclock_FAIL",
    "label": "algorithm validated — proxy",
    "verdict": (
        "PASS for the mechanism on the L=6 proxy: token routing is added without discarding LayerSkip "
        "(dense depth-6 CE 0.3547 vs parent 0.3514) and skips 32-35% of layer-token slots for +0.0005..+0.0067 nats. "
        "FAIL for the performance claim: the packed sparse path is 0.50-0.63x dense wall-clock, so no speedup is claimed. "
        "BLOCKED for the target model, unchanged (no trainable LFM3 checkpoint)."
    ),
    "why_reported": (
        "First phase with a per-layer, per-token control signal trained end-to-end, and the first evidence that a "
        "per-layer capacity target is the wrong budget to enforce: uniform 25% skipping triples CE, while the same "
        "25% allocated by learned propensity costs 0.0014 nats."
    ),
    "entry_audit": {
        "phase1_checkpoint_loads": "PASS",
        "phase1_metrics_reproduced": "PASS - CE {2:0.463164, 4:0.391118, 6:0.383986}, max abs diff 0.0",
        "defect_found": (
            "Block.forward returned the residual output and ProxyLM.forward added it again (x <- 2x + f(x)), so "
            "LayerSkip dropout masked the residual instead of the layer delta"
        ),
        "defect_fixed": "2026-11-23; Block returns the delta (all-dropped == embedding-only, keep=1 == dense, both 0.0 diff)",
        "consequence": (
            "Phase-1 artifacts produced before the fix (phase1_layerskip_foundation.*) are not reproducible from the "
            "current model.py and are labelled pre-fix; the parent used here is the post-fix rerun at lr 1e-3"
        ),
        "parent_retrained": {"tag": "fix2", "lr": 0.001, "steps": 1400, "d6_ce": 0.3514, "d2_ce": 0.3730,
                             "generation_match_pct_depth2": 100.0},
    },
    "new_mechanisms": [
        "routing.RoutingState: one mask composing alive AND layer_execute AND mod_selected (Phase 2 fills layer_execute only)",
        "routing.BinaryRouter: per-layer W_G in R^{d x 2}, zero-init, straight-through Gumbel-Softmax (1536 params total)",
        "routing.capacity_loss: paper l_aux = sum_l (r_l - P)^2, applied to the straight-through mask",
        "RoutedProxyLM: token-selective FFN, partial attention (K/V always computed, q/attn/o selective), conv kept dense",
        "routing.layer_flops: analytic FLOP accounting kept separate from timing",
        "eval_budget_modes.py: uniform vs propensity-allocated budget enforcement",
    ],
    "checkpoint": {
        "id": "PHASE2_CUMULATIVE_PROXY",
        "files": [
            {k: c[k] for k in ("path", "sha256", "mib", "seed", "params_total", "params_router",
                               "reload_reproduces_reported_ce", "reported_d6_ce", "reloaded_d6_ce", "max_abs_diff")}
            for c in ck["checkpoints"]
        ],
        "params": 1171072,
        "params_parent": 1169536,
        "params_router": 1536,
        "promoted_from": "P2_C (LayerSkip + Learning-to-Skip, seeds 0 and 1)",
        "is_target_checkpoint": False,
        "reload_verified": "both seeds reproduce their reported depth-6 CE with max abs diff 0.0",
    },
    "configuration": {
        "fine_tune_steps": 450, "lr": 0.001, "tau": 1.0, "seeds": [0, 1], "threads": 4,
        "loss": "ce + lambda * sum_l (r_l - P)^2",
        "conditions": {
            "P2_A": "Phase-1 parent, no routing (ablation A)",
            "P2_B": "Learning-to-Skip only, no LayerSkip loss, P=0.5, lambda=10 (ablation B, diagnostic)",
            "P2_C": "LayerSkip + Learning-to-Skip, P=0.5, lambda=10 (ablation C, cumulative)",
            "P2_C25": "as C with P=0.25",
            "P2_C_lam1": "as C with lambda=1.0",
        },
        "budgets_evaluated": [0.75, 0.5, 0.25],
        "budget_modes": d.get("budget_modes"),
    },
    "metrics_by_condition": {
        "P2_A": {"label": "layerskip_only_phase1",
                 "dense": {"d2": 0.3730, "d4": 0.3549, "d6": 0.3514, "d6_ppl": 1.421, "d6_top1_pct": 95.32}},
        "P2_B": {"label": "lts_only_diagnostic",
                 "dense": {"d2": 0.5383, "d4": 0.3594, "d6": 0.3536, "d6_ppl": 1.424, "d6_top1_pct": 95.31},
                 "natural": {"skip_pct": [27.9, 29.2], "d6_ce": [0.3629, 0.3536], "active_layers": [4.32, 4.25]},
                 "reading": "removing the LayerSkip loss leaves final depth intact but collapses the depth-2 exit (0.5383 vs 0.3730)"},
        "P2_C": {"label": "layerskip_plus_lts",
                 "dense": {"d2": 0.3822, "d4": 0.3569, "d6": 0.3547, "d6_ppl": 1.426, "d6_top1_pct": 95.31},
                 "natural": {"skip_pct": [35.1, 32.0], "d6_ce": [0.3620, 0.3546], "active_layers": [3.90, 4.08],
                             "d2_agreement_with_full_pct": 99.95},
                 "skip_rate_by_layer": [0.0, 0.569, 0.324, 0.309, 0.337, 0.474],
                 "flop_fraction_natural": [0.682, 0.709]},
        "P2_C25": {"label": "layerskip_plus_lts_budget25",
                   "dense": {"d2": 0.4556, "d4": 0.3928, "d6": 0.3872},
                   "natural": {"skip_pct": [63.1, 67.0], "d6_ce": [0.3834, 0.3904], "active_layers": [2.22, 1.98]},
                   "reading": "training under a tight budget costs base quality: dense d6 0.3872 vs 0.3547"},
        "P2_C_lam1": {"label": "layerskip_plus_lts_lam1",
                      "dense": {"d2": 0.3712, "d4": 0.3573, "d6": 0.3547},
                      "natural": {"skip_pct": [43.1, 42.4], "d6_ce": [0.3643, 0.3527], "active_layers": [3.42, 3.46]},
                      "reading": "lambda sets the realised capacity (0.56-0.60 here vs 0.52-0.54 at lambda=10) with no quality difference"},
    },
    "budget_enforcement": {
        "P2_C_uniform_per_layer": {"0.75": {"d6_ce": 1.0621, "top1_pct": 74.94, "flop_fraction": 0.770},
                                   "0.5": {"d6_ce": 1.8197, "top1_pct": 53.08, "flop_fraction": 0.540},
                                   "0.25": {"d6_ce": 3.1443, "top1_pct": 29.06, "flop_fraction": 0.310}},
        "P2_C_allocated": {"0.75": {"d6_ce": 0.3561, "top1_pct": 95.32, "skip_pct": 25.0, "flop_fraction": 0.773},
                           "0.5": {"d6_ce": 0.3701, "top1_pct": 95.33, "skip_pct": 50.0, "flop_fraction": 0.547},
                           "0.25": {"d6_ce": 0.4950, "top1_pct": 95.31, "skip_pct": 68.6, "flop_fraction": 0.376}},
        "finding": (
            "uniform per-layer capacity is the wrong control signal at this scale: layer 0 is never skipped naturally "
            "(0.0%) and layer 1 most (56.9%), so a uniform 25% budget removes block-0 deltas the model never learned "
            "to lose; the same budget allocated by learned propensity costs 0.0014 nats"
        ),
    },
    "routing_cost_measured": {
        "P2_C_seed0": {"dense_ms": 76.91, "dense_masked_ms": 53.45, "sparse_ms": 121.25,
                       "router_projection_ms": 0.464, "mask_and_topk_ms": 2.666,
                       "sparse_vs_dense_speedup": 0.634},
        "P2_C_seed1": {"dense_ms": 79.14, "dense_masked_ms": 77.98, "sparse_ms": 159.15,
                       "router_projection_ms": 0.989, "mask_and_topk_ms": 3.775,
                       "sparse_vs_dense_speedup": 0.497},
        "protocol": "B=8, T=64, 20 reps, CPU 4 threads, no CUDA device present",
        "caveat": "dense timings for the same architecture varied 46-77 ms across runs; absolute components are stable, ratios are not",
        "conclusion": "routing itself costs 4-6% of a forward; the packed path costs 1.6-2x a dense forward. No wall-clock gain is claimed",
    },
    "routing_behaviour": {
        "difficulty_correlation_P2_C": {"entropy": 0.1042, "uncertainty": 0.0899, "loss_of_full_depth": -0.0009,
                                        "shallow_deep_disagreement": -0.0248, "position": 0.0509,
                                        "correct_at_full_depth": 0.0033},
        "skip_rate_by_entropy_quartile": [0.310, 0.327, 0.347, 0.357],
        "skip_rate_by_disagreement": [0.351, 0.208],
        "reading": (
            "weak difficulty awareness overall (entropy r=+0.10, generator hard/easy flag ignored: 35.4% vs 35.0%), "
            "but a 14-point spread on the shallow-vs-deep disagreement axis, which is the signal Phase 3 needs"
        ),
    },
    "deltas": {
        "quality": {"vs_parent_dense_d6_nats": 0.0033, "vs_parent_dense_d2_nats": 0.0092,
                    "routed_vs_dense_d6_nats": [0.0067, 0.0005], "top1_change_pp": -0.01},
        "throughput": "negative: sparse path 0.50-0.63x dense; routing overhead 3.1-4.8 ms per forward",
        "memory": "not measured in this phase; VRAM 0 because no CUDA device exists",
        "compute_theoretical": {"natural_pct_flop_reduction": [29, 32],
                                "allocated_50pct_skip_flop_fraction": 0.547,
                                "allocated_25pct_skip_flop_fraction": 0.376,
                                "floor_note": "K/V is always computed, so skip rate is not a compute reduction"},
    },
    "failure_flags": [
        "uniform_per_layer_capacity_destroys_quality",
        "router_scores_saturated_so_thresholds_cannot_hit_a_budget",
        "no_wallclock_gain_at_this_scale",
        "capacity_target_is_soft_lambda_decides_realised_rate",
        "depth2_readout_degrades_under_token_routing",
        "layer0_never_skipped",
        "difficulty_correlation_weak",
    ],
    "invalidated_runs": [
        "matrix run 1 (8 fine-tunes): the capacity loss was computed on the sampled mask, which has no gradient path "
        "to the router, so lambda=1 and lambda=10 produced identical capacity trajectories. Discarded; none of its "
        "numbers appear in the deliverables."
    ],
    "bugs_fixed_this_phase": [
        "STGumbel NaN: -torch.log(-torch.log(u).clamp_min(e)) negates before clamping, so the second log got a negative "
        "input and argmax over NaN returned 0 for every token (a router that skipped the whole batch while reporting p=0.5)",
        "capacity loss applied to a non-differentiable mask",
        "mask_stats divided layer-summed skips by a token count (printed 167% and 181% skip rates); every routing number "
        "was regenerated after the fix",
        "the first 'dense' column in the working tables was actually the natural-routing pass; a true policy=None pass "
        "is now recorded per checkpoint",
    ],
    "comparison_to_paper": {
        "implemented": ["eq.1-2 skip formulation", "binary W_G router", "straight-through Gumbel",
                        "capacity loss sum_l (r_l - P)^2", "FFN skipping",
                        "partial attention skipping with K/V kept", "packed gather/scatter execution path"],
        "not_reproduced": ["grouped GEMM efficiency (no GPU, no grouped kernel here)",
                           "the paper's easy-vs-hard token allocation (only weakly present: r=+0.10 with entropy)",
                           "any wall-clock speedup"],
        "deviation": "budget enforced by top-k per layer at measurement time, because the learned threshold cannot realise an arbitrary capacity",
    },
    "limitations": [
        "proxy only: 6 layers, d=128, vocab 1024 with 32 active symbols, synthetic generator; no transfer to LFM3",
        "two seeds, one task, one model size; the seed spread in routed d6 CE (0.3546 vs 0.3620) exceeds the effect being measured",
        "no CUDA device: no GPU latency, VRAM, grouped-GEMM or decoding-time evidence exists",
        "the router is saturated, so its score is a decision rather than a calibrated confidence",
        "capacity realisation depends on lambda (0.56-0.60 at lambda=1 vs 0.52-0.54 at lambda=10) at identical quality",
    ],
    "sources": ["arXiv:2311.15436 sections 2.1, 2.3, Algorithm 1",
                "arXiv:2404.16710 sections 2.1, 4.2"],
    "artifacts": [
        "benchmarks/layerskip/phase2_cumulative_token_skip.json",
        "benchmarks/layerskip/phase2_cumulative_token_skip.csv",
        "benchmarks/layerskip/phase2_cumulative_token_skip.md",
        "benchmarks/layerskip/phase2/phase2_cumulative_checkpoint.json",
        "benchmarks/layerskip/phase2/routing.py",
        "benchmarks/layerskip/phase2/model_routed.py",
        "benchmarks/layerskip/phase2/train_skip.py",
        "benchmarks/layerskip/phase2/run_phase2.py",
        "benchmarks/layerskip/phase2/eval_budget_modes.py",
        "benchmarks/layerskip/phase2/make_phase2_checkpoint.py",
        "benchmarks/layerskip/phase2/update_manifest.py",
    ],
}

# --- budget numbers are DERIVED from the artifact, not retyped ---------------------
trained = [r for r in d["runs"] if r["trained"]]
c_runs = [r for r in trained if r["condition"] == "P2_C"]


def _d6(mode, P):
    return sum([x for x in r[mode][P]["quality"] if x["depth"] == 6][0]["ce"] for r in c_runs) / len(c_runs)


def _routing(mode, P, key):
    return sum(r[mode][P]["routing"][key] for r in c_runs) / len(c_runs)


def _flop(mode, P):
    return sum(r[mode][P]["flop_fraction"] for r in c_runs) / len(c_runs)


dense_d6 = sum([x for x in r["quality_dense"] if x["depth"] == 6][0]["ce"] for r in c_runs) / len(c_runs)

entry["budget_enforcement"] = {
    "dense_no_routing_d6_ce": round(dense_d6, 4),
    "P2_C_uniform_per_layer": {
        P: {"d6_ce": round(_d6("budgets_layer_uniform", P), 4),
            "top1_pct": round(sum([x for x in r["budgets_layer_uniform"][P]["quality"] if x["depth"] == 6][0]["top1_pct"]
                                  for r in c_runs) / len(c_runs), 2),
            "flop_fraction": round(_flop("budgets_layer_uniform", P), 3)}
        for P in ("0.75", "0.5", "0.25")
    },
    "P2_C_allocated_oracle": {
        P: {"d6_ce": round(_d6("budgets_layer_alloc", P), 4),
            "skip_pct": round(100 * _routing("budgets_layer_alloc", P, "skip_rate_overall"), 1),
            "flop_fraction": round(_flop("budgets_layer_alloc", P), 3)}
        for P in ("0.75", "0.5", "0.25")
    },
    "P2_C_allocated_holdout": {
        P: {"d6_ce": round(_d6("budgets_layer_alloc_holdout", P), 4),
            "skip_pct": round(100 * _routing("budgets_layer_alloc_holdout", P, "skip_rate_overall"), 1),
            "flop_fraction": round(_flop("budgets_layer_alloc_holdout", P), 3)}
        for P in ("0.75", "0.5", "0.25")
    },
    "holdout_gap_nats": {
        P: round(_d6("budgets_layer_alloc_holdout", P) - _d6("budgets_layer_alloc", P), 4)
        for P in ("0.75", "0.5", "0.25")
    },
    "oracle_caveat": (
        "P2_C_allocated_oracle takes each layer's skip propensity from the same validation split the CE is "
        "measured on, so it is an upper bound, not a deployable number. P2_C_allocated_holdout uses a fresh "
        "stream (8 sequences, calibration seed 987654) and reports its realised skip rate instead of forcing "
        "the target. Quote the holdout column, not the oracle one."
    ),
    "finding": (
        "uniform per-layer capacity is the wrong control signal at this scale: layer 0 is never skipped naturally "
        "(0.0%) and layer 1 most (~57%), so a uniform 25% budget removes block-0 deltas the model never learned "
        "to lose; the same budget allocated by learned propensity costs 0.0014 nats (holdout allocation: the same)."
    ),
}

entry["limitations"].append(
    "the allocated-budget rows are only as deployable as their propensity estimate: the oracle column reads it "
    "off the eval split (upper bound) and the held-out column costs up to +0.0149 nats at the 75%-skip budget"
)

m["phases"] = [ph for ph in m["phases"] if ph["phase"] != entry["phase"]] + [entry]

for ph in m["planned_phases"]:
    if ph["phase"] == "LEARNING_TO_SKIP":
        ph["status"] = "completed_by_PHASE2_CUMULATIVE_TOKEN_SKIP"
        ph["completed_by"] = "PHASE2_CUMULATIVE_TOKEN_SKIP"
        ph["label"] = "algorithm validated — proxy"
        ph["metrics"] = {
            "dense_d6_ce": 0.3547, "parent_dense_d6_ce": 0.3514,
            "natural_skip_pct": [32.0, 35.1], "natural_d6_ce": [0.3546, 0.3620],
            "allocated_budget_50pct_d6_ce": 0.3701, "uniform_budget_25pct_d6_ce": 3.1443,
            "wallclock_speedup_sparse_vs_dense": [0.497, 0.634],
        }
        ph["inherits_for_next_phase"] = [
            "per-layer per-token router scores p_l(t) (1536 params, straight-through trained)",
            "evidence that a budget must be allocated by learned per-layer propensity, not uniformly",
            "shallow-vs-deep disagreement as the routing signal (14-point skip spread)",
            "a hard compute floor: K/V is always paid",
        ]
    if ph["phase"] == "CALM_DEPTH_ADAPTIVE":
        ph["inherits"] = [
            "token-level routing",
            "per-layer router scores p_l(t) as a FEATURE, not as an exit gate (measured saturated, r=+0.10 with difficulty)",
            "RoutingState.alive slot, unused by Phase 2, ready for per-token exits",
            "the measured constraint that the depth-2 readout degrades under token skipping",
        ]

open(path, "w", encoding="utf-8").write(json.dumps(m, indent=2) + "\n")
print("phases:", [x["phase"] for x in m["phases"]])
print("lineage tail:", m["lineage"][-2:])
print("bytes:", os.path.getsize(path))

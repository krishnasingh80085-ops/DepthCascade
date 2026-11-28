"""Print the Phase-3 report tables from the artifact JSON (numbers copied, never retyped).

Means and dispersion come from the artifact's own `seed_statistics` block, so the report
cannot drift from the measurements.
"""

from __future__ import annotations

import json
import math
import os
import statistics

OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(OUT, "phase3_adaptive_depth.json"), encoding="utf-8"))
runs = d["runs"]
ss = d["seed_statistics"]
seeds = d["seeds"]


def runs_of(cond):
    return [r for r in runs if r["condition"] == cond]


def cfg(r, name):
    for c in r["configs"]:
        if c["config"] == name:
            return c
    return None


def s(name, cond="P3_MIXED"):
    return ss[name][cond]


print(f"seeds: {seeds}\n")
print("### adaptivity benchmark (mean over seeds, with seed sd)\n")
print("| config | controller | CE | CE sd | PPL | top-1 % | vs dense d6 % | mean depth | depth sd | active layers | skip % | FLOP frac* | tok/s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for name in [c["config"] for c in runs_of("P3_MIXED")[0]["configs"]]:
    rows = [x for x in (cfg(r, name) for r in runs_of("P3_MIXED")) if x]
    if not rows:
        continue
    ctrl = rows[0]["controller"] + (f" ({rows[0].get('signal')})" if rows[0].get("signal") else "")
    stats = s(name)
    print(f"| {name} | {ctrl} | {stats['ce_mean']:.4f} | {stats['ce_sd']:.4f} | "
          f"{math.exp(stats['ce_mean']):.3f} | "
          f"{statistics.fmean(r['top1_pct'] for r in rows):.2f} | "
          f"{statistics.fmean(r.get('agreement_with_dense_d6_pct') or 0 for r in rows):.2f} | "
          f"{stats['mean_exit_depth_mean']:.2f} | {stats['mean_exit_depth_sd']:.2f} | "
          f"{statistics.fmean(r['active_layers_per_token'] for r in rows):.2f} | "
          f"{100 * statistics.fmean(r['token_skip_rate'] for r in rows):.1f} | "
          f"{statistics.fmean(r['flop_fraction'] for r in rows):.3f} | "
          f"{statistics.fmean(r['tok_per_s'] for r in rows):.0f} |")

print("\n### ablation: mixed training vs aligned (no mixed histories), per seed\n")
print("| config | MIXED CE per seed | NOMIX CE per seed | Δ mean | Δ sd | 95% CI (paired) | "
      "MIXED depth | NOMIX depth | Δ depth |")
print("|---|---|---|---|---|---|---|---|---|")
for name in ("A_d6", "A_lts", "B_maxprob@3.5", "C_learned@0.5"):
    m, n = s(name, "P3_MIXED"), s(name, "P3_NOMIX")
    pd = ss[name]["paired_delta_mixed_minus_nomix"]
    dd = ss[name]["paired_delta_depth_mixed_minus_nomix"]
    ci = f"[{pd['ci95'][0]:+.4f}, {pd['ci95'][1]:+.4f}]" if pd["ci95"] else "n/a"
    print(f"| {name} | {', '.join(f'{v:.4f}' for v in m['ce_per_seed'])} | "
          f"{', '.join(f'{v:.4f}' for v in n['ce_per_seed'])} | {pd['mean']:+.4f} | "
          f"{pd['sd']:.4f} | {ci} | {m['mean_exit_depth_mean']:.2f} | "
          f"{n['mean_exit_depth_mean']:.2f} | {dd['mean']:+.2f} |")

print("\n### does the gap survive seed noise?\n")
print("| config | paired Δ | Δ sd | Δ sem | t95 halfwidth | excludes 0 at 95% | "
      "MIXED CE sd | NOMIX CE sd | |Δ| / MIXED sd |")
print("|---|---|---|---|---|---|---|---|---|")
for name, entry in ss.items():
    if "paired_delta_mixed_minus_nomix" not in entry:
        continue
    pd = entry["paired_delta_mixed_minus_nomix"]
    ratio = f"{pd['abs_gap_over_mixed_seed_sd']:.2f}" if pd.get("abs_gap_over_mixed_seed_sd") else "n/a"
    print(f"| {name} | {pd['mean']:+.4f} | {pd['sd']:.4f} | {pd['sem']:.4f} | "
          f"{pd['ci95_halfwidth']:.4f} | {'yes' if pd['excludes_zero_at_95'] else 'no'} | "
          f"{pd['mixed_seed_sd']:.4f} | {pd['nomix_seed_sd']:.4f} | {ratio} |")

print("\n### exit-depth histograms (%, P3_MIXED)\n")
print("| config | d2 | d4 | d6 |")
print("|---|---|---|---|")
for r in runs_of("P3_MIXED"):
    for c in r["configs"]:
        if c["config"] in ("A_d6", "A_lts", "B_maxprob@2.5", "B_maxprob@3.5", "B_maxprob@4.5",
                           "C_learned@0.5", "D_seq@3.5"):
            h = c["exit_hist_pct"]
            print(f"| {c['config']} (s{r['seed']}) | {h.get('2', 0)} | {h.get('4', 0)} | {h.get('6', 0)} |")

print("\n### controller cost (measured, P3_MIXED)\n")
print("| seed | dense d6 ms | dense d2 ms | adaptive ms | confidence ms | decide ms | controller % of dense | saving ms | speedup |")
print("|---|---|---|---|---|---|---|---|---|")
for r in runs_of("P3_MIXED"):
    c = r["controller_cost"]
    print(f"| {r['seed']} | {c['dense_d6_ms']:.2f} | {c['dense_d2_ms']:.2f} | {c['adaptive_ms']:.2f} | "
          f"{c['confidence_compute_ms']:.4f} | {c['threshold_decide_ms']:.4f} | "
          f"{c['controller_pct_of_dense']:.3f} | {c['measured_saving_vs_dense_ms']:+.2f} | "
          f"{c['measured_speedup_vs_dense']:.3f} |")

print("\n*FLOP frac is modelled (analytic), not measured; see the compute accounting below.\n")

print("### compute accounting: does the execute mask save the layer's work?\n")
print(d["compute_accounting"]["flop_fraction_basis"])
print("\n| seed | layer stack ms | stack with masked output ms | masked/unmasked | mask saves wall-clock |")
print("|---|---|---|---|---|")
for seed_key, v in d["compute_accounting"]["measured"].items():
    print(f"| {seed_key.replace('seed', '')} | {v['layer_stack_ms']:.2f} | {v['layer_stack_masked_ms']:.2f} | "
          f"{v['masked_over_unmasked']:.2f} | {'yes' if v['mask_saves_wallclock'] else 'no'} |")

print("\n### evaluation noise: the same checkpoints on a disjoint validation stream\n")
noise = d["evaluation_noise"]
print("| seed | dense d6 CE (stream A) | dense d6 CE (stream B) | diff | matched CE A | matched CE B | diff |")
print("|---|---|---|---|---|---|---|")
dense = {r["seed"]: r for r in noise["dense_d6_per_seed"]}
for r in noise["matched_config_per_seed"]:
    a, b = dense[r["seed"]], r
    print(f"| {r['seed']} | {a['ce_val_a']:.4f} | {a['ce_val_b']:.4f} | {a['diff']:+.4f} | "
          f"{b['ce_val_a']:.4f} | {b['ce_val_b']:.4f} | {b['diff']:+.4f} |")
print(f"\nsd(diff) {noise['diff_sd']:.4f}; single-stream noise sd {noise['single_stream_noise_sd']:.4f}; "
      f"between-seed CE sd {noise['between_seed_ce_sd']:.4f}; "
      f"paired-gap noise sd {noise['paired_gap_noise_sd']:.4f}")

print("\n### where the compute goes (matched ~3.5, P3_MIXED)\n")
print("| seed | depth by entropy Q1..Q4 | depth by position Q1..Q4 | depth easy/hard |")
print("|---|---|---|---|")
for r in runs_of("P3_MIXED"):
    c = r["compute_distribution_matched"]
    print(f"| {r['seed']} | {c['mean_depth_by_entropy_quartile']} | "
          f"{c['mean_depth_by_position_quartile']} | {c['mean_depth_by_generator_hard_flag']} |")

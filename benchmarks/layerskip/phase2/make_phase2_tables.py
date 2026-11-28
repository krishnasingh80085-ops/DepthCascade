"""Print the Phase-2 report tables from the artifact JSON (numbers are copied, not retyped)."""

from __future__ import annotations

import json
import os
import statistics

OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
runs = d["runs"]
CONDS = list(dict.fromkeys(r["condition"] for r in runs))


def by_cond(name):
    return [r for r in runs if r["condition"] == name]


def mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.fmean(vals) if vals else float("nan")


def dense_rows(run):
    return run.get("quality_dense") or run["quality"]


def at_depth(rows, depth, key):
    for r in rows:
        if r["depth"] == depth:
            return r[key]
    return None


print("### quality with NO routing (every layer runs) per condition\n")
print("| condition | d2 CE | d4 CE | d6 CE | d6 PPL | d6 top-1 % | d2 top-1 % | d2 agreement % |")
print("|---|---|---|---|---|---|---|---|")
for name in CONDS:
    rs = by_cond(name)
    q = lambda r, dep, k: at_depth(dense_rows(r), dep, k)
    print(f"| {name} | {mean([q(r,2,'ce') for r in rs]):.4f} | "
          f"{mean([q(r,4,'ce') for r in rs]):.4f} | "
          f"{mean([q(r,6,'ce') for r in rs]):.4f} | "
          f"{mean([q(r,6,'ppl') for r in rs]):.3f} | "
          f"{mean([q(r,6,'top1_pct') for r in rs]):.2f} | "
          f"{mean([q(r,2,'top1_pct') for r in rs]):.2f} | "
          f"{mean([q(r,2,'agreement_with_full_pct') for r in rs]):.2f} |")

print("\n### natural (learned threshold p >= 0.5) routing\n")
print("| condition | seed | capacity target | skip % | easy skip % | hard skip % | active layers | d6 CE | d6 top-1 % |")
print("|---|---|---|---|---|---|---|---|---|")
for name in CONDS:
    for r in by_cond(name):
        if not r["routing"]:
            continue
        rt = r["routing"]
        print(f"| {name} | {r['seed']} | {r['P_target']} | {100*rt['skip_rate_overall']:.1f} | "
              f"{100*rt['skip_rate_easy_tokens']:.1f} | {100*rt['skip_rate_hard_tokens']:.1f} | "
              f"{rt['active_layers_per_token']:.2f} | {at_depth(r['quality'],6,'ce'):.4f} | "
              f"{at_depth(r['quality'],6,'top1_pct'):.2f} |")

print("\n### per-layer natural skip rate (mean over seeds)\n")
print("| condition | L0 | L1 | L2 | L3 | L4 | L5 |")
print("|---|---|---|---|---|---|---|")
for name in CONDS:
    rs = [r for r in by_cond(name) if r["routing"]]
    if not rs:
        continue
    cells = [f"{100*mean([r['routing']['skip_rate_by_layer'][l] for r in rs]):.1f}" for l in range(6)]
    print(f"| {name} | " + " | ".join(cells) + " |")

for field, title in (("budgets_layer_uniform", "UNIFORM per-layer budget (the l_aux target)"),
                     ("budgets_layer_alloc", "PROPENSITY-ALLOCATED budget, allocation from the EVAL split (oracle)"),
                     ("budgets_layer_alloc_holdout", "PROPENSITY-ALLOCATED budget, allocation from a HELD-OUT stream")):
    print(f"\n### {title}\n")
    print("| condition | budget (execute) | d2 CE | d6 CE | d6 top-1 % | d2 agreement % | skip % | active layers |")
    print("|---|---|---|---|---|---|---|---|")
    for name in CONDS:
        rs = [r for r in by_cond(name) if r.get(field)]
        if not rs:
            continue
        for P in ("0.75", "0.5", "0.25"):
            rows = [r[field][P] for r in rs if P in r[field]]
            print(f"| {name} | {P} | "
                  f"{mean([at_depth(b['quality'],2,'ce') for b in rows]):.4f} | "
                  f"{mean([at_depth(b['quality'],6,'ce') for b in rows]):.4f} | "
                  f"{mean([at_depth(b['quality'],6,'top1_pct') for b in rows]):.2f} | "
                  f"{mean([at_depth(b['quality'],2,'agreement_with_full_pct') for b in rows]):.2f} | "
                  f"{100*mean([b['routing']['skip_rate_overall'] for b in rows]):.1f} | "
                  f"{mean([b['routing']['active_layers_per_token'] for b in rows]):.2f} |")

print("\n### routing vs difficulty (trained conditions)\n")
for name in CONDS:
    rs = [r for r in by_cond(name) if r.get("difficulty_correlation")]
    if not rs:
        continue
    print(f"**{name}** point-biserial correlation of per-token skip fraction with:")
    for k in rs[0]["difficulty_correlation"]:
        print(f"  - {k:32} {mean([r['difficulty_correlation'].get(k) for r in rs]):+.4f}")
    print("  skip rate by quartile / level:")
    for k, v in rs[0]["routing_buckets"].items():
        vals = []
        for i in range(len(v)):
            vals.append(mean([r["routing_buckets"][k][i] for r in rs if k in r["routing_buckets"]]))
        print(f"  - {k:32} " + "  ".join(f"{100*x:.1f}" for x in vals))

print("\n### routing cost (measured, CPU, 4 threads)\n")
print("| condition | dense ms | dense+mask ms | sparse ms | router proj ms | mask+topk ms | overhead % | speedup | FLOP fraction |")
print("|---|---|---|---|---|---|---|---|---|")
for name in CONDS:
    rs = [r for r in by_cond(name) if r.get("profiling")]
    if not rs:
        continue
    p = rs[0]["profiling"]
    print(f"| {name} | {p['dense_ms']:.2f} | {p['dense_masked_ms']:.2f} | {p['sparse_ms']:.2f} | "
          f"{p['router_projection_ms']:.3f} | {p['mask_and_topk_ms']:.3f} | "
          f"{p['overhead_pct_of_dense']:+.1f} | {p['measured_speedup_sparse_vs_dense']:.3f} | "
          f"{p['theoretical_flop_fraction']:.3f} |")
print("\nprofiling keys:", sorted(next(r for r in runs if r.get("profiling"))["profiling"].keys()))

print("\n### training cost\n")
print("| condition | seed | steps | wall s | tok/s | final CE | final capacity |")
print("|---|---|---|---|---|---|---|")
for r in runs:
    if not r["train"]:
        continue
    t = r["train"]
    print(f"| {r['condition']} | {r['seed']} | {t['steps']} | {t['wall_s']:.1f} | "
          f"{t['tok_per_s']:.1f} | {t['final_ce']:.4f} | {t['final_capacity_mean']:.3f} |")

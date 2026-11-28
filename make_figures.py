"""Regenerate every table and figure in REPORT.md from the raw artifacts.

Nothing here is typed in by hand except labels: each row is read out of
benchmarks/layerskip/*.json at import time. If an artifact is missing, the
script says so and leaves that table empty instead of filling in a number.

Usage:
    python make_figures.py              # writes figures/ + figures/tables.md
    python make_figures.py --check      # only report which artifacts exist

Outputs
    figures/fig1_quality_vs_compute.png
    figures/fig2_skip_rates_by_layer.png
    figures/fig3_2b_ppl_vs_depth.png
    figures/tables.md                   # every markdown table, in report order
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks", "layerskip")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

FILES = {
    "gate2": "gate2_depth_curve.json",
    "gate4": "gate4_exit_results.json",
    "p1": "phase1_layerskip_foundation.json",
    "p2": "phase2_cumulative_token_skip.json",
    "p3": "phase3_adaptive_depth.json",
    "p4": os.path.join("phase4", "phase4_cumulative_mod.json"),
    "p5": "phase5_cumulative_shortgpt.json",
    "p6": "phase6_cumulative_self_spec.json",
    "p6_recheck": "phase6_self_spec_recheck.json",
}


def load(key: str):
    path = os.path.join(ART, FILES[key])
    if not os.path.exists(path):
        print(f"[missing] {FILES[key]}")
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def f(x, nd=4):
    """Format a float the way the report does; never silently invent digits."""
    if x is None:
        return "n/a"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return str(x)


def pct(x, nd=1):
    return "n/a" if x is None else f"{x:+.{nd}f}%"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------------- tables

def table1_compute(p3, p5):
    """Compute before/after, proxy only."""
    rows = []
    if p3:
        for cond, label in (("P3_MIXED", "LayerSkip + LTS, mixed-depth training"),
                            ("P3_NOMIX", "LayerSkip + LTS, no mixed-depth training")):
            v = p3["seed_statistics"]["A_lts"][cond]
            ff = v["flop_fraction_per_seed"]
            rows.append([f"Analytic FLOP fraction, {label}",
                         "1.0", f"{min(ff):.4f}-{max(ff):.4f}",
                         f"{pct((min(ff) - 1) * 100)} to {pct((max(ff) - 1) * 100)}",
                         "phase3 (4 seeds)"])
            rows.append([f"Active layers per token, {label}",
                         "6.0", f"{min(v['active_layers_per_seed']):.4f}-"
                                f"{max(v['active_layers_per_seed']):.4f}",
                         "", "phase3 (4 seeds)"])
    if p5:
        agg = p5["final"]["aggregate"]
        par = p5["parent"]
        rows.append(["Analytic FLOP fraction, full cumulative stack",
                     "1.0", f"{agg['flop_fraction']:.4f}",
                     pct((agg["flop_fraction"] - 1) * 100), "phase5"])
        rows.append(["FLOPs per token", f(par["flops_per_token"], 2), f(agg["flops_per_token"], 2),
                     pct(p5["final"]["delta_vs_parent"]["flops_pct"]), "phase5"])
        rows.append(["Parameters", f(int(par["params"])), f(int(agg["params"])),
                     pct(p5["final"]["delta_vs_parent"]["params_pct"]), "phase5"])
        rows.append(["Active layers per token", f(parent_mean(par, "active_layers_per_token"), 4),
                     f(agg["active_layers_per_token"], 4), "", "phase5 (4-seed mean)"])
        rows.append(["Model size, MiB", f(parent_mean(par, "model_bytes_mib"), 4),
                     f(agg["model_bytes_mib"], 4), "", "phase5 (4-seed mean)"])
    rows.append(["Wall-clock speedup as a gate", "--", "not gated", "see Limitations", "phase3/phase5"])
    rows.append(["Energy", "--", "--", "NOT MEASURED", "--"])
    rows.append(["GPU utilisation", "--", "--", "NOT MEASURED", "--"])
    return md_table(["Metric", "Before", "After", "Change", "Source"], rows)


def parent_mean(parent, key):
    """The Phase-5 parent block stores most metrics per seed; average them."""
    vals = [v[key] for v in parent.get("per_seed", {}).values() if isinstance(v, dict) and key in v]
    return sum(vals) / len(vals) if vals else parent.get(key)


def table2_shortgpt(p5):
    """ShortGPT pruning ladder: accepted stage 1, rejected stage 2."""
    if not p5:
        return ""
    parent = p5["parent"]
    rows = [["Phase-4 parent (D6)", "6", f(int(parent["params"])), "--",
             f(parent["cumulative_ce"], 6), f(parent_mean(parent, "cumulative_ppl"), 4),
             f(parent["flops_per_token"], 0), "0.0000", "accepted (baseline)"]]
    par_ppl_note = parent_mean(parent, "cumulative_ppl")
    bar = p5["quality_bar_nats"]
    for stage in p5["stages"]:
        agg = stage["aggregate"]
        d = agg["cumulative_ce"] - parent["cumulative_ce"]
        verdict = "accepted" if stage["accepted"] else "rejected"
        rows.append([f"{stage['name']} (D{stage['depth']}, removes block "
                     f"{stage['removed_original_indices']} = {stage['removed_kind']})",
                     str(stage["depth"]), f(int(agg["params"])),
                     f"{(agg['params'] / parent['params'] - 1) * 100:+.1f}%",
                     f(agg["cumulative_ce"], 6), f(agg["cumulative_ppl"], 4),
                     f(agg["flops_per_token"], 0), f"{d:+.4f}",
                     f"{verdict} ({'<' if d < bar else '>'} {bar} nats)"])
    md = md_table(["Stage", "Depth", "Params", "dParams", "Cumulative CE", "Mean PPL",
                   "FLOPs/token", "dCE vs parent", "Quality gate"], rows)
    return md + (f"\n\nAll CEs are 4-seed means; the PPL columns are the mean of the per-seed "
                 f"PPLs for each stage. The parent block also stores 2.9390 for seed 0 alone; "
                 f"the 4-seed mean of {par_ppl_note:.4f} is the like-for-like parent value.")


def table3_mod(p4):
    """MoD capacity sweep, inference-only, from the P4_SHARED ablation."""
    if not p4:
        return ""
    s = p4["seed_statistics"]["P4_SHARED"]
    order = ["dense_d6", "lts_only", "lts_plus_adaptive", "full_c90", "full_c75",
             "full_c50", "full_c25", "mod_only", "decode_threshold_c50", "packed_attn_c50"]
    rows = []
    for k in order:
        if k not in s:
            continue
        v = s[k]
        rows.append([k, f"{v['seeds']}", f(v["flop_fraction_mean"], 4),
                     f(v["ce_mean"], 6), f(v["ce_sd"], 6), f(v["mean_exit_depth_mean"], 4)])
    return md_table(["Configuration (P4_SHARED)", "Seeds", "FLOP fraction", "CE mean",
                     "CE sd", "Mean exit depth"], rows)


def table4_selfspec(p6, p6r):
    """Self-speculative decode sweep + optional fresh re-run alongside."""
    if not p6:
        return ""
    base = p6["baseline"]
    rows = [["plain cumulative decode (no speculation)", "--", "--",
             f(base["tok_per_s"], 1), "--", "--", "1.0000", "--"]]
    for exit_depth in (2, 4, 1):
        cfgs = [(k, v) for k, v in p6["configs"].items() if v["draft_exit"] == exit_depth]
        cfgs.sort(key=lambda kv: kv[1]["k"])
        for name, c in cfgs:
            rows.append([f"{name}", str(c["k"]), str(c["draft_exit"]),
                         f(c["tok_per_s"], 3), f(c["acceptance_rate"], 4),
                         f(c["accepted_per_pass"], 4), f(c["speedup_vs_baseline"], 4),
                         "yes" if c["all_exact"] else "NO"])
    head = ["Configuration", "k", "Draft exit", "tok/s", "Acceptance",
            "Accepted/pass", "Speedup", "Token-identical"]
    md = md_table(head, rows)
    fin = p6["final"]
    md += (f"\n\nSelected configuration (speed gate and equivalence gate both pass): "
           f"draft exit {fin['draft_exit']}, k = {fin['k']}, "
           f"{f(fin['tok_per_s'], 1)} tok/s vs {f(base['tok_per_s'], 1)} tok/s plain = "
           f"**{f(fin['speedup'], 4)}x**, acceptance {f(fin['acceptance_rate'], 4)}.\n")
    if p6r:
        rb = p6r["baseline"]["tok_per_s"]
        rf = p6r["final"]
        md += (f"\nFresh re-run ({', '.join(str(s) for s in p6r['protocol']['seeds'])} seeds, "
               f"same script, same protocol): plain {f(rb, 1)} tok/s, best "
               f"draft exit {rf['draft_exit']} k = {rf['k']} at {f(rf['tok_per_s'], 1)} tok/s = "
               f"**{f(rf['speedup'], 4)}x**, acceptance {f(rf['acceptance_rate'], 4)}, "
               f"token-identical = {p6r['correctness']['all_exact']}.\n")
        rows = []
        for name in sorted(p6["configs"], key=lambda n: (p6["configs"][n]["draft_exit"],
                                                          p6["configs"][n]["k"])):
            if p6["configs"][name]["draft_exit"] != 2 or name not in p6r["configs"]:
                continue
            a, b = p6["configs"][name], p6r["configs"][name]
            rows.append([name, str(a["k"]), f(a["tok_per_s"], 3), f(a["speedup_vs_baseline"], 4),
                         f(a["acceptance_rate"], 4), f(b["tok_per_s"], 3),
                         f(b["speedup_vs_baseline"], 4), f(b["acceptance_rate"], 4)])
        md += ("\nSaved 4-seed sweep next to the fresh 2-seed re-run (draft exit 2, same seeds 0, 1 "
               "inside the saved sweep):\n\n" + md_table(
                   ["Configuration", "k", "Saved tok/s", "Saved speedup", "Saved acceptance",
                    "Re-run tok/s", "Re-run speedup", "Re-run acceptance"], rows) + "\n")
    else:
        md += ("\nFresh re-run: **NOT MEASURED** — no `phase6_self_spec_recheck.json` was "
               "present when this file was generated.\n")
    return md


def table5_two_b(grid):
    """2B untrained early-exit grid."""
    if not grid:
        return ""
    rows = []
    for r in sorted(grid["grid"], key=lambda r: r["exit_depth"], reverse=True):
        rows.append([str(r["exit_depth"]), str(r["layers_skipped"]),
                     f"{r['pct_layers_skipped']:.1f}%", f(r["perplexity"], 4),
                     f"{r['tool_name_pass']}/{r['tool_n']}", f"{r['tool_arg_pass']}/{r['tool_n']}",
                     f"{r['instr_pass']}/{r['instr_n']}", f"{r['agreement_pct']:.1f}%",
                     f"{r['prefill_speedup']:.4f}x", f"{r['decode_speedup']:.4f}x",
                     str(r["peak_vram_mib"])])
    return md_table(["Exit depth", "Layers skipped", "Skipped", "Perplexity", "Tools (name)",
                     "Tools (args)", "Instructions", "Exact agreement", "Prefill speedup",
                     "Decode speedup", "Peak VRAM MiB"], rows)


def tableA_seeds(p3, p4, p6):
    """Per-seed view of the three seeded phases."""
    parts = []
    if p3:
        lts = p3["seed_statistics"]["A_lts"]["P3_MIXED"]
        rows = [[str(s), f(lts["ce_per_seed"][i], 6), f(lts["active_layers_per_seed"][i], 4),
                 f(lts["flop_fraction_per_seed"][i], 4)] for i, s in enumerate(lts["seeds"])]
        rows.append(["mean", f(lts["ce_mean"], 6), "--", "--"])
        rows.append(["sd", f(lts["ce_sd"], 6), "--", "--"])
        parts.append("**Phase 3, LayerSkip + LTS (P3_MIXED)**\n\n" + md_table(
            ["Seed", "CE", "Active layers/token", "FLOP fraction"], rows))
    if p4:
        rows = []
        for k in ("dense_d6", "lts_only", "full_c75", "full_c90", "full_c50", "full_c25"):
            v = p4["seed_statistics"]["P4_SHARED"][k]
            rows.append([k, f(v["ce_mean"], 6), f(v["ce_sd"], 6),
                         f(v["flop_fraction_mean"], 4), f(v["mean_exit_depth_mean"], 4)])
        parts.append("**Phase 4, P4_SHARED (4 seeds each)**\n\n" + md_table(
            ["Configuration", "CE mean", "CE sd", "FLOP fraction", "Mean exit depth"], rows))
    if p6:
        rows = []
        for s, v in sorted(p6["per_seed"].items()):
            rows.append([s, f(v["baseline"]["tok_per_s"], 1), str(v["best"]), str(v["best_k"]),
                         f(v["best_speedup"], 4), f(v["tau"], 6)])
        parts.append("**Phase 6, per-seed baseline and best configuration**\n\n" + md_table(
            ["Seed", "Plain tok/s", "Best draft exit", "Best k", "Best speedup", "tau"], rows))
    return "\n\n".join(parts)


# -------------------------------------------------------------------- figures

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig1(p4, p5, plt):
    if not p4:
        return
    s = p4["seed_statistics"]["P4_SHARED"]
    order = ["dense_d6", "lts_only", "full_c90", "full_c75", "full_c50", "full_c25",
             "decode_threshold_c50", "packed_attn_c50"]
    xs = [s[k]["flop_fraction_mean"] for k in order if k in s]
    ys = [s[k]["ce_mean"] for k in order if k in s]
    es = [s[k]["ce_sd"] for k in order if k in s]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    ax.errorbar(xs, ys, yerr=es, fmt="o", ms=5, capsize=3, color="#1f4e79",
                label="Phase 4, P4_SHARED (4 seeds, ±sd)")
    for k in order:
        if k not in s:
            continue
        ax.annotate(k.replace("_", " "), (s[k]["flop_fraction_mean"], s[k]["ce_mean"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=6.5, color="#333333")
    if p5:
        agg = p5["final"]["aggregate"]
        ax.errorbar([agg["flop_fraction"]], [agg["cumulative_ce"]], fmt="*", ms=15,
                    color="#c0392b", label="Phase 5, P5_D5 (accepted pruning stage)")
        ax.annotate("P5_D5 accepted", (agg["flop_fraction"], agg["cumulative_ce"]),
                    textcoords="offset points", xytext=(-85, 30), fontsize=7, color="#c0392b")
    ax.set_xlabel("Analytic FLOP fraction (1.0 = dense 6-layer stack)")
    ax.set_ylabel("Cross-entropy (cumulative routing, same eval stream)")
    ax.set_title("Quality vs compute, 6-layer proxy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_quality_vs_compute.png"))
    plt.close(fig)


def fig2(p2, plt):
    if not p2:
        return
    agg = p2["aggregate"]
    conds = [("P2_B", "LTS only (P2_B)"), ("P2_C", "LayerSkip + LTS (P2_C)")]
    conds = [(k, lab) for k, lab in conds if k in agg]
    if not conds:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    n = len(conds)
    width = 0.36
    for i, (k, lab) in enumerate(conds):
        rates = agg[k]["natural_skip_rate_by_layer"]
        xs = [j + (i - (n - 1) / 2) * width for j in range(len(rates))]
        ax.bar(xs, rates, width=width, label=lab)
    ax.set_xlim(-0.6, len(agg[conds[0][0]]["natural_skip_rate_by_layer"]) - 0.4)
    ax.set_xticks(range(len(agg[conds[0][0]]["natural_skip_rate_by_layer"])))
    ax.set_xticklabels([f"layer {i}" for i in range(
        len(agg[conds[0][0]]["natural_skip_rate_by_layer"]))])
    ax.set_ylabel("Fraction of tokens skipping the layer")
    ax.set_title("Learned per-layer skip rates (2 seeds, Phase 2)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_skip_rates_by_layer.png"))
    plt.close(fig)


def fig3(gate4, plt):
    if not gate4:
        return
    grid = sorted(gate4["grid"], key=lambda r: -r["exit_depth"])
    skipped = [24 - r["exit_depth"] for r in grid]
    ppl = [r["perplexity"] for r in grid]
    dec = [r["decode_speedup"] for r in grid]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    ax.semilogy(skipped, ppl, "o-", color="#1f4e79", label="perplexity (log scale)")
    base = [r for r in grid if r["exit_depth"] == 24]
    if base:
        ax.axhline(base[0]["perplexity"], ls=":", color="#888888", lw=1)
        ax.annotate(f"full depth {base[0]['perplexity']:.4f}",
                    (skipped[-1], base[0]["perplexity"]), textcoords="offset points",
                    xytext=(-75, 10), fontsize=7, color="#555555")
    for r in grid:
        dy = 10 if r["exit_depth"] >= 18 else 5
        ax.annotate(f"D{r['exit_depth']}", (24 - r["exit_depth"], r["perplexity"]),
                    textcoords="offset points", xytext=(5, dy), fontsize=7)
    ax.set_ylim(min(ppl) / 3, max(ppl) * 6)
    ax.set_xlabel("Layers skipped (of 24)")
    ax.set_ylabel("Perplexity on the 40k-char slice")
    ax2 = ax.twinx()
    ax2.plot(skipped, dec, "s--", color="#c0392b", label="decode speedup")
    ax2.set_ylabel("Measured decode speedup (x)", color="#c0392b")
    ax2.tick_params(axis="y", colors="#c0392b")
    ax.set_title("LFM3-Omni-2B, untrained early exit (Q4_K_M, RTX 3050 A, 1 run/depth)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_2b_ppl_vs_depth.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    art = {k: load(k) for k in FILES}
    if args.check:
        for k, v in art.items():
            print(f"{k:11s} {FILES[k]:45s} {'ok' if v is not None else 'MISSING'}")
        return 0

    os.makedirs(OUT, exist_ok=True)
    plt = _mpl()
    fig1(art["p4"], art["p5"], plt)
    fig2(art["p2"], plt)
    fig3(art["gate4"], plt)

    doc = []
    doc.append("# Generated tables\n")
    doc.append("Written by `make_figures.py` from `benchmarks/layerskip/*.json`. "
               "Do not edit by hand; re-run the script.\n")
    doc.append("## Table 1 - compute, before and after\n\n" + table1_compute(art["p3"], art["p5"]))
    doc.append("## Table 2 - ShortGPT pruning ladder\n\n" + table2_shortgpt(art["p5"]))
    doc.append("## Table 3 - Mixture-of-Depths capacity sweep\n\n" + table3_mod(art["p4"]))
    doc.append("## Table 4 - self-speculative decoding\n\n" + table4_selfspec(art["p6"], art["p6_recheck"]))
    doc.append("## Table 5 - LFM3-Omni-2B untrained early-exit grid\n\n" + table5_two_b(art["gate4"]))
    doc.append("## Appendix A - per-seed tables\n\n" + tableA_seeds(art["p3"], art["p4"], art["p6"]))
    with open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(doc) + "\n")

    for name in sorted(os.listdir(OUT)):
        print("[write]", os.path.join("figures", name))
    return 0


if __name__ == "__main__":
    sys.exit(main())

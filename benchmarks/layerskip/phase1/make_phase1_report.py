"""Merge the raw run JSONs into the Phase-1 deliverables and print the tables.

Reads phase1_<tag>_raw.json for each tag, merges into
    phase1_layerskip_foundation.json
    phase1_layerskip_foundation.csv
and prints markdown tables so the report's numbers are copied, never retyped.

    python benchmarks/layerskip/phase1/make_phase1_report.py --tags grid,e5
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)  # deliverables live beside the other phase artifacts


def load(tags):
    runs = []
    meta = {}
    for tag in tags:
        p = os.path.join(HERE, f"phase1_{tag}_raw.json")
        if not os.path.exists(p):
            print(f"[skip] {p} missing")
            continue
        d = json.load(open(p, encoding="utf-8"))
        meta[tag] = {
            "config": d["config"],
            "environment": d["environment"],
            "code_sha256_16": d["code_sha256_16"],
            "validation_checks": d["validation_checks"],
            "elapsed_s": d["elapsed_s"],
        }
        runs.extend(d["runs"])
    return runs, meta


def agg(runs):
    out = {}
    for r in runs:
        c = r["condition"]
        if c not in out:
            out[c] = {"label": r["label"], "mechanisms": r["mechanisms"], "runs": [],
                      "per_depth": {}, "latency": {}, "generation": {}}
        out[c]["runs"].append(r)
    for c, v in out.items():
        depths = [row["depth"] for row in v["runs"][0]["quality"]["per_depth"]]
        for d in depths:
            rows = [next(x for x in r["quality"]["per_depth"] if x["depth"] == d) for r in v["runs"]]
            e = {}
            for k in ("ce", "ppl", "top1_pct", "top5_pct", "agreement_with_full_pct",
                      "entropy_nats", "logit_margin_mean", "max_prob_mean", "mean_max_prob",
                      "ce_easy", "ce_hard", "top1_easy_pct", "top1_hard_pct",
                      "acc_when_conf_ge_0.9_pct", "frac_conf_ge_0.9_pct"):
                vals = [x.get(k) for x in rows if x.get(k) is not None]
                e[k] = round(statistics.fmean(vals), 6) if vals else None
                e[k + "_std"] = (round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0)
            v["per_depth"][str(d)] = e
        for d in depths:
            sel = [x for r in v["runs"] for x in r["latency"] if x["depth"] == d]
            if sel:
                v["latency"][str(d)] = {
                    "median_ms_per_forward": round(statistics.fmean(
                        [x["median_ms_per_forward"] for x in sel]), 4),
                    "measured_speedup_vs_full": round(statistics.fmean(
                        [x["measured_speedup_vs_full"] for x in sel]), 4),
                    "executed_layers": d,
                    "executed_fraction": round(d / 6, 4),
                }
        for d in depths:
            sel = [x for r in v["runs"] for x in r["generation"] if x["depth"] == d]
            if sel:
                v["generation"][str(d)] = {
                    "exact_continuation_match_pct": round(statistics.fmean(
                        [x["exact_continuation_match_pct"] for x in sel]), 4),
                    "token_level_match_with_full_pct": round(statistics.fmean(
                        [x["token_level_match_with_full_pct"] for x in sel]), 4),
                }
        v["train"] = {
            "final_loss_mean": round(statistics.fmean([r["train"]["final_loss"] for r in v["runs"]]), 6),
            "final_loss_std": round(statistics.pstdev([r["train"]["final_loss"] for r in v["runs"]]), 6)
            if len(v["runs"]) > 1 else 0.0,
            "tok_per_s_mean": round(statistics.fmean([r["train"]["tok_per_s"] for r in v["runs"]]), 2),
            "wall_s_mean": round(statistics.fmean([r["train"]["wall_s"] for r in v["runs"]]), 2),
            "tokens_per_run": v["runs"][0]["train"]["tokens"],
            "steps": v["runs"][0]["train"]["steps"],
            "peak_rss_mib": v["runs"][0]["train"]["peak_rss_mib"],
        }
        v["mean_first_divergence_depth"] = round(statistics.fmean(
            [r["quality"]["mean_first_divergence_depth"] for r in v["runs"]]), 4)
        v["first_divergence_hist_pct"] = v["runs"][0]["quality"]["first_divergence_depth_hist_pct"]
        v["seeds"] = [r["seed"] for r in v["runs"]]
        v["checkpoints"] = [r["checkpoint"] for r in v["runs"]]
    return out


def flags(A):
    f = {}
    e0 = A.get("E0")
    for c, v in A.items():
        d2, d6 = v["per_depth"]["2"], v["per_depth"]["6"]
        fs = []
        if d2["agreement_with_full_pct"] >= 90 and abs(d2["ce"] - d6["ce"]) <= 0.1:
            # Equivalence at full quality is the goal; equivalence with a ruined final
            # layer is the failure. Tell them apart instead of calling both "collapse".
            if e0 is None or d6["ce"] <= e0["per_depth"]["6"]["ce"] * 1.05:
                fs.append("exit_equivalence_at_full_quality")
            else:
                fs.append("early_exit_collapse_with_degraded_final_layer")
        if d2["agreement_with_full_pct"] > 99:
            fs.append("identical_predictions_across_exits")
        if e0 and c != "E0" and d6["ce"] > e0["per_depth"]["6"]["ce"] * 1.03:
            fs.append("final_layer_degradation")
        if d6.get("acc_when_conf_ge_0.9_pct") is not None and \
                d6["acc_when_conf_ge_0.9_pct"] < 85 and (d6["frac_conf_ge_0.9_pct"] or 0) > 5:
            fs.append("overconfident_at_high_confidence")
        if d6.get("top1_easy_pct") is not None and d6.get("top1_hard_pct") is not None and \
                d6["top1_easy_pct"] > 0 and d6["top1_hard_pct"] / d6["top1_easy_pct"] < 0.25:
            fs.append("shallow_layers_overspecialised_on_easy_tokens")
        f[c] = fs
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="grid,e5")
    args = ap.parse_args()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    runs, meta = load(tags)
    A = agg(runs)
    F = flags(A)

    deltas = {}
    e0 = A.get("E0")
    for c, v in A.items():
        if c == "E0" or e0 is None:
            continue
        deltas[c] = {
            "vs_E0": {
                str(d): {
                    "ce_delta": round(v["per_depth"][str(d)]["ce"] - e0["per_depth"][str(d)]["ce"], 6),
                    "ce_ratio": round(v["per_depth"][str(d)]["ce"] / e0["per_depth"][str(d)]["ce"], 4),
                    "top1_delta_pp": round(v["per_depth"][str(d)]["top1_pct"]
                                           - e0["per_depth"][str(d)]["top1_pct"], 4),
                    "agreement_delta_pp": round(
                        v["per_depth"][str(d)]["agreement_with_full_pct"]
                        - e0["per_depth"][str(d)]["agreement_with_full_pct"], 4),
                } for d in (2, 4, 6)
            },
            "final_ce_regression_pct_vs_E0": round(
                100.0 * (v["per_depth"]["6"]["ce"] / e0["per_depth"]["6"]["ce"] - 1.0), 4),
        }

    doc = {
        "artifact": "phase1_layerskip_foundation",
        "label": "algorithm validated — proxy",
        "date": "2026-11-23",
        "status": "complete_proxy_only",
        "scope": {
            "validated": "the LayerSkip training algorithm (eq. 1-7) and its ablations, on an L=6 proxy",
            "not_validated": "any quality claim about LFM3-Omni-2B; there is no trainable checkpoint for it",
            "target_side": "the untrained early-exit grid already measured in Gates 2/4 and Phase 2 is carried as E0's target baseline; it is unchanged by this phase",
        },
        "config": meta.get(tags[0], {}).get("config"),
        "environment": meta.get(tags[0], {}).get("environment"),
        "code_sha256_16": meta.get(tags[0], {}).get("code_sha256_16"),
        "validation_checks": meta.get(tags[0], {}).get("validation_checks"),
        "conditions": A,
        "deltas": deltas,
        "failure_flags": F,
        "runs_raw": runs,
        "tag_meta": meta,
    }
    out_json = os.path.join(OUT, "phase1_layerskip_foundation.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)

    # ---- flat CSV, one row per (condition, seed, depth)
    out_csv = os.path.join(OUT, "phase1_layerskip_foundation.csv")
    cols = ["condition", "label", "seed", "depth", "ce", "ppl", "top1_pct", "top5_pct",
            "agreement_with_full_pct", "entropy_nats", "logit_margin_mean",
            "ce_easy", "ce_hard", "top1_easy_pct", "top1_hard_pct",
            "acc_when_conf_ge_0.9_pct", "frac_conf_ge_0.9_pct",
            "median_ms_per_forward", "measured_speedup_vs_full", "executed_layers",
            "exact_continuation_match_pct", "final_loss", "train_tok_per_s",
            "train_wall_s", "train_tokens", "peak_rss_mib"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in runs:
            lat = {x["depth"]: x for x in r["latency"]}
            gen = {x["depth"]: x for x in r["generation"]}
            for row in r["quality"]["per_depth"]:
                d = row["depth"]
                w.writerow([r["condition"], r["label"], r["seed"], d, row["ce"], row["ppl"],
                            row["top1_pct"], row["top5_pct"], row["agreement_with_full_pct"],
                            row["entropy_nats"], row["logit_margin_mean"], row["ce_easy"],
                            row["ce_hard"], row["top1_easy_pct"], row["top1_hard_pct"],
                            row["acc_when_conf_ge_0.9_pct"], row["frac_conf_ge_0.9_pct"],
                            lat[d]["median_ms_per_forward"], lat[d]["measured_speedup_vs_full"],
                            lat[d]["executed_layers"], gen[d]["exact_continuation_match_pct"],
                            r["train"]["final_loss"], r["train"]["tok_per_s"],
                            r["train"]["wall_s"], r["train"]["tokens"],
                            r["train"]["peak_rss_mib"]])

    # ---- tables printed for the report
    print("\n### per-depth quality (mean over seeds)\n")
    print("| cond | d | CE | PPL | top-1 % | top-5 % | agree % | entropy | margin | easy CE | hard CE |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in sorted(A):
        for d in ("2", "4", "6"):
            e = A[c]["per_depth"][d]
            print(f"| {c} | {d} | {e['ce']:.4f} | {e['ppl']:.3f} | {e['top1_pct']:.2f} | "
                  f"{e['top5_pct']:.2f} | {e['agreement_with_full_pct']:.2f} | "
                  f"{e['entropy_nats']:.4f} | {e['logit_margin_mean']:.4f} | "
                  f"{e['ce_easy']:.4f} | {e['ce_hard']:.4f} |")

    print("\n### final depth and generation\n")
    print("| cond | d6 CE | d6 top-1 % | d2 CE | d2 agree % | first-div | gen d2 % | gen d4 % | gen d6 % |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in sorted(A):
        v = A[c]
        print(f"| {c} | {v['per_depth']['6']['ce']:.4f} | {v['per_depth']['6']['top1_pct']:.2f} | "
              f"{v['per_depth']['2']['ce']:.4f} | {v['per_depth']['2']['agreement_with_full_pct']:.2f} | "
              f"{v['mean_first_divergence_depth']:.3f} | "
              f"{v['generation'].get('2', {}).get('exact_continuation_match_pct', float('nan')):.2f} | "
              f"{v['generation'].get('4', {}).get('exact_continuation_match_pct', float('nan')):.2f} | "
              f"{v['generation'].get('6', {}).get('exact_continuation_match_pct', float('nan')):.2f} |")

    print("\n### training and inference cost\n")
    print("| cond | steps | tokens | s/run | tok/s | peak RSS MiB | ms d2 | ms d4 | ms d6 | speedup d2 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c in sorted(A):
        t = A[c]["train"]
        l = A[c]["latency"]
        print(f"| {c} | {t['steps']} | {t['tokens_per_run']} | {t['wall_s_mean']:.1f} | {t['tok_per_s_mean']:.1f} | "
              f"{t['peak_rss_mib']} | {l['2']['median_ms_per_forward']:.2f} | "
              f"{l['4']['median_ms_per_forward']:.2f} | {l['6']['median_ms_per_forward']:.2f} | "
              f"{l['2']['measured_speedup_vs_full']:.3f} |")

    print("\n### deltas vs E0\n")
    for c, d in deltas.items():
        print(c, json.dumps(d))
    print("\n### failure flags\n")
    for c, f in F.items():
        print(c, f)
    print(f"\n[write] {out_json}\n[write] {out_csv}")


if __name__ == "__main__":
    main()

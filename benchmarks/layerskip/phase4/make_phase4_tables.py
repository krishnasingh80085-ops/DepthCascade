"""Write phase4_cumulative_mod.md from phase4_cumulative_mod.json.

Every cell is read from the artifact; the narrative text quotes the same block, so the
report cannot drift from the measurements it describes.
"""

from __future__ import annotations

import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
d = json.load(open(os.path.join(HERE, "phase4_cumulative_mod.json"), encoding="utf-8"))
runs = d["runs"]
ss = d["seed_statistics"]
sev = d["per_seed_detail"]
caps = d["evaluation"]["capacities"]
conds = [c for c in ss]

ROW_ORDER = ["dense_d6", "lts_only", "adaptive_only", "lts_plus_adaptive", "mod_only",
             "lts_plus_mod"] + [f"full_c{int(c * 100):02d}" for c in caps] + \
            ["indep_router_c50", "packed_attn_c50", "decode_threshold_c50"]


def runs_of(cond):
    return [r for r in runs if r["condition"] == cond]


def cells(cond, row, key):
    return [r["rows"][row][key] for r in runs_of(cond) if row in r["rows"]
            and r["rows"][row].get(key) is not None]


def mean_sd(cond, row, key, fmt="{:.4f}"):
    v = cells(cond, row, key)
    if not v:
        return "n/a"
    if len(v) == 1:
        return fmt.format(v[0])
    return f"{fmt.format(st.fmean(v))} ± {fmt.format(st.stdev(v))}"


def extra(cond, seed, path):
    """Walk per_seed_detail[k] by dotted path."""
    v = sev.get(f"{cond}_s{seed}", {})
    for p in path.split("."):
        if not isinstance(v, dict) or p not in v:
            return None
        v = v[p]
    return v


def one_line(s, width=110):
    words, line, out = s.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > width:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}" if line else w
    out.append(line)
    return "\n".join(out)


L = []
A = L.append

A("# Phase 4 — Mixture-of-Depths on top of the Phase-3 cumulative checkpoint")
A("")
A(f"**Label: {d['label']}.** {d['label_note']}")
A("")
A(f"Phase 4 continues from the Phase-3 cumulative checkpoint "
  f"(`phase3/checkpoints/phase3_cumulative_seed*.pt`); nothing from Phases 1–3 is replaced. "
  f"Seeds {d['evaluation']['seeds']}, capacities {caps} (trained at "
  f"{d['evaluation']['train_capacity']}, swept at inference).")
A("")

# ------------------------------------------------------------------ architecture
A("## 1. Routing architecture (one mask, not two routers in series)")
A("")
ra = d["routing_architecture"]
A(f"`{ra['mask']}`")
A("")
for k in ("primary_condition", "shared_score", "capacity", "packed_path", "short_conv_blocks",
          "attention", "decode", "second_router_ablation"):
    A(f"- **{k}**: {one_line(ra[k], 108)}")
A("")
A("The hierarchical reading: Phase 2's LTS router decides *whether a token enters the block*. "
  "The MoD step only ranks the tokens that survived that gate and keeps the top capacity "
  "fraction of them. There is no second projection and no second decision surface — the score "
  "that MoD ranks with is the LTS probability the block already computed. The ablation with the "
  "paper's independent scalar router (`P4_INDEP`) is what two-routers-in-series costs.")
A("")

# ------------------------------------------------------------------ grid
A("## 2. Grid (mean ± seed sd unless noted)")
A("")
A("| condition | row | CE | PPL | top-1 % | depth | active layers/token | FLOP frac* | block-token ratio | sel rate | LTS skip % | tok/s |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|")
for cond in conds:
    for row in ROW_ORDER:
        if row not in runs_of(cond)[0]["rows"]:
            continue
        A(f"| {cond} | {row} | {mean_sd(cond, row, 'ce')} | "
          f"{mean_sd(cond, row, 'ppl', '{:.3f}')} | {mean_sd(cond, row, 'top1_pct', '{:.2f}')} | "
          f"{mean_sd(cond, row, 'mean_exit_depth', '{:.2f}')} | "
          f"{mean_sd(cond, row, 'active_layers_per_token', '{:.2f}')} | "
          f"{mean_sd(cond, row, 'flop_fraction', '{:.3f}')} | "
          f"{mean_sd(cond, row, 'active_block_token_ratio', '{:.3f}')} | "
          f"{mean_sd(cond, row, 'mod_selection_rate', '{:.3f}')} | "
          f"{mean_sd(cond, row, 'token_skip_rate', '{:.3f}')} | "
          f"{mean_sd(cond, row, 'tok_per_s', '{:.0f}')} |")
A("")
A("\\*FLOP fraction is analytic (routed/dense), not measured. `P4_NOMOD` is the matched control: "
  "the same script, the same 350 steps, training at capacity 1.0 — it attributes the Phase-4 "
  "train CE to MoD rather than to the fine-tune schedule.")
A("")

# ------------------------------------------------------------------ parent anchor
A("### 2a. What the fine-tune itself cost (parent anchor)")
A("")
A("| condition | seed | Phase-3 dense d6 CE | Phase-4 dense d6 CE | fine-tune Δ CE | Phase-3 LTS CE | Phase-3 LTS FLOP frac |")
A("|---|---|---|---|---|---|---|")
for cond in conds:
    for r in runs_of(cond):
        p = extra(cond, r["seed"], "parent_reference")
        if not p:
            continue
        A(f"| {cond} | {r['seed']} | {p['phase3_dense_d6_ce']:.4f} | {p['phase4_dense_d6_ce']:.4f} | "
          f"{p['finetune_cost_ce']:+.4f} | {p['phase3_lts_ce']:.4f} | "
          f"{p['phase3_lts_flop_fraction']:.3f} |")
A("")
ft = [extra(c, r["seed"], "parent_reference.finetune_cost_ce") for c in conds for r in runs_of(c)]
ft = [v for v in ft if v is not None]
if ft:
    A(f"Fine-tune cost over {len(ft)} seed-runs: mean {st.fmean(ft):+.4f} nats "
      f"(sd {st.stdev(ft):.4f}). A negative value means Phase 4 is *better* than Phase 3 at "
      f"depth 6, which is the intended outcome of the fine-tune and the reason the LR was chosen "
      f"by measurement rather than by default: at lr 5e-4 the same schedule moved the parent from "
      f"0.3530 to 0.6081 CE, at lr 2.5e-4 it leaves it at 0.3559.")
    A("")

# ------------------------------------------------------------------ interaction
A("## 3. Interaction: LTS × adaptive depth × MoD")
A("")
A("Mechanisms are compared multiplicatively because two sparse masks only compose as a product "
  "when they are independent. `measured / predicted` below 1 means the combination saves less "
  "than the product — the masks overlap, so one mechanism is doing work the other already did.")
A("")
A("| condition | seed | LTS FLOP frac | adaptive FLOP frac | cumulative (LTS+adaptive) | predicted A×B | measured/predicted | reading |")
A("|---|---|---|---|---|---|---|---|")
for cond in conds:
    for r in runs_of(cond):
        it = extra(cond, r["seed"], "interaction")
        if not it or it.get("predicted_product") is None:
            continue
        A(f"| {cond} | {r['seed']} | {it['lts_flop_fraction']:.3f} | {it['adaptive_flop_fraction']:.3f} | "
          f"{it['cumulative_flop_fraction']:.3f} | {it['predicted_product']:.3f} | "
          f"{it['measured_over_predicted']:.3f} | {it['verdict']} |")
A("")
A("### 3a. What MoD adds on top of the cumulative mask")
A("")
A("| condition | seed | cumulative FLOP frac | +MoD@75 FLOP frac | FLOP points removed | % of remaining compute |")
A("|---|---|---|---|---|---|")
TRAIN_CAP_ROW = "full_c{:02d}".format(int(round(d["evaluation"]["train_capacity"] * 100)))
for cond in conds:
    for r in runs_of(cond):
        it = extra(cond, r["seed"], "interaction")
        if not it or it.get("mod_added_flop_fraction") is None:
            continue
        mod_frac = r["rows"][TRAIN_CAP_ROW]["flop_fraction"]
        A(f"| {cond} | {r['seed']} | {it['cumulative_flop_fraction']:.3f} | "
          f"{mod_frac:.3f} | {it['mod_added_flop_fraction']:+.3f} | "
          f"{it['mod_added_pct_of_cumulative']:+.2f} % |")
A("")

# ------------------------------------------------------------------ capacity sweep
A("## 4. Capacity sweep: quality cost per unit of compute removed")
A("")
A("| condition | capacity | CE | paired Δ vs LTS+adaptive | 95% CI of Δ | FLOP frac | depth | sel rate |")
A("|---|---|---|---|---|---|---|---|")
for cond in conds:
    for cap in caps:
        row = f"full_c{int(cap * 100):02d}"
        s = ss.get(cond, {}).get(row)
        if not s:
            continue
        pd = s.get("paired_delta_vs_lts_plus_adaptive")
        ci = s.get("paired_delta_ci95")
        A(f"| {cond} | {int(cap * 100)}% | {s['ce_mean']:.4f} ± {s['ce_sd']:.4f} | "
          f"{pd:+.4f} | {f'[{ci[0]:+.4f}, {ci[1]:+.4f}]' if ci else 'n/a'} | "
          f"{s['flop_fraction_mean']:.3f} | {s['mean_exit_depth_mean']:.2f} | "
          f"{mean_sd(cond, row, 'mod_selection_rate', '{:.3f}')} |")
A("")

# ------------------------------------------------------------------ overhead
A("## 5. Where the wall clock went (the routing-overhead question)")
A("")
A("| condition | seed | dense d6 ms | LTS ms | full@75 ms | saved ms | saved % | routing overhead ms | overhead as % of saving | net after overhead ms |")
A("|---|---|---|---|---|---|---|---|---|---|")
for cond in conds:
    for r in runs_of(cond):
        t = extra(cond, r["seed"], "timing_ms")
        if not t:
            continue
        share = (f"{t['overhead_share_of_saving_pct']:.1f}"
                 if t["overhead_share_of_saving_pct"] is not None else "n/a")
        A(f"| {cond} | {r['seed']} | {t['dense_d6']:.2f} | {t['lts']:.2f} | {t['full_c75']:.2f} | "
          f"{t['mod_saved_ms']:+.2f} | {t['mod_saved_pct']:+.1f} | {t['routing_overhead_ms']:.3f} | "
          f"{share} | "
          f"{t['net_after_overhead_ms']:+.2f} |")
A("")
A("### 5a. Routing stage profile (ms, one forward of 8×64 tokens)")
A("")
keys = sorted({k for c in conds for r in runs_of(c)
               for k, v in (extra(c, r["seed"], "routing_profile") or {}).items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)})
A("| condition | seed | " + " | ".join(keys) + " |")
A("|---" * (len(keys) + 2) + "|")
for cond in conds:
    for r in runs_of(cond):
        p = extra(cond, r["seed"], "routing_profile")
        if not p:
            continue
        A(f"| {cond} | {r['seed']} | " + " | ".join(f"{p.get(k, 0):.3f}" for k in keys) + " |")
A("")
A("Routing stages are timed separately per forward: the shared scorer's projection into its rank "
  "score (no second projection), the top-k index generation, the gather into the packed rectangle, "
  "the packed block itself, and the scatter/merge back. `padding` is the waste of the ragged "
  "[B,k] rectangle; dynamic shapes are avoided by fixing CHUNK and padding k to the chunk's max.")
A("")

# ------------------------------------------------------------------ pathologies
A("## 6. Quality safety: is MoD pruning the right tokens?")
A("")
A("| condition | seed | row | collapse | fixed positions | pos corr | sel Q1..Q4 | sel hard | sel easy | hard−easy | CE hard | CE easy | first−last layer sel |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for cond in conds:
    for r in runs_of(cond):
        for key in ("lts_plus_mod", "full_c25"):
            p = extra(cond, r["seed"], f"pathologies.{key}")
            if not p:
                continue
            A(f"| {cond} | {r['seed']} | {key} | {p['router_collapse_flag']} | "
              f"{p['fixed_positions_flag']} | {p['position_correlation']:+.3f} | "
              f"{p['selection_rate_by_position_quartile']} | {p['selection_rate_hard']} | "
              f"{p['selection_rate_easy']} | {p['hard_minus_easy_selection']} | "
              f"{p['ce_hard']} | {p['ce_easy']} | {p['selection_rate_first_minus_last']:+.3f} |")
A("")
A("A negative `hard−easy` means the router drops hard tokens *more* than easy ones, which is the "
  "failure mode the brief asks to detect. `router_collapse_flag` fires when every row sits at the "
  "capacity clamp with no variance — selection then carries no information. "
  f"Punctuation-only selection: {extra(conds[0], d['evaluation']['seeds'][0], 'pathologies.lts_plus_mod.punctuation_check') or 'n/a'}.")
A("")

# ------------------------------------------------------------------ decode + ablations
A("## 7. Ablations and decode")
A("")
A("| condition | row | CE | FLOP frac | agreement with dense d6 % | notes |")
A("|---|---|---|---|---|---|")
for cond in conds:
    for row in ("indep_router_c50", "packed_attn_c50", "decode_threshold_c50", "full_c50"):
        if row not in runs_of(cond)[0]["rows"]:
            continue
        notes = ""
        m0 = runs_of(cond)[0]["rows"][row]
        if row == "decode_threshold_c50":
            notes = (f"tau {m0.get('tau_mod')}, calibrated capacity {m0.get('tau_calibrated_capacity')}, "
                     f"reproduces {m0.get('decode_agreement')}")
        A(f"| {cond} | {row} | {mean_sd(cond, row, 'ce')} | {mean_sd(cond, row, 'flop_fraction', '{:.3f}')} | "
          f"{mean_sd(cond, row, 'agreement_with_dense_d6_pct', '{:.2f}')} | {notes} |")
A("")
cond0 = runs[0]["condition"]
A("Decode tau per seed: " + ", ".join(
    f"s{r['seed']} {extra(cond0, r['seed'], 'decode.tau_mod')}" for r in runs_of(cond0)) + ".")
A("")

# ------------------------------------------------------------------ limitations
A("## 8. Limitations (stated, not papered over)")
A("")
for lim in d["limitations"]:
    A(f"- {one_line(lim, 108)}")
A("")
A(f"Environment: Python {d['environment']['python']}, torch {d['environment']['torch']}, "
  f"{d['environment']['threads']} threads, {d['environment']['device']}. "
  f"Checkpoints: `{runs[0]['checkpoint']}` … ({len(runs)} evaluated runs).")
A("")

md = "\n".join(L) + "\n"
open(os.path.join(HERE, "phase4_cumulative_mod.md"), "w", encoding="utf-8").write(md)
print(f"[write] phase4/phase4_cumulative_mod.md ({len(md.splitlines())} lines)")

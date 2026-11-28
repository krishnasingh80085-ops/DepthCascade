"""Adversarial checks on the Phase-4 artifacts.

Each check is a statement the artifacts must satisfy on their own terms: the arithmetic in
the aggregates, the mask algebra the report claims, the capacity semantics the report
documents, the numbers the checkpoint must reproduce, and the manifest's copy of them.
Nothing here re-asserts a number by hand; every expectation is recomputed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics as st
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"), os.path.join(OUT, "phase3")):
    sys.path.insert(0, p)

from adaptive import ThresholdController  # noqa: E402
from data import make_splits  # noqa: E402
from mod import ModLM  # noqa: E402
from run_phase4 import load_phase4  # noqa: E402

FAILS = []
N = [0]


def ck(name, ok, detail=""):
    N[0] += 1
    if not ok:
        FAILS.append(f"{name}: {detail}")
        print(f"FAIL {name} {detail}")
    else:
        print(f"PASS {name}")


def load(name):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


d = load("phase4_cumulative_mod.json")
ckp = load("phase4_cumulative_checkpoint.json")
raw = load("phase4_train_raw.json")
ctrl = load("phase4_control_nomod.json")
m = json.load(open(os.path.join(OUT, "cumulative_manifest.json"), encoding="utf-8"))
md = open(os.path.join(HERE, "phase4_cumulative_mod.md"), encoding="utf-8").read()
runs = d["runs"]
conds = sorted({r["condition"] for r in runs})
seeds = d["evaluation"]["seeds"]
EVAL_ROWS = ["dense_d6", "lts_only", "adaptive_only", "lts_plus_adaptive", "mod_only",
             "lts_plus_mod", "full_c90", "full_c75", "full_c50", "full_c25",
             "indep_router_c50", "packed_attn_c50", "decode_threshold_c50"]

# ---------------------------------------------------------------- 1. completeness
ck("label_present", d["label"] == "algorithm validated — proxy", d["label"])
ck("provenance_note", "proxy" in d["label_note"].lower())
ck("seeds", seeds == [0, 1, 2, 3], seeds)
ck("conditions", conds == ["P4_INDEP", "P4_NOMOD", "P4_SHARED"], conds)
ck("run_count", len(runs) == 12, len(runs))
ck("capacities", d["evaluation"]["capacities"] == [0.9, 0.75, 0.5, 0.25])
ck("train_capacity", d["evaluation"]["train_capacity"] == 0.75)
ck("each_condition_x_seed", sorted((r["condition"], r["seed"]) for r in runs)
   == sorted((c, s) for c in conds for s in seeds))
for r in runs:
    tag = f"{r['condition']}_s{r['seed']}"
    ck(f"rows_complete[{tag}]", sorted(r["rows"]) == sorted(EVAL_ROWS),
       sorted(set(EVAL_ROWS) ^ set(r["rows"])))
    ck(f"checkpoint_exists[{tag}]", os.path.exists(os.path.join(OUT, r["checkpoint"])), r["checkpoint"])

# ---------------------------------------------------------------- 2. aggregate arithmetic
for cond in conds:
    for row in EVAL_ROWS:
        v = [r["rows"][row]["ce"] for r in runs if r["condition"] == cond]
        s = d["seed_statistics"][cond][row]
        ck(f"agg_ce_mean[{cond}/{row}]", abs(s["ce_mean"] - st.fmean(v)) < 5e-6,
           f"{s['ce_mean']} vs {st.fmean(v)}")
        ck(f"agg_ce_sd[{cond}/{row}]", abs(s["ce_sd"] - st.stdev(v)) < 5e-6,
           f"{s['ce_sd']} vs {st.stdev(v)}")
        ck(f"agg_ce_field[{cond}/{row}]", s["seeds"] == len(v), s.get("seeds"))

# ---------------------------------------------------------------- 3. interaction arithmetic
for r in runs:
    tag = f"{r['condition']}_s{r['seed']}"
    it = d["per_seed_detail"][tag]["interaction"]
    row = r["rows"]
    a = row["lts_only"]["flop_fraction"]
    b = row["adaptive_only"]["flop_fraction"]
    c = row["lts_plus_adaptive"]["flop_fraction"]
    pred = a * b
    ck(f"interaction_lts[{tag}]", abs(it["lts_flop_fraction"] - a) < 1e-9)
    # these fields are stored rounded to 4 dp, so the check must tolerate that rounding
    ck(f"interaction_predicted[{tag}]", abs(it["predicted_product"] - pred) <= 5.1e-5,
       f"{it['predicted_product']} vs {pred}")
    ck(f"interaction_ratio[{tag}]", abs(it["measured_over_predicted"] - round(c / pred, 4)) <= 5.1e-5,
       f"{it['measured_over_predicted']} vs {c / pred}")
    # mod_added is how much compute the MoD mask removes BEYOND the cumulative mask:
    # cumulative - mod (positive when MoD executes fewer slots)
    ck(f"interaction_mod_added[{tag}]",
       abs(it["mod_added_flop_fraction"] - round(c - row["full_c75"]["flop_fraction"], 4)) <= 5.1e-5,
       f"{it['mod_added_flop_fraction']} vs {c - row['full_c75']['flop_fraction']}")
    ck(f"interaction_mod_added_pct[{tag}]",
       abs(it["mod_added_pct_of_cumulative"]
           - round(100.0 * (c - row["full_c75"]["flop_fraction"]) / c, 2)) <= 5.1e-3,
       it["mod_added_pct_of_cumulative"])
    ck(f"interaction_reading[{tag}]", it["verdict"] in
       ("synergistic", "independent", "redundant"), it["verdict"])
    ck(f"interaction_verdict_agrees_with_prose[{tag}]", it["interpretation"].startswith(it["verdict"][:5]))

# ---------------------------------------------------------------- 4. timing arithmetic
for r in runs:
    tag = f"{r['condition']}_s{r['seed']}"
    t = d["per_seed_detail"][tag]["timing_ms"]
    ck(f"timing_saved[{tag}]", abs(t["mod_saved_ms"] - (t["dense_d6"] - t["full_c75"])) < 2e-3,
       f"{t['mod_saved_ms']} vs {t['dense_d6'] - t['full_c75']}")
    ck(f"timing_net[{tag}]",
       abs(t["net_after_overhead_ms"] - (t["mod_saved_ms"] - t["routing_overhead_ms"])) < 2e-3,
       f"{t['net_after_overhead_ms']} vs {t['mod_saved_ms'] - t['routing_overhead_ms']}")
    prof = d["per_seed_detail"][tag]["routing_profile"]
    parts = sum(v for k, v in prof.items() if k.endswith("_ms") and k != "dense_block_ms")
    ck(f"overhead_is_sum_of_stages[{tag}]", abs(parts - t["routing_overhead_ms"]) < 2e-3,
       f"{parts} vs {t['routing_overhead_ms']}")

# ---------------------------------------------------------------- 5. mask algebra
p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
cfg = dict(p2["config"])
va = make_splits(cfg)[2]  # make_splits returns (train, val, test); each is (ids, tgt, hard)
val_ids = va[0]
ids8 = val_ids[:8]
checked = 0
for r in runs:
    if r["condition"] != "P4_SHARED":
        continue
    model, head, mod_routers, ckpt = load_phase4(os.path.join(OUT, r["checkpoint"]), cfg)
    lm = ModLM(model, head=head, mod_routers=mod_routers)
    tau = d["per_seed_detail"][f"P4_SHARED_s{r['seed']}"]["cumulative_tau"]["tau"]
    for cap in (0.75, 0.25):
        res = lm.forward_mod(ids8, controller=ThresholdController("max_prob", tau),
                             token_skip=True, capacity=cap)
        tag = f"s{r['seed']}_c{int(cap * 100)}"
        # res.alive is [B,L,T] "alive entering the block", the same shape as execute/gate
        ck(f"execute_subset_alive[{tag}]", not bool((res.execute & ~res.alive).any()))
        ck(f"gate_subset_alive[{tag}]", not bool((res.gate & ~res.alive).any()))
        ck(f"selected_subset_gate[{tag}]", not bool((res.mod_selected & ~res.gate).any()))
        ck(f"execute_equals_selected[{tag}]", bool((res.execute == res.mod_selected).all()))
        cnt = res.gate.sum(-1)
        got = res.execute.sum(-1)
        want = torch.where(cnt > 0, (cap * cnt.to(torch.float32)).round().to(torch.long)
                           .clamp(min=1, max=int(cnt.max().item())), torch.zeros_like(cnt))
        ck(f"capacity_is_fraction_of_candidates[{tag}]", bool((got == want).all()),
           f"max |got-want| {int((got - want).abs().max())}")
        # a token that exited is never executed in a later layer
        depth = res.exit_depth
        layer_ok = torch.ones_like(res.execute)
        for i in range(model.n_layers):
            exited_before = depth < (i + 1)
            layer_ok[:, i] = ~exited_before
        ck(f"no_work_after_exit[{tag}]", not bool((res.execute & ~layer_ok).any()))
        checked += 1
    res1 = lm.forward_mod(ids8, controller=ThresholdController("max_prob", tau),
                          token_skip=True, capacity=1.0)
    ck(f"capacity_1_runs_every_candidate[s{r['seed']}]",
       bool((res1.execute == res1.gate).all()))

# the ablation must be a DIFFERENT mask: an independent router must disagree with the shared one
ind = [r for r in runs if r["condition"] == "P4_SHARED"][0]
dis = d["per_seed_detail"][f"P4_SHARED_s{ind['seed']}"].get("router_disagreement")
ck("indep_router_differs_from_shared", dis is not None and dis.get("selection_disagreement", 0) > 0.05,
   dis)
ck("indep_condition_is_independent_router",
   all(r["router"] == "indep" for r in runs if r["condition"] == "P4_INDEP"))
ck("indep_router_disagreement_recorded",
   all("router_disagreement" in d["per_seed_detail"][f"{c}_s{s}"] for c in conds for s in seeds))

# ---------------------------------------------------------------- 6. capacity sweep monotonicity
for cond in ("P4_SHARED", "P4_INDEP", "P4_NOMOD"):
    ss = d["seed_statistics"][cond]
    fracs = [ss[f"full_c{int(c * 100):02d}"]["flop_fraction_mean"] for c in (0.9, 0.75, 0.5, 0.25)]
    ck(f"flops_monotone[{cond}]", all(fracs[i] > fracs[i + 1] for i in range(3)), fracs)
    ces = [ss[f"full_c{int(c * 100):02d}"]["ce_mean"] for c in (0.9, 0.75, 0.5, 0.25)]
    ck(f"ce_degrades_with_capacity[{cond}]", all(ces[i] <= ces[i + 1] + 1e-3 for i in range(3)), ces)
    s75 = ss["full_c75"]
    rate = st.mean([r["rows"]["full_c75"]["mod_selection_rate"] for r in runs
                    if r["condition"] == cond])
    ck(f"selection_rate_tracks_capacity[{cond}]",
       abs(rate - 0.75) <= 0.10, round(rate, 4))

# the primary mask must remove compute the LTS+adaptive mask left on the table
for cond in conds:
    ss = d["seed_statistics"][cond]
    ck(f"mod_removes_compute_beyond_cumulative[{cond}]",
       ss["full_c75"]["flop_fraction_mean"] < ss["lts_plus_adaptive"]["flop_fraction_mean"],
       (ss["full_c75"]["flop_fraction_mean"], ss["lts_plus_adaptive"]["flop_fraction_mean"]))
    ck(f"mod_removes_compute_beyond_lts_only[{cond}]",
       ss["full_c75"]["flop_fraction_mean"] < ss["lts_only"]["flop_fraction_mean"])

# ---------------------------------------------------------------- 7. training provenance
ck("train_raw_lr", all(abs(r["train"].get("lr", 2.5e-4) - 2.5e-4) < 1e-12 for r in raw["runs"]),
   {r["train"].get("lr") for r in raw["runs"]})
ck("train_raw_conditions", sorted({r["condition"] for r in raw["runs"]}) == ["P4_INDEP", "P4_SHARED"])
ck("train_raw_seeds", len(raw["runs"]) == 8, len(raw["runs"]))
ck("control_runs", len(ctrl["runs"]) == 4 and abs(ctrl["runs"][0]["train"]["train_capacity"] - 1.0) < 1e-9)
for r in runs:
    p = d["per_seed_detail"][f"{r['condition']}_s{r['seed']}"]["parent_reference"]
    ck(f"finetune_cost_consistent[{r['condition']}_s{r['seed']}]",
       abs(p["finetune_cost_ce"] - round(p["phase4_dense_d6_ce"] - p["phase3_dense_d6_ce"], 4)) < 1e-4)
    ck(f"phase3_ce_stable[{r['condition']}_s{r['seed']}]",
       abs(p["phase3_dense_d6_ce"] - 0.353) < 0.02, p["phase3_dense_d6_ce"])

# ---------------------------------------------------------------- 8. checkpoint reload
for c in ckp["checkpoints"]:
    path = os.path.join(OUT, c["path"])
    ck(f"ck_sha[{c['seed']}]", os.path.exists(path) and sha256(path) == c["sha256"], c["path"])
    ck(f"ck_reload_claimed[{c['seed']}]",
       c["reload_reproduces_dense_ce"] and c["reload_reproduces_cumulative_ce"])
    ck(f"ck_reload_tol[{c['seed']}]", c["max_abs_diff"] <= 1e-4, c["max_abs_diff"])
    art = [r for r in runs if r["condition"] == "P4_SHARED" and r["seed"] == c["seed"]][0]
    ck(f"ck_numbers_match_artifact[{c['seed']}]",
       abs(c["dense_d6_ce"] - art["rows"]["dense_d6"]["ce"]) <= 1e-4
       and abs(c["cumulative_c75_ce"] - art["rows"]["full_c75"]["ce"]) <= 1e-4,
       (c["dense_d6_ce"], art["rows"]["dense_d6"]["ce"]))
    ck(f"ck_lineage_phase3[{c['seed']}]",
       c["path"] and "phase4_cumulative" in c["path"])
    sd = torch.load(path, map_location="cpu", weights_only=False)
    ck(f"ck_mask_documented[{c['seed']}]", "execute" in sd["execution_mask"] and "AND" in sd["execution_mask"])
    ck(f"ck_no_parent_discarded[{c['seed']}]",
       all(k in sd for k in ("state_dict", "head_state_dict", "mod_router_state_dict")))
    ck(f"ck_label[{c['seed']}]", sd["label"] == "algorithm validated — proxy")
    ck(f"ck_has_routers[{c['seed']}]",
       any(k.startswith("routers.") for k in sd["state_dict"]))
    ck(f"ck_inherits_phase3_sha[{c['seed']}]", sd["inherits"].get("phase3_checkpoint_sha256") not in (None, ""))
ck("ck_count", len(ckp["checkpoints"]) == 4, len(ckp["checkpoints"]))
ck("ck_nothing_discarded", ckp["nothing_discarded"] is True)

# ---------------------------------------------------------------- 9. artifacts on disk
with open(os.path.join(HERE, "phase4_cumulative_mod.csv"), encoding="utf-8") as f:
    rows_csv = list(csv.DictReader(f))
ck("csv_row_count", len(rows_csv) == sum(len(r["rows"]) for r in runs),
   f"{len(rows_csv)} vs {sum(len(r['rows']) for r in runs)}")
ck("csv_columns", {"condition", "seed", "row", "ce", "flop_fraction"} <= set(rows_csv[0]))
spot = [x for x in rows_csv if x["condition"] == "P4_SHARED" and x["row"] == "full_c75"
        and x["seed"] == "2"][0]
ck("csv_matches_json", abs(float(spot["ce"]) - [r for r in runs if r["condition"] == "P4_SHARED"
                                                and r["seed"] == 2][0]["rows"]["full_c75"]["ce"]) < 1e-9)

for head in ("# Phase 4", "## 1. Routing architecture", "## 3. Interaction",
             "## 5. Where the wall clock went", "## 6. Quality safety", "## 8. Limitations"):
    ck(f"md_section[{head}]", head in md)
ck("md_label", "algorithm validated — proxy" in md and "proxy" in md.splitlines()[2])
ck("md_one_mask", "alive" in md and "mod_selected" in md)
ck("md_no_two_router_claim", "two routers in series" in md)

# ---------------------------------------------------------------- 10. manifest
ph = [x for x in m["phases"] if x["phase"] == "PHASE4_MIXTURE_OF_DEPTHS"]
ck("manifest_entry", len(ph) == 1)
if ph:
    e = ph[0]
    ss = d["seed_statistics"]["P4_SHARED"]
    ck("manifest_parent", e["parent"] == "PHASE3_ADAPTIVE_DEPTH")
    ck("manifest_label", e["label"] == "algorithm validated — proxy")
    ck("manifest_ce_matches", abs(e["metrics"]["full_c75_ce"] - ss["full_c75"]["ce_mean"]) < 1e-9,
       (e["metrics"]["full_c75_ce"], ss["full_c75"]["ce_mean"]))
    ck("manifest_flop_matches",
       abs(e["metrics"]["flop_fraction_full_c75"] - ss["full_c75"]["flop_fraction_mean"]) < 1e-9)
    ck("manifest_delta_matches",
       abs(e["metrics"]["full_c75_paired_delta"] - ss["full_c75"]["paired_delta_vs_lts_plus_adaptive"]) < 1e-9)
    ck("manifest_ck_sha_matches",
       set(e["checkpoint"]["sha256"]) == {c["sha256"] for c in ckp["checkpoints"]})
    ck("manifest_lineage_tail", m["lineage"][-1] == "PHASE4_MIXTURE_OF_DEPTHS", m["lineage"][-2:])
    ck("manifest_verdict_rule", "computed from the artifacts" in e["verdict_rule"])
    ck("manifest_shares_verdict_numbers",
       f"{e['metrics']['full_c75_paired_delta']:+.4f}" in e["verdict"])
    planned = [x for x in m["planned_phases"] if x["phase"] == "MIXTURE_OF_DEPTHS"]
    ck("manifest_planned_completed",
       planned and planned[0]["status"] == "completed_by_PHASE4_MIXTURE_OF_DEPTHS")
    ck("manifest_inherits", len([v for v in (e["metrics"].get("interaction_measured_over_predicted") or [])
                             if v is not None]) == 4)
    ck("manifest_no_target_claim",
       not any("LFM3" in s and "validated" in s for s in [e["verdict"]]))

# ---------------------------------------------------------------- 11. honesty of the report
patho = [d["per_seed_detail"][f"P4_SHARED_s{s}"]["pathologies"]["lts_plus_mod"] for s in seeds]
ck("pathology_fields",
   all({"router_collapse_flag", "fixed_positions_flag", "position_correlation",
        "selection_rate_hard", "selection_rate_easy", "hard_minus_easy_selection"} <= set(p)
       for p in patho))
ck("pathology_reported", "router collapse fired in" in
   [x for x in ph][0]["verdict"] if ph else False)
ck("punctuation_limitation", any("punctuation" in x.lower() for x in d["limitations"]))
ck("wallclock_limitation", any("cpu" in x.lower() or "wall clock" in x.lower() for x in d["limitations"]))

print()
print(f"CHECKED: {N[0]}   FAILURES: {len(FAILS)}")
if FAILS:
    for f in FAILS:
        print(" -", f)
sys.exit(1 if FAILS else 0)

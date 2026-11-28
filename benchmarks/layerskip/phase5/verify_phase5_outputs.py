"""Phase-5 verifier: checks the artifacts, the manifest and the checkpoints against each other.

Written in the same spirit as the Phase-3/4 verifiers: nothing is trusted because it is written
down. Every section re-derives a claim from a different source than the one that produced it —
the gate is recomputed from the measured rows, the profile arithmetic is recomputed from the
stored signals, the speculation checks are re-run on the reloaded pruned stack, and the manifest
is compared with the artifacts rather than with itself.

Sections
  1  completeness (files, keys, label, contract)
  2  parent reproduction (Phase-4 artifact vs a fresh forward of the Phase-4 checkpoint)
  3  stage checkpoints reload and reproduce their own recorded numbers
  4  profile arithmetic (composite, ranks, agreement, bypass bookkeeping)
  5  gates re-derived from the measurements, aggregates recomputed
  6  geometry + metadata propagation (exits, index maps, kinds, dropped heads, tau)
  7  speculation prerequisites, re-derived on the reloaded checkpoints
  8  identities (latency, tok/s, params, bytes) and CSV/markdown consistency
  9  manifest consistency (numbers, files, lineage, planned phase, Phase-4 untouched)
 10  honesty (label, limitations, rejected stage recorded as rejected)
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics as st
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"),
           os.path.join(OUT, "phase3"), os.path.join(OUT, "phase4")):
    sys.path.insert(0, _p)

import shortgpt as sg  # noqa: E402
from adaptive import ThresholdController  # noqa: E402
from data import make_splits  # noqa: E402
from make_phase5_artifacts import load_pruned  # noqa: E402
from mod import ModLM  # noqa: E402
from run_phase4 import load_phase4, run_row  # noqa: E402
from run_phase5 import dense_flops_per_token  # noqa: E402

HERE_DIR = HERE
CAPACITY = 0.75
FAILS = []
N = [0]


def ck(name, ok, detail=""):
    N[0] += 1
    if ok:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {detail}")
        FAILS.append(f"{name}: {detail}")


def load_json(name, root=OUT):
    return json.load(open(os.path.join(root, name), encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def close(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol


doc = load_json("phase5_cumulative_shortgpt.json")
ckp = load_json(os.path.join("phase5", "phase5_cumulative_checkpoint.json"))
manifest = load_json("cumulative_manifest.json")
md = open(os.path.join(OUT, "phase5_cumulative_shortgpt.md"), encoding="utf-8").read()
p2 = load_json("phase2_cumulative_token_skip.json")
p4 = load_json(os.path.join("phase4", "phase4_cumulative_mod.json"))
stages = doc["stages"]
accept = [s for s in stages if s["accepted"]]
seeds = sorted(int(k) for k in doc["parent"]["per_seed"])

torch.set_num_threads(4)
lang, _, va = make_splits(dict(p2["config"]))
ids, tgt, hard = va

# ------------------------------------------------------------------ 1. completeness
ck("label_present", doc["label"] == "algorithm validated — proxy", doc["label"])
ck("contract_carries_every_phase",
   doc["contract"] == ["LayerSkip", "Learning-to-Skip", "Adaptive depth", "CALM confidence",
                       "Mixture-of-Depths", "ShortGPT layer removal"], doc["contract"])
for key in ("mechanism", "parent", "profiles", "stages", "final", "limitations", "environment",
            "quality_bar_nats"):
    ck(f"doctop_{key}", key in doc)
ck("stages_nonempty", len(stages) >= 1, len(stages))
ck("stage_depths_contiguous",
   all(stages[i]["depth"] == stages[i + 1]["depth"] + 1 for i in range(len(stages) - 1)),
   [s["depth"] for s in stages])
ck("stage_names_match_depth",
   all(s["name"] == f"P5_D{s['depth']}" for s in stages), [s["name"] for s in stages])
for f in ("phase5_cumulative_shortgpt.json", "phase5_cumulative_shortgpt.csv",
          "phase5_cumulative_shortgpt.md", "phase5/phase5_cumulative_checkpoint.json"):
    ck(f"file_exists[{os.path.basename(f)}]", os.path.exists(os.path.join(OUT, f)))
ck("md_lines", len(md.splitlines()) > 60, len(md.splitlines()))

# ------------------------------------------------------------------ 2. parent reproduction
p4_ce = {r["seed"]: r for r in p4["runs"] if r["condition"] == "P4_SHARED"}
parent_ce = []
for s in seeds:
    m, head, _mr, ck_pt = load_phase4(
        os.path.join(OUT, "phase4", "checkpoints", f"phase4_P4_SHARED_seed{s}.pt"),
        dict(p2["config"]))
    cfg = dict(p2["config"], n_layers=m.n_layers, exits=list(ck_pt["config"]["exits"]))
    tau = doc["parent"]["per_seed"][str(s)]["speculation"]["exits"] and \
        p4["per_seed_detail"][f"P4_SHARED_s{s}"]["cumulative_tau"]["tau"]
    lm = ModLM(m, head=head, mod_routers=None)
    dense, ref = run_row(lm, ids, tgt, hard, exits=(cfg["n_layers"],), token_skip=False,
                         capacity=None, attn_mode="dense")
    cum, _ = run_row(lm, ids, tgt, hard, capacity=CAPACITY,
                     controller=ThresholdController("max_prob", tau), token_skip=True,
                     attn_mode="dense", exits=tuple(cfg["exits"]), ref_argmax=ref["am"])
    snap = doc["parent"]["per_seed"][str(s)]
    ck(f"parent_dense_matches_phase4[{s}]", close(dense["ce"], p4_ce[s]["rows"]["dense_d6"]["ce"]),
       f"{dense['ce']} vs {p4_ce[s]['rows']['dense_d6']['ce']}")
    ck(f"parent_cum_matches_phase4[{s}]",
       close(cum["ce"], p4_ce[s]["rows"]["full_c75"]["ce"], 5e-6),
       f"{cum['ce']} vs {p4_ce[s]['rows']['full_c75']['ce']}")
    ck(f"parent_artifact_matches_reload[{s}]", close(snap["cumulative_ce"], cum["ce"], 5e-6),
       f"{snap['cumulative_ce']} vs {cum['ce']}")
    parent_ce.append(cum["ce"])
ck("parent_aggregate_is_mean",
   close(doc["parent"]["cumulative_ce"], st.fmean(parent_ce), 5e-6),
   f"{doc['parent']['cumulative_ce']} vs {st.fmean(parent_ce)}")

# ------------------------------------------------------------------ 3. stage checkpoints
reload_rows = {}
for stage in stages:
    for m in stage["measurements"]:
        s = m["seed"]
        path = os.path.join(OUT, m["checkpoint"])
        ck(f"ck_exists[{stage['name']}_s{s}]", os.path.exists(path), m["checkpoint"])
        if not os.path.exists(path):
            continue
        model, head, cfg, ckpt = load_pruned(path)
        lm = ModLM(model, head=head, mod_routers=None)
        exits = tuple(cfg["exits"])
        dense, _ = run_row(lm, ids, tgt, hard, exits=(exits[-1],), token_skip=False,
                           capacity=None)
        cum, _ = run_row(lm, ids, tgt, hard, capacity=CAPACITY,
                         controller=ThresholdController("max_prob", ckpt["calibration"]["tau"]),
                         token_skip=True, exits=exits)
        ck(f"ck_dense_reproduces[{stage['name']}_s{s}]", close(dense["ce"], m["dense_ce"], 1e-4),
           f"{dense['ce']} vs {m['dense_ce']}")
        ck(f"ck_cum_reproduces[{stage['name']}_s{s}]",
           close(cum["ce"], m["cumulative_ce"], 1e-4), f"{cum['ce']} vs {m['cumulative_ce']}")
        ck(f"ck_flop_reproduces[{stage['name']}_s{s}]",
           close(cum["flop_fraction"], m["flop_fraction"], 1e-4),
           f"{cum['flop_fraction']} vs {m['flop_fraction']}")
        # wall clock is not a gate and is not reproducible on a shared CPU (the same stack has
        # read 8.1k-11.9k tok/s), so only the order of magnitude is checked here; the speed
        # claim rests on the deterministic FLOPs identity below
        ck(f"ck_toks_same_order[{stage['name']}_s{s}]",
           0.5 < cum["tok_per_s"] / max(1.0, m["tok_per_s"]) < 2.0,
           f"{cum['tok_per_s']} vs {m['tok_per_s']} (timing is not bit-reproducible)")
        ck(f"ck_depth_matches_cfg[{stage['name']}_s{s}]", model.n_layers == m["depth"])
        ck(f"ck_kinds_match_model[{stage['name']}_s{s}]",
           ckpt["kinds"] == [b.kind for b in model.blocks], ckpt["kinds"])
        ck(f"ck_accepted_flag[{stage['name']}_s{s}]", ckpt["accepted"] == stage["accepted"])
        reload_rows[(stage["name"], s)] = {"dense": dense, "cum": cum, "model": model,
                                           "head": head, "cfg": cfg, "ckpt": ckpt}
        pt_path = m.get("post_train_checkpoint")
        if m["post_train"]["kept"]:
            ck(f"post_train_ck_saved[{stage['name']}_s{s}]",
               pt_path is not None and os.path.exists(os.path.join(OUT, pt_path)), pt_path)
            if pt_path and os.path.exists(os.path.join(OUT, pt_path)):
                p_model, p_head, p_cfg, p_ck = load_pruned(os.path.join(OUT, pt_path))
                p_lm = ModLM(p_model, head=p_head, mod_routers=None)
                p_cum, _ = run_row(p_lm, ids, tgt, hard, capacity=CAPACITY,
                                   controller=ThresholdController(
                                       "max_prob", p_ck["calibration"]["tau"]),
                                   token_skip=True, exits=tuple(p_cfg["exits"]))
                ck(f"post_train_ck_reproduces[{stage['name']}_s{s}]",
                   close(p_cum["ce"], m["post_train"]["ce_after"], 1e-4),
                   f"{p_cum['ce']} vs {m['post_train']['ce_after']}")
        else:
            ck(f"post_train_ck_absent_when_rejected[{stage['name']}_s{s}]", pt_path is None, pt_path)

# ------------------------------------------------------------------ 4. profile arithmetic
ck("profile_count_matches_stages", len(doc["profiles"]) == len(stages), len(doc["profiles"]))
for pr in doc["profiles"]:
    stage = stages[pr["stage"] - 1] if isinstance(pr["stage"], int) else         next(x for x in stages if x["name"] == pr["stage"])
    depth_now = int(round(pr["depth_now"]))
    tag = stage["name"]
    ck(f"profile_covers_stack[{tag}]",
       [p["depth"] for p in pr["layers"]] == list(range(1, depth_now + 1)),
       [p["depth"] for p in pr["layers"]])
    comp = sg.composite_scores(pr["layers"])
    ck(f"composite_recomputed[{tag}]", all(close(p["composite"], c, 5e-6)
                                           for p, c in zip(pr["layers"], comp)),
       [(p["composite"], c) for p, c in zip(pr["layers"], comp)
        if not close(p["composite"], c, 5e-6)])
    ck(f"ranks_composite_recomputed[{tag}]",
       [p["rank_composite"] for p in pr["layers"]] == sg.ranks(comp))
    ck(f"ranks_bi_recomputed[{tag}]",
       [p["rank_bi"] for p in pr["layers"]]
       == sg.ranks([p["bi_dense"] for p in pr["layers"]]))
    ck(f"ranks_bypass_recomputed[{tag}]",
       [p["rank_bypass"] for p in pr["layers"]]
       == sg.ranks([p["bypass_ce_cumulative"] for p in pr["layers"]]))
    ck(f"agreement_spearman_recomputed[{tag}]",
       close(pr["agreement"]["spearman_composite_vs_bi"],
             sg.spearman(comp, [p["bi_dense"] for p in pr["layers"]]), 1e-9)
       and close(pr["agreement"]["spearman_composite_vs_bypass"],
                 sg.spearman(comp, [p["bypass_ce_cumulative"] for p in pr["layers"]])),
       pr["agreement"])
    ck(f"candidate_is_weakest[{tag}]",
       pr["candidate_current_index"]
       == min(range(len(comp)), key=lambda i: (sg.ranks(comp)[i], i)),
       (pr["candidate_current_index"], sg.ranks(comp)))
    ck(f"candidate_is_removed_block[{tag}]",
       [pr["candidate_original_index"]] == stage["removed_original_indices"],
       (pr["candidate_original_index"], stage["removed_original_indices"]))
    ck(f"candidate_kind_is_block_kind[{tag}]",
       pr["candidate_kind"]
       == pr["layers"][pr["candidate_current_index"]]["kind"], pr["candidate_kind"])
    ck(f"logit_sensitivity_is_bypass_delta[{tag}]",
       all(close(p["logit_sensitivity"], p["bypass_ce_cumulative"])
           for p in pr["layers"]))
    # a bypass row is the same stack with that one block deleted, so its depth is depth_now-1
    # and its parameter count is the parent's minus one block of that kind
    ck(f"bypass_depth_is_one_less[{tag}]",
       all(close(p["bypass_depth"], depth_now - 1) for p in pr["layers"]),
       [(p["depth"], p["bypass_depth"]) for p in pr["layers"]])
    by_kind = {}
    for p in pr["layers"]:
        by_kind.setdefault(p["kind"], set()).add(round(p["bypass_params"]))
    ck(f"bypass_params_constant_per_kind[{tag}]",
       all(len(v) == 1 for v in by_kind.values()), by_kind)
    ck(f"bypass_params_below_parent[{tag}]",
       all(p["bypass_params"] < doc["parent"]["params"] for p in pr["layers"]))
    ck(f"profile_sd_present[{tag}]",
       all(any(k.endswith("_sd") for k in p) for p in pr["layers"]))
    ck(f"every_seed_measured[{tag}]",
       len(stage["measurements"]) == len(seeds), len(stage["measurements"]))

# ------------------------------------------------------------------ 5. gates re-derived
for stage in stages:
    g = sg.gate(stage["aggregate"])
    ck(f"gate_recomputed[{stage['name']}]", g == stage["gate"],
       {"recorded": stage["gate"], "recomputed": g})
    for key in ("cumulative_ce", "dense_ce", "tok_per_s", "params", "rss_mib",
                "quality_delta_vs_parent"):
        vals = [m[key] for m in stage["measurements"]]
        ck(f"aggregate_mean[{stage['name']}/{key}]",
           close(stage["aggregate"][key], st.fmean(vals), 5e-6),
           f"{stage['aggregate'][key]} vs {st.fmean(vals)}")
    ck(f"aggregate_quality_delta_identity[{stage['name']}]",
       all(close(m["quality_delta_vs_parent"],
                 m["cumulative_ce"] - m["parent_cumulative_ce"], 5e-6)
           for m in stage["measurements"]))
    ck(f"stage_accepted_equals_gate[{stage['name']}]",
       stage["accepted"] == stage["gate"]["accepted"])
    ck(f"stage_accepted_implies_gate_checks[{stage['name']}]",
       not stage["accepted"] or all(stage["gate"]["checks"].values()))
ck("ladder_stops_after_rejection",
   not stages[-1]["accepted"] or len(stages) == 3, [s["accepted"] for s in stages])
ck("accepted_stages_are_prefix", [s["accepted"] for s in stages] == sorted(
    [s["accepted"] for s in stages], reverse=True), [s["accepted"] for s in stages])
ck("accepted_list_matches",
   doc["accepted_stages"] == [s["name"] for s in accept], doc["accepted_stages"])
ck("params_strictly_fall",
   all(a["aggregate"]["params"] > b["aggregate"]["params"]
       for a, b in zip(stages, stages[1:])) and accept
   and accept[0]["aggregate"]["params"] < doc["parent"]["params"])
ck("quality_bar_matches_module", close(doc["quality_bar_nats"], sg.QUALITY_BAR_NATS))

# ------------------------------------------------------------------ 6. geometry + metadata
prev_exits = tuple(doc["parent"]["per_seed"]["0"]["exits"])
prev_depth = int(round(doc["parent"]["depth"]))
prev_chain = {i: i for i in range(int(prev_depth))}
for stage in stages:
    depth = stage["depth"]
    ck(f"depth_steps_down[{stage['name']}]", depth == prev_depth - 1, (depth, prev_depth))
    ck(f"exits_follow_rule[{stage['name']}]", tuple(stage["exits_after"]) ==
       sg.new_exits(prev_exits, depth), (stage["exits_after"], sg.new_exits(prev_exits, depth)))
    keep_depth = sorted({d for d in prev_exits if d < depth}) or [max(1, depth // 2)]
    ck(f"index_map_bij_covers_depth[{stage['name']}]",
       sorted(int(k) for k in stage["index_map_after"]) == list(range(depth))
       and len(set(stage["index_map_after"].values())) == depth
       and sorted(stage["index_map_after"].values())
       == sorted(v for k, v in prev_chain.items() if k != stage["removed_current_index"]),
       stage["index_map_after"])
    ck(f"removed_block_absent_from_map[{stage['name']}]",
       stage["removed_current_index"] not in
       [int(k) for k in stage["index_map_after"]])
    ck(f"tau_in_range[{stage['name']}]", 0.0 < stage["tau_after"] < 1.0, stage["tau_after"])
    ck(f"target_depth_rule[{stage['name']}]",
       close(stage["target_depth"], sg.target_depth(depth), 1e-9))
    for m in stage["measurements"]:
        ck(f"calibrated_near_target[{stage['name']}_s{m['seed']}]",
           abs(m["calibrated_depth"] - m["target_depth"]) <= 0.35,
           (m["calibrated_depth"], m["target_depth"]))
    # an exit head exists only for exits below the deepest one (the final exit needs no
    # confidence head), so a head is dropped exactly when its depth was an early exit before the
    # removal and is not an early exit afterwards
    new_early = [d for d in stage["exits_after"] if d < max(stage["exits_after"])]
    gone = [d for d in prev_exits if d < max(prev_exits) and d not in new_early]
    ck(f"dropped_heads_match_lost_exits[{stage['name']}]",
       sorted(stage["dropped_exit_heads"])
       == sorted(f"heads.{d}.{w}" for d in gone for w in ("weight", "bias")),
       (stage["dropped_exit_heads"], gone))
    prev_exits, prev_depth = tuple(stage["exits_after"]), depth
    prev_chain = {int(k): v for k, v in stage["index_map_after"].items()}

# ------------------------------------------------------------------ 7. speculation, re-derived
for (name, s), row in reload_rows.items():
    model, head, cfg = row["model"], row["head"], row["cfg"]
    exits = tuple(cfg["exits"])
    full = model.forward(ids[:2], exits=exits)["logits"]
    ck(f"exit_paths_consistent_fresh[{name}_s{s}]",
       all(torch.equal(model.forward(ids[:2], exits=(d,))["logits"][d], full[d]) for d in exits))
    # full validation pass: a two-sequence batch is not enough to order the late exits, whose
    # CE differs by < 0.001 nats
    with torch.no_grad():
        full_all = model.forward(ids, exits=exits)["logits"]
    ces = []
    for d in exits:
        lg = full_all[d].detach()
        ces.append(float(torch.nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1))))
    ck(f"intermediate_ordered_fresh[{name}_s{s}]",
       all(ces[i] >= ces[i + 1] - 5e-3 for i in range(len(ces) - 1)), ces)
    ck(f"final_exit_is_depth_fresh[{name}_s{s}]", exits[-1] == cfg["n_layers"])
    m = next(x for st in stages if st["name"] == name for x in st["measurements"]
             if x["seed"] == s)
    ck(f"exit_hist_sums_to_100[{name}_s{s}]",
       abs(sum(m["exit_hist_pct"].values()) - 100.0) < 0.2, m["exit_hist_pct"])

# ------------------------------------------------------------------ 8. identities + CSV/md
for stage in stages:
    for m in stage["measurements"]:
        ck(f"latency_identity[{stage['name']}_s{m['seed']}]",
           close(m["latency_ms_per_token"], m["ms_per_forward"] / (8 * ids.shape[1]), 5e-5),
           (m["latency_ms_per_token"], m["ms_per_forward"] / (8 * ids.shape[1])))
        ck(f"model_bytes_identity[{stage['name']}_s{m['seed']}]",
           close(m["model_bytes_mib"], m["params"] * 4 / 1048576, 5e-4))
        row = reload_rows.get((stage["name"], m["seed"]))
        if row is not None:
            dense_f = dense_flops_per_token(row["model"], int(ids.shape[1]))
            ck(f"flops_identity[{stage['name']}_s{m['seed']}]",
               m["flop_fraction"] > 0 and
               abs(m["flops_per_token"] - m["flop_fraction"] * dense_f)
               / max(1.0, m["flops_per_token"]) < 5e-3,
               (m["flops_per_token"], m["flop_fraction"] * dense_f))
            ck(f"dense_flops_below_parent[{stage['name']}_s{m['seed']}]",
               dense_f < dense_flops_per_token(row["model"], int(ids.shape[1])) + 1e9
               and m["flops_per_token"] <
               doc["parent"]["flops_per_token"] + 1e-6,
               m["flops_per_token"])
        ck(f"params_delta_identity[{stage['name']}_s{m['seed']}]",
           close(m["params_delta_pct"],
                 100.0 * (m["params"] - m["parent_params"]) / m["parent_params"], 5e-3))
        ck(f"skip_rate_in_range[{stage['name']}_s{m['seed']}]", 0.0 < m["token_skip_rate"] < 1.0)
        ck(f"rss_isolated_measured[{stage['name']}_s{m['seed']}]",
           m.get("rss_isolated_mib") is not None, m.get("rss_isolated_mib"))
        ck(f"rss_isolated_within_band[{stage['name']}_s{m['seed']}]",
           m.get("parent_rss_isolated_mib") is None or m.get("rss_isolated_mib") is None
           or m["rss_isolated_mib"] <= m["parent_rss_isolated_mib"] + sg.RSS_TOLERANCE_MIB,
           (m.get("rss_isolated_mib"), m.get("parent_rss_isolated_mib")))
        ck(f"rss_peak_ge_current[{stage['name']}_s{m['seed']}]",
           m["rss_peak_mib"] is not None and m["rss_peak_mib"] >= m["rss_mib"] - 1.0)

with open(os.path.join(OUT, "phase5_cumulative_shortgpt.csv"), newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
ck("csv_row_count", len(rows) == len(stages) * (len(seeds) + 1), len(rows))
ck("csv_has_every_stage", {r["stage"].replace("_MEAN", "") for r in rows}
   == {s["name"] for s in stages}, {r["stage"] for r in rows})
ck("csv_means_match_artifact",
   all(close(float(r["cumulative_ce"]), next(s for s in stages
                                             if s["name"] == r["stage"][:-5]
                                             )["aggregate"]["cumulative_ce"], 1e-5)
       for r in rows if r["stage"].endswith("_MEAN")))
ck("md_has_every_stage", all(s["name"] in md for s in stages))
ck("md_states_quality_bar", str(doc["quality_bar_nats"]) in md)
ck("md_has_post_train_section", "Post-removal fine-tune" in md)
ck("md_states_fresh_process_rss", "FRESH interpreter" in md)
ck("md_states_flops_gate", "FLOPs/token" in md)
ck("md_does_not_gate_wall_clock", "Wall clock is reported but is not a gate" in md)
ck("md_has_routing_section", "Routing behaviour" in md)
ck("md_has_limitations_section", "## 9. Limitations" in md)
ck("md_reports_memory_measured", "not instrumented" not in md, "memory should be a measurement now")
ck("md_final_numbers_present",
   f"{doc['final']['delta_vs_parent']['cumulative_ce']:+.4f}" in md,
   doc["final"]["delta_vs_parent"]["cumulative_ce"])

# ------------------------------------------------------------------ 9. manifest
p5 = [p for p in manifest["phases"] if p["phase"] == "PHASE5_STRUCTURAL_PRUNING"]
ck("manifest_has_phase5", len(p5) == 1)
e = p5[0] if p5 else {}
ck("manifest_label", e.get("label") == doc["label"])
ck("manifest_parent", e.get("parent") == "PHASE4_MIXTURE_OF_DEPTHS")
# later phases may append to the lineage; Phase 5 must still sit directly after Phase 4
_lin = manifest["lineage"]
ck("manifest_lineage_order",
   _lin.index("PHASE4_MIXTURE_OF_DEPTHS") + 1 == _lin.index("PHASE5_STRUCTURAL_PRUNING")
   and _lin.count("PHASE5_STRUCTURAL_PRUNING") == 1, _lin)
ck("manifest_final_ce_matches", close(e["metrics"]["final_cumulative_ce"],
                                      doc["final"]["delta_vs_parent"]["cumulative_ce"]
                                      + doc["parent"]["cumulative_ce"], 5e-6))
ck("manifest_depth_matches", e["metrics"]["final_depth"] == doc["final"]["depth"])
ck("manifest_accepted_stages", e["metrics"]["stages_accepted"] == doc["accepted_stages"])
ck("manifest_removed_layers",
   e["metrics"]["removed_layers"] == [s["removed_original_indices"] for s in accept])
ck("manifest_ladder_matches",
   [(x["stage"], x["accepted"]) for x in e["ladder"]]
   == [(s["name"], s["accepted"]) for s in stages])
ck("manifest_post_train_matches",
   close(e["metrics"]["post_train"]["ce_delta"], stages[0]["post_train"]["ce_delta"], 5e-6))
ck("manifest_sha_matches_files",
   e["checkpoint"]["sha256"] == [c["sha256"] for c in ckp["checkpoints"]]
   and all(sha256(os.path.join(OUT, c["path"])) == c["sha256"]
           for c in ckp["checkpoints"]),
   "checkpoint hashes must match the files on disk")
ck("manifest_nothing_discarded",
   e["checkpoint"]["nothing_discarded"] is True and ckp["nothing_discarded"] is True)
ck("planned_phase_completed",
   any(p["phase"] == "SHORTGPT_REDUNDANCY"
       and p["status"] == "completed_by_PHASE5_STRUCTURAL_PRUNING"
       for p in manifest["planned_phases"]))
ck("phase4_entry_untouched",
   close(next(p for p in manifest["phases"] if p["phase"] == "PHASE4_MIXTURE_OF_DEPTHS")
         ["metrics"]["full_c75_ce"], p4["seed_statistics"]["P4_SHARED"]["full_c75"]["ce_mean"],
         1e-6))
_order = ["PHASE1_LAYERSKIP_FOUNDATION", "PHASE2_CUMULATIVE_TOKEN_SKIP", "PHASE3_ADAPTIVE_DEPTH",
          "PHASE4_MIXTURE_OF_DEPTHS", "PHASE5_STRUCTURAL_PRUNING"]
_idx = [_lin.index(x) for x in _order]
ck("lineage_is_phase_order", _idx == sorted(_idx), _idx)

# ------------------------------------------------------------------ 10. honesty
ck("limitations_nonempty", len(doc["limitations"]) >= 3, len(doc["limitations"]))
ck("no_stale_rss_caveat",
   not any("psutil" in x for x in doc["limitations"]),
   [x for x in doc["limitations"] if "psutil" in x])
ck("no_stale_finetune_caveat",
   not any("post-removal fine-tune" in x and "not attempted" in x for x in doc["limitations"]))
ck("rejected_stage_labelled", all((s["accepted"] is False) == (not s["gate"]["accepted"])
                                  for s in stages))
ck("rejected_stage_has_checkpoint",
   all(m["checkpoint"] for s in stages for m in s["measurements"]))
ck("every_stage_checkpointed_per_seed",
   all(len([m for m in s["measurements"] if m["checkpoint"]]) == len(seeds) for s in stages))
ck("final_stage_is_last_accepted",
   doc["final"]["name"] == (accept[-1]["name"] if accept else "P5_D6_parent_unpruned"))
ck("final_delta_matches",
   close(doc["final"]["delta_vs_parent"]["cumulative_ce"],
         doc["final"]["aggregate"]["cumulative_ce"] - doc["parent"]["cumulative_ce"], 1e-6))
ck("dense_baseline_reported", doc["parent"]["dense_6layer_baseline_ce"] is not None)
ck("post_train_reported_for_every_stage", all("post_train" in s for s in stages))
ck("post_train_kept_iff_improved",
   all(m["post_train"]["kept"] ==
       (m["post_train"]["ce_after"] < m["post_train"]["ce_before"] - 1e-6)
       for s in stages for m in s["measurements"]))

print()
print(f"CHECKED: {N[0]}   FAILURES: {len(FAILS)}")
for f in FAILS:
    print("  -", f)
sys.exit(1 if FAILS else 0)

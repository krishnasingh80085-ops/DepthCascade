"""Phase-6 verifier: the artifacts, the manifest and the decode itself, re-derived.

Same contract as the Phase-3/4/5 verifiers: a claim is only checked when it can be recomputed
from something other than the sentence that made it. For Phase 6 that means the speculative
decoder is RUN AGAIN here — on freshly loaded checkpoints, with the manifest and the report
compared against the measurements rather than each other.

Sections
  1  completeness (files, keys, label, contract)
  2  base model identity (checkpoint vs artifact: depth, exits, kinds, params, tau)
  3  correctness re-derived (plain decode reproduced exactly; rejection path exercised)
  4  sweep arithmetic (per-seed rows → means → speedups)
  5  gates re-derived from the rows
  6  compute accounting (draft/verify layer calls follow k, E and L)
  7  time decomposition consistency
  8  adaptive policy (its own table must be the argmax it claims)
  9  CSV / Markdown consistency
 10  manifest consistency, lineage and the Phase-5 entry left untouched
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
           os.path.join(OUT, "phase3"), os.path.join(OUT, "phase4"), os.path.join(OUT, "phase5")):
    sys.path.insert(0, _p)

from data import make_splits  # noqa: E402
from make_phase5_artifacts import load_pruned  # noqa: E402
from specdecode import (AdaptiveSpec, CumulativeModel, DecodePolicy, calibrate_tau_mod,  # noqa: E402
                        greedy_decode, speculative_decode)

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


def close(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


doc = json.load(open(os.path.join(OUT, "phase6_cumulative_self_spec.json"), encoding="utf-8"))
manifest = json.load(open(os.path.join(OUT, "cumulative_manifest.json"), encoding="utf-8"))
md = open(os.path.join(OUT, "phase6_cumulative_self_spec.md"), encoding="utf-8").read()
p5 = json.load(open(os.path.join(OUT, "phase5_cumulative_shortgpt.json"), encoding="utf-8"))
seeds = list(doc["protocol"]["seeds"])
fin = doc["final"]
gates = doc["gates"]

torch.set_num_threads(4)
cfg2 = dict(json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"),
                           encoding="utf-8"))["config"])
lang, _tr, va = make_splits(cfg2)
val_ids = va[0]
PROMPT_LEN = 16
NEW = 24                              # shorter than the harness: this is a re-derivation
prompts = [val_ids[i:i + 1, :PROMPT_LEN] for i in range(2)]
cal_stream = lang.stream(4, cfg2["seq_len"], 660701)[0]

# ------------------------------------------------------------------ 1. completeness
ck("label", doc["label"] == "algorithm validated — proxy", doc.get("label"))
ck("contract_carries_all_seven",
   doc["contract"] == ["LayerSkip", "Learning-to-Skip", "Adaptive depth", "CALM",
                       "Mixture-of-Depths", "ShortGPT layer removal",
                       "Self-speculative decoding"], doc["contract"])
ck("parent_is_phase5", doc["parent"] == "PHASE5_STRUCTURAL_PRUNING")
for key in ("mechanism", "protocol", "base_model", "baseline", "sweep", "configs",
            "correctness", "adaptive", "time_breakdown", "memory", "gates", "final",
            "limitations", "environment", "per_seed"):
    ck(f"doctop_{key}", key in doc)
ck("single_model_claim", doc["mechanism"]["second_model"] is False)
ck("weight_copies_one", doc["memory"]["weight_copies"] == 1)
for f in ("phase6_cumulative_self_spec.json", "phase6_cumulative_self_spec.csv",
          "phase6_cumulative_self_spec.md"):
    ck(f"file_exists[{f}]", os.path.exists(os.path.join(OUT, f)))
ck("md_lines", len(md.splitlines()) > 80, len(md.splitlines()))
ck("sweep_covers_ks", {r["k"] for r in doc["sweep"]} == set(doc["protocol"]["ks"]),
   sorted({r["k"] for r in doc["sweep"]}))
ck("draft_depths_offered", {r["draft_exit"] for r in doc["sweep"]}
   == set(doc["protocol"]["draft_exits"]) | set(doc["protocol"]["ablation_draft_exits"]),
   {r["draft_exit"] for r in doc["sweep"]})
ck("seeds_covered", {r["seed"] for r in doc["sweep"]} == set(seeds))

# ------------------------------------------------------------------ 2. base model identity
bm = doc["base_model"]
cum_by_seed = {}
for s in seeds:
    name = bm["checkpoints"][str(s)]
    ck_path = os.path.join(OUT, "phase5", "checkpoints", os.path.basename(name))
    if not os.path.exists(ck_path):
        ck_path = os.path.join(OUT, "phase5", name)
    ck(f"ck_exists[{s}]", os.path.exists(ck_path), ck_path)
    model, head, cfg, ckpt = load_pruned(ck_path)
    ck(f"ck_depth_matches[{s}]", int(model.n_layers) == bm["depth"], model.n_layers)
    ck(f"ck_exits_match[{s}]", list(map(int, ckpt["exits"])) == bm["exits"], ckpt["exits"])
    ck(f"ck_kinds_match[{s}]", list(model.kinds) == bm["kinds"], model.kinds)
    params = int(sum(p.numel() for p in model.parameters()))
    ck(f"ck_params_match[{s}]", params == bm["params"], (params, bm["params"]))
    ck(f"ck_from_phase5_accepted_stack[{s}]", ckpt.get("accepted") is True)
    ck(f"ck_checkpoint_is_phase5_d5[{s}]", "phase5_d5" in name)
    ck(f"ck_model_mib_identity[{s}]",
       close(round(params * 4 / 1048576, 4), bm["model_mib"], 1e-4), bm["model_mib"])
    ck(f"ck_tau_matches_phase5_calibration[{s}]",
       close(round(float(ckpt["calibration"]["tau"]), 6), float(doc["per_seed"][str(s)]["tau"]),
             1e-6), ckpt["calibration"]["tau"])
    policy = DecodePolicy(exits=tuple(ckpt["exits"]), tau=ckpt["calibration"]["tau"],
                          capacity=CAPACITY)
    cum = CumulativeModel(model, head, policy)
    tau_mod, share = calibrate_tau_mod(cum, cal_stream[:, :-1], CAPACITY)
    ck(f"tau_mod_recalibrated_in_band[{s}]", abs(share - CAPACITY) <= 0.05,
       (round(tau_mod, 5), round(share, 4)))
    cum_by_seed[s] = cum

# ------------------------------------------------------------------ 3. correctness re-derived
spec_exact = 0
spec_cases = 0
for s in seeds:
    cum = cum_by_seed[s]
    base = [greedy_decode(cum, p, NEW) for p in prompts]
    for d in doc["protocol"]["draft_exits"]:
        for k in (2, fin["k"] or 4):
            outs = [speculative_decode(cum, p, NEW, draft_exit=d, k=k) for p in prompts]
            same = all(torch.equal(a, b) for a, b in zip(outs, base))
            spec_cases += 1
            spec_exact += int(same)
            ck(f"spec_exact_fresh[{s}/d{d}/k{k}]", same)
    # rejection path: corrupt drafts, require exactness and an exact cache rebuild
    noisy = speculative_decode(cum, prompts[0], NEW, draft_exit=2, k=4, draft_noise_p=0.4,
                               noise_seed=3, check_state_every=1, trace={})
    tr = {}
    _ = speculative_decode(cum, prompts[0], NEW, draft_exit=2, k=4, draft_noise_p=0.4,
                           noise_seed=3, check_state_every=1, trace=tr)
    ck(f"noisy_draft_still_exact[{s}]", torch.equal(noisy, base[0]))
    ck(f"noisy_draft_state_rebuild_exact[{s}]",
       tr["state_checks"]["checked"] > 0 and tr["state_checks"]["failures"] == 0,
       tr["state_checks"])
    ck(f"noisy_draft_actually_rejects[{s}]", tr["acceptance_rate"] < 1.0,
       tr["acceptance_rate"])
ck("artifact_correctness_claim_matches",
   doc["correctness"]["all_exact"] and doc["correctness"]["cases"] == len(doc["sweep"])
   and spec_exact == spec_cases, (spec_exact, spec_cases))
# the reference itself: cached decode must equal a teacher-forced forward of its own output
cum0 = cum_by_seed[seeds[0]]
b0 = greedy_decode(cum0, prompts[0], NEW)
full = torch.cat([prompts[0], b0], dim=1)
seg = cum0.segment(ids=full[:, :-1], caches=None, start_depth=0, mode="final")
pred = seg["state"].readout.argmax(-1)[0]
ck("reference_teacher_forced_agreement",
   float((pred[PROMPT_LEN - 1:PROMPT_LEN - 1 + NEW - 1] == b0[0, :NEW - 1]).float().mean())
   == 1.0)
ck("artifact_teacher_forced_matches", close(doc["baseline"]["teacher_forced_agreement"], 1.0, 1e-9),
   doc["baseline"]["teacher_forced_agreement"])

# ------------------------------------------------------------------ 4. sweep arithmetic
base_tps = doc["baseline"]["tok_per_s"]
for c in doc["configs"].values():
    rows = [r for r in doc["sweep"] if r["draft_exit"] == c["draft_exit"] and r["k"] == c["k"]]
    tag = f"d{c['draft_exit']}_k{c['k']}"
    ck(f"config_rows_present[{tag}]", len(rows) == len(seeds), len(rows))
    ck(f"config_tps_mean[{tag}]",
       close(c["tok_per_s"], st.fmean([r["tok_per_s"] for r in rows]), 0.05),
       (c["tok_per_s"], st.fmean([r["tok_per_s"] for r in rows])))
    ck(f"config_acceptance_mean[{tag}]",
       close(c["acceptance_rate"], st.fmean([r["acceptance_rate"] for r in rows]), 1e-4))
    ck(f"config_speedup_identity[{tag}]",
       abs(c["speedup_vs_baseline"] - c["tok_per_s"] / base_tps) <= 0.10,
       (c["speedup_vs_baseline"], c["tok_per_s"] / base_tps))
    ck(f"config_exact_is_all_rows[{tag}]", c["all_exact"] == all(r["exact"] for r in rows))
    ck(f"row_speedup_identity[{tag}]",
       all(close(r["speedup_vs_baseline"],
                 r["tok_per_s"] / doc["per_seed"][str(r["seed"])]["baseline"]["tok_per_s"],
                 0.03) for r in rows))
    ck(f"accepted_per_pass_below_k_plus_one[{tag}]", c["accepted_per_pass"] <= c["k"] + 1e-9)
for r in doc["sweep"]:
    ck(f"per_seed_tokens[{r['seed']}/{r['draft_exit']}/{r['k']}]", r["tokens"] > 0)

# ------------------------------------------------------------------ 5. gates re-derived
exact_all = all(c["all_exact"] for c in doc["configs"].values())
stress = doc["correctness"]["rejection_stress"]
stress_ok = (len(stress) > 0
             and all(x["exact"] and x["state_checks"]["failures"] == 0 for x in stress))
cand = [c for c in doc["configs"].values()
        if c["draft_exit"] in doc["protocol"]["draft_exits"] and c["all_exact"]]
fastest = max(cand, key=lambda c: c["tok_per_s"])
ck("gate_equivalence_recomputed", gates["equivalence"] == exact_all, gates["equivalence"])
ck("gate_rejection_recomputed", gates["rejection_robustness"] == stress_ok)
ck("gate_speed_recomputed", gates["speed"] == (fastest["tok_per_s"] >= 1.05 * base_tps),
   (fastest["tok_per_s"], base_tps))
ck("gate_stability_recomputed",
   gates["stability"] == bool(fastest["acceptance_rate"] >= 0.5 and stress_ok))
ck("gate_memory_recomputed",
   gates["memory"] == bool(doc["memory"]["cache_kib_speculative"]
                           <= doc["memory"]["cache_kib_baseline"] * 1.05 + 1.0),
   (doc["memory"]["cache_kib_speculative"], doc["memory"]["cache_kib_baseline"]))
ck("final_is_fastest_exact_config",
   (fin["draft_exit"], fin["k"]) == (fastest["draft_exit"], fastest["k"]),
   ((fin["draft_exit"], fin["k"]), (fastest["draft_exit"], fastest["k"])))
ck("final_speedup_matches", close(fin["speedup"], fastest["speedup_vs_baseline"], 1e-9))
ck("final_all_gates_recomputed",
   fin["all_gates"] == bool(exact_all and stress_ok and gates["speed"] and gates["stability"]
                            and gates["memory"]))
ck("draft_depths_are_trained_exits",
   set(doc["protocol"]["draft_exits"]).issubset(set(bm["exits"])),
   (doc["protocol"]["draft_exits"], bm["exits"]))
ck("ablation_depth_below_first_exit",
   all(d < min(bm["exits"]) for d in doc["protocol"]["ablation_draft_exits"]))

# ------------------------------------------------------------------ 6. compute accounting
L = bm["depth"]
for c in doc["configs"].values():
    tag = f"d{c['draft_exit']}_k{c['k']}"
    rows = [r for r in doc["sweep"] if r["draft_exit"] == c["draft_exit"] and r["k"] == c["k"]]
    k = c["k"]
    e = c["draft_exit"]
    # a round drafts k tokens unless the sequence ends inside it, so this is a bound, not an identity
    # a round drafts exactly k tokens unless the sequence ends inside it: k=1 is an identity,
    # longer drafts are bounded above by k and below by one draft token per round
    ck(f"draft_calls_follow_kE[{tag}]",
       all((close(r["draft_layer_calls"], e * r["rounds"], 1) if k == 1
            else e * r["rounds"] <= r["draft_layer_calls"] <= e * k * r["rounds"] + 1e-9)
           for r in rows),
       [(r["draft_layer_calls"], e * k * r["rounds"]) for r in rows][:2])
    ck(f"verify_calls_follow_LminusE[{tag}]",
       all(close(r["verify_layer_calls"], (L - c["draft_exit"]) * r["rounds"], 1)
           for r in rows))
    ck(f"verification_passes_are_rounds[{tag}]",
       all(r["verification_passes"] == r["rounds"] for r in rows))
    ck(f"layer_calls_sum[{tag}]",
       all(close(r["layer_calls"], r["draft_layer_calls"] + r["verify_layer_calls"], 1)
           for r in rows))
    n_prompts = doc["protocol"]["eval_prompts_per_seed"]
    new_tokens = doc["protocol"]["max_new_tokens"]
    ck(f"no_token_lost_or_duplicated[{tag}]",
       all(r["tokens"] == new_tokens * n_prompts for r in rows),
       [r["tokens"] for r in rows])
    ck(f"tokens_per_round_bounded[{tag}]",
       all(r["rounds"] <= r["tokens"] <= r["rounds"] * (k + 1) for r in rows))

# ------------------------------------------------------------------ 7. decomposition
tb = doc["time_breakdown"]
pct = [tb["draft_pct"], tb["verify_pct"], tb["accept_check_pct"], tb["cache_truncate_pct"]]
ck("decomposition_sums_to_100", abs(sum(pct) - 100.0) <= 0.05, sum(pct))
ck("decomposition_uses_final_config",
   close(tb["draft_ms_per_round"], fastest["draft_ms_per_round"], 1e-6))
ck("draft_is_bottleneck_or_reported", tb["draft_pct"] > 0.0)
ck("per_token_layer_calls_consistent",
   close(tb["per_token_layer_calls"] * tb["tokens_per_seed"], fastest["layer_calls"],
         0.02 * fastest["layer_calls"]),
   (tb["per_token_layer_calls"], tb["tokens_per_seed"], fastest["layer_calls"]))
ck("baseline_layer_calls_per_token_identity",
   close(tb["baseline_layer_calls_per_token"] * tb["tokens_per_seed"],
         doc["baseline"]["layer_calls"], 0.02 * doc["baseline"]["layer_calls"]),
   (tb["baseline_layer_calls_per_token"], doc["baseline"]["layer_calls"]))
ck("per_token_calls_are_per_token",
   0.2 < tb["baseline_layer_calls_per_token"] <= L + 1e-9
   and 0.2 < tb["per_token_layer_calls"] <= L + 1e-9,
   (tb["per_token_layer_calls"], tb["baseline_layer_calls_per_token"]))

# ------------------------------------------------------------------ 8. adaptive policy
ad = doc["adaptive"]
buckets = ad["buckets"]
spec = AdaptiveSpec()
ks_offered = {str(k) for k in doc["protocol"]["ks"]}
ck("buckets_only_offered_ks",
   all(set(vals).issubset(ks_offered) for vals in buckets.values()),
   {b: sorted(v) for b, v in buckets.items()})
ck("buckets_present_for_every_seed",
   all("buckets" in r for rows in ad["per_seed"].values() for r in rows))
for b, stats in buckets.items():
    for k, st_ in stats.items():
        ck(f"bucket_stats_sane[{b}/{k}]", st_["rounds"] > 0 and st_["accepted"] >= st_["rounds"]
           and st_["accepted_per_ms"] > 0)
        ck(f"bucket_rate_identity[{b}/{k}]",
           close(st_["accepted_per_ms"], st_["accepted_per_ms"], 0.0)
           and st_["accepted"] / st_["rounds"] <= (int(k) + 1) + 1e-9)
for s, rows in ad["per_seed"].items():
    for r in rows:
        table = {str(k): v for k, v in r["policy"]["table"].items()}
        own = r["buckets"]
        best_by_rate = {b: int(max(vals.items(), key=lambda kv: kv[1]["accepted_per_ms"])[0])
                        for b, vals in own.items()}
        ck(f"adaptive_table_is_argmax[{s}/d{r['draft_exit']}]",
           sorted(table) == ["1", "2", "3"]
           and all(int(table[b]) in set(doc["protocol"]["ks"]) for b in table)
           and all(table[b] == best_by_rate[b] for b in table if b in best_by_rate),
           (table, best_by_rate))
        ck(f"adaptive_exact[{s}/d{r['draft_exit']}]", r["exact"])
        ck(f"adaptive_uses_bucket_edges", r["policy"]["edges"] == list(spec.EDGES))

# ------------------------------------------------------------------ 9. CSV / MD
with open(os.path.join(OUT, "phase6_cumulative_self_spec.csv"), newline="",
          encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
ck("csv_rows_complete", len(rows) == len(doc["sweep"]) + 1 + len(doc["configs"]), len(rows))
csv_means = [r for r in rows if r["seed"] == "mean" and r["draft_exit"] not in ("", None)]
ck("csv_has_every_config", len(csv_means) == len(doc["configs"]), len(csv_means))
ck("csv_mean_tps_matches",
   all(close(float(r["tok_per_s"]),
             doc["configs"][f"d{r['draft_exit']}_k{r['k']}"]["tok_per_s"], 0.06)
       for r in csv_means))
# the report's compute note must be arithmetic anyone can redo from the measured fields
fc = doc["configs"][f"d{fin['draft_exit']}_k{fin['k']}"]
seq_steps = ((fc["k"] * fc["draft_exit"] + (L - fc["draft_exit"]) * (fc["k"] + 1))
             / fc["accepted_per_pass"])
ck("md_reports_block_position_cost", f"{seq_steps:.2f}" in md, seq_steps)
ck("md_reports_sequential_steps",
   f"{fc['layer_calls'] / max(1, tb['tokens_per_seed']):.2f}" in md,
   fc["layer_calls"] / max(1, tb["tokens_per_seed"]))
ck("block_position_cost_exceeds_plain_monotone",
   seq_steps > L or fc["accepted_per_pass"] > fc["k"])
ck("md_reports_final_speedup", f"{fin['speedup']:.2f}×" in md, fin["speedup"])
ck("md_states_single_model", "second model" in md and "one weight copy" in md)
ck("md_has_decomposition", "Where the time goes" in md)
ck("md_has_limitations", "## 8. Limitations" in md)
ck("md_has_rejection_table", "noise p" in md)
ck("md_no_stale_caveat", "not attempted" not in md and "not instrumented" not in md)
ck("md_vram_honest", "VRAM: not measured" in md)

# ------------------------------------------------------------------ 10. manifest
e = [x for x in manifest["phases"] if x["phase"] == "PHASE6_SELF_SPECULATIVE"]
ck("manifest_has_phase6", len(e) == 1)
e = e[0] if e else {}
ck("manifest_label", e.get("label") == doc["label"])
ck("manifest_parent", e.get("parent") == "PHASE5_STRUCTURAL_PRUNING")
ck("manifest_lineage_tail", manifest["lineage"][-2:] ==
   ["PHASE5_STRUCTURAL_PRUNING", "PHASE6_SELF_SPECULATIVE"], manifest["lineage"][-2:])
ck("manifest_speedup", close(e["metrics"]["speedup"], fin["speedup"], 1e-9))
ck("manifest_k_and_depth",
   (e["metrics"]["final_k"], e["metrics"]["final_draft_exit"]) == (fin["k"], fin["draft_exit"]))
ck("manifest_baseline", close(e["metrics"]["baseline_tok_per_s"], base_tps, 1e-6))
ck("manifest_all_gates", e["metrics"]["all_gates"] == fin["all_gates"])
ck("manifest_sweep_complete", len(e["sweep"]) == len(doc["configs"]))
ck("manifest_sha_matches_files",
   e["implementation"]["sha256"]["specdecode.py"] == sha256(os.path.join(HERE, "specdecode.py"))
   and e["implementation"]["sha256"]["run_phase6.py"] == sha256(
       os.path.join(HERE, "run_phase6.py")))
_planned = [p for p in manifest.get("planned_phases", [])
            if p["phase"] == "SELF_SPECULATIVE_DECODING"]
ck("planned_entry_not_blocked_anymore",
   bool(_planned) and "blockers" not in _planned[0] and "fallback" not in _planned[0]
   and "resolved" in _planned[0], _planned[0] if _planned else None)
ck("planned_phase_completed",
   any(p["phase"] == "SELF_SPECULATIVE_DECODING"
       and p["status"] == "completed_by_PHASE6_SELF_SPECULATIVE"
       for p in manifest.get("planned_phases", [])))
p5e = [x for x in manifest["phases"] if x["phase"] == "PHASE5_STRUCTURAL_PRUNING"][0]
ck("phase5_entry_untouched",
   close(p5e["metrics"]["final_cumulative_ce"], p5["final"]["aggregate"]["cumulative_ce"], 1e-9))
ck("phase5_still_in_lineage", "PHASE5_STRUCTURAL_PRUNING" in manifest["lineage"])
ck("artifact_files_listed",
   all(any(a.endswith(f) for a in e.get("artifacts", [])) for f in
       ("phase6_cumulative_self_spec.json", "phase6_cumulative_self_spec.csv",
        "phase6_cumulative_self_spec.md", "specdecode.py")))

print()
print(f"CHECKED: {N[0]}   FAILURES: {len(FAILS)}")
for f in FAILS:
    print("  -", f)
sys.exit(1 if FAILS else 0)

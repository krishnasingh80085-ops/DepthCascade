"""Cross-check the Phase-3 deliverables: JSON, CSV, checkpoints, manifest, report."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


doc = json.load(open(os.path.join(OUT, "phase3_adaptive_depth.json"), encoding="utf-8"))
rows = list(csv.DictReader(open(os.path.join(OUT, "phase3_adaptive_depth.csv"), encoding="utf-8")))
runs = doc["runs"]
seeds = doc["seeds"]
check(doc["label"] == "algorithm validated — proxy", "artifact label")
check(doc["seed_count"] == len(seeds) == 4, f"seed_count={doc['seed_count']} seeds={seeds}")
check(seeds == [0, 1, 2, 3], "seeds 0-3 evaluated")
check(len(runs) == 8, f"runs={len(runs)} (2 conditions x 4 seeds)")

expected = sum(len(r["configs"]) for r in runs)
check(len(rows) == expected, f"csv rows={len(rows)} (expect {expected})")

mixed = [r for r in runs if r["condition"] == "P3_MIXED"]
nomix = [r for r in runs if r["condition"] == "P3_NOMIX"]
check(len(mixed) == len(nomix) == 4, f"mixed={len(mixed)} nomix={len(nomix)} runs")
check(all(len(r["configs"]) == 14 for r in mixed), "every mixed run carries all 14 configs")
check(all(len(r["configs"]) == 4 for r in nomix), "every aligned run carries the 4 ablation configs")
check(all("controller_cost" in r and "compute_distribution_matched" in r for r in mixed),
      "every mixed run carries controller cost and compute distribution")

# csv/JSON agreement on the newest seed
last = mixed[-1]
c0 = [x for x in last["configs"] if x["config"] == "A_d6"][0]
csvrow = [r for r in rows if r["condition"] == "P3_MIXED" and r["seed"] == str(last["seed"])
          and r["config"] == "A_d6"][0]
check(abs(float(csvrow["ce"]) - round(c0["ce"], 6)) < 1e-9,
      f"csv/JSON agree on A_d6 CE for seed {last['seed']} ({csvrow['ce']})")

# the adaptive path must actually save compute vs dense
for r in mixed:
    a6 = [c for c in r["configs"] if c["config"] == "A_d6"][0]
    b = [c for c in r["configs"] if c["config"] == "B_maxprob@3.5"][0]
    check(b["flop_fraction"] < 0.85, f"seed {r['seed']}: matched config saves FLOPs ({b['flop_fraction']})")
    check(b["mean_exit_depth"] < a6["mean_exit_depth"], f"seed {r['seed']}: exits earlier than depth 6")

# ---------------------------------------------------------------- seed dispersion
ss = doc["seed_statistics"]


def config_field(cond, name, key):
    out = {}
    for r in runs:
        if r["condition"] != cond:
            continue
        for c in r["configs"]:
            if c["config"] == name:
                out[r["seed"]] = c[key]
    return out


def config_ces(cond, name):
    return config_field(cond, name, "ce")


def near(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol


for name in ("A_d6", "A_lts", "B_maxprob@2.5", "B_maxprob@3.5", "B_maxprob@4.5",
             "C_learned@0.5", "C_stability@3.5", "D_seq@3.5", "E_perdepth@3.5"):
    m = config_ces("P3_MIXED", name)
    stored = ss[name]["P3_MIXED"]
    check(stored["seeds"] == sorted(m), f"{name}: statistics cover every mixed seed")
    check(all(near(a, b) for a, b in zip(stored["ce_per_seed"], [m[s] for s in sorted(m)])),
          f"{name}: stored per-seed CE equals the run records")
    mean = st.fmean(m.values())
    sd = st.stdev(list(m.values()))
    check(near(stored["ce_mean"], round(mean, 6)) and near(stored["ce_sd"], round(sd, 6)),
          f"{name}: stored CE mean/sd recompute ({mean:.4f} ± {sd:.4f})")
    check(stored["ce_sd"] > 0, f"{name}: seed sd is non-zero (n > 1)")

for name in ("A_d6", "A_lts", "B_maxprob@3.5", "C_learned@0.5"):
    m, n = config_ces("P3_MIXED", name), config_ces("P3_NOMIX", name)
    check(sorted(m) == sorted(n) == seeds, f"{name}: both conditions evaluated on all seeds")
    pd = ss[name]["paired_delta_mixed_minus_nomix"]
    deltas = [round(m[s] - n[s], 6) for s in seeds]
    check(all(near(a, b) for a, b in zip(pd["delta_per_seed"], deltas)),
          f"{name}: paired per-seed deltas recompute")
    mu, sd = st.fmean(deltas), st.stdev(deltas)
    sem = sd / math.sqrt(len(deltas))
    tcrit = 3.182  # two-sided 95%, df = 3
    check(near(pd["mean"], round(mu, 6)) and near(pd["sd"], round(sd, 6)),
          f"{name}: delta mean/sd recompute ({mu:+.4f} ± {sd:.4f})")
    check(near(pd["ci95_halfwidth"], round(tcrit * sem, 6))
          and near(pd["ci95"][0], round(mu - tcrit * sem, 6))
          and near(pd["ci95"][1], round(mu + tcrit * sem, 6)),
          f"{name}: t interval uses the right multipliers")
    check(pd["excludes_zero_at_95"] == (abs(mu) > tcrit * sem),
          f"{name}: 'excludes zero' matches its own interval")
    check(ss[name]["P3_MIXED"]["mean_exit_depth_sd"] >= 0
          and ss[name]["P3_NOMIX"]["mean_exit_depth_sd"] >= 0,
          f"{name}: exit-depth dispersion recorded")

    # the depth effect is the largest mixed-training result, so it needs a real interval
    pdd = ss[name]["paired_delta_depth_mixed_minus_nomix"]
    dm = config_field("P3_MIXED", name, "mean_exit_depth")
    dn = config_field("P3_NOMIX", name, "mean_exit_depth")
    dd = [round(dm[s] - dn[s], 6) for s in seeds]
    check(all(near(a, b) for a, b in zip(pdd["delta_per_seed"], dd)),
          f"{name}: paired depth deltas recompute")
    dmu, dsd = st.fmean(dd), st.stdev(dd)
    dsem = dsd / math.sqrt(len(dd))
    check(near(pdd["mean"], round(dmu, 4), 2e-4) and near(pdd["sd"], round(dsd, 4), 2e-4),
          f"{name}: depth delta mean/sd recompute ({dmu:+.2f} ± {dsd:.2f})")
    check(near(pdd["ci95"][0], round(dmu - 3.182 * dsem, 4), 2e-4)
          and near(pdd["ci95"][1], round(dmu + 3.182 * dsem, 4), 2e-4),
          f"{name}: depth interval uses the right multipliers")
    check(pdd["excludes_zero_at_95"] == (abs(dmu) > 3.182 * dsem),
          f"{name}: depth 'excludes zero' matches its own interval")

# ---------------------------------------------------------------- compute accounting
ca = doc["compute_accounting"]
check("analytic" in ca["flop_fraction_basis"], "artifact states the FLOP column is analytic")
for seed_key, v in ca["measured"].items():
    check(v["layer_stack_ms"] > 0 and v["layer_stack_masked_ms"] > 0,
          f"{seed_key}: layer-stack timings measured")
    check(abs(v["masked_over_unmasked"] - v["layer_stack_masked_ms"] / v["layer_stack_ms"]) < 2e-3,
          f"{seed_key}: masked/unmasked ratio recomputes ({v['masked_over_unmasked']})")
    check(v["mask_saves_wallclock"] == (v["layer_stack_masked_ms"] < 0.95 * v["layer_stack_ms"]),
          f"{seed_key}: 'mask saves wall-clock' matches its own numbers")
check(all(not v["mask_saves_wallclock"] for v in ca["measured"].values()),
      "masking a layer's output does not save the layer's work (>= 0.95x unmasked)")

# ---------------------------------------------------------------- evaluation noise
noise = doc["evaluation_noise"]
check(len(noise["dense_d6_per_seed"]) == len(seeds), "evaluation noise covers every seed")
for row in noise["dense_d6_per_seed"]:
    check(near(row["diff"], row["ce_val_a"] - row["ce_val_b"], 2e-6),
          f"seed {row['seed']}: stream-A/stream-B difference recomputes")
    check(row["ce_val_a"] != row["ce_val_b"],
          f"seed {row['seed']}: the two streams are not the same measurement")
diffs = [r["diff"] for r in noise["dense_d6_per_seed"]]
check(near(noise["diff_sd"], round(st.stdev(diffs), 6)), "evaluation-noise sd recomputes")
check(near(noise["single_stream_noise_sd"], round(st.stdev(diffs) / math.sqrt(2), 6)),
      "single-stream noise is diff/root-2")
check(0 < noise["single_stream_noise_sd"] < noise["between_seed_ce_sd"],
      f"measurement noise {noise['single_stream_noise_sd']:.4f} is below between-seed sd "
      f"{noise['between_seed_ce_sd']:.4f}")
check(len(noise["matched_config_per_seed"]) == len(seeds), "matched config scored on both streams")
check(all(near(r["diff"], r["ce_val_a"] - r["ce_val_b"], 2e-6)
          for r in noise["matched_config_per_seed"]), "matched-config stream differences recompute")

# ---------------------------------------------------------------- per-depth fit
mixed_by_seed = {r["seed"]: r for r in mixed}
e_rows = {r["seed"]: [c for c in r["configs"] if c["config"] == "E_perdepth@3.5"][0] for r in mixed}
check(set(e_rows) == set(seeds), "per-depth config present for every seed")
for seed, e in e_rows.items():
    check(set(e["taus"]) == {"2", "4"}, f"seed {seed}: a threshold is fitted for each early exit")
    check(abs(e["calibrated_f2_on_holdout"] - e["selected_shallow_share"]) <= 0.05,
          f"seed {seed}: shallow threshold hits its own target, the exit share "
          f"({e['calibrated_f2_on_holdout']} vs {e['selected_shallow_share']})")
    check(abs(e["calibrated_f4_on_holdout"] - e["target_f4"]) <= 0.05,
          f"seed {seed}: depth-4 threshold hits its own target, the depth-4 exit share "
          f"({e['calibrated_f4_on_holdout']} vs {e['target_f4']})")
    check(abs(e["calibrated_depth_on_holdout"] - e["target_depth"]) <= 0.05,
          f"seed {seed}: per-depth fit hits the mean-depth target on the held-out stream "
          f"({e['calibrated_depth_on_holdout']} vs {e['target_depth']})")
    check(e["selected_shallow_share"] + e["calibrated_f4_on_holdout"] <= 1.0 + 1e-6,
          f"seed {seed}: the two fitted shares leave a valid final-exit share")
    check(0.0 < e["taus"]["2"] < 1.0 and 0.0 < e["taus"]["4"] < 1.0,
          f"seed {seed}: both fitted thresholds are interior")
    pooled = [c for c in mixed_by_seed[seed]["configs"] if c["config"] == "B_maxprob@3.5"][0]
    check(abs(e["mean_exit_depth"] - pooled["mean_exit_depth"]) <= 0.2,
          f"seed {seed}: per-depth vs pooled compared at matched depth "
          f"({e['mean_exit_depth']} vs {pooled['mean_exit_depth']})")

# ---------------------------------------------------------------- checkpoints
ck = json.load(open(os.path.join(HERE, "phase3_cumulative_checkpoint.json"), encoding="utf-8"))
check(len(ck["checkpoints"]) == 4, f"cumulative checkpoints: {len(ck['checkpoints'])} (4 seeds)")
art_perdepth = {r["seed"]: e_rows[r["seed"]]["ce"] for r in mixed}
for c in ck["checkpoints"]:
    p = os.path.join(OUT, c["path"])
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    check(h == c["sha256"], f"sha256 {c['path']}")
    check(c["max_abs_diff"] <= 1e-4, f"reload reproduction {c['path']} (diff {c['max_abs_diff']:g})")
    check(c.get("reload_reproduces_perdepth_ce") is True,
          f"seed {c['seed']}: per-depth CE reproduced from its recorded thresholds")
    check(abs(c["perdepth_ce"] - art_perdepth[c["seed"]]) <= 1e-4,
          f"seed {c['seed']}: checkpoint per-depth CE matches the artifact ({c['perdepth_ce']})")
check(sorted(c["seed"] for c in ck["checkpoints"]) == seeds, "one cumulative checkpoint per seed")

# ---------------------------------------------------------------- AR tests, entry audit
ar = json.load(open(os.path.join(HERE, "phase3_ar_tests.json"), encoding="utf-8"))
check(ar["verdict"] == "PASS" and not ar["failures"], f"AR tests pass ({len(ar['failures'])} failures)")
check(ar["T2_adaptive_cache_vs_batched"]["max_abs_readout_diff"] < 1e-3,
      "cached decode reproduces the batched adaptive forward")
check(ar["T3_copied_state"]["max_state_drift_after_exit"] < 1e-6, "copied-state semantics hold")

ea = json.load(open(os.path.join(HERE, "phase3_entry_audit.json"), encoding="utf-8"))
check(ea["verdict"] == "PASS", "entry audit PASS")

# the new seeds' lineage parents must exist and be finite
ext_path = os.path.join(HERE, "phase3_seed_extension.json")
if os.path.exists(ext_path):
    ext = json.load(open(ext_path, encoding="utf-8"))
    check([r["seed"] for r in ext["records"]] == [2, 3], "seed extension covers seeds 2,3")
    for r in ext["records"]:
        for part in ("phase1", "phase2"):
            p = os.path.join(OUT, r[part]["path"])
            check(os.path.exists(p) and os.path.getsize(p) > 0,
                  f"seed {r['seed']} {part} parent exists")
            check(math.isfinite(r[part]["dense_d6_ce"]) and r[part]["dense_d6_ce"] < 2.0,
                  f"seed {r['seed']} {part} parent converges (d6 CE {r[part]['dense_d6_ce']})")
    check(doc.get("seed_lineage", {}).get("source") == "phase3/phase3_seed_extension.json",
          "artifact points at the seed-lineage record")

# ---------------------------------------------------------------- manifest
man = json.load(open(os.path.join(OUT, "cumulative_manifest.json"), encoding="utf-8"))
check(man["lineage"][-1] == "PHASE3_ADAPTIVE_DEPTH", "manifest lineage ends at Phase 3")
ph = [x for x in man["phases"] if x["phase"] == "PHASE3_ADAPTIVE_DEPTH"]
check(len(ph) == 1 and ph[0]["parent"] == "PHASE2_CUMULATIVE_TOKEN_SKIP", "manifest Phase-3 entry + parent")
check(ph[0]["checkpoint"]["params_exit_head"] == 258, "manifest records 258 exit-head params")
check(ph[0]["configuration"]["seeds"] == seeds, "manifest lists every seed")
check(ph[0]["checkpoint"]["seed_count"] == 4, "manifest records four cumulative checkpoints")
ab = ph[0]["mixed_training_ablation"]["B_maxprob@3.5"]
check(ab["mixed_ce_per_seed"] == ss["B_maxprob@3.5"]["P3_MIXED"]["ce_per_seed"],
      "manifest carries per-seed mixed CE")
check(ab["nomix_ce_per_seed"] == ss["B_maxprob@3.5"]["P3_NOMIX"]["ce_per_seed"],
      "manifest carries per-seed aligned CE")
check(ab["delta_ci95"] == ss["B_maxprob@3.5"]["paired_delta_mixed_minus_nomix"]["ci95"],
      "manifest carries the paired 95% interval")
check(abs(ab["delta_sd"] - ss["B_maxprob@3.5"]["paired_delta_mixed_minus_nomix"]["sd"]) < 1e-9,
      "manifest carries the delta sd")
check(ph[0]["benchmark"]["A_d6"]["ce_sd"] == ss["A_d6"]["P3_MIXED"]["ce_sd"],
      "manifest benchmark cells carry seed sd")
check(all(ph[0]["per_depth_thresholds"][f"seed{seed}"]["taus"] == e_rows[seed]["taus"]
          and ph[0]["per_depth_thresholds"][f"seed{seed}"]["calibrated_f4_on_holdout"]
          == e_rows[seed]["calibrated_f4_on_holdout"] for seed in seeds),
      "manifest carries the fitted per-depth thresholds")
check(ph[0]["compute_accounting"]["mask_saves_wallclock"] is False,
      "manifest records that the execute mask saves no wall-clock")
check(ph[0]["compute_accounting"]["measured_per_seed"] == ca["measured"],
      "manifest carries the measured layer-stack timings")
check("flop_fraction_is_modelled_not_measured" in ph[0]["failure_flags"],
      "manifest flags the modelled FLOP column")
check(ph[0]["evaluation_noise"]["single_stream_noise_sd"] == noise["single_stream_noise_sd"],
      "manifest carries the evaluation-noise estimate")

# ---------------------------------------------------------------- report
md = open(os.path.join(OUT, "phase3_adaptive_depth.md"), encoding="utf-8").read()
# the report uses a typographic minus in prose and tables; compare on plain ASCII
md_num = md.replace("\u2212", "-").replace("\u2013", "-")
for text in ("Entry validation", "variable-depth", "mixed training", "CALM", "controller cost",
             "known failure modes", "Phase 4", "Reproduction", "not measured", "seed dispersion",
             "95% CI", "seeds 0–3", "modelled (analytic)", "measurement noise",
             "per-depth thresholds", "disjoint"):
    check(text.lower() in md.lower(), f"report section: {text}")

# the numbers the report quotes are seed means; they must come from the artifact
for name in ("A_d6", "B_maxprob@3.5", "B_maxprob@4.5", "A_lts", "C_stability@3.5", "D_seq@3.5",
             "E_perdepth@3.5"):
    v = ss[name]["P3_MIXED"]["ce_mean"]
    check(f"{v:.4f}" in md_num, f"report quotes {name} CE {v:.4f}")
    check(f"{ss[name]['P3_MIXED']['ce_sd']:.4f}" in md_num,
          f"report quotes {name} CE sd {ss[name]['P3_MIXED']['ce_sd']:.4f}")
sk = st.fmean([c["token_skip_rate"] for r in mixed for c in r["configs"] if c["config"] == "C_stability@3.5"])
check(f"{100 * sk:.1f}" in md_num, f"report quotes stability skip {100 * sk:.1f}%")

# the ablation table must show every per-seed value it claims to show
for name in ("A_d6", "A_lts", "B_maxprob@3.5", "C_learned@0.5"):
    for cond in ("P3_MIXED", "P3_NOMIX"):
        for v in ss[name][cond]["ce_per_seed"]:
            check(f"{v:.4f}" in md_num, f"report shows {name} {cond} per-seed {v:.4f}")
    pd = ss[name]["paired_delta_mixed_minus_nomix"]
    check(f"{pd['mean']:+.4f}" in md_num, f"report shows {name} delta {pd['mean']:+.4f}")
    check(f"{pd['sd']:.4f}" in md_num, f"report shows {name} delta sd {pd['sd']:.4f}")
    check(f"{pd['ci95'][0]:+.4f}" in md_num and f"{pd['ci95'][1]:+.4f}" in md_num,
          f"report shows {name} 95% interval")

# memory is measured, not asserted
mem = json.load(open(os.path.join(HERE, "phase3_memory.json"), encoding="utf-8"))
check(mem["after_load_rss_mib"] > 0 and mem["paths"]["dense_d6"]["rss_mib"] > 0,
      "memory probe returned non-zero RSS")
check(mem["vram_mib"] == 0.0 and "no CUDA device" in mem["vram_note"], "VRAM recorded as absent, not measured")
check(f"{mem['after_load_rss_mib']:.1f}" in md, f"report quotes measured load RSS {mem['after_load_rss_mib']:.1f}")
check(ph[0]["memory_measured"]["vram_mib"] == 0.0, "manifest carries the memory block")

print()
print("FAILURES:", len(fails))
sys.exit(1 if fails else 0)

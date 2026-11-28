"""Assemble Phase 2 deliverables from the raw run, with recomputed agreement metrics."""

import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "phase2_raw.json"
FIX = HERE / "phase2_instr_fix.json"
GATE4 = HERE / "gate4_exit_results.json"

raw = json.loads(RAW.read_text(encoding="utf-8"))
fix = json.loads(FIX.read_text(encoding="utf-8")) if FIX.exists() else {}

DEPTHS = raw["depths"]
STRATA = raw["strata"]
ppl = raw["exact_perplexity"]
for d in DEPTHS:
    if fix.get(str(d)):
        ppl[str(d)]["instructions"] = fix[str(d)]

# ---- recompute agreement / divergence from stored per-position data -------------
seqs = raw["_seqs"]
ref = seqs.get("d24_seqs") or []


def recompute(d):
    ss = seqs.get(f"d{d}_seqs") or []
    pos = agree = 0
    first_div, margins, t1 = [], [], []
    n_scored = 0
    for a, b in zip(ss, ref):
        k_first = None
        for k, (ta, tb) in enumerate(zip(a["top_ids"], b["top_ids"])):
            if not ta or not tb:
                continue
            pos += 1
            if ta[0] == tb[0]:
                agree += 1
            elif k_first is None:
                k_first = k
        if a["top_ids"]:
            n_scored += 1
            first_div.append(k_first)
        margins += [m for m in a["margins"] if m is not None]
        t1 += [1 if (tl and tl[0] == t) else 0
               for tl, t in zip(a["top_ids"], a["truth"])]
    diverged = [x for x in first_div if x is not None]
    return {
        "positions_scored": pos,
        "sequences": n_scored,
        "top1_acc": round(sum(t1) / len(t1), 4) if t1 else None,
        "top5_acc": None,  # filled from raw (top-5 membership)
        "agreement_with_full": round(agree / pos, 4) if pos else None,
        "first_divergence_rate": round(len(diverged) / n_scored, 4) if n_scored else None,
        "mean_first_divergence_pos": round(statistics.fmean(diverged), 2) if diverged else None,
        "mean_logit_margin": round(statistics.fmean(margins), 4) if margins else None,
    }


topk = {}
for d in DEPTHS:
    r = recompute(d)
    r["top5_acc"] = (raw["topk_stats"].get(str(d)) or {}).get("top5_acc")
    topk[d] = r

# ---- product behaviour measured in Gate 4 on the same model --------------------
g4 = {}
if GATE4.exists():
    g = json.loads(GATE4.read_text(encoding="utf-8"))
    for row in g["grid"]:
        d = row["exit_depth"]
        if d in DEPTHS:
            g4[d] = {"instr_pass": row["instr_pass"], "instr_n": row["instr_n"],
                     "tool_name_pass": row["tool_name_pass"], "tool_arg_pass": row["tool_arg_pass"],
                     "tool_n": row["tool_n"],
                     "malformed_tool_rate": round(1 - row["tool_name_pass"] / row["tool_n"], 3),
                     "quantization": "Q4_K_M"}

_full = [ppl["24"][s]["perplexity"] for s in STRATA if ppl["24"].get(s, {}).get("perplexity")]
base_ppl = math.exp(statistics.fmean([math.log(p) for p in _full]))  # geomean, matching ppl_geomean
mb = raw["microbench"]
base_lat = mb["24"]["total_ms_median"]

rows = []
for d in DEPTHS:
    st = [ppl[str(d)][s] for s in STRATA if ppl[str(d)].get(s, {}).get("perplexity")]
    ppls = [x["perplexity"] for x in st]
    ces = [math.log(p) for p in ppls]
    row = {
        "exit_depth": d,
        "depth_pct": round(100 * d / 24, 1),
        "layers_executed": d,
        "theoretical_flops_removed_pct": round(100 * (24 - d) / 24, 1),
        "strata_measured": len(ppls),
        "ppl_geomean": round(math.exp(statistics.fmean(ces)), 4),
        "ce_geomean": round(statistics.fmean(ces), 4),
        "ppl_natural_language": ppl[str(d)]["natural_language"].get("perplexity"),
        "ppl_code": ppl[str(d)]["code"].get("perplexity"),
        "ppl_instructions": (ppl[str(d)]["instructions"] or {}).get("perplexity"),
        "ppl_tool_calls": ppl[str(d)]["tool_calls"].get("perplexity"),
        "ppl_vs_full_factor": round(math.exp(statistics.fmean(ces)) / base_ppl, 2),
        "top1_acc": topk[d]["top1_acc"],
        "top5_acc": topk[d]["top5_acc"],
        "agreement_with_full": topk[d]["agreement_with_full"],
        "first_divergence_rate": topk[d]["first_divergence_rate"],
        "mean_first_divergence_pos": topk[d]["mean_first_divergence_pos"],
        "mean_logit_margin": topk[d]["mean_logit_margin"],
        "positions_scored": topk[d]["positions_scored"],
        "ttft_ms_median": mb[str(d)]["ttft_ms_median"],
        "ttft_ms_p95": mb[str(d)]["ttft_ms_p95"],
        "decode_tok_s": mb[str(d)]["tok_s_median"],
        "total_ms_median": mb[str(d)]["total_ms_median"],
        "total_ms_p95": mb[str(d)]["total_ms_p95"],
        "latency_gain_vs_full": round(base_lat / mb[str(d)]["total_ms_median"], 2),
        "decode_gain_vs_full": round(mb["24"]["tok_s_median"] / mb[str(d)]["tok_s_median"], 2),
        "instr_pass": g4.get(d, {}).get("instr_pass"),
        "instr_n": g4.get(d, {}).get("instr_n"),
        "tool_name_pass": g4.get(d, {}).get("tool_name_pass"),
        "tool_arg_pass": g4.get(d, {}).get("tool_arg_pass"),
        "tool_n": g4.get(d, {}).get("tool_n"),
        "malformed_tool_rate": g4.get(d, {}).get("malformed_tool_rate"),
        "quantization_lm": ppl[str(d)]["quantization"],
        "quantization_product": g4.get(d, {}).get("quantization"),
    }
    rows.append(row)

doc = {
    "artifact": "Phase 2 - intermediate predictive behaviour of LFM3-Omni-2B before LayerSkip training",
    "date": "2026-11-22",
    "training_performed": "none",
    "weights_modified": "none",
    "method": {
        "hidden_state_to_logits": "For each depth D, a GGUF truncated to D blocks is a genuine D-layer graph whose output is the model's own output_norm followed by the tied LM head. Truncation fidelity was verified in Gate 2 (287/287 tensors byte-identical at D=24, PPL 20.5016 == source). No new heads, no reimplementation.",
        "cross_entropy": "llama-perplexity, full vocabulary, -c 512, F16 models",
        "topk": "teacher-forced next-token distributions via /completion with token-array prompts (prompt = ids[:i+1], n_predict=1, n_probs=5, cache_prompt), truth = ids[i+1]",
        "product_behaviour": "imported from Gate 4, measured on Q4_K_M on the same machine (F16 not used for product prompts because F16 decode is offload-bound)",
    },
    "hardware": {
        "gpu": "RTX 3050 A Laptop 4094 MiB",
        "peak_vram_during_run_mib": raw["monitor"]["peak_vram_mib"],
        "peak_vram_pct_of_total": round(100 * raw["monitor"]["peak_vram_mib"] / 4094, 1),
        "min_ram_available_gib": raw["monitor"]["min_ram_available_gib"],
        "ram_floor_gib": 1.5,
        "memory_abort_triggered": raw["monitor"]["min_ram_available_gib"] < 1.5,
        "backend": raw["backend"],
        "quantization_lm_metrics": "F16",
    },
    "evaluation_set": {
        "strata": STRATA,
        "sequences_for_topk": raw["n_seq"],
        "tokens_per_sequence": raw["seq_tokens"],
        "strata_source": "natural_language = models/corpus_big.txt; code, instructions, tool_calls = synthetic files in phase2_corpus/",
        "note": "the repository corpus is encyclopedic prose only, so three strata had to be authored; synthetic strata are more predictable than prose and their absolute perplexities are not comparable across strata, only across depths",
        "microbench": {"prompts": 16, "prompt_tokens": 128, "gen_tokens": 32,
                       "warmup": 2, "measured_reps": 5, "runs_per_depth": 40},
    },
    "depth_grid": rows,
    "product_behaviour_measured_on_q4": g4,
    "findings": {},
    "budget": {"elapsed_s": raw["elapsed_s"], "target_min": 20, "hard_max_min": 30,
               "within_target": raw["elapsed_s"] <= 1200},
}
json.dump(doc, open(HERE / "phase2_target_exit_baseline.json", "w", encoding="utf-8"), indent=2)

cols = ["exit_depth", "depth_pct", "layers_executed", "theoretical_flops_removed_pct",
        "ppl_geomean", "ppl_vs_full_factor", "ppl_natural_language", "ppl_code",
        "ppl_instructions", "ppl_tool_calls", "top1_acc", "top5_acc",
        "agreement_with_full", "first_divergence_rate", "mean_first_divergence_pos",
        "mean_logit_margin", "positions_scored", "ttft_ms_median", "ttft_ms_p95",
        "decode_tok_s", "total_ms_median", "total_ms_p95", "latency_gain_vs_full",
        "decode_gain_vs_full", "instr_pass", "instr_n", "tool_name_pass", "tool_arg_pass",
        "tool_n", "malformed_tool_rate", "quantization_lm", "quantization_product"]
with open(HERE / "phase2_target_exit_baseline.csv", "w", encoding="utf-8", newline="") as f:
    f.write(",".join(cols) + "\n")
    for r in rows:
        f.write(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")

print("wrote json + csv")
for r in rows:
    print("D=%-2d %5.1f%% ppl_geo=%12.2f (x%9.1f) top1=%.3f top5=%.3f agree=%.3f ttft=%6.1f tok/s=%6.2f lat=%7.1f gain=%.2f" % (
        r["exit_depth"], r["depth_pct"], r["ppl_geomean"], r["ppl_vs_full_factor"],
        r["top1_acc"] or 0, r["top5_acc"] or 0, r["agreement_with_full"] or 0,
        r["ttft_ms_median"], r["decode_tok_s"], r["total_ms_median"], r["latency_gain_vs_full"]))

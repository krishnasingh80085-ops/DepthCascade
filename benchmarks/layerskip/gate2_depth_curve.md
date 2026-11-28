# LayerSkip — Gate 2 (Recovery): Measured Depth Curve

**Auditor:** Buffy (Freebuff) · **Date:** 2026-11-22
**Question:** does this model have a usable early-exit region — does quality hold up at depths that are actually faster?
**Artifacts:** `gate2_depth_curve.{json,csv,md}`, `plots/*.svg` (4), plus the instrumentation
**Hardware:** RTX 3050 A Laptop 4094 MiB · llama.cpp build 12584 · `-ngl 99` fixed for every depth

---

## Verdict

# ✅ PASS WITH WARNINGS

The curve now exists, is reproducible, and rests on a fidelity proof. **The measurement objective
is met.** The warnings concern method (below), not the numbers.

**And the answer to the research question is negative:**

> **There is no usable early-exit region in this model.** The depths that are meaningfully
> faster are 428×–34,956× worse in perplexity; the depths that are within 12× of full quality
> are **not faster at all**. LayerSkip early exit, on this model as it stands, is not worth
> pursuing on the strength of its speed.

This is the paper's untrained-baseline case, and the paper says the same thing: LayerSkip's
training recipe exists precisely because the pretrained model does not route information early.

---

## 1. Why the previous attempt failed

The backend is **binaries only** — the directory has `llama-*.exe`, `ggml-*.dll`, `cudart64_12.dll`
and **zero** `.h/.cpp/.cu/CMakeLists` files. There is no source to patch, and rebuilding
llama.cpp with CUDA is out of scope for this gate. The binaries expose no per-layer hidden state
and no exit-depth flag.

## 2. What was added instead — and why it is not a proxy

**Method: GGUF layer truncation.** A derived GGUF keeps blocks `0..D-1`, sets
`<arch>.block_count = D`, and copies every retained tensor byte-for-byte. `llama.cpp` then
builds a **genuinely D-layer graph**: embed → D blocks → final `output_norm` → tied head.

The engine really stops at depth D. Nothing is computed and discarded, so the latency is true
early-exit latency — not a full forward wearing a costume, and not offload in disguise. `-ngl`
stays at 99 for every row.

Three new files, no source modifications:

| File | Role |
|---|---|
| `gguf_truncate.py` | writes the D-layer GGUF; slices per-layer metadata arrays; verifies tensors |
| `run_depth_sweep.py` | per depth: build → verify → PPL → VRAM sampling → throughput |
| `make_gate2_artifacts.py` | merged CSV/JSON + the four SVG plots (no plotting deps available) |

## 3. Where intermediate state is exposed, and how the head is reused

There is no capture hook — **the truncated model's final `output_norm` is applied to the hidden
state after block `D-1`**, which is exactly what an early exit at D does. So:

- **Normalization:** the model's own `output_norm` (RMSNorm, 2048), unchanged — not an invented intermediate norm.
- **Head:** the model's own tied `token_embd` (128000 × 2048). **No second head is built**; the derived file references the same tensor.
- **No duplicated vocabulary matrix**, no new parameters, no dequantization.

## 4. Numerical validation — the fidelity proof

Truncating to **D = 24** must reproduce the source model. It does:

| Check | Result |
|---|---|
| Tensors surviving | 287 / 287 |
| Byte-identical (SHA-256 per tensor) | **287, 0 mismatches** |
| PPL, derived D=24 | **20.5016 ± 1.0761** |
| PPL, original F16 | **20.5016 ± 1.0761** |
| Per-chunk PPL sequence | **identical**: 10.4869, 15.7329, …, 20.5016 |

This is the `#16` numerical validation for the *writer*. A second, independent check has to be
stated honestly: **at intermediate depths there is no second path to cross-check against**,
because the early-exit model *is* the derived model. That is a structural property of this
method, and it is why the D=24 proof matters — it establishes that the writer changes nothing
except the number of blocks.

## 5. The measured curve

Evaluation: 40 000-char slice of `models/corpus_big.txt`, `-c 512`, 16 chunks, `-ngl 99`,
constant across every row. Quality = perplexity; speed = `llama-bench` (pp128 / tg32 / 3 reps).

| Exit depth | % depth | PPL (F16) | PPL (Q4) | ΔPPL vs full | PPL change | pp128 tok/s | ×  | tg32 tok/s | ×  | VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 20.8 % | 753 471.67 | 742 925.31 | +742 904.06 | **+3 495 838 %** | 13 574.1 | 3.50× | 178.76 | 2.31× | 1132 MiB |
| 8 | 33.3 % | 234 140.71 | 220 352.88 | +220 331.63 | +1 036 801 % | 8 303.9 | 2.14× | 134.08 | 1.73× | 1232 MiB |
| 12 | 50.0 % | 66 605.65 | 62 907.42 | +62 886.17 | +295 920 % | 6 964.5 | 1.79× | 127.18 | 1.64× | 1355 MiB |
| 16 | 66.7 % | 8 296.65 | 9 100.38 | +9 079.13 | +42 723 % | 5 199.6 | 1.34× | 108.96 | 1.41× | 1499 MiB |
| 20 | 83.3 % | 2 914.09 | 2 730.74 | +2 709.49 | +12 750 % | 3 703.4 | **0.95×** | 79.51 | **1.03×** | 1668 MiB |
| 22 | 91.7 % | — | 870.30 | +849.05 | +3 995 % | 3 907.3 | 1.01× | 83.35 | 1.08× | 1725 MiB |
| 23 | 95.8 % | — | 264.23 | +242.98 | +1 143 % | 3 600.4 | 0.93× | 80.32 | 1.04× | 1764 MiB |
| **24** | **100 %** | **20.50** | **21.25** | 0 | 0 % | 3 882.3 | 1.00× | 77.47 | 1.00× | 1799 MiB |

Speedup columns are quoted against depth 24 on **Q4_K_M**, the run where every depth stays
GPU-resident. Plots: `plots/ppl_vs_depth.svg`, `plots/toks_vs_depth.svg`,
`plots/speedup_vs_depth.svg`, `plots/ppl_degradation_vs_depth.svg`.

**Cross-quantization check:** F16 and Q4_K_M agree within ±10 % at every depth, so the shape of
the curve is a property of *depth*, not of quantization.

## 6. Is there a usable exit region?

Three separate facts, all pointing the same way:

1. **Quality collapses.** Only depth 24 lands within 2× of full quality (depth 23 is **12.4× worse**). The final block alone accounts for a 12× perplexity improvement.
2. **Speedup saturates early.** Prefill is 3.50× faster at depth 5, 1.79× at 12, 1.34× at 16 — and then **0.95× at 20**. Removing blocks below ~20 buys nothing, because at these sizes the runtime is bandwidth- and kernel-bound, not FLOP-bound.
3. **The two sets do not intersect.** The fast depths (5–16) are 428×–34,956× worse; the acceptable depths (20–24) are not faster.

> Even a *perfect* LayerSkip training run would have to recover quality at depth ≤16 to earn a
> ≥1.3× speedup — and that is 428× of perplexity away, with 2× more layers removed than the
> paper's typical exit point. The honest reading: **this model is not a promising early-exit
> target at 24 layers on this hardware.**

## 7. Architectural constraint discovered

`lfm3.attention.head_count_kv = (0,0,4,0,4,…)` and
`lfm3.attention.sliding_window_pattern = (F,F,F,F,T,F,F,F,T,…)` — the 0s are the 13 short-conv
blocks, and SWA is enabled only at layers **4, 8, 12, 16, 20**. The loader **rejects any model
with no sliding-window layer**, so depths 0–4 are inadmissible in this backend; depth 5 is the
shallowest loadable exit. Both per-layer arrays must be sliced with `block_count` or the model
fails to load — that was the first two failures of this gate, and both are now handled.

## 8. Performance validation (instrumentation contamination)

| Arm | How | Overhead |
|---|---|---|
| A. normal inference | original GGUF | — |
| B. derived D=24 | byte-identical model, separate file | **none by construction** (287/287 tensors identical, PPL identical) |
| C. true early exit | truncated D<24 | is the measurement |

There is **no capture instrumentation**, so there is no capture overhead to subtract — the
weakness that would normally afflict this experiment is absent by design.

## 9. Hardware configuration (constant across all depths)

GPU RTX 3050 A Laptop 4094 MiB · driver 610.47 · backend llama.cpp build 12584 (CUDA,
`ggml-cuda.dll`) · `-ngl 99` · `-fa on` (bench) · `-c 512` (perplexity) · F16 and Q4_K_M as
labelled, never mixed within a sweep · corpus `eval_slice_40k.txt`, 16 chunks · pp128 / tg32 / 3 reps.

**One confound, disclosed:** the F16 sweep's *latency* is unusable as a depth signal — at D=24
the 3.22 GiB model no longer fits beside the KV cache (VRAM 3763/4094) and prefill drops to
644.7 tok/s versus 2792.5 at D=20. That cliff is **offload, not depth**. The latency table
therefore uses Q4_K_M, where VRAM stays at 1132–1799 MiB and residency is constant. This is
exactly the failure mode the brief forbids, and it was caught and removed rather than reported.

## 10. Warnings against this result

- **Method differs from a true in-engine early exit.** Truncation rebuilds the graph rather than interrupting it; equivalent in arithmetic, but it does not exercise a real exit path (and cannot, without source).
- **No independent cross-check at intermediate depth** — only the D=24 fidelity proof.
- **Small evaluation:** 16 chunks × 512 ctx on a 40 k-char slice of one corpus. Good enough for a curve of this shape (differences span 4.5 orders of magnitude), **not** enough to resolve differences under ~10 %.
- **Quality only:** no top-k, agreement or product metrics per depth; tool-calling behaviour at depth is unmeasured.
- **Speedup is throughput-only** on synthetic prompts; no real application workload.

## 11. What would change the conclusion

A model whose intermediate layers already compute useful representations — i.e. one trained with
this recipe. That is Gate 3's job, and this curve is the baseline it must beat: **depth 20 must
go from 12 750 % worse to ≈0 % without losing the 1.03× decode speed it already has** (which is
to say: the speedup must be *created* at depths where it currently does not exist).

---

## Summary

| | |
|---|---|
| Depth curve measured | **yes** — 8 depths, two quantizations |
| Fidelity proof (D=24 ≡ original) | 287/287 tensors, PPL identical to 4 dp |
| Full-depth baseline | PPL 20.5016 (F16) / 21.2511 (Q4), 3882 pp128, 77.47 tg32 |
| Usable exit region | **none** (only depth 24 within 2×) |
| Real speedup at usable quality | **0×** |
| Fastest depth | 5 (3.50× prefill, 2.31× decode) at 3.5 M % worse PPL |
| Plots | 4 SVG |
| Verdict | **PASS WITH WARNINGS** — measured, reproducible; **early exit not promising** |

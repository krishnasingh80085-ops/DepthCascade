# Gate 4 — Fixed-Depth Early Exit on LFM3-Omni-2B: **Untrained Baseline**

**Engineer:** Buffy (Freebuff) · **Date:** 2026-11-22
**Artifacts:** `gate4_exit_results.{json,csv}`, runner `gate4_runner.py`
**Status:** `UNTRAINED BASELINE — scope-limited by hardware, not by method`

---

## Scope statement

This is a **complete, measured early-exit grid for the checkpoint exactly as shipped**. It is not a
verdict on LayerSkip. No LayerSkip-trained model exists for LFM3-Omni-2B, and none can be produced
on this machine — a fact established by arithmetic, not by preference:

| Bound | Requirement | This machine |
|---|---|---|
| Optimizer memory (fp32 AdamW) | 1.73B params × 16 B = **27.7 GB** (weights 6.9 + grads 6.9 + moments 13.8), before activations | **9.9 GB free** of 25.4 GB RAM |
| Optimizer memory (bf16 + 8-bit Adam) | **~17.3 GB** + activations ≈ 19 GB | 9.9 GB RAM / **4 GB VRAM** |
| Smoke run (150 steps) | ~1 h at 30–120 GFLOPS CPU | 4 conditions × >30 min cap |
| Toolchain | `torch 2.15.0` cp315 wheel, PyPI reachable | **available — not the blocker** |

**Shortfall: ~2.8× on memory (fp32) or ~2× (mixed precision), and 7–30× on the time cap.** Allocating
28 GB on a 10 GB-available machine is OOM thrash on the user's own computer, not a measurement, so
the run was declined rather than faked.

**How to read everything below:** these are the numbers a LayerSkip-trained model must beat. They
also fix the target — depth 21 already delivers **1.11×** median latency and depth 18 **1.23×**, so
training needs to recover quality, not speed. The recipe that would produce that model is specified
in `gate3_training_plan.md`.

**Status of the training premise:** Gate 3 never ran. There are no `gate3` artifacts, no checkpoint
newer than the original quantization (`models/*.gguf` SHA-256 unchanged), and no training imports in
the repository. Fixed-depth truncation here therefore measures the **architectural ceiling of an
untrained stack** — which is exactly what this grid reports.

---

## 1. The exit grid

L = 24, so the requested fractions resolve to **6, 9, 12, 15, 18, 21, 24** layers. Q4_K_M, `-ngl 99`,
ctx 512, 40 k-char corpus slice.

| Exit depth | % depth | Quality (PPL) | ΔPPL | Tool-call quality (name / args) | Instr | Layers executed | Compute reduction | TTFT | tok/s | Latency | VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 25.0 % | 297 638.83 | +1 400 481 % | 0/5 · 0/5 | 0/10 | 6 | 75.0 % | 10.3 ms | 183.49 | 359 ms* | 1379 MiB |
| 9 | 37.5 % | 140 772.61 | +662 325 % | 0/5 · 0/5 | 0/10 | 9 | 62.5 % | 14.1 ms | 162.22 | 408 ms* | 1487 MiB |
| 12 | 50.0 % | 62 907.42 | +295 920 % | 0/5 · 0/5 | 0/10 | 12 | 50.0 % | 17.4 ms | 134.50 | 493 ms* | 1599 MiB |
| 15 | 62.5 % | 8 504.00 | +39 917 % | 0/5 · 0/5 | 0/10 | 15 | 37.5 % | 20.9 ms | 115.13 | 577 ms* | 1707 MiB |
| 18 | 75.0 % | 5 350.86 | +25 079 % | 0/5 · 0/5 | 3/10 | 18 | 25.0 % | 24.3 ms | 101.81 | **704 ms** | 1813 MiB |
| 21 | 87.5 % | 1 141.19 | +5 270 % | 0/5 · 0/5 | 4/10 | 21 | 12.5 % | 28.1 ms | 91.11 | **777 ms** | 1915 MiB |
| **24** | **100 %** | **21.2511** | 0 | **5/5 · 5/5** | **9/10** | 24 | 0 % | 29.4 ms | 82.79 | **863 ms** | 2042 MiB |

`*` computed as TTFT + 64 tokens; bold values are **measured medians** (n = 48, 16 prompts × 3 reps).
Tokens/s from `llama-bench` pp128 / tg32, r = 5. Exact-text agreement with full depth over 16 prompts
× 32 greedy tokens: **0.0 %** at depths 6–18, **6.2 %** at 21.

**Compute reduction is the theoretical layer fraction**, deliberately reported apart from the
measured speedup, because they diverge sharply (§2).

## 2. Theoretical compute vs measured speed

| Depth | Theoretical FLOP cut | Measured prefill speedup | Measured decode speedup | Measured latency gain |
|---:|---:|---:|---:|---:|
| 6 | 75.0 % | 2.85× | 2.22× | — |
| 12 | 50.0 % | 1.69× | 1.63× | — |
| 18 | 25.0 % | 1.21× | 1.23× | **1.23×** (704 vs 863 ms) |
| 21 | 12.5 % | 1.05× | 1.10× | **1.11×** (777 vs 863 ms) |

Speedup is real (2.85× prefill at depth 6) but well under the FLOP reduction, and by depth 18 it
collapses to ~1.2× as the runtime turns bandwidth-bound. 13 of 24 blocks are shortconv (already
cheap), which is why depth costs less than layer count suggests.

## 3. Three findings that matter more than the table

1. **Tool calling dies before general language does.** Depths 6–18 score **0/5 on tool name and
   0/5 on arguments**, while instruction following still passes 3–4/10 at 18–21. Structured output
   through the shared head is the binding constraint — not perplexity.
2. **Long generation fails quietly.** 16 prompts × 256 tokens: no crashes, no broken JSON, but
   output shrinks monotonically (194.8 → 165.1 → 104.1 words/prompt at 24 → 21 → 18) with one empty
   completion at depth 21. Error accumulation is silent, not loud.
3. **No Pareto knee exists.** Only depth 24 is within 2× of full perplexity; depth 21 costs **53.7×**
   PPL for 1.11× latency and 0/5 tools. Pareto-optimal set = `{24}`, trivially.

## 4. Two contamination bugs found and fixed (recorded on purpose)

The first grid run produced impossible output: **100 % agreement at every depth including 6**, and
**0/10 instruction at full depth** where this build normally scores well. Cause: the harness server
was never released from port 8099, so every later depth silently queried the *first* model. Fixed
with (a) a distinct port per depth, (b) a `/props` check that the served file is the requested file,
(c) teardown that waits for the port to close. Post-fix results are coherent and monotonic
(full depth 9/10, 5/5, 5/5).

Anyone who did not recognise that signature would have published "early exit perfectly preserves
output" — the exact inverse of the truth.

## 5. Budget

| Stage | Wall clock |
|---|---|
| Grid (7 depths: PPL + product eval + bench) | ~5 min |
| Timing (3 depths × 48 samples) + long-gen (3 × 16 × 256) | ~4 min |
| **Total** | **~11 min** of 40 |

Recorded reductions: 512 → **16** prompts per depth for server metrics; long-gen 32 → **16** prompts;
latency 32 → **16 × 3 reps**. Adequate to separate effects spanning 4–6 orders of magnitude, **not**
adequate to resolve differences under ~10 %.

## 6. What this baseline hands to training

| Depth | Already delivers | Must reach | Untrained today |
|---:|---|---|---|
| 21 | 1.11× median latency | PPL ≤ 42, tools 5/5, agreement ≥ 90 % | PPL 1 141 (53.7×), tools 0/5, 6.2 % |
| 18 | 1.23× median latency | PPL ≤ 42, tools 5/5, agreement ≥ 90 % | PPL 5 351 (252×), tools 0/5, 0 % |
| 15 | 1.39× decode | PPL ≤ 42, tools 5/5 | PPL 8 504 (400×), tools 0/5 |

Without degrading depth 24 by more than 5 % PPL — the constraint the early-exit loss scale must
respect. Recipe, ablations and hardware floor: **`gate3_training_plan.md`**.

---

## Summary

| | |
|---|---|
| Artifact type | **Untrained baseline** — no LayerSkip training exists |
| Why training is absent | 27.7 GB (fp32) / ~19 GB (mixed) needed vs 9.9 GB available; 7–30× the time cap |
| Exit depths measured | 7 (6, 9, 12, 15, 18, 21, 24) |
| Depths within 2× full PPL | **{24}** |
| Tool-call quality at any early depth | **0/5** |
| Max real speedup at acceptable quality | **1.00×** |
| Contamination bugs caught | 2 (stale server, unverified model identity) |
| Budget used | ~11 min of 40 |

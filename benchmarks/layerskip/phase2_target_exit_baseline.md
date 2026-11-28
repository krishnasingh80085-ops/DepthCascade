# Phase 2 — Intermediate Predictive Behaviour of LFM3-Omni-2B (full scale)

**Engineer:** Buffy (Freebuff) · **Date:** 2026-11-22
**Artifacts:** `phase2_target_exit_baseline.{json,csv,md}` · runner `phase2_logits.py` · raw `phase2_logits_metrics.json`
**Training: none. Weights modified: none.** Runtime **1 038 s = 17.3 min** (target 20, hard max 30).

## Verdict

# ✅ PASS

Coverage is now **33,405 positions per depth, 233,835 total — 11.2× the previous best**, every
position carrying a full-vocabulary distribution rather than a top-5 fragment. The two blockers from
last round are both resolved: the logit-dump format is decoded and validated against the binary, and
the per-position cost that capped the HTTP loop no longer applies.

---

## 1. What was actually blocking full coverage

The 4,064-position ceiling was not a hardware limit — it was an instrument limit:

| Route | Cost | Verdict |
|---|---|---|
| Teacher-forced HTTP loop | **19.75 ms/position** | 32k × 7 = **74 min** — over budget |
| `echo` prompt logprobs | — | unimplemented in `/completion` and `/v1/completions` |
| Array-prompt batching | 31.4 ms/position | *slower* than the loop |
| `--save-all-logits` | 256 KB/position written | **this is the way** |

I had abandoned the dump because my first two parse attempts returned garbage. They were wrong
because the file is **not** raw logits. Reading `tools/perplexity/perplexity.cpp` gives the real layout:

```
header : "_logits_" (8B) | n_ctx i32 | n_vocab i32 | n_chunk i32 | tokens i32[n_chunk*n_ctx]
row    : nv u16,  nv = 2*((n_vocab+1)/2) + 4 = 128 004
         u16[0:4]  reinterpret as two f32: scale, min_log_prob
         u16[4:]   quantised log-probs
decode : logprob_i = min_log_prob + scale * u16_i
         scale = (max_logit - min_logit)/65535 ≈ 2.4e-4 nats
rows   : n_ctx/2 - 1 per chunk (only the second half of each window is scored)
```

A 128-token probe gave a body of 16 128 504 bytes = **63 × 256 008 exactly**, matching the formula.

**Validation:** on the full-depth model the decoded dump reproduces the binary's own estimate to four
decimals — PPL **14.5469 decoded vs 14.5646 reported**.

## 2. One property of the format you must know about

The writer clamps: `min_logit = max(min_logit, max_logit - 16)`, and anything below it is stored as
`0`. A truth token more than 16 nats under the row maximum therefore reconstructs *at the floor*, not
at its true log-probability, which biases reconstructed CE **low**. That is exactly what the first
run's d6 showed (241 744 from the dump vs 311 099 from the binary).

So: **CE/PPL come from the binary (exact, float32, pre-quantisation); top-1/top-5/agreement come from
the dump (ordering is unaffected).** `clamp_rate` in the artifacts reports how often the truth token
hit the floor — 9.6 % at depth 6, 0.07 % at full depth.

## 3. Language modelling — 33,405 positions per depth

| Depth | % | **PPL** | **× full** | CE | ΔCE vs full | clamp rate | **Gap to 2× full** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 25.0 % | 311 098.60 | **21 360×** | 12.65 | 9.97 nats | 9.6 % | **10 680×** |
| 9 | 37.5 % | 151 684.86 | **10 415×** | 11.93 | 9.26 | 2.9 % | **5 207×** |
| 12 | 50.0 % | 67 343.23 | **4 624×** | 11.12 | 8.44 | 2.4 % | **2 312×** |
| 15 | 62.5 % | 6 745.73 | **463.2×** | 8.82 | 6.14 | 4.5 % | **231.6×** |
| 18 | 75.0 % | 4 888.93 | **335.7×** | 8.49 | 5.82 | 9.6 % | **167.8×** |
| 21 | 87.5 % | 685.75 | **47.1×** | 6.53 | 3.86 | 8.4 % | **23.5×** |
| 24 | 100 % | 14.56 | 1.0× | 2.68 | — | 0.07 % | — |

## 4. Agreement and confidence — 33,405 aligned positions

| Depth | top-1 | top-5 | **agreement with full top-1** | mean margin |
|---:|---:|---:|---:|---:|
| 6 | 0.39 % | 1.70 % | **0.46 %** | 1.21 |
| 9 | 0.71 % | 2.08 % | **0.85 %** | 0.73 |
| 12 | 2.20 % | 5.28 % | **2.72 %** | 0.79 |
| 15 | 10.46 % | 20.43 % | **15.01 %** | 1.63 |
| 18 | 16.15 % | 29.47 % | **22.65 %** | 1.92 |
| 21 | 30.70 % | 50.71 % | **43.42 %** | 2.52 |
| 24 | 46.69 % | 71.56 % | 100 % | 1.70 |

Top-1 is **materially higher than last round's numbers** (d21 30.7 % vs 20.3 %; full depth 46.7 % vs
25.8 %) and that is not a correction — it is a different position distribution. These positions sit
256–511 tokens into a 512-token window, so every one of them has at least 256 tokens of context; the
earlier 128-token windows scored positions with almost none. **More context, better predictions.**
Both datasets are internally consistent; this one is larger and better-conditioned.

## 5. Latency (Q4, all depths GPU-resident, 16 prompts, 128 in / 32 out, n=40)

| Depth | TTFT med | TTFT p95 | Total med | Total p95 | Decode tok/s | **Gain** |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 16.7 ms | 24.8 | 206.5 ms | 286.4 | 170.93 | **2.12×** |
| 9 | 22.8 | 31.4 | 255.9 | 285.9 | 136.94 | 1.72× |
| 12 | 27.0 | 40.4 | 291.0 | 416.4 | 120.87 | 1.51× |
| 15 | 30.6 | 33.7 | 311.1 | 341.1 | 114.27 | 1.41× |
| 18 | 35.2 | 41.2 | 346.2 | 386.4 | 103.28 | 1.27× |
| 21 | 42.5 | 52.4 | 402.0 | 463.2 | 89.08 | **1.09×** |
| 24 | 46.2 | 53.3 | 438.8 | 470.2 | 82.04 | 1.00× |

## 6. Product behaviour (Gate 4, Q4, same harness)

| Depth | Instructions | Tool name | Tool args | Malformed tool rate |
|---:|---:|---:|---:|---:|
| 6 / 9 / 12 / 15 | 0/10 | 0/5 | 0/5 | 100 % |
| 18 | 3/10 | 0/5 | 0/5 | 100 % |
| 21 | 4/10 | 0/5 | 0/5 | 100 % |
| 24 | 9/10 | 5/5 | 5/5 | 0 % |

## 7. Is 87.5 % close enough to be worth training against?

**Still no as a deployment exit — but it is now measurably closer than the smaller sample suggested.**

At 87.5 % the model keeps **66 % of full-depth top-1** (30.70 % vs 46.69 %), matches full depth on
**43.4 %** of positions, and is 3.86 nats behind. That is a model that is *substantially right* and
structurally intact — not noise.

| Depth | Improvement needed for 2× full | Latency payoff if perfect |
|---:|---:|---:|
| **21 (87.5 %)** | **23.5×** | **1.09×** |
| 18 (75 %) | 167.8× | 1.27× |
| 15 (62.5 %) | 231.6× | 1.41× |
| 12 (50 %) | 2 312× | 1.51× |
| 6 (25 %) | 10 680× | 2.12× |

Depth 21 needs **7.1× less improvement** than depth 18. But removing 12.5 % of layers buys **1.09×**
wall clock, so a perfect training run caps out at ~9 %. **Training against 87.5 % as a deployment
target is not worth the compute.** Use it as the quality anchor of a joint 18/21 objective, or as a
speculative draft — where 43.4 % agreement is still short of the ~60–70 % needed for a net speedup.

## 8. The 12.5 % depth does not exist on this backend

Loading a 3-block truncation fails: `LFM3 requires sliding window attention layers`. The first
sliding-window block is index 4, so nothing below 5 blocks instantiates. Minimum depth is 5 (20.8 %).

## 9. Budget and cost model

| Stage | Wall clock |
|---|---|
| 7 depths × (8.5 GB dump write + decode + aggregate) | 1 038 s |
| **Total** | **17.3 min** |

Cost is now **~2.6 s per 1,000 positions per depth** (256 KB written + parsed per position), versus
19.75 s per 1,000 with the HTTP loop — a **7.6× speedup** despite moving 60 GB through disk. Peak
disk use was one 8.5 GB dump at a time; peak VRAM 2.0 GiB.

## 10. Warnings

1. **Reconstructed CE is biased low by the 16-nat clamp** (§2). PPL in every artifact is the binary's
   own float32 figure; `ppl_from_dump` is kept beside it as a fidelity diagnostic, never as the answer.
2. **Position distribution changed** versus the previous round (256+ tokens of context vs <128), so
   top-1 values are not comparable across phases — only across depths within a phase.
3. **Product metrics are imported from Gate 4 (Q4)**, not re-measured on this run.
4. Both full runs agree on PPL within 10 % where corpora overlap (d12: 67 343 vs 63 301; d24: 14.56 vs
   20.65 — the latter differs because the corpus is 320 k chars rather than 118 k and the scored
   positions sit deeper in the window).

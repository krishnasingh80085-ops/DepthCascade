# DepthCascade: Cumulative Depth Reduction for Efficient Transformer Inference

**Krishna Singh, Krish AI Lab** — independent and self-funded. Layer skipping, pruning and
self-speculative decoding on a proxy transformer, plus a negative result on LFM3-Omni-2B.

**Scope:** all positive results below are from a 6-layer, d_model = 128 proxy model on a synthetic
language, run on CPU. All numbers on LFM3-Omni-2B are from an **untrained** early-exit grid on a
single 4 GB laptop GPU. There is no trained 2B checkpoint and no measured 30–40 % compute
reduction on the 2B model. Every table and figure is generated from an artifact file in
`benchmarks/layerskip/`; where nothing was measured the text says **NOT MEASURED**. The one exception
is §7, whose numbers come from a single interactive Kaggle run that stored no output file, and §7
says so.

---

## 1. Abstract

Cheaper inference is the goal: fewer executed blocks per token, fewer parameters, and more tokens
per second at unchanged output. I implemented LayerSkip with learning-to-skip (LTS), Mixture-of-Depths
capacity control, ShortGPT structural pruning and self-speculative decoding on a 6-layer proxy, and
measured each one against a dense baseline with four seeds. The accepted stack prunes one block
(parameters 1 171 330 → 1 022 082, −12.7 %), cuts FLOPs per token from 941 842 to 783 417 (−16.8 %)
at a cumulative cross-entropy cost of 1.0366 → 1.0828 nats (+0.0462), and self-speculation raises
decode from 94.2 to **156.6 tok/s (1.68×)** with token-identical output. A fresh re-run of the same
phase gives **1.44×** (102.2 → 147.0 tok/s), so the 1.68× is the saved 4-seed figure and 1.44× is
the reproduction. On LFM3-Omni-2B, untrained early exit collapses: perplexity 21.2511 at full depth
becomes **1 141.19 at depth 21** and tool calling falls from 5/5 to 0/5, which is the negative result
that motivated doing the trained methods at proxy scale.

---

## 2. Introduction and scope

Serving a transformer costs one block's worth of compute per token per layer, and most tokens do not
need all of them. Four published mechanisms attack that, and all four are implemented here rather
than cited:

- **LayerSkip** (Elhoushi et al., 2024) trains early exits and a self-speculative decode loop inside
  one model.
- **Mixture-of-Depths** (Raposo et al., 2024) routes a token around a block with a learned scalar.
- **ShortGPT** (Men et al., 2024) removes whole blocks ranked by block influence, with a recovery
  fine-tune.
- **Speculative decoding** (Leviathan et al., 2023) drafts several tokens and verifies them in one
  pass; here the draft is the same weights stopped at an early exit.
- **CALM**-style confidence control (Schuster et al., 2022) supplies the exit threshold.

Contributions, stated at the size they were measured:

1. A **measured cumulative stack** on a 6-layer proxy: routing, capacity control, one accepted block
   removal, and self-speculation, each with seeds and error bars.
2. A **complete early-exit grid on LFM3-Omni-2B** that shows the untrained baseline is unusable at
   every depth below 24 — the measurement that justifies training rather than truncating.
3. A **reproducible harness**: every table and figure in this document is generated from the JSON
   artifacts by `make_figures.py`.

The scope boundary matters more than the results. Proxy results are **not** 2B results: the proxy
has 6 layers, d_model 128, a 1024-token synthetic vocabulary and runs on CPU. No claim of a 30–40 %
compute reduction on LFM3-Omni-2B is made anywhere in this report, because no such measurement
exists in the artifacts, and the 2B grid contradicts it.

**Compute constraint.** All real-model work ran on one laptop GPU, an NVIDIA RTX 3050 A with
**4 094 MiB (4 GB) VRAM**, with 9.9 GB of system RAM available. Training a LayerSkip 2B checkpoint
was out of reach: fp32 AdamW needs about 27.7 GB (mixed precision about 19 GB), roughly 2.8× over
available RAM. That is why the trained methods were developed and measured on a proxy. It is the
constraint the work was designed inside, not an excuse for the scope.

---

## 3. Setup

| | 2B grid (gates 2, 4) | Kaggle T4 run | Proxy stack (phases 1–6) |
|---|---|---|---|
| Data | 40 k-character slice of `models/corpus_big.txt` (16 chunks); 16 prompts × 32 greedy tokens; 16 × 256-token generations; 10 instruction prompts; 5 tool-call cases | inline synthetic corpus; 10 instruction prompts; 5 tool-call cases | synthetic language, vocab 1024 (32 active), generated on the fly; 512 train / 96 validation sequences of 64 tokens |
| Hardware | laptop GPU: NVIDIA RTX 3050 A, 4 094 MiB (4 GB) VRAM, 1 GPU, `-ngl 99` | Tesla T4 ×2, `-ngl 999`, 14 960 MiB budget | CPU only, 4 threads (no CUDA device) |
| Precision | Q4_K_M, plus an F16 sweep | Q4_K_M and F16 | fp32 |
| Framework | llama.cpp build 12584 | llama.cpp b12823 (CUDA 12.8) | PyTorch 2.15.0+cpu, Python 3.15.2, Windows 11 |

Proxy configuration (from `phase3_adaptive_depth.json`, `phase4_cumulative_mod.json`): 6 layers,
d_model 128, 4 heads, 2 KV heads, FFN 384, tied head, exits `[2, 4, 6]`, max dropout `p_max` 0.2,
batch 8 × 64 tokens, lr 1e-3, weight decay 0.01, 1 400 + 450 steps.

Baselines the later tables are measured against:

- **Proxy, Phase-4 routed parent** (the reference the later tables are measured against):
  1 171 330 parameters, 4.4683 MiB, dense CE **0.359219** (sd 0.001753, 4 seeds; the dense forward of
  that checkpoint), cumulative CE **1.036612**, cumulative perplexity **2.8215** (4-seed mean; the
  Phase-4 parent block also stores 2.9390 for seed 0 alone — see the note under Table 2),
  **941 842** FLOPs/token and 1.9485 active layers per token, both being that parent's own analytic
  cost rather than the dense model's.
- **2B, Q4_K_M:** 1 048.7 MiB, perplexity **21.2511**, tools **5/5 name and 5/5 args**,
  instructions **9/10**, TTFT 29.4 ms, decode 82.79 tok/s, peak VRAM 2 042 MiB, median latency
  863.4 ms (n = 48 = 16 prompts × 3 reps).
- **2B, F16:** 3 306.0 MiB, perplexity **20.5016**.

---

## 4. Methods

**4.1 LayerSkip and learning-to-skip.** The proxy is trained with layer dropout plus an early-exit
loss over exits `[2, 4, 6]` (LayerSkip eq. 1–7). A per-token router then learns to skip blocks, and
a budget (a fraction of tokens executed per layer) is enforced by top-k. Phase 1's own finding is
kept in view: at a 563 k-token budget the paper's from-scratch dropout schedule alone **degrades the
final layer** (E1/E2/E3/E5 cost 284–373 % final-depth CE relative to the plain control, and two
conditions diverged on one seed); adding contiguous-suffix (stochastic-depth) dropout is what made
exit equivalence hold. Phase 2 then showed that a uniform per-layer capacity target is the wrong
control signal: at a 0.75 budget, uniform skipping gives CE **1.0621** where the same budget
allocated by each layer's learned skip propensity gives **0.3561** (analytic FLOP fractions 0.770 and
0.773, so the two rows spend nearly the same modelled compute), and at 0.50 the uniform column is
**1.8197**; the propensity-allocated budget costs **0.0014 nats** against the dense no-routing mean
of the same runs (0.3561 − 0.3547, both 2-seed Phase-2 numbers).
Skipping is allocated by propensity here, not uniformly.

**4.2 Mixture-of-Depths.** One shared score (the Phase-2 LTS probability) selects tokens per block
with an expert-choice top-k, so selected tokens are gathered into a `[B, k, D]` rectangle and the
block runs on it once. Capacity was **swept at inference from a single trained capacity of 0.75**;
no from-scratch MoD pretraining was run, so the sweep measures the sensitivity of a trained network
to a capacity it was not trained at.

**4.3 ShortGPT structural pruning.** Block influence `BI_i = 1 − E[cos(X_i, X_{i+1})]` plus bypass
CE and logit sensitivity form a composite score; the lowest-ranked block is removed one stage at a
time, exits are remapped, the mean exit depth is re-matched as a fraction of stack depth, and each
stage gets the paper's recovery step (300 steps, lr 1.5e-4). A stage is accepted only if cumulative
CE rises by **less than 0.05 nats**.

**4.4 Self-speculative decoding.** The draft is the *same* model stopped at a trained early exit
(depth 2); the verifier is the remaining blocks in one pass over the k draft positions. One weight
copy, one KV cache, the draft's residual handed forward at the exit. Rejected suffixes truncate the
cache to the accepted prefix. Correctness is a gate, not a metric: speculative output must equal
plain decode token for token, including under deliberately corrupted drafts.

**4.5 Evaluation.** Analytic (not measured) FLOPs, cross-entropy and perplexity on a fixed validation
stream, greedy decode tok/s, and task metrics (tool-call name/args, instruction following, exact
agreement) on the 2B model. Seeds: 4 for phases 3, 4 and 6; 2 for phases 1 and 2. The 2B grid is one
run per depth, latency n = 48.

---

## 5. Results on the proxy

| Metric | Before | After | Change | Source |
|---|---|---|---|---|
| Analytic FLOP fraction, LayerSkip + LTS, mixed-depth training | 1.0 | 0.6237-0.6448 | -37.6% to -35.5% | phase3 (4 seeds) |
| Active layers per token, LayerSkip + LTS, mixed-depth training | 6.0 | 3.5067-3.6523 |  | phase3 (4 seeds) |
| Analytic FLOP fraction, LayerSkip + LTS, no mixed-depth training | 1.0 | 0.6524-0.6696 | -34.8% to -33.0% | phase3 (4 seeds) |
| Active layers per token, LayerSkip + LTS, no mixed-depth training | 6.0 | 3.6919-3.8073 |  | phase3 (4 seeds) |
| Analytic FLOP fraction, full cumulative stack | 1.0 | 0.3729 | -62.7% | phase5 |
| FLOPs per token | 941,842.02 | 783,416.97 | -16.8% | phase5 |
| Parameters | 1,171,330 | 1,022,082 | -12.7% | phase5 |
| Active layers per token | 1.9485 | 1.5287 |  | phase5 (4-seed mean) |
| Model size, MiB | 4.4683 | 3.8989 |  | phase5 (4-seed mean) |
| Wall-clock speedup as a gate | -- | not gated | see Limitations | phase3/phase5 |
| Energy | -- | -- | NOT MEASURED | -- |
| GPU utilisation | -- | -- | NOT MEASURED | -- |

*Table 1 — compute before and after. Generated by `make_figures.py` from `phase3_adaptive_depth.json`
and `phase5_cumulative_shortgpt.json`.*

Two accounting notes on this table. First, `flop_fraction` is analytic and is computed against a
dense model of the same depth — `_flop_fraction` in `phase2/run_phase2.py` sums the dense cost over
that model's own blocks — so the 0.3729 of the pruned stack is a fraction of a dense 5-block model,
whereas the phase-3 fractions (0.6237–0.6448, 0.6524–0.6696) are relative to dense 6-block models.
The fractions therefore do not share a denominator, and 0.3729 must not be subtracted from a 6-block
fraction such as 0.3824. Second, `flops_per_token` is each stack's own analytic cost, so the
941 842.02 → 783 416.97 pair is a like-for-like per-token comparison (−16.8 %, the value the
artifact stores as `delta_vs_parent.flops_pct`), while −62.7 % states the accepted stack against a
dense model of its own depth rather than against the dense 6-layer baseline.

The two FLOP-fraction rows are the same mechanism under two training variants, and the spread
between them (0.6237–0.6696) is the honest width of "LayerSkip + LTS only": −33 % to −38 % of
analytic FLOPs. On the Phase-3 evaluation stream the dense control is CE 0.352959 (sd 0.003275) — a
dense forward of the Phase-3 checkpoint, not the 0.359219 of Table 3, which is the Phase-4
checkpoint — and LTS alone, measured as a cumulative (routed) forward of that same Phase-3
checkpoint, is 0.357724 (sd 0.003249), i.e. **+0.004765 nats for about a third fewer FLOPs**.

| Stage | Depth | Params | dParams | Cumulative CE | Mean PPL | FLOPs/token | dCE vs parent | Quality gate |
|---|---|---|---|---|---|---|---|---|
| Phase-4 parent (D6) | 6 | 1,171,330 | -- | 1.036612 | 2.8215 | 941,842 | 0.0000 | accepted (baseline) |
| P5_D5 (D5, removes block [5] = conv) | 5 | 1,022,082 | -12.7% | 1.082792 | 2.9544 | 783,417 | +0.0462 | accepted (< 0.05 nats) |
| P5_D4 (D4, removes block [4] = attn) | 4 | 824,577 | -29.6% | 1.143200 | 3.1384 | 584,095 | +0.1066 | rejected (> 0.05 nats) |

*Table 2 — ShortGPT pruning ladder, both stages, with the 0.05-nat gate applied.*

All CEs are 4-seed means; the PPL columns are the mean of the per-seed PPLs for each stage. The
parent block also stores 2.9390 for seed 0 alone; the 4-seed mean of 2.8215 is the like-for-like
parent value. The second removal is what makes the gate meaningful: dropping block 4 (attention)
costs +0.1066 nats, more than twice the bar, and is rejected even though it would have cut FLOPs per
token to 584 095 and parameters by 29.6 %.

| Configuration (P4_SHARED) | Seeds | FLOP fraction | CE mean | CE sd | Mean exit depth |
|---|---|---|---|---|---|
| dense_d6 | 4 | 1.0000 | 0.359219 | 0.001753 | 6.0000 |
| lts_only | 4 | 0.6775 | 0.361325 | 0.002531 | 6.0000 |
| lts_plus_adaptive | 4 | 0.4416 | 0.390183 | 0.008393 | 3.5007 |
| full_c90 | 4 | 0.4163 | 0.620989 | 0.016518 | 3.7581 |
| full_c75 | 4 | 0.3824 | 1.036612 | 0.041610 | 4.2165 |
| full_c50 | 4 | 0.3253 | 1.862174 | 0.024333 | 4.8434 |
| full_c25 | 4 | 0.2261 | 2.986442 | 0.144576 | 5.1269 |
| mod_only | 4 | 0.7700 | 0.996434 | 0.041868 | 6.0000 |
| decode_threshold_c50 | 4 | 0.4231 | 0.573541 | 0.232446 | 3.7471 |
| packed_attn_c50 | 4 | 0.3320 | 3.208106 | 0.059226 | 4.9593 |

*Table 3 — Mixture-of-Depths capacity sweep at inference (trained at capacity 0.75).*

Two things in Table 3 are worth stating plainly. First, the trained capacity is where the stack sits
(`full_c75`, CE 1.036612 at FLOP fraction 0.3824); moving capacity to 0.90 spends *more* compute
(0.4163) for a *better* CE (0.620989), and pushing down to 0.25 collapses quality (CE 2.986442 at
0.2261). The capacity knob trades quality for compute around a point chosen during training, and the
sweep is sensitivity analysis, not four independently trained models. Second, `decode_threshold_c50`
is the noisiest configuration in the whole stack — CE sd **0.232446**, an order of magnitude above
every other row — because the decode path replaces top-k with a calibrated threshold whose realised
selection drifts per seed. It is reported, not recommended.

Two baselines meet in this table and in §5, and they are not interchangeable. The `dense_d6` row is
the same Phase-4 checkpoint evaluated with a dense, unrouted forward (CE 0.359219); every other row
is a cumulative — routed and early-exiting — forward of that same checkpoint, so the first row is a
different forward, not a different model. The dense control quoted in §4.1 and §5, CE **0.352959**
(sd 0.003275), belongs to the **Phase-3** checkpoint (`phase3_P3_MIXED_seed*.pt`), not to this
Phase-4 one (`phase4_P4_SHARED_seed*.pt`): 0.352959 and 0.359219 measure different models, and the
Phase-3 artifact also records a disjoint stream at 0.3579–0.3636 for the same checkpoints. Neither
dense figure may be substituted for the other, and no difference between them is a training effect.

| Configuration | k | Draft exit | tok/s | Acceptance | Accepted/pass | Speedup | Token-identical |
|---|---|---|---|---|---|---|---|
| plain cumulative decode (no speculation) | -- | -- | 94.2 | -- | -- | 1.0000 | -- |
| d2_k1 | 1 | 2 | 86.400 | 1.0000 | 1.0000 | 0.9162 | yes |
| d2_k2 | 2 | 2 | 112.800 | 0.9799 | 1.9598 | 1.1961 | yes |
| d2_k4 | 4 | 2 | 140.225 | 0.9494 | 3.7729 | 1.4929 | yes |
| d2_k6 | 6 | 2 | 150.075 | 0.9230 | 5.4720 | 1.6004 | yes |
| d2_k8 | 8 | 2 | 153.625 | 0.8949 | 7.0644 | 1.6389 | yes |
| d2_k12 | 12 | 2 | 156.625 | 0.8515 | 9.9896 | 1.6788 | yes |
| d4_k1 | 1 | 4 | 92.450 | 1.0000 | 1.0000 | 0.9868 | yes |
| d4_k2 | 2 | 4 | 98.675 | 0.9949 | 1.9897 | 1.0503 | yes |
| d4_k4 | 4 | 4 | 110.075 | 0.9853 | 3.9143 | 1.1776 | yes |
| d4_k6 | 6 | 4 | 108.750 | 0.9753 | 5.7973 | 1.1619 | yes |
| d4_k8 | 8 | 4 | 113.275 | 0.9662 | 7.6271 | 1.2147 | yes |
| d4_k12 | 12 | 4 | 107.275 | 0.9382 | 11.0426 | 1.1498 | yes |
| d1_k1 | 1 | 1 | 90.675 | 1.0000 | 1.0000 | 0.9656 | yes |
| d1_k2 | 2 | 1 | 74.200 | 0.5400 | 1.0799 | 0.7839 | yes |
| d1_k4 | 4 | 1 | 55.875 | 0.2786 | 1.0964 | 0.5887 | yes |
| d1_k6 | 6 | 1 | 46.150 | 0.1895 | 1.0964 | 0.4870 | yes |
| d1_k8 | 8 | 1 | 40.200 | 0.1452 | 1.0964 | 0.4252 | yes |
| d1_k12 | 12 | 1 | 31.625 | 0.1013 | 1.0964 | 0.3343 | yes |

*Table 4 — self-speculative decoding on the pruned stack (4 seeds, greedy, 48 new tokens).*

The `Speedup` column is the mean of the **per-seed ratios** — each seed's tok/s divided by that same
seed's plain baseline — not the ratio of the two aggregate columns. For the selected configuration
the aggregate columns divide to 156.625 / 94.200 = **1.6627**, while the four per-seed ratios average
**1.6788**, the value the artifact stores; the re-run behaves the same way (147.000 / 102.200 =
1.4384 against a stored 1.4398). Averaging ratios gives every seed equal weight, so the two figures
differ by about 1 % and neither is an error. The 1.6788× cited throughout this report is the
mean-of-ratios value.

Selected configuration (speed gate and equivalence gate both pass): draft exit 2, k = 12,
156.6 tok/s vs 94.2 tok/s plain = **1.6788×**, acceptance 0.8515.

Fresh re-run (seeds 0 and 1, same script, same protocol): plain 102.2 tok/s, best draft exit 2,
k = 8 at 147.0 tok/s = **1.4398×**, acceptance 0.8074, token-identical = True.

Saved 4-seed sweep next to the fresh 2-seed re-run (draft exit 2; seeds 0 and 1 are a subset of the
saved sweep):

| Configuration | k | Saved tok/s | Saved speedup | Saved acceptance | Re-run tok/s | Re-run speedup | Re-run acceptance |
|---|---|---|---|---|---|---|---|
| d2_k1 | 1 | 86.400 | 0.9162 | 1.0000 | 95.500 | 0.9345 | 1.0000 |
| d2_k2 | 2 | 112.800 | 1.1961 | 0.9799 | 125.150 | 1.2248 | 0.9624 |
| d2_k4 | 4 | 140.225 | 1.4929 | 0.9494 | 133.450 | 1.3060 | 0.9064 |
| d2_k6 | 6 | 150.075 | 1.6004 | 0.9230 | 142.700 | 1.3967 | 0.8661 |
| d2_k8 | 8 | 153.625 | 1.6389 | 0.8949 | 147.000 | 1.4398 | 0.8074 |
| d2_k12 | 12 | 156.625 | 1.6788 | 0.8515 | 144.650 | 1.4171 | 0.7437 |

The re-run does **not** reproduce 1.68×. It reproduces the shape of the result — every configuration
is token-identical, longer speculation keeps paying until k ≈ 8–12, draft exit 2 beats draft exit 4 —
but the peak is 1.44× on two seeds against 1.68× on four, and acceptance at k = 12 drops from 0.8515
to 0.7437. The difference is visible inside the saved sweep too: at k = 12 the per-seed speeds are
1.9518× (seed 0), 1.2922× (seed 1), 1.6156× (seed 2), 2.1968× (seed 3), a spread larger than the
re-run gap. Read the 1.68× as the saved four-seed artifact and the 1.44× as the fresh two-seed
measurement; neither is a claim about any model other than this proxy.

![Quality vs compute](figures/fig1_quality_vs_compute.png)

*Figure 1 — cross-entropy against analytic FLOP fraction for the Phase-4 routing chain (4 seeds,
± sd) plus the accepted Phase-5 pruned point. Moving left costs CE; the accepted pruning stage lands
at 0.3729 of the FLOPs for CE 1.0828. The x-axis carries two denominators: the Phase-4 chain is
measured against dense 6-block models, while the Phase-5 point is measured against a dense 5-block
model, its own depth (see the note under Table 1). The point is therefore plotted slightly to the
right of where it would sit on a single 6-block denominator, and the horizontal gap between the last
Phase-4 point and it is not a like-for-like comparison.*

![Per-layer skip rates](figures/fig2_skip_rates_by_layer.png)

*Figure 2 — learned per-layer skip rates (2 seeds, Phase 2). Block 0 is never skipped; block 1 is
skipped most. This asymmetry is why a uniform per-layer budget triples CE and a propensity-allocated
budget does not.*

![2B perplexity vs depth](figures/fig3_2b_ppl_vs_depth.png)

*Figure 3 — LFM3-Omni-2B perplexity (log scale) and measured decode speedup against layers skipped,
untrained early exit, one run per depth.*

**Wall clock, stated honestly.** The skip masks themselves did not save wall-clock time: the measured
`masked_over_unmasked` ratio is 0.978–1.034 across four seeds, i.e. no saving, because a masked
layer is still computed on this CPU. The Phase-3 controller costs 7.6–9.7 % of a dense forward, and
adaptive decoding measured 0.605–0.789× the dense **throughput** (`measured_speedup_vs_dense` stores
dense milliseconds divided by adaptive milliseconds: 0.605–0.789, so adaptive decoding took
1.27–1.65× as long, i.e. it was slower, and the Phase-3 artifact records the wall-clock verdict as a
FAIL). The only throughput win in this report that survived re-measurement is the self-speculative
decode in Table 4.

---

## 6. Negative result: untrained early exit on LFM3-Omni-2B

LFM3-Omni-2B ships as GGUF only, with no trainable checkpoint, so the question the grid answers is
narrow and useful: **what does the shipped, untrained model do if you truncate it?** Layers are
removed by rewriting the GGUF block count, and the resulting file is a genuine model that loads and
runs.

| Exit depth | Layers skipped | Skipped | Perplexity | Tools (name) | Tools (args) | Instructions | Exact agreement | Prefill speedup | Decode speedup | Peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 0 | 0.0% | 21.2511 | 5/5 | 5/5 | 9/10 | 100.0% | 1.0000x | 1.0000x | 2042 |
| 21 | 3 | 12.5% | 1,141.1905 | 0/5 | 0/5 | 4/10 | 6.2% | 1.0450x | 1.1000x | 1915 |
| 18 | 6 | 25.0% | 5,350.8554 | 0/5 | 0/5 | 3/10 | 0.0% | 1.2080x | 1.2300x | 1813 |
| 15 | 9 | 37.5% | 8,504.0019 | 0/5 | 0/5 | 0/10 | 0.0% | 1.4060x | 1.3910x | 1707 |
| 12 | 12 | 50.0% | 62,907.4198 | 0/5 | 0/5 | 0/10 | 0.0% | 1.6930x | 1.6250x | 1599 |
| 9 | 15 | 62.5% | 140,772.6077 | 0/5 | 0/5 | 0/10 | 0.0% | 2.0910x | 1.9590x | 1487 |
| 6 | 18 | 75.0% | 297,638.8261 | 0/5 | 0/5 | 0/10 | 0.0% | 2.8490x | 2.2160x | 1379 |

*Table 5 — LFM3-Omni-2B untrained early-exit grid, Q4_K_M, 40 k-character slice, RTX 3050 A,
one run per depth (`gate4_exit_results.json`).*

The speedup is real and the model is unusable. Three findings belong with the table:

1. **Tool calling dies before instruction following.** At depth 21 tool use is already **0/5** on
   both name and argument while instructions still pass **4/10**; at depth 18 instructions are 3/10
   and by depth 15 both are 0. Any JSON-emitting task fails first, and it fails completely rather
   than degrading gracefully.
2. **Long generation shrinks silently.** Mean output length over 16 × 256-token generations falls
   **194.8 → 165.1 → 104.1** words per prompt at depth 24 → 21 → 18, with no crashes and no
   malformed JSON — the model simply stops earlier. Depth 21 also produced one empty output
   (failure rate 6.2 %). A serving stack that only checks for errors would not notice.
3. **The truncation itself is faithful.** Re-deriving depth 24 from the source reproduces it exactly:
   **287/287 tensors byte-identical**, identical per-chunk perplexity, and F16 perplexity 20.5016 on
   both files. The collapse below 24 is therefore a property of the untrained stack, not of the
   writer.

The artifact's own Pareto summary keeps only full depth: `earliest_acceptable_depth = 24` and
`acceptable_depths = [24]`; its knee note records that depth 21 buys 1.11× median latency for a
53.7× perplexity increase, and the verdict field reads "max real speedup at acceptable quality
1.00×". Two harness defects were found while producing this grid and fixed before the published
numbers: a stale server on port 8099 answering after the model changed, and an unverified model
identity in the client. Both would have silently attributed one model's output to another, which is
also why an earlier attempt to measure intermediate-exit quality directly was recorded as a **FAIL**
(`gate2_intermediate_baseline.json`): the prebuilt llama.cpp binaries expose no hidden states, so the
honest path was GGUF truncation, not a reimplementation.

**Why this justifies Section 5.** The 2B model has no LayerSkip training, so its early exits are
untrained and its routers do not exist. Truncating it is exactly the "before" case that LayerSkip
training is meant to fix, and it fails at 12.5 % of the layers removed. That is why the trained
methods were built and measured where they could be measured — on a proxy with four seeds — rather
than reported as 2B numbers.

---

## 7. Kaggle T4 baseline

One run on the free T4 ×2 tier, Q4_K_M, `-ngl 999`, ctx 2 048: **pp512 3 614.42 tok/s,
tg128 148.12 tok/s**, peak VRAM 1 540 MiB, instructions 10/10, tools 5/5 and 5/5. The same notebook
measured a real `llama-quantize` pass, F16 3 306.0 MiB → Q4_K_M 1 048.7 MiB (ratio 3.15), and F16 at
pp512 4 574.23 / tg128 71.69 tok/s. The corpus is a different, inline synthetic one, so these
throughputs are **not** comparable to the 21.2511 perplexity above.

**Provenance, stated plainly.** These are the only numbers in this report that no committed artifact
backs. The numbers above were read off one interactive run of
`LFM3_Omni_FullStack_AIKosh.ipynb` on Kaggle, and that notebook is committed with its outputs
stripped (13 code cells, zero stored outputs), so a reader cannot re-derive them from this repository
the way they can re-derive Tables 1–5. Treat §7 as a single unrepeated external observation, not as
an artifact-backed result, and do not use it to qualify any row of Table 1 or Table 5.

---

## 8. Limitations

- **Proxy only.** 6 layers, d_model 128, synthetic vocabulary, CPU. Nothing here establishes that
  the gains transfer to a real model on real text.
- **No trained 2B checkpoint exists.** fp32 AdamW needs about 27.7 GB and mixed precision about
  19 GB against 9.9 GB RAM and 4 GB VRAM; gate 3 never ran. The 2B results are the untrained
  early-exit grid only.
- **NOT MEASURED:** energy (all phases); GPU utilisation (all phases); VRAM for the proxy
  (`vram_mib: null` — there is no CUDA device); wall-clock speedup as an acceptance gate (CPU
  run-to-run swing swamps a ~17 % effect, and the mask measured no saving at all); end-to-end
  serving throughput for a pruned stack; repeat runs of the Kaggle T4 baseline (single pass);
  latency standard deviation on the 2B grid (not stored; one run per depth).
- **No 30–40 % compute cut on the 2B.** The 30–40 % band exists only at proxy scale (FLOP fraction
  0.6237–0.6696 with LayerSkip + LTS). The 2B measurements show the opposite: every depth below 24
  is unusable.
- **MoD capacity was swept at inference only**, from one trained capacity of 0.75; there was no
  from-scratch MoD pretraining.
- **The 1.68× is the saved 4-seed artifact, not a fresh confirmation.** The re-run exists and gives
  1.44× on two seeds (Table 4). Both numbers are reported; the spread across seeds (1.29×–2.20×) is
  larger than the gap between them.
- **One run per 2B depth**, four seeds for the proxy phases, two for phases 1 and 2. Where a number
  is a single run, its error bar is unknown rather than small.
- **Two harness bugs, found and fixed before the published grid:** a stale server on port 8099 and
  an unverified model identity. An earlier intermediate-exit attempt is preserved as a recorded
  FAIL rather than deleted.

---

## 9. What one real-model experiment would add

The recommended next experiment is to **train a skip router on a small open model** (under 1 B, with
LoRA or similar, on a real corpus, using this harness and Kaggle T4s for compute). It closes the main
gap — whether proxy gains survive real weights and real text — and it produces four things this
report cannot:

- a real-model perplexity-versus-FLOPs curve to place next to Figure 1;
- a trained-versus-untrained early-exit comparison **on the same model**, which is a clean version of
  Section 6 rather than truncation of an untrained checkpoint;
- a self-speculative acceptance rate measured on real text instead of synthetic tokens;
- an honest read on whether the layer-propensity finding from Phase 2 (uniform budgets fail,
  propensity-allocated budgets do not) holds when layers are not interchangeable.

Success looks like a trained-exit curve that beats the untrained curve at the same depth. It should
be reported either way.

---

## 10. Conclusion

On a 6-layer proxy, LayerSkip with learning-to-skip, Mixture-of-Depths and ShortGPT pruning cut
analytic FLOPs per token from 941 842 to 783 417 and parameters by 12.7 % at a cumulative CE cost of
+0.0462 nats, and self-speculative decoding raised throughput 1.68× (saved 4-seed artifact; 1.44× on
a fresh 2-seed re-run) with token-identical output. On LFM3-Omni-2B, untrained early exit is
unusable — perplexity 21.2511 → 1 141.19 at depth 21, tool calling 5/5 → 0/5 — which is precisely the
gap trained skipping is meant to close. The next step is that one real-model experiment, not a
larger proxy.

---

## Appendix A — per-seed tables

**Phase 3, LayerSkip + LTS (P3_MIXED)**

| Seed | CE | Active layers/token | FLOP fraction |
|---|---|---|---|
| 0 | 0.358294 | 3.5194 | 0.6254 |
| 1 | 0.354915 | 3.6523 | 0.6448 |
| 2 | 0.355608 | 3.6090 | 0.6389 |
| 3 | 0.362079 | 3.5067 | 0.6237 |
| mean | 0.357724 | -- | -- |
| sd | 0.003249 | -- | -- |

**Phase 4, P4_SHARED (4 seeds each)**

| Configuration | CE mean | CE sd | FLOP fraction | Mean exit depth |
|---|---|---|---|---|
| dense_d6 | 0.359219 | 0.001753 | 1.0000 | 6.0000 |
| lts_only | 0.361325 | 0.002531 | 0.6775 | 6.0000 |
| full_c75 | 1.036612 | 0.041610 | 0.3824 | 4.2165 |
| full_c90 | 0.620989 | 0.016518 | 0.4163 | 3.7581 |
| full_c50 | 1.862174 | 0.024333 | 0.3253 | 4.8434 |
| full_c25 | 2.986442 | 0.144576 | 0.2261 | 5.1269 |

**Phase 6, per-seed baseline and best configuration**

| Seed | Plain tok/s | Best draft exit | Best k | Best speedup | tau |
|---|---|---|---|---|---|
| 0 | 101.6 | 2 | 12 | 1.9518 | 0.678223 |
| 1 | 102.0 | 2 | 6 | 1.2922 | 0.737061 |
| 2 | 84.8 | 2 | 12 | 1.6156 | 0.748535 |
| 3 | 88.4 | 2 | 12 | 2.1968 | 0.665039 |

## Appendix B — reproduction

Environment: Windows 11, Python 3.15.2, PyTorch **2.15.0+cpu**, 4 threads, no CUDA device.
llama.cpp **build 12584** for the 2B grid, **b12823** (CUDA 12.8) for the T4 run.

```bash
# proxy phases, in dependency order (each writes its JSON into benchmarks/layerskip/)
cd benchmarks/layerskip
python phase1/run_phase1.py  --steps 1100 --seeds 0,1 --conditions E0,E1,E2,E3,E4 --tag fix2
python phase2/run_phase2.py  --steps 500  --seeds 0,1 --conditions P2_B,P2_C,P2_C25,P2_C_lam01
python phase3/run_phase3.py  --seeds 0,1,2,3 --conditions P3_MIXED,P3_NOMIX --append
python phase4/run_phase4.py  --seeds 0,1,2,3 --conditions P4_SHARED,P4_INDEP,P4_NOMOD
python phase5/run_phase5.py  --seeds 0,1,2,3 --stages 2
python phase6/run_phase6.py  --seeds 0,1,2,3 --out phase6_cumulative_self_spec.json

# the fresh 2-seed self-speculation re-run quoted in Table 4
python phase6/run_phase6.py  --seeds 0,1 --out phase6_self_spec_recheck.json

# tables and figures used by this report
cd ../..
python make_figures.py
```

The 2B grid needs `models/LFM3-Omni-2B-Q4_K_M.gguf`, `models/LFM3-Omni-2B-F16.gguf` and the
40 k-character slice (`benchmarks/layerskip/eval_slice_40k.txt`), plus `llama-perplexity`,
`llama-bench` and `llama-quantize`; it was produced by `gate4_runner.py` and the GGUF truncation
tool `gguf_truncate.py`. Model weights are **not** in this repository.

Expected runtime: the proxy phases are minutes each on 4 CPU threads; the full 4-seed Phase-6 sweep
is the longest single run.

## Appendix C — artifact index

| File | Contents |
|---|---|
| `gate2_depth_curve.json`, `.md`, `.csv` | depth curve by GGUF truncation, F16 and Q4_K_M, plus the D = 24 fidelity proof |
| `gate2_intermediate_baseline.json`, `.md` | recorded FAIL: llama.cpp exposes no per-layer hidden state |
| `gate4_exit_results.json`, `.md`, `.csv` | untrained early-exit grid: perplexity, tools, instructions, agreement, speedups, timing, long generation, Pareto |
| `gate4_extra.json`, `gate4_grid.json` | per-prompt task results and the raw grid |
| `phase1_layerskip_foundation.json`, `.md`, `.csv` | LayerSkip training conditions E0–E4, exit curves, failure modes |
| `phase2_cumulative_token_skip.json`, `.md`, `.csv` | LTS router, per-layer skip propensity, budget modes |
| `phase3_adaptive_depth.json`, `.md`, `.csv` | adaptive depth + CALM thresholds, seed statistics, compute accounting |
| `phase4/phase4_cumulative_mod.json`, `.md` | MoD capacity sweep, router ablations, interaction effects |
| `phase5_cumulative_shortgpt.json`, `.md`, `.csv` | pruning ladder, per-stage gates, post-removal fine-tune |
| `phase6_cumulative_self_spec.json`, `.md` | self-speculative sweep, correctness, time breakdown |
| `phase6_self_spec_recheck.json` | the fresh 2-seed re-run of Phase 6 |
| `cumulative_manifest.json` | lineage of every checkpoint and condition |

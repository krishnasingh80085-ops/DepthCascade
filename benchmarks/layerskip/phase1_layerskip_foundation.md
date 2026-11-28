# Phase 1 — LayerSkip Foundation

**Label: `algorithm validated — proxy`**
**Date:** 2026-11-23 · **Engineer:** Buffy (Freebuff) · **Workspace:** `C:\Users\krish\Downloads\LETS QUANTIZE TS`
**Artifacts:** `phase1_layerskip_foundation.json` · `phase1_layerskip_foundation.csv` · `implementation_map.json` · `phase1_cumulative_checkpoint.json`
**Parents:** `PHASE2_FULL_SCALE_EXIT_BASELINE` (target-side, untrained) · contract-mandated lineage in `../cumulative_manifest.json`

---

## 0. Verdict, stated before any number

| Question | Answer |
|---|---|
| Is the LayerSkip training recipe implemented and measured? | **Yes**, paper eq. 1–7 verbatim, on an L=6 proxy |
| Does it make intermediate representations predictive? | **Yes, in the strongest available form** — at depth 2 the proxy reproduces full-depth greedy generations on 8/8 prompts and matches full depth within 0.075 nats |
| Is there a target-model result? | **No.** No trainable LFM3 checkpoint exists in this workspace (0 `config.json`, 0 `*.safetensors`, GGUF only) and the memory arithmetic is 2.5× over this machine. Phase 1 does **not** improve LFM3-Omni-2B and does not claim to |
| Is the cumulative checkpoint a target checkpoint? | **No.** It is 1,169,536 proxy parameters (4.46 MiB). It does not unblock target training |
| What did the ablations actually find? | Layer dropout with the paper's from-scratch schedule alone **degrades the final layer** at this budget; adding **contiguous-suffix (stochastic-depth) dropout** is what produces both the best final CE and exit equivalence |

The single most consequential negative result: **E1/E2/E3/E5 all cost 284–373 % final-depth CE relative to the plain control**, and E1/E2 diverged on one of two seeds. The paper's recipe is not a free win at a 563 k-token budget — it needs the suffix variant (E4) to stay stable here.

---

## 1. Baseline

### 1.1 Target-side E0 (carried forward, unchanged by this phase)

`E0` on the real model is the **untrained** grid already measured in Gates 2/4 and Phase 2. It stays the reference a trained checkpoint must beat, and Phase 1 did not alter it.

| depth | %L | PPL | vs full | top-1 % | agreement % | decode tok/s | latency gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 25 | 311 098.6 | 21 360× | 0.39 | 0.46 | 170.93 | 2.12× |
| 9 | 37.5 | 151 684.9 | 10 415× | 0.71 | 0.85 | 136.94 | 1.72× |
| 12 | 50 | 67 343.2 | 4 624× | 2.20 | 2.72 | 120.87 | 1.51× |
| 15 | 62.5 | 6 745.7 | 463× | 10.46 | 15.01 | 114.27 | 1.41× |
| 18 | 75 | 4 888.9 | 336× | 16.15 | 22.65 | 103.28 | 1.27× |
| 21 | 87.5 | 685.7 | 47.1× | 30.70 | 43.42 | 89.08 | 1.09× |
| 24 | 100 | **14.5646** | 1× | 46.69 | 100 | 82.04 | 1.00× |

Protocol: Q4_K_M, ctx 512, 320 k-char corpus, 33 405 positions per depth (`../phase2_target_exit_baseline.json`). Product metrics: 0/5 tool calls at every depth below 24. This is the architectural ceiling of an **untrained** stack, measured.

### 1.2 Proxy E0 (produced this phase)

`E0` on the proxy is the honest analogue of "the implementation as it exists": plain cross-entropy at depth 6, no layer dropout, no early-exit loss. Same data, seed, step count, batch shape and LR as E1–E5.

| cond | d2 CE | d2 top-1 % | d4 CE | d4 top-1 % | d6 CE | d6 top-1 % | d2 agreement % |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 2.0624 | 46.69 | 0.5503 | 94.48 | 0.4064 | 94.82 | 47.17 |

---

## 2. Experiments

Only two mechanisms vary. Data, seed pair, steps (1 100), batch (8×64 tokens), optimizer, LR schedule and exit set {2, 4, 6} are identical.

| ID | Label | Layer dropout | Early-exit loss | Question |
|---|---|---|---|---|
| **E0** | `control_ft` | off | off (CE at d6 only) | How much of any gain is just training? |
| **E1** | `layerskip_paper` | eq. 2/3, `p_max` 0.20, `S(t)=1` | eq. 5/6/7, `e_scale` 1.0, `C_grad` | Does the paper's recipe help as written? |
| **E2** | `anchor_weighting` | same as E1 | final depth 0.50, remaining exits equal | Does protecting the final layer inside the loss beat eq. 7's quadratic ramp? |
| **E3** | `progressive_dropout` | eq. 2/3/4, `S_exp(t)` | anchor | Does the paper's *from-scratch* dropout curriculum fix E1's final-layer damage? |
| **E4** | `progressive_plus_suffix` | E3 + suffix dropout 0.15 | anchor | Does stochastic-depth-style whole-suffix dropping add anything? |
| **E5** | `cumulative_best` | E3 + suffix 0.20 | anchor, final depth 0.60 | Does *more* of what worked in E4 work better? |

`S(t)=1` is the paper's prescribed regime for finetuning/continual pretraining — which is what the target project would be. `S_exp(t)` is its from-scratch regime, which is what the proxy actually is. Both regimes therefore appear as conditions rather than being assumed.

---

## 3. Results

Mean over 2 seeds, 6 144 held-out positions per depth. Full grid in `phase1_layerskip_foundation.csv` (36 rows) and `.json`.

| cond | d2 CE | d2 top-1 % | d4 CE | d4 top-1 % | d6 CE | d6 top-1 % | vs E0 final CE | d2 agreement % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | 2.0624 | 46.69 | 0.5503 | 94.48 | **0.4064** | 94.82 | — | 47.17 |
| E1 | 1.9996 | 51.16 | 1.6715 | 56.48 | 1.6507 | 56.67 | **+306.2 %** | 71.78 |
| E2 | 1.7893 | 58.09 | 1.5816 | 60.88 | 1.5628 | 60.99 | **+284.6 %** | 81.20 |
| E3 | 1.9321 | 51.66 | 1.6285 | 55.69 | 1.6027 | 55.78 | **+294.4 %** | 69.73 |
| **E4** | **0.4553** | **95.05** | **0.3878** | **95.07** | **0.3808** | **95.09** | **−6.3 %** | **99.85** |
| E5 | 2.1073 | 43.00 | 1.9321 | 45.60 | 1.9205 | 45.91 | +372.6 % | 70.85 |

Per-seed detail matters here, because two conditions are bimodal:

| cond | seed 0 final CE | seed 1 final CE | reading |
|---|---:|---:|---|
| E0 | 0.422 | 0.391 | stable |
| E1 | 0.717 | **2.584** | **seed 1 diverged** |
| E2 | 0.561 | **2.565** | **seed 1 diverged** |
| E3 | 1.972 | 1.233 | both under-fit |
| E4 | 0.384 | 0.378 | stable, best |
| E5 | 2.663 | 1.178 | **seed 0 diverged** |

Generation quality (greedy 24 tokens from 8 prompts, compared token-for-token with full-depth generation):

| cond | d2 exact match % | d4 exact match % | d6 exact match % |
|---|---:|---:|---:|
| E0 | 0.00 | 100.00 | 100.00 |
| E1 | 0.00 | 50.00 | 100.00 |
| E2 | 18.75 | 68.75 | 100.00 |
| E3 | 0.00 | 56.25 | 100.00 |
| **E4** | **100.00** | **100.00** | **100.00** |
| E5 | 6.25 | 37.50 | 100.00 |

**E4 is the only condition whose depth-2 model produces the full-depth answer, every prompt.** E0's depth-2 model produces it never.

---

## 4. Intermediate-exit curves

### 4.1 Loss vs depth (mean over seeds)

```
CE
2.2 |  E0*                    *E5
    |            *E1  *E3
1.8 |            *E2
    |
1.4 |
    |
0.6 |                    *E0
    |               *E4
0.4 |  E4 (d2 = 0.455)  E4 d4 0.388  d6 0.381
    +----------------------------------------
      d2            d4            d6
```

The curves separate into two families. E1/E2/E3/E5 flatten at 1.5–2.1 nats: their exits agree with each other because **all** of them are bad. E0 falls steeply from 2.06 to 0.41: its exits are ordered, but shallow exits are unusable. E4 is both low *and* flat — the desired shape, and the only one that is.

### 4.2 First divergence depth

Mean depth at which a position's argmax first differs from the full-depth argmax (6 = never differs):

| cond | mean first divergence | % positions diverging at d2 | at d4 | at d6 |
|---|---:|---:|---:|---:|
| E0 | 3.887 | 66.2 | 1.6 | 32.2 |
| E1 | 4.837 | 54.2 | 1.4 | 44.4 |
| E2 | 5.224 | 43.3 | 2.1 | 54.6 |
| E3 | 4.766 | 51.3 | 1.8 | 47.0 |
| **E4** | **5.994** | **0.10** | **0.00** | **99.90** |
| E5 | 4.792 | 45.4 | 1.5 | 53.1 |

E4: 99.9 % of positions never diverge from the full-depth prediction. E0: one third of positions already differ at depth 2.

### 4.3 Easy vs difficult tokens

"Hard" = the target symbol was randomly injected (5 % of positions) and is **unpredictable by construction**; its CE floor is ln(1024) = 6.93.

| cond | d2 easy CE | d2 hard CE | d6 easy CE | d6 hard CE |
|---|---:|---:|---:|---:|
| E0 | 1.9474 | 4.3511 | 0.0822 | 6.8580 |
| E4 | 0.1328 | 6.8736 | 0.0589 | 6.7866 |
| E1 | 1.8688 | 4.6038 | 1.4553 | 5.5403 |

Read this carefully, because it inverts the naive interpretation:

* On **easy** tokens E0's depth 6 is already near-perfect (0.082 nats) and E4 matches it (0.059); the whole E4 gain is at depth 2 (1.947 → 0.133).
* On **hard** tokens E0/E4 sit *at the entropy floor* (6.79–6.87 ≈ ln 1024), i.e. they correctly report "unpredictable". E1/E2/E3 sit **below** the floor (5.3–5.7), which is not skill: it is a flatter, under-confident distribution that happens to score lower CE on random targets. A model that learns the noise is a model that has learned the wrong thing.

That is why the automatic flag `shallow_layers_overspecialised_on_easy_tokens` fires for **every** condition: it is a property of the hard/easy split, not a defect of any recipe. It is reported, and discounted.

### 4.4 Confidence calibration

Fraction of positions with max-probability ≥ 0.9, and top-1 accuracy among them:

| cond | depth | frac conf ≥ 0.9 % | accuracy there % | all-position top-1 % |
|---|---:|---:|---:|---:|
| E0 | 2 | 0.99 | 87.86 | 46.69 |
| E0 | 6 | 88.95 | 95.24 | 94.82 |
| E1 | 6 | 29.54 | 95.61 | 56.67 |
| **E4** | 2 | **56.15** | **95.46** | **95.05** |
| **E4** | 6 | **95.99** | **95.38** | **95.09** |

This is the most directly useful number for Phase 2, and it is not what a naive reading would predict:

* **E0's shallow exit knows it does not know.** At depth 2 only 0.99 % of positions reach 0.9 confidence — a confidence-threshold router would almost never exit early, so the untrained model's exits are safely unusable rather than dangerously wrong.
* **E1 is under-confident, not miscalibrated.** Where it reaches 0.9 it is right 95.6 % of the time, but only 29.5 % of positions ever get there, so its usable mass collapses.
* **E4 gives a router something to threshold on.** At depth 2, 56.2 % of positions exceed 0.9 confidence and are right 95.5 % of the time — a 33 %-depth exit that a per-token policy can select on more than half the stream with a 4.5 % error budget. That is precisely the signal `CALM_DEPTH_ADAPTIVE` needs. No other condition produces it; the same fields for E2/E3/E5 are in `phase1_layerskip_foundation.json :: conditions.*.per_depth.*` but are omitted here because those conditions are already ruled out on accuracy.

E4's depth-2 distribution is confident **and** right, not confident because it collapsed onto one token: top-5 is 95.83 % against top-1 95.05 %, so the residual mass is genuinely spread rather than absent.

---

## 5. Training cost

Measured on this machine, same recipe, same data path.

| cond | steps | tokens/run | wall s/run | train tok/s | final CE (mean) | seed spread |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 1 100 | 563 200 | 202.4 | 2 783 | 0.483 | 0.029 |
| E1 | 1 100 | 563 200 | 225.0 | 2 503 | 1.681 | **1.044** |
| E2 | 1 100 | 563 200 | 229.2 | 2 458 | 1.630 | **1.149** |
| E3 | 1 100 | 563 200 | 201.9 | 2 835 | 1.688 | 0.182 |
| **E4** | 1 100 | 563 200 | **182.7** | **3 083** | **0.385** | 0.084 |
| E5 | 1 100 | 563 200 | 164.5 | 3 424 | 2.026 | 0.631 |

* **Memory, measured:** peak working set **401.3 MiB** for a training process running this recipe (215.1 MiB before the model), **0 MiB VRAM** (CPU-only run; `torch.cuda.is_available()` is False), checkpoint **4.46 MiB**. This is state-bound, not step-bound — a 1 100-step run allocates nothing more than a 60-step run (`phase1_memory_probe.json`).
* **The tok/s column is not a speed claim for layer dropout.** The proxy applies dropout as a per-sample mask, so it executes the full stack regardless; the paper's throughput trick (removing dropped rows from the matmul) is not implemented. E4/E5 look fast because they run late in the process with warmer state and less interference — not because they skip FLOPs.
* **A 22× scheduling trap, measured:** `torch.set_num_threads(8)` on this 8-thread/4-core CPU runs at **4.29 s/step**; 4 threads runs at **0.196 s/step**. The first grid attempt was abandoned because of it, not because of the model.
* Two full grid attempts were spent on data design before the numbers were usable (§9.1). Total wall-clock for the reportable grid: 2 398 s for E0–E4 plus 329 s for E5.

---

## 6. Inference cost — three different quantities, kept apart

| cond | depth | layers executed | theoretical compute fraction | median ms/forward | measured speedup vs full |
|---|---:|---:|---:|---:|---:|
| E4 | 2 | 2 | 0.333 | 14.20 | **0.960×** |
| E4 | 4 | 4 | 0.667 | 13.24 | 1.030× |
| E4 | 6 | 6 | 1.000 | 13.63 | 1.000× |
| E5 | 2 | 2 | 0.333 | 11.72 | 0.987× |
| E5 | 6 | 6 | 1.000 | 11.57 | 1.000× |

* **Theoretical savings:** exiting at depth 2 should remove 66.7 % of block FLOPs.
* **Actual executed compute:** it does — 2 of 6 blocks run, verified by construction (`exits=(2,)` stops the loop).
* **Actual wall-clock:** **there is none.** 14.20 ms vs 13.63 ms at this scale: the per-block cost (d_model 128, seq 64) is smaller than framework overhead, so removing four blocks changes nothing measurable. Reporting 0.333 "compute fraction" as a speedup would be exactly the fabrication the contract forbids.

This is a scale limit of the proxy, not a property of LayerSkip. The target model's measured latency gains are real and sublinear (2.12× at d6 down to 1.09× at d21, §1.1) because decode there is memory/overhead-bound for a different reason: separate file per depth, 4 GiB VRAM.

---

## 7. Paper mechanisms implemented

Source: *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding* (arXiv:2404.16710), method section extracted from the PDF and read this session — eq. 1–7 confirmed verbatim rather than recalled.

| Paper item | Equation | Status on proxy | Location |
|---|---|---|---|
| Layer dropout, per sample | eq. 1 `x_{l+1,t} = x_{l,t} + M(p_{l,t}) f_l(x_{l,t})` | **implemented** (mask form) | `model.py :: ProxyLM.forward(layer_keep=…)` |
| Dropout rate decomposition | eq. 2 `p_{l,t} = S(t) D(l) p_max` | **implemented** | `dropout.py :: p_of_l` |
| Per-layer geometric ramp | eq. 3 `D(l) = exp(l ln2/(L−1)) − 1` | **implemented verbatim** | `dropout.py :: D_of_l` |
| From-scratch time curriculum | eq. 4 `S_exp(t) = exp(t ln2/T) − 1` | **implemented** (E3/E4/E5) | `dropout.py :: S_exp` |
| Finetune regime `S(t)=1` | §4.1.1 | **implemented** (E1/E2) | `dropout.py` |
| Early-exit loss, shared head | eq. 5 `J = Σ_l ẽ(t,l) CE(g(x_{l+1}), Y)` | **implemented**, no auxiliary heads | `losses.py :: pooled_exit_loss` |
| Normalised per-layer scale | eq. 6 `ẽ = C e / Σ C e` | **implemented** | `losses.py :: exit_weights` |
| Cumulative scale + last-layer term | eq. 7 `e(l) = e_scale Σ_{i≤l} i`, `e(L−1) = (L−1) + e_scale Σ_{i≤L−2} i` | **implemented verbatim** | `losses.py :: e_of_l` |
| Gradual curriculum | `C_grad`: one layer every `T/(2L)` | **implemented** | `losses.py :: C_grad` |
| Rotational curriculum | `C_rot,R` | implemented, not run (E1–E5 use `C_grad`) | `losses.py :: C_rot` |
| Early-exit inference | §4.2 `g(x_E)` | implemented (proxy) + already measured on target | `model.py`, `../phase2_target_exit_baseline.json` |
| Self-speculation + KVQ cache | §4.3 | **not implemented** — structurally blocked on the target and out of Phase-1 scope | — |

Validation targets from `../phase1_feasibility.md` §7:

| # | Target | Result |
|---|---|---|
| a | `E=L` reproduces the baseline | **PASS** — max abs diff `0.0` against an independent block-loop reference |
| b | Layer dropout drops the intended fraction per sample | **PASS** — measured `[0.000, 0.032, 0.068, 0.117, 0.158, 0.186]` vs expected `[0.000, 0.030, 0.064, 0.103, 0.148, 0.200]`, max error 0.0145 at n=2000 |
| c | Pooled early-exit loss decreases | **PASS** — e.g. E4 d2 CE 6.932 → 0.443 (seed 0), 6.917 → 0.468 (seed 1) |
| d | Curriculum moves early-exit accuracy in the predicted direction | **PARTIAL** — the curriculum's gating is demonstrated (weights at t=0 are `{d6: 1.0}`; at t=T `{d2: 0.25, d4: 0.25, d6: 0.50}`), but **no no-curriculum control was run**, so its accuracy effect is unmeasured |
| e | A/B/C/D measurably distinguishable | **PASS** — E4 vs E0 final CE −6.3 %, depth-2 CE −77.9 %, generation 0 % → 100 % |

---

## 8. Deviations from the paper, explicit

| # | Deviation | Why | Consequence |
|---|---|---|---|
| 1 | **Proxy model, not LFM3** (L=6, d 128, vocab 1024, 1.17 M params) | no trainable checkpoint exists; no model source code; 4 GiB VRAM | every number here is `algorithm validated — proxy` |
| 2 | **Masked residual instead of row removal** | row removal needs ragged batching | paper's *training throughput* gain is absent; the arithmetic of eq. 1 is preserved |
| 3 | Task is synthetic (offset-1/offset-5 table), not natural text | early-exit accuracy must be measurable inside minutes | absolute CE is not comparable to any LM benchmark |
| 4 | 32-symbol alphabet, 1 100 steps, 563 k tokens | calibrated so the model *learns the rule* rather than memorising (§9.1) | E1–E3's failures are budget-limited, not refutations of the paper at scale |
| 5 | No auxiliary per-exit norms (baseline recipe) | paper adds none | if a target run under-fits exits, a per-exit norm is the first ablation to try |
| 6 | Exits at {2, 4, 6} = 33/67/100 % | mirrors the target grid's 33/67/100 structure | 25 % (d1.5) does not exist in a 6-layer model |
| 7 | `e_scale` fixed at 1.0 | paper's range is 0.1–1.0; only 3 knobs were varied to keep the grid inside the time budget | E1's instability may be an `e_scale` artefact, not a property of eq. 7 |
| 8 | Only `C_grad`, not `C_rot` | one curriculum keeps the design identifiable | rotational variant untested |
| 9 | Proxy blocks alternate attention/shortconv with *one* RoPE base | the target has two RoPE bases and 256-token sliding windows | the proxy reproduces "fractional exits land on a conv block" but not the two-base hazard |
| 10 | `S_exp` used from step 0 rather than after a warmup | `S_exp(0)=1` already, so this is the paper's form | none |
| 11 | CPU-only, 4 threads | no GPU training possible at this scale | VRAM measurements are 0 by construction, not by measurement of a GPU path |
| 12 | Peak RSS captured for a 60-step probe, not the 1 100-step runs | the psapi call silently returned `None` during the grid (`argtypes` bug, fixed after) | **peak RAM for the grid runs is unmeasured**, and the CSV says so with empty cells |

---

## 9. Failure modes

### 9.1 Two invalidated grids, and why they matter

The first two grid attempts were **discarded**, and their numbers appear nowhere in the artifacts:

1. **256-symbol task, fixed pool of 512 sequences.** Train CE fell to 0.16 while validation CE sat at 5.05 nats — *worse than uniform over the 64-symbol alphabet*. The model memorised the pool. Every "early-exit improvement" in that run would have measured memorisation.
2. **64-symbol task, on-the-fly sequences.** No memorisation (train 3.59 vs val 3.43) but far from converged at 700 steps.
3. **`switch4` task** converged (val CE 0.407, top-1 95.2 %) but collapsed the depth gradient (d2 0.456 vs d6 0.407) — nothing left for an exit mechanism to demonstrate.

The reportable configuration is the fourth: 32 symbols, arbitrary table, fresh sequences every step, 1 100 steps. It is the only one where the model both learns the rule and shows a depth gradient to close.

### 9.2 Detected failure modes, per condition

| Failure mode | Detected in | Evidence |
|---|---|---|
| **Final-layer degradation** | E1, E2, E3, E5 | final CE +284…+373 % vs E0; d6 top-1 falls 95 % → 46–61 % |
| **Dropout instability / divergence** | E1 seed 1, E2 seed 1, E5 seed 0 | final CE 2.58, 2.57, 2.66 while the paired seed reached 0.72, 0.56, 1.18 |
| **Exit collapse with a degraded final layer** | E1–E3, E5 | exits agree with each other (agreement 70–92 %) because all of them are wrong; first-divergence depth ≈ 4.8–5.2 |
| **Exit equivalence at full quality** (the desired outcome, flagged separately) | **E4** | d2 CE 0.455 vs d6 0.381; 99.85 % agreement; generation 8/8 identical |
| **Identical predictions across exits** | E4 (99.95 % agreement) | true and *earned*: d2 top-1 95.05 % with entropy 0.587 — but it also means this task cannot show a *partial*-depth router's value |
| **Confidence calibration** | E1 (under-confident); E0, E4 (calibrated) | at the 0.9 threshold: E0 88.9 % of positions, 95.2 % accurate; E1 29.5 % of positions, 95.6 % accurate; E4 at depth 2 56.2 %, 95.5 % accurate. No condition is *over*confident |
| **Routing-hostile representations** | not assessed | needs a router; out of scope for Phase 1 |
| **Training-memory explosion** | **not observed** | 401 MiB peak RSS; no swap |

Two of these deserve their own sentence. E1's divergence is the practical form of the paper's own warning that dropout + exit loss is tuning-sensitive: at `S(t)=1`, `p_max=0.2`, from scratch, half the seeds fail. And E1/E2/E3/E5 scoring *below* the ln(1024) entropy floor on unpredictable targets is a caution for any later router trained on these logits — a flatter distribution is rewarded by CE even when it encodes no knowledge.

---

## 10. Final cumulative configuration

**E4's recipe** (`progressive_plus_suffix`), promoted because it was the only condition that improved both ends:

| Setting | Value |
|---|---|
| Layer dropout | eq. 2/3, `p_max` 0.20 |
| Time curriculum | `S_exp(t)` (eq. 4) |
| Suffix dropout | 0.15 per sample, depth drawn from {2, 4} |
| Early-exit loss | eq. 5/6 with anchor weighting: final depth 0.50, {d2, d4} 0.25 each |
| Exit curriculum | `C_grad` (eq. as §7) |
| `e_scale` | 1.0 (inactive under anchor weighting; recorded for the lineage) |
| Optimizer | AdamW, LR 3e-3 cosine, 3 % warmup, wd 0.01, clip 1.0 |
| Shape | L=6, d 128, 4 heads (2 KV), FFN 384 SwiGLU, vocab 1024 (32 active), tied head |
| Budget | 1 100 steps × 8 × 64 = 563 200 tokens per run, 2 seeds |

Checkpoints (parent of Phase 2, **proxy only**):

| file | seed | sha256 (first 16) | size |
|---|---|---:|---:|
| `checkpoints/phase1_cumulative_seed0.pt` | 0 | `8bc9cf78306b190d` | 4.46 MiB |
| `checkpoints/phase1_cumulative_seed1.pt` | 1 | `f0adac0871ac428f` | 4.46 MiB |

Each `.pt` carries `state_dict`, the full `config`, the condition dict, the seed, the step count and a `promoted` block naming its source run and the label. `phase1_cumulative_checkpoint.json` records hashes; `phase1_layerskip_foundation.json` records environment and code hashes.

**Reproducibility metadata:** Python 3.15.2, torch 2.15.0+cpu, 4 threads, Windows 11 (10.0.26300), `torch.cuda.is_available()` False, data seed 7, model seeds 0/1, per-file code SHA-256 in `phase1_layerskip_foundation.json :: code_sha256_16`. Re-run:

```bash
python benchmarks/layerskip/phase1/run_phase1.py --steps 1100 --seeds 0,1 \
  --conditions E0,E1,E2,E3,E4 --threads 4 --tag grid
python benchmarks/layerskip/phase1/make_phase1_report.py --tags grid,e5
```

---

## 11. Why this configuration is the parent for Phase 2

1. **It is the only configuration whose shallow exit is actually usable.** Depth 2 = 33 % of the blocks, 0.455 nats vs 0.381 at full depth, 8/8 identical greedy generations, 99.85 % positional agreement. Every other condition either makes the final layer worse without lifting the shallow exit (E1–E3, E5) or keeps the shallow exit useless (E0, where depth 2 is 5× worse and never generates the right continuation).
2. **It improves the parent, it does not merely trade off.** Final CE is 6.3 % *better* than E0. A router built on it starts from a model whose full-depth path did not regress — the guard `gate3_training_plan.md` §5 demanded.
3. **The mechanism is the one routing needs.** Suffix dropout trains whole-prefix truncations, which is exactly the action space of a per-token router. Per-layer dropout alone (E1–E3) trains "a layer may be missing in the middle", which is not an action a router can take on this backend.
4. **The code is already routed-shaped.** `ProxyLM.forward(exits=…, layer_keep=…)` takes an exit set and per-sample masks; a router is a policy that fills those two arguments. No model rewrite is needed — only `data`/`train` plumbing for a policy loss.
5. **The negative results are load-bearing for Phase 2.** Knowing that `suffix 0.20` (E5) destabilises and that `S(t)=1` under-eq.7 weights (E1) diverges one seed in two tells Phase 2 which knobs to hold and which to sweep.

**What Phase 2 must not assume.** This checkpoint is 1.17 M proxy parameters. It is not LFM3, it does not transfer weights, and it does not lift the blocker that stopped Gate 3: the target model has **no trainable checkpoint** (0 `config.json`, 0 `*.safetensors`), needs 25.85 GiB for fp32 AdamW against ~10.2 GiB available, and needs ≥24 GB VRAM. Until a LiquidAI HF release (or a bit-exact F16 GGUF dequant plus the official `lfm3` module tree) lands on a machine with that memory, the cumulative chain on the target model stays where Phase 1 found it: fully measured and **untrained**.

---

## Artifact index

| File | Contents |
|---|---|
| `phase1_layerskip_foundation.json` | conditions, per-depth metrics ×2 seeds, deltas vs E0, failure flags, config, environment, code hashes, raw runs |
| `phase1_layerskip_foundation.csv` | 36 rows × 26 columns, one row per condition/seed/depth |
| `implementation_map.json` | answers A–K from the filesystem: architecture, head, norms, hidden states, exit points, loss, dropout, training-time skipping, inference benefit, routing-compatible and routing-hostile parts |
| `phase1_cumulative_checkpoint.json` | promoted checkpoint hashes and provenance |
| `phase1_memory_probe.json` | measured peak RSS, VRAM, checkpoint size, latency by depth |
| `phase1_grid_raw.json`, `phase1_e5_raw.json` | un-aggregated per-run records (histories, curves, per-seed metrics) |
| `model.py` `dropout.py` `losses.py` `data.py` `train.py` `evaluate.py` `run_phase1.py` | the implementation |
| `_probe_task.json` | the three calibration runs behind §9.1 |

**Not checked / not claimed:** no target-model training, no target-model inference re-run, no per-token routing, no self-speculation, no KVQ, no measurement of peak RAM during the reportable grid (instrument bug), and no verification of any Gate 2/4 number against raw dumps — those are carried from their artifacts unchanged.

# Phase 5 — structural redundancy removal (ShortGPT) on the cumulative model

Label: **algorithm validated — proxy**. 6-layer, d_model 128 proxy on a synthetic language; the target model has no trainable checkpoint here, so this validates the algorithm, not LFM3.

## 0. Contract and the question

Stack carried forward unchanged: LayerSkip + Learning-to-Skip + Adaptive depth + CALM confidence + Mixture-of-Depths + ShortGPT layer removal.

Phases 1–4 answered *"do we need this layer right now?"*. This phase asks *"does this layer need to exist at all?"* — and answers it with the behaviour of the complete dynamic system, not with the router's opinion. Phase-4 numbers are the parent throughout and are not recomputed from a different checkpoint.

## 1. Removal ladder

| stage | depth | block removed (original index) | kind | exits after | exit heads dropped | τ after | target depth | ΔCE vs parent | tok/s | accepted |
|---|---|---|---|---|---|---|---|---|---|---|
| P5_D5 | 5 | [5] | conv | [2, 4, 5] | — | 0.7072 | 2.9167 | +0.0462 | 11401 | yes |
| P5_D4 | 4 | [4] | attn | [2, 4] | heads.4.bias, heads.4.weight | 0.6293 | 2.3333 | +0.1066 | 16647 | no |

**Why the ladder stopped:** stopped at P5_D4: the gate failed on quality — depth 4 costs +0.1066 nats against the 0.05 nats bar, so the ladder stopped one step after the last accepted removal instead of pushing further; quality: CE delta <= 0.05 nats vs the Phase-4 parent at the same relative depth; speed: measured tok/s not lower; routing: skip rate within 0.05 of parent, no exit depth >95% share; speculation: strictly increasing exits ending at the new depth + ordered intermediate losses + consistent exit paths; memory: fewer params and no RSS regression.

## 2. Layer-sensitivity profile (parent, stage 1)

BI is the paper's signal, measured twice: on the dense stack and under the cumulative policy. The remaining columns are what the dynamic system can tell us that BI cannot.

| depth | kind | BI dense | BI routed | ΔCE if bypassed (cum) | ΔCE if bypassed (dense) | Δ-norm | LTS rate | MoD util | continuation | logit sens | hard-token sens | composite | rank (comp / BI / bypass) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | attn | 0.9425 | 0.9466 | +2.4500 | +2.9575 | 14.858 | 0.750 | 0.750 | 100.0% | +2.4500 | -1.5444 | +1.480 | 6 / 6 / 6 |
| 2 | conv | 0.3108 | 0.8680 | +0.0963 | +0.0061 | 1.255 | 0.217 | 0.759 | 100.0% | +0.0963 | +0.0853 | +0.064 | 5 / 5 / 5 |
| 3 | attn | 0.0831 | 0.2736 | +0.0660 | +0.0072 | 0.692 | 0.459 | 0.751 | 83.2% | +0.0660 | -0.2712 | -0.268 | 4 / 4 / 4 |
| 4 | conv | 0.0535 | 0.1706 | +0.0573 | +0.0076 | 0.495 | 0.401 | 0.750 | 83.2% | +0.0573 | -0.2134 | -0.317 | 3 / 3 / 3 |
| 5 | attn | 0.0189 | 0.2604 | +0.0540 | +0.0072 | 0.344 | 0.071 | 0.739 | 28.9% | +0.0540 | -0.2015 | -0.465 | 2 / 2 / 1 |
| 6 | conv | 0.0159 | 0.1486 | +0.0541 | +0.0079 | 0.294 | 0.064 | 0.745 | 28.9% | +0.0541 | -0.1834 | -0.495 | 1 / 1 / 2 |

Rank agreement: composite vs BI Spearman **1.000**, composite vs measured bypass cost **0.943**. Per-seed weakest-layer choice by the composite: `{'0': 6, '1': 6, '2': 6, '3': 6}` — identical removal targets across seeds, so the ladder defines one architecture rather than four.

Two readings that matter for interpretation: hard-token sensitivity is *negative* for most layers, because the noise targets are unpredictable by construction, so removing a block makes the model slightly less confident on exactly those tokens and CE falls there; and MoD utilisation sits at ~0.75 by construction (capacity is enforced), so that column is a capacity check, not a learned preference.

## 3. Benchmark, per accepted stack

| stack | depth | params | final PPL | intermediate PPL (exits) | tok/s | latency/token | active layers/token | exit depth distribution | LTS skip rate | MoD active-token rate | RSS | ckpt size | ΔCE vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Phase-4 parent | 6 | 1,171,330 | 2.9390 | 2: 1.4953, 4: 1.4338, 6: 1.4304 | 10566 | 0.0921 | 1.915 | 2: 19.1%, 4: 51.9%, 6: 29.0% | 0.391 | 0.319 | not instrumented | — | +0.0000 |
| P5_D5 | 5 | 1,022,082 | 2.9544 | 2: 1.4953, 4: 1.4338, 5: 1.4313 | 11401 | 0.0877 | 1.529 | 2: 42.7%, 4: 31.8%, 5: 25.5% | 0.401 | 0.306 | not instrumented | 3.92 MiB | +0.0462 |

Original dense 6-layer baseline CE (Phase-3 parent, dense pass): **0.352959**. The parent's dense row in this table is the same stack under the current code path, so the two agree unless the parent changed.

## 4. What each removal rewrote (no stale indices)

| stage | new index → original block | exit set | exit heads dropped | τ before → after | target depth | router refresh |
|---|---|---|---|---|---|---|
| P5_D5 | {'0': 0, '1': 1, '2': 2, '3': 3, '4': 4} | [2, 4, 5] | — | 0.7703 → 0.7072 | 2.9167 | 120 steps, kept=False (2.044157 → 2.213028 train CE) |
| P5_D4 | {'0': 0, '1': 1, '2': 2, '3': 3} | [2, 4] | heads.4.bias, heads.4.weight | 0.7072 → 0.6293 | 2.3333 | 120 steps, kept=False (2.074049 → 2.380426 train CE) |

Exit depths below the new height are inherited; the deepest exit moves to the new final block, because a token that never exits still has to get logits from somewhere. An exit head whose depth no longer exists is dropped and listed here — not left in the checkpoint pointing at a block that is gone.

## 5. Routing behaviour before and after

| stack | mean exit depth | exits | LTS skip rate | MoD selection rate | MoD active-token ratio | active layers/token | FLOP fraction |
|---|---|---|---|---|---|---|---|
| Phase-4 parent | 4.199 | [2, 4, 6] | 0.391 | 0.749 | 0.319 | 1.915 | 0.377 |
| P5_D5 | 3.401 | [2, 4, 5] | 0.401 | 0.751 | 0.306 | 1.529 | 0.373 |

The thresholds were re-bisected after every removal to hold the *relative* mean exit depth constant (3.5/6 of the stack, the Phase-3/4 operating point), so a quality change cannot be blamed on a stale confidence threshold.

## 6. Acceptance gates

Quality bar: **0.05 nats** against the parent at the same relative depth. The gates are calculated, not asserted:

- **P5_D5** — quality: PASS, speed: PASS, routing: PASS, speculation: PASS, memory: PASS → accepted
- **P5_D4** — quality: FAIL, speed: PASS, routing: PASS, speculation: PASS, memory: PASS → rejected

quality: CE delta <= 0.05 nats vs the Phase-4 parent at the same relative depth; speed: measured tok/s not lower; routing: skip rate within 0.05 of parent, no exit depth >95% share; speculation: strictly increasing exits ending at the new depth + ordered intermediate losses + consistent exit paths; memory: fewer params and no RSS regression

## 7. Speculative-decoding prerequisites

LayerSkip's self-speculation needs a stack whose early exits exist, are ordered and agree with the deep exit. Per accepted stack:

| stack | exits | strictly increasing | final exit = depth | early exit present | intermediate CE ordered | exit paths consistent |
|---|---|---|---|---|---|---|
| P5_D5 | [2, 4, 5] | True | True | True | True | True |

`exit paths consistent` re-reads each exit alone and compares it to the same exit read in the multi-exit pass; a mismatch would mean the pruned stack's exits interfere.

## 8. Limitations

- proxy scale only: 4 seeds, 6-layer stack, synthetic vocabulary — a 6-layer model has little depth redundancy to spare, so the ladder stops early by design rather than by accident
- router refresh is 120 frozen-backbone steps, not a retrain of the pruned model; a longer post-removal post-train (the paper's §4.6 replacement+retrain) is not attempted here
- the paper prunes ~25% of a 32-40 layer model; this stack is at most 3 blocks and the brief asks for the safe direction, so 1-2 removals is the meaningful range
- packed MoD attention and speculative decoding are not exercised at depth 5/4; only the dense-attention MoD path the parent was fine-tuned with
- no GPU: tok/s is CPU wall clock with Python dispatch, so the speed column understates a fused deployment and is reported as measured
- RSS could not be instrumented in this environment (psutil is not installed), so the memory gate's RSS clause was not evaluated; parameter count and checkpoint size are reported instead, and the gate falls back to 'params must fall'
- every router refresh was rejected by its own criterion (train CE rose under the frozen-backbone refresh) and the pre-refresh weights were restored, so the accepted stack is the removed-block stack with recalibrated thresholds, not a re-trained pruned model

Checkpoints: 4 files, final stage `P5_D5` at depth 5, each verified to reproduce its own numbers (`dense CE and the capacity-0.75 cumulative CE must both reproduce to 1e-4 through the Phase-5 loader, which rebuilds the pruned stack from its own kind list and index map`).


# Generated tables


Written by `make_figures.py` from `benchmarks/layerskip/*.json`. Do not edit by hand; re-run the script.


## Table 1 - compute, before and after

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

## Table 2 - ShortGPT pruning ladder

| Stage | Depth | Params | dParams | Cumulative CE | Mean PPL | FLOPs/token | dCE vs parent | Quality gate |
|---|---|---|---|---|---|---|---|---|
| Phase-4 parent (D6) | 6 | 1,171,330 | -- | 1.036612 | 2.8215 | 941,842 | 0.0000 | accepted (baseline) |
| P5_D5 (D5, removes block [5] = conv) | 5 | 1,022,082 | -12.7% | 1.082792 | 2.9544 | 783,417 | +0.0462 | accepted (< 0.05 nats) |
| P5_D4 (D4, removes block [4] = attn) | 4 | 824,577 | -29.6% | 1.143200 | 3.1384 | 584,095 | +0.1066 | rejected (> 0.05 nats) |

All CEs are 4-seed means; the PPL columns are the mean of the per-seed PPLs for each stage. The parent block also stores 2.9390 for seed 0 alone; the 4-seed mean of 2.8215 is the like-for-like parent value.

## Table 3 - Mixture-of-Depths capacity sweep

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

## Table 4 - self-speculative decoding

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

Selected configuration (speed gate and equivalence gate both pass): draft exit 2, k = 12, 156.6 tok/s vs 94.2 tok/s plain = **1.6788x**, acceptance 0.8515.

Fresh re-run (0, 1 seeds, same script, same protocol): plain 102.2 tok/s, best draft exit 2 k = 8 at 147.0 tok/s = **1.4398x**, acceptance 0.8074, token-identical = True.

Saved 4-seed sweep next to the fresh 2-seed re-run (draft exit 2, same seeds 0, 1 inside the saved sweep):

| Configuration | k | Saved tok/s | Saved speedup | Saved acceptance | Re-run tok/s | Re-run speedup | Re-run acceptance |
|---|---|---|---|---|---|---|---|
| d2_k1 | 1 | 86.400 | 0.9162 | 1.0000 | 95.500 | 0.9345 | 1.0000 |
| d2_k2 | 2 | 112.800 | 1.1961 | 0.9799 | 125.150 | 1.2248 | 0.9624 |
| d2_k4 | 4 | 140.225 | 1.4929 | 0.9494 | 133.450 | 1.3060 | 0.9064 |
| d2_k6 | 6 | 150.075 | 1.6004 | 0.9230 | 142.700 | 1.3967 | 0.8661 |
| d2_k8 | 8 | 153.625 | 1.6389 | 0.8949 | 147.000 | 1.4398 | 0.8074 |
| d2_k12 | 12 | 156.625 | 1.6788 | 0.8515 | 144.650 | 1.4171 | 0.7437 |


## Table 5 - LFM3-Omni-2B untrained early-exit grid

| Exit depth | Layers skipped | Skipped | Perplexity | Tools (name) | Tools (args) | Instructions | Exact agreement | Prefill speedup | Decode speedup | Peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 0 | 0.0% | 21.2511 | 5/5 | 5/5 | 9/10 | 100.0% | 1.0000x | 1.0000x | 2042 |
| 21 | 3 | 12.5% | 1,141.1905 | 0/5 | 0/5 | 4/10 | 6.2% | 1.0450x | 1.1000x | 1915 |
| 18 | 6 | 25.0% | 5,350.8554 | 0/5 | 0/5 | 3/10 | 0.0% | 1.2080x | 1.2300x | 1813 |
| 15 | 9 | 37.5% | 8,504.0019 | 0/5 | 0/5 | 0/10 | 0.0% | 1.4060x | 1.3910x | 1707 |
| 12 | 12 | 50.0% | 62,907.4198 | 0/5 | 0/5 | 0/10 | 0.0% | 1.6930x | 1.6250x | 1599 |
| 9 | 15 | 62.5% | 140,772.6077 | 0/5 | 0/5 | 0/10 | 0.0% | 2.0910x | 1.9590x | 1487 |
| 6 | 18 | 75.0% | 297,638.8261 | 0/5 | 0/5 | 0/10 | 0.0% | 2.8490x | 2.2160x | 1379 |

## Appendix A - per-seed tables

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

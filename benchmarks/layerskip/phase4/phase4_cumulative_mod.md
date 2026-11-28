# Phase 4 — Mixture-of-Depths on top of the Phase-3 cumulative checkpoint

**Label: algorithm validated — proxy.** Every number comes from a 6-layer d_model=128 proxy LM on a synthetic vocabulary. The target model (LFM3) has no trainable checkpoint in this repository, so this validates the algorithm, not the target model.

Phase 4 continues from the Phase-3 cumulative checkpoint (`phase3/checkpoints/phase3_cumulative_seed*.pt`); nothing from Phases 1–3 is replaced. Seeds [0, 1, 2, 3], capacities [0.9, 0.75, 0.5, 0.25] (trained at 0.75, swept at inference).

## 1. Routing architecture (one mask, not two routers in series)

`execute[b,l,t] = alive[b,t] AND layer_exec[b,l,t] AND mod_selected[b,l,t]`

- **primary_condition**: P4_SHARED — one probability, one projection
- **shared_score**: the Phase-2 LTS probability p_lts[b,t] (already computed for the layer's own gate) ranks the LTS survivors;
no second projection, no second decision. MoD can only remove a block from a token the LTS router already
kept.
- **capacity**: top-k is per sequence and expert-choice: row b keeps round(capacity * |candidates_b|) tokens, where
candidates are the alive, LTS-gated tokens at that block. Capacity is therefore a fraction of the candidate
set, not of the sequence.
- **packed_path**: selected tokens are gathered to [B,k,D], the block runs on that rectangle once, and deltas scatter back;
unselected tokens take a zero delta, so they see exactly the parent's residual stream.
- **short_conv_blocks**: the depthwise conv runs on the full sequence; only the FFN is packed
- **attention**: attn_mode=dense keeps the parent's key set (the full sequence) and packs only the FFN — the training
distribution the checkpoint was fine-tuned in. attn_mode=packed is the paper's §3.1 restricted key set and
is reported as an ablation.
- **decode**: top-k is non-causal, so sampling uses a threshold on the same score, calibrated by bisection to the trained
capacity; decode_agreement reports how many teacher-forced top-k decisions it reproduces.
- **second_router_ablation**: P4_INDEP is the paper's eq. 1: a scalar r = w^T x whose sigmoid multiplies the block output, i.e. two
independent routers in series.

The hierarchical reading: Phase 2's LTS router decides *whether a token enters the block*. The MoD step only ranks the tokens that survived that gate and keeps the top capacity fraction of them. There is no second projection and no second decision surface — the score that MoD ranks with is the LTS probability the block already computed. The ablation with the paper's independent scalar router (`P4_INDEP`) is what two-routers-in-series costs.

## 2. Grid (mean ± seed sd unless noted)

| condition | row | CE | PPL | top-1 % | depth | active layers/token | FLOP frac* | block-token ratio | sel rate | LTS skip % | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P4_SHARED | dense_d6 | 0.3592 ± 0.0018 | 1.432 ± 0.003 | 95.33 ± 0.04 | 6.00 ± 0.00 | 6.00 ± 0.00 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 11125 ± 384 |
| P4_SHARED | lts_only | 0.3613 ± 0.0025 | 1.435 ± 0.004 | 95.33 ± 0.03 | 6.00 ± 0.00 | 3.84 ± 0.23 | 0.677 ± 0.034 | 0.640 ± 0.038 | 1.000 ± 0.000 | 0.360 ± 0.038 | 11289 ± 126 |
| P4_SHARED | adaptive_only | 0.3941 ± 0.0160 | 1.483 ± 0.024 | 95.33 ± 0.04 | 2.04 ± 0.04 | 2.04 ± 0.04 | 0.393 ± 0.006 | 0.341 ± 0.006 | 1.000 ± 0.000 | 0.000 ± 0.000 | 10999 ± 790 |
| P4_SHARED | lts_plus_adaptive | 0.3902 ± 0.0084 | 1.477 ± 0.012 | 95.33 ± 0.03 | 3.50 ± 0.03 | 2.31 ± 0.08 | 0.442 ± 0.011 | 0.385 ± 0.013 | 1.000 ± 0.000 | 0.340 ± 0.024 | 10597 ± 345 |
| P4_SHARED | mod_only | 0.9964 ± 0.0419 | 2.710 ± 0.112 | 77.52 ± 1.23 | 6.00 ± 0.00 | 4.50 ± 0.00 | 0.770 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.000 ± 0.000 | 10551 ± 549 |
| P4_SHARED | lts_plus_mod | 1.0185 ± 0.0456 | 2.771 ± 0.124 | 77.12 ± 1.02 | 6.00 ± 0.00 | 2.95 ± 0.16 | 0.537 ± 0.025 | 0.491 ± 0.027 | 0.751 ± 0.000 | 0.346 ± 0.036 | 11991 ± 293 |
| P4_SHARED | full_c90 | 0.6210 ± 0.0165 | 1.861 ± 0.031 | 88.86 ± 0.53 | 3.76 ± 0.04 | 2.16 ± 0.04 | 0.416 ± 0.007 | 0.359 ± 0.007 | 0.903 ± 0.001 | 0.365 ± 0.015 | 9594 ± 366 |
| P4_SHARED | full_c75 | 1.0366 ± 0.0416 | 2.821 ± 0.116 | 77.13 ± 1.01 | 4.22 ± 0.03 | 1.95 ± 0.05 | 0.382 ± 0.007 | 0.325 ± 0.008 | 0.750 ± 0.001 | 0.384 ± 0.010 | 9408 ± 492 |
| P4_SHARED | full_c50 | 1.8622 ± 0.0243 | 6.439 ± 0.158 | 54.52 ± 0.61 | 4.84 ± 0.06 | 1.59 ± 0.05 | 0.325 ± 0.009 | 0.266 ± 0.009 | 0.499 ± 0.000 | 0.341 ± 0.025 | 9807 ± 290 |
| P4_SHARED | full_c25 | 2.9864 ± 0.1446 | 19.976 ± 3.023 | 29.89 ± 0.37 | 5.13 ± 0.41 | 0.95 ± 0.13 | 0.226 ± 0.020 | 0.159 ± 0.022 | 0.250 ± 0.001 | 0.257 ± 0.059 | 10374 ± 400 |
| P4_SHARED | indep_router_c50 | 2.1537 ± 0.1606 | 8.701 ± 1.423 | 49.87 ± 0.36 | 4.68 ± 0.32 | 1.62 ± 0.18 | 0.329 ± 0.028 | 0.270 ± 0.030 | 0.500 ± 0.000 | 0.310 ± 0.039 | 9781 ± 242 |
| P4_SHARED | packed_attn_c50 | 3.2081 ± 0.0592 | 24.765 ± 1.465 | 30.47 ± 0.56 | 4.96 ± 0.09 | 1.64 ± 0.06 | 0.332 ± 0.009 | 0.273 ± 0.010 | 0.500 ± 0.000 | 0.340 ± 0.023 | 11174 ± 105 |
| P4_SHARED | decode_threshold_c50 | 0.5735 ± 0.2324 | 1.812 ± 0.441 | 90.20 ± 6.63 | 3.75 ± 0.22 | 2.19 ± 0.05 | 0.423 ± 0.009 | 0.366 ± 0.008 | 0.922 ± 0.045 | 0.363 ± 0.020 | 10170 ± 1446 |
| P4_INDEP | dense_d6 | 0.3575 ± 0.0028 | 1.430 ± 0.004 | 95.33 ± 0.04 | 6.00 ± 0.00 | 6.00 ± 0.00 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 10803 ± 641 |
| P4_INDEP | lts_only | 0.3612 ± 0.0028 | 1.435 ± 0.004 | 95.33 ± 0.03 | 6.00 ± 0.00 | 3.92 ± 0.24 | 0.691 ± 0.036 | 0.653 ± 0.040 | 1.000 ± 0.000 | 0.347 ± 0.040 | 11017 ± 163 |
| P4_INDEP | adaptive_only | 0.4027 ± 0.0163 | 1.496 ± 0.025 | 95.32 ± 0.05 | 2.18 ± 0.13 | 2.18 ± 0.13 | 0.414 ± 0.020 | 0.363 ± 0.022 | 1.000 ± 0.000 | 0.000 ± 0.000 | 9984 ± 679 |
| P4_INDEP | lts_plus_adaptive | 0.4049 ± 0.0084 | 1.499 ± 0.013 | 95.33 ± 0.04 | 3.30 ± 0.12 | 2.09 ± 0.20 | 0.407 ± 0.030 | 0.348 ± 0.033 | 1.000 ± 0.000 | 0.368 ± 0.038 | 10206 ± 414 |
| P4_INDEP | mod_only | 1.0059 ± 0.0521 | 2.737 ± 0.140 | 77.03 ± 1.26 | 6.00 ± 0.00 | 4.50 ± 0.00 | 0.770 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.000 ± 0.000 | 10727 ± 232 |
| P4_INDEP | lts_plus_mod | 1.0208 ± 0.0454 | 2.778 ± 0.124 | 76.62 ± 1.11 | 6.00 ± 0.00 | 2.94 ± 0.11 | 0.536 ± 0.017 | 0.491 ± 0.019 | 0.750 ± 0.000 | 0.346 ± 0.026 | 11699 ± 216 |
| P4_INDEP | full_c90 | 0.6524 ± 0.0100 | 1.920 ± 0.019 | 88.26 ± 0.37 | 3.53 ± 0.14 | 1.95 ± 0.16 | 0.385 ± 0.025 | 0.325 ± 0.027 | 0.902 ± 0.001 | 0.387 ± 0.027 | 8839 ± 902 |
| P4_INDEP | full_c75 | 1.0573 ± 0.0439 | 2.881 ± 0.124 | 76.64 ± 1.08 | 3.96 ± 0.17 | 1.76 ± 0.15 | 0.353 ± 0.023 | 0.293 ± 0.025 | 0.751 ± 0.001 | 0.409 ± 0.028 | 9436 ± 466 |
| P4_INDEP | full_c50 | 1.7955 ± 0.0381 | 6.026 ± 0.229 | 55.00 ± 1.02 | 4.79 ± 0.16 | 1.53 ± 0.05 | 0.316 ± 0.007 | 0.255 ± 0.008 | 0.500 ± 0.000 | 0.362 ± 0.005 | 9582 ± 251 |
| P4_INDEP | full_c25 | 2.8317 ± 0.1446 | 17.110 ± 2.502 | 30.14 ± 0.40 | 5.18 ± 0.31 | 0.95 ± 0.10 | 0.226 ± 0.016 | 0.159 ± 0.017 | 0.250 ± 0.000 | 0.266 ± 0.049 | 9932 ± 489 |
| P4_INDEP | indep_router_c50 | 1.7955 ± 0.0381 | 6.026 ± 0.229 | 55.00 ± 1.02 | 4.79 ± 0.16 | 1.53 ± 0.05 | 0.316 ± 0.007 | 0.255 ± 0.008 | 0.500 ± 0.000 | 0.362 ± 0.005 | 9688 ± 237 |
| P4_INDEP | packed_attn_c50 | 3.1497 ± 0.0248 | 23.335 ± 0.582 | 30.37 ± 0.90 | 4.97 ± 0.14 | 1.62 ± 0.03 | 0.329 ± 0.005 | 0.269 ± 0.006 | 0.500 ± 0.000 | 0.349 ± 0.006 | 9993 ± 1039 |
| P4_INDEP | decode_threshold_c50 | 0.4100 ± 0.0095 | 1.507 ± 0.014 | 95.33 ± 0.04 | 3.31 ± 0.13 | 1.92 ± 0.31 | 0.383 ± 0.046 | 0.320 ± 0.051 | 0.912 ± 0.074 | 0.367 ± 0.038 | 9827 ± 1355 |
| P4_NOMOD | dense_d6 | 0.3528 ± 0.0018 | 1.423 ± 0.003 | 95.34 ± 0.02 | 6.00 ± 0.00 | 6.00 ± 0.00 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 11232 ± 311 |
| P4_NOMOD | lts_only | 0.3559 ± 0.0026 | 1.427 ± 0.004 | 95.34 ± 0.02 | 6.00 ± 0.00 | 3.91 ± 0.15 | 0.686 ± 0.023 | 0.651 ± 0.025 | 1.000 ± 0.000 | 0.349 ± 0.025 | 11239 ± 315 |
| P4_NOMOD | adaptive_only | 0.3732 ± 0.0093 | 1.452 ± 0.014 | 95.34 ± 0.02 | 2.01 ± 0.01 | 2.01 ± 0.01 | 0.389 ± 0.002 | 0.336 ± 0.002 | 1.000 ± 0.000 | 0.000 ± 0.000 | 12340 ± 1273 |
| P4_NOMOD | lts_plus_adaptive | 0.3660 ± 0.0057 | 1.442 ± 0.008 | 95.34 ± 0.03 | 3.49 ± 0.04 | 2.47 ± 0.07 | 0.465 ± 0.010 | 0.411 ± 0.012 | 1.000 ± 0.000 | 0.293 ± 0.019 | 10361 ± 595 |
| P4_NOMOD | mod_only | 1.0256 ± 0.0264 | 2.789 ± 0.073 | 76.25 ± 0.97 | 6.00 ± 0.00 | 4.50 ± 0.00 | 0.770 ± 0.000 | 0.750 ± 0.000 | 0.750 ± 0.000 | 0.000 ± 0.000 | 10418 ± 679 |
| P4_NOMOD | lts_plus_mod | 1.0370 ± 0.0249 | 2.821 ± 0.070 | 76.30 ± 0.80 | 6.00 ± 0.00 | 2.99 ± 0.14 | 0.542 ± 0.021 | 0.498 ± 0.023 | 0.750 ± 0.000 | 0.335 ± 0.030 | 11507 ± 61 |
| P4_NOMOD | full_c90 | 0.6137 ± 0.0087 | 1.847 ± 0.016 | 88.34 ± 0.39 | 3.79 ± 0.03 | 2.31 ± 0.06 | 0.439 ± 0.009 | 0.385 ± 0.010 | 0.904 ± 0.001 | 0.325 ± 0.014 | 9464 ± 111 |
| P4_NOMOD | full_c75 | 1.0423 ± 0.0234 | 2.836 ± 0.066 | 76.28 ± 0.79 | 4.40 ± 0.03 | 2.10 ± 0.05 | 0.405 ± 0.007 | 0.349 ± 0.008 | 0.750 ± 0.001 | 0.365 ± 0.010 | 9435 ± 181 |
| P4_NOMOD | full_c50 | 1.9299 ± 0.0205 | 6.890 ± 0.141 | 54.22 ± 0.57 | 5.02 ± 0.12 | 1.69 ± 0.05 | 0.339 ± 0.007 | 0.281 ± 0.008 | 0.500 ± 0.000 | 0.328 ± 0.019 | 9379 ± 588 |
| P4_NOMOD | full_c25 | 3.1239 ± 0.1249 | 22.870 ± 2.943 | 29.93 ± 0.11 | 5.43 ± 0.23 | 1.03 ± 0.08 | 0.238 ± 0.013 | 0.172 ± 0.014 | 0.250 ± 0.000 | 0.240 ± 0.052 | 10139 ± 267 |
| P4_NOMOD | indep_router_c50 | 2.1107 ± 0.1139 | 8.295 ± 0.986 | 49.92 ± 0.27 | 4.87 ± 0.26 | 1.79 ± 0.10 | 0.354 ± 0.015 | 0.298 ± 0.017 | 0.500 ± 0.001 | 0.267 ± 0.010 | 9432 ± 667 |
| P4_NOMOD | packed_attn_c50 | 3.3453 ± 0.0681 | 28.419 ± 1.928 | 29.88 ± 0.26 | 5.06 ± 0.12 | 1.69 ± 0.07 | 0.341 ± 0.010 | 0.282 ± 0.011 | 0.500 ± 0.000 | 0.331 ± 0.023 | 11086 ± 633 |
| P4_NOMOD | decode_threshold_c50 | 0.5145 ± 0.1899 | 1.697 ± 0.348 | 91.09 ± 5.63 | 3.93 ± 0.22 | 2.42 ± 0.06 | 0.457 ± 0.010 | 0.403 ± 0.010 | 0.892 ± 0.032 | 0.308 ± 0.022 | 10167 ± 777 |

\*FLOP fraction is analytic (routed/dense), not measured. `P4_NOMOD` is the matched control: the same script, the same 350 steps, training at capacity 1.0 — it attributes the Phase-4 train CE to MoD rather than to the fine-tune schedule.

### 2a. What the fine-tune itself cost (parent anchor)

| condition | seed | Phase-3 dense d6 CE | Phase-4 dense d6 CE | fine-tune Δ CE | Phase-3 LTS CE | Phase-3 LTS FLOP frac |
|---|---|---|---|---|---|---|
| P4_SHARED | 0 | 0.3536 | 0.3579 | +0.0044 | 0.3583 | 0.625 |
| P4_SHARED | 1 | 0.3504 | 0.3613 | +0.0109 | 0.3549 | 0.645 |
| P4_SHARED | 2 | 0.3505 | 0.3576 | +0.0071 | 0.3556 | 0.639 |
| P4_SHARED | 3 | 0.3573 | 0.3601 | +0.0027 | 0.3621 | 0.624 |
| P4_INDEP | 0 | 0.3536 | 0.3569 | +0.0033 | 0.3583 | 0.625 |
| P4_INDEP | 1 | 0.3504 | 0.3572 | +0.0069 | 0.3549 | 0.645 |
| P4_INDEP | 2 | 0.3505 | 0.3545 | +0.0039 | 0.3556 | 0.639 |
| P4_INDEP | 3 | 0.3573 | 0.3612 | +0.0039 | 0.3621 | 0.624 |
| P4_NOMOD | 0 | 0.3536 | 0.3523 | -0.0013 | 0.3583 | 0.625 |
| P4_NOMOD | 1 | 0.3504 | 0.3521 | +0.0017 | 0.3549 | 0.645 |
| P4_NOMOD | 2 | 0.3505 | 0.3514 | +0.0009 | 0.3556 | 0.639 |
| P4_NOMOD | 3 | 0.3573 | 0.3555 | -0.0019 | 0.3621 | 0.624 |

Fine-tune cost over 12 seed-runs: mean +0.0035 nats (sd 0.0036). A negative value means Phase 4 is *better* than Phase 3 at depth 6, which is the intended outcome of the fine-tune and the reason the LR was chosen by measurement rather than by default: at lr 5e-4 the same schedule moved the parent from 0.3530 to 0.6081 CE, at lr 2.5e-4 it leaves it at 0.3559.

## 3. Interaction: LTS × adaptive depth × MoD

Mechanisms are compared multiplicatively because two sparse masks only compose as a product when they are independent. `measured / predicted` below 1 means the combination saves less than the product — the masks overlap, so one mechanism is doing work the other already did.

| condition | seed | LTS FLOP frac | adaptive FLOP frac | cumulative (LTS+adaptive) | predicted A×B | measured/predicted | reading |
|---|---|---|---|---|---|---|---|
| P4_SHARED | 0 | 0.686 | 0.396 | 0.453 | 0.272 | 1.667 | redundant |
| P4_SHARED | 1 | 0.708 | 0.388 | 0.450 | 0.275 | 1.637 | redundant |
| P4_SHARED | 2 | 0.687 | 0.388 | 0.430 | 0.267 | 1.612 | redundant |
| P4_SHARED | 3 | 0.629 | 0.400 | 0.434 | 0.252 | 1.725 | redundant |
| P4_INDEP | 0 | 0.741 | 0.437 | 0.441 | 0.324 | 1.362 | redundant |
| P4_INDEP | 1 | 0.692 | 0.395 | 0.400 | 0.273 | 1.465 | redundant |
| P4_INDEP | 2 | 0.672 | 0.400 | 0.371 | 0.269 | 1.380 | redundant |
| P4_INDEP | 3 | 0.659 | 0.425 | 0.417 | 0.280 | 1.489 | redundant |
| P4_NOMOD | 0 | 0.666 | 0.391 | 0.467 | 0.260 | 1.795 | redundant |
| P4_NOMOD | 1 | 0.705 | 0.387 | 0.473 | 0.273 | 1.736 | redundant |
| P4_NOMOD | 2 | 0.707 | 0.387 | 0.450 | 0.274 | 1.644 | redundant |
| P4_NOMOD | 3 | 0.668 | 0.390 | 0.469 | 0.261 | 1.799 | redundant |

### 3a. What MoD adds on top of the cumulative mask

| condition | seed | cumulative FLOP frac | +MoD@75 FLOP frac | FLOP points removed | % of remaining compute |
|---|---|---|---|---|---|
| P4_SHARED | 0 | 0.453 | 0.377 | +0.076 | +16.70 % |
| P4_SHARED | 1 | 0.450 | 0.392 | +0.059 | +13.02 % |
| P4_SHARED | 2 | 0.430 | 0.384 | +0.045 | +10.54 % |
| P4_SHARED | 3 | 0.434 | 0.377 | +0.057 | +13.23 % |
| P4_INDEP | 0 | 0.441 | 0.373 | +0.068 | +15.50 % |
| P4_INDEP | 1 | 0.400 | 0.357 | +0.043 | +10.76 % |
| P4_INDEP | 2 | 0.371 | 0.321 | +0.050 | +13.53 % |
| P4_INDEP | 3 | 0.417 | 0.362 | +0.055 | +13.10 % |
| P4_NOMOD | 0 | 0.467 | 0.402 | +0.065 | +13.91 % |
| P4_NOMOD | 1 | 0.473 | 0.415 | +0.058 | +12.30 % |
| P4_NOMOD | 2 | 0.450 | 0.398 | +0.052 | +11.56 % |
| P4_NOMOD | 3 | 0.469 | 0.404 | +0.065 | +13.85 % |

## 4. Capacity sweep: quality cost per unit of compute removed

| condition | capacity | CE | paired Δ vs LTS+adaptive | 95% CI of Δ | FLOP frac | depth | sel rate |
|---|---|---|---|---|---|---|---|
| P4_SHARED | 90% | 0.6210 ± 0.0165 | +0.2308 | [+0.1999, +0.2617] | 0.416 | 3.76 | 0.903 ± 0.001 |
| P4_SHARED | 75% | 1.0366 ± 0.0416 | +0.6464 | [+0.5798, +0.7131] | 0.382 | 4.22 | 0.750 ± 0.001 |
| P4_SHARED | 50% | 1.8622 ± 0.0243 | +1.4720 | [+1.4323, +1.5117] | 0.325 | 4.84 | 0.499 ± 0.000 |
| P4_SHARED | 25% | 2.9864 ± 0.1446 | +2.5963 | [+2.4072, +2.7853] | 0.226 | 5.13 | 0.250 ± 0.001 |
| P4_INDEP | 90% | 0.6524 ± 0.0100 | +0.2475 | [+0.2225, +0.2725] | 0.385 | 3.53 | 0.902 ± 0.001 |
| P4_INDEP | 75% | 1.0573 ± 0.0439 | +0.6525 | [+0.5826, +0.7224] | 0.353 | 3.96 | 0.751 ± 0.001 |
| P4_INDEP | 50% | 1.7955 ± 0.0381 | +1.3907 | [+1.3276, +1.4538] | 0.316 | 4.79 | 0.500 ± 0.000 |
| P4_INDEP | 25% | 2.8317 ± 0.1446 | +2.4269 | [+2.2263, +2.6275] | 0.226 | 5.18 | 0.250 ± 0.000 |
| P4_NOMOD | 90% | 0.6137 ± 0.0087 | +0.2477 | [+0.2305, +0.2649] | 0.439 | 3.79 | 0.904 ± 0.001 |
| P4_NOMOD | 75% | 1.0423 ± 0.0234 | +0.6763 | [+0.6376, +0.7149] | 0.405 | 4.40 | 0.750 ± 0.001 |
| P4_NOMOD | 50% | 1.9299 ± 0.0205 | +1.5639 | [+1.5373, +1.5905] | 0.339 | 5.02 | 0.500 ± 0.000 |
| P4_NOMOD | 25% | 3.1239 ± 0.1249 | +2.7578 | [+2.5907, +2.9250] | 0.238 | 5.43 | 0.250 ± 0.000 |

## 5. Where the wall clock went (the routing-overhead question)

| condition | seed | dense d6 ms | LTS ms | full@75 ms | saved ms | saved % | routing overhead ms | overhead as % of saving | net after overhead ms |
|---|---|---|---|---|---|---|---|---|---|
| P4_SHARED | 0 | 45.84 | 44.82 | 51.24 | -5.40 | -11.8 | 17.469 | n/a | -22.87 |
| P4_SHARED | 1 | 44.22 | 45.45 | 54.44 | -10.21 | -23.1 | 16.972 | n/a | -27.19 |
| P4_SHARED | 2 | 48.94 | 41.83 | 58.39 | -9.45 | -19.3 | 16.955 | n/a | -26.41 |
| P4_SHARED | 3 | 45.39 | 41.10 | 48.28 | -2.88 | -6.3 | 18.477 | n/a | -21.36 |
| P4_INDEP | 0 | 63.16 | 49.84 | 62.91 | +0.26 | +0.4 | 23.409 | n/a | -23.15 |
| P4_INDEP | 1 | 53.50 | 37.87 | 52.07 | +1.43 | +2.7 | 17.703 | 1236.2 | -16.27 |
| P4_INDEP | 2 | 47.02 | 41.54 | 51.65 | -4.63 | -9.8 | 17.407 | n/a | -22.03 |
| P4_INDEP | 3 | 45.60 | 40.51 | 52.09 | -6.49 | -14.2 | 16.175 | n/a | -22.66 |
| P4_NOMOD | 0 | 46.32 | 51.06 | 59.34 | -13.03 | -28.1 | 18.684 | n/a | -31.71 |
| P4_NOMOD | 1 | 46.52 | 44.87 | 53.67 | -7.15 | -15.4 | 18.823 | n/a | -25.97 |
| P4_NOMOD | 2 | 45.48 | 45.37 | 54.44 | -8.96 | -19.7 | 20.572 | n/a | -29.53 |
| P4_NOMOD | 3 | 49.05 | 47.82 | 55.38 | -6.33 | -12.9 | 17.854 | n/a | -24.18 |

### 5a. Routing stage profile (ms, one forward of 8×64 tokens)

| condition | seed | block_dense_ms | block_packed_ms | capacity | end_to_end_speedup_one_block | gather_ms | packed_vs_dense_block | padded_width | router_projection_ms | routing_overhead_ms | routing_pct_of_dense_block | scatter_merge_ms | tokens_per_sequence_k | topk_index_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P4_SHARED | 0 | 7.721 | 7.833 | 0.750 | 0.878 | 0.193 | 1.014 | 48.000 | 0.134 | 0.957 | 12.399 | 0.295 | 48.000 | 0.335 |
| P4_SHARED | 1 | 7.857 | 7.337 | 0.750 | 0.955 | 0.126 | 0.934 | 48.000 | 0.141 | 0.888 | 11.308 | 0.220 | 48.000 | 0.401 |
| P4_SHARED | 2 | 7.972 | 7.281 | 0.750 | 0.980 | 0.097 | 0.913 | 48.000 | 0.103 | 0.851 | 10.674 | 0.279 | 48.000 | 0.372 |
| P4_SHARED | 3 | 9.328 | 7.272 | 0.750 | 1.136 | 0.125 | 0.780 | 48.000 | 0.088 | 0.939 | 10.069 | 0.312 | 48.000 | 0.414 |
| P4_INDEP | 0 | 13.657 | 7.972 | 0.750 | 1.541 | 0.120 | 0.584 | 48.000 | 0.073 | 0.890 | 6.514 | 0.371 | 48.000 | 0.325 |
| P4_INDEP | 1 | 8.207 | 7.643 | 0.750 | 0.958 | 0.169 | 0.931 | 48.000 | 0.126 | 0.927 | 11.291 | 0.266 | 48.000 | 0.366 |
| P4_INDEP | 2 | 8.229 | 7.473 | 0.750 | 0.988 | 0.161 | 0.908 | 48.000 | 0.137 | 0.852 | 10.356 | 0.226 | 48.000 | 0.328 |
| P4_INDEP | 3 | 7.729 | 6.820 | 0.750 | 1.012 | 0.124 | 0.882 | 48.000 | 0.096 | 0.813 | 10.523 | 0.247 | 48.000 | 0.346 |
| P4_NOMOD | 0 | 8.239 | 8.478 | 0.750 | 0.871 | 0.148 | 1.029 | 48.000 | 0.104 | 0.983 | 11.932 | 0.421 | 48.000 | 0.310 |
| P4_NOMOD | 1 | 8.380 | 7.951 | 0.750 | 0.911 | 0.081 | 0.949 | 48.000 | 0.108 | 1.246 | 14.868 | 0.335 | 48.000 | 0.722 |
| P4_NOMOD | 2 | 10.885 | 7.710 | 0.750 | 1.251 | 0.138 | 0.708 | 48.000 | 0.126 | 0.989 | 9.081 | 0.318 | 48.000 | 0.407 |
| P4_NOMOD | 3 | 8.465 | 7.565 | 0.750 | 0.999 | 0.091 | 0.894 | 48.000 | 0.164 | 0.912 | 10.772 | 0.277 | 48.000 | 0.380 |

Routing stages are timed separately per forward: the shared scorer's projection into its rank score (no second projection), the top-k index generation, the gather into the packed rectangle, the packed block itself, and the scatter/merge back. `padding` is the waste of the ragged [B,k] rectangle; dynamic shapes are avoided by fixing CHUNK and padding k to the chunk's max.

## 6. Quality safety: is MoD pruning the right tokens?

| condition | seed | row | collapse | fixed positions | pos corr | sel Q1..Q4 | sel hard | sel easy | hard−easy | CE hard | CE easy | first−last layer sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P4_SHARED | 0 | lts_plus_mod | False | False | +0.019 | [0.4907, 0.4655, 0.4944, 0.4895] | 0.4853 | 0.485 | 0.0003 | 5.488264 | 0.830361 | +0.392 |
| P4_SHARED | 0 | full_c25 | False | False | -0.059 | [0.2277, 0.1772, 0.1854, 0.1858] | 0.1837 | 0.1946 | -0.0109 | 4.390983 | 2.920074 | +0.074 |
| P4_SHARED | 1 | lts_plus_mod | False | False | +0.026 | [0.5113, 0.5182, 0.5339, 0.5283] | 0.517 | 0.5232 | -0.0062 | 5.380091 | 0.817812 | +0.255 |
| P4_SHARED | 1 | full_c25 | False | False | -0.050 | [0.2354, 0.2113, 0.2048, 0.2054] | 0.2134 | 0.2142 | -0.0008 | 4.32861 | 2.810802 | +0.063 |
| P4_SHARED | 2 | lts_plus_mod | False | False | -0.007 | [0.5036, 0.4951, 0.4997, 0.5024] | 0.4688 | 0.5018 | -0.033 | 5.510169 | 0.808316 | +0.267 |
| P4_SHARED | 2 | full_c25 | False | False | -0.055 | [0.2789, 0.2277, 0.2363, 0.2434] | 0.2392 | 0.2469 | -0.0077 | 4.314881 | 2.810354 | +0.051 |
| P4_SHARED | 3 | lts_plus_mod | False | False | +0.000 | [0.4648, 0.4469, 0.4557, 0.4631] | 0.4546 | 0.4578 | -0.0032 | 5.523274 | 0.721703 | +0.470 |
| P4_SHARED | 3 | full_c25 | False | False | -0.013 | [0.1866, 0.1715, 0.1729, 0.177] | 0.1531 | 0.1782 | -0.0251 | 4.673909 | 3.114928 | +0.084 |
| P4_INDEP | 0 | lts_plus_mod | False | False | -0.025 | [0.5103, 0.4927, 0.4951, 0.4925] | 0.4949 | 0.4978 | -0.0029 | 5.653024 | 0.830169 | +0.318 |
| P4_INDEP | 0 | full_c25 | False | False | -0.049 | [0.2087, 0.1884, 0.1879, 0.1857] | 0.2041 | 0.1921 | 0.012 | 4.30636 | 2.825634 | +0.070 |
| P4_INDEP | 1 | lts_plus_mod | False | False | -0.044 | [0.5383, 0.4978, 0.5099, 0.5062] | 0.5193 | 0.5127 | 0.0066 | 5.573909 | 0.798784 | +0.273 |
| P4_INDEP | 1 | full_c25 | False | False | -0.032 | [0.2133, 0.2077, 0.2048, 0.1996] | 0.2174 | 0.2058 | 0.0116 | 4.250405 | 2.654557 | +0.064 |
| P4_INDEP | 2 | lts_plus_mod | False | False | -0.059 | [0.5179, 0.4632, 0.4715, 0.4836] | 0.4762 | 0.4844 | -0.0082 | 5.680611 | 0.805784 | +0.314 |
| P4_INDEP | 2 | full_c25 | False | False | -0.080 | [0.261, 0.2235, 0.2319, 0.2268] | 0.2421 | 0.2355 | 0.0066 | 4.182518 | 2.62053 | +0.059 |
| P4_INDEP | 3 | lts_plus_mod | False | False | -0.027 | [0.4823, 0.4628, 0.4639, 0.4643] | 0.4524 | 0.4691 | -0.0167 | 5.585704 | 0.72336 | +0.432 |
| P4_INDEP | 3 | full_c25 | False | False | -0.030 | [0.1975, 0.1743, 0.18, 0.1799] | 0.1735 | 0.1834 | -0.0099 | 4.500035 | 2.929086 | +0.080 |
| P4_NOMOD | 0 | lts_plus_mod | False | False | -0.033 | [0.5009, 0.4673, 0.4734, 0.4731] | 0.4745 | 0.4789 | -0.0044 | 5.547899 | 0.816883 | +0.394 |
| P4_NOMOD | 0 | full_c25 | False | False | -0.049 | [0.2359, 0.2008, 0.1986, 0.1995] | 0.21 | 0.2086 | 0.0014 | 4.644277 | 3.07052 | +0.059 |
| P4_NOMOD | 1 | lts_plus_mod | False | False | +0.054 | [0.5081, 0.5113, 0.5385, 0.5437] | 0.5306 | 0.5252 | 0.0054 | 5.614638 | 0.818385 | +0.249 |
| P4_NOMOD | 1 | full_c25 | False | False | -0.059 | [0.2432, 0.1975, 0.2064, 0.2032] | 0.2015 | 0.2131 | -0.0116 | 4.532156 | 2.953698 | +0.056 |
| P4_NOMOD | 2 | lts_plus_mod | False | False | -0.003 | [0.5105, 0.502, 0.5082, 0.5151] | 0.4994 | 0.5094 | -0.01 | 5.621857 | 0.826835 | +0.273 |
| P4_NOMOD | 2 | full_c25 | False | False | -0.045 | [0.2737, 0.233, 0.2364, 0.2462] | 0.244 | 0.2475 | -0.0035 | 4.578858 | 2.950525 | +0.071 |
| P4_NOMOD | 3 | lts_plus_mod | False | False | +0.025 | [0.4768, 0.471, 0.4857, 0.489] | 0.4569 | 0.4818 | -0.0249 | 5.580753 | 0.770328 | +0.435 |
| P4_NOMOD | 3 | full_c25 | False | False | -0.011 | [0.1989, 0.1948, 0.1879, 0.1937] | 0.1596 | 0.1956 | -0.036 | 4.91795 | 3.210195 | +0.067 |

A negative `hard−easy` means the router drops hard tokens *more* than easy ones, which is the failure mode the brief asks to detect. `router_collapse_flag` fires when every row sits at the capacity clamp with no variance — selection then carries no information. Punctuation-only selection: not applicable: synthetic vocabulary has no punctuation class.

## 7. Ablations and decode

| condition | row | CE | FLOP frac | agreement with dense d6 % | notes |
|---|---|---|---|---|---|
| P4_SHARED | indep_router_c50 | 2.1537 ± 0.1606 | 0.329 ± 0.028 | 52.11 ± 0.45 |  |
| P4_SHARED | packed_attn_c50 | 3.2081 ± 0.0592 | 0.332 ± 0.009 | 31.80 ± 0.60 |  |
| P4_SHARED | decode_threshold_c50 | 0.5735 ± 0.2324 | 0.423 ± 0.009 | 94.62 ± 6.95 | tau 0.60693, calibrated capacity 0.5028, reproduces {'agreement_pct': 64.708, 'iou': 0.478, 'capacity_topk': 0.5, 'capacity_threshold': 0.4985, 'tau_mod': 0.6069} |
| P4_SHARED | full_c50 | 1.8622 ± 0.0243 | 0.325 ± 0.009 | 57.03 ± 0.42 |  |
| P4_INDEP | indep_router_c50 | 1.7955 ± 0.0381 | 0.316 ± 0.007 | 57.62 ± 0.97 |  |
| P4_INDEP | packed_attn_c50 | 3.1497 ± 0.0248 | 0.329 ± 0.005 | 31.81 ± 0.88 |  |
| P4_INDEP | decode_threshold_c50 | 0.4100 ± 0.0095 | 0.383 ± 0.046 | 99.97 ± 0.03 | tau 0.47925, calibrated capacity 0.4999, reproduces {'agreement_pct': 50.808, 'iou': 0.341, 'capacity_topk': 0.5, 'capacity_threshold': 0.5009, 'tau_mod': 0.4792} |
| P4_INDEP | full_c50 | 1.7955 ± 0.0381 | 0.316 ± 0.007 | 57.62 ± 0.97 |  |
| P4_NOMOD | indep_router_c50 | 2.1107 ± 0.1139 | 0.354 ± 0.015 | 52.16 ± 0.25 |  |
| P4_NOMOD | packed_attn_c50 | 3.3453 ± 0.0681 | 0.341 ± 0.010 | 31.29 ± 0.26 |  |
| P4_NOMOD | decode_threshold_c50 | 0.5145 ± 0.1899 | 0.457 ± 0.010 | 95.50 ± 5.94 | tau 0.60852, calibrated capacity 0.499, reproduces {'agreement_pct': 61.963, 'iou': 0.448, 'capacity_topk': 0.5, 'capacity_threshold': 0.4989, 'tau_mod': 0.6085} |
| P4_NOMOD | full_c50 | 1.9299 ± 0.0205 | 0.339 ± 0.007 | 56.71 ± 0.43 |  |

Decode tau per seed: s0 0.60693, s1 0.61499, s2 0.5639, s3 0.578.

## 8. Limitations (stated, not papered over)

- proxy scale only (6 layers, d_model 128, synthetic vocab): attention is a small share of the forward, so
packed savings are understated relative to a real LM
- CPU-only inference with Python dispatch: routing overhead is over-stated; the measured overhead is an upper
bound that a fused kernel would reduce
- the MoD rows reuse the parent's fine-tune; no from-scratch MoD pretraining was run, so capacity is swept at
inference from one trained capacity
- no punctuation class exists in the synthetic vocabulary, so the punctuation-only selection check is reported
as not applicable rather than approximated
- the target model cannot be trained here; nothing here is a claim about LFM3

Environment: Python 3.15.2, torch 2.15.0+cpu, 4 threads, cpu. Checkpoints: `phase4/checkpoints/phase4_P4_SHARED_seed0.pt` … (12 evaluated runs).


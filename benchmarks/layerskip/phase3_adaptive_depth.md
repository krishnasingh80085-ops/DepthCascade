# Phase 3 — Adaptive Depth + Confidence Control

**Label: `algorithm validated — proxy`.** Nothing here is evidence about LFM3. The target
model still has no trainable checkpoint (GGUF only; fp32 AdamW 25.85 GiB against ~10.2 GiB of
RAM and 4 GiB of VRAM), so every number below is measured on the L = 6 proxy.

Cumulative stack after this phase — nothing from earlier phases was removed:

```
LayerSkip  +  Learning-to-Skip  +  Adaptive Depth (Dynamic)  +  CALM-style confidence control
```

Artifacts: `phase3_adaptive_depth.{json,csv,md}`, `phase3/phase3_entry_audit.json`,
`phase3/phase3_ar_tests.json`, `phase3/phase3_train_raw.json`,
`phase3/phase3_cumulative_checkpoint.json`, `phase3/phase3_seed_extension.json`, and the
`PHASE3_ADAPTIVE_DEPTH` entry in `cumulative_manifest.json`.

Seeds 0–3. Every seed is trained through its own lineage (`Phase-1 E4 → Phase-2 P2_C →
Phase-3`); seeds 2 and 3 needed new Phase-1/Phase-2 parents, which `phase3/extend_seeds.py`
trained with the same recipes and recorded in `phase3/phase3_seed_extension.json`. The
Phase-1 and Phase-2 artifacts were not rewritten.

---

## 1. Entry validation — the Phase-2 parent had to reproduce first

`phase3/check_phase2_entry.py` loads `phase2/checkpoints/phase2_P2_C_seed0.pt` and checks six
things before any Phase-3 training was allowed to start. Verdict **PASS**.

| check | result |
|---|---|
| Phase-2 checkpoint loads | strict load, 0 missing, 0 unexpected |
| benchmark reproduces | dense depth-6 CE **0.355293** vs reported 0.355293 (max abs diff **0.0**) |
| token routing active | per-layer skip `[0.0, 0.5684, 0.2765, 0.3118, 0.3786, 0.568]`, overall 0.3506 (reported 0.3506) |
| LayerSkip exits active | CE 0.395955 (d2) > 0.358848 (d4) > 0.355293 (d6) |
| KV-cache generation works | max logit difference vs full forward 1.53e-05 / 1.24e-05 / 1.34e-05 at depths 2/4/6 |
| autoregressive state is sound | prefix causality 0.0, greedy deterministic, routing prefix agreement 1.0000 |

### Two real defects found during this audit (not Phase-3 features)

Both live in `phase1/model.py` and affect **KV-cache generation only**; training always ran with
`past=None`, so no checkpoint was ever affected.

1. **RoPE offset.** The decode path applied rotary positions starting at 0 on every step instead
   of at the cache length, so every generated token was rotated as if it were token 0.
2. **ShortConv cache slice.** The conv state kept the *oldest* window (`cache[:T]`) instead of the
   newest (`cache[-T:]`), so the local mixing context drifted as generation progressed.

Before the fix the cached-vs-full logit difference was **> 1.0**; after it, **1.3e-05**. Every
Phase-1/2 quality number stands (they never used the cache); every Phase-1/2 *generation* number
produced before this fix should be considered unfixed-path output.

---

## 2. The controller hierarchy (no competing controllers)

One decision per question, in one order:

| # | question | owner | this phase |
|---|---|---|---|
| 1 | is this token still alive? | `AdaptiveLM.exit_depth`, `alive` mask | added |
| 2 | at this depth, is more compute necessary? | `ExitController` (threshold or learned head) | added |
| 3 | does this layer execute for this token? | Phase-2 `BinaryRouter`, `p >= 0.5` | unchanged |
| 4 | should the expensive block run? | `RoutingState.mod_selected` | reserved for Phase 4 |

There is no separate LayerSkip controller, no separate DAPT controller and no separate CALM
controller. The exit policy at (2) *consumes* the Phase-2 router score as one of its signals, and
never overrides (3): a token that continues still obeys the router. Depths are fixed at `{2, 4, 6}`
(the model's existing exit positions), and the final exit always reads out every remaining token —
there is no deeper layer to continue into.

---

## 3. Variable-depth autoregressive state — how it is handled

An exited token stops updating. On a residual stream that is **DAPT's copied hidden state**: the
token's last computed residual is carried unchanged into every later layer, which is exactly what
"copy the missing representation forward" means when the representation is a residual stream.

What that implies, and what is deliberately *not* assumed:

* **Attention still sees exited tokens.** Blocks are always computed densely; only the *delta* is
  masked (`x = x + y * exe`). So a later token's query at layer 5 attends to K/V produced from the
  frozen residual of an early-exited token, in both the batched and the cached path. Skipping the
  block entirely for exited tokens would silently change what other tokens attend to.
* **No training assumption of uniform history.** Training never assumes that previous tokens all
  reached the same depth — see §4.
* **Greedy decoding is deterministic** and identical between paths.

### Explicit tests (`phase3/test_autoregressive.py`, T1–T6, all PASS)

| test | what it would catch | result |
|---|---|---|
| T1 | cached decode ≠ batched dense forward | max logit diff **1.53e-05** |
| T2 | cached decode ≠ batched *adaptive* forward under the same plan | max readout diff **1.34e-05**, mean depth 3.67 |
| T3 | an exited token's state drifting later | max drift after exit **0.0** (146 exiting tokens) |
| T4 | an exit decision peeking beyond its causal prefix | prefix agreement **1.0000** |
| T5 | non-deterministic generation | greedy sample stable `[4, 16, 31, 14, 9, 20]` |
| T6 | context being dropped for later positions | logit change from editing the first 8 tokens **2.188** |

T2 is the one that matters most: it compares the token-by-token cached path against the batched
adaptive path under the *same* exit plan, so any mismatch can only come from state handling, never
from the policy. It found a real bug on the way (see §9).

---

## 4. DAPT mixed training, adapted to a decoder-only residual stack

`phase3/train_adaptive.py` continues the Phase-2 checkpoint and adds mixed training:

* Each token draws its own exit depth `e_t ∈ {2, 4, 6}` per step. A token whose exit depth is `d`
  receives no delta from layer `d+1` onward.
* Curriculum: the shallow-exit rate ramps `0 → 0.55` over the first 40% of steps, so early updates
  are not dominated by frozen-prefix noise.
* Supervision, per step:
  * CE at each token's **own** exit depth,
  * CE at depth 6 as an anchor (protects final-layer quality),
  * `0.5 × BCE` on each early exit head against the **likelihood target** `CE_d ≤ CE_6`,
  * the Phase-2 capacity loss (`P = 0.5`, `λ = 10`) and the Phase-1 LayerSkip keep masks, both kept live.
* The exit head therefore sees states built from *mixed* histories (a depth-4 state whose prefix may
  have exited at 2) — the same states it will see at inference. That is the point of the phase.

### Control condition

`P3_NOMIX` runs the identical objective with `e_t = 6` for every token — "aligned" training with no
mixed histories. It isolates what mixing buys, in nats, at matched depth. Four seeds, per-seed
values side by side:

| config | MIXED CE per seed | NOMIX CE per seed | Δ mean | Δ sd | 95% CI (paired) | MIXED depth | NOMIX depth | Δ depth |
|---|---|---|---|---|---|---|---|---|
| A_d6 (dense) | 0.3536, 0.3504, 0.3505, 0.3573 | 0.3531, 0.3498, 0.3503, 0.3563 | +0.0006 | 0.0003 | [+0.0000, +0.0011] | 6.00 | 6.00 | +0.00 |
| A_lts (Phase-2 exit at 6) | 0.3583, 0.3549, 0.3556, 0.3621 | 0.3577, 0.3533, 0.3539, 0.3589 | +0.0018 | 0.0011 | [+0.0000, +0.0035] | 6.00 | 6.00 | +0.00 |
| B_maxprob@3.5 (threshold, matched depth) | **0.3630, 0.3579, 0.3590, 0.3692** | **0.3685, 0.3609, 0.3607, 0.3741** | **−0.0038** | 0.0018 | **[−0.0066, −0.0010]** | 3.51 | 3.50 | +0.01 |
| C_learned@0.5 (learned head) | 0.3636, 0.3587, 0.3595, 0.3693 | 0.3588, 0.3556, 0.3562, 0.3631 | +0.0044 | 0.0015 | [+0.0020, +0.0067] | **3.53** | **5.06** | **−1.53** |

### Separating the gap from seed noise (seed dispersion)

| config | paired Δ | Δ sd | Δ sem | t95 halfwidth | excludes 0 at 95% | MIXED CE sd | NOMIX CE sd | \|Δ\| / MIXED sd |
|---|---|---|---|---|---|---|---|---|
| A_d6 | +0.0006 | 0.0003 | 0.0002 | 0.0005 | yes | 0.0033 | 0.0030 | 0.18 |
| A_lts | +0.0018 | 0.0011 | 0.0005 | 0.0017 | yes | 0.0032 | 0.0028 | 0.54 |
| B_maxprob@3.5 | −0.0038 | 0.0018 | 0.0009 | 0.0028 | yes | 0.0051 | 0.0065 | 0.74 |
| C_learned@0.5 | +0.0044 | 0.0015 | 0.0007 | 0.0023 | yes | 0.0049 | 0.0034 | 0.90 |

Three findings, and the order they should be quoted in. **The headline is the learned-head depth
calibration, not the CE gap**: at an identical `0.5` threshold the mixed model exits 1.53 layers
earlier, paired 95% CI **[−1.80, −1.26]** layers, which excludes zero by a wide margin and dwarfs
every CE difference in this phase. The CE gap is the secondary claim; the dense-path cost is third.

* **The matched-depth gap is real but small, and secondary to the depth effect.** Mixed training is **−0.0038 nats** at matched depth
  and matched skip, and the sign is the same on all four seeds. The *between-seed* sd of CE is
  **0.0051**, larger than the gap (|Δ|/sd = 0.74), so a single seed pair can easily show the wrong
  sign — which is exactly the ambiguity the two-seed version could not resolve. The **paired** difference removes
  the per-seed level and is much tighter (sd 0.0018), and its 95% interval
  **[−0.0066, −0.0010]** excludes zero. That is the honest form of the claim: consistent in sign,
  small in size, and only visible because the comparison is paired.
* **The learned-head calibration effect is the primary result.** At the same `0.5` threshold the aligned
  model exits at mean depth **5.06** instead of **3.53** — a **1.53-layer** paired difference with a
  95% interval of **[−1.80, −1.26]** (sd 0.17), an order of
  magnitude bigger than the CE spreads here and far bigger than its own seed spread. Without
  ever seeing a frozen prefix the head cannot estimate the cost of exiting early, so it plays safe.
  The aligned model reaches a slightly better CE (0.3588 vs 0.3636, +0.0044 for mixed) while spending
  1.53 more layers: any deployment comparison must be at matched compute, not matched threshold.
* **Mixing costs a little on the dense path**, +0.0006 nats, and the paired interval excludes zero
  only just. It is a real but tiny cost, not "within the seed spread" as the two-seed version read.

### Measurement noise versus training noise (second validation stream)

Every seed's dense depth-6 model — and its matched adaptive policy — was scored a second time on a
disjoint 96-sequence stream from the same language (`evaluation_noise` in the artifact):

| seed | dense d6 CE (A) | dense d6 CE (B) | diff | matched CE (A) | matched CE (B) | diff |
|---|---|---|---|---|---|---|
| 0 | 0.3536 | 0.3636 | −0.0100 | 0.3630 | 0.3720 | −0.0090 |
| 1 | 0.3504 | 0.3584 | −0.0080 | 0.3579 | 0.3638 | −0.0058 |
| 2 | 0.3505 | 0.3579 | −0.0074 | 0.3590 | 0.3642 | −0.0052 |
| 3 | 0.3573 | 0.3634 | −0.0061 | 0.3692 | 0.3743 | −0.0052 |

Stream B is uniformly harder (−0.006 to −0.010), which is a property of the stream, not noise; only
the *variation* of the difference is noise, so a single-stream CE carries sd(diff)/√2 = **0.0012**
nats. Against a between-seed CE sd of 0.0033 that means **35% of the seed spread is measurement, not
training** — more validation sequences shrink the interval by up to a third for a fraction of the cost
of another seed. The paired mixed-vs-aligned delta has its own noise of **0.0013** nats against a
paired sd of 0.0018, i.e. roughly half of that delta's variance is measurement: the −0.0038-nat point
estimate is what a larger validation set would keep, the current width mostly would not.

---

## 5. CALM-style confidence control, adapted

Confidence is evaluated **only at the exit depths** (2 and 4), from logits the forward pass already
produced. No extra matmul, no extra vocabulary projection:

| signal | how it is derived |
|---|---|
| `max_prob` | `softmax(logits_d).max(-1)` |
| `entropy` | normalized `−Σ p log p` (returned as `1 − H/log V` so higher = more confident) |
| `margin` | top-1 minus top-2 probability |
| `stability` | does this exit's argmax agree with the previous exit's argmax |
| `neg_ce_proxy` | probability the previous exit already assigned to this exit's argmax |
| `router_score` | cumulated Phase-2 router probability, reused rather than recomputed |

Threshold selection follows CALM's calibration rule and is kept honest: `calibrate_tau` **bisects
`tau` on a separate held-out stream** (8 sequences, seed 555001) to hit a target *mean exit depth*,
and the reported measurements come from the validation stream. A threshold read off the evaluation
stream itself was measured earlier in this programme to miss its target by 44 points (25% requested,
69% realised), so it is never done.

The sequence-level variant (D) implements CALM's "local decisions under a sequence-level
constraint" literally: the whole sequence exits together, only when every alive token is confident.
It is a **lockstep stand-in** for CALM's lookahead verifier, not that verifier (see §10), so the D row
is evidence about lockstep exit and nothing else.

A third variant (`E_perdepth@3.5`) gives each early exit its **own** calibrated threshold, on the
guess that one pooled `tau` wastes the signal's resolution at depth 2, where `max_prob` is
compressed. Fitting it took two corrections (see §9): two thresholds against one mean-depth
constraint is under-determined and left depth 4 at its `0.5` initialisation on half the seeds, which
is not a fit. Each depth now has its **own target**: the family is parameterised by `s`, the share of
tokens exiting at depth 2, which fixes the depth-4 share `f4 = 1.25 − 2s`, and `tau_2` / `tau_4` are
bisected to those two shares on the held-out stream (`calibrate_per_depth`). Every seed reaches both
targets, so both thresholds are identified:

| seed | s (depth-2 share) | τ₂ | τ₄ | depth-2 share fitted | depth-4 target / fitted | held-out depth |
|---|---|---|---|---|---|---|
| 0 | 0.35 | 0.912 | 0.927 | 0.350 | 0.55 / 0.550 | 3.50 |
| 1 | 0.40 | 0.914 | 0.939 | 0.402 | 0.45 / 0.452 | 3.49 |
| 2 | 0.25 | 0.940 | 0.891 | 0.248 | 0.75 / 0.750 | 3.51 |
| 3 | 0.35 | 0.902 | 0.923 | 0.348 | 0.55 / 0.550 | 3.51 |

With both thresholds genuinely fitted, per-depth thresholds still buy nothing: **0.3626 ± 0.0049**
at realised depth 3.48 against **0.3623 ± 0.0051** for one pooled threshold at 3.51, at the same
compute (0.462 FLOP fraction) and the same skip rate. Per seed the difference is +0.0004, +0.0004,
+0.0003, −0.0000 nats — paired mean **+0.0003, 95% CI [−0.0001, +0.0006]**, which includes zero. The
shallow exit's limit is the signal's range at depth 2, not the fact that one threshold is shared.

---

## 6. Interaction with Learning-to-Skip

They compose without contention because they answer different questions and are counted separately:

* **Exit** removes a token from *all* deeper layers.
* **Skip** removes one layer for one still-alive token.
* Both are recorded in the same `execute` mask, so the FLOP column already includes both effects.
* `token_skip_rate` counts only slots where the token was **alive** and the layer did not run, so an
  exited token is never counted as a skip.

The measured separation is the A→B row pair: Phase-2's uncontrolled exit (`A_lts`) runs 3.57 active
layers at 0.633 FLOP fraction; adding adaptive depth at matched quality (B@3.5) runs 2.46 active
layers at 0.462.

---

## 7. Benchmark — A / B / C / D

96 validation sequences, chunk 8, seeds 0–3, one held-out threshold calibration per run.
CE is quoted as mean with the sample sd over seeds:

| config | controller | CE | CE sd | PPL | top-1 % | agreement w/ dense d6 % | mean depth | depth sd | active layers | skip % | FLOP frac* | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_d6 | none | 0.3530 | 0.0033 | 1.423 | 95.34 | 100.00 | 6.00 | 0.00 | 6.00 | 0.0 | 1.000 | 13708 |
| A_d4 | none | 0.3553 | 0.0045 | 1.427 | 95.34 | 100.00 | 4.00 | 0.00 | 4.00 | 0.0 | 0.693 | 13689 |
| A_d2 | none | 0.3711 | 0.0091 | 1.449 | 95.34 | 99.99 | 2.00 | 0.00 | 2.00 | 0.0 | 0.387 | 13469 |
| A_lts | none (Phase-2 op. point) | 0.3577 | 0.0032 | 1.430 | 95.34 | 99.99 | 6.00 | 0.00 | 3.57 | 40.5 | 0.633 | 12531 |
| B_maxprob@2.5 | threshold max_prob | 0.4003 | 0.0117 | 1.492 | 95.33 | 99.99 | 2.53 | 0.03 | 1.85 | 26.9 | 0.367 | 9954 |
| B_maxprob@3.5 | threshold max_prob | 0.3623 | 0.0051 | 1.437 | 95.34 | 99.99 | 3.51 | 0.06 | 2.46 | 29.9 | 0.462 | 9811 |
| B_maxprob@4.5 | threshold max_prob | 0.3595 | 0.0035 | 1.433 | 95.34 | 99.99 | 4.55 | 0.04 | 2.83 | 37.8 | 0.519 | 9892 |
| C_entropy@3.5 | threshold entropy | 0.3624 | 0.0051 | 1.437 | 95.34 | 99.99 | 3.51 | 0.05 | 2.45 | 30.0 | 0.462 | 10120 |
| C_margin@3.5 | threshold margin | 0.3621 | 0.0050 | 1.436 | 95.34 | 99.99 | 3.51 | 0.05 | 2.46 | 29.9 | 0.462 | 10021 |
| C_stability@3.5 | threshold stability | 0.3612 | 0.0045 | 1.435 | 95.34 | 99.99 | 4.00 | 0.00 | 2.60 | 35.0 | 0.484 | 9788 |
| C_router_score@3.5 | threshold router score | 0.3780 | 0.0050 | 1.459 | 95.34 | 99.99 | 3.53 | 0.07 | 2.42 | 31.4 | 0.457 | 9796 |
| E_perdepth@3.5 | per-depth thresholds | 0.3626 | 0.0049 | 1.437 | 95.34 | 99.99 | 3.48 | 0.07 | 2.46 | 29.3 | 0.462 | 9878 |
| C_learned@0.5 | learned exit head | 0.3628 | 0.0049 | 1.437 | 95.34 | 99.99 | 3.53 | 0.18 | 2.52 | 28.6 | 0.471 | 9470 |
| D_seq@3.5 | sequence-level constraint | 0.3916 | 0.0131 | 1.479 | 95.34 | 99.99 | 3.35 | 0.21 | 2.21 | 34.0 | 0.423 | 9844 |

\* FLOP frac is **modelled (analytic)**, not measured — see §8 for the measurement that decides what a
skipped layer is actually worth.

Reading:

* **Adaptivity is real and cheap in nats.** At depth 4.55 the adaptive policy costs **+0.0065 nats**
  over dense depth 6 (mean 0.3530) while using a modelled **0.519** of the FLOPs (modelled, not
  measured — §8); at depth 3.51 it costs +0.0093
  nats for 0.462. Fixed depth 2 costs +0.0181 for 0.387, so the adaptive policy buys accuracy per
  FLOP that a fixed curve cannot: it spends 2.83 layers to beat fixed-depth-2 by 0.0116 nats, and
  2.46 layers to land within 0.0070 nats of fixed-depth-4 while running 1.54 fewer layers on average.
  The CE sd is ~0.003–0.005, so the ordering of these deltas (0.0065 < 0.0093 < 0.0181) is well
  outside seed noise; their exact values are not.
* **Signal ranking at matched depth.** `margin` (0.3621) ≈ `max_prob` (0.3623) ≈ `entropy` (0.3624)
  — entropy is redundant with `max_prob` on a 1024-way softmax, so none of that difference is
  signal. `stability` (0.3612) is nominally best but at realised depth 4.00, i.e. better *per depth*:
  2.60 active layers for 0.3612 vs 2.46 for 0.3623. The learned head (0.3628) is competitive but not
  better than a free threshold. The **Phase-2 router score is the worst signal** (0.3780) —
  consistent with Phase 2's own finding that it is saturated and weakly difficulty-aware.
* **`stability` cannot be used at the first exit** (it needs a previous exit's argmax, returned as
  0), which is why its realised depth is 4.00 rather than 3.5: it structurally cannot exit at depth 2.
* **Per-depth thresholds buy nothing** (`E_perdepth@3.5` 0.3626 at depth 3.48 vs pooled 0.3623 at
  3.51, same compute), now with both thresholds fitted to their own exit-share targets on every seed.
  The hypothesis that one shared `tau` wastes the shallow exit's resolution is falsified on this
  proxy; see §5.
* **The lockstep sequence-level exit hurts here** (D 0.3916 vs B 0.3623 at similar depth). Lockstep
  exit forces the whole sequence to pay for its hardest token. That is a cost of *this stand-in*, not a
  verdict on CALM's lookahead verifier, which was not built; the comparison cannot rule out that a
  proper verifier pays for itself.

### Where the compute goes (matched policy, mean exit depth 3.5)

| seed | depth by entropy Q1→Q4 | depth by position Q1→Q4 | depth easy / hard |
|---|---|---|---|
| 0 | 3.395 → 3.665 | 3.512 → 3.447 | 3.436 / 3.517 |
| 1 | 3.362 → 3.740 | 3.587 → 3.464 | 3.502 / 3.497 |
| 2 | 3.560 → 3.807 | 3.674 → 3.551 | 3.580 / 3.592 |
| 3 | 3.305 → 3.681 | 3.598 → 3.478 | 3.508 / 3.408 |

The direction is right and weak but consistent in sign on all four seeds: harder (higher-entropy)
tokens get more depth, +0.25 to +0.38 layers from the easiest to the hardest quartile. Position is
flat, and the generator's hard/easy flag is ignored — the same weakness Phase 2 measured for the router. On this synthetic generator there is
little difficulty structure to find; that is a property of the data, not evidence the signal is
useless on real text.

---

## 8. Controller cost and the wall-clock verdict

Measured on the same batch (B=8, T=64, 4 CPU threads, no CUDA device):

| seed | dense d6 ms | dense d2 ms | adaptive ms | confidence ms | decide ms | controller % of dense | speedup vs dense |
|---|---|---|---|---|---|---|---|
| 0 | 37.83 | 36.48 | 51.38 | 2.91 | 0.031 | 7.76 | **0.736** |
| 1 | 38.22 | 35.06 | 63.23 | 3.67 | 0.023 | 9.67 | **0.605** |
| 2 | 39.44 | 37.20 | 52.95 | 3.14 | 0.024 | 8.01 | **0.745** |
| 3 | 41.15 | 36.59 | 52.14 | 3.10 | 0.017 | 7.58 | **0.789** |

These are single-run CPU timings on a shared machine and they move between re-measurements (0.60–0.87×
across the three runs of this phase), which is itself part of the finding: at this size the wall-clock
signal is smaller than the measurement noise.

* The **decision machinery is cheap**: 2.9–3.7 ms of confidence arithmetic plus ~0.03 ms of
  thresholding, **7.6–9.7% of a dense forward**, paid only at the three exit depths. It reuses
  existing logits; no extra projection, no controller network in the threshold path.
* **The wall-clock still gets worse**, because the underlying saving is not wall-clock at all on this
  hardware: dense depth-2 costs 35.1–37.2 ms against 37.8–41.2 ms for depth-6 — a 61% FLOP
  reduction buys **4–13%** of latency. The model is memory- and dispatch-bound at this size, so
  removing blocks removes little time while the masking and per-depth bookkeeping add some. This is
  the same failure Phase 2 recorded for the packed sparse path (0.50–0.63× dense).
* **Conclusion, stated plainly: adaptive control does not improve wall-clock speed here.** It claims a
  48–63% reduction in modelled FLOPs (none of it realised — the mask is a multiply) and adds
  0.006–0.009 nats; it runs 0.72–0.87× dense on CPU. No speedup is claimed,
  and the honest reading is that a compute-saving policy on a memory-bound proxy cannot be sold as a
  latency win. The overhead *would* be irrelevant on hardware where a skipped block is actually
  cheaper.
* Per the performance contract, the threshold path is already the cheapest form available: decisions
  reuse logits, run only at exit depths, and cost 0.03 ms. The only remaining cost is the softmax
  over the vocabulary — unavoidable for any confidence signal, and it is the 2.8–3.1 ms.

### Does the execute mask actually skip the work? (measured)

The FLOP column is analytic (`_flop_fraction` charges a non-executed layer as a cheaper layer). The
forward path is `x = x + y * exe`: the block is computed either way and the mask zeroes its output.
Timing the six-layer stack with and without that multiply settles it:

| seed | layer stack ms | stack with masked output ms | masked / unmasked | mask saves wall-clock |
|---|---|---|---|---|
| 0 | 29.98 | 29.35 | 0.98 | no |
| 1 | 38.50 | 39.53 | 1.03 | no |
| 2 | 31.84 | 31.16 | 0.98 | no |
| 3 | 30.02 | 31.02 | 1.03 | no |

Masking costs **0.98–1.03×** the unmasked stack — indistinguishable from computing the layer, i.e. it
saves nothing, and it is the reason the adaptive
path is slower rather than faster. Two separate facts therefore need keeping apart: the *modelled*
FLOP fraction (0.46–0.52) and the *realised* saving (zero, because nothing is skipped; and even a real
skip would be worth only 4–13% of latency here, since the layer stack is ~30 ms of a ~40 ms forward).

---

## 9. Bugs found and fixed in this phase

| bug | consequence | fix |
|---|---|---|
| RoPE applied at offset 0 on cached decode steps | every generated token rotated as position 0 | offset from cache length |
| ShortConv cache kept the oldest window | local context drifted during generation | `cache[-T:]` |
| final exit depth did not force a readout | 7/160 tokens had a zero logits row while reporting exit depth 6 | last depth reads out every alive token |
| (after that fix) no-controller path read out at the **first** exit | `A_lts` collapsed to depth 2, CE 0.4505 | explicit `controller is None` branch at the last depth |
| `calibrate_tau` moved the wrong bisection bound | every calibrated threshold collapsed to depth 2 | bounds corrected; all threshold numbers regenerated |
| per-token exit loss averaged empty exit buckets | `mean()` of an empty tensor is NaN and `NaN*0` is NaN → a NaN training step recorded | masked sum over tokens, then retrained |
| per-depth calibration was under-determined (two τ against one mean-depth constraint) | τ₄ stayed at its `0.5` initialisation on 2 of 4 seeds, so `E_perdepth` was not a fit and its "no gain" result was unsupported | each depth now fitted to its own exit-share target, verified per seed; evaluation rerun |
| the rewritten per-depth bisection inverted its search direction (an exit share *falls* as τ rises) | no exit allocation was reachable at all; the evaluation aborted with `RuntimeError` on the first seed | direction corrected; all four seeds now hit both targets |

The last three were caught by the benchmark disagreeing with the entry audit (the adaptive "matched"
config reported the same depth for targets 2.5, 3.5 and 4.5), not by the tests — which is the
argument for keeping the A/B/C/D table rather than a single headline number.

---

## 10. Known failure modes and limitations

* **Proxy only.** 6 layers, `d=128`, vocabulary 1024 with 32 active symbols, synthetic generator.
  Footprint measured (`phase3/phase3_memory.json`): the whole stack is 1.17 M parameters, 4.47 MiB of
  weights, 224.4 MiB RSS after load, and every path — dense (239.8 MiB), dense depth-2 (241.5),
  Learning-to-Skip (244.9), adaptive (247.4) — stays under 250 MiB. The exit policy adds no parameters
  beyond the 258-param head and no KV or hidden cache, so a forward allocates the same tensors whether
  it exits early or not; the ≤ 7.6 MiB spread is allocator and measurement-order effect (the paths were
  run in sequence in one process), not a memory cost of adaptivity. VRAM is **0**: there is no CUDA
  device, so no GPU memory number exists and none is claimed.
  No transfer claim to LFM3; the target model remains BLOCKED.
* **Four seeds**, one task, one model size — enough to separate the mixed-vs-aligned gap from seed
  noise, not enough for a generalisation claim. Between-seed CE sd is 0.0030–0.0065 (dense d6 alone is
  0.0033), while the matched-depth gap is −0.0038 with paired sd 0.0018 and a 95% interval that
  excludes zero. So the *sign* is established across four independent lineages, but the *size* is
  smaller than one seed's own spread: do not quote "4 millinats" as a transferable number. The
  learned-head depth effect (3.53 ± 0.18 vs 5.06 ± 0.25, paired 95% CI [−1.80, −1.26] layers) is the
  one effect here that is large relative to seed noise — and 35% of the between-seed spread is
  measurement noise on a 96-sequence stream, so more validation tokens come before more seeds.
* **No GPU exists here**, so there is no VRAM, no GPU latency and no kernel evidence. The wall-clock
  verdict is a CPU verdict, and it is negative.
* **Confidence resolution is coarse at the shallow exit, and per-depth calibration does not fix it.**
  Giving depth 2 and depth 4 their own thresholds (`E_perdepth@3.5`) lands on the same CE and compute
  as one pooled threshold, so the limit is the signal's range at depth 2, not the threshold policy.
  Three fixed exits amplify the coarseness; a continuous depth would use the signal better.
* **The FLOP column is analytic, not measured.** `_flop_fraction` charges a non-executed layer as a
  cheaper layer; it never observes real work. The execute mask is a multiply, and measuring it gives
  0.98–1.03× the unmasked layer stack (§8): today nothing is actually skipped. Even a real skip is
  worth only 4–13% of latency at this size, so any compute claim must be labelled modelled.
* **The sequence-level constraint is a lockstep exit**, stricter than CALM's lookahead verifier.
  A proper verifier was not built, so the D row understates what CALM actually proposes.
* **The exit head is 258 parameters** trained on one generator; it is a demonstration that the
  supervision works, not a deployable predictor.
* **Difficulty correlation is weak** (+0.27 to +0.38 layers across the entropy range), matching
  Phase 2's `r ≈ +0.10`; on real text this is the number to re-measure first.
* **`agreement_with_dense_d6_pct` ≈ 99.98% for every config.** That is a ceiling effect from a
  saturated proxy (top-1 already 95.3%), not evidence that the policies are interchangeable — their
  CE differs by up to 0.04 nats at identical agreement.
* Memory outside the per-forward footprint is not measured: no long-run RSS growth, no attention-cache
  growth across a long generation, and no GPU evidence of any kind.

---

## 11. What this implies for Phase 4 (MoD)

The interfaces are already in place: `RoutingState.mod_selected` is the fourth decision and the exit
depth is available per token. Three constraints this phase measured and Phase 4 must respect:

1. **Decision cost is 7% of a forward.** MoD must gate on quantities the forward already produced;
   a second network deciding whether to run a block is not affordable here.
2. **A real skipped block would save ~13% of latency for ~35% of modelled FLOPs on CPU**, and the mask
   used today saves none of it (0.98–1.03× the unmasked stack). Any Phase-4 claim must therefore be
   labelled modelled unless the hardware or the kernel changes.
3. **The first exit depth is special** — signals that need a previous exit (stability) cannot fire
   there, and the last depth must always read out.

---

## 12. Reproduction

```bash
cd benchmarks/layerskip/phase3
python check_phase2_entry.py                     # entry audit (PASS required before training)
python test_autoregressive.py                    # T1-T6
python extend_seeds.py --seeds 2,3 --threads 4     # Phase-1 E4 + Phase-2 P2_C parents for new seeds
python train_adaptive.py --steps 500 --lr 5e-4 --seeds 2,3 \
    --conditions P3_MIXED,P3_NOMIX --threads 4 --append   # ~90 s per run, merges into the trace
python run_phase3.py --threads 4 --seeds 0,1,2,3   # A/B/C/D/E benchmark, both streams -> json + csv
python make_phase3_checkpoint.py                 # cumulative checkpoint + reload verification
python update_phase3_manifest.py
python make_phase3_tables.py                     # the tables above
python verify_phase3_outputs.py                  # cross-checks the deliverables
```

`torch.set_num_threads(4)`; 8 threads is ~22× slower on this machine. No CUDA device is present.

---

## 13. Verdict

**PASS, for the mechanism, on the proxy.** A single exit policy above the LayerSkip/Learning-to-Skip
stack moves the quality/compute frontier: 0.3595 nats at depth 4.55 and a modelled 0.519 of dense
FLOPs, against 0.3530 dense and 0.3577 for the uncontrolled Phase-2 exit.

**The primary mixed-training result is depth calibration, not CE.** A *learned* exit head at the same
`0.5` threshold exits at mean depth 3.53 under mixed training versus **5.06** under aligned training —
a 1.53-layer paired difference, 95% CI **[−1.80, −1.26]**. The CE effect is secondary: −0.0038 nats at
matched depth for a threshold policy, consistent in sign on all four seeds, paired 95% CI
[−0.0066, −0.0010], with `|Δ|` only 0.74 of a between-seed sd — and a second disjoint validation
stream shows 0.0012 of that 0.0033-nat seed sd is measurement noise. Report the direction; do not
quote the size as transferable. Negative results this round: per-depth thresholds do not beat one
pooled threshold at matched depth (+0.0003 nats, 95% CI [−0.0001, +0.0006], with both thresholds
fitted to their own share targets on every seed), and the lockstep sequence-level exit loses to
token-level.
Variable-depth autoregressive state is handled by freezing the residual (DAPT's copied state) and is
verified to 1.3e-05 against the batched path.

**FAIL for wall-clock, and the FLOP column is modelled.** 0.60–0.79× dense on the final run
(0.60–0.87× across re-measurements, i.e. inside the timing noise); the controller is 7.6–9.7% of a
forward, but the execute mask is a multiply, measured at 0.98–1.03× the unmasked layer stack, so
today nothing is actually skipped — and even a real skip would be worth 4–13% of latency here. No
speedup and no realised-FLOP saving is claimed.

**BLOCKED for the target model**, unchanged: no trainable LFM3 checkpoint, and fp32 AdamW needs
25.85 GiB against ~10.2 GiB of RAM.

STOP.

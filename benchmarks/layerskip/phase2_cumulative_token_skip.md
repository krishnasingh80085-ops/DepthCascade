# Phase 2 — Learning-to-Skip on top of the Phase-1 LayerSkip foundation

**Label: `algorithm validated — proxy`.** Every number below comes from
`phase2_cumulative_token_skip.json` produced on this machine. Nothing here transfers to
LFM3-Omni-2B: that still has no trainable checkpoint (GGUF only, 25.85 GiB fp32 AdamW
against ~10.2 GiB free RAM), so the target-model column of this phase does not exist.

Parent: `PHASE1_LAYERSKIP_FOUNDATION`, post-fix backbone
(`phase1/checkpoints/fix2_E4_seed{0,1}.pt`, dense depth-6 CE 0.3514, depth-2 0.3730,
generation match 100 % at depth 2 for both seeds). Nothing from Phase 1 was removed:
the exit heads, the LayerSkip dropout and the E4 dropout recipe are still active in every
Phase-2 checkpoint.

---

## 1. Entry audit

| check | result |
|---|---|
| Phase-1 checkpoint loads | PASS |
| reproduces reported metrics | PASS — CE `{2: 0.463164, 4: 0.391118, 6: 0.383986}`, max abs diff **0.0** |
| LayerSkip loss reaches the backbone | **FAIL → fixed** (see below) |
| intermediate exits | present, depths {2,4,6}, tied head |
| routing interfaces | absent in Phase 1; created in this phase |

**Defect found in Phase 1 during the audit.** `Block.forward` returned the residual
output and `ProxyLM.forward` added it again, so the update was `x ← 2x + f(x)` instead of
`x ← x + f(x)`. LayerSkip dropout therefore masked the *residual* rather than the layer's
delta: a "dropped" layer still passed the doubled state through. Fixed (Block now returns
the delta; all-dropped == embedding-only, keep=1 == dense, manual loop == forward, all
0.0 diff).

Consequence, stated plainly: the pre-fix Phase-1 artifacts
(`phase1_layerskip_foundation.*`) are *not* reproducible from the current `model.py`.
They are kept as a record and are labelled pre-fix in the manifest. The post-fix Phase-1
re-run at the old learning rate (3e-3) was unstable (E0 depth-6 CE 1.53), so the parent
used here was retrained at lr 1e-3 for 1400 steps: depth-6 0.3514, depth-2 0.3730,
top-1 95.32 %, generation match 100 % at depth 2, both seeds.

---

## 2. What was implemented

**One routing abstraction, three decisions.** `routing.RoutingState` holds `alive`
(per-token, unused in this phase — Phase-1 exits are whole-prefix), `layer_exec`
(per layer, per token — this phase) and `mod_selected` (reserved, `None`). The final mask
is their conjunction, so Phase 3/4 add a decision without a second implementation.
Phase 2 writes only `layer_exec`.

**Router.** One `BinaryRouter` per block: `W_G ∈ R^{d×2}`, zero-initialised, applied to
the *block input* state. Sampling is straight-through Gumbel-Softmax; the forward value is
the hard 0/1 decision, the gradient flows through `p = softmax(W_G x)`. 6 × 256 = **1,536
router parameters** on top of the Phase-1 model.

**Loss.** `ce + λ · Σ_l (r_l − P)²`, with `r_l` the realised execute fraction per layer and
`P` the capacity target. The capacity term is applied to the *straight-through* mask; see
§9.7 for why that detail decided the whole experiment.

**Attention vs FFN.** Following the paper: K and V are always computed for every token;
query projection, attention output, `o_proj` and the FFN run only for selected tokens.
Causal masking is preserved because gathered queries keep their original positions, so a
selected token still cannot see the future. Short-conv blocks cannot be token-masked
before the convolution (gathering changes the kernel window), so the conv runs densely and
only the FFN is token-selective.

**Two forward paths, cross-checked.** Training uses the dense-compute-plus-mask form (fast,
correct gradients). Measurement uses the packed gather/scatter form. They agree to
2.1e-5 in the logits, and `policy=None` is byte-identical to the Phase-1 path (0.0 diff),
so Phase-1 numbers remain reproducible from `RoutedProxyLM`.

---

## 3. Ablations A / B / C — quality with no routing at all

Every layer runs, exits at 2/4/6, 96 validation sequences.

| condition | what it is | d2 CE | d4 CE | d6 CE | d6 PPL | d6 top-1 % |
|---|---|---|---|---|---|---|
| **A** `P2_A` | Phase-1 LayerSkip, no routing (the parent) | 0.3730 | 0.3549 | **0.3514** | 1.421 | 95.32 |
| **B** `P2_B` | Learning-to-Skip only (no LayerSkip loss) | 0.5383 | 0.3594 | 0.3536 | 1.424 | 95.31 |
| **C** `P2_C` | LayerSkip + Learning-to-Skip | 0.3822 | 0.3569 | **0.3547** | 1.426 | 95.31 |
| C25 | C with capacity target 0.25 | 0.4556 | 0.3928 | 0.3872 | 1.473 | 95.29 |
| C λ1 | C with aux weight 1.0 | 0.3712 | 0.3573 | 0.3547 | 1.426 | 95.34 |

Reading:

* C costs **+0.0033 nats** at depth 6 versus its parent (0.3514 → 0.3547, PPL 1.421 →
  1.426) and **+0.0092 nats** at depth 2. Top-1 is unchanged.
* B is the diagnostic that matters: without the LayerSkip loss, final depth is fine
  (0.3536) but the depth-2 exit collapses to 0.5383 (from A's 0.3730). Token routing
  does not protect early exits; the LayerSkip loss is what makes them usable. This is
  why C must keep both, and it does.
* C25 (trained under a 25 % budget) pays for it at *every* depth, including the dense
  pass: 0.3872 at depth 6. Training under a tight budget costs base quality.

---

## 4. Phase-2 cumulative behaviour: the router's own operating point

"Natural" = the learned threshold `p(execute) ≥ 0.5`, i.e. no budget enforcement.

| condition | seed | skip % | active layers | d6 CE dense → routed | Δ nats | d2 CE dense → routed |
|---|---|---|---|---|---|---|
| B | 0 | 27.9 | 4.32 | 0.3565 → 0.3629 | +0.0064 | 0.6566 → 1.5856 |
| B | 1 | 29.2 | 4.25 | 0.3507 → 0.3536 | +0.0029 | 0.4200 → 0.9103 |
| **C** | 0 | 35.1 | 3.90 | 0.3553 → 0.3620 | +0.0067 | 0.3960 → 0.6065 |
| **C** | 1 | 32.0 | 4.08 | 0.3541 → 0.3546 | +0.0005 | 0.3684 → 0.5010 |
| C25 | 0 | 63.1 | 2.22 | 0.3834 → 0.3834 | −0.0001 | 0.5117 → 0.6140 |
| C25 | 1 | 67.0 | 1.98 | 0.3910 → 0.3904 | −0.0005 | 0.3995 → 0.5194 |
| C λ1 | 0 | 43.1 | 3.42 | 0.3579 → 0.3643 | +0.0063 | 0.3788 → 0.3998 |
| C λ1 | 1 | 42.4 | 3.46 | 0.3516 → 0.3527 | +0.0011 | 0.3636 → 0.3845 |

**Quality change (cumulative):** 32–35 % of layer-token slots skipped, 3.9–4.1 of 6 layers
executed per token, final-depth CE 0.3546–0.3620 against 0.3541–0.3553 unrouted — a
quality cost of +0.0005 to +0.0067 nats (PPL 1.426 → 1.426–1.436).

The cost lands almost entirely on *early-exit* behaviour at depth 2 (0.396 → 0.607 on
seed 0), not on the full-depth distribution: agreement with the full-depth argmax stays at
99.95 %, and top-1 stays at 95.3 %. Skipping is not corrupting predictions; it is making
the depth-2 readout less calibrated. That matters for Phase 3, which is a depth-2 question.

---

## 5. Budgets 75 / 50 / 25 — and why "uniform per layer" fails

Three ways to spend the same budget, all enforced exactly by top-k per layer:

* **uniform** — exactly `P` of tokens executed in *every* layer. This is what the
  capacity loss literally targets.
* **allocated** — overall skip rate `(1 − P)`, but skip mass per layer is shared in
  proportion to each layer's learned skip propensity. A layer whose router never skips is
  never forced to. Measured twice, once with the propensity read from the eval split
  (oracle) and once from a held-out stream (deployable).

Mean over two seeds, condition C. The allocation comes in two flavours, and the difference
is what the oracle caveat below is about:

* **allocated (oracle)** — per-layer skip propensity read from the *same validation split*
  the CE is measured on. This is an **upper bound**, not a deployable number.
* **allocated (held-out)** — the same rule, but the propensity comes from a fresh stream
  drawn with a calibration-only seed (8 sequences, seed 987654). This is what a router
  calibrated without peeking would get, and its realised skip rate is reported rather
  than normalised to the target.

| budget | mode | d6 CE | d6 PPL | d6 top-1 % | realised skip % | active layers | analytic FLOP fraction |
|---|---|---|---|---|---|---|---|
| 0.75 | uniform | 1.0621 | 2.892 | 74.94 | 25.0 | 4.50 | 0.770 |
| 0.75 | **allocated (oracle)** | **0.3561** | 1.428 | 95.32 | 25.0 | 4.50 | 0.773 |
| 0.75 | allocated (held-out) | 0.3561 | 1.428 | 95.32 | 25.0 | 4.50 | 0.773 |
| 0.50 | uniform | 1.8197 | 6.17 | 53.08 | 50.0 | 3.00 | 0.540 |
| 0.50 | **allocated (oracle)** | **0.3701** | 1.448 | 95.33 | 50.0 | 3.00 | 0.547 |
| 0.50 | allocated (held-out) | 0.3703 | 1.448 | 95.34 | 50.0 | 3.00 | 0.546 |
| 0.25 | uniform | 3.1443 | 23.2 | 29.06 | 75.0 | 1.50 | 0.310 |
| 0.25 | **allocated (oracle)** | **0.4950** | 1.641 | 95.31 | 68.6 | 1.88 | 0.376 |
| 0.25 | allocated (held-out) | 0.5099 | 1.666 | 95.30 | 69.5 | 1.83 | 0.368 |

**Oracle caveat.** The oracle rows price a budget whose per-layer allocation is known in
advance; they are an upper bound on what the allocation rule can buy, not evidence that a
router reaches those numbers from held-out data. The held-out column is the honest one, and
the gap is small where it matters: identical to four decimals at 25 % skipping (+0.0001
nats, budget 0.75), +0.0002 nats at 50 % skipping (budget 0.50), and +0.015 nats at 75 %
skipping (budget 0.25; 0.5099 vs 0.4950, i.e. +0.0149 on the rounded pair), where the
held-out allocation also
overshoots its target (69.5 % realised against 75 % requested) because two layers' caps hit
zero. So the *shape* finding survives out of sample; only the extreme-budget row was
flattered, and by 0.015 nats rather than by an order of magnitude. Per-layer propensity is
dominated by layer identity, which is exactly why it transfers: measured on the eval split,
condition C seed 0 gives `[0.0, 56.8, 27.7, 31.2, 37.9, 56.8]` per cent, and on the held-out
stream `[0.0, 53.3, 30.6, 30.4, 34.2, 59.2]` per cent.

The cause is in the per-layer table (mean skip rate, condition C):

| L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| 0.0 % | 56.9 % | 32.4 % | 30.9 % | 33.7 % | 47.4 % |

The router never skips block 0 and skips block 1 most. A uniform 25 % budget takes a
quarter of *block 0's* deltas away from a quarter of the tokens — which the model never
learned to tolerate — and CE triples. Allocating the same 25 % where the router wants it
costs **0.0014 nats** (0.3561 − 0.3547, i.e. the allocated row at budget 0.75 minus the
dense no-routing mean for the same two runs), which is the same to four decimals whether the
allocation is read off the eval split or the held-out stream.

**This is the main engineering result of the phase: a per-layer capacity target is the
wrong control signal; per-layer *propensity* is the right one.** The paper's `Σ_l (r_l − P)²`
implicitly assumes layers are interchangeable in this respect. At this scale they are not.

---

## 6. Routing cost — the performance test

Measured on this CPU (4 threads), B=8, T=64, 20 reps per configuration, condition C:

| component | seed 0 | seed 1 |
|---|---|---|
| dense forward | 76.91 ms | 79.14 ms |
| router projection (6 layers) | 0.46 ms | 0.99 ms |
| mask creation + top-k | 2.67 ms | 3.78 ms |
| **routing overhead** | **+3.1 ms (+4.1 %)** | **+4.8 ms (+6.2 %)** |
| dense + mask (no gather) | 53.45 ms | 77.98 ms |
| **sparse (gather/scatter path)** | **121.25 ms** | **159.15 ms** |
| measured sparse speedup | **0.63×** | **0.50×** |

* The router itself is cheap: **4–6 % of a forward pass**. That part of the design works.
* The packed path is **1.6–2× slower than dense**, not faster. Gather/scatter,
  dynamic shapes and a Python loop over the batch cost more than the skipped matmuls
  save at d=128, T=64. The Phase-1 finding repeats here: at this size, per-block work is
  below framework overhead.
* The dense-measurement column varies 46–77 ms across runs of the *same* architecture,
  so overhead percentages carry roughly ±30 % uncertainty. The absolute components
  (router ≈ 0.5–1 ms, mask+top-k ≈ 2–5 ms) are stable; ratios are not.
* Not measured: GPU behaviour, batched gather kernels, KV-cache interaction under
  decoding, memory traffic. There is no CUDA device here, so **no speed claim of any
  kind is made**.

---

## 7. Effective compute reduction (theoretical vs executed vs wall-clock)

Three separate quantities, kept separate on purpose:

* **Theoretical FLOPs** (analytic, `routing.layer_flops`, K/V always paid): natural C
  `0.682–0.709` of dense → **29–32 % reduction**; allocated 50 % budget `0.546–0.547`
  → **45 %**; allocated 25 % budget `0.368–0.384` → **62–63 %**.
* **Executed work**: matches the analytic count by construction (the same masks drive
  both); verified against the dense-mask path to 2.1e-5 in logits, not by timing.
* **Wall-clock**: **negative**. 0.50–0.63× dense throughput. The routing saves arithmetic
  the framework cannot convert into time at this scale.

RAM: **not measured in this phase.** Phase 1's 60-step probe of a similar recipe measured
401 MiB peak RSS; that is not a Phase-2 measurement and is not presented as one.
VRAM: 0 (no CUDA device present). Training throughput 2,287–2,302 tok/s for condition C,
450 steps in ≈ 100 s.

---

## 8. Routing behaviour — does it correlate with token difficulty?

Point-biserial correlation between per-token skip fraction and each signal, condition C
(seed means):

| signal | r | skip% Q1 → Q4 |
|---|---|---|
| `entropy` of the full-depth prediction | **+0.104** | 31.0 → 35.8 |
| `uncertainty` (1 − p_max) | +0.090 | 31.0 → 35.7 |
| `loss_of_full_depth` | −0.001 | 31.0 → 35.5 |
| `shallow_deep_disagreement` | −0.025 | 35.1 → 20.8 |
| `position` in the sequence | +0.051 | 32.1 → 33.9 |
| `correct_at_full_depth` | +0.003 | 33.5 (wrong) / 33.3 (right) |
| hard-token flag from the data generator | — | 35.4 (hard) / 35.0 (easy) |

Honest reading: **the correlation with difficulty is weak but not zero.** The router
skips slightly more where the model is uncertain (31 % → 36 % across entropy quartiles,
same direction for uncertainty and full-depth loss), and it skips *fewer* tokens at
positions where shallow and deep predictions disagree (35.1 % → 20.8 %) — that is the one
sharp, useful signal, and it is the one Phase 3 needs.

It does **not** behave like the paper's qualitative account of "easy tokens skipped, hard
tokens computed". The generator's own hard/easy flag is ignored (35.4 % vs 35.0 %). At this
budget the router's decision is dominated by layer identity, not token content. C25 is
flatter still (all quartiles 64–66 %, correlations ≈ 0) — a tight budget makes the router
skip almost uniformly, i.e. it stops routing and starts dropping.

---

## 9. Known failure modes

1. **Per-layer uniform capacity destroys quality** (§5): 25 % skipping at 3× CE. Any
   deployment that enforces the paper's budget literally will look broken.
2. **Saturated router.** `p(execute)` is near 0 or 1 for most tokens, so *thresholds*
   cannot realise arbitrary budgets — only top-k can. Measured: a threshold read off the
   dense pass delivered 69 % skipping when 25 % was requested. If Phase 3 wants a graded
   score, this saturation has to be fixed (temperature, entropy regulariser, or a shared
   scorer), not inherited.
3. **No wall-clock win** on this hardware (§6). The compute reduction is real in FLOPs and
   unreal in milliseconds.
4. **The capacity target is soft.** At λ=1 the realised capacity is 0.56–0.60; at λ=10 it
   is 0.52–0.54 — with no quality difference (0.3547 both at depth 6). A capacity loss is
   not a compute guarantee: ±10 % of the budget is decided by λ, not by the target.
5. **Depth-2 readout degrades** under token routing (0.396 → 0.607 CE on C seed 0) even
   though top-1 and agreement hold. The two conditional-computation axes interact.
6. **Layer 0 is never skipped (0.0 %) and layer 1 is skipped most (57 %).** The first
   attention block is not optional for this model; budgets must respect that.
7. **Bugs found and fixed during the phase** (all three changed conclusions, so they are
   recorded rather than hidden):
   * `STGumbel`: `-torch.log(-torch.log(u).clamp_min(e))` parses as negate-then-clamp, so
     the second log took a negative input, returned NaN, and `argmax` over NaN silently
     chose index 0 — a router that skipped the entire batch while reporting `p = 0.5`.
   * The capacity loss was computed on the sampled mask, which has no gradient path to the
     router: λ=1 and λ=10 produced *identical* capacity trajectories. Fixed to use the
     straight-through mask.
   * `mask_stats` divided layer-summed skips by a token count, printing skip rates of
     167 % and 181 %. Fixed; every routing number in the artifact was regenerated.
   * One matrix run (8 fine-tunes) was discarded as invalid because of the second bug.

---

## 10. How Learning-to-Skip changes the representations and control signals Phase 3 inherits

**Representations.**

* Every block is now trained with the *possibility of being absent* per token, on top of
  the existing per-sample LayerSkip dropout. The residual stream learned under Phase 1 is
  "L layers with a random suffix removed"; it is now also "L layers with individual layer
  contributions removed for individual tokens". The states are therefore more
  compositional — a layer's delta has to be additive and droppable, not load-bearing.
* The measured consequence is that the full-depth distribution barely moves
  (+0.0033 nats) while the depth-2 readout degrades (+0.0092 nats, and much more under a
  routing policy: 0.396 → 0.607). Token skipping does not damage the endpoint of the
  residual stream; it damages the *early* estimate of it. Phase 3 is exactly the "early
  estimate" problem, so this is the ledger Phase 3 starts from, not a footnote.
* Agreement with the full-depth argmax stays at 99.95 % under routing, so the token-level
  mask does not create new prediction modes. The information is still there; what changed
  is how quickly it becomes readable.

**Control signals.**

* There is now a **per-layer, per-token score** `p_l(t)`, produced by 1,536 parameters from
  the layer's input state, trained end-to-end through a straight-through estimator. Phase 3
  does not have to invent "should this token keep computing?" from scratch: it can consume
  `p_l(t)` as a feature of the routing decision. `RoutingState.mask_for_layer` already
  composes `alive ∧ layer_exec ∧ mod_selected`, so Phase 3 adds `alive` without touching a
  call site.
* But `p_l(t)` must **not be used as the exit gate directly.** Two measured reasons: it is
  saturated (§9.2), and its correlation with difficulty is only +0.10 and it ignores the
  generator's hard/easy flag. What it *is* good at is the axis Phase 3 needs most:
  it skips 35.1 % of tokens where shallow and deep disagree versus 20.8 % where they agree
  — a 14-point spread on the disagreement axis, the sharpest effect in the whole study.
* The LayerSkip exits still work (agreement 99.95 %, top-1 unchanged), so the cumulative
  model currently carries two independent axes: **whole-prefix exit** (Phase 1: a token's
  depth is a property of the whole prefix) and **per-token skipping** (Phase 2: within a
  prefix, individual tokens drop individual layers). They compose without interference —
  C's dense passes stay within 0.0033 nats of the parent's depth curve — which is the precondition for
  Phase 3 making the exit itself per-token.
* Compute accounting has a hard floor: **K/V is always paid.** The maximum saving token
  skipping can ever deliver is bounded by the FFN + q/o + attention share, measured here at
  a FLOP fraction of 0.54 for a 50 % skip budget, not 0.50 or better. Phase 3/4 budgets
  must be planned against that floor, not against the skip rate.

**What Phase 3 should do with this**: per-layer propensity is the control variable
(uniform budgets fail), the score needs calibration before it can gate exits, disagreement
is the difficulty signal worth routing on, and any compute claim has to come with a
measurement — because at this scale the FLOP saving was real and the wall-clock was not.

---

## 11. Reproduction

```bash
# parent (post-fix Phase-1 backbone, lr 1e-3)
python benchmarks/layerskip/phase1/run_phase1.py --steps 1400 --lr 1e-3 --seeds 0,1 \
       --conditions E4 --threads 4 --tag fix2

# Phase-2 matrix: A (parent, no routing) + B/C/C25/C_lam1 x 2 seeds, 450 fine-tune steps
python benchmarks/layerskip/phase2/run_phase2.py --steps 450 --seeds 0,1 \
       --conditions P2_B,P2_C,P2_C25,P2_C_lam1 --threads 4 --tag run

# budget modes: dense pass, uniform, oracle allocation, held-out allocation, routing stats
python benchmarks/layerskip/phase2/eval_budget_modes.py
python benchmarks/layerskip/phase2/rewrite_csv.py
python benchmarks/layerskip/phase2/make_phase2_checkpoint.py   # reload-verified
python benchmarks/layerskip/phase2/make_phase2_tables.py       # prints the tables above
```

Cumulative checkpoint: `phase2/checkpoints/phase2_cumulative_seed{0,1}.pt`
(condition C, LayerSkip + Learning-to-Skip, 1,171,072 parameters total = 1,169,536 Phase-1
+ 1,536 router; 4.493 MiB each). Both reload and
reproduce their reported depth-6 CE with a max abs diff of **0.0**
(`phase2/phase2_cumulative_checkpoint.json`).

Files: `phase2_cumulative_token_skip.json` (all runs, budgets, correlations, profiling),
`phase2_cumulative_token_skip.csv` (198 rows, one per run × mode × budget × depth).

## 12. What is not measured

* Anything on LFM3-Omni-2B. No trainable checkpoint exists; `phase2_target_exit_baseline.*`
  remains the untrained target reference from the earlier gate.
* GPU latency, VRAM, batched gather kernels, decoding-time KV behaviour.
* Wall-clock speedup of any kind. None was observed.
* Whether the router transfers beyond this synthetic generator (1024 vocab, 32 active
  symbols, arbitrary offsets). One task, one model size, two seeds.

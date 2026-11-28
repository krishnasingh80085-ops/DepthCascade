# LayerSkip Training Plan — LFM3-Omni-2B, L = 24

**Status:** PLAN. No code, no run. Gate 4 (`gate4_exit_report.md`) supplies the untrained baseline
this plan must beat.
**Model facts (measured, Gate 1/2):** L = 24 blocks, hidden 2048, vocab 128 000, tied LM head
(no `output.weight`), single `output_norm`, 11 attention + 13 shortconv blocks, sliding-window
attention at blocks 4, 8, 12, 16, 20, `head_count_kv` 16/4 for attention, 1.73B params (from the
3306 MiB F16 file).

---

## 0. Prerequisite that gates everything: a trainable checkpoint

Only GGUF files exist locally. Training needs an HF-style module tree with fp16/fp32 weights, and
**hand-writing LFM3's architecture is forbidden** by the programme's rules. Three routes, in order:

| Route | Validity | Work |
|---|---|---|
| **A. Original HF safetensors** (LiquidAI release) | Exact weights, exact module tree | Download only. **Preferred.** |
| **B. Dequantize the F16 GGUF** | `F16` GGUF stores raw fp16 tensor payloads, so a GGUF→safetensors conversion is **bit-exact** — no numeric loss | Write a container reader (data plumbing, not model code); still requires LiquidAI's `lfm3` modeling implementation to instantiate the module tree |
| **C. Dequantize Q4_K_M** | **Rejected.** Training on a quantized base bakes quantization error into the reference and invalidates every downstream comparison | — |

If neither A nor B yields a HuggingFace-loadable `lfm3`, the programme stops here: the blocker is a
missing upstream artifact, not effort.

**Exit-set constraint (measured, not assumed):** `llama.cpp` refuses any truncation below block 5 —
`LFM3 requires sliding window attention layers`, because the SWA pattern array has its first `True`
at index 4. Every exit depth in this plan is therefore **≥ 6**.

---

## 1. Layer dropout schedule

Paper form: `p_{l,t} = S(t) · D(l) · p_max`, applied per sample (not per tensor), with dropped
samples removed from the layer's compute and re-concatenated afterwards.

**For a finetune of a pretrained model, use the paper's three functions as follows:**

| Term | Choice | Rationale |
|---|---|---|
| `p_max` | **0.20** | The value used in the reference `torchtune` LayerSkip recipe; deep enough to force reliance away from late layers, shallow enough to protect last-layer accuracy |
| `D(l)` (per-layer) | **paper eq. 3: `D(l) = 2^(l/(L−1)) − 1`** | Geometric ramp: 0.000 at layer 0 → 1.000 at layer 23. With `p_max` 0.20: layer 23 → 0.200, layer 20 → 0.165, layer 12 → 0.087, layer 6 → 0.040, layer 0 → 0.000. Earlier drafts of this plan used a linear `l/(L−1)` ramp; that was wrong and has been replaced with the paper's equation as recorded in Gate 1 |
| `S(t)` (time) | **`S(t) = 1` (constant)** | The paper's exponential ramp `S_exp(t) = e^{(t/T)·ln2} − 1` is for **pretraining from scratch**; on a finetune budget it would leave the model barely drop-trained at the end |

**Two schedule variants to choose between, decided by budget:**

- **Finetune (20M tokens, preferred first run):** constant `S(t)=1`, `p_max=0.20`, eq. 3 `D(l)`.
- **Continued pretraining (≥500M tokens):** `S_exp(t)` from 0 → 1 over the run, `p_max=0.20`, eq. 3
  `D(l)`. The paper reports this needs a **higher learning rate** to hold accuracy — budget for an LR
  search.

**Per-depth dropout at the exit set** (eq. 3 `D`, `p_max` 0.20): expected whole-stack survival for an exit at depth `d` is `Π_{l<d} (1 − p_max·D(l))`. For d = 6 that is ≈ 0.90, for d = 12 ≈ 0.70, for d = 24 ≈ 0.13 — shallow exits train on nearly intact stacks while deep exits regularly lose their top layers, which is the mechanism the paper relies on.

## 2. Early-exit loss and weighting

Paper form: `J(X,Y,t) = Σ_l ẽ(t,l) · CE(g(x_{l+1}), Y)`, with
`ẽ(t,l) = C(t,l)·e(l) / Σ_i C(t,i)·e(i)` — normalized so the weights sum to 1.

**No auxiliary heads.** The paper explicitly reuses the single shared LM head `g` and adds no extra
heads, which matches this model: it has no `output.weight` to duplicate, and adding per-exit
RMSNorms is unnecessary for the shared-head formulation. (A per-exit norm is the obvious ablation
if early exits underfit, but it is not in the baseline recipe.)

| Term | Choice | Rationale |
|---|---|---|
| **Exit set `E`** | **{6, 9, 12, 15, 18, 21, 24}** | Identical to the Gate 4 grid so results are directly comparable; sparse exits keep the 128 k-vocab head cost bounded; matches the precedent of sparse exit lists in reference configs |
| **`e(l)` (per-layer scale)** | **paper eq. 7: `e(l) = e_scale · Σ_{i=0}^{l} i` for `l < L−1`, and `e(L−1) = (L−1) + e_scale · Σ_{i=0}^{L−2} i`** | Cumulative-sum weighting, so later layers dominate the normalised sum; the final layer additionally receives a fixed `(L−1)` term that keeps the full-depth path strong. Note `Σ i = l(l+1)/2`, so this grows quadratically in `l` while the last-layer term is a separate additive bonus — it is not simply `(l/L)²`. Earlier drafts used `(l/L)²` as "our choice"; that has been replaced with the paper's equation as recorded in Gate 1 |
| **`e_scale`** | **1.0**, tuned **down** if needed (paper's range 0.1–1.0) | Eq. 7's only free scale, and the paper's knob for exactly the failure we must avoid: a last-layer accuracy drop. Guard: depth-24 PPL must stay within **5 %** of control |
| **`C(t,l)` (curriculum)** | **gradual**, late→early | Adding all exits at all steps slows training and hurts the last layer; gradual enabling protects it. Enable 24+21 at step 0, then 18 @ 20 %, 15 @ 40 %, 12 @ 60 %, 9 @ 80 %, 6 @ 100 % |
| **Rotational alternative** | `C_rot,R`: enable every R-th layer, rotate each step | Use only if the run is short (<500 steps), where a gradual schedule never gives the shallowest exits enough exposure |

**Cost warning, and why 150 steps is only a smoke test:** each exit applies a 128 000 × 2048 head.
Seven exits per token ≈ **1.8 G extra MACs/token** on top of ~1.73 G for the whole stack — the
early-exit loss roughly **doubles** training compute. Any plan that budgets single-exit FLOPs will
undercount by ~2×.

## 3. The four ablation conditions

Identical data, seed, step count, batch shape, LR schedule; only the two mechanisms vary.

| ID | Condition | Layer dropout | Early-exit loss | Question it answers |
|---|---|---|---|---|
| **A** | `control_ft` | off | off (CE at depth 24 only) | How much of any gain is just finetuning? |
| **B** | `dropout_only` | on (`p_max` .20, eq. 3 `D`) | off | Does drop-trained robustness alone help early exit? |
| **C** | `earlyexit_only` | off | on (`E`, eq. 7 `e(l)`, gradual `C`) | Does head alignment alone help? |
| **D** | `full` | on | on | The LayerSkip recipe |

Condition A is non-negotiable: without it, a finetune-driven improvement would be credited to
LayerSkip.

**Shared training settings:** seq len 512, micro-batch 1, grad-accum 8 (4096 tokens/step), bf16
compute with fp32 master weights, gradient checkpointing, AdamW 8-bit, LR **2e-5** cosine with 3 %
warmup (finetune) or the paper's elevated LR (continued pretraining), weight decay 0.1, grad-clip 1.0.
`p_max`, `e_scale` and the curriculum variant are the only tuned hyperparameters — the paper names
exactly these three as tuning-sensitive.

**Two run sizes:**
- **Smoke:** 150 steps (~614 k tokens) — proves the machinery runs and the loss decreases. Says
  nothing about final quality.
- **Reportable:** 2 000+ steps for a finetune (≥8M tokens); ≥500M tokens for continued pretraining.

## 4. Minimum hardware

Effective cost ≈ **20 GFLOP/token** for condition D (stack 10.4 + early-exit heads ≈ 9.7).

| Tier | Memory floor | Time | Verdict |
|---|---|---|---|
| **Smoke (150 steps, ≈614 k tokens)** | bf16 + 8-bit Adam + checkpointing: weights 3.46 + fp32 master 6.92 + grads 3.46 + optimizer 3.46 ≈ **17.3 GB**, +1–2 GB activations → **needs 24 GB VRAM** (RTX 3090/4090) | ~15 min at ~15 TFLOPS effective | Cheapest way to de-risk the pipeline |
| **Minimum credible finetune (20M tokens, 4 conditions)** | Same 24 GB floor | ~1.2 h/condition on A100 40 GB → **≈ 5 h for all four**; ~7.5 h/condition on a 3090 → **≈ 30 h ≈ 1.3 days** | **Recommended first real run** |
| **Continued pretraining (1B tokens, 4 conditions)** | 40–80 GB (A100 40 GB tight, 80 GB comfortable) | ~62 h/condition on one A100 40 GB → **≈ 10 days for all four**; ~8 h/condition on 8×A100 → **≈ 1.3 days** | Only if the finetune tier shows a trend |
| **This machine** | 9.9 GB RAM free, 4 GB VRAM | offload-bound; smoke run ≈ 1 week | **Infeasible** — offloading turns every step into minutes |

A CPU-only fallback needs ≥64 GB RAM (fp32 AdamW 27.7 GB + activations) and ≈1 week per condition;
it is listed for completeness, not recommended.

## 5. Success criteria (measured with the existing runner, unchanged)

Reuse `gate4_runner.py` verbatim against each trained checkpoint, at the same 7 depths, so the
comparison is like-for-like against the untrained baseline.

| Criterion | Threshold |
|---|---|
| Depth 21 PPL | **≤ 42** (2× full depth); today 1 141 |
| Depth 18 PPL | **≤ 42**; today 5 351 |
| Tool calls at depths 21 and 18 | **5/5 name, 5/5 args**; today 0/5 |
| Exact-text agreement at depth 21 | **≥ 90 %**; today 6.2 % |
| Depth 24 regression | **≤ 5 % PPL** vs condition A — the `e_scale` guard |
| Measured latency gain | ≥ 1.10× at depth 21, ≥ 1.20× at depth 18 (already true untrained) |

**Decision gates:** if D does not beat A on depth-21 PPL by ≥2×, the recipe is not working and
`e_scale`/`p_max` need tuning before more compute is spent. If B ≈ D, dropout is doing the work and
the early-exit loss can be simplified. If C ≈ D, dropout can be dropped — a materially cheaper
recipe.

## 6. Guardrails

1. **No corpus contamination.** Gate 4's PPL corpus (`models/corpus_big.txt` slice) must be held out
   of training, or the comparison is meaningless.
2. **No self-speculation.** Explicitly out of scope for this gate, as instructed.
3. **Same quantization for evaluation.** Every trained checkpoint gets quantized with the existing
   pipeline to Q4_K_M before grading, so depth-to-depth differences stay interpretable.
4. **Never confuse `-ngl` with exit depth.** Exit depth is GGUF truncation; `-ngl` is offload.
5. **Keep the untrained grid as the reference row.** No number is reported without it.
6. **Report the three config-only hyperparameters** (`p_max`, `e_scale`, curriculum) for every run,
   since they are the paper's own listed tuning risks.

---

## Work order

1. Obtain a trainable checkpoint (route A, else B). **Stop if neither exists.**
2. Smoke run: condition D, 150 steps, verify loss decreases and depth-24 PPL does not collapse.
3. Run conditions A–D at the finetune tier (20M tokens) on rented 24 GB+ hardware, fixed seed.
4. Grade all four with `gate4_runner.py`; fill the success-criteria table; report against the
   untrained baseline in `gate4_exit_results.json`.
5. Only if depth 21 hits ≤42 PPL with 5/5 tools: extend to continued pretraining for depth 15.

# LayerSkip Phase 1 — Local Feasibility Audit

**Engineer:** Buffy (Freebuff) · **Date:** 2026-11-22
**Scope:** what LayerSkip work can be *scientifically validated on this machine*. No implementation, no training, no experiments launched.

---

## 1. Verdict

# PRIMARY: **LOCAL-SMALL**

The LayerSkip **algorithm** can be validated end-to-end here on a proxy transformer. The **target
model's** early-exit *quality* cannot be validated here at all — its inference is measurable, its
training is not fit. Split verdict, because collapsing these into one label is how "we validated
LayerSkip" gets said about a machine that validated a 6-layer toy.

| Component class | Verdict | Carries science? |
|---|---|---|
| Early-exit **inference** on the target model | **LOCAL** | Yes — already measured (Gates 2, 4) |
| Hidden states, head projection, per-token exits, generic KV | **LOCAL** | Yes, within bounded probes |
| LayerSkip **algorithm** (dropout, exit loss, curricula, ablations) | **LOCAL-SMALL** | Yes, on a proxy only |
| Self-speculative decoding, paper-exact (shared activations + KVQ) | **NOT CURRENTLY FEASIBLE** | Structural blocker, §5.6 |
| Draft-model speculation plumbing | **LOCAL-SMALL** | Plumbing only; zero quality signal |
| Target-model full **training** or full **fine-tuning** | **EXTERNAL-COMPUTE** | Needs ~2.5× the RAM and ~8–30× the time cap |
| Target-model **LoRA** smoke (≤2k tokens) | **LOCAL-SMALL** | Plumbing only, and blocked on a missing checkpoint |

**STOP** at the end of this document. Nothing was implemented and nothing was trained.

---

## 2. Hardware profile (measured this run)

| Resource | Measured | Note |
|---|---|---|
| RAM total | **23.7 GiB** | `GlobalMemoryStatusEx` |
| RAM available | **10.2 GiB** | 56 % load at measurement |
| Pagefile available | 5.1 GiB | **Not usable headroom** — the brief forbids disk-swap rescue |
| GPU | RTX 3050 A Laptop | **4094 MiB** total, **3028 MiB free**, 865 MiB in use |
| Compute capability | 8.9 | driver 610.47 |
| CPU | AMD Ryzen 5 7235HS | 8 logical threads |
| Disk free | 47 GB | 91 % used |
| Python | 3.15.2 | |
| torch / transformers / numpy / safetensors | **all missing** | torch has a cp315 wheel; installable, not installed |
| Backend | llama.cpp build 12584 | **binaries only, zero source** |
| Relevant flags confirmed present | `-ctk/-ctv`, `--spec-draft-*` (+ `-ctkd/-ctvd`), `-lzm` lazy mode | enables §5.5, §5.6 |

**Effective training budget: 10.2 GiB RAM / 3.0 GiB VRAM.** Not 24 GB / 4 GB. The difference is the
whole audit.

---

## 3. Model profile (measured — GGUF metadata + Gate 1/2 audits)

| Property | Value | Source |
|---|---|---|
| Architecture | `lfm3`, decoder-only | GGUF |
| Layers L | **24** | `block_count` |
| Hidden | 2048 | `embedding_length` |
| Vocab | 128 000 | tied to embedding |
| Heads / KV heads | 16 / 4 (attn layers) | `head_count_kv` array |
| Head dim | 128 (K and V) | |
| Params | **1.733 B** | 3 466 628 608 B ÷ 2 (F16 file) |
| F16 weights | **3.23 GiB** | file 3 306 MiB |
| Q4_K_M weights | **1.02 GiB** | file 1 048.7 MiB |
| Truncated d6 (Q4) | **428 MiB** | 449 037 888 B |
| LM head | **tied**, no `output.weight` | tensor list |
| Block kinds | 11 attention `[2,4,…,22]`, 13 shortconv `[0,1,3,5,…,23]` | Gate 1 |
| Shortconv state | `l_cache` 7 → 6-token recurrent window per conv block | |
| Sliding window | 256 (layers 4, 8, 12, 16, 20) | |
| RoPE bases | 1e6 full, 1e4 sliding-window | |
| Minimum loadable depth | **5** (`LFM3 requires sliding window attention layers`) | measured |

### Memory model, computed from those dimensions

| Quantity | Value | Derivation |
|---|---|---|
| fp32 weights | 6.46 GiB | 1.733 B × 4 B |
| fp32 gradients | 6.46 GiB | same |
| AdamW m + v (fp32) | 12.93 GiB | 1.733 B × 8 B |
| **fp32 training total** | **25.85 GiB** | before activations — **2.5× available RAM** |
| bf16 + fp32 master + 8-bit Adam | **16.15 GiB** | 3.23 + 6.46 + 3.23 + 3.23 — **1.6× available RAM** |
| Activations, seq 512, batch 1, ckpt | ~50 MiB | 24 × 512 × 2048 × 2 B |
| Activations, seq 512, no ckpt | ~0.5 GiB | ~10 tensors/layer |
| Logits, 512 tokens | **125 MiB** fp16 | 512 × 128 000 × 2 B — **must free per exit** |
| KV cache | **22.5 KB/token** | 11 attn × 2 × 4 heads × 128 × 2 B |
| KV at ctx 2048 / 8192 | 46 MiB / 184 MiB | |
| Shortconv rolling state | ~640 KB total | 13 × 6 × 2048 × 4 B, **not per-token** |
| Measured Q4 D=24 peak VRAM | **2042 MiB** | Gate 4, ctx 512 — measured, not estimated |

---

## 4. Memory estimates per capability

Every number below is **analytic from the dimensions above** unless marked *measured*.

| # | Capability | Class | Peak VRAM | Peak RAM | Runtime bound |
|---|---|---|---|---|---|
| 1 | Intermediate hidden-state extraction | **LOCAL** | ≤2.2 GiB (1.02 weights + 46 MB KV @2048) | <300 MiB | 7 depths ≈ 3 min |
| 2 | Intermediate LM-head projection | **LOCAL** | +125 MiB (or 16 MiB chunked) | <100 MiB | <1 min |
| 3 | Fixed early-exit inference | **LOCAL** | **2042 MiB measured** | <200 MiB | measured, done |
| 4 | Per-token exit analysis | **LOCAL** | 244 MiB @1000 tokens full-vocab | <200 MiB | 7×32 prompts ≈ 8 min |
| 5 | KV-cache experiments | **LOCAL** | 46–184 MiB | — | <5 min |
| 6 | Self-speculative decoding (paper-exact) | **NOT FEASIBLE** | n/a | n/a | — |
| 7 | LayerSkip forward-pass mods | **LOCAL-SMALL** | 0 (CPU proxy) | <500 MiB | <5 min |
| 8 | Small training experiments | **LOCAL-SMALL** | 0 (CPU) | <500 MiB | 3–5 min/condition |
| 9 | Full target LayerSkip training | **EXTERNAL-COMPUTE** | 3.0 GiB (all) + spill | 25.85 GiB needed | 0.9–3.7 h/condition |
| 10 | Target checkpoint fine-tuning | **EXTERNAL-COMPUTE** (full) / **LOCAL-SMALL** (LoRA smoke) | LoRA 0 | full 25.85 GiB; LoRA **~3.6 GiB** | LoRA 30 steps ≈ 8 min |

---

## 5. Capability audit — item by item

### 5.1 Intermediate hidden-state extraction — **LOCAL**
Two routes. **(A) Truncated GGUF + embeddings endpoint:** `gguf_truncate.py` already produces genuine
D-layer graphs (verified: 287/287 tensors byte-identical at D=24, PPL 20.5016 == source), and
llama-server exposes an embeddings route that yields the post-norm hidden at depth D. Requires a
**≤5 min probe** to confirm the endpoint in build 12584 — not assumed. **(B) HF + `output_hidden_states`**
— needs torch + a checkpoint, neither present. Route A costs 1.02 GiB weights + 46 MB KV, inside
3.0 GiB free. Hidden state itself is 2 MB per 512 tokens at 2048 dims — negligible.

### 5.2 Intermediate LM-head projection — **LOCAL**
`g` = `output_norm` (RMSNorm 2048) → `token_embdᵀ` (128 000 × 2048), **tied, no extra params** — exactly
the paper's shared head, verified from the tensor graph. Projecting one hidden = 262 MFLOP; 512 tokens
= 134 GFLOP ≈ 45 ms at ~3 TFLOPS effective. The constraint is the **125 MiB logits buffer**, not
compute: chunk 64 tokens → 15.6 MiB. If only top-k per token is needed, the server's `logprobs` route
avoids materialising the vocabulary at all.

### 5.3 Fixed early-exit inference — **LOCAL, already done**
Gates 2 and 4 measured the full grid on hardware: 7 depths, PPL, product metrics, TTFT, tok/s, VRAM.
Peak 2042 MiB (Q4, ctx 512). This is the one LayerSkip component already *scientifically* settled
here: on the untrained checkpoint no early exit is usable (only D=24 within 2× PPL; 0/5 tool calls at
every early depth).

### 5.4 Per-token exit analysis — **LOCAL**
Per-depth, per-token agreement is obtainable without an HF path: one truncated model per depth, logprobs
per token, compare across depths. Bounded to 32 prompts × 7 depths ≈ 8 min. Full-vocabulary per-token
KL needs 244 MiB per 1000 tokens (chunked), still inside budget. **Caveat:** this measures *divergence
from full depth*, which is the useful quantity; it cannot implement a mid-pass dynamic router because
the binary exposes no per-layer logits within a single forward pass.

### 5.5 KV-cache experiments — **LOCAL** (generic), **NOT FEASIBLE** (paper's KVQ)
Generic KV work is comfortable: 22.5 KB/token, 46 MiB at ctx 2048, 184 MiB at 8192; `-ctk/-ctv` present
so KV can be quantized to q8_0/q4_0 for a 2–4× cut; prompt-cache reuse testable. **But the paper's KVQ
design does not map onto this model:** only 11 of 24 blocks carry KV, and 13 carry a 7-token
*convolutional recurrent state* for which the paper defines no reuse mechanism. Every fractional exit
(6, 12, 18) lands on a shortconv block, so "resume at layer E with retained KV" is structurally
undefined here — a Gate 1 finding that still stands.

### 5.6 Self-speculative decoding — **NOT CURRENTLY FEASIBLE** (paper-exact)
Two different things are being confused by the label:

- **Paper-exact**: draft d tokens at E layers, then verify using **only the remaining L−E layers**,
  sharing one KV cache plus an exit-query cache. This requires an in-process implementation that can
  start a forward pass at layer E and reuse the draft's activations and cache. The backend is
  **binaries only — no source, no per-layer entry point**. Also blocked by §5.5's conv-state gap and by
  the two RoPE bases that a resumed stack must apply per layer type. **Not feasible here.**
- **Draft-model speculation** (what build 12584 offers via `--spec-draft-*`): a truncated d6 GGUF (428 MiB)
  as draft, Q4 full (1.02 GiB) as target → ~1.5 GiB weights + 2 × 46 MiB KV ≈ **1.9 GiB**, fits inside
  3.0 GiB free. This is *not* the paper's algorithm (it re-runs the full target to verify) and on an
  untrained model the **acceptance rate should be near the random baseline** — it proves plumbing only.

### 5.7 LayerSkip forward-pass modifications — **LOCAL-SMALL**
Layer dropout (eq. 1) and early-exit loss (eq. 5) are module-level changes: they need `forward()` and
hooks. The GGUF+binary path exposes neither, so **this cannot be done on the target model here at
all** — not "slowly", but *structurally*. It is fully implementable and testable on a proxy (§7) at
<500 MiB and <5 min per run.

### 5.8 Small training experiments — **LOCAL-SMALL**
Proxy-scale only. A ~8 M-param decoder needs 8 M × 16 B ≈ 134 MiB for fp32 AdamW; 2 000 steps at
seq 128 is 7.7 TFLOP ≈ 3–5 min on CPU. Fits with large margin and respects the ≤10 min rule.

### 5.9 Full target-model LayerSkip training — **EXTERNAL-COMPUTE**
**STOP condition reached — do not launch.** 25.85 GiB of optimizer+weights+grads vs 10.2 GiB available
(2.5×); 16.15 GiB even in bf16 + 8-bit Adam (1.6×) against 3.0 GiB VRAM. Time: 2.66 TFLOP per
256-token step → 0.9–3.7 h per 150-step condition at 30–120 GFLOPS; ×4 conditions against a 20-min hard
cap. Disk swap would make it *appear* to run, which the brief explicitly forbids. Also blocked upstream:
**no HF checkpoint exists** (0 `config.json`, 0 `.safetensors`).

### 5.10 Target-model checkpoint fine-tuning — **EXTERNAL-COMPUTE** (full) / **LOCAL-SMALL** (LoRA smoke)
- **Full fine-tune**: identical memory profile to §5.9. **Infeasible.**
- **LoRA**: base frozen in F16 (3.23 GiB), adapters ≈ 2–5 M params (≈ 80 MiB with optimizer), grads only
  for adapters → **peak RAM ≈ 3.6 GiB, VRAM ≈ 0 on CPU. This fits.** Time ≈ 17 s/step at seq 64 →
  30 steps ≈ 8.4 min, inside the diagnostic bound. **But** 30 × 64 = 1.9 k tokens is a *plumbing test*,
  not a quality result. Any LoRA run that could claim a quality effect is EXTERNAL-COMPUTE.
- **Algorithmic caveat that outranks the memory one:** with a **tied, frozen** head, the paper's early-exit
  loss cannot adapt `g` to unembed intermediate layers — LoRA can only push intermediate representations
  toward a frozen head. That is a *variant*, not the paper's recipe, and it is unvalidated even in the
  paper. Do not present LoRA results as LayerSkip reproductions.

---

## 6. Runtime discipline

| Test class | Bound | Enforcement |
|---|---|---|
| Diagnostic probe (endpoint, flags, draft acceptance) | **≤10 min** | fixed prompt counts; kill on overrun |
| Proxy training condition | **≤10 min** | 2 000 steps × seq 128 |
| Full exit grid on target | measured at ~11 min (Gate 4) | already within the 20-min max |
| Anything exceeding 20 min | **must be justified or abandoned** | no long jobs |

No test in this phase was launched. The only measured numbers quoted are from Gates 2 and 4, which
already ran inside these bounds.

---

## 7. Proxy-model recommendation

**Purpose: prove the implementation works. It is not evidence about LFM3.**

| Property | Choice | Why it matters |
|---|---|---|
| Architecture | decoder-only transformer, pre-norm, RMSNorm | same block family |
| Layers L | **6** (4 also acceptable) | gives exits {2, 4, 6} — mirrors the 33/67/100 % structure of the 7-depth grid |
| d_model / heads | 256 / 4 (head dim 64) | small enough for CPU, wide enough for real attention |
| FFN | 1024, SwiGLU | matches the target's gated FFN |
| LM head | **tied to embedding** | reproduces the target's most consequential property |
| Attention | causal, with KV cache | required for §5.5/5.6 analogue tests |
| Vocab | 8 192 | keeps logits cheap; 8 192 × 256 head is 2 MiB |
| Params | **≈8.4 M** | fp32 AdamW ≈ 134 MiB |
| Task | synthetic structured sequences + small text slice | early-exit accuracy measurable in minutes |
| Cost | 3–5 min/condition, 4 conditions | inside the 10-min rule |

**Validation targets (all must pass before any target-model claim):** (a) E = L reproduces the baseline
within fp16 tolerance; (b) layer dropout actually drops the intended fraction per sample; (c) the pooled
early-exit loss decreases; (d) the curriculum moves early-exit accuracy in the predicted direction;
(e) the four ablations are measurably distinguishable.

**Do not** substitute a proxy result for a target result in any report. Label every artifact
`algorithm validated — proxy` vs `target model validated`.

---

## 8. External-compute requirements (for the target model)

Consistent with `gate3_training_plan.md`, at ~20 GFLOP/token (7 exits ≈ doubles the stack cost):

| Run | Memory floor | Time (4 conditions) |
|---|---|---|
| Smoke, 150 steps | **24 GB VRAM** (bf16 + 8-bit Adam + ckpt ≈ 17.3 GiB) | ~15 min each |
| Minimum credible fine-tune, 20 M tokens | 24 GB | **≈5 h (A100 40 GB)** / **≈30 h (RTX 3090)** |
| Continued pretraining, 1 B tokens | 40–80 GB | **≈10 days (1×A100)** / **≈1.3 days (8×A100)** |

CPU-only is not a fallback: ≥64 GB RAM and roughly a week per condition.

---

## 9. Findings against the existing training plan (flagged, not silently changed)

Reading the Gate 1 audit's recorded paper equations against `gate3_training_plan.md` surfaces two
discrepancies that should be reconciled before any GPU spend:

| Item | `gate3_training_plan.md` says | Gate 1 recorded from the paper | Action |
|---|---|---|---|
| Layer-dropout schedule `D(l)` | "our choice: linear ramp `l/(L−1)`" | **eq. 3: `D(l) = 2^(l/(L−1)) − 1`** | The paper's form is not linear; the plan's "our choice" framing was wrong to imply it was open. Adopt eq. 3. |
| Early-exit scale `e(l)` | "our choice: quadratic `(l/L)²`" | **eq. 7: `e(l) = e_scale · Σ_{i=0}^{l} i`** (with a separate last-layer term) | Cumulative-sum form is quadratic in spirit but differs in normalisation and in the last-layer treatment. Adopt eq. 7, keep `e_scale` as the tuning knob. |

Both are documentation errors, not measurement errors — no result depends on them. Correcting them is
a prerequisite for a first real training run, not for this audit.

---

## 10. Exact next steps

Each step is bounded; none is launched by this document.

1. **Probe: embeddings endpoint on a truncated GGUF** (≤5 min, Q4 d6 + d24). Confirms §5.1 route A.
2. **Probe: `--spec-draft-*` with the d6 draft** (≤10 min). Confirms draft-model speculation runs;
   record acceptance rate as a *plumbing* baseline only.
3. **Probe: `-ctk/-ctv q8_0` KV quantization + prompt-cache reuse** (≤5 min). Confirms §5.5.
4. **Install torch (cp315 wheel)** only if steps 5–6 proceed. ~2 GB download; 47 GB disk is sufficient.
5. **Build the L=6 proxy** and run the four ablations (A control, B dropout-only, C exit-loss-only,
   D full). Report as `algorithm validated — proxy`.
6. **Obtain a trainable checkpoint** (HF safetensors, or bit-exact dequantization of the F16 GGUF) before
   any target fine-tune — hard prerequisite, currently unmet.
7. **Only then**: LoRA smoke on the target (≤8 min) to prove the plumbing, and explicitly *not* as a quality result.
8. **External compute** for anything that could claim the target model improved.

---

## 11. Boundaries of these claims

- VRAM figures marked *measured* come from Gates 2/4 on this machine. All others are **analytic** from
  hidden 2048 / 24 layers / 11 KV-carrying layers — I did not invent measured-looking numbers.
- No endpoint, flag or speculative path in §5.1/5.5/5.6 has been **executed**; they are classified from
  the build's `--help` surface plus the known model structure, and each carries a probe step before use.
- The proxy is not run yet; §7 is a recommendation, not a result.
- "LOCAL" here means *measurable here*, not *scientifically conclusive*: on the untrained checkpoint the
  early-exit quality is already known to be poor (§5.3).

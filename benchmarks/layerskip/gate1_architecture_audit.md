# LayerSkip — Gate 1 Architecture Audit

**Auditor:** Buffy (Freebuff) · **Date:** 2026-11-22
**Reference:** *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*, arXiv:2404.16710 — paper text read during this audit
**Artifacts:** `benchmarks/layerskip/gate1_architecture_audit.json`, `tests/test_layerskip_architecture.py`
**Hardware:** RTX 3050 A Laptop, 4094 MiB (2704 MiB free) · llama.cpp build 12584

---

## Verdict

# ❌ FAIL

**As a gate decision.** The gate's own precondition — an inspectable F16/HF model implementation — does not exist in this workspace, so **none of the numerical tests (shared-head shapes, full-depth equivalence, KV resumption) could execute**. One structural incompatibility (short-conv recurrent state) is also outside the paper's KVQ cache design.

This FAIL **does not allege incorrect model arithmetic** — no arithmetic was executed. It records that the gate cannot be signed, and it names exactly what would flip it (below).

What *is* established, from the GGUF tensor graph, is genuinely useful: **the LM head is already shared and tied, which is the one requirement of §2.1 that this architecture satisfies for free.**

| Gate item | Status |
|---|---|
| Topology map | ✅ verified from tensor graph |
| Shared LM-head compatibility | ✅ structurally verified (tied head + single `output_norm`) — **not executed** |
| Full-depth equivalence | ❌ not run — no torch, no HF checkpoint |
| KV-cache compatibility | ⚠️ partial — 11 KV layers, 13 conv layers, exit points land on conv blocks |
| Forward-path overhead | ⚠️ measured for llama.cpp, **not** for hidden-state capture |

**To reach PASS WITH WARNINGS:** an HF `lfm3` checkpoint + torch; then `test_shared_head_*`, the shape matrix, `test_full_depth_equivalence` at E=L, and both KV tests passing; plus a written decision on conv-state reuse.

---

## 1. Model topology — the real, source-level answer

**There is no model source code.** No model class, no block class, no `forward()`, no Python
layer definition anywhere in the repository. Inference is a closed prebuilt binary. The only
inspectable ground truth is the **GGUF tensor graph**:

- `models/LFM3-Omni-2B-F16.gguf` (3306.0 MiB)
- `models/LFM3-Omni-2B-Q4_K_M.gguf` (1048.7 MiB)
- `models/gguf_parse.py :: read_gguf(path) -> {meta, tensors, data_start, ver}`

| Property | Value |
|---|---|
| Architecture | `lfm3` |
| Layers **L** | **24 blocks** |
| Hidden | 2048 |
| Vocab | 128000 |
| Heads / head_dim | 16 / 128 |
| RoPE | dim 128, **two bases**: 1e6 (full attn), 1e4 (sliding-window) |
| Sliding window | 256 |
| RMS eps | 1e-5 |
| Short-conv cache | `lfm3.shortconv.l_cache = 7` |

### The finding that changes everything: the blocks are not homogeneous

| Block kind | Indices | Count | State |
|---|---|---|---|
| Self-attention | **2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22** | 11 | KV cache |
| Short convolution | **0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23** | 13 | 7-token conv cache |

No overlap. **13 of 24 layers have no KV cache at all**, and the paper's entire cache-reuse
design (§4.3.3) is built on KV.

### Where the hidden state exists

At the residual boundary between blocks — the output of `blk.N` / input of `blk.(N+1)`. In GGUF
that boundary has **no tensor of its own**; it exists only inside the closed graph at runtime.
The nearest exported artifacts are `blk.N.attn_norm.weight` / `blk.N.ffn_norm.weight` and the
final `output_norm.weight`.

Per-block tensor map, verified:

```
blk.2  (attention): attn_norm, attn_q, attn_q_norm, attn_k, attn_k_norm, attn_v,
                    attn_output, attn_gate, post_attention_norm, ffn_norm,
                    ffn_gate, ffn_up, ffn_down, post_ffw_norm
blk.1  (shortconv): attn_norm, shortconv.in_proj, shortconv.conv, shortconv.out_proj,
                    post_attention_norm, ffn_norm, ffn_gate, ffn_up, ffn_down, post_ffw_norm
```

Note that the short-conv block reuses the `attn_norm` slot name for its own pre-norm — a
source of silent mistakes in any port that assumes `attn_*` implies attention.

---

## 2. Shared LM-head compatibility — ✅ structurally yes

The paper (§2.1) defines the LM head as *"the model's final layer normalization and linear
layer"*, shared by **all** exits, with no auxiliary heads or modules.

| Component | Tensor | Shape | Status |
|---|---|---|---|
| Final norm | `output_norm.weight` | `[2048]` | present |
| Output matrix | `output.weight` | — | **ABSENT** |
| Tied embedding | `token_embd.weight` | `[2048, 128000]` | **is the head** |

So `g = RMSNorm(output_norm) → token_embd ᵀ`, which is exactly the paper's `g`, already shared
by construction. **No new parameters are required for any exit depth.**

**Shape targets** (defined in the test file; unexecuted):

| B | S | expected logits |
|---|---|---|
| 1 | 1 | `[1, 1, 128000]` |
| 2 | 1 | `[2, 1, 128000]` |
| 1 | 16 | `[1, 16, 128000]` |
| 1 | 128 | `[1, 128, 128000]` |
| 1 | 256 | `[1, 256, 128000]` |
| 2 | 256 | `[2, 256, 128000]` |

### ⚠️ A tying risk the paper does not cover

The paper's Llama baselines use **untied** embeddings, and §2.1 explicitly relies on that:
early-layer predictions are *"the previous token projected on the model's embedding layer's
weights, which are different from the weights of the LM head."*

Here they are **the same matrix**. Consequences: (a) a layer-0 exit is nearly an embedding-space
identity; (b) Eq. 5's early-exit loss back-propagates **directly into the token embedding
matrix**, coupling every exit to the input representation. A model can lower early-exit CE by
shrinking embedding norms rather than building useful early representations. This is untested in
the paper and is a real research question for this model, not a formality.

---

## 3. Full-depth equivalence — ❌ not run

Required: `LayerSkip(E = L)` == original model, bit-reasonable, on identical inputs/weights/
dtype/masks/positions/seeds.

**Blocked:** no `torch` (`ModuleNotFoundError`), no HF checkpoint (0 `config.json`, 0
`*.safetensors`), and the GGUF is only reachable through a binary that exposes no logits.

Tolerances defined (in both report and tests):

| dtype | max abs | mean abs |
|---|---|---|
| float32 | 1e-5 | 1e-7 |
| float16 | 5e-3 | 1e-4 |
| bfloat16 | 2e-2 | 5e-4 |

The test implements the check **without any LayerSkip module**: forward hook on
`model.model.layers[E-1]`, then `model.model.norm` + `model.get_output_embeddings()` — the
paper's own head. Coverage: 16 prompts × {32, 64} tokens, 1-token decode, 16-token greedy
equality.

> **Note on the harness.** `test_greedy_generation_equivalence` as written runs generation twice
> with a capturing hook and compares ids. That is a **weak** form — a hook that only stores a
> tensor cannot change generation. The strong version (forcing the last layer's output through
> `norm`+`head` before continuing) belongs in Gate 2 once a module exists to patch. Stated here
> so the test is not over-read as proof.

---

## 4. KV-cache compatibility — ⚠️ partial, one structural gap

Exit depths resolved for this model: **L = 24 → E ∈ {6, 12, 18, 24}**.

| E | Exit block | Kind of exit block | Attention layers with KV retained |
|---|---|---|---|
| 6 | blk.5 | **shortconv** | 2 (blocks 2, 4) |
| 12 | blk.11 | **shortconv** | 5 (2…10) |
| 18 | blk.17 | **shortconv** | 9 (2…16) |
| 24 | blk.23 | shortconv | 11 (all) |

**The gap.** The paper's KVQ cache = single KV cache for layers < E **plus an exit-query cache
holding the query vector of layer E−1** (§4.3.3). It assumes every one of the first E layers
produced KV. Here **all three fractional exit points land on short-conv blocks**, and 13 of 24
layers instead maintain a **7-token convolution cache**. The paper defines **no reuse mechanism
for a convolutional recurrent state**, and an "exit query" has no analogue there.

So: *can the current cache support running first E layers, stopping, and resuming from E?* For
the 11 attention layers, yes in principle — they are ordinary per-layer KV. For the 13 conv
layers, **the reference design does not say what to do**, and that decision changes the
correctness of any later self-speculative stage.

Two further warnings: the model has **two RoPE bases** (1e6 / 1e4) and a **256 sliding window**,
so a resumed stack must apply the right base per layer kind; and block 0 and block 1 are *both*
shortconv, so E=1 and E=2 differ in kind rather than depth.

---

## 5. Forward-path performance (measured) and capture overhead

Gate diagnostic: 64-token prompt, 32-token generation, `-ngl 99 -fa on`, 3 reps (F16: 1 rep).

| Model | Size | pp64 tok/s | tg32 tok/s | TTFT (est) | 32-token gen (est) |
|---|---:|---:|---:|---:|---:|
| **F16** (gate's representation) | 3306 MiB | **206.53** | **17.92** | 310 ms | 1786 ms |
| Q4_K_M | 1048.7 MiB | 2835.57 ± 361.76 | 84.03 ± 1.41 | 22.6 ms | 381 ms |

**The mandated F16 representation is 14× slower in decode** (17.92 vs 84.03 tok/s) and 13.7× in
prefill — consistent with partial CPU offload, since 3.22 GiB cannot be resident in 2.64 GiB free.
This is not a LayerSkip finding; it is the **cost of gates 2–4 on this machine**, and it should be
budgeted before scheduling them.

**Hidden-state capture overhead: not measured** — it requires the HF path. The test
`test_hidden_state_capture_overhead` measures forward with/without a hook and fails above 50 %.

---

## 6. What is already settled, against the paper's four components

| Paper component | Status here |
|---|---|
| §4.1.1 layer dropout (Eq. 1–4: per-sample Bernoulli mask, `D(l)=2^{l/(L−1)}−1`, `S_exp(t)=2^{t/T}−1`) | **absent** — no training code |
| §4.1.2 early-exit loss (Eq. 5–7, `e_scale`, `C_rot,R` / `C_grad`) | **absent** — but the shared head it needs **exists** |
| §4.2 early-exit inference (`g(x_E)`) | **absent** — no HF forward to interrupt |
| §4.3 self-speculative decoding + KVQ cache | **blocked** by the conv-state gap |

Two things worth stating plainly, because they are where this gate is usually fudged:

1. **Early exit without the training recipe is not LayerSkip.** It is an untrained early-exit
   model, expected to be poor (§2.1, §4.2). The paper's gains come from `p_max`/`e_scale`
   training, not from the ability to call the head early.
2. **The paper's speedups are end-to-end latencies** (1.34×–2.16×), not FLOP ratios. Any future
   headline from this project must be a measured latency, per the same method.

---

## 7. Blockers

1. **No model source** — architecture knowable only from GGUF tensors.
2. **No HF checkpoint** — 0 `config.json` / `*.safetensors`; the gate requires F16/HF.
3. **No `torch`** — no logits, hidden states, gradients or cache objects can exist.
4. **No `pytest`** — contract tests skip rather than run.
5. **Closed binary** — no hidden-state or logits interface.
6. **Conv-state reuse** — 13/24 layers, undefined by the paper's KVQ design.
7. **F16 does not fit VRAM** — 3.22 GiB vs 2.64 GiB free; 17.92 tok/s decode.

## 8. Warnings

- **Tied head:** every exit's gradient flows into the embedding matrix; untested in the paper.
- **Heterogeneous blocks:** Eq. 5 sums exits over all layers assuming homogeneity; "layer E" here changes kind.
- **Exit depths 6/12/18 all land on conv blocks** — early-exit accuracy there is not comparable to the paper's homogeneous results.
- **Two RoPE bases + 256 sliding window** must be respected by any resumed stack.
- **Prompt-set contamination carried forward:** the existing 10+5 evaluation prompts are used for both selection and reporting (Final Review, finding B4). Reusing them for early-exit accuracy would inherit that bias.
- **Skips are not passes.** This gate must not be signed off by a green pytest run in an environment where every test skipped.

---

## 9. Recommended next step

1. Obtain or reconstruct an HF `lfm3` checkpoint (the F16 GGUF is lossless for this purpose) and install `torch` + `pytest`.
2. Run `tests/test_layerskip_architecture.py`. Gates 2–3 are then decided by numbers, not argument.
3. In parallel, decide the **conv-state question**: whether cache reuse for the 13 short-conv layers is (a) recomputed from the last 7 tokens on resume, (b) stored alongside KV, or (c) excluded by choosing exit depths that coincide with attention blocks. Option (c) is cheap to test now: E ∈ {even blocks} would put exits at attention boundaries.

No training, no early-exit inference and no speculative decoding were implemented in this gate.

---

## Summary

| | |
|---|---|
| Topology verified from tensors | yes (L=24, 2048 hidden, 128k vocab, 11 attn / 13 conv) |
| Shared head verified structurally | **yes** (tied, single `output_norm`) |
| Numerical tests defined / executed | 8 / **0** |
| Exit depths resolved | 6, 12, 18, 24 |
| Forward paths measured | 2 (F16, Q4_K_M) |
| Blockers / warnings | 7 / 6 |
| **Verdict** | **FAIL — gate not satisfiable in this workspace** |

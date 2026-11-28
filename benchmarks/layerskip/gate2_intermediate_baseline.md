# LayerSkip — Gate 2: Intermediate-Exit Baseline

**Auditor:** Buffy (Freebuff) · **Date:** 2026-11-22
**Question:** *Does the pretrained model already contain useful predictive information before the final layer?*
**Artifacts:** `gate2_intermediate_baseline.json`, `gate2_intermediate_baseline.csv`, this report
**Hardware:** RTX 3050 A Laptop (4094 MiB, ~2.6 GiB free) · llama.cpp build 12584

---

## Verdict

# ❌ FAIL — baseline not established

**This is not a null result. Nothing was measured at any depth below 24, so no claim in either
direction is possible.** The depth curve *is* the deliverable, and it could not be produced:
the model is only executable through prebuilt llama.cpp binaries, which expose **no per-layer
hidden state and no exit-depth control**.

I checked rather than assumed:

- `llama-perplexity --help` → no logit / layer / exit / hidden-state flag. `-lzm` is lazy tensor
  loading; `-ngl` is **GPU layer offload, not exit depth**. Treating `-ngl` as depth would
  silently measure CPU-offload slowdown and call it early exit.
- `torch` absent (`ModuleNotFoundError`), no HF checkpoint (0 `config.json`, 0 `*.safetensors`).

**Why I did not reimplement the forward pass in numpy:** an lfm3 pass means GQA attention with
RoPE (two bases), a 256 sliding window, a 7-token shortconv state, SwiGLU, and a 128 000 × 2048
tied head. Its numbers would be indistinguishable from its bugs, and the head alone is 262 M
MACs/token — the 32 768-position target is far outside a 30-minute budget. A fabricated depth
curve would be worse than none.

**What I did measure**, because it is real and useful: the full-depth anchor on F16, and the
latency microbenchmark.

---

## 1. Measured: full depth (E = 24)

| Metric | Value |
|---|---|
| Perplexity | **20.5016 ± 1.0761** |
| Cross-entropy | **3.0206 nats** |
| Conditions | 40 000-char slice of `models/corpus_big.txt`, `-c 512`, 16 chunks, F16 |

**Comparability warning — read this before quoting it.** This is *not* the `10.6166` PPL
elsewhere in this repo. That figure used the **full corpus at `-c 2048` on a quantized build**;
this is a **40 k-char slice at `-c 512` on F16**. The per-chunk values run
`10.49 → 15.73 → … → 20.50`, so the slice is heterogeneous and the single aggregate hides a 2×
difficulty range. Top-k accuracy was **not** produced — `llama-perplexity` has no such output.

The depth-by-depth metrics the gate specifies (CE, PPL, top-1/5/10, agreement, KL, % identical)
all require intermediate logits. None were produced.

## 2. Measured: latency (full depth only)

`llama-bench`, 128-token prompt, 32 generated, 5 reps:

| Metric | Value |
|---|---|
| Prefill pp128 | 660.68 ± 35.81 tok/s |
| Decode tg32 | 16.82 ± 1.41 tok/s |
| TTFT (derived) | **193.7 ms** |
| 32-token decode (derived) | **1902.6 ms** |
| Latency / token | **59.5 ms** |
| Total latency | **2096.3 ms** |

`llama-bench` reports mean ± std over 5 reps — **p95 is not available** from this tool, so it is
not reported rather than estimated. VRAM was not re-polled during this bench; the file is
3.22 GiB against ~2.6 GiB free, which is why decode runs at 16.82 tok/s (partial offload).

**Only 1 of the 4 requested latency configurations was measured.** The 75 % / 50 % / 25 % arms
need an exit implementation, and measuring them before the depth curve exists would be
pointless — there is no reason to expect a latency win at a depth whose quality is unknown.

---

## 3. The exit grid, resolved for this model

L = 24, so the fractions map to **E ∈ {3, 6, 9, 12, 15, 18, 21, 24}**:

| Fraction | E | Exit block | Block kind | Layers removed | Layer-frac removed |
|---|---:|---|---|---:|---:|
| 12.5 % | 3 | `blk.2` | **attention** | 21 | 87.5 % |
| 25 % | 6 | `blk.5` | shortconv | 18 | 75.0 % |
| 37.5 % | 9 | `blk.8` | **attention** | 15 | 62.5 % |
| 50 % | 12 | `blk.11` | shortconv | 12 | 50.0 % |
| 62.5 % | 15 | `blk.14` | **attention** | 9 | 37.5 % |
| 75 % | 18 | `blk.17` | shortconv | 6 | 25.0 % |
| 87.5 % | 21 | `blk.20` | **attention** | 3 | 12.5 % |
| 100 % | 24 | `blk.23` | shortconv | 0 | 0 % |

**Two caveats that will shape the eventual curve.**

1. The grid **alternates block kinds**, so a curve drawn from it confounds depth with kind
   (attention vs shortconv). Paired depths (E=5 vs 6) would separate them.
2. **Layer fraction ≠ FLOP fraction.** FFN is 65.5 % of weights, attention 6.7 %, shortconv
   12.6 %. Removing half the layers removes ~half the FFN plus ~half of one non-FFN slot —
   roughly **42 %** of per-token compute, not 50 %.

A dense scan of all 24 layers is moot while zero intermediate logits are obtainable; the CSV
records the 8-grid and states this.

---

## 4. The six questions

| # | Question | Answer |
|---|---|---|
| 1 | At what depth do useful predictions emerge? | **UNANSWERED** — no intermediate logits |
| 2 | How far from final-layer quality are the exits? | **UNANSWERED** |
| 3 | Which depths are promising? | **UNANSWERED** — and for this model the answer will not transfer from the paper's homogeneous Llama |
| 4 | How much compute could theoretically be removed? | Structurally computable, **not** a measured result: 87.5 % of *layers* at E=3 down to 12.5 % at E=21; FLOP-equivalent lower (~42 % at E=12) |
| 5 | What is the quality loss? | **UNANSWERED** |
| 6 | What happens to tool calling? | **UNANSWERED** at depth. The only tool numbers in the repo are final-depth, quantized-build values (5/5 name, 5/5 args) measured on the same prompts that drove quantization allocation — an optimistic upper bound, not a baseline for exits |

**Early stopping:** not applied — no exit point was measured, so there is no catastrophic region
to flag. The rule stays on the record for the run that follows.

---

## 5. What would make this gate answerable

1. HF `lfm3` checkpoint + `torch` (the F16 GGUF is lossless for reconstruction).
2. Run the eight depths: capture `hidden_states[E]`, apply `model.model.norm` +
   `get_output_embeddings()`, compute CE/top-k/agreement against the final layer.
3. **Cost estimate on this machine:** 32 768 positions × 24 depths of head projection. At F16's
   measured 16.82 tok/s sequential decode this would be hours if done token-by-token — so
   **batch the positions** (one forward over 128 tokens yields all 128 positions at once) and
   project all 8 depths in a single pass. That turns it into ~256 forwards × ~0.2 s ≈ **1 minute
   of compute**, plus head cost. Without batching, this gate cannot fit the budget; with it, it
   fits easily. That is the single most important implementation detail for whoever runs it.

---

## 6. Scientific-integrity ledger

| Label | Items |
|---|---|
| **measured** | F16 PPL 20.5016 ± 1.0761 (40 k-char slice, `-c 512`); pp128 660.68 tok/s; tg32 16.82 tok/s; derived TTFT 193.7 ms and 59.5 ms/token |
| **inferred** | the ~42 %-of-FLOPs figure for E=12, from the parameter census |
| **not measured** | every metric at every depth < 24; p95 latency; VRAM during the bench; F16 product metrics |
| **not claimed** | anything about where predictions emerge, their quality, or tool-calling behaviour at depth |

No weights, tokenizer, architecture or quantization code were modified. The only file created
for evaluation is a 40 000-byte slice of the existing corpus (`eval_slice_40k.txt`), used to stay
inside the time budget.

---

## Summary

| | |
|---|---|
| Exit points specified / measured | 8 / **0** |
| Depth-curve rows | **0 measured, 8 null** |
| Full-depth anchors measured | 2 (PPL, latency) |
| Latency configs measured / requested | 1 / 4 |
| Wall clock | under 5 min (budget 10–20, hard max 30) |
| Budget reductions applied | corpus slice for the anchor; no exit points evaluated |
| **Verdict** | **FAIL — baseline not established** |

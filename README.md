# DepthCascade

**Cumulative Depth Reduction for Efficient Transformer Inference**

Krishna Singh — Krish AI Lab (independent, self-funded)

Layer skipping with learning-to-skip, Mixture-of-Depths capacity control, ShortGPT block removal
and self-speculative decoding are implemented and measured cumulatively on a 6-layer proxy
transformer, and an untrained early-exit grid on LFM3-Omni-2B is reported as a negative result.
Every table and figure in the accompanying technical report is generated from a JSON artifact in
`benchmarks/layerskip/` by `make_figures.py`; nothing is transcribed by hand. The one exception is
the single Kaggle T4 run in §7 of the report, which stored no output artifact and is labelled as
such.

The full write-up is **[REPORT.md](REPORT.md)**.

## Headline results

All positive results below are from the proxy stack: 6 layers, d_model 128, a 1024-token synthetic
vocabulary, CPU inference, 4 seeds. Two baselines are involved, so the compute figures are given in
two tables rather than one before/after column.

**Cumulative stack, as a fraction of a dense model** (analytic; `flop_fraction` divides by the dense
FLOPs of the stack at that same depth, so the reference for the accepted stack is a dense 5-block
model rather than the 6-block one):

| Metric | Dense reference | Accepted cumulative stack | Change |
|---|---|---|---|
| Analytic FLOP fraction, full cumulative stack | 1.0 (dense, same depth) | 0.3729 | −62.7 % |

**Accepted ShortGPT stage against its own parent** (the routed stack before the block removal; these
are per-token costs and counts, not fractions of the dense model):

| Metric | Parent stack, 6 blocks | After removing block [5] | Change |
|---|---|---|---|
| FLOPs per token | 941,842.02 | 783,416.97 | −16.8 % |
| Parameters | 1,171,330 | 1,022,082 | −12.7 % |
| Cumulative cross-entropy | 1.036612 | 1.082792 | +0.0462 nats |
| Cumulative perplexity | 2.8215 | 2.9544 | — |
| Model size, MiB | 4.4683 | 3.8989 | — |
| Active layers per token | 1.9485 | 1.5287 | — |

**Self-speculative decoding**, on the pruned stack (greedy, draft exit 2, k = 12): 94.2 tok/s plain
decode to 156.6 tok/s, a speedup of 1.6788×, which is the mean of the four per-seed ratios (the two
aggregate columns divide to 156.625 / 94.200 = 1.6627).

The two compute tables answer different questions and are not interchangeable. `flop_fraction` is
computed against a dense model of the same depth (`_flop_fraction` in
`benchmarks/layerskip/phase2/run_phase2.py` sums over that model's own blocks), so the parent's
0.3824 is a fraction of a dense six-block model while 0.3729 is a fraction of a dense five-block
model: the two fractions do not share a denominator and subtracting one from the other is not
meaningful. `flops_per_token` is each stack's own analytic cost, so the 941,842.02 → 783,416.97
pair is a like-for-like per-token comparison (−16.8 %) and is the figure to use for the pruning
stage. The −62.7 % states the accepted stack against a dense model of its own depth, not against
the dense 6-layer model.

The speculative output is token-identical to plain decoding in every configuration of Table 4,
including deliberately corrupted drafts.

The 1.6788× is the saved 4-seed artifact. A fresh 2-seed re-run of the same script under the same
protocol gives **1.4398×** (102.2 → 147.0 tok/s at k = 8, acceptance 0.8074 against 0.8515), so the
saved figure did not reproduce exactly; the per-seed speeds inside the saved sweep span 1.2922× to
2.1968×, a spread wider than the gap between the two runs. Both numbers are reported.

The LayerSkip + learning-to-skip mechanism alone reaches an analytic FLOP fraction of
0.6237–0.6448 with mixed-depth training and 0.6524–0.6696 without it, against a cumulative
cross-entropy cost of +0.0462 nats for the accepted stack. Energy and GPU utilisation are
**NOT MEASURED**.

## Negative result: untrained early exit on LFM3-Omni-2B

LFM3-Omni-2B ships as GGUF only, with no trainable checkpoint, so the grid measures what the
shipped model does when layers are removed by rewriting the GGUF block count.

| Exit depth | Layers skipped | Perplexity | Tools (name) | Instructions | Peak VRAM MiB |
|---|---|---|---|---|---|
| 24 | 0 | 21.2511 | 5/5 | 9/10 | 2042 |
| 21 | 3 | 1,141.1905 | 0/5 | 4/10 | 1915 |
| 18 | 6 | 5,350.8554 | 0/5 | 3/10 | 1813 |
| 15 | 9 | 8,504.0019 | 0/5 | 0/10 | 1707 |
| 12 | 12 | 62,907.4198 | 0/5 | 0/10 | 1599 |
| 9 | 15 | 140,772.6077 | 0/5 | 0/10 | 1487 |
| 6 | 18 | 297,638.8261 | 0/5 | 0/10 | 1379 |

Truncation is not a viable speedup on an untrained stack. Removing 3 of 24 layers (12.5 %) raises
perplexity from 21.2511 to 1,141.1905, tool calling falls from 5/5 to 0/5 on both name and
arguments, instruction following falls from 9/10 to 4/10, and median latency improves only 1.11×.
Long generation shrinks without error: 194.8 → 165.1 → 104.1 mean words per prompt at depth
24 → 21 → 18. The truncation itself is faithful — depth 24 re-derived from the source reproduces
287/287 tensors byte-identically — so the collapse belongs to the untrained model, not the writer.
The artifact's Pareto summary therefore keeps only full depth: `earliest_acceptable_depth = 24`.
No 30–40 % compute reduction on this model was measured, and none is claimed.

## Hardware

| | Proxy phases 1–6 | 2B grid (gates 2, 4) | Kaggle T4 baseline |
|---|---|---|---|
| Compute | CPU, 4 threads, no CUDA device | Laptop GPU: NVIDIA **RTX 3050 A, 4,094 MiB (4 GB) VRAM**, 1 GPU, `-ngl 99` | Tesla T4 ×2, `-ngl 999`, 14,960 MiB budget |
| System RAM | — | 9.9 GB | — |
| Software | Python 3.15.2, PyTorch 2.15.0+cpu, Windows 11 | llama.cpp build 12584 | llama.cpp b12823 (CUDA 12.8) |
| Precision | fp32 | Q4_K_M, plus an F16 sweep | Q4_K_M and F16 |

Training a LayerSkip 2B checkpoint was infeasible on this hardware: fp32 AdamW needs about 27.7 GB
and mixed precision about 19 GB, against 9.9 GB of RAM and 4 GB of VRAM. Gate 3 (training) never
ran; `benchmarks/layerskip/gate3_training_plan.md` holds the arithmetic. That constraint is why the
trained methods were developed and measured on a proxy.

## Reproduce

```bash
python -m pip install -r requirements.txt

# proxy phases, in dependency order; each writes its artifact into benchmarks/layerskip/
cd benchmarks/layerskip
python phase1/run_phase1.py  --steps 1100 --seeds 0,1 --conditions E0,E1,E2,E3,E4 --tag fix2
python phase2/run_phase2.py  --steps 500  --seeds 0,1 --conditions P2_B,P2_C,P2_C25,P2_C_lam01
python phase3/run_phase3.py  --seeds 0,1,2,3 --conditions P3_MIXED,P3_NOMIX --append
python phase4/run_phase4.py  --seeds 0,1,2,3 --conditions P4_SHARED,P4_INDEP,P4_NOMOD
python phase5/run_phase5.py  --seeds 0,1,2,3 --stages 2
python phase6/run_phase6.py  --seeds 0,1,2,3 --out phase6_cumulative_self_spec.json

# the fresh 2-seed self-speculation re-run quoted above
python phase6/run_phase6.py  --seeds 0,1 --out phase6_self_spec_recheck.json

# tables and figures used by the report
cd ../..
python make_figures.py            # writes figures/*.png and figures/tables.md
python make_figures.py --check    # reports which artifacts are present
```

Which report item comes from which artifact:

| Report item | Artifact | Produced by |
|---|---|---|
| Table 1 (§5) | `phase3_adaptive_depth.json`, `phase5_cumulative_shortgpt.json` | `make_figures.py` |
| Table 2 (§5), pruning ladder | `phase5_cumulative_shortgpt.json` | `make_figures.py` |
| Table 3 (§5), capacity sweep | `phase4/phase4_cumulative_mod.json` | `make_figures.py` |
| Figure 1 | `phase4/phase4_cumulative_mod.json`, `phase5_cumulative_shortgpt.json` | `make_figures.py` |
| Table 4 (§5), speculation | `phase6_cumulative_self_spec.json`, `phase6_self_spec_recheck.json` | `phase6/run_phase6.py` |
| Figure 2, per-layer skip rates | `phase2_cumulative_token_skip.json` | `phase2/run_phase2.py` |
| Table 5, Figure 3 (§6) | `gate4_exit_results.json` | `gate4_runner.py`, `gguf_truncate.py` |
| Depth curve, fidelity proof | `gate2_depth_curve.json` | `make_gate2_artifacts.py` |
| Kaggle T4 baseline (§7) | no artifact stored — one interactive run | not reproducible here; see §7 |

The 2B grid needs `models/LFM3-Omni-2B-Q4_K_M.gguf`, `models/LFM3-Omni-2B-F16.gguf`, the
40 k-character slice committed as `benchmarks/layerskip/eval_slice_40k.txt`, and the llama.cpp
binaries `llama-perplexity`, `llama-bench`, `llama-quantize`. Model weights are not distributed
with this repository.

## Repository layout

```
REPORT.md                          technical report
README.md                          this file
LICENSE                            MIT
requirements.txt                   proxy stack, figure generation, architecture test
make_figures.py                    regenerates figures/*.png and figures/tables.md from the artifacts
figures/                           fig1_quality_vs_compute.png, fig2_skip_rates_by_layer.png,
                                   fig3_2b_ppl_vs_depth.png, tables.md
benchmarks/layerskip/              proxy phases 1-6 and the 2B gates, with every artifact
  gate1_architecture_audit.*       LayerSkip architecture contract audit
  gate2_depth_curve.*              depth curve by GGUF truncation, plus the D = 24 fidelity proof
  gate2_intermediate_baseline.*    recorded FAIL: llama.cpp exposes no per-layer hidden states
  gate3_training_plan.md           memory arithmetic that ruled out 2B training
  gate4_exit_results.*             untrained 2B early-exit grid (quality, tasks, timing, generation)
  gate4_extra.json, gate4_grid.json  per-prompt task results and the raw grid
  gate4_runner.py, gguf_truncate.py  harness for the grid and the block-removal tool
  eval_slice_40k.txt               40 k-character perplexity slice
  cumulative_manifest.json         lineage of every checkpoint and condition
  phase1/                          LayerSkip training conditions E0-E4, exits, failure modes
  phase2/                          learning-to-skip router, per-layer propensity, budget modes
  phase3/                          adaptive depth and CALM-style confidence thresholds
  phase4/                          Mixture-of-Depths capacity sweep and router ablations
  phase5/                          ShortGPT block-removal ladder with the 0.05-nat gate
  phase6/                          self-speculative decoding at a trained exit
  phase6_self_spec_recheck.json    fresh 2-seed re-run of phase 6
  plots/                           per-depth SVG plots from the gate 2 sweeps
  depth/, depth_q4/                raw truncation sweeps (F16 and Q4_K_M)
tests/                             architecture contract test for the proxy stack
run_full_stack.py                  headless runner for the llama.cpp / GGUF benchmark notebook
LFM3_Omni_FullStack_AIKosh.ipynb    Kaggle T4 notebook behind the numbers in §7 of the report
```

Not distributed here: model weights and quantized copies (`models/`), trained `.pt` checkpoints,
local run outputs (`reports/`), and the earlier target-side quantization exploration
(`benchmarks/phase2`–`benchmarks/phase5`, `benchmarks/mod`), which depended on working copies of the
model that were deleted and is not cited by the report.

## Limitations

The report's [§8](REPORT.md#8-limitations) is the authoritative list. Principal items:

- **Proxy only.** 6 layers, d_model 128, a synthetic vocabulary, CPU. Nothing here establishes that
  the gains transfer to a real model or real text.
- **No trained 2B checkpoint exists.** The 2B results are the untrained early-exit grid only.
- **NOT MEASURED:** energy (all phases), GPU utilisation (all phases), VRAM for the proxy (no CUDA
  device), wall-clock speedup as an acceptance gate, end-to-end serving throughput for a pruned
  stack, repeat runs of the Kaggle T4 baseline, latency standard deviation on the 2B grid.
- The skip masks themselves saved no wall-clock time on CPU (`masked_over_unmasked` 0.978–1.034
  across four seeds); the only throughput gain that survived re-measurement is self-speculation.
- Mixture-of-Depths capacity was swept at inference only, from one trained capacity of 0.75.
- Seeds: 4 for phases 3, 4 and 6; 2 for phases 1 and 2; one run per depth for the 2B grid.
- The 1.6788× is the saved 4-seed artifact; the re-run gives 1.4398× on two seeds. Both are
  reported, and neither is a claim about any model other than this proxy.

## Related work

- M. Elhoushi et al. **LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding.**
  ACL 2024. arXiv:2404.16710 — <https://arxiv.org/abs/2404.16710>
- D. Raposo et al. **Mixture-of-Depths: Dynamically allocating compute in transformer-based language
  models.** 2024. arXiv:2404.02258 — <https://arxiv.org/abs/2404.02258>
- X. Men et al. **ShortGPT: Layers in Large Language Models are More Redundant Than You Expect.**
  2024. arXiv:2403.03853 — <https://arxiv.org/abs/2403.03853>
- Y. Leviathan, M. Kalman, Y. Matias. **Fast Inference from Transformers via Speculative Decoding.**
  ICML 2023. arXiv:2211.17192 — <https://arxiv.org/abs/2211.17192>
- T. Schuster et al. **Confident Adaptive Language Modeling.** NeurIPS 2022. arXiv:2207.07061 —
  <https://arxiv.org/abs/2207.07061>

The contribution here is a single cumulative measurement of these mechanisms on one stack, under one
evaluation protocol and with seeds. To our knowledge, no prior work jointly evaluates these four
methods in a single cumulative study.

## Author

Krishna Singh, Krish AI Lab. This work is independent and self-funded; it was carried out on a
laptop and on free-tier hosted GPU time.

## License

MIT — see [LICENSE](LICENSE).

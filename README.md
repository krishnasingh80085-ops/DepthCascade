# Efficient Transformer Inference

Layer skipping, pruning and self-speculative decoding on a 6-layer proxy, plus an untrained
early-exit study on LFM3-Omni-2B.

The full write-up is **[REPORT.md](REPORT.md)**. Every number in it is generated from the JSON
artifacts in `benchmarks/layerskip/` by [`make_figures.py`](make_figures.py); nothing is typed in by
hand.

## Headline results (proxy, 6 layers, d_model 128, CPU, 4 seeds)

| | Before | After |
|---|---|---|
| FLOPs per token | 941 842 | 783 417 (−16.8 %) |
| Parameters | 1 171 330 | 1 022 082 (−12.7 %) |
| Cumulative cross-entropy | 1.036612 | 1.082792 (+0.0462 nats) |
| Cumulative perplexity | 2.9390 | 2.9544 |
| Self-speculative decode | 94.2 tok/s | 156.6 tok/s (1.68×) |

The decoded tokens are **identical** to plain decoding in all 72 speculative configurations, including
deliberately corrupted drafts.

**Reproduction status of the 1.68×:** it is the saved 4-seed artifact. A fresh 2-seed re-run of the
same script gives **1.44×** (102.2 → 147.0 tok/s, acceptance 0.8074 vs 0.8515), and the per-seed
speeds in the saved sweep span 1.29×–2.20×. Both numbers are reported in the report; neither is
claimed as a real-model result.

## Negative result (LFM3-Omni-2B, untrained early exit)

On the shipped checkpoint, truncating layers is not a viable speedup: perplexity **21.2511** at full
depth becomes **1 141.19** at depth 21 (3 of 24 layers removed) and **297 638.83** at depth 6, while
tool calling drops from **5/5** to **0/5** already at depth 21. Median latency improves only 1.11× at
depth 21. That is the gap trained skipping is meant to close, and the reason the trained methods in
this repo were measured on a proxy.

## What this is not

- **Not 2B results.** Proxy results are 6 layers, d_model 128, a 1024-token synthetic vocabulary and
  CPU inference. They are not claims about LFM3-Omni-2B or any other real model.
- **No trained 2B checkpoint.** The 2B work is the untrained early-exit grid only; the training was
  infeasible on this hardware (see below).
- **No 30–40 % compute cut on the 2B.** That band exists only at proxy scale (FLOP fraction
  0.6237–0.6696 with LayerSkip + learning-to-skip).
- **No MeMo.** There is no MeMo implementation, config or result anywhere in this repository (a
  case-sensitive search for `MeMo` over every `.md`, `.py` and `.json` returns zero hits).
  Mixture-of-Depths is the nearest implemented mechanism and is reported under its own name.

## Hardware and environment

| | Proxy phases 1–6 | 2B grid (gates 2, 4) | Kaggle T4 run |
|---|---|---|---|
| Compute | CPU, 4 threads, no CUDA device | 1 laptop GPU, NVIDIA **RTX 3050 A, 4 094 MiB (4 GB)** VRAM, `-ngl 99` | Tesla T4 ×2, `-ngl 999` |
| Software | Python 3.15.2, PyTorch 2.15.0+cpu, Windows 11 | llama.cpp build 12584 | llama.cpp b12823 (CUDA 12.8) |
| Precision | fp32 | Q4_K_M + F16 | Q4_K_M + F16 |

A LayerSkip-trained 2B checkpoint was out of reach: fp32 AdamW needs ~27.7 GB and mixed precision
~19 GB against 9.9 GB RAM and 4 GB VRAM. Gate 3 (training) never ran; `gate3_training_plan.md` holds
the arithmetic.

## Repository layout

```
REPORT.md                     technical report (tables and figures generated from artifacts)
make_figures.py               regenerates every table in REPORT.md and figures/*.png
figures/                      generated figures + figures/tables.md (all markdown tables)
benchmarks/layerskip/         proxy phases 1-6, 2B gates, every JSON/MD/CSV artifact, and the
                              scripts that wrote them (phase*/run_phase*.py, gate4_runner.py,
                              gguf_truncate.py, verify_*_outputs.py)
  gate2_*                     depth curve by GGUF truncation + the D=24 fidelity proof
  gate4_*                     untrained 2B early-exit grid (quality, tasks, timing, long generation)
  phase1_*                    LayerSkip training conditions E0-E4
  phase2_*                    learning-to-skip router, per-layer skip propensity, budget modes
  phase3_*                    adaptive depth + CALM-style confidence thresholds
  phase4/                     Mixture-of-Depths capacity sweep and router ablations
  phase5/                     ShortGPT block-removal ladder with the 0.05-nat quality gate
  phase6/                     self-speculative decoding (same weights, draft at a trained exit)
tests/                        architecture test for the proxy stack
run_full_stack.py             headless runner for the llama.cpp / GGUF benchmark notebook
LFM3_Omni_FullStack_AIKosh.ipynb   the Kaggle T4 notebook behind the numbers in REPORT.md §7
```

Large inputs are deliberately absent: `models/` (the 3.5 GB F16 and 1.1 GB Q4_K_M GGUFs), trained
`.pt` checkpoints, and `reports/` (local run outputs, including a 1.1 GB quantized copy). The 2B gate
scripts also need `models/corpus_big.txt`; a 40 k-character slice of it is committed as
`benchmarks/layerskip/eval_slice_40k.txt` so the perplexity protocol is inspectable.

The earlier target-side exploration directories (`benchmarks/phase2` … `benchmarks/phase5`,
`benchmarks/mod`, mostly quantization sweeps and their logs) are deliberately **not** part of this
repository: they depend on 3.2 GB working copies of the model that were deleted for disk space, and
nothing in REPORT.md cites them. What the report does cite — the gate protocol, the truncation tool,
the depth curve and the exit grid — is in `benchmarks/layerskip/`, including
`gate3_training_plan.md`.

## Reproduce

```bash
python -m pip install -r requirements.txt

# proxy phases, in dependency order (each writes its artifact into benchmarks/layerskip/)
cd benchmarks/layerskip
python phase1/run_phase1.py --steps 1100 --seeds 0,1 --conditions E0,E1,E2,E3,E4 --tag fix2
python phase2/run_phase2.py --steps 500  --seeds 0,1 --conditions P2_B,P2_C,P2_C25,P2_C_lam01
python phase3/run_phase3.py --seeds 0,1,2,3 --conditions P3_MIXED,P3_NOMIX --append
python phase4/run_phase4.py --seeds 0,1,2,3 --conditions P4_SHARED,P4_INDEP,P4_NOMOD
python phase5/run_phase5.py --seeds 0,1,2,3 --stages 2
python phase6/run_phase6.py --seeds 0,1,2,3 --out phase6_cumulative_self_spec.json

# the fresh 2-seed self-speculation check quoted in the report
python phase6/run_phase6.py --seeds 0,1 --out phase6_self_spec_recheck.json

# tables and figures
cd ../..
python make_figures.py            # writes figures/*.png and figures/tables.md
python make_figures.py --check    # only reports which artifacts are present
```

Which result comes from which artifact:

| Report item | Artifact | Regenerated by |
|---|---|---|
| Table 1, Table 2 (§5) | `phase3_adaptive_depth.json`, `phase5_cumulative_shortgpt.json` | `make_figures.py` |
| Table 3, Figure 1 | `phase4/phase4_cumulative_mod.json`, `phase5_...json` | `make_figures.py` |
| Table 4 (§5) | `phase6_cumulative_self_spec.json`, `phase6_self_spec_recheck.json` | `phase6/run_phase6.py` |
| Figure 2 | `phase2_cumulative_token_skip.json` | `phase2/run_phase2.py` |
| Table 5, Figure 3 (§6) | `gate4_exit_results.json` | `gate4_runner.py` + `gguf_truncate.py` |
| Depth curve, fidelity proof | `gate2_depth_curve.json` | `make_gate2_artifacts.py` |
| Kaggle T4 numbers (§7) | `LFM3_Omni_FullStack_AIKosh.ipynb` outputs | that notebook, Run All |

## Limitations

The report's [§8](REPORT.md#8-limitations) is the authoritative list. In short:

- Proxy only; the gains may not transfer to real models or real text.
- **NOT MEASURED:** energy (all phases), GPU utilisation (all phases), proxy VRAM (no CUDA device),
  wall-clock speedup as a gate (a ±20 % run-to-run swing on this CPU swamps a ~17 % effect, and the
  skip mask itself measured no wall-clock saving), end-to-end serving throughput for a pruned stack,
  repeat runs of the Kaggle T4 baseline, latency standard deviation on the 2B grid.
- Mixture-of-Depths capacity was swept at **inference only** from one trained capacity (0.75); no
  from-scratch MoD pretraining was run.
- The 2B grid is one run per depth; the proxy phases use 4 seeds (2 for phases 1 and 2).
- Phase 1 found that LayerSkip's paper dropout schedule alone degrades the final layer at this
  budget (284–373 % final-depth CE versus the control); the suffix-dropout variant is what works
  here. Phase 2 found that a *uniform* per-layer skip budget triples CE (0.3561 → 1.0621 at a 0.75
  budget) where a propensity-allocated budget costs 0.0014 nats.
- Two harness bugs (a stale server on port 8099 and an unverified model identity) were found and
  fixed before the published 2B grid; an earlier intermediate-exit attempt is preserved as a
  recorded FAIL rather than deleted.

## References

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

## License

MIT — see [LICENSE](LICENSE).

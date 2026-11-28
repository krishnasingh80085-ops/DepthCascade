# Phase 6 — self-speculative decoding on the cumulative model

`algorithm validated — proxy` · parent: `PHASE5_STRUCTURAL_PRUNING` · contract: LayerSkip + Learning-to-Skip + Adaptive depth + CALM + Mixture-of-Depths + ShortGPT layer removal + Self-speculative decoding

## 1. What this phase adds

Speculation without a second model. The draft is the same stack stopped at a trained early exit; the verifier is the remaining blocks continuing from the draft's cache and its residual at the exit layer. The model, its exits, its CALM threshold, its Learning-to-Skip routers and its MoD capacity are exactly the Phase-5 stack.

- **draft** — the same stack stopped at a trained early exit (Phase-5 exit depth E)
- **verify** — the remaining blocks (E+1..L) in ONE pass over the k draft positions
- **second model** — False
- **cache reuse** — single KV cache per layer: the draft fills layers 1..E, verification continues from layer E+1 and extends the same cache
- **activation reuse** — the draft's residual at layer E is handed to layer E+1 (the paper's exit-query reuse); prefix layers are not rerun
- **rollback** — on rejection the cache is truncated to the accepted prefix; the short-conv state is rebuilt from the accepted positions' own mixer inputs because it is a rolling tail of inputs, not positions
- **routing** — CALM/LTS/MoD decisions are per-token functions of the token's own state, so the draft and the verifier take identical decisions at shared layers; MoD uses its calibrated decode-time threshold
- **compute honesty** — block deltas are multiplied by the routing mask; MoD's packed compute path is not used at decode time, so no speed number depends on MoD's own saving

Base: depth 5, exits [2, 4, 5], kinds `attn-conv-attn-conv-attn`, 1,021,824 parameters (3.8979 MiB), τ from the Phase-5 calibration, MoD threshold re-bisected to capacity 0.75 at decode time (0: 0.61328, 1: 0.625, 2: 0.60083, 3: 0.61511).

## 2. Correctness first

The reference is the plain cumulative decode: deterministic greedy, one token per pass, full stack, same policy. Speculation must reproduce it token for token, and the cache must rebuild from the accepted prefix — a silently wrong hidden state would show up as a divergence later in the sequence, not as an error.

- configurations compared: **72** (draft depth × k × seed)
- outputs identical to plain decoding: **all**
- teacher-forced agreement of the reference itself: 1.0

The sweep does reject tokens: at the accepted draft depth the acceptance runs from 0.980 at k=2 down to 0.852 at the longest k, so rejection, correction and cache rollback are live in the measurements, not only in theory. The corrupted-draft cases below push the rejection rate much higher to make the rollback path fail loudly if it were wrong:

| seed | draft | k | noise p | exact | acceptance | accepted/pass | cache checks | max cache Δ |
|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 4 | 0.2 | yes | 0.734 | 2.94 | 64 | 3.81e-06 |
| 0 | 2 | 4 | 0.4 | yes | 0.706 | 2.82 | 68 | 3.81e-06 |
| 0 | 2 | 8 | 0.2 | yes | 0.533 | 4.00 | 48 | 3.81e-06 |
| 0 | 2 | 8 | 0.4 | yes | 0.471 | 3.43 | 56 | 3.81e-06 |
| 0 | 4 | 4 | 0.2 | yes | 0.734 | 2.94 | 64 | 3.81e-06 |
| 0 | 4 | 4 | 0.4 | yes | 0.706 | 2.82 | 68 | 3.81e-06 |
| 0 | 4 | 8 | 0.2 | yes | 0.533 | 4.00 | 48 | 3.81e-06 |
| 0 | 4 | 8 | 0.4 | yes | 0.471 | 3.43 | 56 | 3.81e-06 |
| 1 | 2 | 4 | 0.2 | yes | 0.606 | 2.39 | 80 | 4.29e-06 |
| 1 | 2 | 4 | 0.4 | yes | 0.547 | 2.16 | 89 | 4.29e-06 |
| 1 | 2 | 8 | 0.2 | yes | 0.385 | 2.91 | 66 | 4.29e-06 |
| 1 | 2 | 8 | 0.4 | yes | 0.319 | 2.36 | 81 | 4.29e-06 |
| 1 | 4 | 4 | 0.2 | yes | 0.687 | 2.70 | 70 | 4.29e-06 |
| 1 | 4 | 4 | 0.4 | yes | 0.671 | 2.64 | 72 | 4.29e-06 |
| 1 | 4 | 8 | 0.2 | yes | 0.463 | 3.47 | 55 | 4.29e-06 |
| 1 | 4 | 8 | 0.4 | yes | 0.405 | 2.98 | 64 | 4.29e-06 |
| 2 | 2 | 4 | 0.2 | yes | 0.725 | 2.88 | 66 | 4.05e-06 |
| 2 | 2 | 4 | 0.4 | yes | 0.706 | 2.82 | 68 | 4.05e-06 |
| 2 | 2 | 8 | 0.2 | yes | 0.517 | 3.84 | 50 | 4.05e-06 |
| 2 | 2 | 8 | 0.4 | yes | 0.464 | 3.43 | 56 | 4.05e-06 |
| 2 | 4 | 4 | 0.2 | yes | 0.734 | 2.94 | 64 | 4.05e-06 |
| 2 | 4 | 4 | 0.4 | yes | 0.706 | 2.82 | 68 | 4.05e-06 |
| 2 | 4 | 8 | 0.2 | yes | 0.533 | 4.00 | 48 | 4.05e-06 |
| 2 | 4 | 8 | 0.4 | yes | 0.471 | 3.43 | 56 | 4.05e-06 |
| 3 | 2 | 4 | 0.2 | yes | 0.734 | 2.94 | 64 | 8.58e-06 |
| 3 | 2 | 4 | 0.4 | yes | 0.706 | 2.82 | 68 | 8.58e-06 |
| 3 | 2 | 8 | 0.2 | yes | 0.533 | 4.00 | 48 | 8.58e-06 |
| 3 | 2 | 8 | 0.4 | yes | 0.471 | 3.43 | 56 | 8.58e-06 |
| 3 | 4 | 4 | 0.2 | yes | 0.734 | 2.94 | 64 | 8.58e-06 |
| 3 | 4 | 4 | 0.4 | yes | 0.706 | 2.82 | 68 | 8.58e-06 |
| 3 | 4 | 8 | 0.2 | yes | 0.533 | 4.00 | 48 | 8.58e-06 |
| 3 | 4 | 8 | 0.4 | yes | 0.471 | 3.43 | 56 | 8.58e-06 |

## 3. Benchmark: plain decoding vs self-speculation

| draft exit | k | acceptance | accepted tokens/pass | verification passes/token | layer calls/token | tok/s | latency/token | TTFT | speedup | exact |
|---|---|---|---|---|---|---|---|---|---|---|
| — (plain) | — | 1.000 | 1.00 | 1.00 | 4.90 | 94 | 10.685 | 10.9 ms | 1.00× | yes |
| 1 | 1 | 1.000 | 1.00 | 0.979 | 4.90 | 91 | 11.086 | 24.6 ms | 0.97× | yes |
| 1 | 2 | 0.540 | 1.08 | 0.914 | 5.48 | 74 | 13.953 | 29.6 ms | 0.78× | yes |
| 1 | 4 | 0.279 | 1.10 | 0.904 | 7.18 | 56 | 18.628 | 34.4 ms | 0.59× | yes |
| 1 | 6 | 0.190 | 1.10 | 0.904 | 8.85 | 46 | 22.339 | 37.3 ms | 0.49× | yes |
| 1 | 8 | 0.145 | 1.10 | 0.904 | 10.44 | 40 | 25.486 | 43.2 ms | 0.43× | yes |
| 1 | 12 | 0.101 | 1.10 | 0.904 | 13.41 | 32 | 32.575 | 50.1 ms | 0.33× | yes |
| 2 | 1 | 1.000 | 1.00 | 0.979 | 4.90 | 86 | 11.698 | 26.4 ms | 0.92× | yes |
| 2 | 2 | 0.980 | 1.96 | 0.509 | 3.56 | 113 | 8.978 | 33.5 ms | 1.20× | yes |
| 2 | 4 | 0.949 | 3.77 | 0.267 | 2.92 | 140 | 7.254 | 40.2 ms | 1.49× | yes |
| 2 | 6 | 0.923 | 5.47 | 0.186 | 2.76 | 150 | 6.774 | 50.4 ms | 1.60× | yes |
| 2 | 8 | 0.895 | 7.06 | 0.148 | 2.77 | 154 | 6.821 | 61.2 ms | 1.64× | yes |
| 2 | 12 | 0.852 | 9.99 | 0.112 | 2.90 | 157 | 6.950 | 81.4 ms | 1.68× | yes |
| 4 | 1 | 1.000 | 1.00 | 0.979 | 4.90 | 92 | 10.822 | 23.6 ms | 0.99× | yes |
| 4 | 2 | 0.995 | 1.99 | 0.502 | 4.52 | 99 | 10.165 | 34.1 ms | 1.05× | yes |
| 4 | 4 | 0.985 | 3.91 | 0.256 | 4.32 | 110 | 9.092 | 50.7 ms | 1.18× | yes |
| 4 | 6 | 0.975 | 5.80 | 0.173 | 4.28 | 109 | 9.215 | 67.5 ms | 1.16× | yes |
| 4 | 8 | 0.966 | 7.63 | 0.132 | 4.29 | 113 | 8.863 | 80.2 ms | 1.21× | yes |
| 4 | 12 | 0.938 | 11.04 | 0.093 | 4.42 | 107 | 9.477 | 117.1 ms | 1.15× | yes |

`layer calls/token` counts *sequential* block executions per generated token: k·E draft steps plus (L−E) verification steps, divided by the tokens the round produced. `verification passes/token` is rounds per token.

Both sides of the compute account matter, so both are reported. Sequential work goes down — 4.90 block executions per token when decoding plainly, 2.90 at the accepted configuration — because accepted tokens were read out at depth 2 and never touched the deeper blocks. Total block-position work goes up: one round is k·E + (L−E)·(k+1) position-steps for at most k+1 tokens, i.e. 6.31 per token here against 5 for plain decoding. Speculation therefore buys latency (fewer sequential steps and fewer kernel-wide passes), not a smaller FLOP count — and on this proxy it also buys compute, because the early exit is where most accepted tokens are read out.

## 4. Which draft depth, and why not a fixed fraction

The draft depth is chosen from the exits the model was actually trained and pruned to keep (Phase 5: exits [2, 4, 5]), not from a percentage of the stack. Depth 1 is included as an ablation: it is below the first trained exit, so it is cheap and unreliable.

| draft depth | best k | acceptance at best k | accepted/pass | speedup | tok/s |
|---|---|---|---|---|---|
| 2 | 12 | 0.852 | 9.99 | 1.68× | 157 |
| 4 | 8 | 0.966 | 7.63 | 1.21× | 113 |

Depth 2 wins, at k=12: **1.68×** (157 tok/s) with 9.99 accepted tokens per pass. Depth 4 reaches 1.21× with acceptance 0.966: its draft agrees a little more often, but every draft token costs two extra blocks, and that is the cost that decides. The depth-1 ablation shows the other failure mode: below the first trained exit the draft is cheap but wrong often enough that even k=12 recovers only about a token per pass, and the extra draft work is pure loss.

That is the concrete answer to "do not choose the draft depth by an arbitrary percentage": the choice is made among the exits the model was trained to use, and the ablation below the first exit shows what happens when it is ignored.

## 5. Speculation length

| draft exit | k | acceptance | accepted/pass | verification passes/token | layer calls/token | speedup | tok/s |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 1.000 | 1.00 | 0.979 | 4.90 | 0.97× | 91 |
| 1 | 2 | 0.540 | 1.08 | 0.914 | 5.48 | 0.78× | 74 |
| 1 | 4 | 0.279 | 1.10 | 0.904 | 7.18 | 0.59× | 56 |
| 1 | 6 | 0.190 | 1.10 | 0.904 | 8.85 | 0.49× | 46 |
| 1 | 8 | 0.145 | 1.10 | 0.904 | 10.44 | 0.43× | 40 |
| 1 | 12 | 0.101 | 1.10 | 0.904 | 13.41 | 0.33× | 32 |
| 2 | 1 | 1.000 | 1.00 | 0.979 | 4.90 | 0.92× | 86 |
| 2 | 2 | 0.980 | 1.96 | 0.509 | 3.56 | 1.20× | 113 |
| 2 | 4 | 0.949 | 3.77 | 0.267 | 2.92 | 1.49× | 140 |
| 2 | 6 | 0.923 | 5.47 | 0.186 | 2.76 | 1.60× | 150 |
| 2 | 8 | 0.895 | 7.06 | 0.148 | 2.77 | 1.64× | 154 |
| 2 | 12 | 0.852 | 9.99 | 0.112 | 2.90 | 1.68× | 157 |
| 4 | 1 | 1.000 | 1.00 | 0.979 | 4.90 | 0.99× | 92 |
| 4 | 2 | 0.995 | 1.99 | 0.502 | 4.52 | 1.05× | 99 |
| 4 | 4 | 0.985 | 3.91 | 0.256 | 4.32 | 1.18× | 110 |
| 4 | 6 | 0.975 | 5.80 | 0.173 | 4.28 | 1.16× | 109 |
| 4 | 8 | 0.966 | 7.63 | 0.132 | 4.29 | 1.21× | 113 |
| 4 | 12 | 0.938 | 11.04 | 0.093 | 4.42 | 1.15× | 107 |

Longer is not free. At draft depth 2 acceptance falls from 1.000 at k=1 to 0.852 at k=12, while accepted tokens per pass rise from 1.00 to 9.99. Throughput is within 4% of its peak for k in 8, 12 and peaks at k=12 (157 tok/s); below the band each extra draft step is sequential work that the longer verification has not yet paid for, and past it the falling acceptance is what would make longer drafts worse. Lengths in the band are equivalent within CPU noise, which is why the accepted k is the measured maximum and the band is reported alongside it.

### Adaptive speculation

k is chosen per round from the confidence of the token that produced the draft (Phase-3 `max_prob`). The bucket table is fitted on a calibration stream by accepted tokens per millisecond, frozen, and then evaluated once:

`bucket by max_prob of the readout that produced the pending token: < 0.80 -> k=12, < 0.95 -> k=12, else k=12`

| seed | fitted table (low / mid / high confidence) |
|---|---|
| 0 | k = 12 / 12 / 12 |
| 1 | k = 6 / 8 / 2 |
| 2 | k = 8 / 6 / 8 |
| 3 | k = 12 / 12 / 12 |

| seed | draft | adaptive tok/s | adaptive speedup | exact |
|---|---|---|---|---|
| 0 | 2 | 205 | 2.01× | yes |
| 0 | 4 | 116 | 1.14× | yes |
| 1 | 2 | 124 | 1.21× | yes |
| 1 | 4 | 82 | 0.80× | yes |
| 2 | 2 | 139 | 1.63× | yes |
| 2 | 4 | 90 | 1.06× | yes |
| 3 | 2 | 178 | 2.01× | yes |
| 3 | 4 | 111 | 1.26× | yes |

Adaptive k averages **1.72×** against **1.68×** for the best fixed k, so on this task it beats the fixed choice. The confidence signal is nearly always in one bucket here (the task is easy and the model is confident), so there is little for a per-round policy to exploit. That is a property of the proxy and is reported rather than tuned away: the evaluator never refits the table on its own prompts.

## 6. Where the time goes

For the accepted configuration (2 / k=12), per round:

- draft: **85.4%** (54.26 ms)
- verification: **13.9%** (8.85 ms)
- acceptance bookkeeping: 0.3% (0.17 ms)
- cache truncation/rebuild: 0.4% (0.23 ms)

The bottleneck is the draft stage: 85.4% of the round is spent producing candidates that the single batched verification (13.9%) then checks, while acceptance bookkeeping and the cache rebuild are together under 1%. That split is what the k sweep acts on: extending k adds draft work linearly but verification only once per round, so the useful lever is fewer or cheaper draft steps per accepted token — either a faster early exit or a higher acceptance rate — not a longer draft.

## 7. Gates and verdict

- equivalence: **PASS**
- rejection robustness: **PASS**
- speed: **PASS**
- stability: **PASS**
- memory: **PASS**

equivalence: every configuration reproduces plain decoding exactly; rejection: exact outputs and exact cache rebuilds under corrupted drafts; speed: at least 5% faster than plain decoding; stability: accepted configuration keeps acceptance >= 0.5; memory: decode cache no larger than plain decoding (+5%), one weight copy

Accepted configuration: **draft exit 2, k=12**, 9.99 accepted tokens per verification pass at 0.852 acceptance, **1.68×** plain-decoding throughput (157 tok/s vs 94), all gates PASS.

Memory: 1 weight copy (3.8979 MiB), decode cache 102.0 KiB speculative vs 100.5 KiB plain — the draft reuses the same cache, which is the point of self-speculation. Process RSS 217.3 → 244.8 MiB (informational: allocator retention, not deployment memory). VRAM: not measured, no GPU.

## 8. Limitations

- proxy scale only: a 5-block, d_model=128 decoder on a synthetic table language; nothing here predicts a 7B model's speculative speedup
- acceptance is high but not 1 on this proxy: at draft depth 2 it runs from 0.980 at k=2 to 0.852 at k=12, so rejection and rollback happen in the ordinary sweep as well; the corrupted-draft runs push the rejection rate far above what this task produces on its own
- the trade is latency for FLOPs: sequential block executions per token fall from 4.90 when decoding plainly to 2.90 at the accepted configuration, because accepted tokens are read out at the draft exit and skip the deeper blocks, while block-position work rises to 6.31 per token against 5 for plain decoding; a GPU with large-batch matmuls would weight that trade differently
- MoD runs dense-with-mask at decode time, so its packed compute saving is not realised and no measured speedup depends on it
- wall clock is CPU with Python dispatch per block; there is no CUDA here and no VRAM measurement
- batch size 1: batched speculation across sequences and pipelined verification are not exercised

Checkpoints consumed: 0: phase5_d5_posttrain_seed0.pt, 1: phase5_d5_posttrain_seed1.pt, 2: phase5_d5_posttrain_seed2.pt, 3: phase5_d5_posttrain_seed3.pt.

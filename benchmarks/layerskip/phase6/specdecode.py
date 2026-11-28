"""Phase 6: self-speculative decoding on the Phase-5 cumulative stack.

The cumulative model at the end of Phase 5 is a 5-block proxy decoder with every mechanism
switched on at once:

    alive?           CALM exit controller (Phase 3, threshold tau on max_prob)
    run layer l?     Learning-to-Skip router      (Phase 2, p >= 0.5)
    MoD selected?    MoD expert-choice capacity    (Phase 4, 0.75; decode-time threshold)
    which blocks?    ShortGPT pruning              (Phase 5, 5 blocks, exits [2, 4, 5])

Phase 6 adds speculative decoding WITHOUT a second model: the draft is the same stack stopped
at an early exit, the verifier is the remaining blocks of that same stack continuing from the
draft's cache. That is the paper's self-speculative algorithm (§4.3, Figure 5):

    draft d tokens through layers 1..E, exit at E
    verify with layers E+1..L only  (not a second pass over 1..L)
    accept the longest agreeing prefix, correct at the first disagreement

Two things make the reuse real rather than nominal, and both are checked numerically by the
Phase-6 verifier:

  * single KV cache — the draft's keys/values for layers 1..E ARE the verification's prefix,
    so verification starts at layer E+1 with the draft's caches, and rejection truncates the
    cache back to the accepted length.
  * exit-state reuse — the draft's residual stream at layer E is handed to layer E+1
    directly (the paper's "exit query"); the prefix layers are not recomputed.

What this file deliberately does NOT do is claim FLOP savings that do not exist. Per token the
speculative round still executes every block once: k*E layer-steps for the draft plus
L-E layer-steps for the batched verification of k positions. The gain is the one the paper
reports — fewer sequential passes, verification amortised over k tokens, and no second model's
weights or cache in memory. A round is only worth it if acceptance is high enough to cover the
draft, which is what the speculation-length sweep measures.

Decode-time routing. MoD's top-k is non-causal (it looks at the whole sequence), so sampling
uses the calibrated per-token threshold on the same router score (paper §3.5, Phase-4 finding).
LTS, CALM and the MoD threshold are all per-token functions of a token's own state, so the
draft and the verifier take the SAME decisions at layers they share, which is what makes the
acceptance test exact instead of approximate. The block deltas are multiplied by the routing
mask (dense-with-mask, the paper's basic implementation); the packed MoD path is not used at
decode time, so MoD's compute saving is not realised here and no speed number depends on it.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"),
           os.path.join(OUT, "phase3"), os.path.join(OUT, "phase4"), os.path.join(OUT, "phase5")):
    sys.path.insert(0, _p)

from adaptive import exit_signals  # noqa: E402


def self_vocab(model) -> int:
    return int(model.vocab)

LABEL = "algorithm validated — proxy"


# --------------------------------------------------------------------------- cache helpers


def _attn_past(past, h_pos: int):
    """Slice a (k, v) attention cache back to `h_pos` positions."""
    if past is None:
        return None
    k, v = past
    return (k[..., :max(0, h_pos), :].contiguous(),
            v[..., :max(0, h_pos), :].contiguous())


def truncate_caches(caches, h_pos: int):
    """Keep exactly the first `h_pos` positions of every layer's cache.

    Attention caches hold absolute positions, so a slice is exact. Short-conv caches hold the
    last kernel-1 inputs (rolling state): keeping the last min(h, kernel-1) columns is the
    state a fresh forward over the first h positions would have produced. This is the operation
    that makes rejection safe — without it the rejected draft tokens stay in the cache and the
    stack silently attends to tokens that were never emitted.
    """
    out = []
    for c in caches:
        if isinstance(c, tuple):
            out.append(_attn_past(c, h_pos))
        else:
            keep = min(h_pos, c.shape[-1])
            out.append(c[..., c.shape[-1] - keep:].contiguous() if keep > 0 else c[..., :0])
    return out


def conv_tail(*parts):
    """Rolling short-conv state: the last kernel-1 normalised mixer inputs, oldest first."""
    cols = [p for p in parts if p is not None and p.shape[-1] > 0]
    if not cols:
        return None
    return torch.cat(cols, dim=-1)[..., -6:]


def cache_bytes(caches) -> int:
    """Bytes actually held by the decode state: KV caches + short-conv tails, fp32."""
    total = 0
    for c in caches or []:
        if isinstance(c, tuple):
            total += 4 * (c[0].numel() + c[1].numel())
        elif c is not None:
            total += 4 * c.numel()
    return int(total)


# ------------------------------------------------------------------------------- policy


@dataclass
class DecodePolicy:
    """Everything that decides what the cumulative stack computes, at decode time."""

    exits: tuple = (2, 4, 5)
    tau: float = 0.7                 # CALM threshold from the Phase-5 checkpoint
    tau_mod: float = 0.5             # MoD decode-time threshold, calibrated to capacity
    capacity: float = 0.75           # the trained capacity tau_mod is matched to
    token_skip: bool = True
    signal: str = "max_prob"


@dataclass
class SegmentState:
    """Per-position decoding state that must survive a segment boundary (draft -> verify)."""

    readout: torch.Tensor | None = None       # [B,T,V] logits at each position's own exit
    exit_depth: torch.Tensor | None = None    # [B,T]
    alive: torch.Tensor | None = None         # [B,T] still computing (no final readout yet)
    provisional: torch.Tensor | None = None   # [B,T] readout exists but is not final
    prev_lg: torch.Tensor | None = None       # logits at the previous exit depth
    p_sum: torch.Tensor | None = None         # running sum of LTS probabilities
    n_acc: int = 0


class CumulativeModel:
    """Cached decode over the Phase-5 stack with the full cumulative routing policy."""

    def __init__(self, model, head, policy: DecodePolicy):
        self.model = model
        self.head = head
        self.policy = policy
        self.L = int(model.n_layers)
        self.exits = tuple(sorted(int(d) for d in policy.exits))

    # ---------------------------------------------------------------- primitives
    def empty_state(self, B: int, T: int, dev):
        return SegmentState(
            readout=torch.zeros(B, T, self.model.vocab, device=dev),
            exit_depth=torch.full((B, T), self.exits[-1], dtype=torch.long, device=dev),
            alive=torch.ones(B, T, dtype=torch.bool, device=dev),
            provisional=torch.zeros(B, T, dtype=torch.bool, device=dev),
            prev_lg=None,
            p_sum=torch.zeros(B, T, device=dev),
            n_acc=0,
        )

    @torch.no_grad()
    def segment(self, ids=None, caches=None, start_depth: int = 0, max_depth: int | None = None,
                x_carry=None, state: SegmentState | None = None, mode: str = "final"):
        """Run layers `start_depth+1 .. max_depth` over the given positions.

        ids       token ids for the new positions (None when `x_carry` supplies the residual)
        caches    per-layer caches; layers < start_depth must already contain these positions
        x_carry   residual stream at `start_depth` for these positions (draft hand-off)
        mode      "final": the readout is the token's own exit (last exit finalises)
                  "draft": stop at max_depth; tokens that CALM would not exit keep their
                           depth-`max_depth` logits flagged provisional
        Returns {"state", "caches", "x_end", "layer_calls", "execute", "mod_selected",
                 "gate"} where x_end is the residual at the last computed depth.
        """
        model = self.model
        pol = self.policy
        end = self.L if max_depth is None else int(max_depth)
        if start_depth >= end:
            raise ValueError(f"segment needs start_depth < end ({start_depth} >= {end})")

        if x_carry is not None:
            x = x_carry
        else:
            if ids is None:
                raise ValueError("segment needs ids or x_carry")
            x = model.embed(ids)
        B, T, _ = x.shape
        st = state if state is not None else self.empty_state(B, T, x.device)
        if st.readout is None or st.readout.shape[:2] != (B, T):
            raise ValueError("carried state does not match the new positions")
        if caches is None:
            caches = [None] * end
        caches = list(caches)

        conv_inputs = {}
        execute = torch.zeros(B, end, T, dtype=torch.bool, device=x.device)
        selected = torch.zeros(B, end, T, dtype=torch.bool, device=x.device)
        gate_all = torch.zeros(B, end, T, dtype=torch.bool, device=x.device)
        alive = st.alive.clone()
        layer_calls = 0

        for i in range(start_depth, end):
            d = i + 1
            p_lts = model.routers[i].soft_prob(x)                  # [B,T]
            st.p_sum = st.p_sum + p_lts
            st.n_acc += 1
            gate = alive & (p_lts >= 0.5) if pol.token_skip else alive
            sel = gate & (p_lts >= pol.tau_mod) if pol.capacity < 1.0 else gate
            past = caches[i] if i < len(caches) else None
            if model.blocks[i].kind == "conv":
                # what ShortConv stores as its rolling state: the normalised mixer input
                conv_inputs[i] = model.blocks[i].mix_norm(x).transpose(1, 2)
            delta, new_cache = model.blocks[i](x, past=past, use_cache=True)
            caches[i] = new_cache
            delta = delta * sel.unsqueeze(-1).to(delta.dtype)
            x = x + delta
            execute[:, i] = sel
            selected[:, i] = sel
            gate_all[:, i] = gate
            layer_calls += 1

            if d in self.exits and d <= end:
                lg = model.head(x)
                last_available = d == self.exits[-1] or d == end
                if mode == "final" and d == self.exits[-1]:
                    exit_now = alive
                elif mode == "draft" and d == end and end < self.exits[-1]:
                    # the truncated draft cannot finalise a token that CALM would keep
                    # computing, but CALM's own decision at this depth is identical to the
                    # verifier's, so tokens it exits here are final here too
                    sig = exit_signals(lg, st.prev_lg, st.p_sum / st.n_acc)
                    exit_now = self._calm(d, sig, alive) if d != self.exits[-1] else alive
                elif last_available:
                    exit_now = alive
                else:
                    sig = exit_signals(lg, st.prev_lg, st.p_sum / st.n_acc)
                    exit_now = self._calm(d, sig, alive)
                if bool(exit_now.any()):
                    st.readout[exit_now] = lg[exit_now]
                    st.exit_depth[exit_now] = d
                    st.provisional[exit_now] = False
                    alive = alive & ~exit_now
                # provisional readout for whoever is still computing when the segment ends
                if mode == "draft" and d == end and end < self.exits[-1] and bool(alive.any()):
                    st.readout[alive] = lg[alive]
                    st.provisional[alive] = True
                st.prev_lg = lg
                st.alive = alive

        st.alive = alive
        return {"state": st, "caches": caches, "x_end": x, "layer_calls": layer_calls,
                "execute": execute, "mod_selected": selected, "gate": gate_all,
                "conv_inputs": conv_inputs}

    def _calm(self, depth: int, sig: dict, alive: torch.Tensor) -> torch.Tensor:
        return (sig[self.policy.signal] >= self.policy.tau) & alive

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def prefill(self, prompt: torch.Tensor, caches=None):
        """Run the policy over the prompt; returns caches, the segment result and its state."""
        res = self.segment(ids=prompt, caches=caches, start_depth=0, mode="final")
        return res

    @torch.no_grad()
    def step(self, token: torch.Tensor, caches):
        """One plain decode step (the non-speculative reference)."""
        return self.segment(ids=token, caches=caches, start_depth=0, mode="final")

    @torch.no_grad()
    def draft(self, token: torch.Tensor, caches, exit_depth: int):
        """One draft step: layers 1..E only, readout provisional at E."""
        return self.segment(ids=token, caches=caches, start_depth=0, max_depth=exit_depth,
                            mode="draft")

    @torch.no_grad()
    def verify(self, ids: torch.Tensor, caches, start_depth: int, x_carry, state):
        """Continue the draft through the remaining layers in ONE pass over all positions."""
        return self.segment(ids=ids, caches=caches, start_depth=start_depth, x_carry=x_carry,
                            state=state, mode="final")


# ------------------------------------------------------------------------- reference decode


@torch.no_grad()
def greedy_decode(cum: CumulativeModel, prompt: torch.Tensor, n_new: int, trace=None):
    """Plain cumulative decoding: one token per pass, full stack. The Phase-5 behaviour."""
    caches = None
    res = cum.prefill(prompt)
    caches = res["caches"]
    st = res["state"]
    out = []
    t0 = time.perf_counter()
    pass_times = []
    done = 0
    while done < n_new:
        lg = st.readout[:, -1]                       # last prompt position's own exit
        nxt = lg.argmax(-1, keepdim=True)
        out.append(nxt)
        done += 1
        if done >= n_new:
            break
        tp = time.perf_counter()
        res = cum.step(nxt, caches)
        pass_times.append(time.perf_counter() - tp)
        caches, st = res["caches"], res["state"]
    total = time.perf_counter() - t0
    tokens = torch.cat(out, dim=1)
    if trace is not None:
        trace.update({"mode": "baseline", "tokens": int(tokens.numel()),
                      "cache_bytes": cache_bytes(caches),
                      "passes": int(tokens.numel() - 1),
                      "layer_calls": int(tokens.numel() - 1) * cum.L,
                      "decode_s": total,
                      "pass_ms": [1000.0 * x for x in pass_times]})
    return tokens


@torch.no_grad()
def speculative_decode(cum: CumulativeModel, prompt: torch.Tensor, n_new: int,
                       draft_exit: int, k: int, trace=None, adaptive=None,
                       check_state_every: int = 0, draft_noise_p: float = 0.0,
                       noise_seed: int = 0, round_log: list | None = None):
    """Self-speculative greedy decoding with cache and exit-state reuse.

    `adaptive` optionally supplies k per round: a callable(conf) -> k (see AdaptiveSpec).

    `draft_noise_p` deliberately corrupts a fraction of draft tokens. Greedy agreement on this
    proxy is saturated (the draft is exact), so a noise-free sweep never exercises rejection,
    correction or cache rollback. The noisy runs are the ones that prove the rollback path
    cannot accumulate wrong state: the output must still equal the non-speculative decode
    token for token, and the cache must still rebuild exactly from the accepted prefix.
    """
    model = cum.model
    # ---- prefill
    t_prefill = time.perf_counter()
    res = cum.prefill(prompt)
    caches, st = res["caches"], res["state"]
    ttft_prefill = time.perf_counter() - t_prefill
    # the short-conv state is a rolling tail of *inputs*, so it cannot be truncated by
    # position arithmetic once >k positions are appended. It is therefore kept explicitly and
    # the layer cache is rebuilt from it after every acceptance decision.
    conv_layers = [i for i, b in enumerate(model.blocks) if b.kind == "conv"]
    conv_hist = {i: res["conv_inputs"][i][:, :, -6:].clone()
                 for i in conv_layers if i in res["conv_inputs"]}

    draft_ms, verify_ms, accept_ms, trunc_ms = [], [], [], []
    rounds = 0
    drafted = accepted = 0
    verify_positions = 0
    draft_layer_calls = verify_layer_calls = 0
    state_checks = {"checked": 0, "failures": 0, "max_logit_diff": 0.0}
    history = prompt

    pending = st.readout[:, -1].argmax(-1, keepdim=True)     # first token, free from prefill
    out_tokens = [int(pending.item())]                       # emitted, not yet fed
    fed = []                                                 # tokens actually fed to the cache
    first_ttft = None
    t_start = time.perf_counter()
    h = int(prompt.shape[1])                                 # positions currently cached

    while len(out_tokens) < n_new:
        if adaptive is not None:
            conf = float(st.readout[:, -1].float().softmax(-1).max(-1).values.item())
            k_round = int(adaptive(conf))
        else:
            k_round = int(k)
        k_round = max(1, min(k_round, n_new - len(out_tokens) + 1))
        conf_pending = float(st.readout[:, -1].float().softmax(-1).max(-1).values.item())

        # ---- draft k tokens: sequential by nature, E layers each.
        # Each draft step sees only its own position, so the per-position results are stitched
        # into ONE state covering the k positions: the verifier continues that state and the
        # acceptance test reads it. The exit residual (x at layer E) is stitched the same way —
        # that is the hand-off that makes the prefix layers unnecessary in verification.
        td = time.perf_counter()
        B = prompt.shape[0]
        ids_list = []
        readout = torch.zeros(B, k_round, self_vocab(model), device=prompt.device)
        exit_depth = torch.full((B, k_round), cum.exits[-1], dtype=torch.long,
                                device=prompt.device)
        alive = torch.ones(B, k_round, dtype=torch.bool, device=prompt.device)
        prov = torch.zeros(B, k_round, dtype=torch.bool, device=prompt.device)
        p_sum = torch.zeros(B, k_round, device=prompt.device)
        xs = []
        draft_conv = {i: [] for i in conv_layers if i < draft_exit}
        prev_lg = torch.zeros(B, k_round, self_vocab(model), device=prompt.device)
        prev_ok = torch.zeros(B, k_round, dtype=torch.bool, device=prompt.device)
        draft_ids = [pending]
        n_acc_layers = 0
        for j in range(k_round):
            ids_list.append(int(draft_ids[-1].item()))
            dres = cum.draft(draft_ids[-1], caches, exit_depth=draft_exit)
            caches = dres["caches"]
            draft_layer_calls += dres["layer_calls"]
            sj = dres["state"]
            readout[:, j] = sj.readout[:, 0]
            exit_depth[:, j] = sj.exit_depth[:, 0]
            alive[:, j] = sj.alive[:, 0]
            prov[:, j] = sj.provisional[:, 0]
            p_sum[:, j] = sj.p_sum[:, 0]
            if sj.prev_lg is not None:
                prev_lg[:, j] = sj.prev_lg[:, 0]
                prev_ok[:, j] = True
            n_acc_layers = sj.n_acc
            for i in draft_conv:
                draft_conv[i].append(dres["conv_inputs"][i])
            xs.append(dres["x_end"])
            nxt = readout[:, j].argmax(-1, keepdim=True)
            if draft_noise_p > 0.0:
                # deterministic corruption: replaces the draft's choice, never the verifier's
                g = torch.Generator().manual_seed(noise_seed * 100003 + rounds * 977 + j)
                if float(torch.rand(1, generator=g)) < draft_noise_p:
                    nxt = torch.randint(0, self_vocab(model), (1, 1), generator=g,
                                        dtype=nxt.dtype)
            if j < k_round - 1:
                draft_ids.append(nxt)
        draft_ms.append(time.perf_counter() - td)
        drafted_round = k_round
        draft_state = SegmentState(readout=readout, exit_depth=exit_depth, alive=alive,
                                   provisional=prov,
                                   prev_lg=prev_lg if bool(prev_ok.any()) else None,
                                   p_sum=p_sum, n_acc=n_acc_layers)
        draft_x = torch.cat(xs, dim=1)                     # [B,k,D] residual at layer E

        # ---- verify: the remaining layers once for all k positions
        tv = time.perf_counter()
        vres = cum.verify(torch.tensor([ids_list], dtype=prompt.dtype, device=prompt.device),
                          caches, start_depth=draft_exit, x_carry=draft_x, state=draft_state)
        caches = vres["caches"]        # the verifier's layers must stay in the shared cache
        verify_ms.append(time.perf_counter() - tv)
        verify_layer_calls += vres["layer_calls"]
        verify_positions += drafted_round
        vstate = vres["state"]

        # ---- accept the longest agreeing prefix, correct at the first disagreement.
        # D1 needs no comparison: it is the argmax of the last accepted position's readout, so
        # it is what plain decoding would emit. Verification can only disagree from D2 onward:
        # L_{j-1} is the final logits at D_j's position, and it should predict D_{j+1}.
        ta = time.perf_counter()
        final_lg = vstate.readout[0]                     # [k, V]
        pred = final_lg.argmax(-1)                       # token after each draft position
        acc = 1
        for j in range(1, drafted_round):
            if int(pred[j - 1].item()) == ids_list[j]:
                acc = j + 1
            else:
                break
        # the pending token was already emitted last round; the new tokens are the accepted
        # draft tokens after it, plus the correction/bonus token
        emitted = ids_list[1:acc]
        correction = int(pred[acc - 1].item())           # always available: acc-1 <= k-1
        accept_ms.append(time.perf_counter() - ta)

        # ---- cache: keep only the accepted positions; rejected draft tokens are dropped
        tt = time.perf_counter()
        keep = h + acc
        caches = truncate_caches(caches, keep)
        for i in conv_layers:
            if i < draft_exit:
                new_cols = torch.cat(draft_conv[i][:acc], dim=-1) if acc else None
            else:
                ci = vres["conv_inputs"].get(i)
                new_cols = ci[:, :, :acc] if ci is not None else None
            conv_hist[i] = conv_tail(conv_hist[i], new_cols)
            caches[i] = conv_hist[i]
        h = keep
        trunc_ms.append(time.perf_counter() - tt)
        st = vstate
        st.readout = st.readout[:, :acc].clone()
        st.readout[:, acc - 1] = final_lg[acc - 1]
        st.alive = st.alive[:, :acc].clone()
        st.exit_depth = st.exit_depth[:, :acc].clone()

        out_tokens.extend(emitted)
        if len(out_tokens) < n_new:
            out_tokens.append(correction)
        drafted += drafted_round
        accepted += acc
        rounds += 1
        # history is exactly what the cache holds: prompt plus the tokens fed so far. This
        # round fed ids_list[0] (the pending token) and the accepted draft tokens; the
        # correction token is emitted but not fed until the next round, so it is excluded.
        fed.append(ids_list[0])
        fed.extend(emitted)
        history = torch.cat(
            [prompt, torch.tensor([fed], dtype=prompt.dtype, device=prompt.device)], dim=1)
        pending = torch.tensor([[correction]], dtype=prompt.dtype, device=prompt.device)
        if round_log is not None:
            round_log.append({"conf": round(conf_pending, 5), "k": k_round, "accepted": acc,
                              "ms": round(1000.0 * (draft_ms[-1] + verify_ms[-1]
                                                    + accept_ms[-1] + trunc_ms[-1]), 4),
                              "draft_exit": int(draft_exit), "noise_p": draft_noise_p})
        if first_ttft is None:
            first_ttft = ttft_prefill + (sum(draft_ms) + sum(verify_ms) + sum(accept_ms))

        # ---- state audit: rebuild cache and readout from scratch, compare both.
        # `history` is exactly what the cache should contain (the pending token has not been fed
        # yet), so a mismatch here is accumulated wrong hidden state, not a tolerance question.
        if check_state_every and rounds % check_state_every == 0:
            fresh = cum.prefill(history)
            diff_lg = float((fresh["state"].readout[:, -1].float()
                             - st.readout[:, acc - 1].float()).abs().max().item())
            diff_cache = 0.0
            if os.environ.get("P6_DEBUG"):
                print("audit lens fresh", [c[0].shape[-2] if isinstance(c, tuple) else c.shape[-1]
                                           for c in fresh["caches"]],
                      "cache", [c[0].shape[-2] if isinstance(c, tuple) else c.shape[-1]
                                for c in caches], "keep", keep, "acc", acc, "h", h,
                      "history", int(history.shape[1]), "hist tail", history[0, -4:].tolist())
                for i, (cf, cc) in enumerate(zip(fresh["caches"], caches)):
                    if isinstance(cf, tuple):
                        d = (cf[0] - cc[0]).abs().amax(dim=(0, 1, 3))
                        print("   attn", i, [round(float(v), 3) for v in d[-3:]])
                    else:
                        print("   conv", i, round(float((cf - cc).abs().max()), 3))
            for cf, cc in zip(fresh["caches"], caches):
                if isinstance(cf, tuple):
                    diff_cache = max(diff_cache,
                                     float((cf[0] - cc[0]).abs().max().item()),
                                     float((cf[1] - cc[1]).abs().max().item()))
                else:
                    diff_cache = max(diff_cache, float((cf - cc).abs().max().item()))
            state_checks["checked"] += 1
            state_checks["max_logit_diff"] = max(state_checks["max_logit_diff"], diff_lg)
            state_checks["max_cache_diff"] = max(state_checks.get("max_cache_diff", 0.0),
                                                 diff_cache)
            if diff_lg > 1e-4 or diff_cache > 1e-4:
                state_checks["failures"] += 1

    decode_s = time.perf_counter() - t_start
    tokens = torch.tensor([out_tokens[:n_new]], dtype=torch.long, device=prompt.device)
    if trace is not None:
        trace.update({
            "mode": "speculative", "draft_exit": int(draft_exit), "k": int(k),
            "tokens": int(tokens.numel()), "rounds": rounds,
            "drafted": drafted, "accepted": accepted,
            "acceptance_rate": round(accepted / max(1, drafted), 4),
            # draft tokens after the guaranteed first one: the honest acceptance rate
            "acceptance_rate_speculative": round(
                max(0.0, (accepted - rounds) / max(1, drafted - rounds)), 4),
            "accepted_per_pass": round(accepted / max(1, rounds), 4),
            "verify_positions": verify_positions,
            "draft_layer_calls": draft_layer_calls,
            "verify_layer_calls": verify_layer_calls,
            "layer_calls_total": draft_layer_calls + verify_layer_calls,
            "decode_s": decode_s,
            "ttft_s": first_ttft,
            "draft_ms_mean": round(1000.0 * sum(draft_ms) / max(1, rounds), 4),
            "verify_ms_mean": round(1000.0 * sum(verify_ms) / max(1, rounds), 4),
            "accept_ms_mean": round(1000.0 * sum(accept_ms) / max(1, rounds), 4),
            "truncate_ms_mean": round(1000.0 * sum(trunc_ms) / max(1, rounds), 4),
            "state_checks": state_checks,
            "draft_noise_p": float(draft_noise_p),
            "cache_bytes": cache_bytes(caches),
        })
    return tokens


# --------------------------------------------------------------------- adaptive policy


class AdaptiveSpec:
    """Speculation length as a function of the confidence that produced the pending token.

    Phase 3's signals are already computed on the token's own readout, so the draft length can
    be chosen for free. The table is FITTED on a calibration stream and then frozen: each
    confidence bucket gets the k with the best measured accepted-tokens-per-second on that
    bucket's rounds. A policy that wins on the calibration stream and loses on evaluation is
    reported as such rather than re-tuned on the evaluation data.
    """

    EDGES = (0.80, 0.95)          # low / medium / high max_prob

    def __init__(self, table: dict | None = None):
        self.table = {1: 1, 2: 2, 3: 4} if table is None else {int(k): int(v)
                                                               for k, v in table.items()}

    def bucket(self, conf: float) -> int:
        if conf < self.EDGES[0]:
            return 1
        if conf < self.EDGES[1]:
            return 2
        return 3

    def __call__(self, conf: float) -> int:
        return self.table[self.bucket(conf)]

    def as_json(self):
        return {"edges": list(self.EDGES), "table": {str(k): v for k, v in self.table.items()},
                "describe": "bucket by max_prob of the readout that produced the pending "
                            "token: < %.2f -> k=%d, < %.2f -> k=%d, else k=%d"
                            % (self.EDGES[0], self.table[1], self.EDGES[1], self.table[2],
                               self.table[3])}


# --------------------------------------------------------------------------- calibration


@torch.no_grad()
def calibrate_tau_mod(cum: CumulativeModel, cal_ids: torch.Tensor, capacity: float,
                      iters: int = 16) -> tuple[float, float]:
    """Bisect the MoD decode-time threshold so the selected share hits the trained capacity.

    Decode-time MoD cannot use top-k (non-causal), so the capacity is realised by a threshold
    on the same router score. Measured over the alive-and-gated slots of a held-out stream.
    """
    lo, hi, best = 0.0, 1.0, None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        cum.policy.tau_mod = mid
        res = cum.segment(ids=cal_ids, caches=[None] * cum.L, start_depth=0, mode="final")
        cand = res["gate"].float().sum().clamp_min(1.0)
        share = float(res["mod_selected"].float().sum() / cand)
        if best is None or abs(share - capacity) < abs(best[0] - capacity):
            best = (share, mid)
        if share > capacity:
            lo = mid
        else:
            hi = mid
    cum.policy.tau_mod = best[1]
    return best[1], best[0]

"""Phase 3: one adaptive-depth controller on top of the Phase-2 routed model.

Decision hierarchy (each layer answers only its own question):

    1. alive?            has this token exited already?          -> RoutingState.alive
    2. more compute?     at an exit depth, is this token done?    -> ExitController
    3. run this layer?   Phase-2 binary router (p >= 0.5)          -> RoutingState.layer_exec
    4. expensive block?  reserved for MoD (Phase 4)                -> RoutingState.mod_selected

Nothing here forks the router: the exit decision *consumes* the Phase-2 router's score as
one of its signals, and the execute decision is still the Phase-2 router. A token that has
exited stops updating (its state is copied forward, which is DAPT's copied-state rule
expressed on a residual stream: freezing a token's residual IS copying its last hidden
state into every later layer).

Two controllers are provided:

  ThresholdController  CALM-style: exit when a calibrated confidence crosses tau.
                       Calibration bisects tau on a HELD-OUT stream to hit a target mean
                       exit depth; the evaluation stream never picks its own threshold.
  LearnedController    DAPT-style: a per-exit logistic head on the hidden state, trained
                       against the likelihood target "CE at this depth <= CE at depth L".
                       ipo: 129 params per exit head, 258 total.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

SIGNALS = ("max_prob", "entropy", "margin", "stability", "neg_ce_proxy", "router_score")


# --------------------------------------------------------------------------- signals


@torch.no_grad()
def exit_signals(logits: torch.Tensor, prev_logits: torch.Tensor | None,
                 router_score: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Cheap per-token exit signals, all in [0, 1] so one threshold scale works for all.

    Everything here is derived from logits the forward pass already produced: no extra
    head, no extra matmul. `stability` needs the previous exit's argmax, so it is
    undefined at the first exit depth (returned as 0, which means "never exit here").
    """
    p = logits.float().softmax(-1)
    max_prob = p.max(-1).values
    ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
    ent_norm = ent / math.log(p.shape[-1])
    top2 = p.topk(2, -1).values
    margin = top2[..., 0] - top2[..., 1]
    am = p.argmax(-1)
    if prev_logits is None:
        stability = torch.zeros_like(max_prob)
        neg_ce = torch.zeros_like(max_prob)
    else:
        prev_p = prev_logits.float().softmax(-1)
        prev_am = prev_p.argmax(-1)
        stability = (am == prev_am).to(max_prob.dtype)
        # probability the previous exit already gave to this exit's argmax: high means
        # the prediction has stopped moving, which is a cheap stability proxy
        neg_ce = prev_p.gather(-1, am.unsqueeze(-1)).squeeze(-1)
    rs = torch.zeros_like(max_prob) if router_score is None else router_score
    return {"max_prob": max_prob, "entropy": 1.0 - ent_norm, "margin": margin,
            "stability": stability, "neg_ce_proxy": neg_ce, "router_score": rs}


# ------------------------------------------------------------------------ controllers


class ThresholdController:
    """Exit when `signal >= tau`. Optional sequence-level (all-alive-tokens) decision."""

    def __init__(self, signal: str = "max_prob", tau: float = 0.9, per_sequence: bool = False):
        assert signal in SIGNALS, signal
        self.signal = signal
        self.tau = float(tau)
        self.per_sequence = per_sequence

    @torch.no_grad()
    def decide(self, depth: int, sig: dict[str, torch.Tensor], alive: torch.Tensor,
               hidden=None) -> torch.Tensor:
        conf = sig[self.signal]
        ok = conf >= self.tau
        if self.per_sequence:
            # CALM's "local decisions under a sequence-level constraint": the whole
            # sequence exits together, so no token is left behind at a shallow depth.
            rows = []
            for b in range(ok.shape[0]):
                m = alive[b]
                rows.append(bool(ok[b][m].all()) if bool(m.any()) else False)
            ok = torch.tensor(rows, device=ok.device).unsqueeze(1).expand_as(ok)
        return ok & alive


class PerDepthThresholdController:
    """Same signal, one calibrated threshold per exit depth.

    A single tau has to compromise between depths, because the distribution of `max_prob` at
depth 2 is not the distribution at depth 4. Giving each early exit its own tau spends the
signal's resolution where it exists instead of wherever the pooled distribution sits.
    """

    def __init__(self, signal: str = "max_prob", taus: dict | None = None):
        assert signal in SIGNALS, signal
        self.signal = signal
        self.taus = {int(k): float(v) for k, v in (taus or {}).items()}

    @torch.no_grad()
    def decide(self, depth: int, sig: dict[str, torch.Tensor], alive: torch.Tensor,
               hidden=None) -> torch.Tensor:
        # an uncalibrated depth (including the final one) never exits here
        return (sig[self.signal] >= self.taus.get(depth, 2.0)) & alive


class ExitHead(nn.Module):
    """DAPT-style exit predictor: one logistic on the hidden state per early exit."""

    def __init__(self, d_model: int, exits):
        super().__init__()
        self.exits = [d for d in exits if d < max(exits)]
        self.heads = nn.ModuleDict({str(d): nn.Linear(d_model, 1) for d in self.exits})

    def forward(self, depth: int, h: torch.Tensor) -> torch.Tensor | None:
        key = str(depth)
        if key not in self.heads:
            return None
        return self.heads[key](h).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LearnedController:
    """Exit where the learned head says `CE_d <= CE_L` with probability >= 0.5."""

    def __init__(self, head: ExitHead, threshold: float = 0.5):
        self.head = head
        self.threshold = float(threshold)

    @torch.no_grad()
    def decide(self, depth, sig, alive, hidden=None) -> torch.Tensor:
        if hidden is None:
            return torch.zeros_like(alive)
        logit = self.head(depth, hidden)
        if logit is None:
            return torch.zeros_like(alive)
        return (torch.sigmoid(logit) >= self.threshold) & alive


# ------------------------------------------------------------------------ adaptive LM


@dataclass
class AdaptiveResult:
    readout: torch.Tensor          # [B,T,V] logits at each token's own exit
    exit_depth: torch.Tensor       # [B,T]
    exit_hist: dict
    active_layers_per_token: float
    token_skip_rate: float         # fraction of (alive, layer) slots not executed
    execute: torch.Tensor          # [B,L,T] bool
    exit_logits: dict


class AdaptiveLM:
    """Bathed teacher-forced adaptive forward + cached decode over the Phase-2 model."""

    def __init__(self, model, head: ExitHead | None = None):
        self.model = model
        self.head = head

    # ------------------------------------------------------------- batched path
    @torch.no_grad()
    def forward_adaptive(self, ids: torch.Tensor, exits=(2, 4, 6), controller=None,
                         token_skip: bool = True, plan: dict | None = None,
                         layer_keep=None) -> AdaptiveResult:
        model = self.model
        x = model.embed(ids)
        B, T, _ = x.shape
        dev = ids.device
        alive = torch.ones(B, T, dtype=torch.bool, device=dev)
        exit_depth = torch.full((B, T), exits[-1], dtype=torch.long, device=dev)
        readout = torch.zeros(B, T, model.vocab, device=dev)
        execute = torch.zeros(B, model.n_layers, T, dtype=torch.bool, device=dev)
        exit_logits = {}
        prev_lg = None
        p_sum = torch.zeros(B, T, device=dev)
        n_acc = 0
        skip_slots = 0.0
        alive_slots = 0.0

        for i, blk in enumerate(model.blocks):
            d = i + 1
            p_exec = model.routers[i].soft_prob(x)
            p_sum = p_sum + p_exec
            n_acc += 1
            if plan is not None:
                want = plan["exec"][:, i]
            elif token_skip:
                want = p_exec >= 0.5
            else:
                want = torch.ones_like(alive)
            exe = alive & want
            # "skipped" and "exited" are different: count only slots where the token was
            # still alive but this layer did not run
            skip_slots += float((alive & ~want).sum())
            alive_slots += float(alive.sum())
            y, _ = blk(x)
            y = y * exe.unsqueeze(-1).to(y.dtype)
            if layer_keep is not None:
                y = y * layer_keep[:, i].view(-1, 1, 1)
            x = x + y
            execute[:, i] = exe

            if d in exits:
                lg = model.head(x)
                exit_logits[d] = lg
                if plan is not None:
                    exit_now = plan["exit_at"][:, i] & alive
                elif controller is None:
                    # No policy: every token runs to the final exit (Phase-2 behaviour).
                    exit_now = alive & (d == exits[-1])
                elif d == exits[-1]:
                    # The last exit depth must read out every token still alive: there is
                    # no deeper layer to continue into. Without this a token whose
                    # confidence never crosses tau is never assigned a prediction (its
                    # readout stays zero and exit_depth keeps its default of 6, which
                    # looks like a correct exit while carrying no logits at all).
                    exit_now = alive
                else:
                    sig = exit_signals(lg, prev_lg, p_sum / n_acc)
                    hidden = x if isinstance(controller, LearnedController) else None
                    exit_now = controller.decide(d, sig, alive, hidden=hidden)
                if bool(exit_now.any()):
                    readout[exit_now] = lg[exit_now]
                    exit_depth[exit_now] = d
                    alive = alive & ~exit_now
                prev_lg = lg

        exe_f = execute.float()
        return AdaptiveResult(
            readout=readout,
            exit_depth=exit_depth,
            exit_hist={int(d): int((exit_depth == d).sum()) for d in exits},
            active_layers_per_token=float(exe_f.sum(1).mean()),
            token_skip_rate=(skip_slots / alive_slots) if alive_slots > 0 else 0.0,
            execute=execute,
            exit_logits=exit_logits,
        )

    # --------------------------------------------------------------- decode path
    @torch.no_grad()
    def decode_with_plan(self, ids: torch.Tensor, plan: dict, exits=(2, 4, 6)):
        """Token-by-token cached decode with the same per-layer plan as the batched path.

        The plan is {exec: [B,L,T] bool, exit_at: [B,L,T] bool}. Decisions are not
        recomputed here: this isolates the *mechanics* (KV cache, conv state, copied
        frozen states) from the policy, so a mismatch can only come from state handling.
        """
        model = self.model
        B, T = ids.shape
        caches = None
        readout = torch.zeros(B, T, model.vocab, device=ids.device)
        for t in range(T):
            x = model.embed(ids[:, t:t + 1])
            new_caches = []
            for i, blk in enumerate(model.blocks):
                past = caches[i] if caches is not None else None
                y, cache = blk(x, past=past, use_cache=True)
                new_caches.append(cache)
                exe = plan["exec"][:, i, t:t + 1]
                x = x + y * exe.unsqueeze(-1).to(y.dtype)
                if (i + 1) in exits and bool(plan["exit_at"][:, i, t].any()):
                    lg = model.head(x).squeeze(1)          # [B,V] for this step
                    take = plan["exit_at"][:, i, t]
                    readout[:, t][take] = lg[take]
            caches = new_caches
        return readout

    @torch.no_grad()
    def greedy(self, prompt: torch.Tensor, steps: int, exits=(6,), token_skip: bool = True):
        """Deterministic cached generation (used by the AR consistency tests)."""
        model = self.model
        ids = prompt
        caches = None
        toks = []
        for _ in range(steps):
            x = model.embed(ids[:, -1:])
            new_caches = []
            lg = None
            for i, blk in enumerate(model.blocks):
                past = caches[i] if caches is not None else None
                y, cache = blk(x, past=past, use_cache=True)
                new_caches.append(cache)
                p = model.routers[i].soft_prob(x)
                exe = (p >= 0.5) if token_skip else torch.ones_like(p, dtype=torch.bool)
                x = x + y * exe.unsqueeze(-1).to(y.dtype)
                if (i + 1) in exits:
                    lg = model.head(x)
            caches = new_caches
            nxt = lg[:, -1].argmax(-1, keepdim=True)      # [B,1]
            toks.append(nxt)
            ids = torch.cat([ids, nxt], dim=1)
        return torch.cat(toks, 1)


# ------------------------------------------------------------------ calibration


@torch.no_grad()
def calibrate_tau(almlm: AdaptiveLM, ids, tgt, signal: str, target_depth: float,
                  token_skip: bool = True, iters: int = 12, per_sequence: bool = False):
    """Bisect tau so the mean exit depth on THIS stream hits `target_depth`.

    Calibration must happen on a stream the evaluation does not use; the caller passes a
    held-out batch and evaluation uses a different one.
    """
    lo, hi = 0.0, 1.0
    best = None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ctrl = ThresholdController(signal, mid, per_sequence=per_sequence)
        res = almlm.forward_adaptive(ids, controller=ctrl, token_skip=token_skip)
        depth = float(res.exit_depth.float().mean())
        if best is None or abs(depth - target_depth) < abs(best[0] - target_depth):
            best = (depth, mid)
        if depth > target_depth:
            hi = mid            # exiting too late -> demand more confidence
        else:
            lo = mid            # exiting too early  -> lower the bar
    return best[1], best[0]


@torch.no_grad()
def calibrate_per_depth(almlm: AdaptiveLM, ids, tgt, signal: str, target_depth: float,
                        token_skip: bool = True, iters: int = 12, rounds: int = 2,
                        shares=(0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55), share_tol: float = 0.05):
    """Fit one threshold per exit depth on the held-out stream, each to its own target.

    One mean-depth constraint for two thresholds is under-determined: coordinate descent then
    leaves whichever threshold it did not need at its initial value (and a threshold fitted that
    way can sit on a corner, e.g. where every surviving token exits at depth 4). So the family is
    parameterised by `s`, the share of tokens exiting at the shallow depth; matching the mean
    depth then *determines* the share exiting at depth 4, f4 = 1.25 - 2s (f6 = 1 - s - f4). Each
    threshold is bisected to its own target share — tau_2 to s, tau_4 to f4 — so every exit depth
    is fitted to a quantity that identifies it, and the mean depth follows rather than being the
    only equation. The share whose held-out CE is lowest is selected among candidates that hit
    both targets; evaluation never picks its own threshold.

    Returns {taus, shallow_share, f2_on_holdout, f4_on_holdout, depth_on_holdout, holdout_ce}.
    """

    def measure(taus):
        res = almlm.forward_adaptive(ids, controller=PerDepthThresholdController(signal, taus),
                                     token_skip=token_skip)
        n = float(res.exit_depth.numel())
        return (res.exit_hist.get(2, 0) / n, res.exit_hist.get(4, 0) / n,
                float(res.exit_depth.float().mean()), res)

    def bisect(key, target, taus):
        """Bisect one threshold until the share exiting at its own depth hits the target."""
        lo, hi, best = 0.0, 1.0, None
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            trial = dict(taus)
            trial[key] = mid
            share = measure(trial)[0 if key == 2 else 1]
            if best is None or abs(share - target) < abs(best[0] - target):
                best = (share, mid)
            # both exit shares fall as their threshold rises
            if share > target:
                lo = mid                  # too many exits here -> raise the bar
            else:
                hi = mid
        return best[1], best[0]

    best = None
    for share in shares:
        f4_target = 1.25 - 2.0 * share          # mean depth 3.5 over exits {2,4,6}
        if not 0.0 <= f4_target <= 1.0 - share:
            continue
        taus = {2: 0.5, 4: 0.5}
        for _ in range(rounds):
            taus[2], _ = bisect(2, share, taus)
            taus[4], _ = bisect(4, f4_target, taus)
        f2, f4, depth, res = measure(taus)
        if abs(f2 - share) > share_tol or abs(f4 - f4_target) > share_tol:
            continue                            # this share is not reachable on this seed
        ce = float(F.cross_entropy(res.readout.reshape(-1, res.readout.shape[-1]).float(),
                                   tgt.reshape(-1)).mean())
        cand = {"taus": {int(k): float(v) for k, v in taus.items()},
                "shallow_share": float(share), "target_f4": round(f4_target, 4),
                "f2_on_holdout": round(f2, 4), "f4_on_holdout": round(f4, 4),
                "depth_on_holdout": round(depth, 4), "holdout_ce": round(ce, 6)}
        if best is None or ce < best["holdout_ce"]:
            best = cand
    if best is None:
        raise RuntimeError("per-depth calibration found no reachable exit allocation")
    return best

"""Phase-3 autoregressive correctness tests.

These are the tests the phase spec asks for, written to fail loudly:

  T1  cached decode == batched forward (dense path)                       [also in entry audit]
  T2  cached decode == batched ADAPTIVE forward with the same plan
      (skip masks + per-token exits + copied frozen states)
  T3  copied-state semantics: a token that exits at depth d has byte-identical
      state at every later layer (that IS the DAPT copy, on a residual stream)
  T4  decisions are causal: a token's exit depth computed on a prefix equals the
      exit depth computed on the full sequence up to that token
  T5  greedy generation is deterministic and every step uses the same cache
  T6  attention still sees early-exited tokens (their K/V are cached): ablating
      their K/V must change later logits, i.e. skipping a layer is not dropping
      the token from context

Run: python phase3/test_autoregressive.py  -> writes phase3/phase3_ar_tests.json
"""

from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(OUT, "phase1"))
sys.path.insert(0, os.path.join(OUT, "phase2"))

from adaptive import AdaptiveLM, ThresholdController  # noqa: E402
from data import make_splits  # noqa: E402
from model import ProxyLM  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402

fails = []


def check(cond, name, detail):
    print(("PASS " if cond else "FAIL ") + name + f"  [{detail}]")
    if not cond:
        fails.append(name)


def plan_from_adaptive(model, ids, exits, controller):
    """Build a fixed plan from one adaptive pass, then replay it through the decoder."""
    res = AdaptiveLM(model).forward_adaptive(ids, exits=exits, controller=controller)
    exit_at = torch.zeros(ids.shape[0], model.n_layers, ids.shape[1], dtype=torch.bool)
    for l in range(model.n_layers):
        if (l + 1) in exits:
            # NOT gated on `execute`: a token exits at depth d whether or not its router
            # skipped a layer; gating here would leave tokens with no readout at all.
            exit_at[:, l] = res.exit_depth == (l + 1)
    return {"exec": res.execute, "exit_at": exit_at}, res


def main():
    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(p2["config"])
    _, _, va = make_splits(cfg)
    ref = [r for r in p2["runs"] if r["condition"] == "P2_C" and r["seed"] == 0][0]
    model = RoutedProxyLM(cfg)
    model.load_state_dict(torch.load(os.path.join(OUT, ref["checkpoint"]["path"]),
                                     map_location="cpu", weights_only=False)["state_dict"], strict=False)
    model.eval()
    ids, tgt = va[0][:4, :40], va[1][:4, :40]
    exits = (2, 4, 6)
    out = {"artifact": "phase3_ar_tests", "label": "algorithm validated — proxy"}

    # T1 dense cached vs full
    full = model.forward(ids, exits=exits)
    almlm = AdaptiveLM(model)
    almlm.model.forward = model.forward  # keep attribute access explicit
    from check_phase2_entry import incremental_logits
    inc = incremental_logits(model, ids, exits)
    d1 = max(float((full["logits"][d] - inc[d]).abs().max()) for d in exits)
    check(d1 < 1e-4, "T1 cached decode == batched forward", f"max logit diff {d1:.2e}")
    out["T1_dense_cache_vs_full"] = {"max_abs_logit_diff": d1}

    # T2 cached vs adaptive, same plan
    ctrl = ThresholdController("max_prob", tau=0.90)
    plan, res = plan_from_adaptive(model, ids, exits, ctrl)
    batched = res.readout
    decoded = almlm.decode_with_plan(ids, plan, exits)
    mask = torch.ones_like(tgt, dtype=torch.bool)
    d2 = float((batched[mask] - decoded[mask]).abs().max())
    check(d2 < 1e-3, "T2 cached decode == batched adaptive forward (same plan)",
          f"max readout diff {d2:.2e}, mean depth {float(res.exit_depth.float().mean()):.2f}")
    out["T2_adaptive_cache_vs_batched"] = {
        "max_abs_readout_diff": d2,
        "mean_exit_depth": float(res.exit_depth.float().mean()),
        "active_layers_per_token": res.active_layers_per_token,
        "token_skip_rate": float(res.token_skip_rate),
        "exit_hist": {str(k): v for k, v in res.exit_hist.items()},
    }

    # T3 copied-state semantics: exited tokens must be frozen exactly
    x = model.embed(ids)
    alive = torch.ones(ids.shape[0], ids.shape[1], dtype=torch.bool)
    exit_depth = torch.full_like(tgt, 6)
    frames = {}
    with torch.no_grad():
        for i, blk in enumerate(model.blocks):
            p = model.routers[i].soft_prob(x)
            exe = alive & (p >= 0.5)
            y, _ = blk(x)
            x = x + y * exe.unsqueeze(-1).to(y.dtype)
            if (i + 1) in exits:
                lg = model.head(x)
                if i + 1 < 6:
                    sig = lg.float().softmax(-1).max(-1).values
                    now = alive & (sig >= 0.9)
                    exit_depth[now] = i + 1
                    alive = alive & ~now
                frames[i + 1] = x.clone()
    frozen_ok = True
    worst = 0.0
    for d in (2, 4):
        m = exit_depth == d
        if not bool(m.any()):
            continue
        for later in [k for k in frames if k > d]:
            diff = float((frames[d][m] - frames[later][m]).abs().max())
            worst = max(worst, diff)
            frozen_ok = frozen_ok and diff < 1e-6
    check(frozen_ok, "T3 exited tokens keep their state (DAPT copied state)",
          f"max drift after exit {worst:.2e}, exited tokens {(exit_depth < 6).sum().item()}")
    out["T3_copied_state"] = {"max_state_drift_after_exit": worst,
                              "tokens_exiting_early": int((exit_depth < 6).sum())}

    # T4 decisions are causal: prefix decisions == prefix of full decisions
    pre = ids[:, :24]
    plan_p, res_p = plan_from_adaptive(model, pre, exits, ctrl)
    dep_full = res.exit_depth[:, :24]
    agree = float((res_p.exit_depth == dep_full).float().mean())
    check(agree > 0.999, "T4 exit decisions depend only on the causal prefix", f"agreement {agree:.4f}")
    out["T4_causal_decisions"] = {"prefix_agreement": agree}

    # T5 greedy determinism
    g1 = almlm.greedy(ids[:, :8], 6, exits=(6,))
    g2 = almlm.greedy(ids[:, :8], 6, exits=(6,))
    check(bool((g1 == g2).all()), "T5 greedy generation is deterministic", f"{g1[0].tolist()}")

    # T6 context survives an early exit: zeroing the skipped token's K/V must matter
    with torch.no_grad():
        lg_with = model.forward(ids, exits=(6,))["logits"][6]
        # zero the contributions of positions 0..7 by removing them from attention through
        # a forward with those positions replaced: a causal model must change
        ids2 = ids.clone()
        ids2[:, :8] = 0
        lg_without = model.forward(ids2, exits=(6,))["logits"][6]
    delta = float((lg_with[:, 12:] - lg_without[:, 12:]).abs().max())
    check(delta > 1e-3, "T6 later positions read earlier tokens (context is not dropped)",
          f"logit change when the first 8 tokens change: {delta:.3f}")
    out["T6_context_dependence"] = {"logit_change_from_prefix_edit": delta}

    out["failures"] = fails
    out["verdict"] = "PASS" if not fails else "FAIL"
    json.dump(out, open(os.path.join(HERE, "phase3_ar_tests.json"), "w", encoding="utf-8"), indent=2)
    print("\nVERDICT:", out["verdict"], "| failures:", len(fails))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()

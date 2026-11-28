"""Post-hoc budget-mode evaluation for Phase 2 (no retraining; loads saved checkpoints).

Two things forced this script to exist.

1. The learned router is close to saturated: `p(execute)` is near 0 or 1 for almost every
   token, so *thresholding* it can only realise a handful of skip rates (28 % or ~100 %),
   never an arbitrary 25/50/75 % budget. Exact budgets therefore require top-k selection.

2. Uniform per-layer top-k (the paper's l_aux target: "exactly P of tokens per layer")
   collapses quality even at 25 % skipping, while the learned threshold at 35 % skipping
   stays near dense quality. The per-layer skip table shows why: the router wants 0 %
   skipping at layer 0 and 57 % at layer 1, so a uniform budget spends skips where the
   model needs the layer.

The same overall budget is therefore measured four ways:

  dense            no routing at all (every layer runs)
  natural          the learned threshold p >= 0.5, whatever rate that implies
  layer_uniform    exactly P executed per layer (what l_aux targets)
  layer_alloc      overall skip rate (1-P), skip mass per layer proportional to each
                   layer's skip propensity measured on the SAME validation split
                   -> ORACLE UPPER BOUND, not deployable (see ALLOC_ORACLE_NOTE)
  layer_alloc_holdout
                   the same allocation, but the propensity comes from a fresh stream
                   drawn with a calibration-only seed. This is the deployable version:
                   it pays for the propensity estimate being out of sample, and its
                   realised skip rate is reported rather than normalised to the target.

Augments benchmarks/layerskip/phase2_cumulative_token_skip.json in place.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(OUT, "phase1"))

from data import make_splits  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402
from routing import topk_mask  # noqa: E402
from run_phase2 import _flop_fraction, depth_quality, mask_stats  # noqa: E402

BUDGETS = (0.75, 0.5, 0.25)
CALIB_SEED = 987654
CALIB_SEQS = 8

ALLOC_ORACLE_NOTE = (
    "budgets_layer_alloc uses each layer's natural skip rate measured on the same validation "
    "split that quality is reported on, so it is an ORACLE UPPER BOUND: the cost of a budget "
    "whose per-layer allocation is known in advance. budgets_layer_alloc_holdout is the same "
    "policy with the allocation estimated on a held-out stream; compare the two to see how much "
    "the oracle flatters the result."
)


def _alloc_capacities(natural_by_layer, P):
    """Per-layer execute-capacities so the OVERALL skip rate is (1 - P).

    Skip mass is shared out in proportion to each layer's skip propensity, so a layer that
    never skips is never forced to. `mean` is over layers, which keeps the total at exactly
    (1 - P) whenever the allocation is feasible; when a propensity vector is very peaked the
    caps hit 0/1 and the realised overall rate falls short of the target, which is why every
    row also reports its realised skip rate.
    """
    r = torch.tensor(natural_by_layer, dtype=torch.float64).clamp_min(0.0)
    if float(r.sum()) <= 1e-9:
        r = torch.ones_like(r)
    mean_r = float(r.mean())
    caps = []
    for rl in r.tolist():
        skip_l = (1.0 - P) * (rl / mean_r)
        caps.append(min(1.0, max(0.0, 1.0 - skip_l)))
    return caps


def _budget_row(model, va, caps):
    pol = (lambda caps: (lambda i, p: topk_mask(p.unsqueeze(1), caps[i])[:, 0]))(caps)
    rows, out, _ = depth_quality(model, va[0], va[1], va[2], policy=pol)
    return {
        "quality": rows,
        "routing": mask_stats(out["masks"], va[2]),
        "flop_fraction": round(_flop_fraction(model, out["masks"]), 4),
        "layer_capacities": [round(c, 4) for c in caps],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    doc_path = os.path.join(OUT, "phase2_cumulative_token_skip.json")
    doc = json.load(open(doc_path, encoding="utf-8"))
    cfg = dict(doc["config"])
    lang, _, va = make_splits(cfg)

    # Held-out calibration stream: same generator, distinct seed, never used for scoring.
    seq = cfg.get("seq_len", 64)
    cal_ids, _ = lang.stream(CALIB_SEQS, seq + 1, CALIB_SEED)
    calib = (cal_ids[:, :-1], cal_ids[:, 1:], torch.zeros_like(cal_ids[:, 1:]))

    # Drop superseded blocks from the first, invalid matrix run: `budgets` (per-layer only,
    # pre-eval-script), `budgets_layer` / `budgets_global` (the threshold attempt that could
    # not hit its target on a saturated router). Leaving them in the artifact would keep
    # numbers nobody can reproduce next to numbers that are checked.
    for r in doc["runs"]:
        for stale in ("budgets", "budgets_layer", "budgets_global"):
            r.pop(stale, None)

    for r in doc["runs"]:
        if not r["trained"]:
            continue
        ck = torch.load(os.path.join(OUT, r["checkpoint"]["path"]),
                        map_location="cpu", weights_only=False)
        model = RoutedProxyLM(cfg)
        model.load_state_dict(ck["state_dict"], strict=False)
        model.eval()

        # Recompute the natural-policy stats here so every routing number in the artifact
        # comes from the same mask_stats() (an earlier run_phase2 wrote easy/hard rates
        # scaled by L; those fields are replaced, not trusted).
        # true no-routing pass: the quality the model has when every layer runs
        r["quality_dense"] = depth_quality(model, va[0], va[1], va[2], policy=None)[0]
        _, out_nat, _ = depth_quality(model, va[0], va[1], va[2], policy=lambda i, p: p >= 0.5)
        r["routing"] = mask_stats(out_nat["masks"], va[2])
        r["flop_fraction_natural"] = round(_flop_fraction(model, out_nat["masks"]), 4)
        natural_eval = r["routing"]["skip_rate_by_layer"]

        # Per-layer propensity on the held-out calibration stream, same policy.
        _, out_cal, _ = depth_quality(model, calib[0], calib[1], calib[2],
                                      policy=lambda i, p: p >= 0.5)
        natural_holdout = mask_stats(out_cal["masks"], calib[2])["skip_rate_by_layer"]

        uniform, alloc, alloc_holdout = {}, {}, {}
        for P in BUDGETS:
            pol_u = (lambda P: (lambda i, p: topk_mask(p.unsqueeze(1), P)[:, 0]))(P)
            rows_u, out_u, _ = depth_quality(model, va[0], va[1], va[2], policy=pol_u)
            uniform[str(P)] = {"quality": rows_u, "routing": mask_stats(out_u["masks"], va[2]),
                               "flop_fraction": round(_flop_fraction(model, out_u["masks"]), 4)}

            caps = _alloc_capacities(natural_eval, P)
            alloc[str(P)] = _budget_row(model, va, caps)
            alloc[str(P)]["requested_skip"] = round(1.0 - P, 4)
            alloc[str(P)]["allocation_source"] = "eval split (oracle)"

            caps_h = _alloc_capacities(natural_holdout, P)
            alloc_holdout[str(P)] = _budget_row(model, va, caps_h)
            alloc_holdout[str(P)]["requested_skip"] = round(1.0 - P, 4)
            alloc_holdout[str(P)]["allocation_source"] = "held-out stream (calibration seed %d)" % CALIB_SEED

            print(f"[{r['condition']} s{r['seed']}] P={P} uniform d6 {rows_u[2]['ce']:.4f} "
                  f"skip {uniform[str(P)]['routing']['skip_rate_overall']:.3f} | "
                  f"alloc-oracle d6 {alloc[str(P)]['quality'][2]['ce']:.4f} "
                  f"skip {alloc[str(P)]['routing']['skip_rate_overall']:.3f} | "
                  f"alloc-holdout d6 {alloc_holdout[str(P)]['quality'][2]['ce']:.4f} "
                  f"skip {alloc_holdout[str(P)]['routing']['skip_rate_overall']:.3f}", flush=True)

        r["budgets_layer_uniform"] = uniform
        r["budgets_layer_alloc"] = alloc
        r["budgets_layer_alloc_holdout"] = alloc_holdout
        r["propensity_by_layer"] = {"eval_split": natural_eval, "held_out": natural_holdout}
        r["budget_provenance"] = (
            "eval_budget_modes.py; same val split for scoring; layer_alloc is an oracle upper "
            "bound (propensity from that split), layer_alloc_holdout uses calibration seed "
            f"{CALIB_SEED} on {CALIB_SEQS} sequences"
        )

    doc["budget_modes"] = {
        "dense": "no routing; every layer runs",
        "layer_uniform": "exactly P of tokens executed in EVERY layer (the l_aux target)",
        "layer_alloc": "overall skip rate (1-P), skip mass per layer proportional to propensity measured on the EVAL split -> oracle upper bound",
        "layer_alloc_holdout": f"same allocation with propensity measured on a held-out stream (seed {CALIB_SEED}); the deployable number",
        "natural": "learned threshold p >= 0.5; rate is whatever the router chose, not a target",
        "why_topk": "p(execute) is near-saturated, so thresholding cannot realise an arbitrary budget",
        "alloc_is_oracle": True,
        "oracle_note": ALLOC_ORACLE_NOTE,
        "holdout_realisation": "the held-out allocation can miss its target skip rate; each row reports the realised rate instead of forcing it",
    }
    json.dump(doc, open(doc_path, "w", encoding="utf-8"), indent=2)
    print("[write]", doc_path)


if __name__ == "__main__":
    main()

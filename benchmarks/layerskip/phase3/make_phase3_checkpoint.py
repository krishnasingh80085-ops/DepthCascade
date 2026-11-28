"""Save and verify the Phase-3 cumulative checkpoint (LayerSkip + LTS + adaptive depth).

Copies the mixed-training checkpoint per seed, adds an explicit lineage block, reloads it,
and checks it reproduces BOTH numbers the artifact reports for that seed: the dense
depth-6 CE and the matched adaptive configuration's CE. A checkpoint that does not
reproduce its own numbers is not a checkpoint.
"""

from __future__ import annotations

import hashlib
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

from adaptive import (AdaptiveLM, ExitHead, PerDepthThresholdController,  # noqa: E402
                      ThresholdController)
from data import make_splits  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402

CONDITION = "P3_MIXED"
TOL = 1e-4


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    doc = json.load(open(os.path.join(OUT, "phase3_adaptive_depth.json"), encoding="utf-8"))
    cfg = dict(doc["config"])
    _, _, va = make_splits(cfg)
    ids, tgt, _ = va
    records = []

    for r in doc["runs"]:
        if r["condition"] != CONDITION:
            continue
        src = os.path.join(OUT, r["checkpoint"])
        ck = torch.load(src, map_location="cpu", weights_only=False)
        model = RoutedProxyLM(cfg)
        model.load_state_dict(ck["state_dict"], strict=False)
        model.eval()
        head = ExitHead(cfg["d_model"], tuple(cfg["exits"]))
        head.load_state_dict(ck["head_state_dict"])
        head.eval()
        almlm = AdaptiveLM(model, head)

        # (a) dense depth-6 CE
        with torch.no_grad():
            ref = almlm.forward_adaptive(ids, exits=(6,), controller=None, token_skip=False)
            ce_dense = float(F.cross_entropy(ref.readout.reshape(-1, ref.readout.shape[-1]).float(),
                                             tgt.reshape(-1)).mean())
        # (b) matched adaptive configuration
        tau = r["matched_config"]["tau"]
        with torch.no_grad():
            a = almlm.forward_adaptive(ids, exits=(2, 4, 6), controller=ThresholdController("max_prob", tau),
                                       token_skip=True)
            ce_adapt = float(F.cross_entropy(a.readout.reshape(-1, a.readout.shape[-1]).float(),
                                             tgt.reshape(-1)).mean())
        reported_adapt = [c for c in r["configs"] if c["config"] == "B_maxprob@3.5"][0]["ce"]
        # (c) the per-depth thresholds the artifact records must reproduce their own CE, so a
        # fitted threshold is a checkable object rather than a number in a report
        e_row = [c for c in r["configs"] if c["config"] == "E_perdepth@3.5"][0]
        e_taus = {int(k): float(v) for k, v in e_row["taus"].items()}
        with torch.no_grad():
            e = almlm.forward_adaptive(ids, exits=(2, 4, 6),
                                       controller=PerDepthThresholdController("max_prob", e_taus),
                                       token_skip=True)
            ce_perdepth = float(F.cross_entropy(e.readout.reshape(-1, e.readout.shape[-1]).float(),
                                                tgt.reshape(-1)).mean())
        d1, d2 = abs(ce_dense - r["reference_dense_d6_ce"]), abs(ce_adapt - reported_adapt)
        d3 = abs(ce_perdepth - e_row["ce"])
        if d1 > TOL or d2 > TOL or d3 > TOL:
            raise SystemExit(f"seed {r['seed']}: reload mismatch dense {ce_dense} vs {r['reference_dense_d6_ce']}, "
                             f"adaptive {ce_adapt} vs {reported_adapt}, "
                             f"per-depth {ce_perdepth} vs {e_row['ce']}")

        dst = os.path.join(HERE, "checkpoints", f"phase3_cumulative_seed{r['seed']}.pt")
        torch.save({
            "state_dict": model.state_dict(),
            "head_state_dict": head.state_dict(),
            "config": cfg,
            "seed": r["seed"],
            "cumulative_condition": CONDITION,
            "inherits": {
                "phase2_checkpoint": ck.get("parent"),
                "layerskip": {"p_max": cfg["p_max"], "exits": cfg["exits"]},
                "learning_to_skip": {"routers": "routers.*", "capacity_target": 0.5, "aux_weight": 10.0},
                "adaptive_depth": {"exit_head_params": head.param_count(),
                                   "mixed_training": True,
                                   "exit_targets": "CE_d <= CE_L (likelihood-based)"},
            },
            "measured": {"dense_d6_ce": ce_dense, "matched_adaptive_ce": ce_adapt,
                         "matched_tau": tau},
            "label": "algorithm validated — proxy",
        }, dst)

        records.append({
            "path": os.path.relpath(dst, OUT).replace("\\", "/"),
            "sha256": sha256(dst), "seed": r["seed"],
            "mib": round(os.path.getsize(dst) / 1048576, 4),
            "params_total": sum(p.numel() for p in model.parameters()) + head.param_count(),
            "params_router": sum(p.numel() for n, p in model.state_dict().items() if n.startswith("routers.")),
            "params_exit_head": head.param_count(),
            "reload_reproduces_dense_ce": True, "dense_d6_ce": round(ce_dense, 6),
            "reload_reproduces_adaptive_ce": True, "matched_adaptive_ce": round(ce_adapt, 6),
            "reload_reproduces_perdepth_ce": True, "perdepth_ce": round(ce_perdepth, 6),
            "perdepth_taus": {str(k): v for k, v in e_taus.items()},
            "max_abs_diff": max(d1, d2, d3),
        })
        print(f"[ok] seed {r['seed']} dense {ce_dense:.6f} adaptive {ce_adapt:.6f} "
              f"(diffs {d1:g}/{d2:g}) head params {head.param_count()}")

    if not records:
        raise SystemExit("no P3_MIXED run found")

    out = {
        "artifact": "phase3_cumulative_checkpoint",
        "label": "algorithm validated — proxy",
        "contains": ["LayerSkip (Phase 1 exits + dropout)",
                     "Learning-to-Skip (Phase-2 routers)",
                     "Adaptive depth (ExitHead) + CALM-style confidence control (threshold, no extra weights)",
                     "DAPT-style mixed training (per-token exit depths)"],
        "nothing_discarded": True,
        "condition": CONDITION,
        "checkpoints": records,
        "reload_rule": "dense depth-6 CE and the matched adaptive CE must both reproduce to 1e-4",
    }
    json.dump(out, open(os.path.join(HERE, "phase3_cumulative_checkpoint.json"), "w", encoding="utf-8"), indent=2)
    print("[write] phase3/phase3_cumulative_checkpoint.json")


if __name__ == "__main__":
    main()

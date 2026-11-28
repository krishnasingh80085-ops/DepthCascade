"""Save and verify the Phase-2 cumulative checkpoint (LayerSkip + Learning-to-Skip).

Picks the cumulative condition per seed (P2_C: LayerSkip dropout kept active AND token
routing trained), copies it to phase2/checkpoints/phase2_cumulative_seed{k}.pt with an
explicit lineage block, reloads it, and checks that the reloaded model reproduces the
reported natural-policy depth-6 CE. Writes phase2/phase2_cumulative_checkpoint.json.

A checkpoint that does not reproduce its own number is not a checkpoint.
"""

from __future__ import annotations

import hashlib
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
from run_phase2 import depth_quality  # noqa: E402

CUMULATIVE_CONDITION = "P2_C"   # LayerSkip + Learning-to-Skip (A + B, nothing dropped)
TOL_CE = 1e-6


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    doc = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(doc["config"])
    _, _, va = make_splits(cfg)

    p1 = json.load(open(os.path.join(OUT, "phase1", "phase1_cumulative_checkpoint.json"), encoding="utf-8"))
    records = []
    for r in doc["runs"]:
        if r["condition"] != CUMULATIVE_CONDITION:
            continue
        src = os.path.join(OUT, r["checkpoint"]["path"])
        ck = torch.load(src, map_location="cpu", weights_only=False)
        model = RoutedProxyLM(cfg)
        model.load_state_dict(ck["state_dict"], strict=False)
        model.eval()

        rows, _, _ = depth_quality(model, va[0], va[1], va[2], policy=lambda i, p: p >= 0.5)
        reported = r["quality"][-1]["ce"]         # depth 6, natural policy, from the run
        got = rows[-1]["ce"]
        diff = abs(got - reported)
        if diff > TOL_CE:
            raise SystemExit(f"reload does not reproduce the run: reported {reported} got {got}")

        n_router = sum(p.numel() for n, p in model.state_dict().items() if n.startswith("routers."))
        dst = os.path.join(HERE, "checkpoints", f"phase2_cumulative_seed{r['seed']}.pt")
        torch.save({
            "state_dict": model.state_dict(),
            "config": cfg,
            "seed": r["seed"],
            "cumulative_condition": CUMULATIVE_CONDITION,
            "condition_label": r["label"],
            "inherits": {
                "phase1_checkpoint": ck.get("parent"),
                "phase1_manifest_id": p1["geometry"]["note"] if isinstance(p1.get("geometry"), dict) else None,
                "layerskip": {"p_max": cfg["p_max"], "exits": cfg["exits"],
                              "anchor_exit_exits": ck.get("cond", {}).get("exits")},
                "learning_to_skip": {"capacity_target": r["P_target"], "aux_weight": r["lam"],
                                     "router": "per-layer binary W_G in R^{d x 2}, ST-Gumbel-Softmax",
                                     "routers": "routers.*"},
            },
            "measured": {
                "dense_d6_ce": r["quality"][-1]["ce"],
                "natural_skip_rate": r["routing"]["skip_rate_overall"] if r["routing"] else None,
                "active_layers_per_token": r["routing"]["active_layers_per_token"] if r["routing"] else None,
            },
            "label": "algorithm validated — proxy",
        }, dst)
        records.append({
            "path": os.path.relpath(dst, OUT).replace("\\", "/"),
            "sha256": sha256(dst),
            "mib": round(os.path.getsize(dst) / 1048576, 4),
            "seed": r["seed"],
            "params_total": sum(p.numel() for p in model.parameters()),
            "params_router": n_router,
            "reload_reproduces_reported_ce": True,
            "reported_d6_ce": reported,
            "reloaded_d6_ce": got,
            "max_abs_diff": diff,
        })
        print(f"[ok] seed {r['seed']} d6 CE {got:.6f} == reported {reported:.6f} (diff {diff:g}); "
              f"router params {n_router}")

    if not records:
        raise SystemExit("no cumulative run found")

    out = {
        "artifact": "phase2_cumulative_checkpoint",
        "label": "algorithm validated — proxy",
        "contains": ["LayerSkip (trained exits + LayerSkip dropout from PHASE1_LAYERSKIP_FOUNDATION)",
                     "Learning-to-Skip (per-layer binary routers W_G, straight-through Gumbel training)"],
        "nothing_discarded": True,
        "condition": CUMULATIVE_CONDITION,
        "checkpoints": records,
        "reload_rule": "a checkpoint must reproduce the CE it reports; checked on the same validation split",
    }
    path = os.path.join(HERE, "phase2_cumulative_checkpoint.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2)
    print("[write]", path)


if __name__ == "__main__":
    main()

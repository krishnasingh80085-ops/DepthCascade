"""Save and verify the Phase-4 cumulative checkpoint (LayerSkip + LTS + adaptive depth + MoD).

Takes the P4_SHARED fine-tune per seed, reloads it through the same loader the evaluation
uses, and checks it reproduces BOTH numbers the artifact reports for that seed: the dense
depth-6 CE and the capacity-0.75 cumulative row. A checkpoint that does not reproduce its own
numbers is not a checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"), os.path.join(OUT, "phase3")):
    sys.path.insert(0, p)

from adaptive import ThresholdController  # noqa: E402
from data import make_splits  # noqa: E402
from mod import ModLM  # noqa: E402
from run_phase4 import PRIMARY_CAPACITY, load_phase4, run_row  # noqa: E402

CONDITION = "P4_SHARED"
TOL = 1e-4


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    torch.set_num_threads(4)
    doc = json.load(open(os.path.join(HERE, "phase4_cumulative_mod.json"), encoding="utf-8"))
    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(p2["config"])
    _, _, va = make_splits(cfg)
    ids, tgt, hard = va
    c75 = "full_c{:02d}".format(int(round(PRIMARY_CAPACITY * 100)))
    records = []

    for r in doc["runs"]:
        if r["condition"] != CONDITION:
            continue
        seed = r["seed"]
        src = os.path.join(OUT, r["checkpoint"])
        model, head, mod_routers, ck = load_phase4(src, cfg)
        lm = ModLM(model, head=head, mod_routers=mod_routers)
        tau = doc["per_seed_detail"][f"{CONDITION}_s{seed}"]["cumulative_tau"]["tau"]

        dense, _ = run_row(lm, ids, tgt, hard, exits=(6,), token_skip=False, capacity=None)
        mod, _ = run_row(lm, ids, tgt, hard, capacity=PRIMARY_CAPACITY,
                         controller=ThresholdController("max_prob", tau), token_skip=True,
                         router=ck["cond"].get("router", "shared"))
        d1 = abs(dense["ce"] - r["rows"]["dense_d6"]["ce"])
        d2 = abs(mod["ce"] - r["rows"][c75]["ce"])
        d3 = abs(mod["flop_fraction"] - r["rows"][c75]["flop_fraction"])
        if d1 > TOL or d2 > TOL or d3 > TOL:
            raise SystemExit(f"seed {seed}: reload mismatch dense {dense['ce']} vs "
                             f"{r['rows']['dense_d6']['ce']}, mod {mod['ce']} vs "
                             f"{r['rows'][c75]['ce']}, flop {mod['flop_fraction']} vs "
                             f"{r['rows'][c75]['flop_fraction']}")

        p3 = os.path.join(OUT, "phase3", "checkpoints", f"phase3_cumulative_seed{seed}.pt")
        dst = os.path.join(HERE, "checkpoints", f"phase4_cumulative_seed{seed}.pt")
        inherits = {
            "phase3_cumulative_checkpoint": os.path.relpath(p3, OUT).replace("\\", "/"),
            "phase3_checkpoint_sha256": sha256(p3) if os.path.exists(p3) else None,
            "phase4_parent_checkpoint": ck.get("parent"),
            "layerskip": {"p_max": cfg["p_max"], "exits": cfg["exits"]},
            "learning_to_skip": {"routers": "routers.*", "capacity_target": 0.5},
            "adaptive_depth": {"exit_head_params": head.param_count(),
                               "signal": "max_prob", "threshold": tau},
            "mixture_of_depths": {
                "router": "shared (Phase-2 LTS score reused; no second projection)",
                "capacity_semantics": "fraction of the LTS-surviving candidate set, per sequence",
                "train_capacity": ck.get("train_capacity"),
                "packed_tokens": "FFN packed to [B,k,D]; depthwise conv stays dense",
                "attn_mode": "dense (FFN packed only; packed attention is an ablation, not the design)",
                "mod_router_params": sum(p.numel() for p in mod_routers.parameters()),
            },
            "fine_tune": {"lr": ck.get("lr"), "steps": [ck.get("steps1"), ck.get("steps2")]},
        }
        torch.save({
            "state_dict": model.state_dict(),
            "head_state_dict": head.state_dict(),
            "mod_router_state_dict": mod_routers.state_dict(),
            "config": cfg,
            "seed": seed,
            "cumulative_condition": CONDITION,
            "train_capacity": ck.get("train_capacity"),
            "execution_mask": "execute[b,l,t] = alive[b,t] AND layer_exec[b,l,t] AND mod_selected[b,l,t]",
            "inherits": inherits,
            "measured": {"dense_d6_ce": dense["ce"], "lts_plus_adaptive_tau": tau,
                         "cumulative_c75_ce": mod["ce"],
                         "cumulative_c75_flop_fraction": mod["flop_fraction"]},
            "label": "algorithm validated — proxy",
        }, dst)

        records.append({
            "path": os.path.relpath(dst, OUT).replace("\\", "/"),
            "sha256": sha256(dst),
            "seed": seed,
            "inherits": inherits,
            "mib": round(os.path.getsize(dst) / 1048576, 4),
            "params_total": sum(p.numel() for p in model.parameters()) + head.param_count()
                            + sum(p.numel() for p in mod_routers.parameters()),
            "params_router": sum(p.numel() for n, p in model.state_dict().items()
                                 if n.startswith("routers.")),
            "params_exit_head": head.param_count(),
            "params_mod_router": sum(p.numel() for p in mod_routers.parameters()),
            "reload_reproduces_dense_ce": True,
            "dense_d6_ce": dense["ce"],
            "reload_reproduces_cumulative_ce": True,
            "cumulative_c75_ce": mod["ce"],
            "cumulative_c75_flop_fraction": mod["flop_fraction"],
            "cumulative_tau": tau,
            "max_abs_diff": round(max(d1, d2, d3), 8),
        })
        print(f"[ok] seed {seed} dense {dense['ce']:.6f} c75 {mod['ce']:.6f} "
              f"flop {mod['flop_fraction']:.4f} (diffs {d1:g}/{d2:g}/{d3:g})")

    if not records:
        raise SystemExit("no P4_SHARED run found")

    json.dump({
        "artifact": "phase4_cumulative_checkpoint",
        "label": "algorithm validated — proxy",
        "contains": ["LayerSkip (Phase-1 exits + dropout)",
                     "Learning-to-Skip (Phase-2 routers)",
                     "Adaptive depth (ExitHead) + confidence threshold (Phase 3)",
                     "Mixture-of-Depths inside the same mask (Phase 4)"],
        "nothing_discarded": True,
        "condition": CONDITION,
        "checkpoints": records,
        "reload_rule": "dense depth-6 CE and the capacity-0.75 cumulative CE must both reproduce to 1e-4",
    }, open(os.path.join(HERE, "phase4_cumulative_checkpoint.json"), "w", encoding="utf-8"), indent=2)
    print("[write] phase4/phase4_cumulative_checkpoint.json")


if __name__ == "__main__":
    main()

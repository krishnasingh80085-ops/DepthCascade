"""Calibration probe: does the proxy learn the rule, or memorise the pool?

Runs E0 for a short budget on two task variants with FRESH sequences each step, and
reports training CE against held-out validation CE. A large gap means memorisation.

    python benchmarks/layerskip/phase1/_probe_task.py
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
torch.set_num_threads(4)

from data import make_splits
from train import train_one, CONDITIONS
from evaluate import depth_metrics

base = dict(vocab=1024, active=64, noise=0.05, offsets=[1, 5], d_model=128, n_layers=6,
            n_heads=4, n_kv_heads=2, ffn=384, seq_len=64, batch=8, lr=3e-3,
            weight_decay=0.01, exits=[2, 4, 6], train_seqs=512, val_seqs=96,
            data_seed=7, steps=700)

out = {}
for kind in ("arbitrary", "sum_perm"):
    cfg = dict(base); cfg["table_kind"] = kind
    lang, tr, va = make_splits(cfg)
    data = {"train": tr, "val": va, "val_batch": (va[0][:8], va[1][:8], va[2][:8]), "on_the_fly_lang": lang}
    r = train_one(f"probe_{kind}", CONDITIONS["E0"], cfg, data, 0, log=lambda *a: None)
    dm = depth_metrics(r["model"], va[0], va[1], va[2], [2, 4, 6])
    out[kind] = {
        "train_ce": r["train"]["final_loss"],
        "val_ce_by_depth": {row["depth"]: row["ce"] for row in dm["per_depth"]},
        "val_top1_by_depth": {row["depth"]: row["top1_pct"] for row in dm["per_depth"]},
        "wall_s": r["train"]["wall_s"],
    }
    print(kind, json.dumps(out[kind]), flush=True)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_probe_task.json"), "w") as f:
    json.dump(out, f, indent=2)

"""Build the lineage parents for additional Phase-3 seeds.

Phase 3 seeds are paired 1:1 with a Phase-2 `P2_C` checkpoint, which is paired with a
Phase-1 `E4` checkpoint. Only seeds 0 and 1 exist in those phases, so adding Phase-3 seeds
2 and 3 with the *same* design means training their parents with the exact recipes that
produced the originals:

  Phase-1 E4  1100 steps, lr 3e-3, LayerSkip dropout + exit loss + suffix 0.15  (phase1/train.py)
  Phase-2 C    450 steps, lr 1e-3, binary routers + capacity loss P=0.5, lam=10  (phase2/train_skip.py)

Nothing existing is overwritten: the Phase-1 and Phase-2 artifacts are not touched, the new
checkpoints are written next to the old ones, and their measured quality is recorded in
`phase3/phase3_seed_extension.json` so the Phase-3 artifact can cite it.

    python extend_seeds.py --seeds 2,3 --threads 4
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
P1 = os.path.join(OUT, "phase1")
P2 = os.path.join(OUT, "phase2")
sys.path[:0] = [HERE, P1, P2]

from data import make_splits  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402
from train import CONDITIONS as P1_CONDITIONS  # noqa: E402
from train import train_one  # noqa: E402
from train_skip import PHASE2_CONDITIONS, train_routed  # noqa: E402

TAG1 = "fix2"
COND1 = "E4"
COND2 = "P2_C"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@torch.no_grad()
def depth_ce(model, ids, tgt, policy):
    out = model.forward_with_policy(ids, exits=(2, 4, 6), policy=policy)
    ce = {}
    for d, lg in out["logits"].items():
        ce[str(d)] = round(float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]),
                                                 tgt.reshape(-1)).mean()), 6)
    return ce, out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="2,3")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    p1doc = json.load(open(os.path.join(P1, f"phase1_{TAG1}_raw.json"), encoding="utf-8"))
    cfg1 = dict(p1doc["config"])
    p2doc = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg2 = dict(p2doc["config"])

    lang, tr, va = make_splits(cfg1)
    data1 = {"train": tr, "val": va, "val_batch": (va[0][:8], va[1][:8], va[2][:8]),
             "on_the_fly_lang": lang}
    data2 = {"train": tr, "val": va, "on_the_fly_lang": lang}

    records = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        t0 = time.time()
        print(f"[phase1] {TAG1}_{COND1} seed {seed}: {cfg1['steps']} steps", flush=True)
        r1 = train_one(f"{TAG1}_{COND1}", P1_CONDITIONS[COND1], cfg1, data1, seed)
        path1 = os.path.join(P1, "checkpoints", f"{TAG1}_{COND1}_seed{seed}.pt")
        torch.save({"state_dict": r1["state_dict"], "config": cfg1,
                    "condition_name": COND1, "condition": P1_CONDITIONS[COND1],
                    "seed": seed, "steps": cfg1["steps"],
                    "label": "algorithm validated — proxy"}, path1)
        m1 = RoutedProxyLM(cfg2)
        m1.load_state_dict(r1["state_dict"], strict=False)
        m1.eval()
        ce1, _ = depth_ce(m1, va[0], va[1], None)

        print(f"[phase2] {COND2} seed {seed}: {cfg2['steps2']} steps", flush=True)
        r2 = train_routed(f"{TAG1}_{COND2}", PHASE2_CONDITIONS[COND2], cfg2, data2, seed,
                          r1["state_dict"])
        model = r2["model"]
        model.eval()
        ce2, out_nat = depth_ce(model, va[0], va[1], lambda i, p: p >= 0.5)
        skip = float((~out_nat["masks"]).float().mean())
        path2 = os.path.join(P2, "checkpoints", f"phase2_{COND2}_seed{seed}.pt")
        torch.save({"state_dict": model.state_dict(), "config": cfg2,
                    "condition": COND2, "cond": PHASE2_CONDITIONS[COND2], "seed": seed,
                    "parent": os.path.relpath(path1, OUT).replace("\\", "/"),
                    "label": "algorithm validated — proxy"}, path2)

        records.append({
            "seed": seed,
            "phase1": {"path": os.path.relpath(path1, OUT).replace("\\", "/"),
                       "sha256": sha256(path1),
                       "steps": cfg1["steps"], "lr": cfg1["lr"],
                       "dense_d6_ce": ce1["6"], "ce_by_depth": ce1,
                       "train": r1["train"]},
            "phase2": {"path": os.path.relpath(path2, OUT).replace("\\", "/"),
                       "sha256": sha256(path2),
                       "steps": cfg2["steps2"], "lr": cfg2["lr2"],
                       "dense_d6_ce": ce2["6"], "ce_by_depth": ce2,
                       "natural_skip_rate": round(skip, 4),
                       "train": r2["train"]},
            "wall_s": round(time.time() - t0, 1),
        })
        print(f"[done] seed {seed} phase1 d6 {ce1['6']:.4f} phase2 d6 {ce2['6']:.4f} "
              f"skip {skip:.3f} ({records[-1]['wall_s']:.0f}s)", flush=True)

    doc = {
        "artifact": "phase3_seed_extension",
        "label": "algorithm validated — proxy",
        "purpose": "lineage parents (Phase-1 E4 -> Phase-2 P2_C) for Phase-3 seeds 2 and 3",
        "why": ("Phase-3 seeds are paired 1:1 with a Phase-2 P2_C checkpoint; adding Phase-3 "
                "seeds 2,3 with the same design requires their own parents, otherwise "
                "'seed' would mean a different thing for different seeds."),
        "recipes": {
            "phase1": {k: cfg1[k] for k in ("steps", "lr", "batch", "seq_len", "p_max")},
            "phase1_condition": COND1,
            "phase2": {k: cfg2[k] for k in ("steps2", "lr2", "batch", "seq_len")},
            "phase2_condition": COND2,
        },
        "existing_artifacts_untouched": True,
        "records": records,
    }
    json.dump(doc, open(os.path.join(HERE, "phase3_seed_extension.json"), "w", encoding="utf-8"),
              indent=2)
    print("[write] phase3/phase3_seed_extension.json", flush=True)


if __name__ == "__main__":
    main()

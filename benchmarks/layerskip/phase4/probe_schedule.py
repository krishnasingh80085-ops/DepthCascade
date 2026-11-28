"""Is the MoD quality gap a cost of the capacity or of the fine-tuning budget?

The main grid trains every condition with the same 350-step fine-tune, which was tuned to
leave the parent intact at capacity 1.0. That is the right control for attributing the gap
to MoD, but it cannot tell apart "the model cannot do the task with 75% of the block
tokens" from "350 steps is not enough to learn the router and the block at once". This
probe trains the same condition for 1200 steps and evaluates the same three rows, so the
two readings can be separated by measurement rather than argued about.

Reads:  checkpoints/phase4_P4_SHARED_nomod_seed0.pt  (capacity 1.0 control)
        checkpoints/phase4_P4_SHARED_seed0.pt        (350-step MoD)
        checkpoints/phase4_P4_SHARED_long1200_seed0.pt (1200-step MoD)
Writes: phase4_schedule_probe.json
"""

from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"), os.path.join(OUT, "phase3")):
    sys.path.insert(0, p)

from adaptive import AdaptiveLM, ThresholdController, calibrate_tau  # noqa: E402
from data import make_splits  # noqa: E402
from mod import ModLM  # noqa: E402
from run_phase4 import (CAL_SEED, EXITS, MATCH_TARGET, PRIMARY_CAPACITY,  # noqa: E402
                        load_phase4, run_row)

ENTRIES = [
    ("P4_NOMOD_s0", "checkpoints/phase4_P4_SHARED_nomod_seed0.pt"),
    ("P4_SHARED_s0_350", "checkpoints/phase4_P4_SHARED_seed0.pt"),
    ("P4_SHARED_s0_1200", "checkpoints/phase4_P4_SHARED_long1200_seed0.pt"),
]


def main():
    torch.set_num_threads(4)
    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(p2["config"])
    lang, _, va = make_splits(cfg)
    val_ids, val_tgt, val_hard = va
    cal_ids, cal_hard = lang.stream(48, cfg["seq_len"], CAL_SEED)
    cal_ids, cal_tgt = cal_ids[:, :-1], cal_ids[:, 1:]

    out = {"label": "algorithm validated — proxy",
           "question": "does a longer fine-tune close the MoD quality gap at capacity 0.75?",
           "rows": {"dense_d6": "no routing, all layers, no MoD",
                    "lts_plus_adaptive": "cumulative Phase-3 mask (LTS + depth), no MoD",
                    "full_c75": "one mask: LTS gate AND depth ceiling AND MoD top-k at 0.75"},
           "entries": {}, "notes": []}
    for name, rel in ENTRIES:
        path = os.path.join(HERE, rel)
        if not os.path.exists(path):
            out["notes"].append(f"missing checkpoint for {name}: {rel}")
            continue
        model, head, routers, ck = load_phase4(path, cfg)
        lm = ModLM(model, head=head, mod_routers=routers)
        # the depth threshold is re-calibrated per checkpoint, exactly as the main harness
        # does, so depth-matched comparisons are matched inside each checkpoint
        tau_c, depth_c = calibrate_tau(AdaptiveLM(model, head), cal_ids, cal_tgt,
                                       "max_prob", MATCH_TARGET, token_skip=True)
        dense, t_ref = run_row(lm, val_ids, val_tgt, val_hard, exits=(6,), capacity=None,
                               token_skip=False, router="shared", attn_mode="dense")
        cum = run_row(lm, val_ids, val_tgt, val_hard, capacity=None,
                      controller=ThresholdController("max_prob", tau_c), token_skip=True,
                      router="shared", attn_mode="dense", ref_argmax=t_ref["am"])[0]
        mod = run_row(lm, val_ids, val_tgt, val_hard, capacity=PRIMARY_CAPACITY,
                      controller=ThresholdController("max_prob", tau_c), token_skip=True,
                      router="shared", attn_mode="dense", ref_argmax=t_ref["am"])[0]
        out["entries"][name] = {
            "checkpoint": rel,
            "steps2": ck.get("steps2"),
            "train_capacity": ck.get("train_capacity"),
            "lr": ck.get("lr"),
            "tau_cumulative": tau_c,
            "calibrated_cumulative_depth": depth_c,
            "match_target_depth": MATCH_TARGET,
            "rows": {"dense_d6": dense, "lts_plus_adaptive": cum, "full_c75": mod},
            "mod_cost_vs_dense_ce": round(mod["ce"] - dense["ce"], 4),
            "mod_cost_vs_cumulative_ce": round(mod["ce"] - cum["ce"], 4),
        }
        print(f"[probe] {name:20s} dense {dense['ce']:.4f} cum {cum['ce']:.4f} "
              f"mod {mod['ce']:.4f} flops {mod['flop_fraction']:.4f} "
              f"sel {mod['mod_selection_rate']:.3f}")

    out.update(reading(out["entries"]))
    json.dump(out, open(os.path.join(HERE, "phase4_schedule_probe.json"), "w", encoding="utf-8"),
              indent=2)
    print("[write] phase4/phase4_schedule_probe.json")
    print("[probe]", out["reading"])


def reading(e):
    """Read the probe on absolute rows, not on the MoD-minus-cumulative difference.

    A longer fine-tune can make the difference look smaller by wrecking the denominator,
    which says nothing good about the numerator. So compare each row against its own
    350-step value and only call the gap schedule-bound if the MoD row itself improved.
    """
    if not ("P4_SHARED_s0_350" in e and "P4_SHARED_s0_1200" in e):
        return {"reading": "incomplete: a checkpoint was missing"}
    a, b = e["P4_SHARED_s0_350"], e["P4_SHARED_s0_1200"]
    d_mod = round(b["rows"]["full_c75"]["ce"] - a["rows"]["full_c75"]["ce"], 4)
    d_cum = round(b["rows"]["lts_plus_adaptive"]["ce"] - a["rows"]["lts_plus_adaptive"]["ce"], 4)
    d_dense = round(b["rows"]["dense_d6"]["ce"] - a["rows"]["dense_d6"]["ce"], 4)
    if d_mod < -0.05:
        verdict = "schedule-bound: a longer fine-tune lowers the MoD row itself"
    elif d_cum > 0.05 or d_dense > 0.05:
        verdict = ("not schedule-bound: a longer fine-tune made every row worse, so the "
                   "350-step MoD cost is not an optimization shortfall; the inherited heads "
                   "drift under a long low-LR fine-tune")
    else:
        verdict = "capacity-bound: a longer fine-tune leaves the MoD cost essentially unchanged"
    return {"delta_mod_ce_1200_vs_350": d_mod,
            "delta_cumulative_ce_1200_vs_350": d_cum,
            "delta_dense_ce_1200_vs_350": d_dense,
            "reading": verdict}


if __name__ == "__main__":
    if "--reading-only" in sys.argv:
        p = os.path.join(HERE, "phase4_schedule_probe.json")
        out = json.load(open(p, encoding="utf-8"))
        out.update(reading(out["entries"]))
        for k in ("gap_closed_by_longer_schedule_nats",):
            out.pop(k, None)
        json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
        print("[write] phase4/phase4_schedule_probe.json")
        print("[probe]", out["reading"])
        print("[deltas]", {k: out[k] for k in out if k.startswith("delta_")})
    else:
        main()

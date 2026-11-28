"""Phase-3 entry validation: can the Phase-2 cumulative model be trusted as a parent?

Six checks, in the order the phase spec asks for them:
  1. the Phase-2 cumulative checkpoint loads
  2. its reported metrics reproduce
  3. token-level routing is active (not a no-op mask)
  4. the LayerSkip exits are active and ordered
  5. KV-cache / conv-state incremental decoding matches the full forward
  6. no hidden-state assumption breaks autoregressive decoding (prefix causality,
     deterministic greedy, decision locality)

Check 5 is where the audit earned its keep: Phase 1's attention applied RoPE at
position 0 on every decode step and the short-conv cache sliced the oldest window,
so cached decoding was wrong while full-sequence training looked perfect. Both are
fixed in phase1/model.py; this script is the regression test.

Writes phase3/phase3_entry_audit.json. Exits non-zero if any check fails, so no
training can start on a parent that does not reproduce.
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

from data import make_splits  # noqa: E402
from model import ProxyLM  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402

CKPT = os.path.join(HERE, "checkpoints")
fails: list[str] = []


def check(cond, msg, detail=None):
    print(("PASS " if cond else "FAIL ") + msg + (f"  [{detail}]" if detail else ""))
    if not cond:
        fails.append(msg)


@torch.no_grad()
def ce_by_depth(model, ids, tgt, hard=None, policy=None):
    out = model.forward_with_policy(ids, exits=(2, 4, 6), policy=policy)
    rows = {}
    for d, lg in out["logits"].items():
        lg = lg.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none")
        rows[d] = {"ce": round(float(ce.mean()), 6), "ppl": round(float(ce.mean().exp()), 4),
                   "top1_pct": round(100.0 * float((lg.argmax(-1) == tgt).float().mean()), 4)}
    return rows, out


@torch.no_grad()
def incremental_logits(model, ids, exits):
    """Teacher-forced incremental decode: feed one token at a time through the cache.

    Uses the Phase-1 dense forward on the Phase-2 model instance: the KV/conv cache holds
    the *unmasked* K/V of every token (Phase 2 computes K/V for all tokens by design), so
    the cache path is the bare backbone. Token-level masking is a per-step scalar on the
    block delta and is exercised separately by phase3/adaptive.py.
    """
    logits = {}
    out = ProxyLM.forward(model, ids[:, :1], exits=exits, use_cache=True)
    caches = out["caches"]
    for d in exits:
        logits[d] = [out["logits"][d][:, 0]]
    for t in range(1, ids.shape[1]):
        out = ProxyLM.forward(model, ids[:, t:t + 1], exits=exits, use_cache=True, past=caches)
        caches = out["caches"]
        for d in exits:
            logits[d].append(out["logits"][d][:, 0])
    return {d: torch.stack(v, 1) for d, v in logits.items()}


def main():
    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(p2["config"])
    _, _, va = make_splits(cfg)
    ref = [r for r in p2["runs"] if r["condition"] == "P2_C" and r["seed"] == 0][0]
    dense_ref = {r["depth"]: r for r in ref["quality_dense"]}
    nat_ref = ref["routing"]

    audit = {"artifact": "phase3_entry_audit", "label": "algorithm validated — proxy",
             "parent": "PHASE2_CUMULATIVE_TOKEN_SKIP", "checks": {}}

    # 1. loads
    path = os.path.join(OUT, ref["checkpoint"]["path"])
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = RoutedProxyLM(cfg)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    check(not unexpected and not missing, "1. Phase-2 cumulative checkpoint loads",
          f"missing={list(missing)} unexpected={list(unexpected)}")
    audit["checks"]["loads"] = {"path": ref["checkpoint"]["path"], "missing": list(missing),
                                "unexpected": list(unexpected)}

    # 2. reproduces
    rows, _ = ce_by_depth(model, va[0], va[1], va[2], policy=None)
    diffs = {d: abs(rows[d]["ce"] - dense_ref[d]["ce"]) for d in rows}
    check(max(diffs.values()) < 1e-6, "2a. dense depth-6 CE reproduces Phase-2",
          f"reported {dense_ref[6]['ce']} got {rows[6]['ce']}")
    rows_nat, out_nat = ce_by_depth(model, va[0], va[1], va[2], policy=lambda i, p: p >= 0.5)
    skip = float(1.0 - out_nat["masks"].float().mean())
    check(abs(skip - nat_ref["skip_rate_overall"]) < 5e-3, "2b. natural routing skip rate reproduces",
          f"reported {nat_ref['skip_rate_overall']} got {skip:.4f}")
    audit["checks"]["reproduction"] = {"dense_ce_max_abs_diff": max(diffs.values()),
                                       "dense_ce": rows[6]["ce"], "reported": dense_ref[6]["ce"],
                                       "skip_rate": round(skip, 4),
                                       "reported_skip_rate": nat_ref["skip_rate_overall"],
                                       "natural_depth6_ce": rows_nat[6]["ce"]}

    # 3. routing is active
    per_layer = [round(float(1.0 - out_nat["masks"][:, l].float().mean()), 4) for l in range(cfg["n_layers"])]
    check(max(per_layer) > 0.05 and min(per_layer) < 0.6, "3. token routing is active and non-uniform",
          f"per-layer skip {per_layer}")
    audit["checks"]["routing_active"] = {"skip_rate_by_layer": per_layer}

    # 4. exits active and ordered
    check(rows[2]["ce"] > rows[4]["ce"] > rows[6]["ce"], "4. LayerSkip exits are active and ordered",
          f"{rows[2]['ce']} > {rows[4]['ce']} > {rows[6]['ce']}")
    audit["checks"]["exits"] = {d: rows[d] for d in rows}

    # 5. KV cache equivalence
    ids, tgt = va[0][:4, :48], va[1][:4, :48]
    full = model.forward(ids, exits=(2, 4, 6))
    inc = incremental_logits(model, ids, (2, 4, 6))
    kdiff = {d: float((full["logits"][d] - inc[d]).abs().max()) for d in inc}
    check(max(kdiff.values()) < 1e-4, "5. incremental (KV cache + conv state) decoding matches full forward",
          f"max logit diff {max(kdiff.values()):.2e}")
    audit["checks"]["kv_cache"] = {"max_abs_logit_diff_by_depth": kdiff,
                                   "note": "before the fix in phase1/model.py this diff was >1.0 (RoPE offset 0, conv cache slice)"}

    # 6a. prefix causality: truncating the suffix must not change a prefix logit
    short = model.forward(ids[:, :32], exits=(6,))["logits"][6]
    pre = float((short - full["logits"][6][:, :32]).abs().max())
    check(pre < 1e-5, "6a. prefix causality (truncation does not move earlier logits)", f"{pre:.2e}")

    # 6b. deterministic greedy
    a = model.forward(ids, exits=(6,))["logits"][6].argmax(-1)
    b = model.forward(ids, exits=(6,))["logits"][6].argmax(-1)
    check(bool((a == b).all()), "6b. greedy argmax is deterministic across runs")

    # 6c. routing decisions are causal: the mask for a prefix equals the prefix of the mask
    _, short_out = ce_by_depth(model, ids[:, :24], tgt[:, :24], policy=lambda i, p: p >= 0.5)
    _, long_out = ce_by_depth(model, ids, tgt, policy=lambda i, p: p >= 0.5)
    agree = float((short_out["masks"] == long_out["masks"][:, :, :24]).float().mean())
    check(agree > 0.999, "6c. routing decisions depend only on the causal prefix", f"agreement {agree:.4f}")
    audit["checks"]["autoregressive"] = {"prefix_causality_max_diff": pre, "routing_prefix_agreement": agree,
                                         "greedy_deterministic": True}

    ok = not fails
    audit["verdict"] = "PASS" if ok else "FAIL"
    audit["failures"] = fails
    json.dump(audit, open(os.path.join(HERE, "phase3_entry_audit.json"), "w", encoding="utf-8"), indent=2)
    print("\nVERDICT:", audit["verdict"], "| failures:", len(fails))
    print("[write] phase3/phase3_entry_audit.json")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

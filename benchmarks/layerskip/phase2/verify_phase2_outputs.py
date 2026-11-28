"""Cross-check the three Phase-2 deliverables against each other and the checkpoints.

Exit code 1 on any mismatch. Checks: artifact parse, CSV/JSON agreement on a sampled row,
checkpoint hashes, report presence of the required sections and of numbers that must equal
the JSON.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
fails: list[str] = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


doc = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
runs = doc["runs"]
trained = [r for r in runs if r["trained"]]

check(len(runs) == 10 and len(trained) == 8, f"runs={len(runs)} trained={len(trained)} (expect 10 / 8)")
check(doc["label"] == "algorithm validated — proxy", "artifact label")
check(all("quality_dense" in r for r in trained), "every trained run has a true no-routing pass")
check(all("budgets_layer_alloc" in r and "budgets_layer_uniform" in r for r in trained), "both budget modes present")

# CSV
rows = list(csv.DictReader(open(os.path.join(OUT, "phase2_cumulative_token_skip.csv"), encoding="utf-8")))
# expected row count is derived from the artifact (3 depths per block), so adding a budget
# mode cannot silently leave the CSV short of a block
expected = 0
for _r in runs:
    expected += 3                                    # dense, every run
    if _r["routing"]:
        expected += 3                                # natural
        for _m in ("budgets_layer_uniform", "budgets_layer_alloc", "budgets_layer_alloc_holdout"):
            expected += 3 * len(_r.get(_m) or {})
check(len(rows) == expected, f"csv rows={len(rows)} (expect {expected})")
sample = [r for r in rows if r["condition"] == "P2_C" and r["seed"] == "0"
          and r["budget_mode"] == "natural_threshold" and r["depth"] == "6"][0]
src = [r for r in trained if r["condition"] == "P2_C" and r["seed"] == 0][0]
j6 = [q for q in src["quality"] if q["depth"] == 6][0]["ce"]
check(abs(float(sample["ce"]) - round(j6, 6)) < 1e-9, f"csv/JSON agree on P2_C s0 natural d6 CE ({sample['ce']} vs {j6})")

# checkpoints
ck = json.load(open(os.path.join(HERE, "phase2_cumulative_checkpoint.json"), encoding="utf-8"))
for c in ck["checkpoints"]:
    p = os.path.join(OUT, c["path"])
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    check(h == c["sha256"], f"sha256 {c['path']}")
    check(c["max_abs_diff"] == 0.0, f"reload reproduction {c['path']} diff={c['max_abs_diff']}")

# manifest
man = json.load(open(os.path.join(OUT, "cumulative_manifest.json"), encoding="utf-8"))
ph = [x for x in man["phases"] if x["phase"] == "PHASE2_CUMULATIVE_TOKEN_SKIP"]
check(len(ph) == 1 and ph[0]["parent"] == "PHASE1_LAYERSKIP_FOUNDATION", "manifest Phase-2 entry + parent")
# The manifest is cumulative, so later phases append after this one. Phase 2 is verified
# as present and in order, not as last (asserting "last" failed as soon as Phase 3 landed).
lin = man["lineage"]
check("PHASE2_CUMULATIVE_TOKEN_SKIP" in lin
      and lin.index("PHASE2_CUMULATIVE_TOKEN_SKIP") < len(lin)
      and ("PHASE3_ADAPTIVE_DEPTH" not in lin
           or lin.index("PHASE2_CUMULATIVE_TOKEN_SKIP") < lin.index("PHASE3_ADAPTIVE_DEPTH")),
      "manifest lineage contains Phase 2, before any later phase")
check(ph[0]["checkpoint"]["params_router"] == 1536, "manifest records 1536 router params")

# report
md = open(os.path.join(OUT, "phase2_cumulative_token_skip.md"), encoding="utf-8").read()
for text in ("Entry audit", "Ablations A / B / C", "quality change", "routing cost",
             "Effective compute reduction", "Routing behaviour", "Known failure modes",
             "Phase 3 inherits", "Reproduction", "What is not measured"):
    check(text.lower() in md.lower(), f"report section: {text}")

def alloc_mean(cond, P, key="ce"):
    vals = []
    for r in trained:
        if r["condition"] == cond:
            b = r["budgets_layer_alloc"][P]
            q = [x for x in b["quality"] if x["depth"] == 6][0]
            vals.append(q[key])
    return sum(vals) / len(vals)

for val in ("%.4f" % alloc_mean("P2_C", "0.5"), "%.4f" % alloc_mean("P2_C", "0.75"),
            "%.4f" % alloc_mean("P2_C", "0.25")):
    check(val in md, f"report quotes allocated-budget d6 CE {val} from the JSON")

def uni_mean(cond, P):
    vals = []
    for r in trained:
        if r["condition"] == cond:
            vals.append([x for x in r["budgets_layer_uniform"][P]["quality"] if x["depth"] == 6][0]["ce"])
    return sum(vals) / len(vals)

for val in ("%.4f" % uni_mean("P2_C", "0.5"), "%.4f" % uni_mean("P2_C", "0.25")):
    check(val in md, f"report quotes uniform-budget d6 CE {val} from the JSON")

# --- oracle disclosure, held-out allocation, cross-reference (added after review)
check(doc["budget_modes"].get("alloc_is_oracle") is True, "json declares alloc_is_oracle")
check("ORACLE" in json.dumps(doc).upper(), "json carries the oracle caveat")
check(all("budgets_layer_alloc_holdout" in r for r in trained), "every trained run has a held-out allocation")
check(all("propensity_by_layer" in r for r in trained), "every trained run records both propensity vectors")
holdout_rows = [r for r in rows if r["budget_mode"] == "layer_alloc_holdout"]
check(len(holdout_rows) == 72, f"csv held-out rows={len(holdout_rows)} (expect 72 = 8 runs x 3 budgets x 3 depths)")
check(ph[0]["budget_enforcement"].get("oracle_caveat") is not None, "manifest carries the oracle caveat")
check(ph[0]["budget_enforcement"].get("P2_C_allocated_holdout") is not None, "manifest carries the held-out column")
check(any("held-out column costs up to" in x for x in ph[0]["limitations"]), "manifest limitation mentions the oracle gap")
check("oracle caveat" in md.lower() and "held-out" in md.lower(), "report carries the oracle caveat")
check("0.0016" not in md, "report does not contain the stale 0.0016 nat figure")
check("§9.7 for why" in md and "§8 for why" not in md, "loss cross-reference points at §9.7, not §8")
check("0.3561 − 0.3547" in md, "report shows the arithmetic behind 0.0014 nats")
_hold = sum([x for x in r["budgets_layer_alloc_holdout"]["0.25"]["quality"] if x["depth"] == 6][0]["ce"]
            for r in trained if r["condition"] == "P2_C") / 2
check("%.4f" % _hold in md, f"report quotes the held-out 75%-skip d6 CE {_hold:.4f}")

print()
print("FAILURES:", len(fails))
sys.exit(1 if fails else 0)

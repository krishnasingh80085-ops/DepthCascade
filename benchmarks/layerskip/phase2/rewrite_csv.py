"""Regenerate the Phase-2 CSV and the JSON aggregate from the finished runs.

The CSV written at training time predates the budget-mode evaluation, and the aggregate
block was averaged before mask_stats() units were fixed. Both are rebuilt here from the
same `runs` list the JSON carries, so JSON, CSV and the report cannot disagree.
"""

from __future__ import annotations

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from run_phase2 import _aggregate  # noqa: E402

COLS = ["condition", "seed", "budget_mode", "budget", "depth", "ce", "ppl", "top1_pct",
        "agreement_with_full_pct", "skip_rate_overall", "active_layers_per_token", "checkpoint"]


def _rows(run):
    ck = (run.get("checkpoint") or {}).get("path", "")
    out = []
    for row in (run.get("quality_dense") or run["quality"]):
        out.append({"budget_mode": "dense_no_routing",
                    "budget": "", **row, "skip_rate_overall":
                    (run["routing"] or {}).get("skip_rate_overall", ""),
                    "active_layers_per_token": (run["routing"] or {}).get("active_layers_per_token", ""),
                    "checkpoint": ck})
    for row in run["quality"]:
        if not run["routing"]:
            continue
        out.append({"budget_mode": "natural_threshold", "budget": "", **row,
                    "skip_rate_overall": run["routing"]["skip_rate_overall"],
                    "active_layers_per_token": run["routing"]["active_layers_per_token"],
                    "checkpoint": ck})
    for mode in ("budgets_layer_uniform", "budgets_layer_alloc",
                 "budgets_layer_alloc_holdout"):
        for P, b in (run.get(mode) or {}).items():
            for row in b["quality"]:
                out.append({"budget_mode": mode.replace("budgets_", ""), "budget": P, **row,
                            "skip_rate_overall": b["routing"]["skip_rate_overall"],
                            "active_layers_per_token": b["routing"]["active_layers_per_token"],
                            "checkpoint": ck})
    return out


def main():
    path = os.path.join(OUT, "phase2_cumulative_token_skip.json")
    doc = json.load(open(path, encoding="utf-8"))
    doc["aggregate"] = _aggregate(doc["runs"])
    doc["csv_columns"] = COLS
    json.dump(doc, open(path, "w", encoding="utf-8"), indent=2)

    csv_path = os.path.join(OUT, "phase2_cumulative_token_skip.csv")
    n = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for run in doc["runs"]:
            for row in _rows(run):
                w.writerow({"condition": run["condition"], "seed": run["seed"], **row})
                n += 1
    print(f"[write] {csv_path} ({n} rows)")


if __name__ == "__main__":
    main()

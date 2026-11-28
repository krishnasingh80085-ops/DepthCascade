"""Measure one stack's resident memory in a FRESH interpreter.

In-process RSS cannot compare stacks fairly: by the time a pruned stack is evaluated the
process has already trained, allocated optimizer state and grown its heap, so the reading says
more about what ran before it than about the model. Here every stack is loaded from its own
checkpoint in a clean process, one forward is run, and the working set is read — the same
sequence for the parent and for every stage, which is what makes the numbers comparable.

Usage: python _rss_probe.py {parent|pruned} <checkpoint path>
Prints one JSON object.
"""

from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"),
           os.path.join(OUT, "phase3"), os.path.join(OUT, "phase4")):
    sys.path.insert(0, _p)

from adaptive import ExitHead  # noqa: E402
from shortgpt import PrunedRoutedLM, rss_mib  # noqa: E402


def main():
    kind, path = sys.argv[1], sys.argv[2]
    torch.set_num_threads(1)
    cfg = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"),
                         encoding="utf-8"))["config"]
    if kind == "pruned":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(ck["config"])
        model = PrunedRoutedLM(cfg, ck["kinds"])
        model.load_state_dict(ck["state_dict"], strict=True)
        head = ExitHead(cfg["d_model"], tuple(ck["exits"]))
        head.load_state_dict(ck["head_state_dict"], strict=True)
    else:
        from run_phase4 import load_phase4
        model, head, _mr, _ck = load_phase4(path, cfg)
    model.eval()
    head.eval()
    after_load = rss_mib()
    ids = torch.randint(0, int(cfg["active"]), (8, int(cfg["seq_len"])))
    with torch.no_grad():
        model(ids, exits=(model.n_layers,))
    print(json.dumps({
        "rss_after_load_mib": after_load,
        "rss_after_forward_mib": rss_mib(),
        "params": int(sum(p.numel() for p in model.parameters()) + head.param_count()),
        "depth": int(model.n_layers),
    }))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Run LFM3_Omni_Full_Stack.ipynb headlessly (no Jupyter / nbformat required).

    python run_full_stack.py                     # every section, every model
    python run_full_stack.py --list-sections
    python run_full_stack.py --sections inventory,retrieval,vision
    python run_full_stack.py --models granite-350m-IQ4_XS --quick
    python run_full_stack.py --no-quantize --keep-going

Executes the notebook's code cells in order in one namespace, so it behaves exactly like
Run All. Results are written by the notebook itself to reports/full_stack_report.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

SECTIONS = ["env", "setup", "models", "inventory", "integrity", "retrieval", "bench", "ppl",
            "serve", "vision", "compression", "proxy", "report"]


def load_code_cells(nb_path: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        cells.append(src)
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the LFM3-Omni full-stack notebook headlessly.")
    ap.add_argument("--notebook", default="LFM3_Omni_Full_Stack.ipynb")
    ap.add_argument("--sections", default="",
                    help="comma-separated subset: " + ",".join(SECTIONS))
    ap.add_argument("--models", default="", help="comma-separated model ids to restrict to")
    ap.add_argument("--port", type=int, default=8117)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--n-predict", type=int, default=160)
    ap.add_argument("--tool-samples", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="smaller generations")
    ap.add_argument("--no-quantize", action="store_true", help="skip the llama-quantize rebuild")
    ap.add_argument("--keep-going", action="store_true", help="continue after a cell raises")
    ap.add_argument("--list-sections", action="store_true")
    args = ap.parse_args()

    if args.list_sections:
        print("\n".join(SECTIONS))
        return 0

    nb_path = Path(args.notebook)
    if not nb_path.exists():
        nb_path = Path(__file__).resolve().parent / args.notebook
    if not nb_path.exists():
        print("notebook not found:", args.notebook, file=sys.stderr)
        return 2

    wanted = [s.strip() for s in args.sections.split(",") if s.strip()]
    unknown = [s for s in wanted if s not in SECTIONS]
    if unknown:
        print("unknown sections: %s\nvalid: %s" % (",".join(unknown), ",".join(SECTIONS)),
              file=sys.stderr)
        return 2

    os.environ["FULL_STACK_ROOT"] = str(Path.cwd())
    os.environ["FULL_STACK_SECTIONS"] = ",".join(wanted)
    os.environ["LLAMA_PORT"] = str(args.port)
    os.environ["CTX"] = str(args.ctx)
    os.environ["N_PREDICT"] = str(args.n_predict)
    os.environ["TOOL_SAMPLES"] = str(args.tool_samples)
    if args.models:
        os.environ["FULL_STACK_MODELS"] = args.models
    if args.quick:
        os.environ["QUICK"] = "1"
        os.environ["N_PREDICT"] = str(min(args.n_predict, 64))
        os.environ["TOOL_SAMPLES"] = str(min(args.tool_samples, 1))
    if args.no_quantize:
        os.environ["QUANTIZE_SKIP"] = "1"

    cells = load_code_cells(nb_path)
    ns = {"__name__": "__main__", "__file__": str(nb_path)}
    print("=" * 78)
    print("notebook : %s (%d code cells)" % (nb_path, len(cells)))
    print("sections : %s" % (",".join(wanted) or "all"))
    print("models   : %s" % (args.models or "all"))
    print("=" * 78, flush=True)

    failures = []
    t_all = time.time()
    for i, src in enumerate(cells):
        head = next((ln.strip() for ln in src.splitlines() if ln.strip()), "")
        print("\n--- cell %d/%d %s" % (i + 1, len(cells), ("| " + head[:60]) if head else ""),
              flush=True)
        t0 = time.time()
        try:
            exec(compile(src, "<notebook cell %d>" % (i + 1), "exec"), ns)
        except Exception:
            failures.append(i + 1)
            print("!! cell %d raised:" % (i + 1), file=sys.stderr)
            traceback.print_exc()
            if not args.keep_going:
                print("\naborting (use --keep-going to continue)", file=sys.stderr)
                return 1
        print("    (%.1fs)" % (time.time() - t0), flush=True)

    report = Path.cwd() / "reports" / "full_stack_report.json"
    print("\n" + "=" * 78)
    print("finished in %.1f min; cells failed: %s" % ((time.time() - t_all) / 60.0,
                                                      failures or "none"))
    if report.exists():
        print("report:", report)
    md = Path.cwd() / "reports" / "full_stack_report.md"
    if md.exists():
        print("summary:", md)
    print("=" * 78)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

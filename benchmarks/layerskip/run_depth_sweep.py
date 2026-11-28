"""Depth sweep driver - genuine early-exit quality and latency curve.

For each exit depth D it:
  1. writes a GGUF containing only blocks 0..D-1 (gguf_truncate.py); D=L reproduces the model
  2. verifies every kept tensor is byte-identical to the source
  3. measures perplexity with llama-perplexity (fixed corpus slice, fixed -c, fixed -ngl)
  4. samples peak VRAM from nvidia-smi while perplexity runs (so timing is unaffected)
  5. measures prefill/decode throughput with llama-bench (clean, no sampling)

Every run uses the same model file lineage, the same quantization (F16), the same -ngl, the
same context and the same corpus. The only variable is transformer depth - the engine really
executes only D blocks, so the latency numbers are true early-exit latency.

Usage:
    python benchmarks/layerskip/run_depth_sweep.py --depths 2,4,8,12,16,20,24
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
from pathlib import Path

BIN = Path("C:/Users/krish/Downloads/omgomg/llama.cpp-cuda")
PPL_RE = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")
BENCH_RE = re.compile(r"^\|\s*lfm3.*?\|\s*(pp\d+|tg\d+)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "models" / "LFM3-Omni-2B-F16.gguf"
CORPUS = ROOT / "benchmarks" / "layerskip" / "eval_slice_40k.txt"
OUTDIR = ROOT / "benchmarks" / "layerskip" / "depth"
CTX = 512
PROMPT_TOKENS = 128
GEN_TOKENS = 32
REPS = 3


def run(cmd, timeout=900):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                       timeout=timeout, errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def build(depth: int, src: Path = None, outdir: Path = None) -> Path:
    src = src or SRC
    outdir = outdir or OUTDIR
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"d{depth}.gguf"
    if out.exists():
        return out
    rc, log = run([Path("python"), ROOT / "benchmarks/layerskip/gguf_truncate.py",
                   "--src", src, "--layers", depth, "--out", out, "--verify"])
    if rc != 0:
        raise RuntimeError(f"truncate failed for D={depth}:\n{log[-2000:]}")
    if "0 mismatches" not in log:
        raise RuntimeError(f"tensor verification failed for D={depth}:\n{log[-2000:]}")
    return out


def peak_vram_sampler(stop_event, box):
    peak = 0
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=5).strip().splitlines()
            peak = max(peak, max(int(x) for x in out))
        except Exception:
            pass
        time.sleep(0.4)
    box["peak"] = peak


def measure_ppl(model: Path):
    box = {}
    stop = threading.Event()
    th = threading.Thread(target=peak_vram_sampler, args=(stop, box), daemon=True)
    th.start()
    t0 = time.perf_counter()
    try:
        rc, log = run([BIN / "llama-perplexity.exe", "-m", model, "-ngl", 99,
                       "-c", CTX, "-f", CORPUS])
    finally:
        stop.set()
        th.join(timeout=6)
    wall = time.perf_counter() - t0
    m = PPL_RE.search(log)
    if not m:
        raise RuntimeError(f"no PPL parsed for {model.name}:\n{log[-1500:]}")
    return {"ppl": float(m.group(1)), "ppl_stderr": float(m.group(2)),
            "ppl_wall_s": round(wall, 2), "peak_vram_mib": box.get("peak")}


def measure_speed(model: Path):
    rc, log = run([BIN / "llama-bench.exe", "-m", model, "-ngl", 99, "-fa", "on",
                   "-p", PROMPT_TOKENS, "-n", GEN_TOKENS, "-r", REPS])
    got = {}
    for line in log.splitlines():
        m = BENCH_RE.match(line.strip())
        if m:
            got[m.group(1)] = {"tok_s": float(m.group(2)), "std": float(m.group(3))}
    pp = got.get(f"pp{PROMPT_TOKENS}")
    tg = got.get(f"tg{GEN_TOKENS}")
    if not pp or not tg:
        raise RuntimeError(f"bench parse failed for {model.name}:\n{log[-1500:]}")
    return {"pp_tok_s": pp["tok_s"], "pp_std": pp["std"],
            "tg_tok_s": tg["tok_s"], "tg_std": tg["std"],
            "ttft_ms": 1000.0 * PROMPT_TOKENS / pp["tok_s"],
            "decode_ms": 1000.0 * GEN_TOKENS / tg["tok_s"],
            "ms_per_token": 1000.0 / tg["tok_s"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="5,8,12,16,20,24")
    ap.add_argument("--total-layers", type=int, default=24)
    ap.add_argument("--src", default=str(SRC), help="source GGUF to truncate")
    ap.add_argument("--outdir", default=str(OUTDIR), help="directory for derived GGUFs")
    ap.add_argument("--quant", default="F16", help="label recorded in the output")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    outdir = Path(a.outdir)
    src = Path(a.src)
    out_path = Path(a.out) if a.out else outdir / "sweep_raw.json"
    outdir.mkdir(parents=True, exist_ok=True)
    depths = [int(x) for x in a.depths.split(",") if x.strip()]
    rows = []
    t_start = time.perf_counter()

    for d in depths:
        print(f"\n=== D={d} ({100.0 * d / a.total_layers:.1f}% depth) ===", flush=True)
        model = build(d, src, outdir)
        size_mib = model.stat().st_size / 2**20
        row = {"exit_depth": d, "depth_fraction": d / a.total_layers,
               "model_mib": round(size_mib, 1), "quantization": a.quant, "ngl": 99,
               "ctx": CTX}
        row.update(measure_ppl(model))
        row.update(measure_speed(model))
        rows.append(row)
        print(f"  ppl={row['ppl']:.4f} vram={row['peak_vram_mib']} MiB "
              f"pp={row['pp_tok_s']:.1f} tg={row['tg_tok_s']:.2f} tok/s", flush=True)

    base = next((r for r in rows if r["exit_depth"] == a.total_layers), None)
    if base is None:
        print("\n[warn] full-depth row absent; deltas will be null", flush=True)
    for r in rows:
        if base:
            r["ppl_delta"] = round(r["ppl"] - base["ppl"], 6)
            r["ppl_change_pct"] = round(100.0 * (r["ppl"] / base["ppl"] - 1.0), 2)
            r["prefill_speedup"] = round(r["pp_tok_s"] / base["pp_tok_s"], 3)
            r["decode_speedup"] = round(r["tg_tok_s"] / base["tg_tok_s"], 3)
            r["layers_removed_pct"] = round(100.0 * (1 - r["exit_depth"] / a.total_layers), 2)
        else:
            r["ppl_delta"] = r["ppl_change_pct"] = None
            r["prefill_speedup"] = r["decode_speedup"] = None
            r["layers_removed_pct"] = round(100.0 * (1 - r["exit_depth"] / a.total_layers), 2)

    meta = {"source_model": str(src), "quantization": a.quant, "corpus": str(CORPUS), "ctx": CTX,
            "prompt_tokens": PROMPT_TOKENS, "gen_tokens": GEN_TOKENS, "reps": REPS,
            "total_layers": a.total_layers, "ngl": 99, "backend": "llama.cpp build 12584",
            "wall_clock_s": round(time.perf_counter() - t_start, 1), "rows": rows}
    out_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path} ({len(rows)} depths, {meta['wall_clock_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

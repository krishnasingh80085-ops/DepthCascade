"""Gate 4 - fixed-depth early-exit quality/compute/latency grid.

Reuses the project's existing evaluation harness verbatim (benchmarks/phase5/run_experiments.py:
start_server, eval_model, post, INSTR, TOOLCASES) so instruction/tool definitions are identical
to every other number in this repository.

Two contamination guards, added after a first run produced impossible numbers (100% agreement at
every depth, 0/10 instruction at full depth):

  1. a distinct port per depth, so a lingering server can never answer a later depth's requests;
  2. a /props check that the server is actually serving the file we asked for;
  3. teardown waits for the port to stop responding before the next depth starts.
"""

from __future__ import annotations

import importlib.util
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BIN = Path("C:/Users/krish/Downloads/omgomg/llama.cpp-cuda")
HARNESS = ROOT / "benchmarks" / "phase5" / "run_experiments.py"
CORPUS = HERE / "eval_slice_40k.txt"
TOTAL_LAYERS = 24
MODEL_DIR = HERE / "depth_q4"


def load_harness():
    spec = importlib.util.spec_from_file_location("phase5_harness", HARNESS)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phase5_harness"] = mod
    spec.loader.exec_module(mod)  # the harness has an __main__ guard; importing runs nothing
    return mod


def sh(cmd, timeout=1800):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                       timeout=timeout, errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def model_for(depth: int) -> Path:
    p = MODEL_DIR / f"d{depth}.gguf"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def ppl_of(model: Path):
    rc, log = sh([BIN / "llama-perplexity.exe", "-m", model, "-ngl", 99, "-c", 512, "-f", CORPUS])
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", log)
    if not m:
        raise RuntimeError(log[-800:])
    return float(m.group(1)), float(m.group(2))


def bench_of(model: Path):
    rc, log = sh([BIN / "llama-bench.exe", "-m", model, "-ngl", 99, "-fa", "on",
                  "-p", 128, "-n", 32, "-r", 5])
    out = {}
    for line in log.splitlines():
        m = re.match(r"^\|\s*lfm3.*?\|\s*(pp128|tg32)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)",
                     line.strip())
        if m:
            out[m.group(1)] = {"tok_s": float(m.group(2)), "std": float(m.group(3))}
    if "pp128" not in out or "tg32" not in out:
        raise RuntimeError(log[-800:])
    return out


def _wait_port(port: int, up: bool, timeout: float = 60.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            if up:
                return True
        except Exception:
            if not up:
                return True
        time.sleep(0.4)
    return False


class Server:
    """Context manager around the harness server with per-instance port + identity check."""

    def __init__(self, H, depth: int, model: Path):
        self.H, self.depth, self.model = H, depth, model
        self.port = 8100 + depth
        self.proc = self.stop = self.peak = None
        self.base = None

    def __enter__(self):
        self.H.PORT = self.port
        if not _wait_port(self.port, up=False, timeout=5):
            raise RuntimeError(f"port {self.port} is still serving before start")
        self.proc, self.base, self.peak, self.stop, ok = self.H.start_server(str(self.model))
        if not ok:
            raise RuntimeError(f"server did not start for depth {self.depth}")
        props = json.loads(urllib.request.urlopen(
            f"http://127.0.0.1:{self.port}/props", timeout=15).read())
        served = str(props.get("model_path", ""))
        if self.model.name not in served:
            raise RuntimeError(f"served model mismatch: {served!r} != {self.model.name}")
        return self

    def __exit__(self, *exc):
        self.stop["v"] = True
        try:
            self.proc.terminate()
            self.proc.wait(timeout=25)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        if not _wait_port(self.port, up=False, timeout=40):
            raise RuntimeError(f"port {self.port} still serving after teardown")
        return False


AGREEMENT_PROMPTS = [
    "Write a haiku about winter.", "Explain what a KV cache is in one sentence.",
    "List three colors.", "What is 17 * 23?", "Define entropy briefly.",
    "Translate 'good morning' into French.", "Name two prime numbers.",
    "Summarize the plot of Hamlet in one line.", "What does CPU stand for?",
    "Give one reason to use quantization.", "Write a one-line Python hello world.",
    "What is the capital of Japan?", "Define a tensor.", "Name a sorting algorithm.",
    "Explain overfitting in one sentence.", "What is 2 to the power 10?",
]


def run_grid(depths):
    H = load_harness()
    rows = []
    for d in depths:
        model = model_for(d)
        print(f"\n=== depth {d}/{TOTAL_LAYERS} ({100*d/TOTAL_LAYERS:.1f}%) ===", flush=True)
        row = {"exit_depth": d, "depth_pct": round(100 * d / TOTAL_LAYERS, 1),
               "layers_executed": d, "layers_skipped": TOTAL_LAYERS - d,
               "pct_layers_skipped": round(100 * (TOTAL_LAYERS - d) / TOTAL_LAYERS, 1),
               "model_mib": round(model.stat().st_size / 2**20, 1)}

        ppl, ppl_se = ppl_of(model)
        row["perplexity"] = ppl
        row["ppl_stderr"] = ppl_se

        with Server(H, d, model) as srv:
            ip, in_n, tn, ta, tc, idet, tdet = H.eval_model()
            row.update({"instr_pass": ip, "instr_n": in_n, "tool_name_pass": tn,
                        "tool_arg_pass": ta, "tool_n": tc,
                        "instr_detail": idet, "tool_detail": tdet})
            texts = []
            for p in AGREEMENT_PROMPTS:
                r = H.post("/completion", {"prompt": p, "n_predict": 32,
                                           "temperature": 0, "ignore_eos": True})
                texts.append(r.get("content", ""))
            row["gen_texts"] = texts
            row["peak_vram_mib"] = srv.peak.get("v")
            row["baseline_vram_mib"] = srv.base

        b = bench_of(model)
        row["pp_tok_s"] = b["pp128"]["tok_s"]
        row["pp_std"] = b["pp128"]["std"]
        row["tg_tok_s"] = b["tg32"]["tok_s"]
        row["tg_std"] = b["tg32"]["std"]
        row["ttft_ms"] = round(1000.0 * 128 / b["pp128"]["tok_s"], 2)
        row["ms_per_token"] = round(1000.0 / b["tg32"]["tok_s"], 2)
        row["total_latency_ms"] = round(row["ttft_ms"] + 64 * row["ms_per_token"], 1)
        row["mean_output_words"] = round(sum(len(t.split()) for t in texts) / len(texts), 2)
        rows.append(row)
        print(f"  ppl={ppl:.4f} instr={ip}/{in_n} toolname={tn}/{tc} toolarg={ta}/{tc} "
              f"tg={row['tg_tok_s']:.1f} vram={row['peak_vram_mib']}", flush=True)
    return rows


def timing_stats(depths, prompts=16, reps=3):
    H = load_harness()
    out = []
    for d in depths:
        with Server(H, d, model_for(d)) as srv:
            H.post("/completion", {"prompt": AGREEMENT_PROMPTS[0], "n_predict": 64,
                                   "temperature": 0, "ignore_eos": True})
            samples = []
            for _ in range(reps):
                for p in AGREEMENT_PROMPTS[:prompts]:
                    t0 = time.perf_counter()
                    H.post("/completion", {"prompt": p, "n_predict": 64,
                                           "temperature": 0, "ignore_eos": True})
                    samples.append((time.perf_counter() - t0) * 1000.0)
        samples.sort()
        n = len(samples)
        p95 = samples[min(n - 1, int(round(0.95 * (n - 1))))]
        out.append({"exit_depth": d, "n_samples": n,
                    "median_ms": round(statistics.median(samples), 1),
                    "p95_ms": round(p95, 1), "min_ms": round(samples[0], 1),
                    "max_ms": round(samples[-1], 1),
                    "mean_ms": round(statistics.fmean(samples), 1)})
        print(f"  timing D={d}: median={out[-1]['median_ms']}ms p95={out[-1]['p95_ms']}ms "
              f"n={n}", flush=True)
    return out


def long_gen(depths, prompts=16, n_predict=256):
    H = load_harness()
    out = []
    for d in depths:
        with Server(H, d, model_for(d)) as srv:
            words = tok = fails = trunc = 0
            t0 = time.perf_counter()
            for p in (AGREEMENT_PROMPTS * 2)[:prompts]:
                try:
                    r = H.post("/completion", {"prompt": p, "n_predict": n_predict,
                                               "temperature": 0, "ignore_eos": True},
                               timeout=900)
                    txt = r.get("content", "")
                    words += len(txt.split())
                    tok += int(r.get("tokens_predicted", 0) or 0)
                    if not txt.strip():
                        fails += 1
                    if txt.count("{") > txt.count("}"):
                        trunc += 1
                except Exception:
                    fails += 1
            wall = time.perf_counter() - t0
        out.append({"exit_depth": d, "prompts": prompts, "n_predict": n_predict,
                    "tokens_generated": tok, "words": words,
                    "mean_words_per_prompt": round(words / prompts, 1),
                    "empty_outputs": fails, "unbalanced_brace_outputs": trunc,
                    "failure_rate_pct": round(100.0 * fails / prompts, 1),
                    "wall_s": round(wall, 1),
                    "tok_per_s": round(tok / wall, 2) if wall else None})
        print(f"  long-gen D={d}: {out[-1]['tok_per_s']} tok/s fails={fails} "
              f"words/prompt={out[-1]['mean_words_per_prompt']}", flush=True)
    return out

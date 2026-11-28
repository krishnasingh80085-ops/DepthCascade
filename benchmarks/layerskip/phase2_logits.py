"""Phase 2 at full scale: exact full-vocabulary metrics by decoding --save-all-logits dumps.

Dump layout (from llama.cpp tools/perplexity/perplexity.cpp):
  header: "_logits_" (8) | n_ctx (int32) | n_vocab (int32) | n_chunk (int32)
          | tokens: n_chunk*n_ctx int32
  body:   per chunk, (n_ctx/2 - 1) rows of nv uint16, nv = 2*((n_vocab+1)/2) + 4
          row = [scale(float32 via 2xu16), min_log_prob(float32 via 2xu16), n_vocab x u16]
          logprob_i = min_log_prob + scale * u16_i
Only the second half of each window is scored, so rows/chunk = n_ctx/2 - 1.

Everything is derived from the exact per-token distribution: CE, top-1, top-5, agreement.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BIN = Path("C:/Users/krish/Downloads/omgomg/llama.cpp-cuda")
ROOT = HERE.parents[1]
DEPTHS = [24, 21, 18, 15, 12, 9, 6]   # full depth FIRST: it is the agreement reference
NCTX = 512
CHARS = 320_000          # ~85k tokens -> ~33.9k scored positions per depth
CORPUS = HERE / "phase2_corpus" / "_ppl_64k.txt"
OUT = HERE / "phase2_logits_metrics.json"
T0 = time.time()


def el():
    return time.time() - T0


def build_corpus():
    src = (ROOT / "models" / "corpus_big.txt").read_text(encoding="utf-8", errors="replace")
    CORPUS.write_text(src[:CHARS], encoding="utf-8")
    return len(src[:CHARS])


def run_depth(d):
    dump = HERE / f"_dump_d{d}.bin"
    if dump.exists():
        dump.unlink()
    model = HERE / "depth_q4" / f"d{d}.gguf"
    p = subprocess.run([str(BIN / "llama-perplexity.exe"), "-m", str(model), "-ngl", "99",
                        "-c", str(NCTX), "-f", str(CORPUS), "--save-all-logits", str(dump)],
                       capture_output=True, text=True, timeout=2400, errors="replace")
    log = (p.stdout or "") + (p.stderr or "")
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", log)
    reported = float(m.group(1)) if m else None
    return dump, reported, p.returncode


def decode(dump):
    size = dump.stat().st_size
    with open(dump, "rb") as f:
        head = f.read(20)
        magic = head[:8]
        assert magic == b"_logits_", magic
        n_ctx, n_vocab, n_chunk = struct.unpack_from("<iii", head, 8)
        tokens = np.frombuffer(f.read(n_chunk * n_ctx * 4), dtype="<i4")
        body_off = 20 + n_chunk * n_ctx * 4
    nv = 2 * ((n_vocab + 1) // 2) + 4
    row_bytes = nv * 2
    rows_per_chunk = n_ctx // 2 - 1
    avail = (size - body_off) // row_bytes
    rows = min(avail, n_chunk * rows_per_chunk)
    first = n_ctx // 2

    mm = np.memmap(dump, dtype=np.uint8, mode="r", offset=body_off, shape=(rows, row_bytes))
    top1 = np.empty(rows, dtype=np.int32)
    t5hit = np.empty(rows, dtype=bool)
    ce = np.empty(rows, dtype=np.float64)
    t1hit = np.empty(rows, dtype=bool)
    clamped = np.empty(rows, dtype=bool)   # truth token at/below the 16-nat floor

    STEP = 256
    for b0 in range(0, rows, STEP):
        b1 = min(b0 + STEP, rows)
        blk = np.asarray(mm[b0:b1])
        u16 = blk.view("<u2").reshape(b1 - b0, nv)
        hdr = u16[:, :4].copy().view("<f4")
        scale = hdr[:, 0]
        minlp = hdr[:, 1]
        vals = u16[:, 4:].astype(np.float32)          # (b, n_vocab) quantised log-probs
        vals *= scale[:, None]
        vals += minlp[:, None]
        top1[b0:b1] = vals.argmax(axis=1)
        k = 5
        part = np.argpartition(-vals, k, axis=1)[:, :k]
        # truth token for row r of chunk c:
        idx = np.arange(b0, b1)
        c = idx // rows_per_chunk
        r_in = idx % rows_per_chunk
        truth = tokens[c * n_ctx + first + r_in + 1].astype(np.int64)
        lp_truth = vals[np.arange(b1 - b0), truth]
        ce[b0:b1] = -lp_truth
        t1hit[b0:b1] = top1[b0:b1] == truth
        t5hit[b0:b1] = (part == truth[:, None]).any(axis=1)
        clamped[b0:b1] = u16[np.arange(b1 - b0), 4 + truth] == 0
        del blk, u16, vals, part
    del mm
    return {"n_ctx": int(n_ctx), "n_vocab": int(n_vocab), "n_chunk": int(n_chunk),
            "rows": int(rows), "top1": top1, "t1hit": t1hit, "t5hit": t5hit, "ce": ce,
            "clamped": clamped}


def main():
    chars = build_corpus()
    out = {"depths": DEPTHS, "corpus_chars": chars, "n_ctx": NCTX,
           "started": time.strftime("%H:%M:%S"), "results": {}}
    ref_top1 = None
    for d in DEPTHS:
        t0 = time.time()
        dump, reported, rc = run_depth(d)
        size_gib = dump.stat().st_size / 2**30
        dec = decode(dump)
        np.save(HERE / f"_top1_d{d}.npy", dec["top1"])
        n = dec["rows"]
        ce_mean = float(dec["ce"].mean())
        row = {"positions": n, "rows_per_chunk": dec["n_ctx"] // 2 - 1,
               "chunks": dec["n_chunk"], "dump_gib": round(size_gib, 2),
               "reported_ppl": reported,
               "ppl_from_dump": round(math.exp(ce_mean), 4),
               "ce_mean": round(ce_mean, 5),
               "top1_acc": round(float(dec["t1hit"].mean()), 4),
               "top5_acc": round(float(dec["t5hit"].mean()), 4),
               "clamp_rate": round(float(dec["clamped"].mean()), 4),
               "wall_s": round(time.time() - t0, 1)}
        if d == 24:
            ref_top1 = dec["top1"].copy()
        if ref_top1 is not None and len(ref_top1) >= n:
            row["agreement_with_full"] = round(float((dec["top1"] == ref_top1[:n]).mean()), 4)
        out["results"][d] = row
        print(f"d{d:<2} n={n} ppl_dump={row['ppl_from_dump']} reported={reported} "
              f"top1={row['top1_acc']} top5={row['top5_acc']} {row['wall_s']}s", flush=True)
        dump.unlink()
        json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    out["elapsed_s"] = round(el(), 1)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print(f"DONE {el():.0f}s", flush=True)


if __name__ == "__main__":
    main()

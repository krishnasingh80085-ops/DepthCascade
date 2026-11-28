"""Phase 2 scale-up: top-k over thousands of positions per depth, all seven depths.

All measurement in Q4_K_M so every depth is GPU-resident (F16 full depth offloads and
confounds latency). One model at a time; per-depth checkpoint so a deadline cannot lose work.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = Path("C:/Users/krish/Downloads/omgomg/llama.cpp-cuda")
CORPUS = HERE / "phase2_corpus" / "_ppl_32k.txt"
OUT = HERE / "phase2_scale.json"
DEPTHS = [6, 9, 12, 15, 18, 21, 24]
WINDOWS = 32          # 32 x 128 tokens = 4,064 scored positions per depth
WIN = 128
MB_GEN = 32
MB_WARMUP, MB_REPS, MB_PROMPTS = 2, 5, 16
DEADLINE_S = 1000
T0 = time.time()


def el():
    return time.time() - T0


def vram():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5).stdout.split()[0])
    except Exception:
        return 0


class Mon(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.off = False

    def run(self):
        while not self.off:
            self.peak = max(self.peak, vram())
            time.sleep(0.5)


class Srv:
    def __init__(self, depth, port):
        self.depth, self.port = depth, port

    def __enter__(self):
        self.p = subprocess.Popen(
            [str(BIN / "llama-server.exe"), "-m", str(HERE / "depth_q4" / f"d{self.depth}.gguf"),
             "-ngl", "99", "-c", "512", "--host", "127.0.0.1", "--port", str(self.port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)
                return self
            except Exception:
                if self.p.poll() is not None:
                    raise RuntimeError(f"d{self.depth} server died")
                time.sleep(0.3)
        raise RuntimeError("start timeout")

    def __exit__(self, *e):
        self.p.terminate()
        try:
            self.p.wait(timeout=25)
        except Exception:
            self.p.kill()
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1)
                time.sleep(0.2)
            except Exception:
                return False
        return False

    def post(self, path, body, timeout=180):
        return json.loads(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}), timeout=timeout).read())


def windows(srv):
    ids = srv.post("/tokenize", {"content": CORPUS.read_text(encoding="utf-8", errors="replace")})["tokens"]
    return [ids[i * WIN:(i + 1) * WIN] for i in range(WINDOWS) if len(ids[i * WIN:(i + 1) * WIN]) == WIN]


def topk(srv, wins):
    tops, truths, margins = [], [], []
    for w in wins:
        if el() > DEADLINE_S:
            break
        for i in range(len(w) - 1):
            try:
                r = srv.post("/completion", {"prompt": w[:i + 1], "n_predict": 1, "n_probs": 5,
                                             "temperature": 0, "cache_prompt": True}, timeout=120)
            except Exception:
                break
            cp = r.get("completion_probabilities") or []
            if not cp or not cp[0].get("top_logprobs"):
                break
            tl = cp[0]["top_logprobs"]
            tops.append([t["id"] for t in tl])
            truths.append(w[i + 1])
            if len(tl) > 1:
                margins.append(tl[0]["logprob"] - tl[1]["logprob"])
    return {"tops": tops, "truth": truths, "margins": margins}


def microbench(srv, prompts):
    rows = []
    for i in range(MB_WARMUP + MB_REPS):
        for ids in prompts:
            r = srv.post("/completion", {"prompt": ids, "n_predict": MB_GEN, "temperature": 0,
                                         "ignore_eos": True, "cache_prompt": False}, timeout=300)
            if i >= MB_WARMUP:
                t = r["timings"]
                rows.append({"ttft": t["prompt_ms"], "total": t["prompt_ms"] + t["predicted_ms"],
                             "tps": 1000 * t["predicted_n"] / max(t["predicted_ms"], 1e-6)})
    n = len(rows)
    def med(k): return round(statistics.median([r[k] for r in rows]), 2)
    def p95(k):
        v = sorted(r[k] for r in rows)
        return round(v[min(n - 1, int(round(0.95 * (n - 1))))], 2)
    return {"n_runs": n, "ttft_ms_median": med("ttft"), "ttft_ms_p95": p95("ttft"),
            "total_ms_median": med("total"), "total_ms_p95": p95("total"), "decode_tok_s": med("tps")}


def main():
    mon = Mon(); mon.start()
    out = {"depths": DEPTHS, "windows": WINDOWS, "window_tokens": WIN, "started": time.strftime("%H:%M:%S")}
    seqs_ref = None
    mb_prompts = None

    # ---- top-k at scale ----
    for d in DEPTHS:
        if el() > DEADLINE_S:
            out.setdefault("topk", {})[d] = {"skipped": "deadline"}
            continue
        with Srv(d, 8200 + d) as s:
            wins = windows(s)
            if seqs_ref is None:
                seqs_ref = wins
            else:
                wins = wins[:len(seqs_ref)]
            if mb_prompts is None:
                mb_prompts = [w for w in wins[:MB_PROMPTS]]
            t0 = time.time()
            tk = topk(s, wins)
            n = len(tk["tops"])
            t1 = tk["tops"][0] if n else [None]
            out.setdefault("topk", {})[d] = {
                "positions": n,
                "top1_acc": round(sum(1 for a, b in zip(tk["tops"], tk["truth"]) if a and a[0] == b) / n, 4) if n else None,
                "top5_acc": round(sum(1 for a, b in zip(tk["tops"], tk["truth"]) if b in a) / n, 4) if n else None,
                "mean_margin": round(statistics.fmean(tk["margins"]), 4) if tk["margins"] else None,
                "ms_per_position": round(1000 * (time.time() - t0) / max(n, 1), 2),
                "_tops": tk["tops"], "_truth": tk["truth"],
            }
        print(f"d{d:<2} top-k {n} positions in {time.time()-t0:.0f}s "
              f"(top1={out['topk'][d]['top1_acc']})", flush=True)
        json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)

    # ---- agreement vs full depth, aligned ----
    ref = (out.get("topk", {}).get(24) or {}).get("_tops")
    if ref:
        for d in DEPTHS:
            row = out["topk"].get(d)
            if not row or "_tops" not in row:
                continue
            a, b = row["_tops"], ref
            pos = agree = 0
            first = []
            for seq_a, seq_b in zip([a], [b]):  # flat lists, single pass
                pass
            for i in range(min(len(a), len(b))):
                pos += 1
                if a[i] and b[i] and a[i][0] == b[i][0]:
                    agree += 1
            row["agreement_with_full"] = round(agree / pos, 4) if pos else None
            row["aligned_positions"] = pos

    # ---- microbench, all seven depths, same prompts ----
    if mb_prompts and el() < DEADLINE_S - 200:
        for d in DEPTHS:
            if el() > DEADLINE_S - 60:
                out.setdefault("microbench", {})[d] = {"skipped": "deadline"}
                continue
            with Srv(d, 8300 + d) as s:
                p = [s.post("/tokenize", {"content": " "})["tokens"] for _ in range(1)]  # warm tokenizer
                prompts = mb_prompts
                out.setdefault("microbench", {})[d] = microbench(s, prompts)
            print(f"d{d:<2} microbench {out['microbench'][d]['decode_tok_s']} tok/s", flush=True)
            json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)

    mon.off = True
    out["peak_vram_mib"] = mon.peak
    out["elapsed_s"] = round(el(), 1)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print(f"DONE {el():.0f}s", flush=True)


if __name__ == "__main__":
    main()

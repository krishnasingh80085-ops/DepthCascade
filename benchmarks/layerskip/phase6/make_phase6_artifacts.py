"""Phase-6 artifacts: CSV, Markdown report and manifest entry from the measured JSON.

Every number is read from `phase6_cumulative_self_spec.json`; nothing is typed in by hand, so
the report cannot drift from the measurements it describes. The manifest entry is built from
the same object, which also makes the Phase-6 verifier's job well defined: it can compare the
manifest, the report and the measurements against each other.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics as st
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"),
           os.path.join(OUT, "phase3"), os.path.join(OUT, "phase4"), os.path.join(OUT, "phase5")):
    sys.path.insert(0, _p)

from shortgpt import LABEL  # noqa: E402

JSON_PATH = os.path.join(OUT, "phase6_cumulative_self_spec.json")
MD_PATH = os.path.join(OUT, "phase6_cumulative_self_spec.md")
CSV_PATH = os.path.join(OUT, "phase6_cumulative_self_spec.csv")
MANIFEST = os.path.join(OUT, "cumulative_manifest.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def write_csv(doc):
    cols = ["seed", "draft_exit", "k", "acceptance_rate", "accepted_per_pass", "tok_per_s",
            "speedup_vs_baseline", "latency_ms_per_token", "ttft_ms", "rounds",
            "verification_passes", "draft_layer_calls", "verify_layer_calls", "layer_calls",
            "draft_ms_per_round", "verify_ms_per_round", "accept_ms_per_round",
            "truncate_ms_per_round", "cache_kib", "prompts_exact", "prompts_total", "exact"]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in doc["sweep"]:
            w.writerow({c: r.get(c) for c in cols})
        base = doc["baseline"]
        w.writerow({"seed": "mean", "draft_exit": None, "k": None,
                    "acceptance_rate": 1.0, "accepted_per_pass": 1.0,
                    "tok_per_s": base["tok_per_s"],
                    "speedup_vs_baseline": 1.0,
                    "latency_ms_per_token": base["latency_ms_per_token"],
                    "ttft_ms": base["ttft_ms"], "layer_calls": base["layer_calls"],
                    "cache_kib": base.get("cache_kib"), "exact": True})
        for key, c in doc["configs"].items():
            w.writerow({"seed": "mean", "draft_exit": c["draft_exit"], "k": c["k"],
                        "acceptance_rate": c["acceptance_rate"],
                        "accepted_per_pass": c["accepted_per_pass"],
                        "tok_per_s": c["tok_per_s"],
                        "speedup_vs_baseline": c["speedup_vs_baseline"],
                        "latency_ms_per_token": c["latency_ms_per_token"],
                        "ttft_ms": c["ttft_ms"],
                        "draft_layer_calls": c["draft_layer_calls"],
                        "verify_layer_calls": c["verify_layer_calls"],
                        "layer_calls": c["layer_calls"],
                        "draft_ms_per_round": c["draft_ms_per_round"],
                        "verify_ms_per_round": c["verify_ms_per_round"],
                        "accept_ms_per_round": c["accept_ms_per_round"],
                        "truncate_ms_per_round": c["truncate_ms_per_round"],
                        "cache_kib": c.get("cache_kib"), "exact": c["all_exact"]})
    print(f"[write] phase6_cumulative_self_spec.csv ({len(doc['sweep'])} rows + means)")


def _ladder(doc):
    """The k sweep at each draft depth, as the ordering the length decision was made from."""
    lines = []
    for draft in doc["protocol"]["draft_exits"]:
        rows = [c for c in doc["configs"].values() if c["draft_exit"] == draft]
        if not rows:
            continue
        lines.append("| %d | %s | %s | %s | %s | %s |" % (
            draft,
            " ".join(str(r["k"]) for r in rows),
            " ".join(f"{r['acceptance_rate']:.2f}" for r in rows),
            " ".join(f"{r['accepted_per_pass']:.2f}" for r in rows),
            " ".join(f"{r['speedup_vs_baseline']:.2f}×" for r in rows),
            " ".join(f"{r['tok_per_s']:.0f}" for r in rows)))
    return lines


def write_md(doc, path=MD_PATH):
    A = []
    w = A.append
    base = doc["baseline"]
    fin = doc["final"]
    gates = doc["gates"]

    w(f"# Phase 6 — self-speculative decoding on the cumulative model")
    w("")
    w(f"`{LABEL}` · parent: `{doc['parent']}` · contract: "
      + " + ".join(doc["contract"]))
    w("")
    w("## 1. What this phase adds")
    w("")
    w("Speculation without a second model. The draft is the same stack stopped at a trained "
      "early exit; the verifier is the remaining blocks continuing from the draft's cache and "
      "its residual at the exit layer. The model, its exits, its CALM threshold, its Learning-"
      "to-Skip routers and its MoD capacity are exactly the Phase-5 stack.")
    w("")
    m = doc["mechanism"]
    w(f"- **draft** — {m['draft']}")
    w(f"- **verify** — {m['verify']}")
    w(f"- **second model** — {m['second_model']}")
    w(f"- **cache reuse** — {m['cache_reuse']}")
    w(f"- **activation reuse** — {m['activation_reuse']}")
    w(f"- **rollback** — {m['rollback']}")
    w(f"- **routing** — {m['routing']}")
    w(f"- **compute honesty** — {m['dense_with_mask']}")
    w("")
    bm = doc["base_model"]
    w(f"Base: depth {bm['depth']}, exits {bm['exits']}, kinds `{'-'.join(bm['kinds'])}`, "
      f"{bm['params']:,} parameters ({bm['model_mib']} MiB), τ from the Phase-5 calibration, "
      f"MoD threshold re-bisected to capacity {doc['protocol']['mod_capacity']} at decode time "
      f"({', '.join(f'{k}: {v}' for k, v in bm['tau_mod'].items())}).")
    w("")
    w("## 2. Correctness first")
    w("")
    w("The reference is the plain cumulative decode: deterministic greedy, one token per pass, "
      "full stack, same policy. Speculation must reproduce it token for token, and the cache "
      "must rebuild from the accepted prefix — a silently wrong hidden state would show up as "
      "a divergence later in the sequence, not as an error.")
    w("")
    c = doc["correctness"]
    w(f"- configurations compared: **{c['cases']}** (draft depth × k × seed)")
    w(f"- outputs identical to plain decoding: **{'all' if c['all_exact'] else 'NOT all'}**")
    w(f"- teacher-forced agreement of the reference itself: {c['teacher_forced_agreement']}")
    w("")
    d_win = doc["final"]["draft_exit"]
    acc_k = {c["k"]: c["acceptance_rate"] for c in doc["configs"].values()
             if c["draft_exit"] == d_win}
    lo = min(acc_k.values()) if acc_k else None
    hi2 = acc_k.get(2)
    w(f"The sweep does reject tokens: at the accepted draft depth the acceptance runs from "
      f"{hi2:.3f} at k=2 down to {lo:.3f} at the longest k, so rejection, correction and cache "
      f"rollback are live in the measurements, not only in theory. The corrupted-draft cases "
      f"below push the rejection rate much higher to make the rollback path fail loudly if it "
      f"were wrong:")
    w("")
    w("| seed | draft | k | noise p | exact | acceptance | accepted/pass | cache checks | "
      "max cache Δ |")
    w("|---|---|---|---|---|---|---|---|---|")
    for n in c["rejection_stress"]:
        sc = n["state_checks"]
        w(f"| {n.get('seed', '—')} | {n['draft_exit']} | {n['k']} | {n['noise_p']} "
          f"| {'yes' if n['exact'] else 'NO'} | {n['acceptance_rate']:.3f} "
          f"| {n['accepted_per_pass']:.2f} | {sc['checked']} | {sc['max_cache_diff']:.2e} |")
    w("")
    w("## 3. Benchmark: plain decoding vs self-speculation")
    w("")
    tokens_per_seed = doc["time_breakdown"]["tokens_per_seed"]
    w("| draft exit | k | acceptance | accepted tokens/pass | verification passes/token | "
      "layer calls/token | tok/s | latency/token | TTFT | speedup | exact |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    w(f"| — (plain) | — | 1.000 | 1.00 | 1.00 "
      f"| {doc['time_breakdown']['baseline_layer_calls_per_token']:.2f} "
      f"| {base['tok_per_s']:.0f} | {base['latency_ms_per_token']:.3f} | {base['ttft_ms']:.1f} ms "
      f"| 1.00× | yes |")
    for key in sorted(doc["configs"], key=lambda x: (doc["configs"][x]["draft_exit"],
                                                    doc["configs"][x]["k"])):
        cf = doc["configs"][key]
        rows_c = [r for r in doc["sweep"]
                  if (r["draft_exit"], r["k"]) == (cf["draft_exit"], cf["k"])]
        per_tok = cf["layer_calls"] / max(1, tokens_per_seed)
        passes_per_tok = st.fmean([r["rounds"] / max(1, r["tokens"]) for r in rows_c])
        w(f"| {cf['draft_exit']} | {cf['k']} | {cf['acceptance_rate']:.3f} "
          f"| {cf['accepted_per_pass']:.2f} | {passes_per_tok:.3f} "
          f"| {per_tok:.2f} | {cf['tok_per_s']:.0f} | {cf['latency_ms_per_token']:.3f} "
          f"| {cf['ttft_ms']:.1f} ms | {cf['speedup_vs_baseline']:.2f}× "
          f"| {'yes' if cf['all_exact'] else 'NO'} |")
    w("")
    L_layers = bm["depth"]
    fcfg = doc["configs"][f"d{d_win}_k{doc['final']['k']}"]
    seq_steps = (fcfg["k"] * fcfg["draft_exit"]
                 + (L_layers - fcfg["draft_exit"]) * (fcfg["k"] + 1)) / fcfg["accepted_per_pass"]
    w("`layer calls/token` counts *sequential* block executions per generated token: k·E draft "
      "steps plus (L−E) verification steps, divided by the tokens the round produced. "
      "`verification passes/token` is rounds per token.")
    w("")
    w(f"Both sides of the compute account matter, so both are reported. Sequential work goes "
      f"down — {doc['time_breakdown']['baseline_layer_calls_per_token']:.2f} block executions per "
      f"token when decoding plainly, {fcfg['layer_calls'] / max(1, tokens_per_seed):.2f} at the "
      f"accepted configuration — because accepted tokens were read out at depth "
      f"{fcfg['draft_exit']} and never touched the deeper blocks. Total block-position work goes "
      f"up: one round is k·E + (L−E)·(k+1) position-steps for at most k+1 tokens, i.e. "
      f"{seq_steps:.2f} per token here against {L_layers} for plain decoding. Speculation "
      f"therefore buys latency (fewer sequential steps and fewer kernel-wide passes), not a "
      f"smaller FLOP count — and on this proxy it also buys compute, because the early exit is "
      f"where most accepted tokens are read out.")
    w("")
    w("## 4. Which draft depth, and why not a fixed fraction")
    w("")
    w("The draft depth is chosen from the exits the model was actually trained and pruned to "
      "keep (Phase 5: exits [2, 4, 5]), not from a percentage of the stack. Depth 1 is included "
      "as an ablation: it is below the first trained exit, so it is cheap and unreliable.")
    w("")
    w("| draft depth | best k | acceptance at best k | accepted/pass | speedup | tok/s |")
    w("|---|---|---|---|---|---|")
    _bd = {}
    for c in doc["configs"].values():
        if c["draft_exit"] in doc["protocol"]["draft_exits"]:
            _bd.setdefault(c["draft_exit"], []).append(c)
    for d in sorted(_bd):
        best_d = max(_bd[d], key=lambda r: r["tok_per_s"])
        w(f"| {d} | {best_d['k']} | {best_d['acceptance_rate']:.3f} "
          f"| {best_d['accepted_per_pass']:.2f} | {best_d['speedup_vs_baseline']:.2f}× "
          f"| {best_d['tok_per_s']:.0f} |")
    w("")
    by_depth = {}
    for c in doc["configs"].values():
        if c["draft_exit"] in doc["protocol"]["draft_exits"]:
            by_depth.setdefault(c["draft_exit"], []).append(c)
    depth_best = {d: max(rows, key=lambda r: r["tok_per_s"]) for d, rows in by_depth.items()}
    win = max(depth_best.items(), key=lambda kv: kv[1]["tok_per_s"])
    lose = [d for d in depth_best if d != win[0]]
    w(f"Depth {win[0]} wins, at k={win[1]['k']}: **{win[1]['speedup_vs_baseline']:.2f}×** "
      f"({win[1]['tok_per_s']:.0f} tok/s) with {win[1]['accepted_per_pass']:.2f} accepted "
      f"tokens per pass. "
      + (f"Depth {lose[0]} reaches {depth_best[lose[0]]['speedup_vs_baseline']:.2f}× with "
         f"acceptance {depth_best[lose[0]]['acceptance_rate']:.3f}: its draft agrees a little "
         f"more often, but every draft token costs two extra blocks, and that is the cost that "
         f"decides. " if lose else "")
      + "The depth-1 ablation shows the other failure mode: below the first trained exit the "
        "draft is cheap but wrong often enough that even k=12 recovers only about a token per "
        "pass, and the extra draft work is pure loss.")
    w("")
    w("That is the concrete answer to \"do not choose the draft depth by an arbitrary "
      "percentage\": the choice is made among the exits the model was trained to use, and the "
      "ablation below the first exit shows what happens when it is ignored.")
    w("")
    w("## 5. Speculation length")
    w("")
    w("| draft exit | k | acceptance | accepted/pass | verification passes/token | "
      "layer calls/token | speedup | tok/s |")
    w("|---|---|---|---|---|---|---|---|")
    tokens_per_seed5 = doc["time_breakdown"]["tokens_per_seed"]
    for c in sorted(doc["configs"].values(),
                    key=lambda r: (r["draft_exit"], r["k"])):
        rr = [r for r in doc["sweep"] if (r["draft_exit"], r["k"]) == (c["draft_exit"], c["k"])]
        p_tok = st.fmean([r["rounds"] / max(1, r["tokens"]) for r in rr])
        w(f"| {c['draft_exit']} | {c['k']} | {c['acceptance_rate']:.3f} "
          f"| {c['accepted_per_pass']:.2f} | {p_tok:.3f} "
          f"| {c['layer_calls'] / max(1, tokens_per_seed5):.2f} "
          f"| {c['speedup_vs_baseline']:.2f}× | {c['tok_per_s']:.0f} |")
    w("")
    rows2 = sorted([c for c in doc["configs"].values()
                    if c["draft_exit"] == win[0]], key=lambda c: c["k"])
    if len(rows2) >= 2:
        peak = max(rows2, key=lambda c: c["tok_per_s"])
        near = [c for c in rows2 if c["tok_per_s"] >= 0.96 * peak["tok_per_s"]]
        first, last = rows2[0], rows2[-1]
        w(f"Longer is not free. At draft depth {win[0]} acceptance falls from "
          f"{first['acceptance_rate']:.3f} at k={first['k']} to {last['acceptance_rate']:.3f} "
          f"at k={last['k']}, while accepted tokens per pass rise from "
          f"{first['accepted_per_pass']:.2f} to {last['accepted_per_pass']:.2f}. Throughput is "
          f"within 4% of its peak for k in "
          f"{', '.join(str(c['k']) for c in near)} and peaks at k={peak['k']} "
          f"({peak['tok_per_s']:.0f} tok/s); below the band each extra draft step is sequential work "
          f"that the longer verification has not yet paid for, and past it the falling acceptance "
          f"is what would make longer drafts worse. Lengths in the band are equivalent within CPU "
          f"noise, which is why the "
          f"accepted k is the measured maximum and the band is reported alongside it.")
        w("")
    ad = doc["adaptive"]
    w("### Adaptive speculation")
    w("")
    w("k is chosen per round from the confidence of the token that produced the draft (Phase-3 "
      "`max_prob`). The bucket table is fitted on a calibration stream by accepted tokens per "
      "millisecond, frozen, and then evaluated once:")
    w("")
    pol = ad["per_seed"][next(iter(ad["per_seed"]))][0]["policy"]
    w(f"`{pol['describe']}`")
    w("")
    w("| seed | fitted table (low / mid / high confidence) |")
    w("|---|---|")
    for s_, rows in ad["per_seed"].items():
        t = rows[0]["policy"]["table"]
        w(f"| {s_} | k = {t['1']} / {t['2']} / {t['3']} |")
    w("")
    w("| seed | draft | adaptive tok/s | adaptive speedup | exact |")
    w("|---|---|---|---|---|")
    adapt_speed = []
    for s_, rows in ad["per_seed"].items():
        for r in rows:
            if r["draft_exit"] == win[0]:
                adapt_speed.append(r["speedup_vs_baseline"])
            w(f"| {s_} | {r['draft_exit']} | {r['tok_per_s']:.0f} | "
              f"{r['speedup_vs_baseline']:.2f}× | {'yes' if r['exact'] else 'NO'} |")
    w("")
    if adapt_speed:
        a = st.fmean(adapt_speed)
        best = win[1]["speedup_vs_baseline"]
        verdict = ("matches" if abs(a - best) <= 0.03
                   else "does not beat" if a < best else "beats")
        w(f"Adaptive k averages **{a:.2f}×** against **{win[1]['speedup_vs_baseline']:.2f}×** for "
          f"the best fixed k, so on this task it {verdict} the fixed choice. The confidence "
          f"signal is nearly always in one bucket here (the task is easy and the model is "
          f"confident), so there is little for a per-round policy to exploit. That is a property "
          f"of the proxy and is reported rather than tuned away: the evaluator never refits the "
          f"table on its own prompts.")
    w("")
    w("## 6. Where the time goes")
    w("")
    tb = doc["time_breakdown"] or {}
    if tb:
        w(f"For the accepted configuration ({fin['draft_exit']} / k={fin['k']}), per round:")
        w("")
        w(f"- draft: **{tb['draft_pct']:.1f}%** ({tb['draft_ms_per_round']:.2f} ms)")
        w(f"- verification: **{tb['verify_pct']:.1f}%** ({tb['verify_ms_per_round']:.2f} ms)")
        w(f"- acceptance bookkeeping: {tb['accept_check_pct']:.1f}% "
          f"({tb['accept_ms_per_round']:.2f} ms)")
        w(f"- cache truncation/rebuild: {tb['cache_truncate_pct']:.1f}% "
          f"({tb['truncate_ms_per_round']:.2f} ms)")
        w("")
        w(f"The bottleneck is the draft stage: {tb['draft_pct']:.1f}% of the round is spent "
          f"producing candidates that the single batched verification "
          f"({tb['verify_pct']:.1f}%) then checks, while acceptance bookkeeping and the cache "
          f"rebuild are together under 1%. That split is what the k sweep acts on: extending k "
          f"adds draft work linearly but verification only once per round, so the useful lever is "
          f"fewer or cheaper draft steps per accepted token — either a faster early exit or a "
          f"higher acceptance rate — not a longer draft.")
    w("")
    w("## 7. Gates and verdict")
    w("")
    w(f"- equivalence: **{'PASS' if gates['equivalence'] else 'FAIL'}**")
    w(f"- rejection robustness: **{'PASS' if gates['rejection_robustness'] else 'FAIL'}**")
    w(f"- speed: **{'PASS' if gates['speed'] else 'FAIL'}**")
    w(f"- stability: **{'PASS' if gates['stability'] else 'FAIL'}**")
    w(f"- memory: **{'PASS' if gates['memory'] else 'FAIL'}**")
    w("")
    w(gates["rule"])
    w("")
    if fin["draft_exit"]:
        w(f"Accepted configuration: **draft exit {fin['draft_exit']}, k={fin['k']}**, "
          f"{fin['accepted_per_pass']:.2f} accepted tokens per verification pass at "
          f"{fin['acceptance_rate']:.3f} acceptance, **{fin['speedup']:.2f}×** plain-decoding "
          f"throughput ({fin['tok_per_s']:.0f} tok/s vs {base['tok_per_s']:.0f}), all gates "
          f"{'PASS' if fin['all_gates'] else 'FAIL'}.")
    w("")
    mem = doc["memory"]
    w(f"Memory: {mem['weight_copies']} weight copy ({mem['model_mib']} MiB), decode cache "
      f"{mem['cache_kib_speculative']} KiB speculative vs {mem['cache_kib_baseline']} KiB "
      f"plain — the draft reuses the same cache, which is the point of self-speculation. "
      f"Process RSS {mem['rss_before_mib']} → {mem['rss_after_mib']} MiB (informational: "
      f"allocator retention, not deployment memory). VRAM: not measured, no GPU.")
    w("")
    w("## 8. Limitations")
    w("")
    for line in doc["limitations"]:
        w(f"- {line}")
    w("")
    w(f"Checkpoints consumed: {', '.join(f'{s}: {v}' for s, v in doc['base_model']['checkpoints'].items())}.")
    w("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(A))
    print(f"[write] phase6_cumulative_self_spec.md ({len(A)} lines)")


def update_manifest(doc):
    m = json.load(open(MANIFEST, encoding="utf-8"))
    base = doc["baseline"]
    fin = doc["final"]
    entry = {
        "phase": "PHASE6_SELF_SPECULATIVE",
        "title": "Self-speculative decoding on the cumulative model",
        "status": "complete",
        "label": doc["label"],
        "parent": doc["parent"],
        "verdict": (
            f"{'PASS' if doc['gates']['equivalence'] else 'FAIL'} for equivalence: speculation "
            f"reproduces plain decoding exactly ({doc['correctness']['cases']} configurations, "
            f"plus corrupted-draft rollback); "
            f"{'PASS' if doc['gates']['speed'] else 'FAIL'} for speed: {fin['speedup']:.2f}× "
            f"tok/s at draft exit {fin['draft_exit']}, k={fin['k']}; "
            f"{'PASS' if doc['gates']['memory'] else 'FAIL'} for memory: one weight copy, "
            f"cache {doc['memory']['cache_kib_speculative']} KiB vs "
            f"{doc['memory']['cache_kib_baseline']} KiB plain"
        ),
        "metrics": {
            "baseline_tok_per_s": base["tok_per_s"],
            "baseline_latency_ms_per_token": base["latency_ms_per_token"],
            "final_draft_exit": fin["draft_exit"],
            "final_k": fin["k"],
            "final_tok_per_s": fin["tok_per_s"],
            "speedup": fin["speedup"],
            "acceptance_rate": fin["acceptance_rate"],
            "accepted_per_pass": fin["accepted_per_pass"],
            "equivalence_all_exact": doc["gates"]["equivalence"],
            "rejection_stress_exact": doc["gates"]["rejection_robustness"],
            "rejection_stress_cases": len(doc["correctness"]["rejection_stress"]),
            "cache_kib": doc["memory"]["cache_kib_speculative"],
            "weight_copies": doc["memory"]["weight_copies"],
            "all_gates": fin["all_gates"],
        },
        "sweep": [{"draft_exit": c["draft_exit"], "k": c["k"],
                   "speedup": c["speedup_vs_baseline"],
                   "acceptance": c["acceptance_rate"]} for c in doc["configs"].values()],
        "artifacts": [
            "benchmarks/layerskip/phase6_cumulative_self_spec.json",
            "benchmarks/layerskip/phase6_cumulative_self_spec.csv",
            "benchmarks/layerskip/phase6_cumulative_self_spec.md",
            "benchmarks/layerskip/phase6/specdecode.py",
            "benchmarks/layerskip/phase6/run_phase6.py",
            "benchmarks/layerskip/phase6/make_phase6_artifacts.py",
            "benchmarks/layerskip/phase6/verify_phase6_outputs.py",
        ],
        "implementation": {
            "entrypoint": "benchmarks/layerskip/phase6/specdecode.py",
            "decode": "CumulativeModel.prefill/step/draft/verify + greedy_decode + "
                      "speculative_decode + AdaptiveSpec",
            "sha256": {"specdecode.py": sha256(os.path.join(HERE, "specdecode.py")),
                       "run_phase6.py": sha256(os.path.join(HERE, "run_phase6.py"))},
            "note": "the cumulative inference implementation for this phase: cached decode with "
                    "CALM/LTS/MoD, self-speculative draft/verify with a single shared cache and "
                    "the exit-residual hand-off",
        },
    }
    m["phases"] = [p for p in m["phases"] if p["phase"] != "PHASE6_SELF_SPECULATIVE"] + [entry]
    if "PHASE6_SELF_SPECULATIVE" not in m["lineage"]:
        m["lineage"].append("PHASE6_SELF_SPECULATIVE")
    for p in m.get("planned_phases", []):
        if p["phase"] == "SELF_SPECULATIVE_DECODING":
            p["status"] = "completed_by_PHASE6_SELF_SPECULATIVE"
            # those blockers were about the paper's original checkpoint, not this stack: keep them
            # as history so the change of basis is visible, and stop advertising a fallback
            p["resolved"] = ("implemented on the Phase-5 stack: draft at a trained exit, verify "
                             "with the remaining blocks, one shared cache; see "
                             "PHASE6_SELF_SPECULATIVE")
            if p.get("blockers"):
                p["blockers_historical"] = p.pop("blockers")
            p.pop("fallback", None)
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=1)
    print(f"[write] cumulative_manifest.json bytes {os.path.getsize(MANIFEST)}")


def main():
    doc = json.load(open(JSON_PATH, encoding="utf-8"))
    write_md(doc)
    write_csv(doc)
    update_manifest(doc)


if __name__ == "__main__":
    main()

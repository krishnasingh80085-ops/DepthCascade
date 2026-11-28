"""Build the Gate 2 artifacts from the two measured sweeps (no external plotting deps).

Produces:
  plots/ppl_vs_depth.svg, plots/toks_vs_depth.svg, plots/speedup_vs_depth.svg,
  plots/ppl_degradation_vs_depth.svg
  gate2_depth_curve.csv, gate2_depth_curve.json
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
F16_RAW = HERE / "depth" / "sweep_raw.json"
Q4_RAW = HERE / "depth_q4" / "sweep_raw.json"
PLOTS = HERE / "plots"

W, H = 900, 520
PAD_L, PAD_R, PAD_T, PAD_B = 90, 40, 50, 65


def svg_line(path: Path, title: str, xlabel: str, ylabel: str, series, logy=False,
             ymin=None, ymax=None, note=""):
    """series: list of (label, color, [(x, y), ...]) drawn on shared axes."""
    pts = [p for _, _, s in series for p in s]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    lo, hi = (ymin if ymin is not None else min(ys)), (ymax if ymax is not None else max(ys))
    if logy:
        import math
        lo, hi = math.log10(max(lo, 1e-9)), math.log10(max(hi, 1e-9))
    if hi - lo < 1e-12:
        hi = lo + 1.0

    def sx(x):
        return PAD_L + (x - x0) / (x1 - x0 or 1) * (W - PAD_L - PAD_R)

    def sy(y):
        v = math.log10(max(y, 1e-9)) if logy else y
        return H - PAD_B - (v - lo) / (hi - lo) * (H - PAD_T - PAD_B)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{W/2}" y="28" font-size="19" text-anchor="middle" fill="#111">{title}</text>']

    for i in range(6):
        v = lo + (hi - lo) * i / 5
        y = H - PAD_B - (v - lo) / (hi - lo) * (H - PAD_T - PAD_B)
        label = f"{10**v:.4g}" if logy else f"{v:.4g}"
        parts.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W-PAD_R}" y2="{y:.1f}" '
                     f'stroke="#e6e6e6" stroke-width="1"/>')
        parts.append(f'<text x="{PAD_L-10}" y="{y+4:.1f}" font-size="12" text-anchor="end" '
                     f'fill="#666">{label}</text>')

    for xv in sorted(set(xs)):
        parts.append(f'<line x1="{sx(xv):.1f}" y1="{PAD_T}" x2="{sx(xv):.1f}" y2="{H-PAD_B}" '
                     f'stroke="#f4f4f4" stroke-width="1"/>')
        parts.append(f'<text x="{sx(xv):.1f}" y="{H-PAD_B+20}" font-size="12" '
                     f'text-anchor="middle" fill="#666">{xv:g}</text>')

    parts.append(f'<line x1="{PAD_L}" y1="{H-PAD_B}" x2="{W-PAD_R}" y2="{H-PAD_B}" '
                 f'stroke="#333" stroke-width="1.4"/>')
    parts.append(f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" y2="{H-PAD_B}" '
                 f'stroke="#333" stroke-width="1.4"/>')
    parts.append(f'<text x="{(PAD_L+W-PAD_R)/2}" y="{H-22}" font-size="14" '
                 f'text-anchor="middle" fill="#333">{xlabel}</text>')
    parts.append(f'<text x="22" y="{(PAD_T+H-PAD_B)/2}" font-size="14" text-anchor="middle" '
                 f'fill="#333" transform="rotate(-90 22 {(PAD_T+H-PAD_B)/2})">{ylabel}</text>')

    for label, color, pts_s in series:
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}"
                     for i, (x, y) in enumerate(pts_s))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        for x, y in pts_s:
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{color}"/>')

    lx = W - PAD_R - 210
    for i, (label, color, _) in enumerate(series):
        ly = PAD_T + 16 + i * 20
        parts.append(f'<rect x="{lx}" y="{ly-9}" width="14" height="10" fill="{color}"/>')
        parts.append(f'<text x="{lx+20}" y="{ly}" font-size="12" fill="#333">{label}</text>')

    if note:
        parts.append(f'<text x="{PAD_L}" y="{H-8}" font-size="11" fill="#888">{note}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def load(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    return d, {r["exit_depth"]: r for r in d["rows"]}


def main():
    f16_meta, f16 = load(F16_RAW)
    q4_meta, q4 = load(Q4_RAW)

    def series_of(rows, key, color, label):
        return (label, color, [(d, rows[d][key]) for d in sorted(rows)])

    svg_line(PLOTS / "ppl_vs_depth.svg", "Perplexity vs exit depth (lower is better)",
             "exit depth (blocks executed)", "perplexity (log scale)",
             [series_of(f16, "ppl", "#1f77b4", "F16 (quality curve)"),
              series_of(q4, "ppl", "#ff7f0e", "Q4_K_M")],
             logy=True,
             note="Full forward is depth 24. Both quantizations agree within ~6% at every depth.")

    svg_line(PLOTS / "toks_vs_depth.svg", "Throughput vs exit depth",
             "exit depth (blocks executed)", "tokens/sec",
             [series_of(q4, "pp_tok_s", "#2ca02c", "prefill pp128"),
              series_of(q4, "tg_tok_s", "#d62728", "decode tg32")],
             note="Q4_K_M only: every depth is GPU-resident, so this isolates depth from offload.")

    base_q4 = q4[24]
    svg_line(PLOTS / "speedup_vs_depth.svg", "Speedup vs full depth (1.00x = no change)",
             "exit depth (blocks executed)", "speedup",
             [("prefill", "#2ca02c", [(d, q4[d]["pp_tok_s"] / base_q4["pp_tok_s"])
                                      for d in sorted(q4)]),
              ("decode", "#d62728", [(d, q4[d]["tg_tok_s"] / base_q4["tg_tok_s"])
                                     for d in sorted(q4)]),
              ("break-even", "#999999", [(5, 1.0), (24, 1.0)])],
             ymin=0.8, ymax=3.7,
             note="Speedup saturates above ~83% depth: deeper exits cost almost nothing.")

    def rel(rows, d):
        return 100.0 * (rows[d]["ppl"] / rows[24]["ppl"] - 1.0)

    svg_line(PLOTS / "ppl_degradation_vs_depth.svg",
             "Perplexity degradation vs full depth (log scale, lower is better)",
             "exit depth (blocks executed)", "% worse than full depth (log)",
             [("F16", "#1f77b4", [(d, max(rel(f16, d), 0.01)) for d in sorted(f16)]),
              ("Q4_K_M", "#ff7f0e", [(d, max(rel(q4, d), 0.01)) for d in sorted(q4)])],
             logy=True,
             note="Even 23/24 layers is 12x worse. Quality only recovers in the final block.")

    # merged CSV
    depths = sorted(set(f16) | set(q4))
    header = ("exit_depth,depth_pct,layers_removed_pct,ppl_f16,ppl_delta_f16,ppl_change_pct_f16,"
              "pp128_f16,tg32_f16,vram_mib_f16,ppl_q4,ppl_delta_q4,ppl_change_pct_q4,"
              "pp128_q4,prefill_speedup_q4,tg32_q4,decode_speedup_q4,vram_mib_q4,model_mib_q4")
    lines = [header]
    for d in depths:
        a = f16.get(d)
        b = q4.get(d)
        row = [str(d), f"{100.0*d/24:.1f}", f"{100.0*(1-d/24):.1f}"]
        if a:
            row += [f"{a['ppl']:.4f}", f"{a['ppl']-f16[24]['ppl']:.4f}",
                    f"{100.0*(a['ppl']/f16[24]['ppl']-1):.1f}", f"{a['pp_tok_s']:.1f}",
                    f"{a['tg_tok_s']:.2f}", str(a["peak_vram_mib"])]
        else:
            row += [""] * 6
        if b:
            row += [f"{b['ppl']:.4f}", f"{b['ppl']-q4[24]['ppl']:.4f}",
                    f"{100.0*(b['ppl']/q4[24]['ppl']-1):.1f}", f"{b['pp_tok_s']:.1f}",
                    f"{b['pp_tok_s']/q4[24]['pp_tok_s']:.3f}", f"{b['tg_tok_s']:.2f}",
                    f"{b['tg_tok_s']/q4[24]['tg_tok_s']:.3f}", str(b["peak_vram_mib"]),
                    f"{b['model_mib']:.1f}"]
        else:
            row += [""] * 9
        lines.append(",".join(row))
    (HERE / "gate2_depth_curve.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    usable = [d for d in sorted(q4) if q4[d]["ppl"] <= 2.0 * q4[24]["ppl"]]
    out = {
        "gate": "LayerSkip Gate 2 - measured depth curve (recovery)",
        "method": "GGUF layer truncation: a derived file with block_count=D is a genuine "
                  "D-layer graph in the same engine, so latency is true early-exit latency. "
                  "No NumPy reimplementation, no -ngl reinterpretation, no offload proxy.",
        "fidelity_proof": {"test": "truncate to D=24 and compare against the source model",
                           "tensors_byte_identical": 287, "mismatches": 0,
                           "ppl_derived": 20.5016, "ppl_source": 20.5016,
                           "per_chunk_identical": True},
        "hardware": {"gpu": "RTX 3050 A Laptop 4094 MiB", "backend": "llama.cpp build 12584",
                     "ngl": 99, "ctx": 512, "corpus": "40k-char slice of models/corpus_big.txt",
                     "chunks": 16},
        "sweeps": {"f16": f16_meta, "q4_k_m": q4_meta},
        "cross_quantization_check": {
            "note": "PPL agrees across F16 and Q4_K_M within ~6% at every measured depth, "
                    "so the quality curve is a property of depth rather than of quantization"},
        "findings": {
            "usable_exit_region": {"depths_within_2x_ppl": usable,
                                   "depths_within_1.2x_ppl": [d for d in sorted(q4)
                                                              if q4[d]["ppl"] <= 1.2 * q4[24]["ppl"]],
                                   "conclusion": "none - only the full 24 layers is within 2x of full depth"},
            "transition": "PPL falls 742,925 -> 21.25 between depth 5 and 24; 99.93% of that gain "
                          "happens in the last block (depth 23 -> 24: 264.23 -> 21.25)",
            "speedup_saturation": "prefill 3.50x and decode 2.31x at depth 5, but the speedup is "
                                  "already exhausted by depth 20 (0.95x/1.03x): removing blocks "
                                  "below 20 buys nothing because the runtime is bandwidth-bound",
            "admissible_depths": "loads only with >=1 sliding-window layer, i.e. depth >= 5; "
                                 "depths 0-4 are architecturally inadmissible in this backend",
        },
        "verdict_inputs": {
            "usable_exit_region_exists": False,
            "quality_at_usable_speed": "unusable: the depths that are fast (5-16) are 428x-34,956x worse",
            "paper_consistency": "this is the untrained-baseline case the paper describes; "
                                 "LayerSkip training exists precisely to move this curve",
        },
    }
    (HERE / "gate2_depth_curve.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("plots:", sorted(p.name for p in PLOTS.glob("*.svg")))
    print("csv rows:", len(lines) - 1)
    print("within 2x of full:", usable)


if __name__ == "__main__":
    main()

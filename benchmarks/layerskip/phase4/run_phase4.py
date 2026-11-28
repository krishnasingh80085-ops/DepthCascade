"""Phase 4 of the LayerSkip study: Mixture-of-Depths inside the cumulative mask.

Label on every artifact produced here: "algorithm validated — proxy".

What is measured, and why:

1. The MoD grid (capacities 0.9 / 0.75 / 0.5 / 0.25) is evaluated on the Phase-3
   cumulative parent that was fine-tuned in Phase 4, so the phase-3 operating point
   (LTS token skip + adaptive depth) is the reference the MoD rows must be read against.
2. The interaction table separates LTS alone, adaptive depth alone, LTS+adaptive (the
   cumulative Phase-3 point) and MoD alone / LTS+MoD / full. A multiplicative prediction
   (independent savings multiply) is compared with the measured cumulative forward, so
   synergy and redundancy are quantified instead of assumed additive.
3. Routing overhead is timed stage by stage (profile_routing) and compared with the
   wall-clock work MoD actually removed — the question the brief puts first.
4. Pathologies are probed explicitly: router collapse, fixed positions / positional bias,
   punctuation-only selection (not applicable on this synthetic vocabulary), hard-token
   capacity, late-layer instability.

Every number is from a 6-layer, d_model=128 proxy trained on a synthetic vocabulary. The
target model (LFM3) has no trainable checkpoint here, so nothing in this file may be read
as a statement about the target model's behaviour.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import statistics as st
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"), os.path.join(OUT, "phase3")):
    sys.path.insert(0, p)

from adaptive import (AdaptiveLM, ExitHead, ThresholdController, calibrate_tau)  # noqa: E402
from data import make_splits  # noqa: E402
from mod import ModLM, ModRouter, calibrate_mod_tau, decode_agreement, profile_routing  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402
from run_phase2 import _flop_fraction  # noqa: E402

LABEL = "algorithm validated — proxy"
EXITS = (2, 4, 6)
CHUNK = 8
CAL_SEED = 555003
MATCH_TARGET = 3.5                     # same depth target Phase 3 matched against
CAPACITIES = (0.9, 0.75, 0.5, 0.25)
PRIMARY_CAPACITY = 0.75                # the capacity Phase 4 was trained at

T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
             7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _ce(readout, tgt):
    """Mean CE of a readout against targets, rounded to the artifact's 6 dp."""
    return round(float(F.cross_entropy(readout.reshape(-1, readout.shape[-1]).float(),
                                      tgt.reshape(-1))), 6)


def load_phase4(path, cfg):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = RoutedProxyLM(cfg)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    head = ExitHead(cfg["d_model"], tuple(cfg["exits"]))
    head.load_state_dict(ck["head_state_dict"])
    head.eval()
    # the paper's per-block scalar router; only "indep" reads it, but it is always restored
    # so a P4_INDEP checkpoint load is exact
    mod_routers = torch.nn.ModuleList([ModRouter(cfg["d_model"]) for _ in range(model.n_layers)])
    if ck.get("mod_router_state_dict"):
        mod_routers.load_state_dict(ck["mod_router_state_dict"])
    mod_routers.eval()
    return model, head, mod_routers, ck


@torch.no_grad()
def run_row(lm, ids, tgt, hard, capacity=None, controller=None, token_skip=True,
            router="shared", attn_mode="dense", selection="topk", tau_mod=None,
            exits=EXITS, ref_argmax=None):
    """Evaluate one grid row over the held-out stream, chunked like a real batch."""
    t0 = time.perf_counter()
    n_tok = n_chunks = 0
    readouts, depths, execs, sels, scores = [], [], [], [], []
    gates, alives = [], []
    block_tokens = []
    slot_total = 0
    for s in range(0, ids.shape[0], CHUNK):
        res = lm.forward_mod(ids[s:s + CHUNK], exits=exits, controller=controller,
                             token_skip=token_skip, capacity=capacity, router=router,
                             selection=selection, tau_mod=tau_mod, attn_mode=attn_mode)
        readouts.append(res.readout)
        depths.append(res.exit_depth)
        execs.append(res.execute)
        sels.append(res.mod_selected)
        scores.append(res.router_scores)
        block_tokens.append(res.block_tokens)
        gates.append(res.gate)
        alives.append(res.alive)
        n_tok += ids[s:s + CHUNK].numel()
        slot_total += res.execute.shape[0] * ids.shape[1]
        n_chunks += 1
    wall = time.perf_counter() - t0
    readout = torch.cat(readouts)
    exit_depth = torch.cat(depths)
    execute = torch.cat(execs)
    selected = torch.cat(sels)
    score = torch.cat(scores)
    gate = torch.cat(gates)
    alive = torch.cat(alives)

    ce = F.cross_entropy(readout.reshape(-1, readout.shape[-1]).float(), tgt.reshape(-1),
                         reduction="none").view(tgt.shape)
    am = readout.argmax(-1)
    blk = execute.shape[1]
    # the candidate set for MoD is exactly the LTS survivors, as forward_mod reports them
    cand = float(gate.sum())
    entry_slots = max(1.0, float(alive.sum()))
    out = {
        "ce": round(float(ce.mean()), 6),
        "ppl": round(float(ce.mean().exp()), 4),
        "top1_pct": round(100.0 * float((am == tgt).float().mean()), 4),
        "mean_exit_depth": round(float(exit_depth.float().mean()), 4),
        "exit_hist_pct": {int(d): round(100.0 * float((exit_depth == d).float().mean()), 2)
                          for d in exits},
        "active_layers_per_token": round(float(execute.float().sum(1).mean()), 4),
        "flop_fraction": round(_flop_fraction(lm.model, execute), 4),
        "ms_per_forward": round(1000.0 * wall / max(1, n_chunks), 3),
        "tok_per_s": round(n_tok / wall, 1),
        "ce_hard": round(float(ce[hard == 1].mean()), 6) if bool((hard == 1).any()) else None,
        "ce_easy": round(float(ce[hard == 0].mean()), 6) if bool((hard == 0).any()) else None,
        "active_block_token_ratio": round(
            float(sum(int(n) for b in block_tokens for n in b) / (slot_total * blk)), 4),
        "capacity_realised": round(float(execute.float().mean()), 4),
        "mod_selection_rate": round(float(selected.sum()) / cand, 4) if cand else 0.0,
        "token_skip_rate": round(1.0 - float(gate.sum()) / entry_slots, 4),
    }
    if ref_argmax is not None:
        out["agreement_with_dense_d6_pct"] = round(100.0 * float((am == ref_argmax).float().mean()), 4)
    tensors = {"ce": ce, "exit_depth": exit_depth, "execute": execute, "selected": selected,
               "score": score, "am": am, "hard": hard, "gate": gate, "alive": alive}
    return out, tensors


@torch.no_grad()
def pathologies(t, capacity):
    """Is MoD pruning the tokens it claims to prune?

    Every check is a falsifiable number: router collapse shows up as a selection rate at
    the capacity clamp, positional bias as a position-vs-selection correlation, hard-token
    loss as CE(hard) rising faster than CE(easy), late-layer instability as the last
    block's selection rate drifting away from the others.
    """
    sel, score, ce, hard = t["selected"], t["score"], t["ce"], t["hard"]
    alive = t["alive"]
    B, L, T = sel.shape
    per_layer = [(round(float(sel[:, i].sum()) / max(1.0, float(alive[:, i].sum())), 4))
                 for i in range(L)]

    # token-level tendency: share of layers in which a token is selected, among its live layers
    live = alive.float().sum(1).clamp_min(1.0)
    tok_rate = sel.float().sum(1) / live                       # [B,T]
    pos = torch.arange(T).float().unsqueeze(0).expand(B, -1)
    if float(tok_rate.std()) > 1e-9 and float(pos.std()) > 1e-9:
        flat_r = tok_rate.reshape(-1)
        flat_p = pos.reshape(-1)
        corr = float(((flat_r - flat_r.mean()) * (flat_p - flat_p.mean())).mean()
                     / (flat_r.std(unbiased=False) * flat_p.std(unbiased=False)))
    else:
        corr = 0.0
    q = torch.quantile(pos.reshape(-1), torch.tensor([0.25, 0.5, 0.75]))
    pidx = torch.bucketize(pos.reshape(-1), q)
    by_pos = [round(float(tok_rate.reshape(-1)[pidx == k].mean()), 4) for k in range(4)]

    h = hard.reshape(-1)
    sel_hard = round(float(tok_rate.reshape(-1)[h == 1].mean()), 4) if bool((h == 1).any()) else None
    sel_easy = round(float(tok_rate.reshape(-1)[h == 0].mean()), 4) if bool((h == 0).any()) else None
    ce_h = t["ce"].reshape(-1)
    ce_hard = round(float(ce_h[h == 1].mean()), 6) if bool((h == 1).any()) else None
    ce_easy = round(float(ce_h[h == 0].mean()), 6) if bool((h == 0).any()) else None

    # collapse: does every sequence sit at (or above) the clamp rather than inside it?
    flat_tok = sel.float().sum(-1)                                 # selections per token row
    cand_rows = alive.float().sum(-1).clamp_min(1.0)
    frac = flat_tok / cand_rows
    return {
        "selection_rate_per_layer": per_layer,
        "selection_rate_first_minus_last": round(per_layer[0] - per_layer[-1], 4),
        "token_selection_rate_sd": round(float(tok_rate.std()), 4),
        "position_correlation": round(corr, 4),
        "selection_rate_by_position_quartile": by_pos,
        "selection_rate_hard": sel_hard,
        "selection_rate_easy": sel_easy,
        "hard_minus_easy_selection": (round(sel_hard - sel_easy, 4)
                                     if sel_hard is not None and sel_easy is not None else None),
        "ce_hard": ce_hard,
        "ce_easy": ce_easy,
        "per_row_selection_frac_mean": round(float(frac.mean()), 4),
        "per_row_selection_frac_cv": round(float(frac.std() / frac.mean().clamp_min(1e-9)), 4),
        "router_collapse_flag": bool(float(frac.mean()) <= capacity * 1.02
                                    and float(frac.std()) < 0.02),
        "fixed_positions_flag": bool(abs(corr) > 0.25),
        "punctuation_check": "not applicable: synthetic vocabulary has no punctuation class",
    }


def interaction(rows):
    """Split the cumulative speedup into synergy, redundancy and duplicated overhead.

    flop_fraction is multiplicative only under independence, so the prediction for the
    combination is A*B and the measured value C tells us which way the interaction went:
    C < A*B means the two mechanisms overlap (redundant savings), C > A*B means they
    reinforce each other.
    """
    def f(name):
        return rows[name]["flop_fraction"] if name in rows else None

    a, b = f("lts_only"), f("adaptive_only")
    cum = f("lts_plus_adaptive")
    out = {"lts_flop_fraction": a, "adaptive_flop_fraction": b, "cumulative_flop_fraction": cum}
    if a and b and cum:
        pred = a * b
        out["predicted_product"] = round(pred, 4)
        out["measured_over_predicted"] = round(cum / pred, 4)
        out["verdict"] = ("redundant" if cum > pred * 1.01 else
                          "synergistic" if cum < pred * 0.99 else "independent")
        out["interpretation"] = ("redundant: the two masks overlap" if cum > pred * 1.01 else
                                "synergistic: the combination saves more than the product"
                                if cum < pred * 0.99 else "consistent with independence")
    mod = f(f"full_c{int(PRIMARY_CAPACITY * 100):02d}")
    if mod and cum:
        out["mod_added_flop_fraction"] = round(cum - mod, 4)
        out["mod_added_pct_of_cumulative"] = round(100.0 * (cum - mod) / cum, 2)
    return out


def _time_forwards(lm, ids, reps=6, **kw):
    t0 = time.perf_counter()
    for _ in range(reps):
        lm.forward_mod(ids, **kw)
    return round(1000.0 * (time.perf_counter() - t0) / reps, 3)


def aggregate(runs):
    """Per-row mean and cross-seed SD, so a gap can be read against seed noise."""
    by_seed = {}
    for r in runs:
        by_seed.setdefault(r["condition"], {})[r["seed"]] = r["rows"]
    out = {}
    for cond, seeds in by_seed.items():
        names = sorted(set.intersection(*[set(v) for v in seeds.values()]))
        agg = {}
        for name in names:
            vals = [seeds[s][name]["ce"] for s in sorted(seeds)]
            flops = [seeds[s][name]["flop_fraction"] for s in sorted(seeds)]
            depths = [seeds[s][name]["mean_exit_depth"] for s in sorted(seeds)]
            entry = {"ce_mean": round(st.mean(vals), 6),
                     "ce_sd": round(st.stdev(vals), 6) if len(vals) > 1 else 0.0,
                     "flop_fraction_mean": round(st.mean(flops), 4),
                     "mean_exit_depth_mean": round(st.mean(depths), 4),
                     "seeds": len(vals)}
            if "lts_plus_adaptive" in seeds[sorted(seeds)[0]]:
                base = [seeds[s]["lts_plus_adaptive"]["ce"] for s in sorted(seeds)]
                d = [v - b for v, b in zip(vals, base)]
                entry["paired_delta_vs_lts_plus_adaptive"] = round(st.mean(d), 6)
                if len(d) > 1:
                    sd = st.stdev(d)
                    half = T_CRIT_95.get(len(d), 2.0) * sd / (len(d) ** 0.5)
                    entry["paired_delta_ci95"] = [round(st.mean(d) - half, 6),
                                                  round(st.mean(d) + half, 6)]
            agg[name] = entry
        out[cond] = agg
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="P4_SHARED,P4_INDEP,P4_NOMOD")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="phase4_cumulative_mod.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(p2["config"])
    lang, tr, va = make_splits(cfg)
    val_ids, val_tgt, val_hard = va
    # a held-out calibration stream disjoint from the evaluation stream
    cal_ids, cal_hard = lang.stream(48, cfg["seq_len"], CAL_SEED)
    cal_ids, cal_tgt = cal_ids[:, :-1], cal_ids[:, 1:]

    runs, per_seed_extra = [], {}
    for name in args.conditions.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            tag = "_nomod" if name == "P4_NOMOD" else ""
            tag_name = "P4_SHARED" if name == "P4_NOMOD" else name
            path = os.path.join(HERE, "checkpoints", f"phase4_{tag_name}{tag}_seed{seed}.pt")
            if not os.path.exists(path):
                raise SystemExit(f"missing Phase-4 checkpoint: {path}")
            model, head, mod_routers, ck = load_phase4(path, cfg)
            lm = ModLM(model, head=head, mod_routers=mod_routers)
            almlm = AdaptiveLM(model, head)
            router = ck["cond"].get("router", "shared")
            attn = ck["cond"].get("attn", "dense")

            rows, tensors = {}, {}
            # anchor: the Phase-3 parent, so the fine-tune's own cost is visible next to
            # whatever MoD adds on top of it
            p3, h3, mr3, ck3 = load_phase4(os.path.join(OUT, "phase3", "checkpoints",
                                                        f"phase3_cumulative_seed{seed}.pt"), cfg)
            p3dense, _ = run_row(ModLM(p3, head=h3), val_ids, val_tgt, val_hard, exits=(6,),
                                 token_skip=False, capacity=None)
            p3lts, _ = run_row(ModLM(p3, head=h3), val_ids, val_tgt, val_hard, exits=EXITS,
                               token_skip=True, capacity=None)
            ref, ref_t = run_row(lm, val_ids, val_tgt, val_hard, exits=(6,),
                                 token_skip=False, capacity=None)
            ref_am = ref_t["am"]
            rows["dense_d6"] = ref
            tensors["dense_d6"] = ref_t

            # adaptive-depth threshold matched to the Phase-3 depth target (per row below
            # too, so every quality comparison is at matched mean depth)
            tau_cum, cal_depth = calibrate_tau(almlm, cal_ids, cal_tgt, "max_prob",
                                              MATCH_TARGET, token_skip=True)
            ctrl_cum = ThresholdController("max_prob", tau_cum)
            for label, cap, skip, ctrl, kw in (
                ("lts_only", None, True, None, {}),
                ("adaptive_only", None, False, ctrl_cum, {}),
                ("lts_plus_adaptive", None, True, ctrl_cum, {}),
                ("mod_only", PRIMARY_CAPACITY, False, None, {}),
                ("lts_plus_mod", PRIMARY_CAPACITY, True, None, {}),
            ):
                m, t = run_row(lm, val_ids, val_tgt, val_hard, capacity=cap, controller=ctrl,
                               token_skip=skip, router=router, attn_mode=attn,
                               ref_argmax=ref_am, **kw)
                rows[label], tensors[label] = m, t

            for cap in CAPACITIES:
                key = f"full_c{int(cap * 100):02d}"
                m, t = run_row(lm, val_ids, val_tgt, val_hard, capacity=cap,
                               controller=ctrl_cum, token_skip=True, router=router,
                               attn_mode=attn, ref_argmax=ref_am)
                rows[key], tensors[key] = m, t

            # ablations: the paper's second router, the paper's packed attention, and the
            # decode-time threshold that replaces top-k when sampling
            m, t_ind = run_row(lm, val_ids, val_tgt, val_hard, capacity=0.5, controller=ctrl_cum,
                               token_skip=True, router="indep", attn_mode=attn, ref_argmax=ref_am)
            rows["indep_router_c50"] = m
            # the ablation only means something if the second router actually decides
            # differently; record how differently, on the same candidates at the same capacity
            sh_sel, ind_sel = tensors["full_c50"]["selected"], t_ind["selected"]
            union = float((sh_sel | ind_sel).sum())
            inter = float((sh_sel & ind_sel).sum())
            cand_mask = tensors["full_c50"]["gate"]
            a = tensors["full_c50"]["score"][cand_mask].flatten()
            b = t_ind["score"][cand_mask].flatten()
            pear = 0.0
            if a.numel() > 2 and float(a.std()) > 1e-9 and float(b.std()) > 1e-9:
                pear = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
            router_disagreement = {
                "selection_disagreement": round(1.0 - inter / max(1.0, union), 4),
                "selection_overlap": round(inter / max(1.0, union), 4),
                "score_pearson_on_candidates": round(pear, 4),
            }
            m, _ = run_row(lm, val_ids, val_tgt, val_hard, capacity=0.5, controller=ctrl_cum,
                           token_skip=True, router=router, attn_mode="packed", ref_argmax=ref_am)
            rows["packed_attn_c50"] = m
            tau_mod, cap_at_tau = calibrate_mod_tau(lm, cal_ids, 0.5, router=router)
            agree = decode_agreement(lm, val_ids, 0.5, tau_mod, router=router)
            m, _ = run_row(lm, val_ids, val_tgt, val_hard, capacity=0.5, controller=ctrl_cum,
                           token_skip=True, router=router, attn_mode=attn,
                           selection="threshold", tau_mod=tau_mod, ref_argmax=ref_am)
            rows["decode_threshold_c50"] = {**m, "tau_mod": round(tau_mod, 5),
                                            "tau_calibrated_capacity": round(cap_at_tau, 4),
                                            "decode_agreement": agree}

            # where the wall clock went
            dense_ms = _time_forwards(lm, val_ids[:CHUNK], exits=(6,), token_skip=False)
            lts_ms = _time_forwards(lm, val_ids[:CHUNK], exits=EXITS, token_skip=True)
            full_ms = _time_forwards(lm, val_ids[:CHUNK], exits=EXITS, token_skip=True,
                                     capacity=PRIMARY_CAPACITY, controller=ctrl_cum,
                                     router=router, attn_mode=attn)
            prof = profile_routing(model, val_ids[:CHUNK], PRIMARY_CAPACITY, attn_mode=attn)
            overhead_ms = sum(v for k, v in prof.items() if k.endswith("_ms")
                              and k not in ("dense_block_ms",))
            per_seed_extra[(name, seed)] = {
                "timing_ms": {"dense_d6": dense_ms, "lts": lts_ms,
                              "full_c75": full_ms,
                              "mod_saved_ms": round(dense_ms - full_ms, 3),
                              "mod_saved_pct": round(100.0 * (dense_ms - full_ms) / dense_ms, 2),
                              "lts_saved_ms": round(dense_ms - lts_ms, 3),
                              "routing_overhead_ms": round(overhead_ms, 4),
                              # undefined when the row saved nothing: a ratio against a
                              # negative or zero saving is not a percentage of anything
                              "overhead_share_of_saving_pct": (round(
                                  100.0 * overhead_ms / (dense_ms - full_ms), 2)
                                  if dense_ms - full_ms > 1.0 else None),
                              "net_after_overhead_ms": round(dense_ms - full_ms - overhead_ms, 3)},
                "routing_profile": prof,
                "decode": {"tau_mod": round(tau_mod, 5), "tau_capacity": round(cap_at_tau, 4),
                           "agreement": agree},
                "pathologies": {
                    "lts_only": pathologies(tensors["lts_only"], 1.0),
                    "mod_only": pathologies(tensors["mod_only"], PRIMARY_CAPACITY),
                    "lts_plus_mod": pathologies(tensors["lts_plus_mod"], PRIMARY_CAPACITY),
                    "full_c75": pathologies(tensors["full_c75"], PRIMARY_CAPACITY),
                    "full_c25": pathologies(tensors["full_c25"], 0.25),
                },
                "parent_reference": {
                    "phase3_dense_d6_ce": p3dense["ce"],
                    "phase3_lts_ce": p3lts["ce"],
                    "phase3_lts_flop_fraction": p3lts["flop_fraction"],
                    "phase4_dense_d6_ce": ref["ce"],
                    "finetune_cost_ce": round(ref["ce"] - p3dense["ce"], 4),
                },
                "cumulative_tau": {"tau": round(tau_cum, 5),
                                   "calibrated_depth": round(cal_depth, 3),
                                   "target_depth": MATCH_TARGET},
                "interaction": interaction(rows),
                "router_disagreement": router_disagreement,
                "compute_accounting": {
                    "dense_flop_fraction": rows["dense_d6"]["flop_fraction"],
                    "params": int(sum(p.numel() for p in model.parameters())),
                    "mod_router_params": int(sum(p.numel() for p in mod_routers.parameters())),
                },
            }
            runs.append({"condition": name, "seed": seed, "router": router, "attn_mode": attn,
                         "checkpoint": os.path.relpath(path, OUT).replace("\\", "/"),
                         "train_capacity": ck.get("train_capacity"), "rows": rows})
            print(f"[run] {name} s{seed} dense {ref['ce']:.4f} full_c75 "
                  f"{rows['full_c75']['ce']:.4f} flops {rows['full_c75']['flop_fraction']:.3f}",
                  flush=True)

    doc = {
        "phase": 4,
        "title": "Mixture-of-Depths inside one cumulative execution mask",
        "label": LABEL,
        "label_note": ("Every number comes from a 6-layer d_model=128 proxy LM on a synthetic "
                       "vocabulary. The target model (LFM3) has no trainable checkpoint in this "
                       "repository, so this validates the algorithm, not the target model."),
        "routing_architecture": {
            "mask": "execute[b,l,t] = alive[b,t] AND layer_exec[b,l,t] AND mod_selected[b,l,t]",
            "primary_condition": "P4_SHARED — one probability, one projection",
            "shared_score": ("the Phase-2 LTS probability p_lts[b,t] (already computed for the "
                             "layer's own gate) ranks the LTS survivors; no second projection, no "
                             "second decision. MoD can only remove a block from a token the LTS "
                             "router already kept."),
            "capacity": ("top-k is per sequence and expert-choice: row b keeps "
                         "round(capacity * |candidates_b|) tokens, where candidates are the alive, "
                         "LTS-gated tokens at that block. Capacity is therefore a fraction of the "
                         "candidate set, not of the sequence."),
            "packed_path": ("selected tokens are gathered to [B,k,D], the block runs on that "
                            "rectangle once, and deltas scatter back; unselected tokens take a "
                            "zero delta, so they see exactly the parent's residual stream."),
            "short_conv_blocks": "the depthwise conv runs on the full sequence; only the FFN is packed",
            "attention": ("attn_mode=dense keeps the parent's key set (the full sequence) and packs "
                          "only the FFN — the training distribution the checkpoint was fine-tuned "
                          "in. attn_mode=packed is the paper's §3.1 restricted key set and is "
                          "reported as an ablation."),
            "decode": ("top-k is non-causal, so sampling uses a threshold on the same score, "
                       "calibrated by bisection to the trained capacity; decode_agreement reports "
                       "how many teacher-forced top-k decisions it reproduces."),
            "second_router_ablation": ("P4_INDEP is the paper's eq. 1: a scalar r = w^T x whose "
                                       "sigmoid multiplies the block output, i.e. two independent "
                                       "routers in series."),
        },
        "evaluation": {
            "stream": {"sequences": int(val_ids.shape[0]), "seq_len": int(val_ids.shape[1]),
                       "tokens": int(val_ids.numel()), "chunk": CHUNK},
            "calibration_stream_seed": CAL_SEED,
            "depth_target": MATCH_TARGET,
            "seeds": [int(s) for s in args.seeds.split(",")],
            "capacities": list(CAPACITIES),
            "train_capacity": PRIMARY_CAPACITY,
            "metric_notes": {
                "flop_fraction": "analytic routed/dense FLOPs (not a measurement)",
                "active_block_token_ratio": "tokens that ran a packed block per layer / T",
                "capacity_realised": "share of all layer slots that executed",
                "mod_selection_rate": "share of candidate slots MoD selected",
            },
        },
        "runs": runs,
        "seed_statistics": aggregate(runs),
        "per_seed_detail": {f"{k[0]}_s{k[1]}": v for k, v in per_seed_extra.items()},
        "limitations": [
            "proxy scale only (6 layers, d_model 128, synthetic vocab): attention is a small "
            "share of the forward, so packed savings are understated relative to a real LM",
            "CPU-only inference with Python dispatch: routing overhead is over-stated; the "
            "measured overhead is an upper bound that a fused kernel would reduce",
            "the MoD rows reuse the parent's fine-tune; no from-scratch MoD pretraining was run, "
            "so capacity is swept at inference from one trained capacity",
            "no punctuation class exists in the synthetic vocabulary, so the punctuation-only "
            "selection check is reported as not applicable rather than approximated",
            "the target model cannot be trained here; nothing here is a claim about LFM3",
        ],
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "threads": args.threads, "device": "cpu"},
    }
    path = os.path.join(HERE, args.out)
    json.dump(doc, open(path, "w", encoding="utf-8"), indent=2)
    print(f"[write] phase4/{args.out} ({len(runs)} runs)")

    csv_path = os.path.join(HERE, "phase4_cumulative_mod.csv")
    cols = ["condition", "seed", "row", "ce", "ce_hard", "ce_easy", "top1_pct",
            "mean_exit_depth", "active_layers_per_token", "flop_fraction",
            "active_block_token_ratio", "capacity_realised", "mod_selection_rate",
            "token_skip_rate", "ms_per_forward", "tok_per_s", "agreement_with_dense_d6_pct"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            for name, m in r["rows"].items():
                w.writerow({**{c: m.get(c) for c in cols if c in m},
                            "condition": r["condition"], "seed": r["seed"], "row": name})
    print(f"[write] phase4/phase4_cumulative_mod.csv")


if __name__ == "__main__":
    main()

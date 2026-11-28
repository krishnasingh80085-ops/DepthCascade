"""Phase 5 harness: ShortGPT layer removal on the cumulative Phase-4 model.

Protocol, in the order the brief asks for it and in the order this file runs it:

  1. profile   BI (dense and routed) + delta norm + intermediate-loss contribution + exit
               utility + LTS activation rate + MoD utilisation + continuation rate + final
               logit sensitivity + hard-token sensitivity + measured bypass cost
  2. rank      declared composite over the profile; BI-alone and bypass-alone rankings are
               reported beside it with their rank agreement
  3. remove    the weakest surviving layer, as a whole block
  4. recalibrate  exit set recomputed, exit heads re-mapped, confidence threshold re-bisected
               to the matched relative depth, routers optionally refreshed (kept only if
               held-out CE improves), then the paper's §4.6 post-train on a clone
  5. measure   dense row, cumulative row at capacity 0.75, speed, memory, exit distribution,
               skip rate, MoD active-token rate, intermediate PPL
  6. gate      five acceptance checks; a rejected removal ends the ladder (no aggressive jump)

Every stage is checkpointed, accepted or not, and each checkpoint is written with the numbers
it is supposed to reproduce, so the verifier can reload it instead of trusting the report.

Three stages maximum (one, then two, then a small third). Every number is CPU/measured on the
6-layer proxy; nothing here is a statement about LFM3.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics as st
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
for _p in (os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"),
           os.path.join(OUT, "phase3"), os.path.join(OUT, "phase4")):
    sys.path.insert(0, _p)

import shortgpt as sg  # noqa: E402
from adaptive import ExitHead, ThresholdController  # noqa: E402
from data import make_splits  # noqa: E402
from mod import ModLM  # noqa: E402
from routing import layer_flops  # noqa: E402
from run_phase4 import load_phase4, run_row  # noqa: E402

LABEL = sg.LABEL
CAPACITY = 0.75
CAL_SEED = 555003
PROFILE_SEED = 555777
MAX_STAGES = 3
CHUNK = 8


@torch.no_grad()
def intermediate_ce(model, ids, tgt, exits) -> dict:
    """Teacher-forced CE at every exit depth from ONE dense pass."""
    lg = model.forward(ids, exits=tuple(exits))["logits"]
    out = {}
    for d, l in lg.items():
        ce = F.cross_entropy(l.reshape(-1, l.shape[-1]).float(), tgt.reshape(-1),
                             reduction="none").view(tgt.shape)
        out[int(d)] = round(float(ce.mean()), 6)
    return out


@torch.no_grad()
def exit_path_consistent(model, ids, exits) -> bool:
    """Does reading one exit give the same logits as reading all of them?"""
    ids = ids[:2]
    full = model.forward(ids, exits=tuple(exits))["logits"]
    return all(torch.equal(model.forward(ids, exits=(d,))["logits"][d], full[d])
               for d in exits)


def profile_stack(model, head, cfg, pids, ptgt, phard, cal_ids, cal_tgt, tau, base) -> list:
    """Full sensitivity profile of one stack, including measured bypass cost per layer."""
    exits = tuple(cfg["exits"])
    prof = sg.bi_profile(model, head, pids, ptgt, ThresholdController("max_prob", tau),
                         CAPACITY, exits)
    # measured bypass cost: delete the layer, re-scope the metadata, recalibrate, measure
    for i, p in enumerate(prof):
        pruned = sg.build_pruned(cfg, model, head, [i])
        cal = sg.calibrate_stack(pruned["model"], pruned["head"], cal_ids, cal_tgt,
                                 pruned["cfg"], pruned["exits"])
        row = sg.eval_stack(pruned["model"], pruned["head"], pids, ptgt, phard, pruned["cfg"],
                            capacity=CAPACITY, tau=cal["tau"], exits=pruned["exits"])
        p["bypass_ce_cumulative"] = round(row["cumulative"]["ce"] - base["cumulative_ce"], 6)
        p["bypass_ce_dense"] = round(row["dense"]["ce"] - base["dense_ce"], 6)
        p["bypass_exits"] = list(pruned["exits"])
        p["bypass_depth"] = pruned["depth"]
        p["bypass_params"] = pruned["params"]
        p["bypass_tau"] = cal["tau"]
        p["logit_sensitivity"] = p["bypass_ce_cumulative"]
        p["hard_token_sensitivity"] = round(row["cumulative"]["ce_hard"] - base["ce_hard"], 6)
    return prof


def measure_stack(model, head, cfg, ids, tgt, hard, tau) -> dict:
    """Every benchmark quantity for one stack, all measured through the packed forward."""
    exits = tuple(cfg["exits"])
    lm = ModLM(model, head=head, mod_routers=None)
    dense, ref = run_row(lm, ids, tgt, hard, exits=(exits[-1],), token_skip=False,
                         capacity=None, router="shared", attn_mode="dense")
    cum, _ = run_row(lm, ids, tgt, hard, capacity=CAPACITY,
                     controller=ThresholdController("max_prob", tau), token_skip=True,
                     router="shared", attn_mode="dense", exits=exits,
                     ref_argmax=ref["am"])
    inter = intermediate_ce(model, ids, tgt, exits)
    params = int(sum(p.numel() for p in model.parameters()) + head.param_count())
    ordered = all(inter[exits[i]] >= inter[exits[i + 1]] - 1e-6
                  for i in range(len(exits) - 1))
    spec = {
        "exits": list(exits),
        "exits_strictly_increasing": all(exits[i] < exits[i + 1] for i in range(len(exits) - 1)),
        "final_exit_is_depth": exits[-1] == cfg["n_layers"],
        "has_early_exit": len(exits) >= 2,
        "intermediate_ordered": bool(ordered),
        "exit_paths_consistent": bool(exit_path_consistent(model, ids, exits)),
        "intermediate_ce": inter,
        "intermediate_ppl": {d: round(float(torch.tensor(v).exp()), 4) for d, v in inter.items()},
    }
    flops = round(float(cum["flop_fraction"]) * dense_flops_per_token(model, ids.shape[1]), 2)
    return {"dense": dense, "cumulative": cum, "speculation": spec, "params": params,
            "flops_per_token": flops,
            "model_bytes_mib": round(params * 4 / 1048576, 4),
            "rss_mib": sg.rss_mib(), "rss_peak_mib": sg.rss_mib(peak=True),
            "latency_ms_per_token": round(cum["ms_per_forward"] / (CHUNK * ids.shape[1]), 5),
            "depth": cfg["n_layers"], "exits": list(exits)}


def dense_flops_per_token(model, seq: int) -> float:
    """Analytic FLOPs for one token through every block — the deterministic speed quantity."""
    # SwiGLU.gate maps d_model -> hidden; down maps hidden -> d_model, so `gate.out_features` is
    # the FFN width and `down.out_features` is not (first version used the latter and reported a
    # third of the real FFN cost)
    ffn = int(getattr(model.blocks[0].ffn.gate, "out_features", 384))
    return float(sum(layer_flops(model.d_model, ffn, seq, blk.kind, False)
                     for blk in model.blocks))


def base_of(m: dict) -> dict:
    """The reference shape a stage is compared against (a stack's own baseline row)."""
    return {"cumulative_ce": m["cumulative"]["ce"], "dense_ce": m["dense"]["ce"],
            "tok_per_s": m["cumulative"]["tok_per_s"],
            "token_skip_rate": m["cumulative"]["token_skip_rate"],
            "params": m["params"], "model_bytes_mib": m["model_bytes_mib"],
            "flops_per_token": m["flops_per_token"],
            "rss_mib": m["rss_mib"], "rss_isolated_mib": m.get("rss_isolated_mib")}


def stage_snapshot(m: dict, parent: dict) -> dict:
    """Flatten one stack's measurement into the row shape the gate and the tables use."""
    c, d = m["cumulative"], m["dense"]
    return {
        "depth": m["depth"], "params": m["params"], "exits": m["exits"],
        "dense_ce": d["ce"], "dense_ppl": d["ppl"],
        "cumulative_ce": c["ce"], "cumulative_ppl": c["ppl"],
        "top1_pct": c["top1_pct"],
        "tok_per_s": c["tok_per_s"], "ms_per_forward": c["ms_per_forward"],
        "latency_ms_per_token": m["latency_ms_per_token"],
        "active_layers_per_token": c["active_layers_per_token"],
        "exit_hist_pct": c["exit_hist_pct"], "mean_exit_depth": c["mean_exit_depth"],
        "token_skip_rate": c["token_skip_rate"],
        "mod_active_token_ratio": c["active_block_token_ratio"],
        "mod_selection_rate": c["mod_selection_rate"],
        "flop_fraction": c["flop_fraction"],
        "flops_per_token": m["flops_per_token"],
        "ce_hard": c["ce_hard"], "ce_easy": c["ce_easy"],
        "rss_mib": m["rss_mib"], "rss_peak_mib": m["rss_peak_mib"],
        "rss_isolated_mib": m.get("rss_isolated_mib"),
        "model_bytes_mib": m["model_bytes_mib"],
        "speculation": m["speculation"],
        "quality_delta_vs_parent": round(c["ce"] - parent["cumulative_ce"], 6),
        "dense_delta_vs_parent": round(d["ce"] - parent["dense_ce"], 6),
        "params_delta_pct": round(100.0 * (m["params"] - parent["params"]) / parent["params"], 3),
        "parent_cumulative_ce": parent["cumulative_ce"],
        "parent_tok_per_s": parent["tok_per_s"],
        "parent_token_skip_rate": parent["token_skip_rate"],
        "parent_params": parent["params"],
        "parent_model_bytes_mib": parent["model_bytes_mib"],
        "parent_flops_per_token": parent["flops_per_token"],
        "parent_rss_mib": parent["rss_mib"],
        "parent_rss_isolated_mib": parent.get("rss_isolated_mib"),
    }


def mean_rows(rows: list) -> dict:
    """Per-key mean over seeds; dicts of scalars are averaged, lists/bools are all()-ed."""
    out = {}
    for k, v in rows[0].items():
        vals = [r[k] for r in rows]
        if isinstance(v, dict):
            flat = [x for d in vals for x in d.values()]
            out[k] = (mean_rows(vals) if all(isinstance(x, (int, float, bool)) for x in flat)
                      else vals[0])
        elif isinstance(v, bool):
            out[k] = all(vals)
        elif isinstance(v, (int, float)) and v is not None:
            out[k] = round(float(st.fmean([x for x in vals if x is not None])), 6)
        else:
            out[k] = v
    return out


def main():
    global MAX_STAGES
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--stages", type=int, default=MAX_STAGES)
    ap.add_argument("--out", default="phase5_cumulative_shortgpt.json")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    MAX_STAGES = args.stages
    seeds = [int(s) for s in args.seeds.split(",")]
    torch.set_num_threads(4)

    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg0 = dict(p2["config"])
    lang, _, va = make_splits(cfg0)
    ids, tgt, hard = va
    pids_all, phard = lang.stream(48, cfg0["seq_len"], PROFILE_SEED)
    pids, ptgt = pids_all[:, :-1], pids_all[:, 1:]
    cal_ids_all, _ = lang.stream(48, cfg0["seq_len"], CAL_SEED)
    cal_ids, cal_tgt = cal_ids_all[:, :-1], cal_ids_all[:, 1:]
    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)

    # ---------------------------------------------------------------- parent (Phase 4)
    stacks, ref = {}, {}
    for s in seeds:
        path = os.path.join(OUT, "phase4", "checkpoints", f"phase4_P4_SHARED_seed{s}.pt")
        model, head, _mod_routers, ck = load_phase4(path, cfg0)
        cfg = dict(cfg0, n_layers=model.n_layers, exits=list(ck["config"]["exits"]))
        tau = sg.calibrate_stack(model, head, cal_ids, cal_tgt, cfg, cfg["exits"])["tau"]
        m = dict(measure_stack(model, head, cfg, ids, tgt, hard, tau), tau=tau)
        probe = sg.isolated_rss("parent", path)
        m["rss_isolated_mib"] = (probe or {}).get("rss_after_forward_mib")
        stacks[s] = {"model": model, "head": head, "cfg": cfg, "tau": tau,
                     "chain": {i: i for i in range(model.n_layers)}, "m": m}
        ref[s] = stage_snapshot(m, base_of(m))
        print(f"[parent s{s}] depth {m['depth']} dense {m['dense']['ce']:.4f} "
              f"cum {m['cumulative']['ce']:.4f} tok/s {m['cumulative']['tok_per_s']:.0f} "
              f"params {m['params']} rss {m['rss_mib']} MiB tau {tau}")

    parent_agg = mean_rows([ref[s] for s in seeds])
    profiles, stages, accepted = [], [], []

    for stage in range(1, MAX_STAGES + 1):
        # ------------------------------------------------------------ 1-2. profile + rank
        per_seed_prof = {}
        for s in seeds:
            stk = stacks[s]
            snap = {"cumulative_ce": stk["m"]["cumulative"]["ce"],
                    "dense_ce": stk["m"]["dense"]["ce"],
                    "ce_hard": stk["m"]["cumulative"]["ce_hard"]}
            per_seed_prof[s] = profile_stack(stk["model"], stk["head"], stk["cfg"], pids,
                                             ptgt, phard, cal_ids, cal_tgt, stk["tau"], snap)

        keys = [k for k in per_seed_prof[seeds[0]][0]
                if isinstance(per_seed_prof[seeds[0]][0][k], (int, float))
                and not k.startswith("_") and k != "depth"]
        mean_prof = []
        for i in range(len(per_seed_prof[seeds[0]])):
            row = {"depth": per_seed_prof[seeds[0]][i]["depth"],
                   "kind": per_seed_prof[seeds[0]][i]["kind"]}
            for k in keys:
                vals = [per_seed_prof[s][i][k] for s in seeds]
                row[k] = round(float(st.fmean(vals)), 6)
                row[k + "_sd"] = round(float(st.stdev(vals)), 6) if len(vals) > 1 else 0.0
            row["current_index"] = i
            mean_prof.append(row)

        comp = sg.composite_scores(mean_prof)
        bi_rank = sg.ranks([p["bi_dense"] for p in mean_prof])
        by_rank = sg.ranks([p["bypass_ce_cumulative"] for p in mean_prof])
        cmp_rank = sg.ranks(comp)
        for i, p in enumerate(mean_prof):
            p["composite"] = comp[i]
            p["rank_composite"] = cmp_rank[i]
            p["rank_bi"] = bi_rank[i]
            p["rank_bypass"] = by_rank[i]
        agreement = {
            "spearman_composite_vs_bi": sg.spearman(comp, [p["bi_dense"] for p in mean_prof]),
            "spearman_composite_vs_bypass": sg.spearman(
                comp, [p["bypass_ce_cumulative"] for p in mean_prof]),
            "per_seed_top_choice": {s: sg.ranks(sg.composite_scores(per_seed_prof[s]))[0]
                                    for s in seeds},
            "note": ("BI alone and measured bypass cost are both reported; the composite is the "
                     "declared weighting and the removal order follows it, not BI"),
        }
        cand = int(min(range(len(mean_prof)), key=lambda i: (cmp_rank[i], i)))
        profiles.append({"stage": stage, "depth_now": stacks[seeds[0]]["cfg"]["n_layers"],
                         "layers": mean_prof, "agreement": agreement,
                         "candidate_current_index": cand,
                         "candidate_original_index": stacks[seeds[0]]["chain"][cand],
                         "candidate_kind": mean_prof[cand]["kind"]})
        print(f"[stage {stage}] depth {stacks[seeds[0]]['cfg']['n_layers']} candidate block "
              f"{stacks[seeds[0]]['chain'][cand]} ({mean_prof[cand]['kind']}) "
              f"composite {comp[cand]:.3f} rank_by_bi {bi_rank[cand]} "
              f"rank_by_bypass {by_rank[cand]}")

        # ------------------------------------------------------- 3-5. remove, recalibrate, measure
        rows = []
        for s in seeds:
            stk = stacks[s]
            pruned = sg.build_pruned(stk["cfg"], stk["model"], stk["head"], [cand])
            cal = sg.calibrate_stack(pruned["model"], pruned["head"], cal_ids, cal_tgt,
                                     pruned["cfg"], pruned["exits"])
            m0 = dict(measure_stack(pruned["model"], pruned["head"], pruned["cfg"], ids, tgt,
                                    hard, cal["tau"]), tau=cal["tau"])
            # router refresh: kept only if held-out CE improves, and the weights are ROLLED
            # BACK when it is rejected (saving refreshed weights while recording the
            # pre-refresh numbers produced a checkpoint that did not reproduce its artifact)
            before = m0["cumulative"]["ce"]
            pre_refresh = {k: v.detach().clone() for k, v in pruned["model"].state_dict().items()}
            refresh = dict(sg.router_refresh(pruned["model"], pruned["cfg"],
                                             {"train": (None, None), "on_the_fly_lang": lang},
                                             seed=s + 100 * stage))
            m1 = dict(measure_stack(pruned["model"], pruned["head"], pruned["cfg"], ids, tgt,
                                    hard, cal["tau"]), tau=cal["tau"])
            refresh.update(ce_before=before, ce_after=m1["cumulative"]["ce"],
                           kept=bool(m1["cumulative"]["ce"] < before - 1e-6))
            if refresh["kept"]:
                m = m1
            else:
                pruned["model"].load_state_dict(pre_refresh, strict=True)
                m = m0

            # post-train (paper §4.6) on a CLONE: the ladder keeps its geometry, and a recovery
            # experiment cannot change which layer the next stage removes
            pt_model = sg.PrunedRoutedLM(pruned["cfg"], pruned["kinds"])
            pt_model.load_state_dict(pruned["model"].state_dict(), strict=True)
            pt_head = ExitHead(pruned["cfg"]["d_model"], tuple(pruned["exits"]))
            pt_head.load_state_dict(pruned["head"].state_dict(), strict=True)
            pt_stats = sg.post_train(pt_model, pruned["cfg"],
                                     {"train": (None, None), "on_the_fly_lang": lang},
                                     seed=s + 7000 + 100 * stage)
            m_pt = dict(measure_stack(pt_model, pt_head, pruned["cfg"], ids, tgt, hard,
                                      cal["tau"]), tau=cal["tau"])
            post = dict(pt_stats, ce_before=m["cumulative"]["ce"],
                        ce_after=m_pt["cumulative"]["ce"],
                        dense_after=m_pt["dense"]["ce"],
                        tok_per_s_after=m_pt["cumulative"]["tok_per_s"],
                        flop_fraction_after=m_pt["cumulative"]["flop_fraction"],
                        kept=bool(m_pt["cumulative"]["ce"] < m["cumulative"]["ce"] - 1e-6))

            keep_idx = [i for i in range(stk["cfg"]["n_layers"]) if i != cand]
            new_chain = {new_i: stk["chain"][old_i] for new_i, old_i in enumerate(keep_idx)}
            snap = stage_snapshot(m, ref[s])
            snap.update(seed=s, tau=cal["tau"], calibrated_depth=cal["calibrated_depth"],
                        target_depth=cal["target_depth"], refresh=refresh, post_train=post)
            rows.append((snap, m, pruned, new_chain, pt_model, pt_head, m_pt))

        # isolated RSS: every stack is loaded from a checkpoint in a fresh interpreter and
        # measured the same way, so the memory gate compares like with like
        for snap, m, pruned, new_chain, pt_model, pt_head, m_pt in rows:
            tmp = os.path.join(HERE, "checkpoints", f"_probe_s{stage}_{snap['seed']}.pt")
            torch.save({"config": pruned["cfg"], "kinds": list(pruned["kinds"]),
                        "exits": list(pruned["exits"]), "seed": snap["seed"],
                        "state_dict": pruned["model"].state_dict(),
                        "head_state_dict": pruned["head"].state_dict()}, tmp)
            probe = sg.isolated_rss("pruned", tmp)
            os.remove(tmp)
            # both the row and the measurement record carry it: the final stack's rows are
            # rebuilt from `m` for the declared checkpoint, so a row-only value would read null
            m["rss_isolated_mib"] = (probe or {}).get("rss_after_forward_mib")
            snap["rss_isolated_mib"] = m["rss_isolated_mib"]

        agg = mean_rows([r[0] for r in rows])
        g = sg.gate(agg)
        stage_rec = {
            "stage": stage,
            "name": f"P5_D{rows[0][0]['depth']}",
            "depth": rows[0][0]["depth"],
            "removed_current_index": cand,
            "removed_original_indices": [profiles[-1]["candidate_original_index"]],
            "removed_kind": profiles[-1]["candidate_kind"],
            "removed_composite_rank": 1,
            "removed_rank_by_bi": mean_prof[cand]["rank_bi"],
            "removed_rank_by_bypass": mean_prof[cand]["rank_bypass"],
            "removed_bi_dense": mean_prof[cand]["bi_dense"],
            "removed_bypass_ce": mean_prof[cand]["bypass_ce_cumulative"],
            "exits_after": rows[0][0]["exits"],
            "index_map_after": {str(k): v for k, v in rows[0][3].items()},
            "dropped_exit_heads": rows[0][2]["dropped_exit_heads"],
            "tau_after": round(float(st.fmean([r[0]["tau"] for r in rows])), 6),
            "target_depth": rows[0][0]["target_depth"],
            "measurements": [r[0] for r in rows],
            "aggregate": agg,
            "gate": g,
            "accepted": g["accepted"],
            "post_train": {
                "mean_ce_before": round(float(st.fmean([r[0]["post_train"]["ce_before"]
                                                        for r in rows])), 6),
                "mean_ce_after": round(float(st.fmean([r[0]["post_train"]["ce_after"]
                                                       for r in rows])), 6),
                "mean_dense_after": round(float(st.fmean([r[0]["post_train"]["dense_after"]
                                                          for r in rows])), 6),
                "kept_per_seed": [bool(r[0]["post_train"]["kept"]) for r in rows],
                "steps": rows[0][0]["post_train"]["steps"],
                "lr": rows[0][0]["post_train"]["lr"],
                "trainable": rows[0][0]["post_train"]["trainable"],
                "ce_delta": round(float(st.fmean([r[0]["post_train"]["ce_after"]
                                                  - r[0]["post_train"]["ce_before"]
                                                  for r in rows])), 6),
            },
        }
        stages.append(stage_rec)

        # ---------------------------------------------------------------- 6. checkpoint every stage
        for snap, m, pruned, new_chain, pt_model, pt_head, m_pt in rows:
            base = {
                "config": pruned["cfg"], "seed": snap["seed"], "depth": pruned["depth"],
                "exits": list(pruned["exits"]), "kinds": list(pruned["kinds"]),
                "removed_original_indices": stage_rec["removed_original_indices"],
                "index_map": {str(k): v for k, v in new_chain.items()},
                "refresh_applied": bool(snap["refresh"]["kept"]),
                "accepted": bool(stage_rec["accepted"]),
                "calibration": {"tau": snap["tau"], "target_depth": snap["target_depth"],
                                "calibrated_depth": snap["calibrated_depth"]},
                "label": LABEL,
            }
            ck = dict(base, state_dict=pruned["model"].state_dict(),
                      head_state_dict=pruned["head"].state_dict(),
                      measured={"dense_ce": snap["dense_ce"],
                                "cumulative_c75_ce": snap["cumulative_ce"],
                                "tok_per_s": snap["tok_per_s"]})
            path = os.path.join(HERE, "checkpoints",
                                f"phase5_d{pruned['depth']}_seed{snap['seed']}.pt")
            if not args.no_save:
                torch.save(ck, path)
            snap["checkpoint"] = os.path.relpath(path, OUT).replace("\\", "/")
            if snap["post_train"]["kept"]:
                pt_path = os.path.join(HERE, "checkpoints",
                                       f"phase5_d{pruned['depth']}_posttrain_seed{snap['seed']}.pt")
                if not args.no_save:
                    torch.save(dict(base, state_dict=pt_model.state_dict(),
                                    head_state_dict=pt_head.state_dict(),
                                    post_train={"steps": snap["post_train"]["steps"],
                                                "lr": snap["post_train"]["lr"]},
                                    measured={"dense_ce": snap["post_train"]["dense_after"],
                                              "cumulative_c75_ce": snap["post_train"]["ce_after"],
                                              "tok_per_s": snap["post_train"]["tok_per_s_after"]}),
                               pt_path)
                snap["post_train_checkpoint"] = os.path.relpath(pt_path, OUT).replace("\\", "/")
            else:
                snap["post_train_checkpoint"] = None

        print(f"[stage {stage}] {stage_rec['name']} cum {agg['cumulative_ce']:.4f} "
              f"(Δ {agg['quality_delta_vs_parent']:+.4f}) dense {agg['dense_ce']:.4f} "
              f"tok/s {agg['tok_per_s']:.0f} rss {agg['rss_isolated_mib']} MiB "
              f"post-train {stage_rec['post_train']['ce_delta']:+.4f} "
              f"gate {g['checks']} accepted {g['accepted']}")
        if not g["accepted"]:
            print(f"[stage {stage}] rejected — ladder stops here")
            break

        for snap, m, pruned, new_chain, pt_model, pt_head, m_pt in rows:
            stacks[snap["seed"]] = {"model": pruned["model"], "head": pruned["head"],
                                    "cfg": pruned["cfg"], "tau": snap["tau"],
                                    "chain": new_chain, "m": m}
        accepted.append(stage_rec)

    final = accepted[-1]["name"] if accepted else "P5_D6_parent_unpruned"
    final_depth = accepted[-1]["depth"] if accepted else stacks[seeds[0]]["cfg"]["n_layers"]
    final_rows = [stage_snapshot(stacks[s]["m"], ref[s]) for s in seeds]
    final_agg = mean_rows(final_rows)

    parent_ref = json.load(open(os.path.join(OUT, "phase4", "phase4_cumulative_mod.json"),
                                encoding="utf-8"))
    dense_ref = None
    try:
        dense_ref = st.fmean([v["parent_reference"]["phase3_dense_d6_ce"]
                              for v in parent_ref["per_seed_detail"].values()])
    except Exception:
        dense_ref = None

    doc = {
        "phase": "PHASE5_STRUCTURAL_REDUNDANCY_REMOVAL",
        "title": "ShortGPT structural pruning of the cumulative model",
        "label": LABEL,
        "label_note": ("6-layer, d_model 128 proxy on a synthetic language; the target model has "
                       "no trainable checkpoint here, so this validates the algorithm, not LFM3"),
        "contract": ["LayerSkip", "Learning-to-Skip", "Adaptive depth", "CALM confidence",
                     "Mixture-of-Depths", "ShortGPT layer removal"],
        "mechanism": {
            "block_influence": "BI_i = 1 - E[cos(X_i, X_{i+1})] measured on a held-out stream",
            "contexts": ["dense stack",
                         "cumulative policy (LTS gate + adaptive depth + MoD 0.75)"],
            "calibration_stream_seed": CAL_SEED,
            "profile_stream_seed": PROFILE_SEED,
            "composite_weights": sg.COMPOSITE_WEIGHTS,
            "composite_normalisation": "per-signal z-score across the surviving layers, then the "
                                       "declared weighted sum; larger = more important",
            "removal_rule": "lowest composite score first (rank 1), one whole block per stage",
            "not_bi_alone": ("BI-alone and measured-bypass-alone rankings are reported with their "
                             "rank agreement; the composite is what orders removals"),
            "exit_remap_rule": ("exit depths below the new height survive and the deepest exit moves "
                                "to the new final layer, because a token that never exits must still "
                                "get logits from the last block"),
            "depth_target_rule": "mean exit depth is matched as a FRACTION of stack depth (3.5/6)",
            "capacity": CAPACITY,
            "post_train": ("the paper's §4.6 recovery step, run on a clone of each stage: 300 steps, "
                           "lr 1.5e-4, whole surviving stack trainable, kept only if held-out CE "
                           "improves"),
            "memory_instrument": "process RSS via GetProcessMemoryInfo (Windows) or "
                                 "/proc/self/statm; no third-party dependency",
        },
        "parent": {
            "name": "Phase-4 cumulative (P4_SHARED)",
            "checkpoints": [f"phase4/checkpoints/phase4_P4_SHARED_seed{s}.pt" for s in seeds],
            "depth": parent_agg["depth"], "params": parent_agg["params"],
            "dense_ce": parent_agg["dense_ce"], "cumulative_ce": parent_agg["cumulative_ce"],
            "tok_per_s": parent_agg["tok_per_s"], "rss_mib": parent_agg["rss_mib"],
            "rss_isolated_mib": parent_agg.get("rss_isolated_mib"),
            "flops_per_token": parent_agg["flops_per_token"],
            "per_seed": ref,
            "dense_6layer_baseline_ce": round(float(dense_ref), 6) if dense_ref else None,
        },
        "profiles": profiles,
        "stages": stages,
        "accepted_stages": [s["name"] for s in accepted],
        "final": {"name": final, "depth": final_depth, "aggregate": final_agg,
                  "per_seed": final_rows,
                  "delta_vs_parent": {
                      "cumulative_ce": round(final_agg["cumulative_ce"]
                                             - parent_agg["cumulative_ce"], 6),
                      "dense_ce": round(final_agg["dense_ce"] - parent_agg["dense_ce"], 6),
                      "params_pct": round(100.0 * (final_agg["params"] - parent_agg["params"])
                                          / parent_agg["params"], 3),
                      "flops_pct": round(100.0 * (final_agg["flops_per_token"]
                                                  - parent_agg["flops_per_token"])
                                          / parent_agg["flops_per_token"], 3),
                      "tok_per_s_pct": round(100.0 * (final_agg["tok_per_s"]
                                                      - parent_agg["tok_per_s"])
                                             / parent_agg["tok_per_s"], 3)}},
        "quality_bar_nats": sg.QUALITY_BAR_NATS,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "threads": 4, "device": "cpu"},
        "limitations": [
            "proxy scale only: 4 seeds, 6-layer stack, synthetic vocabulary — a 6-layer model has "
            "little depth redundancy to spare, so the ladder stops early by design rather than by "
            "accident",
            "post-train is 300 steps at 1.5e-4 on the same synthetic stream, not the paper's full "
            "replacement+retrain budget; it measures direction, not the best achievable recovery",
            "the paper prunes ~25% of a 32-40 layer model; this stack is at most 3 blocks and the "
            "brief asks for the safe direction, so 1-2 removals is the meaningful range",
            "packed MoD attention and speculative decoding are not exercised at depth 5/4; only the "
            "dense-attention MoD path the parent was fine-tuned with",
            "no GPU: tok/s is CPU wall clock with Python dispatch, so the speed column understates a "
            "fused deployment and is reported as measured",
        ],
    }

    json.dump(doc, open(os.path.join(OUT, args.out), "w", encoding="utf-8"), indent=2)
    print(f"[write] {args.out} ({len(stages)} stages, {len(accepted)} accepted)")


if __name__ == "__main__":
    main()

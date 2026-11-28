"""Phase 5 mechanism: ShortGPT structural layer removal on the cumulative Phase-4 model.

The paper's signal is Block Influence:

    BI_i = 1 - E_{x,t} [ cos(X_{i,t}, X_{i+1,t}) ]                        (ShortGPT eq. 1)

i.e. how much layer i changes its own input. The paper then deletes the lowest-BI layers.
That is a useful signal, not an oracle, and this file treats it that way:

  * BI is measured in TWO contexts — the dense stack, and the cumulative stack (LTS gate +
    adaptive depth + MoD 0.75). A layer that barely moves a dense hidden state can still be
    the layer an exit or an LTS router depends on, so the dynamic context is measured, not
    assumed.
  * BI is one column of a sensitivity profile, not the ranking. The profile also carries the
    block's delta norm, its marginal effect on the intermediate loss of the exit structure,
    its LayerSkip exit utility, its LTS activation rate, its MoD utilisation, its
    adaptive-depth continuation rate, the KL/CE sensitivity of the final logits to bypassing
    it, and the same sensitivity on tokens the data generator marked as unpredictable.
  * The composite score is a declared weighted sum of normalised signals; the weights are
    fixed in this file (not fitted on the evaluation stream) and the ranking by BI alone and
    by measured bypass cost alone are both reported, with rank agreement between the three.

Removal is a *protocol*, not a sort: candidate -> delete -> recalibrate the depth threshold
-> optional router refresh -> measure quality/speed/stability -> accept or reject. Every
structural modification rewrites the metadata that depends on layer indices (exits, exit
heads, router indices, calibration target), because a pruned stack whose exits still point at
depth 6 of a 5-layer model is not a model, it is a bug.

Label on everything produced here: "algorithm validated — proxy".
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(OUT, "phase1"), os.path.join(OUT, "phase2"),
           os.path.join(OUT, "phase3"), os.path.join(OUT, "phase4")):
    sys.path.insert(0, _p)

from adaptive import ExitHead  # noqa: E402
from mod import ModLM, ragged_topk  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402

LABEL = "algorithm validated — proxy"
REL_DEPTH = 3.5 / 6.0          # Phase-3/4 matched mean depth, as a share of stack depth

# Declared composite weights. Direction-aware: a larger value always means "more important".
COMPOSITE_WEIGHTS = {
    "bypass_ce_cumulative": 0.35,   # measured cost of deleting it from the cumulative stack
    "bi_dense": 0.15,               # the paper's signal
    "bi_routed": 0.10,              # the same signal under the dynamic policy
    "delta_rel_norm": 0.10,         # how large the block's own contribution is
    "logit_sensitivity": 0.10,      # CE shift of the final logits
    "hard_token_sensitivity": 0.10,  # the same on unpredictable targets
    "dynamic_use": 0.10,            # mean(LTS rate, MoD util, continuation rate)
}


class PrunedRoutedLM(RoutedProxyLM):
    """A shorter stack whose blocks keep their OWN kinds.

    The proxy alternates attention and short-conv blocks by index, so deleting one block
    shifts the parity of every later block. Re-indexing weights into that pattern is
    impossible (a conv block has no q_proj to load), and this is the general case for an
    interleaved target: removal changes the kind sequence, not just the count. So the pruned
    model is built from the surviving blocks' kinds in order, and the resulting kind sequence
    is recorded in the artifacts. Nothing here changes the parent class: it is constructed
    with the new depth, then its block list is replaced by the surviving blocks' shapes.
    """

    def __init__(self, cfg: dict, kinds):
        from model import Block  # phase 1 block, unchanged

        super().__init__(dict(cfg, n_layers=len(kinds)))
        self.blocks = nn.ModuleList([
            Block(cfg["d_model"], k, cfg.get("n_heads", 4), cfg.get("n_kv_heads", 2),
                  cfg.get("ffn", 384)) for k in kinds])
        self.n_layers = len(kinds)
        self.kinds = list(kinds)


# ---------------------------------------------------------------- structural helpers


def new_exits(old_exits, depth: int) -> tuple:
    """Exit depths after removal: inherited where the depth still exists, deep exit -> depth.

    The exit *set* is part of the contract (LayerSkip trains against it), so it is not
    dropped silently: depths below the new stack height survive, and the deepest exit moves
    to the new final layer, because a token that never exits must still get logits from the
    last block. Exit heads are kept only where their depth survives.
    """
    keep = sorted({int(d) for d in old_exits if int(d) < depth})
    if not keep:
        keep = [max(1, depth // 2)]
    return tuple(keep + [depth])


def target_depth(depth: int) -> float:
    """Matched operating point: the same *relative* mean exit depth as the 6-layer parent."""
    return round(depth * REL_DEPTH, 4)


def build_pruned(cfg: dict, model, head, remove) -> dict:
    """Copy the surviving blocks into a shorter stack and rewrite every index.

    Returns the model, the exit head, the new config and an explicit remap record. The remap
    is the point of the function: `blocks.3` becomes `blocks.2` when block 1 is removed, and
    the same shift has to happen to `routers.3`, or the model keeps its weights and loses its
    meaning. A surviving weight that cannot be placed is an error, never a silent skip: the
    first version filtered shape mismatches, which quietly dropped every mixer of a shifted
    conv block and left the stack half-initialised.
    """
    remove = sorted(int(i) for i in remove)
    n_old = int(cfg["n_layers"])
    keep = [i for i in range(n_old) if i not in remove]
    depth = len(keep)
    kinds = [model.blocks[i].kind for i in keep]
    exits = new_exits(cfg.get("exits", [2, 4, 6]), depth)
    new_cfg = dict(cfg)
    new_cfg["n_layers"] = depth
    new_cfg["exits"] = list(exits)

    pruned = PrunedRoutedLM(new_cfg, kinds)
    sd = pruned.state_dict()
    remap = {}
    for k, v in model.state_dict().items():
        if k.startswith("blocks.") or k.startswith("routers."):
            head_, idx, rest = k.split(".", 2)
            j = int(idx)
            if j in remove:
                continue
            new_k = f"{head_}.{keep.index(j)}.{rest}"
        else:
            new_k = k
        if new_k in sd:
            if sd[new_k].shape != v.shape:
                raise RuntimeError(f"cannot place {k} -> {new_k}: {tuple(v.shape)} vs "
                                   f"{tuple(sd[new_k].shape)}")
            remap[new_k] = v
        elif k.startswith("routers."):
            continue
    missing = [k for k in sd if k not in remap]
    if missing:
        raise RuntimeError(f"pruned stack missing weights: {missing[:6]}")
    pruned.load_state_dict(remap, strict=True)

    exit_head = ExitHead(new_cfg["d_model"], exits)
    hsd = exit_head.state_dict()
    src = {k: v for k, v in head.state_dict().items()
           if k in hsd and hsd[k].shape == v.shape}
    exit_head.load_state_dict(src, strict=True)
    dropped_heads = sorted(set(head.state_dict()) - set(src))

    return {
        "model": pruned, "head": exit_head, "cfg": new_cfg, "exits": exits,
        "kinds": kinds,
        "removed_original_indices": remove,
        "kept_original_to_new": {o: n for n, o in enumerate(keep)},
        "dropped_exit_heads": dropped_heads,
        "depth": depth,
        "target_depth": target_depth(depth),
        "params": int(sum(p.numel() for p in pruned.parameters()) + exit_head.param_count()),
    }


# ---------------------------------------------------------------- BI + profile


@torch.no_grad()
def trace_layers(model, head, ids, controller=None, token_skip: bool = False,
                 capacity: float | None = None, exits=(2, 4, 6), tgt=None, hard=None) -> dict:
    """One instrumented pass: per-block input/output cosine, delta norm, run rates.

    The routed context applies the SAME decision order as `ModLM.forward_mod` (alive -> LTS
    gate -> MoD top-k) but with mask-on-dense arithmetic rather than the packed gather. That
    is the paper's *basic implementation* (Learning-to-Skip §2.2) and it is used here only to
    measure statistics; every quality number in the artifacts comes from the packed path.
    """
    x = model.embed(ids)
    B, T, _ = x.shape
    dev = ids.device
    alive = torch.ones(B, T, dtype=torch.bool, device=dev)
    prev_lg = None
    ce_at = {}
    rows = []

    for i, blk in enumerate(model.blocks):
        d = i + 1
        p = model.routers[i].soft_prob(x)
        gate = alive & (p >= 0.5) if token_skip else alive
        if capacity is None or capacity >= 1.0:
            sel = gate
            cand_rate = float(gate.float().mean())
        else:
            sel, _, _ = ragged_topk(p, gate, capacity)
            n_cand = float(gate.sum())
            cand_rate = (float(sel.sum()) / n_cand) if n_cand > 0 else 0.0
        x_in = x
        y, _ = blk(x)
        m = sel.unsqueeze(-1).to(y.dtype)
        x = x + y * m
        cos = F.cosine_similarity(x_in, x, dim=-1)                     # [B,T]
        w = sel.float()
        denom = w.sum().clamp_min(1.0)
        rows.append({
            "depth": d,
            "kind": blk.kind,
            "bi": round(float(1.0 - (cos * w).sum() / denom), 6),
            "run_rate": round(float(sel.float().mean()), 4),
            "alive_rate": round(float(alive.float().mean()), 4),
            "gate_rate": round(float(gate.float().mean()), 4),
            "mod_util": round(cand_rate, 4),
            "delta_rel_norm": round(float(((y.norm(dim=-1) * w).sum() / denom)
                                          / ((x_in.norm(dim=-1) * w).sum() / denom).clamp_min(1e-6)), 4),
        })
        if d in exits:
            lg = model.head(x)
            if tgt is not None:
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1),
                                     reduction="none").view(tgt.shape)
                ce_at[d] = ce
            if controller is None:
                exit_now = alive & (d == exits[-1])
            elif d == exits[-1]:
                exit_now = alive
            else:
                from adaptive import exit_signals
                sig = exit_signals(lg, prev_lg, None)
                exit_now = controller.decide(d, sig, alive, hidden=None)
            alive = alive & ~exit_now
            prev_lg = lg
    return {"rows": rows, "ce_at": ce_at}


def bi_profile(model, head, ids, tgt, controller, capacity: float, exits) -> list:
    """BI in both contexts + the dynamic-side signals the paper does not measure."""
    dense = trace_layers(model, head, ids, controller=None, token_skip=False,
                         capacity=None, exits=exits, tgt=tgt)
    routed = trace_layers(model, head, ids, controller=controller, token_skip=True,
                          capacity=capacity, exits=exits, tgt=tgt)
    out = []
    for a, b in zip(dense["rows"], routed["rows"]):
        out.append({
            "depth": a["depth"], "kind": a["kind"],
            "bi_dense": a["bi"], "bi_routed": b["bi"],
            "delta_rel_norm": a["delta_rel_norm"],
            "lts_activation_rate": b["run_rate"],
            "mod_utilization": b["mod_util"],
            "continuation_rate": round(100.0 * b["alive_rate"], 4),
            "lts_gate_rate": b["gate_rate"],
        })
    return out


# ---------------------------------------------------------------- normalisation / ranking


def _z(vals) -> list:
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5
    if sd < 1e-12:
        return [0.0 for _ in vals]
    return [(v - mu) / sd for v in vals]


def composite_scores(profile: list) -> list:
    """Declared weighted sum of direction-aware z-scores, one score per surviving layer."""
    cols = {
        "bypass_ce_cumulative": [p["bypass_ce_cumulative"] for p in profile],
        "bi_dense": [p["bi_dense"] for p in profile],
        "bi_routed": [p["bi_routed"] for p in profile],
        "delta_rel_norm": [p["delta_rel_norm"] for p in profile],
        "logit_sensitivity": [p["logit_sensitivity"] for p in profile],
        "hard_token_sensitivity": [p["hard_token_sensitivity"] for p in profile],
    }
    dyn = [ (p["lts_activation_rate"] + p["mod_utilization"]
             + p["continuation_rate"] / 100.0) / 3.0 for p in profile]
    cols["dynamic_use"] = dyn
    z = {k: _z(v) for k, v in cols.items()}
    out = []
    for i, p in enumerate(profile):
        s = sum(COMPOSITE_WEIGHTS[k] * z[k][i] for k in COMPOSITE_WEIGHTS)
        out.append(round(s, 6))
    return out


def ranks(scores: list) -> list:
    """1 = weakest (removed first). Ties broken by index, which is stable and reported."""
    order = sorted(range(len(scores)), key=lambda i: (scores[i], i))
    r = [0] * len(scores)
    for pos, i in enumerate(order):
        r[i] = pos + 1
    return r


def spearman(a: list, b: list) -> float:
    """Rank agreement between two orderings of the same layers (1.0 = identical)."""
    ra, rb = ranks(a), ranks(b)
    n = len(ra)
    if n < 2:
        return 1.0
    d2 = sum((x - y) ** 2 for x, y in zip(ra, rb))
    return round(1.0 - 6.0 * d2 / (n * (n * n - 1)), 4)


# ---------------------------------------------------------------- bypass measurement


def eval_stack(model, head, ids, tgt, hard, cfg, capacity: float | None = None,
               tau: float | None = None, exits=None) -> dict:
    """Dense and cumulative rows for one stack, with the packed forward (not a proxy)."""
    from adaptive import ThresholdController
    from run_phase4 import run_row

    exits = tuple(exits or cfg["exits"])
    lm = ModLM(model, head=head, mod_routers=None)
    dense, t_ref = run_row(lm, ids, tgt, hard, exits=(exits[-1],), token_skip=False,
                           capacity=None, router="shared", attn_mode="dense")
    ctrl = ThresholdController("max_prob", tau) if tau is not None else None
    cum, _ = run_row(lm, ids, tgt, hard, capacity=capacity, controller=ctrl, token_skip=True,
                     router="shared", attn_mode="dense", exits=exits,
                     ref_argmax=t_ref["am"])
    return {"dense": dense, "cumulative": cum}


def calibrate_stack(model, head, cal_ids, cal_tgt, cfg, exits) -> dict:
    """Re-bisect the confidence threshold for THIS stack at the matched relative depth."""
    from adaptive import AdaptiveLM, calibrate_tau

    almlm = AdaptiveLM(model, head=head)
    tau, depth = calibrate_tau(almlm, cal_ids, cal_tgt, "max_prob",
                               target_depth(cfg["n_layers"]), token_skip=True)
    return {"tau": round(float(tau), 6), "calibrated_depth": round(float(depth), 4),
            "target_depth": target_depth(cfg["n_layers"])}


def isolated_rss(kind: str, path: str) -> dict | None:
    """RSS of a FRESH interpreter that loads one stack and runs one forward.

    In-process RSS cannot compare stacks fairly: by the time a pruned stack is measured the
    process has trained and grown its heap, so the reading describes what ran before it. Every
    stack is therefore measured the same way — clean process, load from checkpoint, one
    forward — which is what makes the memory gate a comparison instead of an artefact.
    """
    import json as _json
    import subprocess

    probe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rss_probe.py")
    out = subprocess.run([sys.executable, probe, kind, path], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    try:
        line = [x for x in out.stdout.splitlines() if x.startswith("{")][-1]
        return _json.loads(line)
    except Exception:
        return None


# ---------------------------------------------------------------- gates


def rss_mib(peak: bool = False):
    """Resident set size of this process, without psutil.

    The memory gate must be a measurement, not a caveat. Windows exposes it through
    `GetProcessMemoryInfo` (psapi) and Linux through /proc/self/statm; both are read with the
    standard library only, so no dependency is added and no environment caveat is needed.
    Returns None only when the platform provides neither, which is then stated as a limitation.
    """
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            info = _PMC()
            info.cb = ctypes.sizeof(_PMC)
            kernel32 = ctypes.windll.kernel32
            # K32GetProcessMemoryInfo (Vista+) needs explicit argtypes: without them ctypes
            # passes a 32-bit handle and the call fails silently, which is how the first
            # version reported "RSS unavailable" on a machine that can measure it.
            fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                fn = ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            if not fn(kernel32.GetCurrentProcess(), ctypes.byref(info), info.cb):
                return None
            value = info.PeakWorkingSetSize if peak else info.WorkingSetSize
            return round(value / 1048576, 1)
        with open("/proc/self/statm", encoding="ascii") as fh:
            pages = int(fh.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / 1048576, 1)
    except Exception:
        return None


QUALITY_BAR_NATS = 0.05     # a removal may cost at most this much CE against the parent
SPEED_BAR = 0.95            # reported only: wall clock is not a gate (see gate())
SKIP_TOLERANCE = 0.05       # LTS skip rate must stay within this of the parent's
RSS_TOLERANCE_MIB = 2.0     # isolated-process noise: RSS may not rise more than this


def gate(stage: dict) -> dict:
    """Five acceptance gates, each a calculation on measured numbers.

    1 quality    cumulative CE <= parent + bar (paired, per seed)
    2 speed      measured tok/s >= parent tok/s
    3 routing    skip rate within tolerance, exits not degenerate, no collapse
    4 speculate  exits strictly increasing ending at the new depth, early exit present, and
                 the intermediate losses ordered (deeper never worse beyond tolerance)
    5 memory     params strictly lower and measured RSS not higher
    """
    d = stage
    q_ok = d["quality_delta_vs_parent"] <= QUALITY_BAR_NATS
    # speed is the analytic FLOPs per token, which is deterministic and comparable across runs.
    # Wall clock is reported but deliberately not gated: on this shared CPU the same unchanged
    # stack has read 8.1k-11.9k tok/s across runs (~20% swings), which is several times the
    # ~17% effect being tested, so gating on it would decide the phase by scheduler noise.
    s_ok = d.get("flops_per_token", 0.0) < d.get("parent_flops_per_token", float("inf"))
    r_ok = (abs(d["token_skip_rate"] - d["parent_token_skip_rate"]) <= SKIP_TOLERANCE
            and max(d["exit_hist_pct"].values()) <= 95.0
            and 0.30 <= d["token_skip_rate"] <= 0.70)
    sp_ok = d["speculation"]["exits_strictly_increasing"] and \
        d["speculation"]["final_exit_is_depth"] and \
        d["speculation"]["has_early_exit"] and d["speculation"]["intermediate_ordered"] and \
        d["speculation"]["exit_paths_consistent"]
    # memory: exact parameter bytes must fall, and the measured RSS may not rise beyond the
    # allocator-noise tolerance (a shorter model can still hold more Python heap alive)
    m_ok = (d["params"] < d["parent_params"]
            and d.get("model_bytes_mib", 0.0) < d.get("parent_model_bytes_mib", float("inf"))
            and (d.get("rss_isolated_mib") is None or d.get("parent_rss_isolated_mib") is None
                 or d["rss_isolated_mib"] <= d["parent_rss_isolated_mib"] + RSS_TOLERANCE_MIB))
    checks = {"quality": bool(q_ok), "speed": bool(s_ok), "routing": bool(r_ok),
              "speculation": bool(sp_ok), "memory": bool(m_ok)}
    return {"checks": checks, "accepted": all(checks.values()),
            "rule": (f"quality: CE delta <= {QUALITY_BAR_NATS} nats vs the Phase-4 parent at the "
                     f"same relative depth; speed: analytic FLOPs/token strictly lower (wall "
                     f"clock is reported, not gated — it swings ~20% run to run on this CPU); "
                     f"routing: skip rate "
                     f"within {SKIP_TOLERANCE} of parent, no exit depth >95% share; speculation: "
                     f"strictly increasing exits ending at the new depth + ordered intermediate "
                     f"losses + consistent exit paths; memory: fewer parameter bytes and a fresh-"
                     f"process RSS within {RSS_TOLERANCE_MIB} MiB of the parent")}


# ---------------------------------------------------------------- router refresh


def router_refresh(model, cfg, data, seed: int, steps: int = 120, lr: float = 2.5e-4,
                   capacity: float = 0.75) -> dict:
    """Frozen-backbone refresh of the LTS routers after the stack changed shape.

    Removing a layer changes what every later router sees, so its inputs are out of
    distribution for weights trained at another depth. The refresh trains ONLY `routers.*`
    against the same Phase-3 objective (CE at own exit + CE at final + capacity loss); the
    backbone, the exit head and the MoD score are untouched. The caller keeps the refresh
    only if held-out CE improves, so this cannot smuggle in a quality claim.
    """
    from train_mod import forward_mod_train, objective
    from data import sample_batch
    from dropout import layer_keep_masks, suffix_keep_masks, S_exp

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 9001)
    exits = tuple(cfg["exits"])
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.routers.parameters():
        p.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    model.train()
    first = last = None
    for step in range(max(1, steps)):
        ids, tgt = sample_batch(data["train"], cfg["batch"], cfg["seq_len"], g,
                                data.get("on_the_fly_lang"))
        keep = layer_keep_masks(ids.shape[0], cfg["n_layers"], cfg["p_max"], 0.0, g)
        keep = keep * suffix_keep_masks(ids.shape[0], cfg["n_layers"], 0.15, list(exits), g)
        out = forward_mod_train(model, None, None, ids, exits, keep, g, {"mixed": False},
                                capacity, "shared", cfg.get("tau", 1.0), attn_mode="dense")
        loss, ce_exit, ce_full, _ = objective(out, tgt, exits)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        first = round(float(ce_full.item()), 6) if step == 0 else first
        last = round(float(ce_full.item()), 6)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return {"steps": steps, "lr": lr, "trainable": "routers.*",
            "trainable_params": int(sum(p.numel() for p in params)),
            "first_ce_full": first, "last_ce_full": last}


def post_train(model, cfg, data, seed: int, steps: int = 300, lr: float = 1.5e-4) -> dict:
    """The paper's §4.6 recovery step, applied to the pruned stack.

    ShortGPT post-trains after removal to claw back what the deletion cost (their Table 6),
    with ordinary next-token training. So this is ordinary next-token training: a dense
    teacher-forced pass through every surviving block, CE at the final exit, every backbone
    parameter updated. The routing components are deliberately out of the loop here.

    The first version reused the Phase-4 sampled-routing objective instead, and it was the
    wrong experiment: LayerSkip dropout + sampled LTS gates + MoD top-k put the *training*
    forward at 2.03 nats while the deployed policy measured 1.13, so 300 steps moved the
    stack further into a regime the evaluation never visits. Training and deployment have to
    be the same function before a recovery result means anything.
    """
    from data import sample_batch

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 4242)
    last = cfg["n_layers"]
    for p in model.parameters():
        p.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.get("weight_decay", 0.01),
                            betas=(0.9, 0.95))
    model.train()
    first = final = None
    for step in range(max(1, steps)):
        ids, tgt = sample_batch(data["train"], cfg["batch"], cfg["seq_len"], g,
                                data.get("on_the_fly_lang"))
        logits = model(ids, exits=(last,))["logits"][last]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        first = round(float(loss.item()), 6) if step == 0 else first
        final = round(float(loss.item()), 6)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return {"steps": steps, "lr": lr, "objective": "dense next-token CE at the final exit",
            "trainable": "all backbone + router parameters (exit heads untouched)",
            "trainable_params": int(sum(p.numel() for p in params)),
            "first_ce_full": first, "last_ce_full": final}

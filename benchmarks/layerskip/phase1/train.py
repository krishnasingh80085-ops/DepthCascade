"""Training loop for the proxy, implementing the E0-E4 condition matrix.

Conditions (only the two mechanisms vary; data, seed, steps, batch, LR are fixed):

  E0  control            dropout off, CE at depth L only
  E1  paper recipe       eq.2/3 dropout, S=1, eq.5/6/7 exit loss, C_grad
  E2  weighting change   E1 but `anchor` weighting instead of eq.7
  E3  progressive        E2 but S=S_exp (paper's from-scratch dropout curriculum)
  E4  + stochastic depth E3 plus contiguous-suffix dropout

Every training step runs the real forward, the real per-sample mask and the real
weighted loss. Nothing here is simulated or estimated.
"""

from __future__ import annotations

import ctypes
import math
import time
from ctypes import wintypes

import torch

from data import sample_batch
from dropout import S_exp, layer_keep_masks, suffix_keep_masks
from losses import exit_weights, pooled_exit_loss
from model import build_proxy

CONDITIONS = {
    "E0": {"label": "control_ft", "dropout": "none", "exit_loss": False,
           "scheme": "none", "e_scale": 1.0, "curriculum": "none", "suffix": 0.0,
           "final_anchor": 0.0},
    "E1": {"label": "layerskip_paper", "dropout": "const", "exit_loss": True,
           "scheme": "paper_eq7", "e_scale": 1.0, "curriculum": "grad", "suffix": 0.0,
           "final_anchor": 0.0},
    "E2": {"label": "anchor_weighting", "dropout": "const", "exit_loss": True,
           "scheme": "anchor", "e_scale": 1.0, "curriculum": "grad", "suffix": 0.0,
           "final_anchor": 0.5},
    "E3": {"label": "progressive_dropout", "dropout": "exp", "exit_loss": True,
           "scheme": "anchor", "e_scale": 1.0, "curriculum": "grad", "suffix": 0.0,
           "final_anchor": 0.5},
    "E4": {"label": "progressive_plus_suffix", "dropout": "exp", "exit_loss": True,
           "scheme": "anchor", "e_scale": 1.0, "curriculum": "grad", "suffix": 0.15,
           "final_anchor": 0.5},
    # E5: E4's mechanisms with the two knobs the E1-E4 grid identified as load-bearing
    # (suffix dropout carries the exit quality; the final anchor guards final-layer CE).
    "E5": {"label": "cumulative_best", "dropout": "exp", "exit_loss": True,
           "scheme": "anchor", "e_scale": 1.0, "curriculum": "grad", "suffix": 0.20,
           "final_anchor": 0.6},
}


# ------------------------------------------------------------------ peak memory
class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_rss_mib():
    """Peak working set of this process, MiB. None if the platform call fails.

    The argtypes assignment is load-bearing: without it ctypes truncates the
    HANDLE to a 32-bit int and K32GetProcessMemoryInfo returns 0, which is how an
    earlier version of this function silently reported None for every run.
    """
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return None


def _probe(model, data, exits):
    """Cheap validation CE per exit, used for the training curves."""
    model.eval()
    with torch.no_grad():
        ids, tgt, _ = data["val_batch"]
        out = model(ids, exits=tuple(exits))["logits"]
        res = {d: round(float(torch.nn.functional.cross_entropy(
            out[d].float().reshape(-1, out[d].shape[-1]), tgt.reshape(-1))), 6)
            for d in exits}
    model.train()
    return res


def train_one(name: str, cond: dict, cfg: dict, data, seed: int, log=print):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)
    model = build_proxy(cfg)
    L = cfg["n_layers"]
    steps = cfg["steps"]
    exits = tuple(cfg["exits"]) if cond["exit_loss"] else (L,)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                            betas=(0.9, 0.95))
    warmup = max(1, int(0.03 * steps))

    def lr_lambda(s):
        w = min(1.0, (s + 1) / warmup)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / steps)))
        return w * cos

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    history = []
    tokens = 0
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        ids, tgt = sample_batch(data["train"], cfg["batch"], cfg["seq_len"], g,
                                data.get("on_the_fly_lang"))

        keep = None
        if cond["dropout"] == "const":
            keep = layer_keep_masks(ids.shape[0], L, cfg["p_max"], 1.0, g)
        elif cond["dropout"] == "exp":
            keep = layer_keep_masks(ids.shape[0], L, cfg["p_max"], S_exp(step, steps), g)
        if cond.get("suffix", 0.0) > 0:
            sk = suffix_keep_masks(ids.shape[0], L, cond["suffix"], list(cfg["exits"]), g)
            keep = sk if keep is None else keep * sk

        out = model(ids, exits=exits, layer_keep=keep)
        weights = exit_weights(step, steps, L, list(exits), cond["scheme"],
                               cond["e_scale"], cond["curriculum"], cond["final_anchor"])
        loss, per_exit = pooled_exit_loss(out["logits"], tgt, weights)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        tokens += ids.numel()

        if step % 50 == 0 or step == steps - 1:
            rec = {"step": step, "loss": round(float(loss.item()), 6),
                   "lr": round(float(sched.get_last_lr()[0]), 8),
                   "keep_fraction_mean": (round(float(keep.mean()), 4) if keep is not None else 1.0),
                   "per_exit_ce": {k: round(v, 6) for k, v in per_exit.items()},
                   "elapsed_s": round(time.perf_counter() - t0, 2)}
            history.append(rec)
            if step % 200 == 0 or step == steps - 1:
                rec["val_probe_ce"] = _probe(model, data, exits)
            log(f"  [{name} s{seed}] step {step:4d} loss {rec['loss']:.4f} "
                f"{rec['per_exit_ce']} keep {rec['keep_fraction_mean']:.2f} "
                f"{rec['elapsed_s']:.0f}s")

    wall = time.perf_counter() - t0
    return {
        "model": model,
        "state_dict": model.state_dict(),
        "condition": cond,
        "seed": seed,
        "cfg": cfg,
        "exits": exits,
        "history": history,
        "train": {
            "steps": steps,
            "tokens": tokens,
            "wall_s": round(wall, 2),
            "tok_per_s": round(tokens / wall, 2),
            "ms_per_step": round(1000.0 * wall / steps, 3),
            "peak_rss_mib": peak_rss_mib(),
            "final_loss": history[-1]["loss"],
            "keep_fraction_mean_final": history[-1]["keep_fraction_mean"],
        },
    }

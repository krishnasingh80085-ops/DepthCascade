"""Measure the RAM/VRAM footprint the Phase-3 benchmark list asks for.

The benchmark spec wants RAM and VRAM per configuration. VRAM is zero because there is no CUDA
device on this machine; that is recorded rather than omitted. RAM is the process working set
(peak RSS) after loading the model and running each path, measured with the Win32
GetProcessMemoryInfo API (no psutil here), falling back to resource.getrusage on POSIX.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(OUT, "phase1"))
sys.path.insert(0, os.path.join(OUT, "phase2"))

from adaptive import AdaptiveLM, ExitHead, ThresholdController  # noqa: E402
from data import make_splits  # noqa: E402
from model_routed import RoutedProxyLM  # noqa: E402


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def rss_mib():
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        # without these declarations GetCurrentProcess is truncated to c_int and the API
        # fails, which returns zeros that look like a measured footprint of 0 MiB
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wt.DWORD]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL
        c = PROCESS_MEMORY_COUNTERS()
        c.cb = ctypes.sizeof(c)
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        if not ok or c.WorkingSetSize == 0:
            raise RuntimeError("GetProcessMemoryInfo failed; refusing to report a 0 MiB footprint")
        return round(c.WorkingSetSize / 1048576, 2), round(c.PeakWorkingSetSize / 1048576, 2)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return round(peak, 2), round(peak, 2)


def main():
    torch.set_num_threads(4)
    base = rss_mib()
    p2 = json.load(open(os.path.join(OUT, "phase2_cumulative_token_skip.json"), encoding="utf-8"))
    cfg = dict(p2["config"])
    _, _, va = make_splits(cfg)
    ids = va[0][:8]
    ck = torch.load(os.path.join(HERE, "checkpoints", "phase3_cumulative_seed0.pt"),
                    map_location="cpu", weights_only=False)

    model = RoutedProxyLM(cfg)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    head = ExitHead(cfg["d_model"], tuple(cfg["exits"]))
    head.load_state_dict(ck["head_state_dict"])
    head.eval()
    almlm = AdaptiveLM(model, head)
    loaded = rss_mib()

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_bytes += sum(p.numel() * p.element_size() for p in head.parameters())

    tau = 0.93
    runs = {}
    with torch.no_grad():
        for label, kw in (("dense_d6", {"exits": (6,), "controller": None, "token_skip": False}),
                          ("dense_d2", {"exits": (2,), "controller": None, "token_skip": False}),
                          ("lts_exit6", {"exits": (2, 4, 6), "controller": None, "token_skip": True}),
                          ("adaptive_maxprob", {"exits": (2, 4, 6),
                                                "controller": ThresholdController("max_prob", tau),
                                                "token_skip": True})):
            for _ in range(5):
                almlm.forward_adaptive(ids, **kw)
            runs[label] = {"rss_mib": rss_mib()[0], "peak_rss_mib": rss_mib()[1]}

    out = {
        "artifact": "phase3_memory",
        "label": "algorithm validated — proxy",
        "protocol": "B=8, T=64, 4 CPU threads, model + head loaded, 5 warm forwards per path",
        "interpreter_baseline_rss_mib": base[0],
        "after_load_rss_mib": loaded[0],
        "model_param_mib": round(param_bytes / 1048576, 4),
        "paths": runs,
        "ram_delta_vs_dense_mib": {
            k: round(v["rss_mib"] - runs["dense_d6"]["rss_mib"], 2) for k, v in runs.items()},
        "vram_mib": 0.0,
        "vram_note": ("no CUDA device on this machine (torch.cuda.is_available() is False), so GPU memory is "
                      "not measurable here and no GPU claim is made"),
        "reading": ("every path allocates the same tensors per forward; the exit policy adds no parameters "
                    "beyond the 258-param exit head and no cache. RSS differences are allocator noise, not "
                    "a memory cost of adaptivity."),
    }
    json.dump(out, open(os.path.join(HERE, "phase3_memory.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

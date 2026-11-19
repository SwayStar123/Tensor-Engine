"""Phase-by-phase RSS of a frontier replica file's work: python phases.py <worktree> <model> <opt> [<opt> ...]"""
import gc
import os
import sys
import time

sys.path.insert(0, sys.argv[1])
os.chdir(sys.argv[1])


def _status():
    if sys.platform == "linux":
        fields = dict(line.split(":", 1) for line in open("/proc/self/status"))
        return (int(fields[k].split()[0]) * 1024 for k in ("VmRSS", "VmHWM"))
    import psutil
    info = psutil.Process().memory_info()
    return info.rss, info.peak_wset


def mem(label, t0=[time.monotonic()]):
    gc.collect()
    rss, peak = _status()
    print(f"{time.monotonic() - t0[0]:8.1f}s  rss {rss / 2**30:6.2f} GB  peak {peak / 2**30:6.2f} GB  {label}",
          flush=True)


mem("start")
from tests import cached  # noqa: E402
from tests.frontier_replicas_shared import rules, traced  # noqa: E402
mem("imports")
model, opts = sys.argv[2], sys.argv[3:]
t = traced(model, "full")
mem(f"traced {model} (one copy out, one cached)")
del t
mem("copy released")
for opt in opts:
    d, r = rules(model, opt, "full")
    mem(f"rules {model}/{opt}: cached + one copy")
    if hasattr(d, "eps_crossovers"):
        d.regimes()
        mem("regimes()")
    del d, r
    mem("copy released")
cached.clear()
mem("caches cleared")

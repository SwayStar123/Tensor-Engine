import sys, traceback, torch
sys.path.insert(0, "results/arch_probe")
from tensor_engine import ADAM, trace
def try_(label, build, example, layouts, **kw):
    try:
        t = trace(build, example, (8, 16), layouts, **kw)
        print(f"OK    {label}: {len(t.graph.params)} params")
        return t
    except Exception as e:
        print(f"FAIL  {label}: {type(e).__name__}: {str(e)[:260]}")

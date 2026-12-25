"""F200-X10 probe harness: trace a tiny module, print the premises the engine states and decides."""
import sys
import torch
from torch import nn
from tensor_engine import ADAM, MSE, derive_for, trace


def run(label, cls, layouts=None, wanted=(), in_dim=8):
    x = torch.randn(32, in_dim)
    try:
        traced = trace(cls, lambda m: (x,), widths=(4, 8), layouts=layouts or {"x": "BF"}, objective=MSE)
        d = derive_for(traced.graph, ADAM)
    except Exception as e:
        print(f"== {label}: REFUSED {type(e).__name__}: {str(e)[:300]}")
        return None
    print(f"== {label}")
    print("   ops:", [(o.kind, o.output.name) for o in traced.graph.ops])
    for s in d.stated:
        key = s.family or s.name
        if not wanted or any(w in key for w in wanted):
            print(f"   STATED {key} at={s.at} rung={s.rung}")
    for where, table in (("op", d.op_stated), ("param", d.param_stated)):
        for site, items in table.items():
            names = sorted({i.family or i.name for i in items if not wanted or any(w in (i.family or i.name) for w in wanted)})
            if names:
                print(f"   {where} {site}: {names}")
    for dec in d.decided:
        if not wanted or any(w in dec.name for w in wanted):
            print(f"   DECIDED {dec.name}: {dec.outcome} ({dec.reason[:160]})")
    return traced, d

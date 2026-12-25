"""F200-S07 probe harness: trace a module; print refusal or the traced ops."""
import sys
import torch
from torch import nn
import torch.nn.functional as F
from tensor_engine import MSE, trace
from tensor_engine.frontend import FrontendError

torch.manual_seed(0)
X = torch.randn(6, 8)


def probe(name, build, example=lambda m: (X,), layouts={"x": "BF"}, show=True, **kw):
    try:
        traced = trace(build, example, widths=(4, 8), layouts=layouts, objective=MSE, **kw)
    except FrontendError as e:
        print(f"[{name}] REFUSED: {str(e)[:300]}")
        return None
    except Exception as e:  # noqa: BLE001
        print(f"[{name}] CRASH {type(e).__name__}: {str(e)[:300]}")
        return None
    print(f"[{name}] TRACED with no refusal")
    if show:
        for op in traced.graph.ops:
            attrs = {k: v for k, v in op.attrs.items() if k in ("eps", "default_eps", "base_factor", "fn", "factor", "clamp")}
            print(f"    {op.kind:12s} {op.output.name:28s} <- {[t.name for t in op.inputs]} {attrs}")
    return traced

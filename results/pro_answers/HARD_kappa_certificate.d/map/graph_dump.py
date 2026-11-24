"""Dump the engine graph arm (d) traces at the proxy (optionally a reduced vocab): dims with base sizes and growth, ops
with kinds and dims, params with rules (init std, multiplier, lr, eps exponents) and the LimitModel's matrix kinds."""
import argparse, sys, resource
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
torch.set_num_threads(1)
from experiments.demos import architecture_part as ap
from tensor_engine import ADAM
from tensor_engine.tp import kappa
from tensor_engine.tp.program import LimitModel, GrownMatrix, GroupedMatrix
from tensor_engine.tp.tape import Layout

p = argparse.ArgumentParser()
p.add_argument("--variant", default="dense")
p.add_argument("--vocab", type=int, default=None)
p.add_argument("--virtual", type=int, default=2)
a = p.parse_args()
cfg = ap.proxy(a.variant)
if a.vocab:
    cfg = replace(cfg, vocab=a.vocab)
model = ap.graph_model(cfg)
g = model.graph
print("maxrss GB after trace", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
print("shape.base", model.shape.base)
print("shape.ratios", dict(model.shape.ratios), "base_depth", model.shape.base_depth)
print("unit", model.unit, "init_law", model.init_law, "base_std", model.base_std)
print("== dims")
for d in g.dims.values():
    print(f"  {d.name}: base {model.shape.base.get(d.name)} size {d.size}")
print("== ops")
for op in g.ops:
    attrs = {k: v for k, v in op.attrs.items() if k in ("eps", "transpose", "scale", "kind", "axis", "dims", "causal",
                                                     "fn", "activation", "factor", "base_factor", "batched", "taps")}
    print(f"  {op.kind:14s} {op.output.name:40s} in={[t.name for t in op.inputs]} out_dims={[d.name for d in op.output.dims]}"
          f" param={op.param.name if op.param else None} attrs={attrs}")
print("== rules")
for name, r in model.rules.items():
    print(f"  {name}: status={r.status} init_std={r.init_std} mult={r.multiplier} lr={r.lr} eps={r.eps}")

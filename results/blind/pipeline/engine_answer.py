"""The engine's frozen answer for a blind case: trace the repo's original module at the case's axes, then per optimizer
derive_for, parameterize, format_table, the per-parameter update (for an Assignment), stated and unresolved; for a case
with ``tensors`` also every op's forward / gradient / per-step change exponent (entry RMS) by traced tensor name.
Run with PYTHONPATH at the case's fixed base worktree.  python engine_answer.py CASE > <P>-CASE-engine.txt"""
import subprocess
import sys
import time

import torch

import tensor_engine
from tensor_engine import MultiplierFree, UnitInit, derive_for, format_table, parameterize, trace
from tensor_engine.calculus import Assignment
from tensor_engine.roles import stream_sides

from cases import CASES

sys.stdout.reconfigure(encoding="utf-8")
case = CASES[sys.argv[1]]
root = tensor_engine.__file__.rsplit("tensor_engine", 1)[0]
print("tensor_engine:", tensor_engine.__file__)
print("commit:", subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
print("case:", case.name, "axes:", case.axes)
start = time.time()
torch.manual_seed(0)
traced = trace(case.original, case.example, case.widths, case.layouts, axes=case.axes, **case.trace_kwargs)
print("bases:", traced.bases, f"trace {time.time() - start:.1f}s")
GAUGES = {"mup": MultiplierFree(), "unit": UnitInit()}


def tensor_table(d):
    """Every op of the graph in order: kind, parameter, inputs -> output, and the output's exponents."""
    print("--- tensor scales (op kind [param]: inputs -> output | forward | gradient | per-step change)")
    for op in d.graph.ops:
        out = op.output.name
        param = f" [{op.param.name}]" if op.param is not None else ""
        ins = ", ".join(t.name for t in op.inputs)
        print(f"  {op.kind}{param}: {ins} -> {out} | {d.forward.get(out)} | {d.grad.get(out)} | {d.delta.get(out)}")


for label, opt_name, gauge in case.optimizers:
    opt = getattr(tensor_engine, opt_name) if isinstance(opt_name, str) else opt_name()
    t0 = time.time()
    d = derive_for(traced.graph, opt)
    extra = {} if case.training is None else {"training": case.training(d)}
    rules = parameterize(d, opt, GAUGES[gauge], **extra)
    print(f"=== {label} ({getattr(opt, 'name', opt_name)}, gauge {gauge}; derive+parameterize {time.time() - t0:.1f}s)")
    if isinstance(opt, Assignment):
        sides = stream_sides(traced.graph)
        print("--- optimizer per parameter")
        for pname, p in d.params.items():
            chosen = opt._update(p.param, p.geometry)[0]
            manifold = opt.manifold_for(p.param, p.geometry)
            where = "" if manifold is None else f" on {manifold.description}, side {sides.get(pname)}"
            print(f"  {pname}: {chosen.name} / {chosen.transform_for(p.param, p.geometry)!r}{where}")
    print(format_table(rules))
    if case.tensors:
        tensor_table(d)
    if case.training is not None:
        print("training:", case.training(d))
    print("stated:", sorted({str(s).split(":")[0] for s in d.stated}))
    print("unresolved:", [str(u) for u in d.unresolved])
    sys.stdout.flush()
print("aliases:", traced.aliases)
print(f"total {time.time() - start:.1f}s")

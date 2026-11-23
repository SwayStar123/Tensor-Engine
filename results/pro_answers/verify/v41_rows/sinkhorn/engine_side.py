"""What the engine derives for DeepSeek-V4.1's Sinkhorn output gradients and the mHC parameters (CPU release model).

    python engine_side.py
"""
from dataclasses import replace

import torch

from experiments.release_models import release
from tensor_engine import ADAM
from tensor_engine.assumptions import GradientScale
from tensor_engine.bounds import bounds
from tensor_engine.provenance import scoped, zero_set
from tensor_engine.solve import evaluate_resolved

torch.set_num_threads(2)
r = release("deepseek_v41", cpu=True)
t, d = r.traced, r.derivation
g = d.graph
print("axes", t.build_axes, "bases", t.bases, "stacks", t.stacks, "gradient_scale", d.assumptions.gradient_scale)
with scoped(zero_set(d)):
    init = evaluate_resolved(g, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT),
                             d.evaluated_factors)
weak, tensors = d.unattained_grads
one_sided = bounds(d, d, "depth", ADAM)
for op in g.ops:
    if op.kind == "sinkhorn":
        n = op.output.name
        print(f"\n{n}: logits {op.inputs[0].name} attrs iters={op.attrs['iters']} eps={op.attrs['eps']}")
        print("  forward", d.forward[n], "| grad training", d.grad[n], "| grad init", init.grad[n],
              "| logits grad", d.grad[op.inputs[0].name], "init", init.grad[op.inputs[0].name])
        print("  unattained grad:", n in tensors, "| bound:", one_sided.get(("grad", n)))
        print("  numeric eps scale:", d.numeric_scales.get((n, "eps")))
    if op.kind == "hyper_residual":
        n = op.output.name
        a = op.attrs
        print(f"\n{n}: inputs {[x.name for x in op.inputs]} stream={a['stream']} depth={a['depth']} "
              f"defect={a['defect']} factor={a.get('factor')} derived factor={d.factors.get(n)}")
        print("  forward", d.forward[n], "| grad", d.grad[n], "init", init.grad[n], "| delta", d.delta[n])
        print("  inputs' forward", [str(d.forward[x.name]) for x in op.inputs], "grad",
              [str(d.grad[x.name]) for x in op.inputs], "init grad", [str(init.grad[x.name]) for x in op.inputs])
        print("  unattained inputs' grads:", [x.name in tensors for x in op.inputs])
from tensor_engine import copies
exact = copies.exact_axes(g)
for op in g.ops:
    if op.kind == "hyper_residual":
        print(op.output.name, "stream start", op.attrs["stream"], "exact copy axes", exact.get(op.attrs["stream"]))
print("\nmHC parameters (multiplier, init, lr, eps | grad training, init, eps_gradient | upper-only)")
for name, rule in r.rules.items():
    if ".hc." in name or "collapse" in name:
        p = d.params[name]
        print(f"  {name}: mult {rule.multiplier} init {rule.init_std} lr {rule.lr} eps {rule.eps} | grad {p.grad} "
              f"init {init.params[name].grad} eps_gradient {p.eps_gradient} | {name in weak}")
print("\nstated on the sinkhorn / hyper_residual ops:")
for s in d.stated:
    if any(k in s.name.lower() for k in ("sinkhorn", "stream", "mixing", "coefficient")):
        print("  -", s.name)
print("\ncopy flows and the streams' derived deviation (None: exact copies)")
for flow in copies.flows(g):
    print("  flow axis", flow.axis, "| tensors", len(flow.tensors), "exact", len(flow.exact))
for op in g.ops:
    if op.kind == "hyper_residual":
        for t in (op.inputs[0], op.output):
            print("  ", t.name, {axis: str(dev) for (name, axis), dev in d.deviation.items() if name == t.name})

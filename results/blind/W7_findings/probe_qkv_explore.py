"""Exploration (not a deliverable): what each optimizer reads for the fused qkv's eps on one attention block."""
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import MUON, SHAMPOO, SOAP, derive_for, format_table, parameterize, trace
from tensor_engine import parts, solve
from tensor_engine.assumptions import GradientScale
from tensor_engine.calculus import RowBlocks, Rotated
from tensor_engine.onset import orders

HEADS = 2


class Block(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(8, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.head = nn.Linear(width, 10)

    def forward(self, x):
        h = self.inp(x)
        b, t, d = h.shape
        q, k, v = self.qkv(h).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        return self.head((h + self.proj(y))[:, 0])


def readings(d, opt, name):
    r = d.params[name]
    other = solve._at_other_scale(d)
    transform = opt.transform_for(r.param, r.geometry)
    print(f"  {name}: transform {type(transform).__name__} row_blocks={transform.row_blocks!r} "
          f"whole_matrix_eps={transform.row_blocks in solve.WHOLE_MATRIX_EPS}")
    print(f"    grad[{d.assumptions.gradient_scale}]={r.grad}  grad[other]={other.params[name].grad}  "
          f"eps_gradient={r.eps_gradient}")
    for scale in (GradientScale.TRAINING, GradientScale.INIT):
        found, _ = parts.slice_gradients(d, scale)
        print(f"    slices at {scale}: {[str(g) for g in found.get(name, [])]}")
    print(f"    slice_steps: {[str(g) for g in parts.slice_steps(d, opt).get(name, [])]}")
    run = orders(d, opt, damping=False)
    print(f"    onset grads: {[str(s[name]) for s in run.grad]} lower {[str(s[name]) for s in run.lower.grad]}")
    fi, fo = r.geometry.read_fan_in, r.param.fan_out
    for label, g in (("whole", r.grad), ("eps_gradient", r.eps_gradient)):
        if g is not None:
            print(f"    transform.eps({label} {g}, fi={fi}, fo={fo}) = {transform.eps(g, fi, fo)}")


def run(opt, label):
    print(f"===== {label}")
    traced = trace(lambda width: Block(width=width), lambda model: (torch.randn(4, 5, 8),), None, {"x": "BTF"},
                   axes={"width": (32, 64)})
    d = derive_for(traced.graph, opt)
    rules = parameterize(d, opt)
    print(format_table(rules))
    sized = solve.eps_sized_for(d, opt)
    for name in ("qkv.weight", "qkv.bias", "proj.weight"):
        try:
            readings(sized, opt, name)
        except Exception:
            traceback.print_exc()
    return traced


for opt, label in ((SOAP, "SOAP"), (MUON, "MUON"), (SHAMPOO, "SHAMPOO")):
    try:
        traced = run(opt, label)
    except Exception:
        traceback.print_exc()
print("===== graph")
for op in traced.graph.ops:
    print(f"  {type(op).__name__} {getattr(op, 'kind', '')} {op.output.name} <- {[t.name for t in op.inputs]} "
          f"param={op.param.name if op.param is not None else None}")
Rotated.row_blocks = property(lambda self: RowBlocks.SPANNED)
try:
    run(SOAP, "SOAP, probe-side counterfactual Rotated.row_blocks = SPANNED (as Kronecker declares)")
except Exception:
    traceback.print_exc()

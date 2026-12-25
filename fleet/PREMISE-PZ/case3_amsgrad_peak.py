"""Case 3: AMSGrad's run max keeps the init-scale gradient where it is above the training-scale one. A torch module of
the shape of `model_zoo.readout_into_stack(final_norm=True)`: a residual stack whose stream starts at a readout of the
outer level (outer^-1/2 at init, Theta(1) once trained) and is read through a norm, whose backward is 1 / rms(stream)."""
import sys

import torch
from torch import nn
import torch.nn.functional as F

from tensor_engine import ADAM, CROSS_ENTROPY, SGD, Chain, Elementwise, derive_for, parameterize, trace
from tensor_engine.model_zoo.models import readout_into_stack
from common import show

AMSGRAD = Chain(Elementwise(amsgrad=True), "amsgrad")


class Block(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.norm = nn.RMSNorm(inner, eps=0.0, elementwise_affine=False)
        self.up, self.down = nn.Linear(inner, inner, bias=False), nn.Linear(inner, inner, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, m):
        return m + self.down(F.gelu(self.up(self.norm(m))))


class Net(nn.Module):
    def __init__(self, outer, depth, inner=16):
        super().__init__()
        self.w_in, self.w_a = nn.Linear(8, outer, bias=False), nn.Linear(outer, outer, bias=False)
        self.merge = nn.Linear(outer, inner, bias=False)
        self.blocks = nn.ModuleList(Block(inner) for _ in range(depth))
        self.final = nn.RMSNorm(inner, eps=0.0, elementwise_affine=False)
        self.w_out = nn.Linear(inner, 4, bias=False)

    def forward(self, x):
        m = self.merge(torch.tanh(self.w_a(torch.tanh(self.w_in(x)))))
        for block in self.blocks:
            m = block(m)
        return self.w_out(self.final(m))


def report(graph, label):
    for opt in (SGD, ADAM, AMSGRAD):
        print(f"== {label}: {opt.name}")
        try:
            derivation, rules = show(graph, opt, stated=("run-max", "peak"))
        except Exception as e:
            print("  derive refused:", type(e).__name__, str(e)[:500])
            continue
        for name, r in derivation.params.items():
            print(f"  {name}: grad {r.grad} | grad_peak {r.grad_peak}")
        print("  issues:")
        for issue in derivation.issues:
            print("    ", type(issue).__name__, str(issue)[:330])
        print("  unsettled:", [u[:200] for u in derivation.unsettled])


class G:        # `show` reads .graph
    def __init__(self, graph):
        self.graph = graph


if __name__ == "__main__":
    report(G(readout_into_stack(final_norm=True)), "model_zoo.readout_into_stack(final_norm=True)")
if __name__ == "__main__" and "--torch" in sys.argv:
    x = torch.randn(32, 8)
    for label, build, axes in (
            ("outer, inner, depth", Net, {"outer": (16, 32), "inner": (16, 32), "depth": (1, 2)}),
            ("outer, depth (inner fixed at 16)", Net, {"outer": (16, 32), "depth": (1, 2)})):
        traced = trace(build, lambda m: (x,), None, {"x": "BF"}, axes=axes, objective=CROSS_ENTROPY)
        report(traced, f"torch module, traced along {label}")

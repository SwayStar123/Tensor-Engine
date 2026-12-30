"""A change violating a forward domain at the trained scale invalidates the VJP there, not the init one."""
from dataclasses import replace

import torch

from tensor_engine import GradientScale, MSE, Mono, SGD, derive_for, parameterize, trace, validate


class Readout(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = torch.nn.Linear(8, width, bias=False)
        self.out = torch.nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return torch.tanh(self.out(self.proj(x)))


def test_trained_vjp_requires_a_bounded_input_even_when_the_forward_was_bounded():
    graph = trace(Readout, lambda _: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"}, objective=MSE).graph
    d = derive_for(graph, SGD)
    assert not d.unsound and not parameterize(d, SGD)["out.weight"].refused
    # Change just the step: the last tanh's input now grows like width at training, not at init.
    s = d.scales["out.weight"]
    scales = d.scales | {"out.weight": replace(s, mu=s.mu + Mono.of(width=1))}
    trained = validate.reading(d, scales)
    init = validate.reading(d, scales, gradient_scale=GradientScale.INIT)
    assert trained.forward == init.forward == d.forward
    assert ("param", "out.weight") not in init.unsound
    assert ("grad", "tanh") not in trained.unsound  # the incoming cotangent
    rule = parameterize(trained, SGD)["out.weight"]
    assert rule.refused, rule.lr
    for row in ("grad", "out.weight"), ("param", "out.weight"), ("param", "proj.weight"):
        assert any("input of act tanh must be O(1)" in v.issue and v.excess == Mono.of(width=1)
                   for v in trained.unsound[row])

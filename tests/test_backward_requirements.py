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


def test_a_step_reusing_forward_scales_checks_them_even_after_an_unchecked_memo_fill(monkeypatch):
    from tensor_engine import Assumptions, Graph, core, rule_memo, solve

    graph = Graph()
    x = graph.input("x", graph.dim("d"), encoding="dense")
    y = graph.act(x, "tanh", "bounded")
    op = y.producer
    a = Assumptions()
    monkeypatch.setattr(core, "_LIB", None)

    def read(checking, scale):
        ctx = solve._EvalContext(graph, a, {})
        ctx.checking = checking
        with ctx.rule(op, "delta"):
            rule_memo.delta_terms(solve._delta_terms, op, [scale], {x: solve.NO_CHANGE}, None, None, ctx)
        return ctx.violations

    growing = Mono.of(width=1)
    with rule_memo.scope():
        assert not read(False, growing)
        assert not read(True, Mono())
        violation, = read(True, growing)
        assert (violation.quantity, violation.tensor, violation.excess) == ("delta", "bounded", growing)

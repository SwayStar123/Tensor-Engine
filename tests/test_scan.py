"""Prefix scans (`primitives.scan`): the rules against the executed cumsum / cumprod, the builder's refusals."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import Graph, Mono, rules
from tensor_engine.assumptions import GradientScale
from tensor_engine.primitives import of
from tensor_engine.rules import Assumptions

COUNTS = (8, 32, 128)


class _Context:
    def __init__(self):
        self.reads, self.required = [], []

    def factor(self, op):
        raise AssertionError("a scan has no multiplier")

    def regime(self, input_index, what, saturates, gain):
        self.reads.append((input_index, what, saturates))

    def require_le(self, expr, bound, why):
        self.required.append((expr, bound))


def _slope(measure):
    return float(np.polyfit(np.log(COUNTS), np.log([measure(count) for count in COUNTS]), 1)[0])


def _rms(x):
    return x.square().mean().sqrt().item()


def _prefix(fn="sum", size=Mono.of(seq=1)):
    graph = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    op = graph.scan(x, "prefix", fn, 1, size).producer
    return op, of(op)


def _run(op, x):
    return of(op).run(op, [x], None, None)


def test_growing_prefix_sum_forward():
    """Entries independent across positions (`INDEPENDENT_POSITIONS`): row q has RMS sqrt(q + 1), the whole output
    sqrt(T / 2), the rule's CLT gain."""
    op, _ = _prefix()
    (forward,) = rules.forward(op, [Mono()], None, _Context())

    def measure(count):
        torch.manual_seed(count)
        return _rms(_run(op, torch.randn(256, count, 4)))

    assert _slope(measure) == pytest.approx(forward.get("seq"), abs=0.03)
    assert forward == Mono.of(seq=rules.aligned_gain(Mono.of(seq=1), "independent").get("seq"))


@pytest.mark.parametrize("coherent", [True, False])
def test_growing_prefix_sum_change(coherent):
    """The rule's aligned change (the same step at every position) grows like the count; a step independent across
    positions follows the CLT instead, below the rule's bound."""
    op, _ = _prefix()
    (delta,) = rules.delta(op, [Mono()], [Mono()], None, _Context())

    def measure(count):
        torch.manual_seed(count)
        base = torch.randn(64, count, 4)
        step = (torch.randn(64, 1, 4) if coherent else torch.randn(64, count, 4)).expand(-1, count, -1) * 1e-3
        return _rms(_run(op, base + step) - _run(op, base))

    expected = delta.get("seq") if coherent else rules.aligned_gain(Mono.of(seq=1), "independent").get("seq")
    assert _slope(measure) == pytest.approx(expected, abs=0.05)
    assert delta == rules.aligned_gain(Mono.of(seq=1), "aligned")


@pytest.mark.parametrize("scale", [GradientScale.INIT, GradientScale.TRAINING])
def test_growing_prefix_sum_backward(scale):
    """The input gradient is the reverse prefix sum of the output's: of gradients independent across positions at
    init (CLT), of a shared one in training (LLN)."""
    op, _ = _prefix()
    (backward,) = rules.backward(op, [Mono()], Mono(), None, None, replace(Assumptions(), gradient_scale=scale))

    def measure(count):
        torch.manual_seed(count)
        x = torch.randn(64, count, 4, requires_grad=True)
        g = torch.randn(64, 1, 4).expand(-1, count, -1) if scale == GradientScale.TRAINING else \
            torch.randn(64, count, 4)
        return _rms(torch.autograd.grad(_run(op, x), x, g)[0])

    assert _slope(measure) == pytest.approx(backward.get("seq"), abs=0.05)


def test_fixed_prefix_product_bounded_entries():
    """Over a fixed count, entries of size N^e (e <= 0) give rows of size at most N^e (row 0 is the first entry),
    the rule's forward, and the rule reads its input against an O(1) reference (the bounded-input regime)."""
    op, _ = _prefix("prod", Mono())
    ctx = _Context()
    (forward,) = rules.forward(op, [Mono.of(seq=Fraction(-1, 2))], None, ctx)

    def measure(count):
        torch.manual_seed(count)
        return _rms(_run(op, torch.randn(4096, 4, 4) * count ** -0.5))

    assert _slope(measure) == pytest.approx(forward.get("seq"), abs=0.03)
    assert ctx.reads == [(0, "input", True)] and ctx.required == [(Mono.of(seq=Fraction(-1, 2)), Mono())]


@pytest.mark.parametrize(("fn", "over", "match"), [
    ("prod", False, "cumprod along an axis growing like seq: a product of a growing number"),
    ("sum", True, "cumsum along the growing feature dim width: a readout's own init map"),
])
def test_growing_scans_without_a_rule_are_refused(fn, over, match):
    graph = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    width = graph.dim("width", width=1)
    x = graph.input("x", width, encoding="dense")
    size = width.size if over else Mono.of(seq=1)
    with pytest.raises(ValueError, match=match):
        graph.scan(x, "prefix", fn, 2 if over else 1, size, over=width if over else None)


def test_growing_prefix_sum_after_a_parameter_is_refused():
    graph = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    h = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), graph.dim("out"), "W")
    with pytest.raises(ValueError, match="prefix: prefix sum over a growing position count has reachable upstream "
                                         "trainable parameters W"):
        graph.scan(h, "prefix", "sum", 1, Mono.of(seq=1))

"""The verified core's certified zero sets (`vanish`): each activation program's verdict, checked against the executed
function's values, and `Act.vanishing_order` reading it."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tensor_engine import Graph, core, torch_ops
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.assumptions import ACT_ZEROS_IN_RANGE
from tensor_engine.primitives.norm import Orders
from tensor_engine.vanish import NONE, SIMPLE, UNDECIDED, act_zero_set

pytestmark = pytest.mark.skipif(not core.available(), reason="needs the verified core (tools/build_core.py)")

# by their real zeros on [-8, 8]; undecided: a zero interval (relu, relu6, hardsigmoid, hardswish), a kink at the zero
# (abs, leaky_relu: no derivative there for the jet), 1 + tanh below the core's 2^-64 near -8 (gelu_tanh), zeros
# besides 0 (sin)
EXPECTED = {"identity": SIMPLE, "tanh": SIMPLE, "gelu": SIMPLE, "silu": SIMPLE, "sigmoid": NONE,
            "relu": UNDECIDED, "relu6": UNDECIDED, "hardsigmoid": UNDECIDED, "hardswish": UNDECIDED,
            "abs": UNDECIDED, "leaky_relu": UNDECIDED, "leaky_relu@0.2": UNDECIDED, "gelu_tanh": UNDECIDED,
            "exp": NONE, "softplus": NONE, "sqrt_softplus": NONE, "bounded_decay": NONE, "sin": UNDECIDED}


def test_every_program_has_an_expected_verdict():
    assert {name for name, entry in ACTIVATIONS.items() if entry.program is not None} <= EXPECTED.keys()


@pytest.mark.parametrize("fn", sorted(EXPECTED))
def test_each_activation_s_verdict_agrees_with_its_values(fn):
    """The verdict is the expected one; where it certifies, the executed function on a 1e-3 grid of [-8, 8] has no
    zero or sign change (none), or only the one at 0, its difference quotients f(z) / z on both sides one sign and
    well above float rounding (simple: |f(z)| >= c|z|)."""
    verdict = act_zero_set(fn)
    assert verdict == EXPECTED[fn]
    xs = torch.arange(-8000, 8001, dtype=torch.float64) / 1000
    values = torch_ops.act(xs, fn).numpy()
    zeros = np.flatnonzero((values == 0) | np.r_[values[:-1] * values[1:] < 0, False])
    if verdict == NONE:
        assert zeros.size == 0
    if verdict == SIMPLE:
        quotients = values[[7999, 8001]] / xs[[7999, 8001]].numpy()
        assert zeros.tolist() == [8000] and np.sign(quotients[0]) == np.sign(quotients[1])
        assert np.abs(quotients).min() > 1e-2, quotients


def _act_order(fn: str, orders: Orders | None = None):
    g = Graph()
    return (orders or Orders(None)).of(g.act(g.input("x", g.dim("d"), encoding="dense"), fn, name="y"), 8)


def test_the_vanishing_order_reads_the_verdict(monkeypatch):
    """Simple at 0: the input's order (8, a dense input); no zero: infinite, both stating `ACT_ZEROS_IN_RANGE`;
    undecided, no program or no core: not derived, nothing stated."""
    for fn, order in (("tanh", 8), ("sigmoid", math.inf)):
        orders = Orders(None)
        assert _act_order(fn, orders) == order and orders.stated == [ACT_ZEROS_IN_RANGE]
    orders = Orders(None)
    assert _act_order("relu", orders) is None and orders.stated == []
    assert act_zero_set("sqrt") == UNDECIDED
    monkeypatch.setattr(core, "_LIB", None)
    assert act_zero_set("tanh") == UNDECIDED and _act_order("tanh") is None

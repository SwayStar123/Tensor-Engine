"""Executed negative controls for the attainment guard (`attainment.Unattained`): a frozen pretrained bias
(`Graph.freeze`) that puts every pre-activation where the activation's derivative vanishes (relu6 below 0, the decay
gate on its cap) kills the gradient reaching the layer upstream, far below the exponent a two-sided reading would
predict. The engine must list those parameters as one-sided, or state the premise the attained reading rests on."""
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import ATTAINED_GATE_GRADIENT, SYMMETRIC_ACT_INPUT
from tensor_engine.claims.attainment import attains_table
from tensor_engine.exponents import Mono
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape
from tests.slope_null import SETS, Mean, log_slope

WIDTHS = (64, 256, 1024)
SHIFT = -8.0            # P(N(0, O(1)) > 8) ~ 1e-15: relu6' vanishes on the input's whole support
CAP_SHIFT = -25.0       # tanh(.) - 25 lies in [-26, -24], where the decay gate sits on its cap (x <= -19): phi' = 0


def relu6_net() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.bias(g.linear(g.input("x", d_in, encoding="dense"), n, "W"), "b", zero_init=False)
    g.loss(g.linear(g.act(h, "relu6", name="a"), d_out, "W_out"))
    g.freeze("b", pretrained=True)
    return g


def capped_gate_net() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    t = g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "W"), "tanh", name="t")
    h = g.bias(t, "b", zero_init=False)
    g.loss(g.linear(g.act(h, "bounded_decay", name="a"), d_out, "W_out"))
    g.freeze("b", pretrained=True)
    return g


def grad_rms(graph, derivation, width: int, shift: float | None, seed: int = 0) -> dict[str, float]:
    torch.manual_seed(seed)
    shape = Shape({"in": 8, "hidden": WIDTHS[0], "out": 4}, {"width": width / WIDTHS[0]}, {})
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), shape).double()
    if shift is not None:
        with torch.no_grad():
            model.get_parameter("params.b__0").fill_(shift)
    (y,), _ = model(None, inputs={"x": torch.randn(64, 1, 8, dtype=torch.float64)})
    y.sum().backward()
    return {name.split(".")[1].split("__")[0]: p.grad.pow(2).mean().sqrt().item() for name, p in model.named_parameters() if p.grad is not None}


def test_the_engine_flags_the_gradients_a_vanishing_derivative_kills():
    g = relu6_net()
    d = derive_for(g, ADAM)
    assert attains_table()[("act", "backward", "act_backward", 0, "relu6: in0: g")][0] == "upper_only"
    flagged = d.unattained_grads[0]
    assert "W" in flagged and "W_out" not in flagged
    stated = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert stated and all(f"{name}: " in stated[0].statement for name in ("W",))
    reference = {w: grad_rms(g, d, w, None) for w in WIDTHS}
    killed = {w: grad_rms(g, d, w, SHIFT) for w in WIDTHS}
    for name in ("W",):
        predicted = np.array([d.grad[name].value({"width": w / WIDTHS[0]}) for w in WIDTHS])
        # the reading is the unshifted network's (its measured slope, over seed sets, matches), the shifted one is far
        # below it
        measured = [log_slope(WIDTHS, [grad_rms(g, d, w, None, seed)[name] for w in WIDTHS]) for seed in range(SETS)]
        assert Mean.of(measured).conforms(log_slope(WIDTHS, predicted))
        assert all(killed[w][name] < 1e-6 * predicted[i] * reference[WIDTHS[0]][name] for i, w in enumerate(WIDTHS))


def test_the_decay_gates_attained_backward_rests_on_a_stated_premise():
    """An O(1) input on the gate's cap passes exactly no gradient to W, at every width: its [g] term is attained only
    under `attained gate gradient` (E x^2 <= 1, gradient independent of x), which the derivation must state."""
    g = capped_gate_net()
    d = derive_for(g, ADAM)
    assert attains_table()[("act", "backward", "act_backward", 0, "bounded_decay: in0: g")] == (
        "conditional", f"act_bounded_decay_backward_lower given {ATTAINED_GATE_GRADIENT.name}")
    assert "W" in d.unattained_grads[0] or ATTAINED_GATE_GRADIENT in d.stated
    predicted = [d.grad["W"].value({"width": w / WIDTHS[0]}) for w in WIDTHS]
    measured = [log_slope(WIDTHS, [grad_rms(g, d, w, None, seed)["W"] for w in WIDTHS]) for seed in range(SETS)]
    assert Mean.of(measured).conforms(log_slope(WIDTHS, predicted))
    assert all(grad_rms(g, d, w, CAP_SHIFT)["W"] == 0.0 for w in WIDTHS)


def shifted_net(fn: str, value: float) -> Graph:
    """``fn`` of an n^-1/2 input shifted by ``value``: sin(pi + z) = -sin z and relu(z - 8) = 0 fall far below the
    centred-Gaussian lower bounds their forward readings take."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    z = g.scale(g.linear(g.input("x", d_in, encoding="dense"), n, "W"), Mono.of(width=Fraction(-1, 2)), name="z")
    g.loss(g.linear(g.act(g.offset(z, "o", value=value), fn, name="a"), d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("fn, value", [("sin", math.pi), ("relu", SHIFT)])
def test_a_shifted_input_falls_below_the_centred_forward_bound_which_is_stated(fn, value):
    """The executed W_out gradient (which reads the activation's output) shrinks with width, below the attained
    reading's flat exponent: that reading rests on `symmetric activation input`, which no symmetry certificate
    discharges here (the bounds are centred-Gaussian only)."""
    g = shifted_net(fn, value)
    d = derive_for(g, ADAM)
    assert d.forward["a"].get("width") == 0 and d.grad["W_out"].get("width") == 0
    assert SYMMETRIC_ACT_INPUT in d.stated
    measured = [_run(g, d, w)["W_out"] for w in WIDTHS]
    assert fn == "relu" and all(m == 0.0 for m in measured) or log_slope(WIDTHS, measured) < -0.4, measured


def _run(graph, derivation, width: int) -> dict[str, float]:
    torch.manual_seed(0)
    shape = Shape({"in": 8, "hidden": WIDTHS[0], "out": 4}, {"width": width / WIDTHS[0]}, {})
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), shape).double()
    (y,), _ = model(None, inputs={"x": torch.randn(64, 1, 8, dtype=torch.float64)})
    y.sum().backward()
    return {name.split(".")[1].split("__")[0]: p.grad.pow(2).mean().sqrt().item() for name, p in model.named_parameters()
            if p.grad is not None}

"""Executed negative controls for the attainment guard (`attainment.Unattained`): a frozen pretrained bias
(`Graph.freeze`) that puts every pre-activation where the activation's derivative vanishes (relu6 below 0, the decay
gate on its cap) kills the gradient reaching the layer upstream, far below the exponent a two-sided reading would
predict. The engine must list those parameters as one-sided, or state the premise the attained reading rests on (a
centred Gaussian pre-activation for relu6, the gate's attained gradient for the decay gate)."""
import numpy as np
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import ACT_GRADIENT_INDEPENDENCE, ATTAINED_GATE_GRADIENT
from tensor_engine.claims.attainment import attains_table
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


def grad_rms(graph, derivation, rules, width: int, shift: float | None, seed: int = 0) -> dict[str, float]:
    torch.manual_seed(seed)
    shape = Shape({"in": 8, "hidden": WIDTHS[0], "out": 4}, {"width": width / WIDTHS[0]}, {})
    model = GraphModel(graph, derivation, rules, shape).double()
    if shift is not None:
        with torch.no_grad():
            model.get_parameter("params.b__0").fill_(shift)
    (y,), _ = model(None, inputs={"x": torch.randn(64, 1, 8, dtype=torch.float64)})
    y.sum().backward()
    return {name.split(".")[1].split("__")[0]: p.grad.pow(2).mean().sqrt().item() for name, p in model.named_parameters() if p.grad is not None}


def test_relu6s_attained_backward_rests_on_the_centred_input_the_shift_breaks():
    """relu6's [g] term is attained (`act_backward_lower`) only under `activation gradient independence` (a centred
    Gaussian pre-activation), which the derivation must state; the shifted input breaks it and kills W's gradient."""
    g = relu6_net()
    d = derive_for(g, ADAM)
    assert attains_table()[("act", "backward", "act_backward", 0, "relu6: in0: g")] == ("lower", "act_backward_lower")
    assert ACT_GRADIENT_INDEPENDENCE in d.stated and "W" not in d.unattained_grads[0]
    rules = parameterize(d, ADAM)
    predicted = np.array([d.grad["W"].value({"width": w / WIDTHS[0]}) for w in WIDTHS])
    reference = [grad_rms(g, d, rules, w, None)["W"] for w in WIDTHS]
    killed = [grad_rms(g, d, rules, w, SHIFT)["W"] for w in WIDTHS]
    # The unshifted reference is already the first seed set.
    measured = [log_slope(WIDTHS, reference)]
    measured.extend(log_slope(WIDTHS, [grad_rms(g, d, rules, w, None, seed)["W"] for w in WIDTHS])
                    for seed in range(1, SETS))
    assert Mean.of(measured).conforms(log_slope(WIDTHS, predicted))
    assert all(value < 1e-6 * predicted[i] * reference[0] for i, value in enumerate(killed))


def test_the_decay_gates_attained_backward_rests_on_a_stated_premise():
    """An O(1) input on the gate's cap passes exactly no gradient to W, at every width: its [g] term is attained only
    under `attained gate gradient` (E x^2 <= 1, gradient independent of x), which the derivation must state."""
    g = capped_gate_net()
    d = derive_for(g, ADAM)
    assert attains_table()[("act", "backward", "act_backward", 0, "bounded_decay: in0: g")] == (
        "conditional", f"act_bounded_decay_backward_lower given {ATTAINED_GATE_GRADIENT.name}")
    assert "W" in d.unattained_grads[0] or ATTAINED_GATE_GRADIENT in d.stated
    predicted = [d.grad["W"].value({"width": w / WIDTHS[0]}) for w in WIDTHS]
    rules = parameterize(d, ADAM)
    measured = [log_slope(WIDTHS, [grad_rms(g, d, rules, w, None, seed)["W"] for w in WIDTHS]) for seed in range(SETS)]
    assert Mean.of(measured).conforms(log_slope(WIDTHS, predicted))
    assert all(grad_rms(g, d, rules, w, CAP_SHIFT)["W"] == 0.0 for w in WIDTHS)

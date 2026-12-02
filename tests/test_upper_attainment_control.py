"""Executed negative controls for the attainment guard (`attainment.Unattained`): a frozen pretrained bias
(`Graph.freeze`) that puts every pre-activation where the activation's derivative vanishes (relu6 below 0, the decay
gate on its cap) kills the gradient reaching the layer upstream, far below the exponent a two-sided reading would
predict. The engine must list those parameters as one-sided, or state the premise the attained reading rests on."""
import math

import numpy as np
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize, torch_ops
from tensor_engine.assumptions import ATTAINED_GATE_CHANGE, ATTAINED_GATE_GRADIENT
from tensor_engine.claims import ACT_BOUNDED_DECAY_CHANGE_LOWER
from tensor_engine.claims.positivity import READINGS
from tensor_engine.claims.attainment import attains_table
from tensor_engine.torch_model import GraphModel, Shape
from tests.slope_null import SETS, Mean, log_slope

WIDTHS = (64, 256, 1024)
SHIFT = -8.0            # P(N(0, O(1)) > 8) ~ 1e-15: relu6' vanishes on the input's whole support
CAP_SHIFT = -25.0       # tanh(.) - 25 lies in [-26, -24], where the decay gate sits on its cap (x <= -19): phi' = 0
GATE_SECANT_FLOOR = 5 * math.exp(-5) / 11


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


def _gate_change(x, dx):
    return torch_ops.act(x + dx, "bounded_decay") - torch_ops.act(x, "bounded_decay")


def _in_range_energy_share(x, dx):
    in_range = (x.abs() <= 2) & ((x + dx).abs() <= 2)
    return dx[in_range].square().sum() / dx.square().sum()


def test_gate_change_mixed_in_range_and_capped_entries():
    x = torch.tensor([-1.0, 0.0, 1.0, -40.0], dtype=torch.float64)
    dx = torch.tensor([0.5, 0.5, -0.5, 0.5], dtype=x.dtype)
    theta = _in_range_energy_share(x, dx)
    dy = _gate_change(x, dx)
    assert theta == 0.75 and dy[-1] == 0
    assert dy.square().mean() >= GATE_SECANT_FLOOR ** 2 * theta * dx.square().mean()


def test_gate_reads_an_attained_upstream_change_under_its_lower_premise():
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, g.dim("hidden", width=1), "W")
    a = g.act(h, "bounded_decay", "a")
    g.loss(g.linear(a, g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    key = ("act", "delta", "act_lipschitz", 0, "bounded_decay: dx0")
    claim = ACT_BOUNDED_DECAY_CHANGE_LOWER.name
    assert attains_table()[key] == ("conditional", f"{claim} given {ATTAINED_GATE_CHANGE.name}")
    assert READINGS[key] is ATTAINED_GATE_CHANGE
    assert ATTAINED_GATE_CHANGE.consequence == (claim,)
    assert ATTAINED_GATE_CHANGE in d.stated
    assert d.delta[h.name] is not None and d.attained_delta[h.name] == d.delta[h.name]
    assert d.attained_delta[a.name] == d.attained_delta[h.name]


def test_gate_change_total_energy_cannot_witness_a_capped_channel():
    x = torch.tensor([-40.0, 0.0], dtype=torch.float64)
    shared = torch.tensor([1.0, 0.0], dtype=x.dtype)
    prop = torch.tensor([0.0, 1.0], dtype=x.dtype)
    total = shared + prop
    theta = _in_range_energy_share(x, total)
    assert theta == 0.5
    assert _gate_change(x, total).square().mean() >= GATE_SECANT_FLOOR ** 2 * theta * total.square().mean()
    assert _in_range_energy_share(x, shared) == 0 and torch.count_nonzero(_gate_change(x, shared)) == 0
    assert _in_range_energy_share(x, prop) == 1 and _gate_change(x, prop).square().sum() > 0


def test_gate_change_uncorrelated_witnessed_channels_can_cancel_in_range():
    x = torch.tensor([-40.0, 0.0], dtype=torch.float64)
    shared = torch.tensor([1.0, 1.0], dtype=x.dtype)
    prop = torch.tensor([1.0, -1.0], dtype=x.dtype)
    assert shared.dot(prop) == 0
    for part in (shared, prop):
        theta = _in_range_energy_share(x, part)
        assert theta == 0.5
        assert _gate_change(x, part).square().mean() >= GATE_SECANT_FLOOR ** 2 * theta * part.square().mean()
    total = shared + prop
    assert total.square().mean() > shared.square().mean()
    assert _in_range_energy_share(x, total) == 0
    assert torch.count_nonzero(_gate_change(x, total)) == 0


def test_exp_change_bounded_whole_endpoints_do_not_bound_partial_endpoints():
    for width in (64, 256, 16384):
        x = torch.zeros(width, dtype=torch.float32)
        part = x.clone()
        part[0] = math.sqrt(width)
        exp_x = torch_ops.act(x, "exp")
        assert torch.equal(torch_ops.act(x + (part - part), "exp"), exp_x)
        assert part.square().mean() == 1
        down = torch_ops.act(x - part, "exp") - exp_x
        assert 0 < down.square().mean() <= 1 / width
        if width == 16384:
            assert torch.isposinf(torch_ops.act(x + part, "exp")[0])


def test_gate_change_gaussian_input_does_not_ensure_in_range_change_energy():
    x = torch.randn(1024, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    dx = torch_ops.act(-x - 2, "relu")
    assert dx.square().sum() > 0
    assert _in_range_energy_share(x, dx) == 0


def test_gate_change_float32_can_erase_an_in_range_change():
    x = torch.zeros(1, dtype=torch.float32)
    dx = torch.full_like(x, 2.0 ** -40)
    assert _in_range_energy_share(x, dx) == 1
    assert _gate_change(x, dx).square().mean() == 0 < GATE_SECANT_FLOOR ** 2 * dx.square().mean()


def test_identity_change_and_backward_are_exact_on_nonzero_witnesses():
    x = torch.full((2,), -3.0, requires_grad=True)
    dx = dy = torch.ones_like(x)
    for fn, witness in (("identity", dx), ("relu", torch.zeros_like(dx))):
        y = torch_ops.act(x, fn)
        change = torch_ops.act(x + dx, fn) - y
        (passed,) = torch.autograd.grad(y, x, dy)
        assert torch.equal(change, witness)
        assert torch.equal(passed, witness)
    table = attains_table()
    assert table["act", "delta", "act_identity_change", 0, "identity: dx0"] == ("exact", "")
    assert table["act", "backward", "act_identity_backward", 0, "identity: in0: g"] == ("exact", "")


def test_endpoint_slopes_do_not_witness_the_abs_secant():
    x = torch.tensor([-1.0, 1.0], requires_grad=True)
    y = torch_ops.act(x, "abs")
    (slopes,) = torch.autograd.grad(y.sum(), x)
    assert torch.equal(slopes.abs(), torch.ones_like(slopes))
    assert x[1] - x[0] == 2 and y[1] - y[0] == 0

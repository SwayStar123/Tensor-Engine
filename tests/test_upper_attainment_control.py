"""Executed controls for the activation energy-share premises (`ATTAINED_ACT_FORWARD`, `_CHANGE`, `_VJP`): a frozen
pretrained bias (`Graph.freeze`) that puts every pre-activation where the activation's derivative vanishes (relu6
below 0, the decay gate on its cap) kills the gradient reaching the layer upstream, far below the exponent the attained
reading predicts. The engine reads such activations attained and states the premise on the derivation and the
parameters; `validate.activation_energy_share` refutes it on the control. Readings that stay one-sided (a random
matrix's propagation, `depth_push`) are unchanged."""
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, damping, derive_for, parameterize, torch_ops
from tensor_engine.assumptions import (ACT_EXECUTION_ARITHMETIC, ATTAINED_ACT_CHANGE, ATTAINED_ACT_FORWARD,
                                       ATTAINED_ACT_VJP, EPS_DAMPED_ONSET, Stated)
from tensor_engine.claims.positivity import READINGS
from tensor_engine.claims.attainment import attains_table
from tensor_engine.onset import orders
from tensor_engine.primitives import of
from tensor_engine.primitives.norm import NORM_EXECUTION_FLOOR
from tensor_engine.readings import reading
from tensor_engine.rules import ParamScales
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.solve import Estimate, evaluate, path_change
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import activation_energy_share
from tests.slope_null import SETS, Mean, expected_miss, log_slope
from tests.test_gradient_checks import SEEDS, _shipped

WIDTHS = (64, 256, 1024)
SHIFT = -8.0            # P(N(0, O(1)) > 8) ~ 1e-15: relu6' vanishes on the input's whole support
CAP_SHIFT = -25.0       # tanh(.) - 25 lies in [-26, -24], where the decay gate sits on its cap (x <= -19): phi' = 0
GATE_SECANT_FLOOR = 5 * math.exp(-5) / 11


def relu6_net() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.bias(g.linear(g.input("x", d_in, encoding="dense"), n, "W"), "b", zero_init=False)
    g.loss(g.linear(g.act(h, "relu6", name="a"), d_out, "W_out"), CROSS_ENTROPY)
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


def test_the_vjp_premise_covers_the_gradients_a_vanishing_derivative_kills():
    g = relu6_net()
    d = derive_for(g, ADAM)
    assert attains_table()[("act", "backward", "act_backward", 0, "relu6: in0: g")] == (
        "conditional", ATTAINED_ACT_VJP.name)
    assert not d.unattained_grads[0] and ATTAINED_ACT_VJP in d.stated and ATTAINED_ACT_VJP in d.param_stated["W"]
    assert not [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    transient = orders(d, ADAM, damping=False)
    assert ATTAINED_ACT_VJP in transient.stated
    assert transient.estimate("grad", "W", 1).status == transient.estimate("grad", "W_out", 1).status == "exact"
    report = damping(d, ADAM, steps=1)
    assert ATTAINED_ACT_VJP in report.derivation.stated
    assert report.steps["W"][0].status == report.update("W", 1).status == report.update("W_out", 1).status == "exact"
    sizes = {"in": 8, "hidden": WIDTHS[0], "out": 4}
    shifted = activation_energy_share(_shipped(g, sizes, edit=lambda m: m.params["b__0"].fill_(SHIFT)), seeds=SEEDS)
    assert "a VJP" in shifted.refuted
    assert activation_energy_share(_shipped(g, sizes), seeds=SEEDS).confirmed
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
    under the stated VJP energy premise."""
    g = capped_gate_net()
    d = derive_for(g, ADAM)
    assert attains_table()[("act", "backward", "act_backward", 0, "bounded_decay: in0: g")] == (
        "conditional", ATTAINED_ACT_VJP.name)
    assert ATTAINED_ACT_VJP in d.stated
    premises = {ATTAINED_ACT_CHANGE, ATTAINED_ACT_FORWARD, ATTAINED_ACT_VJP}
    stripped = replace(d, stated=tuple(s for s in d.stated if s not in premises))
    for run in (orders(d, ADAM), orders(stripped, ADAM, reading=d.assumptions)):
        assert premises <= set(run.stated)
        assert run.estimate("grad", "W", 1).status == "exact"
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


@pytest.mark.parametrize("regime, variant, claim, range_prefix", [
    ("gate", "bounded_decay", "act_lipschitz", None),
    ("bounded", "exp", "act_exp_lipschitz", "bounded input range"),
    ("subgaussian", "exp (subgaussian)", "act_exp_subgaussian_change", "sub-Gaussian input"),
])
def test_activation_lower_readings_at_derived_and_fixed_scales(regime, variant, claim, range_prefix):
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, g.dim("hidden", width=1), "W")
    if regime == "bounded":
        h = g.act(h, "bounded_decay", "bounded")
    a = g.act(h, "bounded_decay" if regime == "gate" else "exp", "a")
    g.loss(g.linear(a, g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    key = ("act", "delta", claim, 0, f"{variant}: dx0")
    assert attains_table()[key] == ("conditional", ATTAINED_ACT_CHANGE.name)
    assert READINGS[key] is ATTAINED_ACT_CHANGE
    for result in (d, evaluate(d.graph, d.scales, d.assumptions, d.evaluated_factors), reading(d, d.scales)):
        assert {ATTAINED_ACT_CHANGE, ATTAINED_ACT_VJP} <= set(result.stated)
        assert result.delta[h.name] is not None and result.attained_delta[h.name] == result.delta[h.name]
        assert result.delta[a.name] == result.attained_delta[a.name] == result.attained_delta[h.name]
        assert result.own[a.name] is not None and result.attained_own[a.name] == result.own[a.name]
        assert result.grad["W"] is not None and "W" not in result.unattained_grads[0]
        if range_prefix is not None:
            premise = next(s for s in result.stated if s.name == f"{range_prefix} at a")
            assert claim in premise.consequence
            assert "partial" in premise.statement and "endpoint" in premise.statement


@pytest.mark.parametrize("fn", ["bounded_decay", "exp", "identity", "leaky_relu"])
def test_full_activation_change_does_not_witness_a_cancelled_own_aggregate(fn):
    x = torch.zeros(1, dtype=torch.float64)
    shared, local, prop = (torch.full_like(x, v) for v in (0.5, -0.5, 0.25))
    base = torch_ops.act(x, fn)
    for part in (shared, local, prop):
        assert torch.count_nonzero(torch_ops.act(x + part, fn) - base) == 1
        assert _in_range_energy_share(x, part) == 1
    full = shared + local + prop
    assert _in_range_energy_share(x, full) == 1
    assert full.square().mean() == shared.square().mean() / 4
    assert torch.count_nonzero(torch_ops.act(x + full, fn) - base) == 1
    assert torch.equal(torch_ops.act(x + (shared + local), fn), base)
    assert "own aggregate" in ATTAINED_ACT_CHANGE.statement and "largest witnessed part" in ATTAINED_ACT_CHANGE.statement


@pytest.mark.parametrize("fn", ["bounded_decay", "exp"])
def test_whole_tensor_input_moment_does_not_bound_the_vjp_on_matched_entries(fn):
    """The deterministic vectors are independent as random vectors, but their matched entry energies coincide."""
    for width in (4096, 16384):
        x = torch.zeros(width, dtype=torch.float64)
        g = torch.zeros_like(x)
        x[0], g[0] = (-40 if fn == "bounded_decay" else -math.sqrt(width)), math.sqrt(width)
        x.requires_grad_()
        (vjp,) = torch.autograd.grad(torch_ops.act(x, fn), x, g)
        assert x.square().mean() <= 1 and g.square().mean() == 1
        if fn == "bounded_decay":
            assert torch.count_nonzero(vjp) == 0
        else:
            assert vjp.square().mean().item() == pytest.approx(math.exp(-2 * math.sqrt(width)), rel=1e-12, abs=0)


def test_bounded_exp_vjp_can_underflow_in_the_float32_kernel():
    x = torch.full((4,), -128.0, dtype=torch.float32, requires_grad=True)
    (vjp,) = torch.autograd.grad(torch_ops.act(x, "exp"), x, torch.ones_like(x))
    assert torch.count_nonzero(vjp) == 0
    key = ("act", "backward", "act_exp_backward", 0, "exp: in0: g")
    assert READINGS[key] is ATTAINED_ACT_VJP


def test_leaky_relu_negative_branch_can_underflow_in_float32():
    for width in (1, 64):
        x = -torch.ones(width, dtype=torch.float32, requires_grad=True)
        y = torch_ops.act(x, "leaky_relu@1e-50")
        (vjp,) = torch.autograd.grad(y, x, torch.ones_like(x))
        assert torch.count_nonzero(y) == torch.count_nonzero(vjp) == 0

    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W")
    a = g.act(h, "leaky_relu", "a", negative_slope=1e-50)
    g.loss(g.linear(a, g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    for direction, claim, role, premise in (
        ("forward", "act_leaky_relu_forward", "x0", ATTAINED_ACT_FORWARD),
        ("backward", "act_backward", "in0: g", ATTAINED_ACT_VJP),
    ):
        key = ("act", direction, claim, 0, f"leaky_relu: {role}")
        assert attains_table()[key] == ("conditional", premise.name)
        assert READINGS[key] is premise and premise in d.stated


def test_bounded_exp_execution_range_excludes_overflow_at_change_endpoints():
    x, dx = torch.tensor([100.0], dtype=torch.float32), torch.tensor([1.0], dtype=torch.float32)
    start, end = torch_ops.act(x, "exp"), torch_ops.act(x + dx, "exp")
    assert start.isinf().all() and end.isinf().all() and (end - start).isnan().all()

    g = Graph()
    h = g.act(g.input("x", g.dim("in"), encoding="dense"), "tanh", "bounded")
    a = g.act(g.offset(h, "shift", value=100.0), "exp", "a")
    premise = next(s for s in of(a.producer).stated(a.producer) if s.name == "bounded input range at a")
    assert "act_exp_lipschitz" in premise.consequence
    assert "both endpoints of every full or partial change" in premise.statement
    assert "finite inputs and outputs" in premise.statement and "in the execution dtype" in premise.statement


def test_nonpositive_exp_attained_reading_states_partial_endpoints():
    x, part = torch.tensor([-1.0]), torch.tensor([4.0])
    base = torch_ops.act(x, "exp")
    assert torch.equal(torch_ops.act(x + (part - part), "exp"), base)
    assert ((torch_ops.act(x + part, "exp") - base) > part.abs()).all()

    g = Graph()
    h = g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W")
    neg = g.scale(g.act(h, "relu"), Mono(), "neg", base_factor=-1.0)
    a = g.act(neg, "exp", "a")
    g.loss(g.linear(a, g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    key = ("act", "backward", "act_exp_nonpositive_backward", 0, "exp (nonpositive): in0: g")
    assert READINGS[key] is ATTAINED_ACT_VJP
    for result in (d, reading(d, d.scales)):
        premise = next(s for s in result.stated if s.name == "nonpositive input at a")
        assert "act_exp_nonpositive_change" in premise.consequence
        assert "both endpoints x and x + d are entrywise nonpositive for every full or partial change" in premise.statement
        assert result.delta[a.name] is not None and result.attained_delta[a.name] == result.delta[a.name]
        assert {ATTAINED_ACT_CHANGE, ATTAINED_ACT_VJP} <= set(result.stated)
        assert result.grad["W"] is not None and "W" not in result.unattained_grads[0]
    assert premise in orders(d, ADAM).stated


def test_damping_reads_relu_change_given_its_premise_with_an_attained_bypass_update():
    h, dh = torch.tensor([-2.0], requires_grad=True), torch.tensor([0.5])
    a = torch_ops.act(h, "relu")
    (passed,) = torch.autograd.grad((h + a).sum(), h)
    assert (passed == 1).all() and torch.equal(torch_ops.act(h + dh, "relu"), a)

    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W")
    a = g.act(h, "relu", "a")
    y = g.add(h, a, "y")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    assert ATTAINED_ACT_VJP in d.stated
    report = damping(replace(d, stated=tuple(s for s in d.stated if s is not ATTAINED_ACT_VJP)), ADAM, steps=1)
    assert report.update("W", 1).status == "exact"
    assert report.change[0][h.name].status == "exact"
    assert report.change[0][a.name].status == "exact"
    assert ATTAINED_ACT_CHANGE in report.change[0][a.name].stated
    assert {ATTAINED_ACT_CHANGE, ATTAINED_ACT_VJP} <= set(report.derivation.stated)


def test_attained_readout_step_reads_the_built_relu6_vjp_given_its_premise():
    x = torch.ones(1)
    w = torch.full((1, 1), 1 / 8, requires_grad=True)
    v = torch.zeros(1, 2, requires_grad=True)

    def output():
        h = torch.cat((torch_ops.linear(x, w, 1, 1) + 8, x))
        assert 0 < h[1] <= 6 and h[1].square() / h.square().sum() > 0
        return torch_ops.linear(torch_ops.act(h, "relu6"), v, 1, 1)

    first = output()
    dw, dv = torch.autograd.grad(first.sum(), (w, v))
    assert dw.count_nonzero() == 0 and dv.count_nonzero() == v.numel()
    with torch.no_grad():
        v.sub_(dv)
    second = output()
    assert second.item() != first.item()
    assert torch.autograd.grad(second.sum(), w)[0].count_nonzero() == 0

    g = Graph()
    one, part, joined = g.dim("one", base_size=1), g.dim("part", base_size=1), g.dim("joined", base_size=2)
    h = g.offset(g.linear(g.input("x", one, encoding="dense"), part, "W"), "shift", value=8)
    a = g.act(g.concat([h, g.input("ones", part, encoding="dense")], (joined,), "concat"), "relu6")
    y = g.linear(a, one, "V", zero_init=True)
    g.loss(y)
    d = derive_for(g, SGD)
    transient = orders(d, SGD, damping=False)
    report = damping(d, SGD, steps=2)
    assert {ATTAINED_ACT_FORWARD, ATTAINED_ACT_VJP} <= set(report.derivation.stated)
    assert ATTAINED_ACT_VJP in transient.stated
    assert transient.estimate("grad", "W", 1) is None
    assert transient.estimate("grad", "W", 2).status == "exact"
    assert report.change[0][y.name].status == "exact"
    assert report.training["W"].status == "exact"
    assert report.steps["W"][1].built
    assert report.steps["W"][1].grad.status == "exact"
    assert report.update("W", 2).status == "exact"


@pytest.mark.parametrize("eps", (0.0, 1.0))
def test_relu6_whole_tensor_attainment_does_not_supply_a_row_divisor(eps):
    for n in (16, 256):
        row = torch.cat((-torch.ones(n // 2), torch.full((n // 2,), 1 / n))).double()
        x = torch.stack((torch.ones_like(row), row)).requires_grad_()
        dy = torch.zeros_like(x)
        dy[1, ::2], dy[1, 1::2] = 1, -1
        a = torch_ops.act(x, "relu6")
        assert a.square().sum() / x.square().sum() > 2 / 3
        assert a.square().mean() >= 1 / 2
        assert a[1].square().mean().sqrt().item() == pytest.approx(1 / (math.sqrt(2) * n))
        (dx,) = torch.autograd.grad(torch_ops.norm(a, (-1,), eps=eps), x, dy)
        assert dx.square().mean().sqrt().item() == pytest.approx(1 / (2 * math.sqrt(eps + 1 / (2 * n**2))))

    g = Graph()
    h = g.act(g.input("x", g.dim("features", width=1), encoding="dense"), "relu6", "a")
    y = g.norm(h, "rms", gain=False, eps=eps)
    g.loss(g.linear(y, g.dim("out"), "V"))
    d = derive_for(g, SGD)
    for result in d, evaluate(g, d.scales, d.assumptions, d.evaluated_factors):
        assert result.forward_read(h.name).status == "exact"
        assert ATTAINED_ACT_FORWARD in result.forward_read(h.name).stated
        premises = [s for s in result.stated if s.name == "attained divisors"]
        if eps:
            assert not premises
        else:
            (premise,) = premises
            assert "forward scales of a," in premise.statement
            assert "each executed reduction group's denominator" in premise.statement


@pytest.mark.parametrize(("dtype", "eps", "finite"), [
    (torch.float16, 1e-12, False),
    (torch.float64, 1e-12, True),
    (torch.float64, 0.0, False),
])
def test_relu6_zero_row_reads_the_executed_divisor(dtype, eps, finite):
    x = torch.tensor([[1., 1.], [-1., -1.]], dtype=dtype)
    a = torch_ops.act(x, "relu6")
    assert a.square().sum() == x.square().sum() / 2
    y = torch_ops.norm(a, (-1,), eps=eps).detach()
    v = torch.ones(1, 2, dtype=dtype, requires_grad=True)
    (dv,) = torch.autograd.grad(torch_ops.linear(y, v, 1, 1)[1].sum(), v)
    assert y[0].isfinite().all()
    if finite:
        assert y[1].count_nonzero() == dv.count_nonzero() == 0
    else:
        assert y[1].isnan().all() and dv.isnan().all()

    g = Graph()
    a = g.act(g.input("x", g.dim("features", width=1), encoding="dense"), "relu6", "a")
    y = g.norm(a, "rms", gain=False, eps=eps)
    g.loss(g.linear(g.stop_gradient(y), g.dim("out"), "V"))
    d = derive_for(g, SGD)
    missed = []
    for result in d, evaluate(g, d.scales, d.assumptions, d.evaluated_factors):
        assert ATTAINED_ACT_FORWARD in result.forward_read(a.name).stated
        if eps:
            assert NORM_EXECUTION_FLOOR in result.gradient_read("V").stated
        else:
            (premise,) = [s for s in result.stated if s.name == "attained divisors"]
            read = result.forward_read(y.name)
            if read.status == "exact" and premise not in read.stated:
                missed.append(read.status)
            else:
                assert read.status == "undetermined" or premise in read.stated
    if not eps:
        expected_miss(missed, "MF2: typed forward loses the executed row-divisor premise")


def test_detached_relu_readout_gradient_inherits_its_activation_premise():
    for n in WIDTHS:
        x = torch.cat((-torch.ones(n // 2), torch.full((n // 2,), 1 / n))).double()
        v = torch.ones(1, n, dtype=x.dtype, requires_grad=True)
        h = torch_ops.act(x, "relu").detach()
        (dv,) = torch.autograd.grad(torch_ops.linear(h, v, 1, 1).sum(), v)
        assert x.square().mean() >= 1 / 2
        assert dv.count_nonzero() == n // 2
        assert dv.square().mean().sqrt().item() == pytest.approx(1 / (n * math.sqrt(2)))

    g = Graph()
    x = g.input("x", g.dim("features", width=1), encoding="dense")
    a = g.act(x, "relu", "a")
    h = g.stop_gradient(a)
    g.loss(g.linear(h, g.dim("out", base_size=1), "V"))
    d = derive_for(g, SGD)
    assert d.forward_read(h.name).status == d.gradient_read("V").status == "exact"
    assert ATTAINED_ACT_FORWARD in d.forward_read(h.name).stated
    assert d.gradient_read(a.name, parameter=False) is None
    assert ATTAINED_ACT_FORWARD in parameterize(d, SGD)["V"].assumes


def _capped_writer():
    g = Graph()
    one, joined = g.dim("one", base_size=1), g.dim("joined", base_size=2)
    h = g.linear(g.input("x", one, encoding="dense"), one, "U", zero_init=True)
    shifted = g.offset(h, "shift", value=8)
    a = g.act(g.concat([shifted, g.input("ones", one, encoding="dense")], (joined,), "concat"), "relu6")
    g.loss(a)
    return g, h, one


def _executed_capped_writer(u):
    x = torch.ones(1, dtype=u.dtype)
    h = torch_ops.linear(x, u, 1, 1)
    z = torch.cat((h + 8, x))
    assert z[1].square() / z.square().sum() == z.new_tensor(1 / 65)
    return h, torch_ops.act(z, "relu6")


def test_trained_detached_relu6_needs_the_energy_share_at_the_read_state():
    x = torch.ones(1, dtype=torch.float64)
    u = torch.zeros(1, 1, dtype=x.dtype, requires_grad=True)
    v = torch.ones_like(u, requires_grad=True)
    for step, sign in enumerate((1, -1)):
        h = 1 + torch_ops.linear(x, u, 1, 1)
        a = torch_ops.act(h, "relu6").detach()
        y = torch_ops.linear(a, v, 1, 1)
        du, dv = torch.autograd.grad(h.sum() + y.sum(), (u, v))
        assert h.item() == sign and h.square().mean().item() == 1
        assert dv.item() == a.item() == int(step == 0)
        assert du.item() == 1
        with torch.no_grad():
            u.sub_(du, alpha=2)

    g = Graph()
    one = g.dim("one", base_size=1)
    h = g.offset(g.linear(g.input("x", one, encoding="dense"), one, "U", zero_init=True), "shift", value=1)
    a = g.act(h, "relu6")
    g.loss(h)
    g.loss(g.linear(g.stop_gradient(a), one, "V"))
    d = derive_for(g, SGD)
    assert d.gradient_read(a.name, parameter=False) is None
    run = orders(d, SGD, damping=False)
    assert run.bracketed
    for bracket in (run, run.lower):
        read = bracket.estimate("grad", "V", 2)
        assert ATTAINED_ACT_FORWARD in read.stated
        assert "each trained step and layer" in ATTAINED_ACT_FORWARD.statement
        assert "even under init-scale coherence" in ATTAINED_ACT_FORWARD.statement
        assert ATTAINED_ACT_FORWARD.consequence == ("act_forward_attainment",)


def test_fixed_scale_cache_preserves_upper_update_and_growth():
    from tensor_engine import rule_memo

    for n in WIDTHS:
        x = torch.ones(1, dtype=torch.float64)
        u = torch.zeros(n, 1, dtype=x.dtype, requires_grad=True)
        v = torch.ones(1, n, dtype=x.dtype, requires_grad=True)
        h = torch_ops.linear(x, u, 1, 1)
        (du,) = torch.autograd.grad(h.sum(), u)
        with torch.no_grad():
            u.sub_(du, alpha=1 / n)
        h = torch_ops.linear(x, u, 1, 1)
        (dv,) = torch.autograd.grad(torch_ops.linear(h.detach(), v, 1, 1).sum(), v)
        torch.testing.assert_close(h, torch.full_like(h, -1 / n))
        torch.testing.assert_close(dv, torch.full_like(dv, -1 / n))

    g = Graph()
    one, width = g.dim("one", base_size=1), g.dim("hidden", width=1)
    h = g.linear(g.input("x", one, encoding="dense"), width, "U", zero_init=True)
    g.loss(h, MSE)
    g.loss(g.linear(g.stop_gradient(h), one, "V"), MSE)
    zero, readout = Mono(), Mono.of(width=-1)       # V reads the width-n h: a readout init keeps its output O(1)
    premise = Stated("bounded writer step", "The supplied update and its accumulation are upper bounds.")
    upper = Estimate(zero, "upper_bound", (premise,))
    exact = {"U": ParamScales(None, zero, zero), "V": ParamScales(readout, readout)}
    bounded = exact | {"U": ParamScales(None, zero, zero, mu_read=upper, grown_read=upper)}
    with rule_memo.scope():
        plain, weak, again = evaluate(g, exact), evaluate(g, bounded), evaluate(g, bounded)
    assert plain.gradient_read("V").status == "exact"
    for result in (weak, again):
        assert result.scales["U"].mu_read == result.scales["U"].grown_read == upper
        assert result.gradient_read("U").status == "exact"
        for read in (result.change_read(h.name), result.gradient_read("V")):
            assert read.value == zero and read.status == "upper_bound" and premise in read.stated
    path = path_change(weak, "U", [])[h.name]
    assert path.value == zero
    missed = path.status == "exact" and premise not in path.stated
    assert missed or (path.status == "upper_bound" and premise in path.stated)
    expected_miss(["exact order zero without the supplied premise"] if missed else [],
                  "MF3: path_change drops the supplied upper update reading")


def test_precision_reads_capped_writer_update_and_weight_given_the_vjp_premise():
    from tensor_engine.precision.range import Kind, Regime, stored_tensors
    from tensor_engine.sde import Undetermined

    u = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
    _, activation = _executed_capped_writer(u)
    (du,) = torch.autograd.grad(activation.sum(), u)
    with torch.no_grad():
        u.sub_(du)
    assert du.count_nonzero() == u.count_nonzero() == 0
    g, _, _ = _capped_writer()
    d = derive_for(g, SGD)
    assert d.gradient_read("U").status == "exact" and ATTAINED_ACT_VJP in d.gradient_read("U").stated
    stored, stated = stored_tensors(d, SGD)
    rows = {row.kind: row for row in stored if row.name == "U" and row.regime is Regime.TRAINED}
    assert ATTAINED_ACT_VJP in stated and ATTAINED_ACT_VJP in rows[Kind.GRADIENT].assumes
    for kind in (Kind.GRADIENT, Kind.UPDATE, Kind.WEIGHT, Kind.EFFECTIVE_WEIGHT):
        assert not isinstance(rows[kind].rms, Undetermined)


def test_attained_growth_witnesses_a_second_step_gradient_given_its_premise(monkeypatch):
    from importlib import import_module

    u = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
    v = torch.ones_like(u, requires_grad=True)
    for _ in range(2):
        h, a = _executed_capped_writer(u)
        y = torch_ops.linear(h.detach(), v, 1, 1)
        du, dv = torch.autograd.grad(a.sum() + y.sum(), (u, v))
        assert du.count_nonzero() == dv.count_nonzero() == 0
        with torch.no_grad():
            u.sub_(du)
            v.sub_(dv)
        assert u.count_nonzero() == 0

    g, h, one = _capped_writer()
    g.loss(g.linear(g.stop_gradient(h), one, "V"))
    d = derive_for(g, SGD)
    onset = import_module("tensor_engine.onset")
    carried = []
    real = onset.state

    def record(derivation, scales, assumptions, *args, **kwargs):
        if "earliest" in kwargs and scales["U"].grown_read is not None:
            carried.append((scales["U"].grown_read.status, kwargs["earliest"]["U"].grown_read.status))
        return real(derivation, scales, assumptions, *args, **kwargs)

    monkeypatch.setattr(onset, "state", record)
    run = orders(replace(d), SGD, damping=False)       # fresh orders_memo (init=False: default_factory)
    assert carried and set(carried) == {("exact", "exact")}
    for bracket in (run, run.lower):
        assert ATTAINED_ACT_VJP in bracket.stated
        assert bracket.estimate("grad", "V", 1) is None
        assert bracket.estimate("grad", "V", 2).status == "exact"
        assert bracket.first("grad", "V") == 2


def test_adam_eps_is_sized_at_the_attained_gradient_given_its_premise():
    from tensor_engine.onset import _damps_nothing
    from tensor_engine.torch_optim import EngineOptimizer

    u = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
    _, a = _executed_capped_writer(u)
    (du,) = torch.autograd.grad(a.sum(), u)
    assert du.count_nonzero() == 0 and a.square().mean() > 0

    g, _, _ = _capped_writer()
    d = derive_for(g, ADAM)
    free = orders(d, ADAM, damping=False)
    assert free.bracketed
    assert d.gradient_read("U").status == "exact" and ATTAINED_ACT_VJP in d.param_stated["U"]
    assert free.at("grad", "U", 1) == free.steady["grad"]["U"]
    assert _damps_nothing(d, ADAM, free)
    assert d.params["U"].eps_gradient is not None and EPS_DAMPED_ONSET not in d.param_stated["U"]
    assert orders(d, ADAM).estimate("update", "U", 1).status == "exact"
    r = d.params["U"]
    transform = ADAM.transform_for(r.param, r.geometry)
    opt = EngineOptimizer([{"params": [u], "optimizer": ADAM, "transform": transform,
                            "lr": 1.0, "eps": free.at("grad", "U", 1).value({}), "betas": (0.9, 0.99)}],
                          record_damping=True)
    u.grad = du
    opt.step()
    assert u.count_nonzero() == 0 and opt.damped[u][0][0].size() is None     # a zero operand: nothing damped


def test_adam_undamped_shortcut_accepts_the_attained_projection_slice():
    from tensor_engine import parts
    from tensor_engine.onset import _damps_nothing
    from tensor_engine.torch_optim import EngineOptimizer

    g = Graph()
    one = g.dim("in", base_size=1)
    whole = g.dim("whole", width=1, base_size=32)
    half = g.dim("half", width=1, base_size=16)
    h = g.linear(g.input("x", one, encoding="dense"), whole, "U", zero_init=True)
    first = g.slice(h, (half,), "first", select={0: (Fraction(0), Fraction(1, 2))})
    second = g.slice(h, (half,), "second", select={0: (Fraction(1, 2), Fraction(1))})
    shifted = g.add(second, g.input("shift", half, encoding="dense"), "shifted")
    g.loss(first, MSE)
    g.loss(g.act(shifted, "relu6"), MSE)
    d = derive_for(g, ADAM)
    r = d.params["U"]
    transform = ADAM.transform_for(r.param, r.geometry)

    for n in (16, 256):
        u = torch.zeros(2 * n, 1, dtype=torch.float64, requires_grad=True)
        h = torch_ops.linear(torch.ones(2, 1, dtype=u.dtype), u, 1, 1)
        z = h[:, n:] + h.new_tensor([[1.], [8.]])
        weak = torch_ops.act(z, "relu6")
        assert (z[0].square().sum() / z.square().sum()).item() == pytest.approx(1 / 65)
        (du,) = torch.autograd.grad(h[:, :n].sum() + (weak * h.new_tensor([[1 / n], [1.]])).sum(), u)
        torch.testing.assert_close(du[:n], torch.full_like(du[:n], 2))
        torch.testing.assert_close(du[n:], torch.full_like(du[n:], 1 / n))
        u.grad = du
        opt = EngineOptimizer([{"params": [u], "optimizer": ADAM, "transform": transform,
                                "lr": 1.0, "eps": 1.0, "betas": (0.9, 0.99)}])
        opt.step()
        torch.testing.assert_close(u[:n], torch.full_like(u[:n], -2 / 3))
        torch.testing.assert_close(u[n:], torch.full_like(u[n:], -1 / (n + 1)))

    free = orders(d, ADAM, damping=False)
    slices = parts.slice_steps(d, ADAM)["U"]
    assert any(r.slice == "second" for r in slices) and all(r.estimate.status == "exact" for r in slices)
    assert free.bracketed and all(r.status == "exact" for r in free.gradient_reads("U"))
    assert r.eps_gradient is not None and EPS_DAMPED_ONSET not in d.param_stated["U"]
    assert ATTAINED_ACT_VJP in d.param_stated["U"]
    assert _damps_nothing(d, ADAM, free)
    run = orders(d, ADAM)
    assert run.estimate("update", "U", 1).status == "exact"


def _relu_weak_columns(n):
    x = torch.cat((-torch.ones(n // 2, dtype=torch.float64), torch.full((n // 2,), 1 / n, dtype=torch.float64)))
    return torch_ops.act(x, "relu")


def test_adam_damping_reads_the_concat_columns_given_the_forward_premise():
    from tensor_engine.onset import _damps_nothing
    from tensor_engine.torch_optim import EngineOptimizer

    g = Graph()
    left, right = (g.dim(name, width=1, base_size=16) for name in ("left", "right"))
    strong = g.input("strong", left, encoding="dense")
    active = g.act(g.input("weak", right, encoding="dense"), "relu")
    joined = g.concat([strong, active], (g.dim("joined", width=1, base_size=32),), "joined")
    g.loss(g.linear(joined, g.dim("out", base_size=1), "V"))
    d = derive_for(g, ADAM)
    r = d.params["V"]
    transform = ADAM.transform_for(r.param, r.geometry)
    for n in (16, 256):
        weak = _relu_weak_columns(n)
        x = torch.cat((torch.ones_like(weak), weak))
        v = torch.zeros(1, 2 * n, dtype=x.dtype, requires_grad=True)
        (dv,) = torch.autograd.grad(torch_ops.linear(x, v, 1, 1).sum(), v)
        torch.testing.assert_close(dv[0, :n], torch.ones_like(weak))
        torch.testing.assert_close(dv[0, n:], weak)
        v.grad = dv
        opt = EngineOptimizer([{"params": [v], "optimizer": ADAM, "transform": transform,
                                "lr": 1.0, "eps": 1.0, "betas": (0.9, 0.99)}])
        opt.step()
        torch.testing.assert_close(v[0, :n], torch.full_like(weak, -1 / 2))
        torch.testing.assert_close(v[0, n:3 * n // 2], torch.zeros_like(weak[:n // 2]))
        torch.testing.assert_close(v[0, 3 * n // 2:], torch.full_like(weak[n // 2:], -1 / (n + 1)))
    # the executed columns fall as 1/n: the engine reads them at order 0 under the forward premise this input breaks
    assert r.eps_gradient is not None and EPS_DAMPED_ONSET not in d.param_stated["V"]
    assert ATTAINED_ACT_FORWARD in d.param_stated["V"]
    assert _damps_nothing(d, ADAM, orders(d, ADAM, damping=False))
    report = damping(d, ADAM, steps=1)
    assert ATTAINED_ACT_FORWARD in report.derivation.stated
    assert report.update("V", 1).status == "exact"


def test_tp_forward_comparison_flags_a_smaller_order_the_relu_premise_excludes():
    from tensor_engine.onset import init_forward
    from tensor_engine.tp.compare import scalar_exp, verdicts

    for n in (16, 256):
        rms = _relu_weak_columns(n).square().mean().sqrt().item()
        assert n * rms == pytest.approx(1 / math.sqrt(2))
    g = Graph()
    a = g.act(g.input("x", g.dim("features", width=1), encoding="dense"), "relu", "a")
    g.loss(g.linear(a, g.dim("out", base_size=1), "V"))
    d = derive_for(g, SGD)
    assert d.forward_read(a.name).status == "exact" and ATTAINED_ACT_FORWARD in d.forward_read(a.name).stated
    nominal = scalar_exp(init_forward(d)[a.name])
    assert nominal == 0
    rows = [("forward", a.name, 0, Fraction(-1), 1 / math.sqrt(2))]
    (row,) = verdicts(rows, {("forward", a.name): nominal})
    assert (row.verdict, row.kind) == ("TP smaller", "real")


@pytest.mark.parametrize("upstream", [False, True])
def test_a_divisor_premise_reaches_the_parameters_on_both_sides_of_it(upstream):
    """The relu forward premise a divisor's floor rests on reaches the parameter reading its quotient (V, downstream)
    as well as any parameter its reciprocal's gradient lowers (W, upstream)."""
    g = Graph()
    x = g.input("x", g.dim("features", width=1), encoding="dense")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W") if upstream else x, "relu", "a")
    g.loss(g.linear(g.norm(h, "rms", gain=False, eps=0), g.dim("out"), "V"))
    d = derive_for(g, SGD)
    divisors = next(s for s in d.stated if s.name == "attained divisors")
    assert "a" in d.divisor_needs
    for name in d.params:
        assert {ATTAINED_ACT_FORWARD, divisors} <= set(d.param_stated[name])


def test_fixed_scale_divisor_audit_reuses_forward_evidence(monkeypatch):
    from tensor_engine import solve

    cases = {}
    for divided in (False, True):
        g = Graph()
        h = g.act(g.input("x", g.dim("features", width=1), encoding="dense"), "relu", "a")
        y = g.norm(h, "rms", gain=False, eps=0) if divided else h
        g.loss(g.linear(y, g.dim("out"), "V"))
        cases[divided] = derive_for(g, SGD)
    def unexpected(*args, **kwargs):
        pytest.fail("fixed-scale evaluation rebuilt symbolic forward alternatives")

    for name in ("_build_rows", "_role_terms", "_symbolic_forward"):
        monkeypatch.setattr(solve, name, unexpected)
    for divided, d in cases.items():
        result = solve.evaluate_resolved(d.graph, d.scales, d.assumptions, d.evaluated_factors)
        assert ("a" in result.divisor_needs) is divided


def test_bounded_exp_vjp_can_overflow_with_finite_forward():
    x = torch.tensor([80.], dtype=torch.float32, requires_grad=True)
    y = torch_ops.act(x, "exp")
    (dx,) = torch.autograd.grad(y, x, torch.full_like(y, 1e10))
    assert y.isfinite().all() and dx.isposinf().all()

    g = Graph()
    h = g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W")
    a = g.act(g.offset(g.act(h, "tanh"), "shift", value=80), "exp", "a")
    g.loss(g.linear(a, g.dim("out"), "V"))
    d = derive_for(g, SGD)
    for result in d, orders(d, SGD):
        premise = next(s for s in result.stated if s.name == "bounded input range at a")
        assert "real-valued map" in premise.statement and "VJP products in the execution dtype" in premise.statement


def test_exp_subgaussian_moments_allow_overflow_at_both_endpoints():
    x = torch.tensor([99., 100.], dtype=torch.float32)
    dx = torch.ones_like(x)
    for endpoint in x, x + dx:
        for lam in (-4, -2, 2, 4):
            assert torch.logsumexp(lam * endpoint.double(), 0) - math.log(x.numel()) <= lam ** 2 * 101 / 2
    assert dx.pow(4).mean() == dx.square().mean().square()
    assert (torch_ops.act(x + dx, "exp") - torch_ops.act(x, "exp")).isnan().all()

    g = Graph()
    h = g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W")
    a = g.act(h, "exp", "a")
    g.loss(g.linear(a, g.dim("out"), "V"))
    d = derive_for(g, SGD)
    for result in d, orders(d, SGD):
        premise = next(s for s in result.stated if s.name == "sub-Gaussian input at a")
        assert "real-valued map" in premise.statement
        assert "finite inputs and outputs at both endpoints of every full or partial change" in premise.statement


def test_float32_sigmoid_can_exceed_the_real_secant_bound():
    x = 0.5 + torch.arange(4096, dtype=torch.float32) * 2.0 ** -24
    dx, dy = x.diff(), torch_ops.act(x, "sigmoid").diff()
    assert (dx == 2.0 ** -24).all()
    assert (dy > dx / 4).any()


def test_float32_bounded_decay_vjp_overflows_before_its_real_bound():
    x = torch.tensor([-2.], dtype=torch.float32, requires_grad=True)
    g = torch.full_like(x, 2e38)
    y = torch_ops.act(x, "bounded_decay")
    (dx,) = torch.autograd.grad(y, x, g)
    assert (0 < y).all() and (y < 0.99).all() and dx.isneginf().all()
    x64 = x.detach().double().requires_grad_()
    (dx64,) = torch.autograd.grad(torch_ops.act(x64, "bounded_decay"), x64, g.double())
    assert dx64.isfinite().all() and (0 < dx64.abs()).all() and (dx64.abs() <= 1.25 * g.double()).all()

    graph = Graph()
    a = graph.act(graph.input("x", graph.dim("one", base_size=1), encoding="dense"), "bounded_decay")
    graph.loss(a)
    result = evaluate(graph, {})
    assert ACT_EXECUTION_ARITHMETIC in result.stated
    assert ACT_EXECUTION_ARITHMETIC.consequence == ("act_execution_upper",)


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

    g = Graph()
    h = g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W")
    t = g.act(h, "tanh", "t")
    a = g.act(t, "exp", "a")
    g.loss(g.linear(a, g.dim("out"), "W_out"))
    d = derive_for(g, ADAM)
    for result in (d, reading(d, d.scales)):
        assert ATTAINED_ACT_CHANGE in result.stated
        premise = next(s for s in result.stated if s.name == "bounded input range at a")
        assert "both endpoints of every full or partial change" in premise.statement
        assert result.delta[a.name] is not None and result.attained_delta[a.name] == result.delta[a.name]
    assert premise in orders(d, ADAM).stated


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
    assert table["act", "delta", "act_identity_change", 0, "identity: dx0"] == (
        "conditional", ATTAINED_ACT_CHANGE.name)
    assert table["act", "backward", "act_identity_backward", 0, "identity: in0: g"] == ("exact", "")


def test_identity_copies_a_rounded_endpoint_without_realizing_the_proposed_change():
    x = torch.ones(1, dtype=torch.float32, requires_grad=True)
    dx = torch.full_like(x, 2.0 ** -40)
    y = torch_ops.act(x, "identity")
    assert dx.count_nonzero() == 1 and torch.equal(torch_ops.act(x + dx, "identity"), y)
    (passed,) = torch.autograd.grad(y, x, dx)
    assert torch.equal(passed, dx)


def test_endpoint_slopes_do_not_witness_the_abs_secant():
    x = torch.tensor([-1.0, 1.0], requires_grad=True)
    y = torch_ops.act(x, "abs")
    (slopes,) = torch.autograd.grad(y.sum(), x)
    assert torch.equal(slopes.abs(), torch.ones_like(slopes))
    assert x[1] - x[0] == 2 and y[1] - y[0] == 0

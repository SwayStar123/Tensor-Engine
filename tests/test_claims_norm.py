"""Area Norm: the engine's norm rules compute from the claims in tensor_engine/claims/norm.py.

Per claim: (a) the claim's exponent equals what the current rule computes; (b) changing the claim's coefficient
changes the rule's output (tests marked ``needs rule integration`` fail until the rule is routed through the
claim: the rule must read ``rules.<CLAIM_NAME>``; see the integration snippets in the worker report).
"""
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, Mono, derive_for, rules, torch_ops
from tensor_engine.claims import (L2_NORM_BACKWARD, L2_NORM_BACKWARD_ADJOINT, L2_NORM_OUTPUT, RMS_NORM_BACKWARD,
                                  RMS_NORM_BACKWARD_ADJOINT, RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM)
from tensor_engine.model_zoo.models import hdit_graph, transformer
from tests.derivation_grid import derivation_cases
from tests.patching import patch_claim
from tests.rule_quantities import l2_shift as _l2_shift

F = Fraction
X, G, SIGMA = Mono.of(width=F(1, 3)), Mono.of(width=F(-1, 2), depth=F(1, 5)), Mono.of(width=F(-1, 4))
A = rules.Assumptions()


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def _l2_graph():
    """An l2 norm (with and without a gain) over a dim that grows with width."""
    g = Graph()
    h = g.input("x", g.dim("d", width=1))
    g.norm(g.norm(h, "l2_plain", gain=False, kind="l2"), "l2_gained", kind="l2")
    return g


def _norm_ops(kind):
    graphs = [transformer(n_layers=1), hdit_graph(), _l2_graph()]
    ops = [op for g in graphs for op in g.ops if op.kind == "norm" and op.attrs["norm_kind"] == kind]
    assert ops
    return ops


class _Ctx:
    """Minimal evaluation context for calling a forward/delta rule directly."""
    assumptions = A
    channel = "shared"

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _growing_l2_op():
    return next(op for op in _norm_ops("l2") if op.attrs["over"].size != Mono())


def _gain(op):
    """The ParamScales of a norm op: a gain of entry scale SIGMA if it has one, else None."""
    return rules.ParamScales(SIGMA, None) if op.param is not None else None


def test_norm_claims_exponent_readings():
    """The coefficients each claim carries, with the reading they implement."""
    assert RMS_NORM_BACKWARD.terms == ((("g", F(1)), ("gain", F(1)), ("x", F(-1))),)
    assert L2_NORM_BACKWARD.terms == ((("g", F(1)), ("gain", F(1)), ("size", F(-1, 2)), ("x", F(-1))),)
    assert L2_NORM_OUTPUT.terms == ((("gain", F(1)), ("size", F(-1, 2))),)
    assert RMS_NORM_BACKWARD_ADJOINT.terms == () and L2_NORM_BACKWARD_ADJOINT.terms == ()
    # the l2 norm's backward is the rms one with the l2 conversion (size^-1/2) added: same g, gain, x coefficients
    for name in ("g", "gain", "x"):
        assert L2_NORM_BACKWARD.coef(0, name) == RMS_NORM_BACKWARD.coef(0, name)
    assert L2_NORM_BACKWARD.coef(0, "size") == L2_NORM_OUTPUT.coef(0, "size")
    # a non-uniform gain: the same exponent reading as the uniform one (gain's entry scale)
    assert RMS_NORM_OUTPUT_NONUNIFORM.terms == RMS_NORM_OUTPUT.terms


def test_claim_exponent_equals_rule_forward_norm():
    """rules.forward: an rms norm's output scale is its gain's; an l2 norm's has the -size/2 conversion."""
    for op in _norm_ops("rms"):
        p = _gain(op)
        (got,) = rules.forward(op, [X], p, _Ctx())
        (claim,) = RMS_NORM_OUTPUT_NONUNIFORM.exponent(gain=p.sigma if p else Mono())
        assert got == claim
    for op in _norm_ops("l2"):
        p = _gain(op)
        (got,) = rules.forward(op, [X], p, _Ctx())
        (claim,) = L2_NORM_OUTPUT.exponent(gain=p.sigma if p else Mono(), size=op.attrs["over"].size)
        assert got == claim


def test_claim_exponent_equals_l2_shift():
    shifts = []
    for op in _norm_ops("l2"):
        (claim,) = L2_NORM_OUTPUT.exponent(gain=Mono(), size=op.attrs["over"].size)
        assert _l2_shift(op) == claim
        shifts.append(claim)
    assert Mono.of(width=F(-1, 2)) in shifts        # an l2 norm over a width-sized dim: entries d^-1/2
    for op in _norm_ops("rms"):
        assert _l2_shift(op) == Mono()


@pytest.mark.parametrize("kind", ["rms", "l2"])
def test_no_parameter_norm_requires_unit_fixed_gain_for_the_bare_execution_link(kind):
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.rulecheck_differential_shared import _op_fields

    graph = Graph()
    width = graph.dim("width", width=1, base_size=2)
    x = graph.input("x", width, encoding="dense")
    unit = graph.norm(x, "unit", gain=False, kind=kind, eps=0)
    scaled = graph.norm(x, "scaled", gain=False, kind=kind, eps=0, constant_gain=2)
    graph.loss(unit)
    graph.loss(scaled)
    model = GraphModel(graph, None, {}, Shape({"width": 2}, {"width": 1}, {})).double()
    row = torch.ones(1, 1, 2, dtype=torch.float64)
    (bare, doubled), _ = model(None, inputs={"x": row})
    torch.testing.assert_close(bare, torch_ops.norm(row, (-1,), eps=0, kind=kind))
    torch.testing.assert_close(doubled, 2 * bare)
    assert doubled.square().mean() > bare.square().mean()
    assert _op_fields(unit.producer, A)["norm_unit_fixed_gain"] == "1"
    assert _op_fields(scaled.producer, A)["norm_unit_fixed_gain"] == "0"
    assert rules.forward(unit.producer, [X], None, _Ctx()) == rules.forward(scaled.producer, [X], None, _Ctx())


def test_claim_exponent_equals_rule_backward_norm():
    """rules.backward: rms: g + gain - x; l2: g + gain - size/2 - x."""
    for op in _norm_ops("rms"):
        p = _gain(op)
        (got,) = rules.backward(op, [X], G, p, None, A)
        (claim,) = RMS_NORM_BACKWARD.exponent(g=G, gain=p.sigma if p else Mono(), x=X)
        assert got == claim
    for op in _norm_ops("l2"):
        p = _gain(op)
        (got,) = rules.backward(op, [X], G, p, None, A)
        (claim,) = L2_NORM_BACKWARD.exponent(g=G, gain=p.sigma if p else Mono(), size=op.attrs["over"].size,
                                             x=X)
        assert got == claim


# needs rule integration
def test_rms_norm_backward_claim_drives_the_rule(monkeypatch):
    op = next(op for op in _norm_ops("rms") if op.param is not None)
    p = _gain(op)
    changed = _with_terms(RMS_NORM_BACKWARD, ((("g", F(2)), ("gain", F(1)), ("x", F(-1))),))
    patch_claim(monkeypatch, rules, "RMS_NORM_BACKWARD", changed)
    assert rules.backward(op, [X], G, p, None, A) == [G * 2 + SIGMA - X]


# needs rule integration
def test_l2_norm_backward_claim_drives_the_rule(monkeypatch):
    op = _growing_l2_op()
    size = op.attrs["over"].size
    changed = _with_terms(L2_NORM_BACKWARD, ((("g", F(1)), ("gain", F(1)), ("size", F(-1, 3)), ("x", F(-1))),))
    patch_claim(monkeypatch, rules, "L2_NORM_BACKWARD", changed)
    assert rules.backward(op, [X], G, None, None, A) == [G - size / 3 - X]


# needs rule integration
def test_l2_norm_output_claim_drives_the_rule(monkeypatch):
    op = _growing_l2_op()
    size = op.attrs["over"].size
    changed = _with_terms(L2_NORM_OUTPUT, ((("gain", F(1)), ("size", F(-1, 3))),))
    patch_claim(monkeypatch, rules, "L2_NORM_OUTPUT", changed)
    assert _l2_shift(op) == -size / 3
    assert rules.forward(op, [X], None, _Ctx()) == [-size / 3]


@pytest.mark.parametrize("kind,row_factor", [("rms", 1 / 3), ("l2", 1), ("layer", 2 / 9)])
@pytest.mark.parametrize("eps", [0.0, 0.01])
def test_tangential_norm_vjp_can_exceed_the_whole_tensor_divisor_reading(kind, row_factor, eps):
    n = 64
    small, large = (1, n) if eps else (1 / n, 1)
    x = torch.tensor([[small, 0, 0], [large, 0, 0]], dtype=torch.float64, requires_grad=True)
    dy = torch.tensor([[0.0, 1, -1], [0, 1, -1]], dtype=x.dtype)
    (dx,) = torch.autograd.grad(torch_ops.norm(x, (-1,), eps=eps, kind=kind), x, dy)
    row_moments = x[:, 0].square() * row_factor
    torch.testing.assert_close(dx, dy / (row_moments[:, None] + eps).sqrt())
    read_ms = dy.square().mean() / row_moments.mean()
    assert dx.square().mean() / read_ms > n ** 2 / 8


def test_clamped_l2_backward_uses_epsilon_squared_in_its_floor():
    x = torch.tensor([0.005, 0.0], dtype=torch.float64, requires_grad=True)
    dy = torch.tensor([0.0, 1.0], dtype=x.dtype)
    eps = 0.01
    clamped = torch_ops.norm(x, (-1,), eps=eps, kind="l2", clamp=True)
    additive = torch_ops.norm(x, (-1,), eps=eps, kind="l2")
    (dx_clamped,) = torch.autograd.grad(clamped, x, dy)
    (dx_additive,) = torch.autograd.grad(additive, x, dy)
    torch.testing.assert_close(dx_clamped, dy / eps)
    torch.testing.assert_close(dx_additive, dy / (x.square().sum() + eps).sqrt())
    assert dx_clamped.square().mean() > dy.square().mean() / eps


@pytest.mark.parametrize("n", [16, 64])
def test_rms_floor_gain_spike_can_exceed_forward_and_backward_rms_gain_caps(n):
    eps = 0.25
    gain = torch.ones(n, dtype=torch.float64)
    gain[0] = n ** 0.5
    forward_x = torch.zeros_like(gain)
    forward_x[0] = (n * eps) ** 0.5
    y = torch_ops.norm(forward_x, (-1,), gain, eps=eps)
    assert y.square().mean().item() == pytest.approx(n / 2)
    assert y.square().mean() / gain.square().mean() > n / 4

    x = forward_x.roll(1).requires_grad_()
    dy = torch.zeros_like(gain)
    dy[0] = n ** 0.5
    (dx,) = torch.autograd.grad(torch_ops.norm(x, (-1,), gain, eps=eps), x, dy)
    assert dx.square().mean().item() == pytest.approx(n / (2 * eps))
    read_ms = gain.square().mean() * dy.square().mean() / eps
    assert dx.square().mean() / read_ms > n / 4


@pytest.mark.parametrize("kind", ["rms", "l2"])
def test_norm_at_zero_epsilon_requires_every_group_to_be_nonsingular(kind):
    x = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    y = torch_ops.norm(x, (-1,), eps=0.0, kind=kind)
    assert x.square().mean() > 0
    assert y[0].isnan().all() and y[1].isfinite().all()


def test_rms_change_requires_positive_divisors_at_both_endpoints():
    x = torch.tensor([1.0, -1.0], dtype=torch.float64)
    dx = torch.tensor([-1.0, 1.0], dtype=x.dtype)
    before, after = (torch_ops.norm(z, (-1,), eps=0.0) for z in (x, x + dx))
    assert before.isfinite().all() and (after - before).isnan().all()


@pytest.mark.parametrize("make, optimizer, assumptions", [
    pytest.param(make, optimizer, assumptions, id=label)
    for label, make, optimizer, assumptions, _ in derivation_cases()
    if label.split(" / ")[0] in {"transformer", "transformer_heads_qk_glu"}
])
def test_transformer_grid_settles_with_norm_changes_upper_only(make, optimizer, assumptions):
    d = derive_for(make(), optimizer, assumptions)
    assert d.settled, d.unsettled
    for op in d.graph.ops:
        name = op.output.name
        if op.kind == "attend":
            assert d.attained_forward.get(name) == d.forward[name], name
        if op.kind == "norm":
            assert d.delta[name] is not None, name
            assert name in d.exempt
            assert d.attained_delta.get(name) is None, name
            assert d.unattained_delta[name] == d.delta[name], name


def test_rms_norm_can_erase_a_relative_input_change():
    x = torch.tensor([1.0, -1.0], dtype=torch.float64)
    before = torch_ops.norm(x, (-1,), eps=0.0)
    after = torch_ops.norm(x + x, (-1,), eps=0.0)
    torch.testing.assert_close(before, x, rtol=0, atol=0)
    torch.testing.assert_close(after, before, rtol=0, atol=0)


def test_rms_norm_can_erase_a_gain_update():
    x = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
    gain = torch.ones_like(x)
    update = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=x.dtype)
    before, after = (torch_ops.norm(x, (-1,), g, eps=0.0) for g in (gain, gain + update))
    assert before.square().mean() > 0 and update.square().mean() > 0
    torch.testing.assert_close(after, before, rtol=0, atol=0)


@pytest.mark.parametrize("n", [16, 64])
def test_bounded_gain_values_do_not_control_the_weighted_gain_update(n):
    gain = torch.ones(n, dtype=torch.float64)
    update = torch.zeros_like(gain)
    update[0] = 1.0
    x = n ** 0.5 * update
    before, after = (torch_ops.norm(x, (-1,), g, eps=0.0) for g in (gain, gain + update))
    assert (after - before).square().mean().item() == pytest.approx(1.0)
    assert update.square().mean().item() == pytest.approx(1 / n)


def test_rms_norm_output_difference_reaches_twice_the_saturation_scale():
    x = torch.tensor([1.0, -1.0], dtype=torch.float64)
    y = torch_ops.norm(x, (-1,), eps=0.0)
    z = torch_ops.norm(-x, (-1,), eps=0.0)
    assert (y - z).square().mean().sqrt().item() == pytest.approx(2.0)


def test_normalized_residual_step_rms_does_not_bound_either_vjp():
    n, eps = 64, torch_ops.NORMALIZED_EPS
    x = torch.ones(n, dtype=torch.float64, requires_grad=True)
    branch = x.detach().clone().requires_grad_()
    step = torch.zeros_like(x)
    step[0] = n ** 0.5
    dy = torch.zeros_like(x)
    dy[0], dy[1] = (n / 2) ** 0.5, -(n / 2) ** 0.5
    dx, db = torch.autograd.grad(torch_ops.normalized_residual(x, branch, step), (x, branch), dy)
    read_ms = step.square().mean() * dy.square().mean() / (1 + eps)
    assert (db.square().mean() / read_ms).item() == pytest.approx(n / 2)
    assert dx.square().mean().item() == pytest.approx(((1 - n ** 0.5) ** 2 + 1) / (2 * (1 + eps)))


def test_normalized_residual_unit_input_rms_does_not_bound_its_mix_divisor():
    delta, eps = 1e-3, 1e-8
    x = torch.ones(2, dtype=torch.float64)
    branch = torch.full_like(x, -1 + 2 * delta, requires_grad=True)
    step = torch.full_like(x, 0.5)
    dy = torch.tensor([1.0, -1.0], dtype=x.dtype)
    (db,) = torch.autograd.grad(torch_ops.normalized_residual(x, branch, step, eps=eps), branch, dy)
    torch.testing.assert_close(db, 0.5 * dy / (delta ** 2 + eps) ** 0.5)
    assert db.square().mean() > 100 * dy.square().mean()


def test_normalized_residual_full_step_erases_stream_gradient():
    x = torch.ones(2, dtype=torch.float64, requires_grad=True)
    branch = torch.ones_like(x, requires_grad=True)
    dy = torch.tensor([1.0, -1.0], dtype=x.dtype)
    y = torch_ops.normalized_residual(x, branch, torch.ones_like(x))
    dx, db = torch.autograd.grad(y, (x, branch), dy)
    torch.testing.assert_close(dx, torch.zeros_like(x))
    torch.testing.assert_close(db, dy / (1 + torch_ops.NORMALIZED_EPS) ** 0.5)


@pytest.mark.parametrize("n", [16, 64])
def test_normalized_residual_can_lose_its_unit_order_forward_energy(n):
    eps = torch_ops.NORMALIZED_EPS
    x = torch.ones(n, dtype=torch.float64)
    branch = torch.full_like(x, -1 + 2 * eps ** 0.5 / n)
    y = torch_ops.normalized_residual(x, branch, torch.full_like(x, 0.5))
    assert branch.square().mean().item() == pytest.approx(1.0, abs=4 * eps ** 0.5 / n)
    assert y.square().mean().item() == pytest.approx(1 / (1 + n ** 2))


def test_norm_backward_radial_share_form():
    """rms_norm_backward / l2_norm_backward: with cos^2 = (u.x)^2 / (|u|^2 |x|^2) and r = ms/(ms+eps) (S/(S+eps) for
    l2), torch autograd of the executed torch_ops.norm gives mean(dx^2) = (1 - cos^2 r (2 - r)) mean(u^2)/(ms+eps)
    exactly, hence >= (1 - cos^2) mean(u^2)/(ms+eps); including a large eps (r well below 1) and a mostly radial u."""
    torch.manual_seed(0)
    n = 29
    for kind in ("rms", "l2"):
        for eps, radial in ((1e-12, 0.0), (0.3, 0.7), (2.0, 3.0)):
            x = torch.randn(1, n, dtype=torch.float64) * 0.5
            u = torch.randn(1, n, dtype=torch.float64) + radial * x
            xr = x.clone().requires_grad_(True)
            (dx,) = torch.autograd.grad(torch_ops.norm(xr, (-1,), eps=eps, kind=kind), xr, u)
            cos2 = ((u * x).sum() ** 2 / ((u * u).sum() * (x * x).sum())).item()
            base = (x * x).mean() if kind == "rms" else (x * x).sum()
            R = (base + eps).item()
            r = base.item() / R
            mu = (u * u).mean().item()
            got = (dx * dx).mean().item()
            assert abs(got - (1 - cos2 * r * (2 - r)) * mu / R) <= 1e-12 * mu / R
            assert got >= (1 - cos2) * mu / R * (1 - 1e-12)


def test_norm_claims_use_explicit_hypotheses_without_a_regime_object():
    """The identities declare their epsilon hypotheses directly. The engine's readings have separate stated links."""
    from dataclasses import replace
    from tensor_engine.assumptions import Stated
    from tensor_engine.claims import (GAIN_PARAM_GRADIENT, LAYER_NORM_BACKWARD, NORMALIZED_RESIDUAL_BACKWARD,
                                      NORMALIZED_RESIDUAL_FORWARD, NORMALIZED_RESIDUAL_STREAM_BACKWARD)
    for claim in (RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM, RMS_NORM_BACKWARD, LAYER_NORM_BACKWARD,
                  L2_NORM_OUTPUT, L2_NORM_BACKWARD, NORMALIZED_RESIDUAL_FORWARD, NORMALIZED_RESIDUAL_BACKWARD,
                  NORMALIZED_RESIDUAL_STREAM_BACKWARD):
        assert claim.regime is None and "Conditional:" not in claim.lean()
        assert "Conditional: changed condition" in replace(claim, regime=Stated("test", "changed condition")).lean()
    assert GAIN_PARAM_GRADIENT.regime is None     # uses the supplied scales, no normaliser of its own

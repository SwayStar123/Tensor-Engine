"""Area Norm: the engine's norm rules compute from the claims in tensor_engine/claims/norm.py.

Per claim: (a) the claim's exponent equals what the current rule computes; (b) changing the claim's coefficient
changes the rule's output (tests marked ``needs rule integration`` fail until the rule is routed through the
claim: the rule must read ``rules.<CLAIM_NAME>``; see the integration snippets in the worker report).
"""
from fractions import Fraction

from tensor_engine import Graph, Mono, rules
from tensor_engine.claims import (L2_NORM_BACKWARD, L2_NORM_BACKWARD_ADJOINT, L2_NORM_OUTPUT, RMS_NORM_BACKWARD,
                                  RMS_NORM_BACKWARD_ADJOINT, RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM)
from tensor_engine.model_zoo.models import hdit_graph, transformer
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
    ops = [op for g in graphs for op in g.ops if op.kind == "norm" and op.attrs.get("norm_kind", "rms") == kind]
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


def test_norm_backward_radial_share_form():
    """rms_norm_backward / l2_norm_backward: with cos^2 = (u.x)^2 / (|u|^2 |x|^2) and r = ms/(ms+eps) (S/(S+eps) for
    l2), torch autograd of the executed torch_ops.norm gives mean(dx^2) = (1 - cos^2 r (2 - r)) mean(u^2)/(ms+eps)
    exactly, hence >= (1 - cos^2) mean(u^2)/(ms+eps); including a large eps (r well below 1) and a mostly radial u."""
    import torch
    from tensor_engine.torch_ops import norm
    torch.manual_seed(0)
    n = 29
    for kind in ("rms", "l2"):
        for eps, radial in ((1e-12, 0.0), (0.3, 0.7), (2.0, 3.0)):
            x = torch.randn(1, n, dtype=torch.float64) * 0.5
            u = torch.randn(1, n, dtype=torch.float64) + radial * x
            xr = x.clone().requires_grad_(True)
            (dx,) = torch.autograd.grad(norm(xr, (-1,), eps=eps, kind=kind), xr, u)
            cos2 = ((u * x).sum() ** 2 / ((u * u).sum() * (x * x).sum())).item()
            base = (x * x).mean() if kind == "rms" else (x * x).sum()
            R = (base + eps).item()
            r = base.item() / R
            mu = (u * u).mean().item()
            got = (dx * dx).mean().item()
            assert abs(got - (1 - cos2 * r * (2 - r)) * mu / R) <= 1e-12 * mu / R
            assert got >= (1 - cos2) * mu / R * (1 - 1e-12)


def test_no_norm_reading_is_conditional_and_the_eps_branch_is_read_by_the_norm():
    """A nominal exponent is an unconditional upper bound (no regime); the eps branch (`norm_output_eps`,
    `norm_backward_eps`, upper bounds) is what the norm's forward and backward take the min with."""
    from tensor_engine.claims import (NORM_BACKWARD_EPS, NORM_OUTPUT_EPS, NORMALIZED_RESIDUAL_BACKWARD,
                                      NORMALIZED_RESIDUAL_FORWARD)
    from tensor_engine.claims.core import Bounds
    from tensor_engine.primitives.norm import Norm
    for claim in (RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM, RMS_NORM_BACKWARD, L2_NORM_OUTPUT, L2_NORM_BACKWARD,
                  NORMALIZED_RESIDUAL_FORWARD, NORMALIZED_RESIDUAL_BACKWARD, NORM_OUTPUT_EPS, NORM_BACKWARD_EPS):
        assert claim.regime is None and "Conditional:" not in claim.lean()
    assert NORM_OUTPUT_EPS.bounds is Bounds.UPPER and NORM_BACKWARD_EPS.bounds is Bounds.UPPER
    assert "NORM_OUTPUT_EPS" in Norm.rule_set.claims("forward")
    assert "NORM_BACKWARD_EPS" in Norm.rule_set.claims("backward")


def test_the_eps_branch_bounds_every_executed_norm():
    """ms(out) <= g^2 ms(x) / eps and ms(dx) <= ms(u) / eps on every kind (`torch_ops.norm`, autograd), at inputs
    below, at and above eps."""
    import torch
    from tensor_engine import torch_ops
    eps, gen = 1e-4, torch.Generator().manual_seed(0)
    for kind in ("rms", "layer", "l2"):
        for scale in (1e-4, 1e-2, 1.0):
            x = (torch.randn(64, 16, generator=gen, dtype=torch.float64) * scale).requires_grad_()
            gain = torch.full((16,), 0.7, dtype=torch.float64)
            out = torch_ops.norm(x, (-1,), gain, eps=eps, kind=kind)
            u = torch.randn(64, 16, generator=gen, dtype=torch.float64)
            (dx,) = torch.autograd.grad(out, x, u)
            ms_x = x.detach().pow(2).mean(-1)
            assert (out.detach().pow(2).mean(-1) <= 0.49 * ms_x / eps * (1 + 1e-12)).all(), (kind, scale)
            assert (dx.pow(2).mean(-1) <= (0.49 * u.pow(2)).mean(-1) / eps * (1 + 1e-12)).all(), (kind, scale)

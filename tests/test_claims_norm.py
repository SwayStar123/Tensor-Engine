"""Area Norm: the engine's norm rules compute from the claims in tensor_engine/claims/norm.py.

Per claim: (a) the claim's exponent equals what the current rule computes; (b) changing the claim's coefficient
changes the rule's output (tests marked ``needs rule integration`` fail until the rule is routed through the
claim: the rule must read ``rules.<CLAIM_NAME>``; see the integration snippets in the worker report).
"""
from dataclasses import replace
from fractions import Fraction

from tensor_engine import ADAM, Graph, Mono, derive_for, rules
from tensor_engine.assumptions import BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, GAIN_AWAY_FROM_ZERO, BroadcastMean
from tensor_engine.claims import (CENTRED_NORM_FLOOR_BACKWARD, CLAMPED_NORM_FLOOR_BACKWARD, CLAMPED_NORM_FLOOR_CHANGE,
                                  CLAMPED_NORM_FLOOR_ENTRIES, CLAMPED_NORM_FLOOR_OUTPUT, GAIN_PARAM_GRADIENT,
                                  L2_NORM_BACKWARD, L2_NORM_BACKWARD_ADJOINT, L2_NORM_OUTPUT, NORM_FLOOR_BACKWARD,
                                  NORM_FLOOR_CHANGE, NORM_FLOOR_ENTRIES, NORM_FLOOR_OUTPUT, RMS_NORM_BACKWARD,
                                  RMS_NORM_BACKWARD_ADJOINT, RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM)
from tensor_engine.claims.credit import BRIDGES
from tensor_engine.model_zoo.models import hdit_graph, transformer
from tensor_engine.primitives.base import floor_bound
from tests.patching import patch_claim
from tests.rulecheck_differential_shared import CLAMP_EPS, floor_bound_graph
from tests.rule_quantities import l2_shift as _l2_shift

F = Fraction
X, G, SIGMA = Mono.of(width=F(1, 3)), Mono.of(width=F(-1, 2), depth=F(1, 5)), Mono.of(width=F(-1, 4))
A = rules.Assumptions()


def broadcast_mean(a, op):
    return replace(a, broadcast_means=((op.output.name, BroadcastMean(Mono(), "test statistic")),))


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


def test_the_norm_claims_exponents_are_unconditional_upper_bounds():
    """The eps-free exponents hold as upper bounds at every eps: no claim's reading is conditional on a regime (below
    eps the rules read the `norm_floor_*` claims instead), and a regime still renders where one is given."""
    from tensor_engine.assumptions import Stated
    from tensor_engine.claims import (GAIN_PARAM_GRADIENT, LAYER_NORM_BACKWARD, NORMALIZED_RESIDUAL_BACKWARD,
                                      NORMALIZED_RESIDUAL_FORWARD)
    for claim in (RMS_NORM_OUTPUT, RMS_NORM_OUTPUT_NONUNIFORM, RMS_NORM_BACKWARD, LAYER_NORM_BACKWARD,
                  L2_NORM_OUTPUT, L2_NORM_BACKWARD, NORMALIZED_RESIDUAL_FORWARD, NORMALIZED_RESIDUAL_BACKWARD):
        assert claim.regime is None and "Conditional:" not in claim.lean()
        assert "Conditional: changed condition" in replace(claim, regime=Stated("test", "changed condition")).lean()
    assert GAIN_PARAM_GRADIENT.regime is None     # uses the supplied scales, no normaliser of its own


# ----- the floor-bound branch (the normalising moment at or below eps) ----------------------------------------------

MU, DX = Mono.of(width=-1), Mono.of(width=F(-1, 2))     # DX: the change stays below the saturating output scale


def _gain_graph(kind, base_factor, clamp=False, gain=True):
    """A ``kind`` norm with a gain (``gain``; ``clamp``: clamped at `CLAMP_EPS`) whose input is scaled by a fixed
    multiplier of base value ``base_factor``."""
    g = Graph()
    h = g.scale(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1, base_size=32), "W_in"), Mono(), "small",
                base_factor=base_factor)
    norm = g.norm(h, f"{kind}_norm", kind=kind, gain=gain, **({"clamp": True, "eps": CLAMP_EPS} if clamp else {}))
    g.loss(g.linear(norm, g.dim("out"), "W_out"))
    return g


def _floor_ops():
    """`floor_bound_graph`'s additive norms (rms and layer with a gain, l2 without) and an l2 norm with a gain, all
    reading the floor-bound branch."""
    ops = [op for g in (floor_bound_graph(), _gain_graph("l2", 1e-8)) for op in g.ops
           if op.kind == "norm" and not op.attrs.get("clamp")]
    assert {(op.attrs["norm_kind"], op.param is not None) for op in ops} == {
        ("rms", True), ("l2", False), ("layer", True), ("l2", True)} and all(map(floor_bound, ops))
    return ops


def _gain_of(op):
    return SIGMA if op.param is not None else Mono()


def _step(op):
    return rules.ParamScales(SIGMA, MU) if op.param is not None else None


def _gain_gradient(op, x):
    """The rule's reading of a gain's gradient entries, given the normalised input's entry scale x."""
    return GAIN_PARAM_GRADIENT.exponent(copies=op.output.size - op.param.fan_out, x=x, mean=Mono(), noise=Mono())[0]


def test_claim_exponent_equals_rule_floor_forward():
    for op in _floor_ops():
        assert rules.forward(op, [X], _gain(op), _Ctx()) == NORM_FLOOR_OUTPUT.exponent(gain=_gain_of(op), x=X)


def test_claim_exponent_equals_rule_floor_change():
    """The input change's term reads norm_floor_change; a gain's own step reads norm_floor_output."""
    for op in _floor_ops():
        (change,) = NORM_FLOOR_CHANGE.exponent(gain=_gain_of(op), dx=DX)
        own = NORM_FLOOR_OUTPUT.exponent(gain=MU, x=X) if op.param is not None else []
        assert rules.delta(op, [X], [DX], _step(op), _Ctx()) == [change, *own]


def test_claim_exponent_equals_rule_floor_backward():
    for op in _floor_ops():
        claim = CENTRED_NORM_FLOOR_BACKWARD if op.attrs["norm_kind"] == "layer" else NORM_FLOOR_BACKWARD
        assert rules.backward(op, [X], G, _gain(op), None, A) == claim.exponent(g=G, gain=_gain_of(op))


def test_claim_exponent_equals_rule_floor_entries():
    for op in (op for op in _floor_ops() if op.param is not None):
        (entries,) = NORM_FLOOR_ENTRIES.exponent(x=X)
        assert rules.param_activation(op, [X], broadcast_mean(A, op)) == _gain_gradient(op, entries)


def _floor_op(kind, gained=None):
    return next(op for op in _floor_ops() if op.attrs["norm_kind"] == kind
                and (gained is None or (op.param is not None) == gained))


def test_norm_floor_output_claim_drives_the_rule(monkeypatch):
    """The forward and the gain's own step (rms and the l2 arm, mu + x) move with the claim's x coefficient."""
    patch_claim(monkeypatch, rules, "NORM_FLOOR_OUTPUT",
                _with_terms(NORM_FLOOR_OUTPUT, ((("gain", F(1)), ("x", F(2))),)))
    for op in (_floor_op("rms"), _floor_op("l2", gained=True)):
        assert rules.forward(op, [X], _gain(op), _Ctx()) == [SIGMA + X * 2]
        assert rules.delta(op, [X], [DX], _step(op), _Ctx())[-1] == MU + X * 2
    assert rules.delta(_floor_op("rms"), [X], [DX], _step(_floor_op("rms")), _Ctx()) == [SIGMA + DX, MU + X * 2]


def test_norm_floor_change_claim_drives_the_rule(monkeypatch):
    op = _floor_op("rms")
    patch_claim(monkeypatch, rules, "NORM_FLOOR_CHANGE",
                _with_terms(NORM_FLOOR_CHANGE, ((("gain", F(1)), ("dx", F(2))),)))
    assert rules.delta(op, [X], [DX], _step(op), _Ctx()) == [SIGMA + DX * 2, MU + X]


def test_norm_floor_backward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "NORM_FLOOR_BACKWARD",
                _with_terms(NORM_FLOOR_BACKWARD, ((("g", F(2)), ("gain", F(1))),)))
    assert rules.backward(_floor_op("rms"), [X], G, _gain(_floor_op("rms")), None, A) == [G * 2 + SIGMA]
    assert rules.backward(_floor_op("l2", gained=False), [X], G, None, None, A) == [G * 2]


def test_centred_norm_floor_backward_claim_drives_the_rule(monkeypatch):
    op = _floor_op("layer")
    patch_claim(monkeypatch, rules, "CENTRED_NORM_FLOOR_BACKWARD",
                _with_terms(CENTRED_NORM_FLOOR_BACKWARD, ((("g", F(2)), ("gain", F(1))),)))
    assert rules.backward(op, [X], G, _gain(op), None, A) == [G * 2 + SIGMA]


def test_norm_floor_entries_claim_drives_the_rule(monkeypatch):
    op = _floor_op("rms")
    patch_claim(monkeypatch, rules, "NORM_FLOOR_ENTRIES", _with_terms(NORM_FLOOR_ENTRIES, ((("x", F(2)),),)))
    assert rules.param_activation(op, [X], broadcast_mean(A, op)) == _gain_gradient(op, X * 2) != \
        _gain_gradient(op, X)


def test_the_floor_bound_branch_states_no_radial_share():
    """Below eps the backward is two-sided with no radial share (norm_floor_backward); above it the share is stated.
    The centred norm states its centred share on both branches (centred_norm_floor_backward is conditional on it)."""
    for kind in ("rms", "l2"):
        assert BOUNDED_RADIAL_SHARE not in derive_for(_gain_graph(kind, 1e-8), ADAM).stated
        assert BOUNDED_RADIAL_SHARE in derive_for(_gain_graph(kind, 1.0), ADAM).stated
    for base_factor in (1e-8, 1.0):
        stated = derive_for(_gain_graph("layer", base_factor), ADAM).stated
        assert BOUNDED_CENTRED_SHARE in stated and BOUNDED_RADIAL_SHARE not in stated


# ----- the clamped l2 norm's floor (x / max(|x|, eps), torch_ops.norm(clamp=True)) ----------------------------------

def _clamp_ops():
    """`floor_bound_graph`'s clamped l2 norms (with a gain, without) fed below their eps: |x|^2 at most eps^2."""
    ops = sorted((op for op in floor_bound_graph().ops if op.kind == "norm" and op.attrs.get("clamp")),
                 key=lambda op: op.param is None)
    assert [op.param is not None for op in ops] == [True, False] and all(map(floor_bound, ops))
    return ops


def _ms(t):
    return float(t.pow(2).mean())


def test_clamped_floor_counterexample_violates_the_additive_claim_not_the_clamped_one():
    """x = (1/4, 0), clamp eps = 1/4 (on the clamp's floor, |x| <= eps): the executed output's mean square 1/2 exceeds
    the additive claim's bound ms(x) / eps = 1/8 and meets the clamped claim's ms(x) / eps^2 on both sides; the rule's
    forward of a floor-bound clamped norm reads the clamped claim."""
    import torch
    from tensor_engine import torch_ops
    eps, x = 0.25, torch.tensor([[0.25, 0.0]], dtype=torch.float64)
    out = torch_ops.norm(x, (-1,), eps=eps, kind="l2", clamp=True)
    assert _ms(out) == 0.5 > _ms(x) / eps                                          # NORM_FLOOR_OUTPUT's upper side
    assert _ms(x) / eps ** 2 <= _ms(out) <= _ms(x) / eps ** 2                       # lo = hi = 1, no gain
    assert "Ops.sumSq n x ≤ eps ^ 2" in CLAMPED_NORM_FLOOR_OUTPUT.lean_identity
    gained, plain = _clamp_ops()
    assert rules.forward(gained, [X], _gain(gained), _Ctx()) == CLAMPED_NORM_FLOOR_OUTPUT.exponent(gain=SIGMA, x=X)


def test_the_clamped_backward_takes_the_floor_derivative_at_its_threshold():
    """torch's clamp_min passes no gradient at its threshold: at |x| = eps the executed input gradient is the floor's
    gain * dy / eps (not the sphere's), so the clamped backward claim's floor hypothesis is non-strict."""
    import torch
    from tensor_engine import torch_ops
    eps, gain, dy = 0.25, torch.tensor([2.0, 3.0], dtype=torch.float64), torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    for r, floor in ((0.25, True), (0.25 + 1e-9, False), (0.1, True)):
        x = torch.tensor([[r, 0.0]], dtype=torch.float64, requires_grad=True)
        (dx,) = torch.autograd.grad(torch_ops.norm(x, (-1,), gain, eps, "l2", clamp=True), x, dy)
        assert torch.allclose(dx, gain * dy / eps) == floor
    assert "Ops.sumSq n x ≤ eps ^ 2 →" in CLAMPED_NORM_FLOOR_BACKWARD.lean_identity


def test_the_clamped_floor_arms_read_the_clamped_claims(monkeypatch):
    """Every floor arm of a clamped norm reads its clamped claim: patching an additive claim moves no clamped arm,
    patching the clamped one moves it."""
    from tensor_engine import claims
    gained, plain = _clamp_ops()

    def readings():
        return (rules.forward(gained, [X], _gain(gained), _Ctx()),
                rules.delta(gained, [X], [DX], _step(gained), _Ctx()),
                rules.backward(gained, [X], G, _gain(gained), None, A), rules.backward(plain, [X], G, None, None, A),
                rules.param_activation(gained, [X], broadcast_mean(A, gained)))

    (change,) = CLAMPED_NORM_FLOOR_CHANGE.exponent(gain=SIGMA, dx=DX)
    (entries,) = CLAMPED_NORM_FLOOR_ENTRIES.exponent(x=X)
    base = readings()
    assert base == (CLAMPED_NORM_FLOOR_OUTPUT.exponent(gain=SIGMA, x=X),
                    [change, *CLAMPED_NORM_FLOOR_OUTPUT.exponent(gain=MU, x=X)],
                    CLAMPED_NORM_FLOOR_BACKWARD.exponent(g=G, gain=SIGMA),
                    CLAMPED_NORM_FLOOR_BACKWARD.exponent(g=G, gain=Mono()),
                    _gain_gradient(gained, entries))
    for name in ("NORM_FLOOR_OUTPUT", "NORM_FLOOR_CHANGE", "NORM_FLOOR_BACKWARD", "NORM_FLOOR_ENTRIES"):
        original = getattr(claims, name)
        with monkeypatch.context() as m:
            patch_claim(m, rules, name, _with_terms(original, tuple(tuple((v, c * 2) for v, c in t)
                                                                    for t in original.terms)))
            assert readings() == base, name
        clamped = getattr(claims, f"CLAMPED_{name}")
        with monkeypatch.context() as m:
            patch_claim(m, rules, f"CLAMPED_{name}", _with_terms(clamped, tuple(tuple((v, c * 2) for v, c in t)
                                                                                for t in clamped.terms)))
            assert readings() != base, name


def _floor_backward_claim(kind, clamp):
    """The claim the floor-bound backward of a ``kind`` norm (``clamp``: clamped) reads."""
    return CLAMPED_NORM_FLOOR_BACKWARD if clamp else NORM_FLOOR_BACKWARD


FLOOR_BOUND_NORMS = (("rms", False), ("l2", False), ("l2", True))      # (kind, clamp)


def test_the_floor_backward_reads_two_sided_only_under_the_gain_premise():
    """x = 0, gain = (1, 1/N), dy = (0, 1): the gain's and dy's RMS scales are order one but the input gradient is
    order 1/N, so a two-sided reading in their scales needs the gain's squared entries bounded below (lo = min g_i^2).
    The rule's backward of a floor-bound rms, l2 or clamped l2 norm with a gain reads its floor backward claim, which
    the derivation computes from, conditional on `gain away from zero` and credited as conditional."""
    import torch
    from tensor_engine import torch_ops
    eps, dy = 1.0, torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    for n in (4.0, 64.0, 1024.0):
        gain = torch.tensor([1.0, 1 / n], dtype=torch.float64)
        for kind in ("rms", "l2"):
            x = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
            (dx,) = torch.autograd.grad(torch_ops.norm(x, (-1,), gain, eps, kind), x, dy)
            assert _ms(dx) < _ms(gain) * _ms(dy) / (8 * eps)                # the reading in RMS scales fails
            lo, hi = float(gain.pow(2).min()), float(gain.pow(2).max())
            assert lo * _ms(dy) / (8 * eps) <= _ms(dx) <= hi * _ms(dy) / eps
    assert "(∀ i, lo ≤ g i ^ 2) → (∀ i, g i ^ 2 ≤ hi) →" in NORM_FLOOR_BACKWARD.lean_identity
    for kind, clamp in FLOOR_BOUND_NORMS:
        graph = _gain_graph(kind, 1e-8, clamp)
        op = next(op for op in graph.ops if op.kind == "norm")
        claim = _floor_backward_claim(kind, clamp)
        assert rules.backward(op, [X], G, _gain(op), None, A) == claim.exponent(g=G, gain=SIGMA)
        assert claim.name in derive_for(graph, ADAM).claims_read
        assert claim.conditional_on == (GAIN_AWAY_FROM_ZERO.name,) and BRIDGES[claim.name] == "conditional", claim.name


def test_a_floor_bound_backward_states_the_gain_premise():
    """A floor-bound norm with a gain (additive or clamped) states `gain away from zero`, the premise its two-sided
    floor claims rest on; one without a gain, or above its floor, does not."""
    for kind, clamp in FLOOR_BOUND_NORMS:
        for gain, base_factor, states in ((True, 1e-8, True), (False, 1e-8, False), (True, 1.0, False)):
            graph = _gain_graph(kind, base_factor, clamp, gain)
            op = next(op for op in graph.ops if op.kind == "norm")
            assert floor_bound(op) == (base_factor == 1e-8)
            assert (GAIN_AWAY_FROM_ZERO in derive_for(graph, ADAM).stated) == states, (kind, clamp, gain, base_factor)

"""Coefficient certificates (`tensor_engine/claims/coefficient_certificates.py`, claim `coefficient_certificate`).

For each certified derivation, the limiting coefficient of every witness path's attained term the engine can compute
is certified nonzero over a box of configurations by exact interval arithmetic, checked by the Lean kernel
(formal/TensorEngine/Proofs/Coefficients/<Name>.lean, built by `tests/test_claims.py -k Coefficients`). Here: the files
are current, the certificates verify in exact arithmetic, perturbed certificates are rejected, an interval containing 0
is reported undetermined (never forced), the readings agree with the engine's exponents, the not-certified targets and
their reasons are the expected ones, and (validation, never an input) the coefficients match or lower-bound what the
executed model does at step 1."""
import math
import random
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F

from tensor_engine.assumptions import GROWN_MAP_ATTAINMENT
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.claims import coefficient_certificates as cc
from tensor_engine.parameterization import parameterize
from tests import bands
from tests.cached import cache
from tools.coefficient_certificates import CertificateDerivation, CERTIFIED, SHIPPED, certify, lean_file, optimizers

Q = Fraction
READOUT = {"sigma[W_out]", "sigma[unembed]"}


@cache
def _certified(name):
    return certify(SHIPPED[name])


def _run_of(name):
    """A shipped derivation's certificate with its optimizer (validated against the executed model)."""
    return _certified(name), SHIPPED[name].optimizer


def test_general_entry_point_accepts_a_derivation_optimizer_and_gauge_without_registration():
    from tensor_engine import Graph, MultiplierFree, SGD, UnitInit, derive_for

    graph = Graph()
    feature, hidden, output = graph.dim("feature"), graph.dim("channel", width=1), graph.dim("result")
    value = graph.linear(graph.input("sample", feature), hidden, "quartz")
    value = graph.bias(graph.act(value, "silu", name="curve"), "topaz")
    graph.loss(graph.linear(value, output, "ember"), CROSS_ENTROPY)
    spec = CertificateDerivation(
        "ArbitraryLabel", "an unregistered graph", lambda: derive_for(graph, SGD), SGD, UnitInit())
    description, derivation, targets, certificate = certify(spec)
    assert description == "an unregistered graph"
    assert derivation.graph is graph
    assert certificate.coefs and cc.verify(certificate) == []
    assert {t.target for t in targets} == {
        "sigma[quartz]", "mu[quartz]", "mu[topaz]", "sigma[ember]", "mu[ember]"}
    baseline_spec = CertificateDerivation(
        "Baseline", "the same graph in another gauge", lambda: derive_for(graph, SGD), SGD, MultiplierFree())
    _, _, baseline_targets, baseline = certify(baseline_spec)
    assert {t.target for t in targets if t.certified} == {t.target for t in baseline_targets if t.certified}
    assert certificate.coefs == baseline.coefs


def test_unsupported_transform_marks_only_affected_targets_undetermined():
    from tensor_engine import LION, UnitInit, derive_for
    from tensor_engine.model_zoo.models import mlp

    graph = mlp()
    spec = CertificateDerivation("Lion", "mixed available targets", lambda: derive_for(graph, LION), LION, UnitInit())
    _, _, targets, certificate = certify(spec)
    assert {t.target for t in targets} == {
        "sigma[W_in]", "mu[W_in]", "mu[b_in]", "sigma[W_h1]", "mu[W_h1]", "mu[b_h1]",
        "sigma[W_out]", "mu[W_out]", "mu[b_out]"}
    assert {t.target for t in targets if t.certified} == {"sigma[W_in]", "sigma[W_h1]"}
    unavailable = [t for t in targets if "no first-step coefficient" in t.reason]
    assert {t.target for t in unavailable} == {
        "mu[W_in]", "mu[b_in]", "mu[W_h1]", "mu[b_h1]", "sigma[W_out]", "mu[W_out]", "mu[b_out]"}
    assert all("parameter " in t.reason for t in unavailable)
    assert certificate.coefs and cc.verify(certificate) == []


@pytest.mark.parametrize("kind, diagnostic", [("layer", "LayerNorm"), ("l2", "L2 normalisation")])
def test_unsupported_norm_diagnostic_names_the_norm_variant(kind, diagnostic):
    from tensor_engine import Graph

    graph = Graph()
    width = graph.dim("width")
    source = graph.input("source", width)
    output = graph.norm(source, "gain", kind=kind)
    op = output.producer
    reading = cc.Reading(cc.C(1), cc.C(1), None, "gaussian")

    forward = cc._forward(op, [reading], None)
    backward = cc._norm_backward(op, reading, {source.name: reading}, None)

    assert isinstance(forward, cc.Unavailable)
    assert isinstance(backward, cc.Unavailable)
    assert diagnostic in forward.reason
    assert diagnostic in backward.reason
    other = "L2 normalisation" if kind == "layer" else "LayerNorm"
    assert other not in forward.reason
    assert other not in backward.reason


@pytest.mark.parametrize("gain,eps,expected_ms,reason", [
    (2.0, 1e-12, 4.0 / (1 + 1e-12), "non-unit constant gain"),
    (1.0, 1.0, 0.5, "certificate's eps_norm"),
])
def test_coefficient_norm_refuses_uncovered_executed_constants(gain, eps, expected_ms, reason):
    from tensor_engine import Graph
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    width = graph.dim("width", width=1, base_size=4)
    x = graph.input("x", width, encoding="dense")
    baseline = graph.norm(x, "baseline", gain=False)
    y = graph.norm(x, "y", gain=False, constant_gain=gain, eps=eps)
    graph.loss(y)
    model = GraphModel(graph, None, {}, Shape({"width": 4}, {"width": 1.0}, {})).double()
    row = torch.ones(1, 1, 4, dtype=torch.float64, requires_grad=True)
    (out,), _ = model(None, inputs={"x": row})
    assert out.square().mean().item() == pytest.approx(expected_ms)
    cotangent = row.new_tensor([1., -1., 1., -1.]).reshape_as(row)
    (dx,) = torch.autograd.grad(out, row, cotangent)
    assert dx.square().mean().item() == pytest.approx(expected_ms)

    moment = cc.Reading(cc.C(1), cc.C(1), None, "gaussian")
    fwd = {x.name: moment}
    reference = cc._forward(baseline.producer, [moment], None)
    assert isinstance(reference, cc.Reading)
    assert isinstance(cc._norm_backward(baseline.producer, moment, fwd, None), cc.Reading)
    if gain == 2:
        assert expected_ms > cc.value(reference.ms_hi.e, cc.POINT)
    else:
        assert expected_ms < cc.value(reference.ms.e, cc.POINT)
    for reading in (cc._forward(y.producer, [moment], None), cc._norm_backward(y.producer, moment, fwd, None)):
        assert isinstance(reading, cc.Unavailable) and reason in reading.reason


@pytest.mark.parametrize("eps", [1e-12, 1.0])
def test_norm_gain_update_reads_the_executed_epsilon_through_a_residual(eps):
    from types import SimpleNamespace

    from tensor_engine import Graph, SGD
    from tensor_engine.exponents import ONE
    from tensor_engine.parameterization import Rule, Status
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    width = graph.dim("width", width=1, base_size=4)
    x = graph.input("x", width, encoding="dense")
    stream = graph.stream(x, "stream", depth=ONE)
    norm = graph.norm(stream, "gain", eps=eps)
    res = graph.residual(stream, norm, "res", scale=ONE)
    graph.loss(res)
    rule = Rule("gain", "check", ONE, ONE, ONE, None, role=None, stock=None, status=Status.STEPPED)
    cfg = cc.Config(graph, SimpleNamespace(factors={}), {"gain": rule})
    model = GraphModel(graph, None, cfg.rules, Shape({"width": 4}, {"width": 1}, {"stream": 1})).double()
    eta = cc.POINT["eta"]
    row = torch.ones(1, 1, 4, dtype=torch.float64)
    (before,), _ = model(None, inputs={"x": row})
    weight = model.params[model.key("gain", 0)]
    (gradient,) = torch.autograd.grad(before, weight, torch.ones_like(before))
    with torch.no_grad():
        weight.sub_(float(eta) * gradient)
    (after,), _ = model(None, inputs={"x": row})
    actual = (after - before).square().mean().item()
    assert actual == pytest.approx(float(eta / (1 + eps)) ** 2)

    unit = cc.Reading(cc.C(1), cc.C(1), None, "gaussian")
    forward = cc._forward(norm.producer, [unit], cfg)
    assert isinstance(cc._forward(res.producer, [unit, forward], cfg), cc.Reading)
    fwd = {stream.name: unit, norm.name: forward}
    cotangent = cc._backward(res.producer, 1, unit, fwd, cfg)
    assert isinstance(cotangent, cc.Reading)
    target = cc.Target("mu[gain]", 1, [])
    cc._update_coefficient(norm.producer, cfg, fwd, {norm.name: cotangent}, SGD, target)
    if eps == 1.0:
        assert isinstance(forward, cc.Unavailable)
        assert not target.certified and not target.entries and "certificate's eps_norm" in target.reason
        assert actual < cc.value((cfg.lr("gain") * cc._norm_ratio(unit)).sq().e, cc.POINT) / 3
    else:
        assert target.certified and "norm_gain_independence" in target.assumptions
        (entry,) = target.entries
        assert actual == pytest.approx(cc.value(entry.expr, cc.POINT))


@pytest.mark.parametrize("shared", [False, True], ids=["direct", "pruned_bias_initializer"])
def test_coefficient_norm_refuses_a_gaussian_times_a_random_gain(shared):
    from tensor_engine import Graph
    from tensor_engine.assumptions import norm_gain_scale
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.primitives import of
    from tensor_engine.step_constants import Stat, StepContext
    from tensor_engine.torch_model import GraphModel, Shape

    n = 16384
    graph = Graph()
    vocab = graph.dim("vocab", base_size=2)
    width = graph.dim("width", width=1, base_size=n)
    x = graph.linear(graph.input("tokens", vocab), width, "project")
    if shared:
        graph.bias(x, "seed", zero_init=False, param_name="gain")
    else:
        graph.init_laws["gain"] = "normal"
    graph.loss(graph.norm(x, "norm", param_name="gain"))
    graph.freeze("project", "gain")
    graph = graph.reaching()
    op = graph.tensors["norm"].producer
    if shared:
        assert "seed" not in graph.tensors and op.param.init_use.kind == "bias"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = GraphModel(graph, None, {}, Shape({"vocab": 2, "width": n}, {"width": 1}, {})).double()
    (out,), _ = model(torch.zeros((1, 1), dtype=torch.long))
    assert out.abs().mean().item() / out.square().mean().sqrt().item() < 0.72 < math.sqrt(2 / math.pi)

    unit = cc.Reading(cc.C(1), cc.C(1), None, "gaussian")
    for reading in (cc._forward(op, [unit], None), cc._norm_backward(op, unit, {x.name: unit}, None),
                    cc._norm_input_reading(op, unit, None)):
        assert isinstance(reading, cc.Unavailable) and "known nonzero uniform init" in reading.reason
    primitive = of(op)
    assert primitive.law(op, ["gaussian"], None) == "steady"
    assert not primitive.row_multiple(op, op.inputs[0].dims)
    assert norm_gain_scale(True) in primitive.own_stated(op)
    with pytest.raises(FirstStepRefused, match="its gain gain is a random draw at init"):
        primitive.first_step(op, [Stat(1.0, 0.0)], (1.0, 0.0), StepContext(model.ctx, 1, 1, frozenset()))


def test_coefficient_norm_refuses_groupwise_moments_read_as_one_feature_statistic():
    from tensor_engine import Graph, torch_ops
    from tensor_engine.graph import Reduction

    graph = Graph()
    width = graph.dim("width", width=1)
    x = graph.input("x", width, encoding="dense")
    over = Reduction.of(graph, (width,), "norm", groups=2)
    op = graph.norm(x, "norm", gain=False, over=over).producer
    row = torch.tensor([0., 0., 2. ** 0.5, 2. ** 0.5], dtype=torch.float64)
    out = torch_ops.norm(row, (-1,), split=over.split(row.dim()))
    unit = cc.Reading(cc.C(1), cc.C(1), None, "gaussian")
    assert row.square().mean().item() == pytest.approx(1)
    assert out.square().mean().item() < cc.value(cc._norm_ratio(unit).e, cc.POINT)
    for reading in (cc._forward(op, [unit], None), cc._norm_backward(op, unit, {x.name: unit}, None),
                    cc._norm_input_reading(op, unit, None)):
        assert isinstance(reading, cc.Unavailable) and "whole trailing feature statistic" in reading.reason


def test_coefficient_norm_uses_the_attained_singleton_of_a_shrinking_feature():
    from tensor_engine import Graph, torch_ops
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    d = graph.dim("d", width=-1, base_size=1)
    x = graph.input("x", d, encoding="dense")
    y = graph.norm(x, "y", gain=False)
    graph.loss(y)
    weights = torch.randn(256, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(12))
    draw = torch_ops.linear(torch.ones_like(weights[:1]), weights, 1, 1).reshape(-1, 1, 1).requires_grad_()
    for width in (16, 64):
        shape = Shape({"d": 1}, {"width": width}, {})
        assert shape.size(graph, d.name) == 1
        (out,), _ = GraphModel(graph, None, {}, shape).double()(None, inputs={"x": draw})
        assert (out.abs() < 1).all()
        torch.testing.assert_close(out, draw / (draw.square() + 1e-12).sqrt())
        (grad,) = torch.autograd.grad(out.sum(), draw)
        assert grad[draw.abs() > 0.5].abs().max().item() < 1e-10

    op = y.producer
    cfg = cc.Config(graph, None, {})
    unit = cc.Reading(cc.C(1), cc.C(1), None, "gaussian")
    fwd = cc._forward(op, [unit], cfg)
    assert fwd.law == "other" and fwd.abs is None and "fixed_norm_output_lower" in fwd.cites
    assert cc.value(fwd.ms.e, cc.POINT) <= _fixed_norm_exact(1, 1, 1e-12) <= cc.value(fwd.ms_hi.e, cc.POINT)
    for reading in (cc._norm_backward(op, unit, {x.name: unit}, cfg), cc._norm_input_reading(op, unit, cfg)):
        assert isinstance(reading, cc.Unavailable) and "fixed dims" in reading.reason


def test_mixed_transforms_retain_supported_matrix_update_certificates():
    from tensor_engine import UnitInit, derive_for
    from tensor_engine.calculus import Assignment, Chain, Elementwise, Identity
    from tensor_engine.param_geometry import is_matrix, is_vector
    from tensor_engine.model_zoo.models import mlp

    optimizer = Assignment([
        (is_matrix, Chain(Identity()), None),
        (is_vector, Chain(Elementwise(damped=False)), None),
    ], "mixed transforms")
    graph = mlp()
    spec = CertificateDerivation(
        "Mixed", "supported matrices and unsupported vectors", lambda: derive_for(graph, optimizer), optimizer, UnitInit())
    _, _, targets, certificate = certify(spec)
    assert {t.target for t in targets if t.certified} == {
        "sigma[W_in]", "sigma[W_h1]", "mu[W_in]", "mu[W_h1]", "mu[W_out]"}
    assert {t.target for t in targets if not t.certified} == {
        "mu[b_in]", "mu[b_h1]", "mu[b_out]", "sigma[W_out]"}
    assert all("no first-step coefficient" in t.reason and "parameter " in t.reason
               for t in targets if not t.certified)
    assert certificate.coefs and cc.verify(certificate) == []


def test_entirely_undetermined_derivation_renders_its_report_without_negative_controls():
    from tensor_engine import Graph, SGD, UnitInit, derive_for

    graph = Graph()
    source, hidden, output = graph.dim("source", width=1), graph.dim("hidden", width=1), graph.dim("output", width=1)
    value = graph.linear(graph.input("dense", source, encoding="dense"), hidden, "cedar")
    graph.loss(graph.linear(value, output, "willow"), CROSS_ENTROPY)
    spec = CertificateDerivation("Dense", "dense two-layer graph", lambda: derive_for(graph, SGD), SGD, UnitInit())
    _, _, targets, certificate = certify(spec)
    assert {t.target for t in targets} == {"sigma[cedar]", "mu[cedar]", "sigma[willow]", "mu[willow]"}
    assert not any(t.certified for t in targets) and certificate.coefs == []
    rendered = cc.render_lean_file("Dense", spec.description, targets, certificate)
    assert all(f"    {t.target}: {t.reason}" in rendered for t in targets)
    assert "theorem checks" in rendered and "rejects_wrong_bound" not in rendered


@pytest.mark.parametrize("name", CERTIFIED)
def test_certificate_files_are_current(name):
    path = cc.CERT_DIR / f"{name}.lean"
    assert path.exists() and path.read_text(encoding="utf-8") == lean_file(name), \
        f"{path.name} is stale: run `python -m tensor_engine.claims.coefficient_certificates --write`"


def test_shift_bracket_supporting_lemmas_are_audited_directly():
    from tensor_engine.claims import coefficients

    expected = {
        "Coefficients.siluD_neg", "Coefficients.siluD_ge_half", "Coefficients.siluD_le_five_quarters",
        "Coefficients.geluD_neg", "Coefficients.geluD_ge_half", "Coefficients.geluD_le_five_quarters",
        "Coefficients.gaussianPDFReal_reflect_le", "Coefficients.reflected_shift_pair_lower",
    }
    assert expected <= set(coefficients.EXTRA_THEOREMS)


def test_no_stale_certificate_files():
    expected = {"Check.lean", "Atoms.lean", "Readout.lean", "FixedNorm.lean", "SmoothShift.lean", "ActSups.lean",
                "ShiftBracket.lean"} | {f"{name}.lean" for name in CERTIFIED}
    assert {p.name for p in cc.CERT_DIR.glob("*.lean")} == expected


@pytest.mark.parametrize("name", CERTIFIED)
def test_certificates_verify_exactly(name):
    _, _, tgts, cert = _certified(name)
    assert cert.coefs and cc.verify(cert) == []
    certified = [t for t in tgts if t.certified]
    assert len(cert.coefs) == sum(len(t.entries) for t in certified)
    for t in certified:
        for (lo, hi), e in zip(t.intervals, t.entries):
            assert lo > 0, (t.target, e.label)          # mean squares and side conditions: positive
        readout = t.target in READOUT          # a readout's init constant binds through the step-1 change of its input
        assert t.step == (0 if t.target.startswith(("sigma", "alpha")) and not readout else 1)


@pytest.mark.parametrize("name", CERTIFIED)
def test_the_box_contains_the_executed_defaults(name):
    _, _, _, cert = _certified(name)
    defaults = {"eta": Q(1, 100), "eps": Q(1, 10 ** 12), "eps_norm": Q(1, 10 ** 12), "std": Q(1), "gain": Q(1),
                "size": Q(64), "classes": Q(10), "keys": Q(16), "ns_gain": Q(7, 10), "blocks": Q(12)}
    for n, (lo, hi) in cert.box.items():
        assert lo <= defaults[cc.kind_of(n)] <= hi, n


# ----- the enclosures are tight (the interval arithmetic gives away little) ------------------------------------------

# slack = (smallest value the expression takes at sampled points of its box) / (certified lower end): >= 1 up to sampling,
# 1 is tight. Before the sqrt normal form and the x / (x + eps) rewrite, 39 of the 83 coefficients had slack above 10 and
# the worst (mu[ln_mlp], mu[W_o]) 1e12: the interval product decorrelated sqrt(x) sqrt(x), x (x + eps)^-1 and the
# (1 - 1/V) factors of the loss gradient. Largest remaining (measured): DeepTransformerAdam mu[W_o] 12.7 (the Adam
# pairing quotient 1 / (1/P + 2 r/P + r^2/P)), MlpSgd sigma[W_out] 7.9 (the arctan atom over the base-lr range: 2.7 at
# one lr), DeepTransformerSgd mu[W_o] / mu[W_v] 6.9 (5.8 with the init stds or gains fixed), the Gaussian-moment
# brackets over a wide variance range (silu 4.9, gelu 4.4) and the factor (V - 1) / V^2 over classes in [2, 2^16] (2).
MAX_SLACK = 20


@pytest.mark.parametrize("name", CERTIFIED)
def test_certified_lower_ends_are_close_to_the_sampled_minimum(name):
    from tools.coefficient_certificates import tightness
    for label, low, sampled, slack in tightness(name, samples=40):
        assert low <= sampled * (1 + 1e-6), (label, low, sampled)      # sound against the float value of the same expression
        assert slack <= MAX_SLACK, (label, slack)


# Lower ends below TINY are reported (docs/todo.md), not hidden. Each is within 13x of the sampled minimum (slack,
# above), so the certified claim is the stated one over the whole box, not a constant to read off:
# * mu[W_v] / mu[W_o] of the attend-fed linears: ms(x_bar) >= ms(x) / K (`attention_average_energy`, tight for K fully
#   correlated keys) at K = 2^16 keys; the factor enters squared under SGD and once under Adam (through E|x_bar|).
#   Sampled minima with K fixed: >= 1.7e-17 (SGD), 6.9e-16 (Adam);
# * DeepTransformerSgd mu[W_up] / mu[W_down] / mu[ln_mlp]: eta^2 with eta >= 1e-4 and the widths 1 .. 2^16 at opposite
#   ends; with the widths fixed the sampled minima are >= 1e-18.
TINY = Q(1, 10 ** 20)
REPORTED_TINY = {("DeepTransformerAdam", "mu[W_v]"), ("DeepTransformerAdam", "mu[W_o]"),
                 ("DeepTransformerSgd", "mu[W_v]"), ("DeepTransformerSgd", "mu[W_o]"),
                 ("DeepTransformerSgd", "mu[W_up]"), ("DeepTransformerSgd", "mu[W_down]"),
                 ("DeepTransformerSgd", "mu[ln_mlp]")}


def test_every_tiny_certified_lower_end_is_reported():
    """The reported set is exactly the certified coefficients below TINY: a new tiny one must be added to the report
    (docs/todo.md, the list above), and a reported one that grew past TINY removed."""
    tiny = {(name, label.split(":")[0]) for name in CERTIFIED for label, _, bound in _certified(name)[3].coefs
            if " side: " not in label and bound[0] < TINY}
    assert tiny == REPORTED_TINY


def test_enclosures_that_were_astronomically_small_are_meaningful_constants():
    """The retained final-MLP and unembedding enclosures remain meaningful constants."""
    _, _, tgts, _ = _certified("DeepTransformerAdam")
    main = {t.target: t.intervals[0][0] for t in tgts if t.certified}
    assert main["mu[ln_mlp]"] > Q(1, 10 ** 20)
    assert main["sigma[unembed]"] > Q(1, 10 ** 14)


def test_sqrt_and_inverse_cancel_in_products():
    """sqrt(x) sqrt(x) = x, sqrt(x y) = sqrt(x) sqrt(y) and x (1 - 1/V) / (1 - 1/V) = x for positive constants and bases
    (so the interval product keeps the correlation); a base that may be zero or negative (eps, 1 - eps / a) is never
    merged."""
    n, std, v = cc.theta("size[a]"), cc.theta("std[w]"), cc.theta("classes[v]")
    base = cc.add(cc.lit(1), cc.neg(cc.inv(v)))                 # 1 - 1/V > 0 over the box
    quarter = cc.lit(Q(1, 4))
    root = cc.sqrt(cc.mul(quarter, base, cc.inv(n), std, std))
    assert cc.mul(root, root) == cc.mul(quarter, base, cc.inv(n), std, std)
    assert cc.mul(cc.mul(root, root), cc.inv(base)) == cc.mul(quarter, cc.inv(n), std, std)
    assert cc.mul(cc.sqrt(quarter), n) == cc.mul(cc.lit(Q(1, 2)), n)
    eps = cc.theta("eps[w]")
    assert cc.mul(eps, cc.inv(eps)) != cc.lit(1)               # eps may be 0: x x^-1 = 1 fails there
    signed = cc.sub(cc.theta("std[w]"), cc.lit(1))             # 0 is in its range [-1/2, 1]: not positive, never merged
    assert not cc._positive(signed) and cc.mul(signed, cc.inv(signed)) != cc.lit(1)
    assert cc._positive(base) and cc._positive(cc.add(n, eps)) and not cc._positive(eps)


def test_pow_is_for_claim_constants_and_inverse_keeps_certificate_semantics():
    """A claim's own constants use pow and Lean's x⁻¹ = 0 (`claim_enclosure`, only at the point 0); certificates'
    `value` still divides, and every other walker handles or rejects pow explicitly."""
    x = cc.theta("std[w]")
    cube = ("pow", x, 3)
    assert cc.value(cube, {"std[w]": 2.0}) == 8.0 and cc.render_lean(cube, {"std[w]": "x"}) == "x ^ 3"
    assert cc.claim_enclosure(cube, {"std[w]": (Q(-2), Q(1))}) == (-8, 1)
    assert cc.claim_enclosure(("pow", x, 2), {"std[w]": (Q(-2), Q(1))}) == (0, 4)
    inv = ("inv", x)
    assert cc.claim_enclosure(inv, {"std[w]": (Q(0), Q(0))}) == (0, 0)
    assert cc.claim_enclosure(inv, {"std[w]": (Q(2), Q(4))}) == (Q(1, 4), Q(1, 2))
    with pytest.raises(ValueError, match="contains 0"):
        cc.claim_enclosure(inv, {"std[w]": (Q(-1), Q(1))})
    with pytest.raises(ZeroDivisionError):
        cc.value(inv, {"std[w]": 0.0})
    with pytest.raises(ValueError, match="unsupported"):
        cc.claim_enclosure(("pi",), {})
    box = {"std[w]": (Q(1), Q(2))}
    for walk in (lambda: cc.interval(cube, box), lambda: cc.annotate(cube, box), lambda: cc._lean_expr(cube, {"std[w]": 0})):
        with pytest.raises(ValueError):
            walk()
    assert cc._structural_interval(cube) is None and not cc._positive(cube)
    assert cc.upper_sqrt(Q(2)) ** 2 >= 2 and cc.upper_sqrt(Q(2)) < Q(14142136, 10 ** 7)


def test_nested_roots_are_not_flattened_to_half_powers():
    x = cc.theta("std[w]")
    nested = cc.sqrt(cc.sqrt(x))
    product = cc.mul(nested, cc.lit(3))
    assert cc.value(product, {"std[w]": 16.0}) == pytest.approx(6.0)
    assert product != cc.mul(cc.sqrt(x), cc.lit(3))


def test_product_normal_form_preserves_values_at_random_box_points():
    """Exercise roots (including nested ones), inverse sums, literal half-powers and a possibly-zero eps factor."""
    rng = random.Random(20261004)
    size, std, eps = cc.theta("size[n]"), cc.theta("std[w]"), cc.theta("eps[w]")
    pool = [size, std, eps, cc.sqrt(std), cc.sqrt(cc.sqrt(std)),
            cc.inv(cc.add(size, eps)), cc.sqrt(cc.lit(Q(9, 16))), cc.inv(std)]
    for _ in range(100):
        xs = [rng.choice(pool) for _ in range(rng.randint(1, 8))]
        point = {"size[n]": rng.uniform(1, 2 ** 16), "std[w]": rng.uniform(0.5, 2),
                 "eps[w]": rng.uniform(0, 1e-8)}
        expected = math.prod(cc.value(x, point) for x in xs)
        assert cc.value(cc.mul(*xs), point) == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("x", [Q(1, 10 ** 1000), Q(10 ** 1000)])
def test_sqrt_enclosure_handles_fractions_outside_float_range(x):
    lo, hi = cc._sqrt_lo(x), cc._sqrt_hi(x)
    assert lo * lo <= x <= hi * hi
    assert hi - lo <= Q(1, cc._sqrt_denominator(x))


def test_norm_ratio_rewrite_is_the_same_function_with_a_tight_interval():
    """c / (c + eps) is read as 1 - eps / (c + eps): equal values, and over a wide box of c the interval is within the
    eps-relative width instead of [c_lo / (c_hi + eps), 1]."""
    from tensor_engine import Mono
    c = cc.Q(cc.mul(cc.lit(Q(1, 4)), cc.theta("std[a]"), cc.theta("std[a]")), Mono())
    reading = cc.Reading(c, c, cc.Q(cc.lit(1)), "gaussian")
    ratio = cc._norm_ratio(reading)
    for std, eps in ((0.5, 1e-12), (1.0, 5e-13), (2.0, 0.0)):
        x = std * std / 4
        assert cc.value(ratio.e, {"std[a]": std, "eps_norm": eps}) == pytest.approx(x / (x + eps), rel=1e-12)
    box = cc.box_of(cc.thetas(ratio.e))
    lo, hi = cc.interval(cc.annotate(ratio.e, box), box)
    assert lo > Q(999999, 10 ** 6) and hi <= 1


# ----- negative controls (the same checks as Lean's `check`; the Lean files carry two kernel-checked ones) ------

def test_perturbed_certificates_are_rejected():
    _, _, _, cert = _certified("MlpSgd")
    label, expr, (lo, hi) = cert.coefs[0]
    for bound in ((hi * 2, hi * 3), (lo, (lo + hi) / 3), (-hi, hi)):
        bad = cc.Certificate(cert.names, cert.box, [(label, expr, bound)])
        assert cc.verify(bad), bound
    # a sqrt atom whose carried enclosure is wrong makes the evaluation fail
    _, _, _, adam = _certified("MlpAdam")
    label, expr, bound = next(c for c in adam.coefs if "('sqrt'" in repr(c[1]))

    def break_sqrt(e):
        if e[0] == "sqrt":
            return ("sqrt", e[1], (e[2][1] * 2, e[2][1] * 3))
        return (e[0],) + tuple(break_sqrt(x) if isinstance(x, tuple) else x for x in e[1:])
    assert cc.verify(cc.Certificate(adam.names, adam.box, [(label, break_sqrt(expr), bound)]))


def test_gaussian_moment_atoms_are_used_and_checked():
    """tanh / silu / sigmoid / gelu MLPs: their coefficients use Gaussian-moment atoms (act_lower brackets), and a wrong
    carried bracket fails the check."""
    for name, moment in (("MlpTanhAdam", "tanh_sq"), ("MlpSiluSgd", "silu_d"), ("MlpSigmoidMuon", "sigmoid_sq"),
                         ("MlpGeluAdam", "gelu_sq"), ("MlpGeluAdam", "gelu_d")):
        _, _, _, cert = _certified(name)
        assert any(f"('gauss', '{moment}'" in repr(c[1]) for c in cert.coefs), name
        text = (cc.CERT_DIR / f"{name}.lean").read_text(encoding="utf-8")
        assert ".atom (.gauss ." in text
    _, _, _, cert = _certified("MlpTanhAdam")
    label, expr, bound = next(c for c in cert.coefs if "('gauss'" in repr(c[1]))

    def break_gauss(e):
        if e[0] == "gauss":
            return ("gauss", e[1], e[2], (e[3][1] * 2 + 1, e[3][1] * 3 + 2))
        return (e[0],) + tuple(break_gauss(x) if isinstance(x, tuple) and x and isinstance(x[0], str) else x
                               for x in e[1:])
    assert cc.verify(cc.Certificate(cert.names, cert.box, [(label, break_gauss(expr), bound)]))


def test_lean_files_carry_negative_controls():
    for name in CERTIFIED:
        text = (cc.CERT_DIR / f"{name}.lean").read_text(encoding="utf-8")
        assert "theorem checks : check certificate = true := by decide +kernel" in text
        assert "theorem rejects_wrong_bound" in text and "theorem rejects_bound_with_zero" in text


def test_an_empty_box_is_rejected():
    _, _, _, cert = _certified("MlpSgd")
    box = dict(cert.box)
    box[cert.names[0]] = (Q(1), Q(0))
    assert cc.verify(cc.Certificate(cert.names, box, cert.coefs))
    text = (cc.CERT_DIR / "MlpSgd.lean").read_text(encoding="utf-8")
    assert "theorem rejects_empty_box" in text


def test_coherent_init_outputs_have_no_reading():
    """A linear output the derivation reads as a coherent sum at init (`Assumptions.init_coherent`, e.g. weight
    reuse) gets no CLT reading, so nothing downstream is certified from it."""
    import dataclasses
    _, d, _, _ = _certified("MlpSgd")
    entry = (d.graph.tensors["W_h1"], tuple(k.name for k in d.graph.params["W_h1"].in_dims))
    coherent = dataclasses.replace(d, assumptions=dataclasses.replace(d.assumptions, init_coherent=(entry,)))
    cfg = cc.Config(d.graph, coherent, parameterize(d, optimizers()["MlpSgd"]))
    fwd = cc.forward_readings(cfg)
    assert isinstance(fwd["W_h1"], cc.Unavailable) and "coherent init" in fwd["W_h1"].reason
    assert isinstance(fwd["h1"], cc.Unavailable)
    assert not isinstance(fwd["h0"], cc.Unavailable)


def test_an_interval_containing_zero_is_undetermined_not_forced():
    t = cc.Target("mu[x]", 1, [], [cc.Entry("eta - 1", cc.sub(cc.theta("eta"), cc.lit(1)))])
    cert = cc.build([t])
    assert not t.certified and t.reason.startswith("undetermined")
    assert cert.coefs == []
    # a side condition must be positive, not merely nonzero
    t = cc.Target("mu[y]", 1, [], [cc.Entry("main", cc.theta("eta")),
                                   cc.Entry("side", cc.neg(cc.theta("eta")), side=True)])
    cc.build([t])
    assert not t.certified


# ----- what is certified, and why the rest is not ------------------------------------------------------------

MLP_ALL = {"sigma[W_in]", "mu[W_in]", "mu[b_in]", "sigma[W_h1]", "mu[W_h1]", "mu[b_h1]", "mu[W_out]", "mu[b_out]"}
EXPECTED = {
    # a readout through a relu layer (Gaussian-CDF / orthant atoms) or an increasing smooth one (tanh, sigmoid under Adam):
    # the step-1 change of the readout's input rotated by its init weight (test_claims_coefficients.py)
    "MlpSgd": MLP_ALL | {"sigma[W_out]"},
    "MlpAdam": MLP_ALL | {"sigma[W_out]"},
    "MlpMuon": MLP_ALL | {"sigma[W_out]"},
    "MlpTanhAdam": MLP_ALL | {"sigma[W_out]"},
    "MlpSiluSgd": MLP_ALL | {"sigma[W_out]"},
    "MlpSigmoidMuon": MLP_ALL | {"sigma[W_out]"},
    "MlpGeluAdam": MLP_ALL | {"sigma[W_out]"},
    # the final block's MLP and W_o (gradient through the final norm and the residual stream), the fixed-dim qk-norms' init
    # scale, the scores' multiplier (the scores reach Theta(1)); not the parameters upstream of attention (attention backward,
    # 7), nor the depth multipliers (2: they bind through the depth-alignment assumption)
    "DeepTransformerAdam": {"sigma[embed]", "sigma[ln_attn]", "sigma[W_q]", "sigma[W_k]", "sigma[W_v]", "sigma[W_o]",
                            "sigma[ln_mlp]", "sigma[W_up]", "sigma[W_down]", "sigma[ln_f]", "mu[ln_f]", "mu[unembed]",
                            "sigma[unembed]", "sigma[q_norm]", "sigma[k_norm]", "mu[ln_mlp]", "mu[W_up]",
                            "mu[W_down]", "mu[W_o]", "mu[W_v]", "alpha[scores]"},
}
# SGD: the same targets; its norm gains' step-1 change through `gain_sgd_step`
EXPECTED["DeepTransformerSgd"] = EXPECTED["DeepTransformerAdam"]


@pytest.mark.parametrize("name", CERTIFIED)
def test_certified_targets(name):
    _, _, tgts, _ = _certified(name)
    assert {t.target for t in tgts if t.certified} == EXPECTED[name]


def test_reasons_for_what_is_not_certified():
    reasons = {(name, t.target): t.reason for name in CERTIFIED for t in _certified(name)[2] if not t.certified}
    transformers = {"DeepTransformerAdam", "DeepTransformerSgd"}
    for name in transformers:
        dt = {t: r for (n, t), r in reasons.items() if n == name}
        assert all(GROWN_MAP_ATTAINMENT.name in dt[f"alpha[{r}]"] for r in ("res_attn", "res_mlp"))
        for target in ("mu[W_q]", "mu[W_k]", "mu[q_norm]", "mu[k_norm]"):
            assert "the gradient of the attention probabilities is not read" in dt[target], (name, target)
        for target in ("mu[ln_attn]", "mu[embed]"):
            assert "its gradient is p_j u over the keys of attn" in dt[target], (name, target)
        assert "a sum over 2 uses" in dt["mu[embed]"] and "a sum over 3 uses" in dt["mu[ln_attn]"]
        assert set(dt) == {"mu[W_q]", "mu[W_k]", "mu[q_norm]", "mu[k_norm]", "mu[ln_attn]", "mu[embed]",
                           "alpha[res_attn]", "alpha[res_mlp]"}, name
    assert {n for n, _ in reasons} == transformers


@pytest.mark.parametrize("name, target", [("MlpAdam", "mu[W_in]"), ("MlpTanhAdam", "mu[W_in]"),
                                          ("MlpGeluAdam", "mu[W_in]"), ("DeepTransformerAdam", "mu[W_o]"),
                                          ("DeepTransformerAdam", "mu[W_v]")])
def test_adam_targets_closed_by_the_cauchy_schwarz_pairing(name, target):
    """These rows were open under <G, U> >= ||G||_1 - nnz eps; s^2 / (s + nz eps) certifies them with no Adam side
    condition, citing the pairing claim, and W_o's input reading the attention forward claims and value independence."""
    _, _, tgts, _ = _certified(name)
    t = next(t for t in tgts if t.target == target)
    assert t.certified and t.step == 1 and not t.exact
    assert {"first_step_descent", "adam_first_step_pairing", "linear_backward_random"} <= set(t.cites)
    assert {"vanishing_logits", "gradient_independence", "one_sample_one_position"} <= set(t.assumptions)
    depth_side = f"{target} side: depth reverse-triangle bracket > 0 for every depth ratio N >= L0 = 16384"
    assert [e.label for e in t.entries if e.side] == ([depth_side] if name == "DeepTransformerAdam" else [])
    if target == "mu[W_o]":
        assert {"attend_mean_plus_noise", "attend_noise_lower"} <= set(t.cites)
        assert {"value_independence", "gp_limit"} <= set(t.assumptions)
    if target == "mu[W_v]":
        assert {"attention_value_weight_gradient", "attention_average_energy"} <= set(t.cites)
        assert {"attended_input_correlation", "attention_conditional_law"} <= set(t.assumptions)


def test_sgd_norm_gain_coefficient():
    """SGD on a norm gain: the module docstring's norm-gain coefficient, citing `gain_sgd_step` under
    `norm_gain_independence`, on the transformer's two gains and on a norm gain between two linears."""
    from tensor_engine import Graph, SGD, MultiplierFree, derive_for

    def check(d, tgts, p):
        t = next(t for t in tgts if t.target == f"mu[{p}]")
        assert t.certified and t.step == 1 and not t.exact
        assert {"sgd_pairing", "gain_sgd_step"} <= set(t.cites) and "first_step_descent" not in t.cites
        assert "norm_gain_independence" in t.assumptions and "norm_gain_independence" in cc.ASSUMPTION_TEXT
        cfg = cc.Config(d.graph, d, parameterize(d, SGD, MultiplierFree()))
        fwd = cc.forward_readings(cfg)
        bwd = cc.backward_readings(cfg, fwd)
        op = cc._op_of(d.graph, p)
        x_hat = cc._norm_input_reading(op, fwd[op.inputs[0].name], cfg)
        expected = cfg.lr(p).sq() * cfg.mult(p).sq().sq() * bwd[op.output.name].ms * x_hat.ms.sq()
        assert t.entries[0].expr == expected.e

    _, d, tgts, _ = _certified("DeepTransformerSgd")
    for p in ("ln_mlp", "ln_f"):
        check(d, tgts, p)
    graph = Graph()
    feature, hidden, output = graph.dim("feature"), graph.dim("channel", width=1), graph.dim("result")
    h = graph.norm(graph.linear(graph.input("sample", feature), hidden, "first"), "gain")
    graph.loss(graph.linear(h, output, "last"), CROSS_ENTROPY)
    _, d, tgts, _ = certify(CertificateDerivation("GainMlp", "gain", lambda: derive_for(graph, SGD), SGD,
                                                  MultiplierFree()))
    check(d, tgts, "gain")


def test_value_projection_update_reads_the_attended_input():
    """A linear feeding an attend's values: its gradient is k u x_bar_h^T per probability row, read with x_bar's bounds
    ms(x) / K <= ms(x_bar) <= ms_hi(x); certified under SGD, refused (rank up to the heads) under rank-one Muon, and
    nothing upstream reads the per-key gradient p_j u."""
    from tensor_engine import MultiplierFree, derive_for, primitives
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.model_zoo.models import deep_transformer

    (_, d, tgts, _), _ = _run_of("DeepTransformerSgd")
    t = next(t for t in tgts if t.target == "mu[W_v]")
    assert t.certified and t.step == 1 and not t.exact
    assert {"attention_value_weight_gradient", "attention_average_energy", "sgd_pairing"} <= set(t.cites)
    assert "attended_input_correlation" in t.assumptions and "attention_conditional_law" not in t.assumptions
    assert "change of attn at fixed probabilities" in t.entries[0].label
    assert "at most the largest change of W_v over the visible keys" in t.entries[0].label
    cfg = cc.Config(d.graph, d, parameterize(d, _run_of("DeepTransformerSgd")[1]))
    fwd = cc.forward_readings(cfg)
    bwd = cc.backward_readings(cfg, fwd)
    attend = next(op for op in d.graph.ops if op.kind == "attend")
    averaging = primitives.of(attend).averaging(attend, 1)
    assert bwd["W_v"].averaged == averaging and bwd["W_v"].ms == bwd["attn"].ms
    xbar = cc._averaged_input(fwd["ln_attn"], averaging)
    point = cc.point_of(cc.thetas(xbar.ms.e))
    assert cc.value(xbar.ms.e, point) == pytest.approx(cc.value(fwd["ln_attn"].ms.e, point) / point["keys"])
    assert xbar.ms_hi is fwd["ln_attn"].ms_hi
    adam = next(t for t in _certified("DeepTransformerAdam")[2] if t.target == "mu[W_v]")
    assert "attention_conditional_law" in adam.assumptions
    assert isinstance(bwd["ln_attn"], cc.Unavailable) and "p_j u" in bwd["ln_attn"].reason
    muon = Chain(Orthogonal(rank="one"), "muon")
    _, _, muon_targets, _ = certify(CertificateDerivation(
        "DeepTransformerMuon", "muon", lambda: derive_for(deep_transformer(), muon, init_independent_of=("depth",)),
        muon, MultiplierFree()))
    assert "per row of the probabilities (rank up to the rows)" in next(t for t in muon_targets if t.target == "mu[W_v]").reason


def _attention_graph(probabilities, own_values=True):
    """One attention block whose weights are ``probabilities(graph, scores)``, over values of tokens of their own
    (``own_values``; else maps of one input meet across the keys, which attend's init moment carries through the
    values' position correlation, `Dependence.across_moment`)."""
    from tensor_engine import Graph, Mono

    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q, k = (g.linear(h, (heads, head_dim), name) for name in ("W_q", "W_k"))
    values = g.linear(g.input("value_tokens", vocab), d, "value_embed") if own_values else h
    v = g.linear(values, (heads, head_dim), "W_v")
    scores = g.contract(q, k, over=head_dim, name="scores")
    out = g.reshape(g.attend(probabilities(g, scores), v, "attn"), (d,), "merge")
    g.loss(g.linear(out, vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_attention_moments_read_values_of_the_queries_tokens():
    """The switch `_attention_graph` makes: values of the queries' and keys' tokens meet them across the keys through
    the tokens' Gram, which attend's init moment carries through the values' position correlation
    (`Dependence.across_moment`): under the score rows' law (`softmax.SCORE_ROWS`) it predicts as for tokens of their
    own."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.torch_model import GraphModel, Shape

    def model(own_values):
        graph = _attention_graph(lambda g, scores: g.softmax(scores, "probs"), own_values)
        d = derive_for(graph, ADAM)
        base = {"vocab": 11, "d_model": 16, "heads": 2, "head_dim": 8}
        return GraphModel(graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}))

    assert model(False).predicted_rms(8)["attn"] == pytest.approx(model(True).predicted_rms(8)["attn"])


def test_only_ops_with_weights_summing_to_one_answer_averaging():
    """The `Primitive.averaging` hook: attend is the one answerer, and only over a softmax row on a prefix of keys (the
    claims it cites are stated for those). A sink softmax (weights sum below 1) and a key-masked softmax answer None,
    and so does every primitive that does not override the hook. `pool` stays unanswered: its weights are one softmax
    per channel over a block (the claims share one weight vector across coordinates), and no Lean claim covers its
    backward or its blocks."""
    from tensor_engine import primitives
    from tensor_engine.claims import (ATTENTION_AVERAGE_ENERGY, ATTENTION_SINGLE_KEY_ZERO,
                                      ATTENTION_VALUE_WEIGHT_GRADIENT)
    from tensor_engine.primitives.base import Averaging, Primitive

    answerers = {kind for kind, p in primitives.PRIMITIVES.items() if type(p).averaging is not Primitive.averaging}
    assert answerers == {"attend"}

    def attend_of(probabilities):
        return next(op for op in _attention_graph(probabilities).ops if op.kind == "attend")

    softmax = attend_of(lambda g, scores: g.softmax(scores, "probs"))
    averaging = primitives.of(softmax).averaging(softmax, 1)
    assert averaging.producer == "attn" and averaging.rows == softmax.inputs[0].dims
    assert (averaging.gradient_claim, averaging.energy_claim) == (ATTENTION_VALUE_WEIGHT_GRADIENT,
                                                                  ATTENTION_AVERAGE_ENERGY)
    assert primitives.of(softmax).averaging(softmax, 0) is None
    sink = attend_of(lambda g, scores: g.sink_softmax(scores, "probs", keys=scores.producer.attrs["keys"]))
    masked = attend_of(lambda g, scores: g.softmax(g.keymask(scores, "masked", "window", count=4), "probs",
                                                   mask="none"))
    for op in (sink, masked):
        assert primitives.of(op).averaging(op, 1) is None, op.inputs[0].producer.kind
    with pytest.raises(ValueError, match="sum to 1"):
        Averaging("attn", softmax.attrs["keys"], (), ATTENTION_VALUE_WEIGHT_GRADIENT, ATTENTION_SINGLE_KEY_ZERO,
                  "correlation", "law", "probabilities", "keys")


def test_averaging_answers_exactly_where_the_read_rows_are_prefix_softmax_rows(monkeypatch):
    """attend's `averaging` answers exactly where the key visibility its forward moments and first steps read
    (`softmax.row_visibility`, noted on the probabilities) gives every query row a nonempty prefix of the keys and no
    sink: the rows `Ops.causalSoftmaxRow` models in the claims it cites. Cross attention (6 keys, 4 queries) and an
    appended zero key (add_zero_attn: a constant score, the weights still summing to 1 over the attended axis) answer;
    a key window and a sink do not."""
    import numpy as np
    from torch import nn

    from tensor_engine import ADAM, derive_for, primitives
    from tensor_engine.frontend import trace
    from tensor_engine.primitives.attend import Attend
    from tensor_engine.primitives.base import finite_keys
    from tensor_engine.torch_model import GraphModel, Shape

    read = {}
    predict = Attend.predict

    def spy(self, op, xs, ctx):
        visibility = ctx.notes[op.inputs[0]][1]
        read[op.output.name] = (visibility, visibility.mask(ctx.seq_len, finite_keys(op, ctx)))
        return predict(self, op, xs, ctx)

    monkeypatch.setattr(Attend, "predict", spy)

    def model_of(graph, base, ratios):
        d = derive_for(graph, ADAM)
        return GraphModel(graph, d, parameterize(d, ADAM), Shape(base, ratios, {}))

    def graph_case(probabilities):
        graph = _attention_graph(probabilities)
        base = {"vocab": 11, "d_model": 16, "heads": 2, "head_dim": 8}
        return graph, model_of(graph, base, {"width": 1.0}), 8

    def traced_case(zero_attn):
        class Attention(nn.Module):
            def __init__(self, width):
                super().__init__()
                self.attn = nn.MultiheadAttention(width, 2, bias=False, batch_first=True, add_zero_attn=zero_attn)
                self.head = nn.Linear(width, 5)

            def forward(self, q, source, values):
                return self.head(self.attn(q, source, values, need_weights=False)[0])

        traced = trace(Attention, lambda model: (torch.randn(2, 4, model.head.in_features),
                                                 torch.randn(2, 6, model.head.in_features),
                                                 torch.randn(2, 6, model.head.in_features)),
                       (8, 16), {"q": "BTF", "source": "BTF", "values": "BTF"})
        base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
        return traced.graph, model_of(traced.graph, base, traced.ratios({"width": 8})), 4

    cases = {
        "causal": graph_case(lambda g, scores: g.softmax(scores, "probs")),
        "none": graph_case(lambda g, scores: g.softmax(scores, "probs", mask="none")),
        "window": graph_case(lambda g, scores: g.softmax(g.keymask(scores, "masked", "window", count=4), "probs",
                                                         mask="none")),
        "sink": graph_case(lambda g, scores: g.sink_softmax(scores, "probs", keys=scores.producer.attrs["keys"])),
        "cross": traced_case(False),
        "zero_attn": traced_case(True),
    }
    answered = set()
    for name, (graph, model, queries) in cases.items():
        read.clear()
        model.predicted_rms(queries)
        (attend,) = (op for op in graph.ops if op.kind == "attend")
        visibility, mask = read[attend.output.name]
        prefix = all(row.any() and (row == (np.arange(len(row)) < row.sum())).all() for row in mask)
        if primitives.of(attend).averaging(attend, 1) is not None:
            answered.add(name)
        assert (name in answered) == (prefix and visibility.sink is None), name
    assert answered == {"causal", "none", "cross", "zero_attn"}
    assert read[attend.output.name][1].shape == (4, 7)        # the appended zero key is one of the attended keys


def test_every_assumption_a_target_cites_has_a_text_and_a_missing_one_raises():
    """Rendering never falls back to a placeholder: each assumption the targets cite (certified or not) is in
    `ASSUMPTION_TEXT`, and a certified target citing an unknown one makes the file refuse to render."""
    from dataclasses import replace

    cited = {a for name in CERTIFIED for t in _certified(name)[2] for a in t.assumptions}
    assert cited and cited <= set(cc.ASSUMPTION_TEXT)
    description, _, targets, certificate = _certified("MlpSgd")
    bad = [replace(t, assumptions=t.assumptions + ("no_such_assumption",)) if t.certified else t for t in targets]
    with pytest.raises(ValueError, match="no_such_assumption"):
        cc.render_lean_file("MlpSgd", description, bad, certificate)
    cc.render_lean_file("MlpSgd", description, targets, certificate)


def test_report_lists_every_target():
    for name in CERTIFIED:
        _, _, tgts, cert = _certified(name)
        text = cc.format_report(name, tgts, cert)
        for t in tgts:
            assert t.target in text


# ----- the readings agree with the engine's exponents ---------------------------------------------------------

@pytest.mark.parametrize("name", CERTIFIED)
def test_readings_have_the_engines_exponents(name):
    """The engine's exponents are upper bounds: no reading's mean-square exponent exceeds twice the engine's forward /
    gradient exponent, and the readings attain it on most tensors (the exceptions are, e.g., a zero-init bias's
    output, whose engine scale includes the bias's grown size)."""
    _, d, _, _ = _certified(name)
    rules = parameterize(d, optimizers()[name])
    cfg = cc.Config(d.graph, d, rules)
    fwd = cc.forward_readings(cfg)
    bwd = cc.backward_readings(cfg, fwd)
    checked, equal = 0, 0
    for readings, engine in ((fwd, d.forward), (bwd, d.grad)):
        for t, r in readings.items():
            if isinstance(r, cc.Unavailable) or engine.get(t) is None:
                continue
            twice = engine[t] * 2
            assert r.ms.x == twice or cc._dominated(r.ms.x, twice), (t, r.ms.x, twice)
            checked += 1
            equal += r.ms.x == twice
    assert checked >= 8 and equal >= checked - 2


# ----- validation against the executed model (CPU; never an input to a certificate) ------------------------------

def _run(name, base, ratios, base_depth, tokens, loss_at_last):
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    (_, d, tgts, cert), optimizer = _run_of(name)
    model = GraphModel(d.graph, d, parameterize(d, optimizer), Shape(base, ratios, base_depth))
    opt = EngineOptimizer(param_groups(model, 1e-2, 1e-12, optimizer=optimizer, base_betas=(0.9, 0.99)))
    (logits,), rec = model(tokens, record=True)
    vocab = logits.shape[-1]
    target = torch.randint(0, vocab, (1,))
    loss = F.cross_entropy(logits[:, -1] if loss_at_last else logits[0], target)
    inputs = {}
    for op in d.graph.ops:
        if op.param is not None and op.kind in ("linear", "norm"):
            src = op.inputs[0].name
            x = rec[src][-1] if src in rec else                 F.one_hot(tokens, model.shape.size(d.graph, op.inputs[0].dims[0].name)).float()
            inputs[op.param.name] = x[0].detach().clone()
    before = {k: v.detach().clone() for k, v in model.params.items()}
    loss.backward()
    opt.step()
    out = {}
    for t in tgts:
        if not t.certified:
            continue
        kind, p = t.target[:-1].split("[")
        if kind == "alpha":                     # a multiplier: the scores' scale, checked in test_scores_reach_a_nonzero_theta_one_scale
            continue
        op = cc._op_of(d.graph, p)
        if kind == "sigma" and t.step == 1:      # a readout's step-1 change (test_claims_coefficients.py)
            continue
        if kind == "sigma":
            out[t.target] = sum(r.pow(2).mean().item() for r in rec[op.output.name]) / len(rec[op.output.name])
            continue
        k = model.multiplier(p)
        # the LAST layer's weight: its gradient comes from the loss position alone (rank one), and `inputs` is the
        # last layer's input at that position; an earlier layer's weight also gets gradients through the later
        # layers' attention from the other positions
        layer = len(rec[op.output.name]) - 1
        dw = (model.params[f"{p}__{layer}"] - before[f"{p}__{layer}"]) * k
        attend = next((o for o in d.graph.ops if o.kind == "attend" and o.inputs[1] is op.output), None)
        if op.kind == "linear" and attend is not None:
            # the attend output's change at fixed probabilities: k dW x_bar_h, x_bar_h = sum_j p_hj x_j at the loss row
            probs = rec[attend.inputs[0].name][layer][0, -1].detach()                    # (keys, *probability rows)
            xbar = torch.einsum("k...,ki->...i", probs, inputs[p])
            change = (dw * xbar.reshape(*xbar.shape[:-1], *[1] * (dw.dim() - xbar.dim()), -1)).sum(-1)
        elif op.kind == "linear":
            change = inputs[p][-1] @ dw.T
        elif op.kind == "bias":
            change = dw
        else:                                   # norm gain: dg * x_hat, x_hat = output / gain
            change = dw * rec[op.output.name][-1][0, -1].detach() / (before[f"{p}__{layer}"] * k)
        out[t.target] = change.pow(2).mean().item()
    return out


def _measure(name, seeds, vocab_in, positions, **kw):
    sums = {}
    for seed in range(seeds):
        torch.manual_seed(seed)
        tokens = torch.randint(0, vocab_in, (1, positions))
        for t, v in _run(name, tokens=tokens, **kw).items():
            sums[t] = sums.get(t, 0.0) + v / seeds
    return sums


def _predicted(name, keys=16):
    (_, _, tgts, cert), _ = _run_of(name)
    point = cc.point_of(cert.names)
    point.update({"keys": float(keys), "size[head_dim]": 1.0})
    return {t.target: (cc.value(t.entries[0].expr, point), t.exact) for t in tgts
            if t.certified and not (t.target.startswith("sigma") and t.step == 1) and not t.target.startswith("alpha")}


@pytest.mark.parametrize("name", ["MlpSgd", "MlpAdam", "MlpMuon", "MlpTanhAdam", "MlpSiluSgd", "MlpSigmoidMuon",
                                  "MlpGeluAdam"])
def test_mlp_coefficients_match_the_executed_first_step(name):
    """One sample, one position, base sizes 64 (in, hidden) and 10 classes, base lr 1e-2, at width ratio 8. SGD's
    coefficients are exact (within sampling error); Adam's are lower bounds; Muon's are exact given the
    Newton-Schulz gain s (the point uses s = 1), so measured / predicted is s^2, inside the band [0.68^2, 1.21^2].
    24 seeds: one input column sets the hidden scale, so a few seeds fluctuate by ~15%."""
    measured = _measure(name, seeds=24, base={"in": 64, "hidden": 64, "out": 10}, ratios={"width": 8.0},
                        base_depth={}, loss_at_last=False, vocab_in=64, positions=1)
    for target, (pred, exact) in _predicted(name).items():
        ratio = measured[target] / pred
        muon_matrix = name in ("MlpMuon", "MlpSigmoidMuon") and target.startswith("mu[W")
        if muon_matrix:
            assert 0.68 ** 2 * 0.9 <= ratio <= 1.21 ** 2 * 1.1, (target, ratio)
        elif exact:
            assert 0.85 <= ratio <= 1.18, (target, ratio)
        else:
            assert ratio >= 0.95, (target, ratio)


@pytest.mark.parametrize("name,depth", [("DeepTransformerAdam", 1.0), ("DeepTransformerAdam", 8.0),
                                        ("DeepTransformerSgd", 1.0), ("DeepTransformerSgd", 8.0)])
def test_transformer_coefficients_lower_bound_the_executed_model(name, depth):
    """Deep transformer (Adam, SGD): 16 positions, loss at the last one, base width 64 (heads of size 1), 10 tokens, width
    ratio 4, depth ratio 1 (2 layers) and 8 (16 layers: the residual factor 1/8, the depth limit the stream's upper bound
    and the summed gradient are read in). Every certified coefficient is a lower bound (or exact) on the measured mean
    square of the LAST layer's step-1 change (its gradient is rank one)."""
    base = {"vocab": 10, "d_model": 64, "heads": 64, "head_dim": 1, "d_ff": 64}
    measured = _measure(name, seeds=4, base=base, ratios={"width": 4.0, "depth": depth},
                        base_depth={"stream": 2}, loss_at_last=True, vocab_in=10, positions=16)
    for target, (pred, exact) in _predicted(name).items():
        assert measured[target] / pred >= 0.95, (target, measured[target], pred)


def test_lower_bounds_and_exact_flags():
    for name in ("MlpSgd", "MlpSiluSgd"):
        _, _, tgts, _ = _certified(name)
        # SGD's coefficients are exact, except a readout through silu (first order minus a Taylor remainder: a lower bound)
        assert all(t.exact for t in tgts if t.certified and not (name == "MlpSiluSgd" and t.target == "sigma[W_out]"))
    for name in ("MlpAdam", "DeepTransformerAdam", "MlpTanhAdam", "MlpGeluAdam"):
        _, _, tgts, _ = _certified(name)
        assert all(not t.exact for t in tgts if t.certified and t.target.startswith("mu"))


def test_gelu_layer_reads_through_a_lower_bound_variance():
    """The deep transformer's GELU input is only a lower-bound Gaussian reading (rms norm output): act_gelu_lower's
    v/4 <= E gelu(z)^2 (monotone in v, any scale) still gives the W_down init coefficient; the v-free brackets the
    certificates use are the claims' (and Lean's bracketOk accepts them); E|gelu(z)| = E|silu(z)| = sqrt(v / (2 pi))
    (act_abs_mean) numerically."""
    from tensor_engine.claims import act_lower
    _, _, tgts, _ = _certified("DeepTransformerAdam")
    down = next(t for t in tgts if t.target == "sigma[W_down]")
    assert down.certified and "act_gelu_lower" in down.cites
    for fn, kind in (("silu", "silu_d"), ("gelu", "gelu_d")):
        _, lo, hi = cc.FLAT_DERIVATIVE[fn]
        for a, b in ((0, 0), (0, 10 ** 6), (Q(1, 3), 7)):
            assert act_lower.bracket_ok(kind, a, b, lo, hi)
    assert cc.SUP_DERIVATIVE["gelu"] == Q(5, 4) and set(cc.SUP_PROVED) == {"tanh", "sigmoid", "silu", "gelu"}
    gen = torch.Generator().manual_seed(5)
    for v in (0.01, 1.0, 25.0):
        z = torch.randn(2_000_000, generator=gen, dtype=torch.float64) * v ** 0.5
        want = (v / (2 * torch.pi)) ** 0.5
        for act in (F.gelu, F.silu):
            draws = act(z).abs()
            assert draws.mean().item() == pytest.approx(want, rel=bands.mean_rel(draws.numpy(), want, tests=6))


def test_gelu_mlp_uses_the_mean_abs_reading():
    """MlpGeluAdam: Adam's bound on W_out needs E|gelu(z)| (act_abs_mean, cited only where that reading is used), and
    the gelu backward's mean |.| uses the proved sup |gelu'| <= 5/4 (`activation_derivative_sups`, no elementary assumption)."""
    _, _, tgts, _ = _certified("MlpGeluAdam")
    by = {t.target: t for t in tgts}
    assert "act_abs_mean" in by["mu[W_out]"].cites
    assert "act_abs_mean" not in by["sigma[W_h1]"].cites
    assert by["mu[W_in]"].certified and "act_gelu_backward_lower" in by["mu[W_in]"].cites
    # the elementary suprema (also the readout's Taylor remainder, sup |gelu''| <= 4/5) are proved: no assumption left
    assert all("elementary_sup_bounds" not in t.assumptions for t in tgts if t.certified)
    assert "activation_derivative_sups" in by["sigma[W_out]"].cites


def _reading(ms, law="gaussian", x=None):
    from tensor_engine import Mono
    q = cc.Q(cc.lit(ms), x if x is not None else Mono())
    return cc.Reading(q, q, cc.Q(cc.lit(1)), law)


@pytest.mark.parametrize("fn", ["silu", "gelu"])
def test_flat_derivative_branch_on_a_non_unit_gaussian(fn):
    """Synthetic graph: the silu / gelu backward at a pre-activation that is a centred Gaussian of a non-Theta(1)
    scale (no Gaussian-moment atom applies) uses the variance-free brackets of E phi'(z)^2; a non-Gaussian
    pre-activation gets no reading."""
    from tensor_engine import Mono
    from tensor_engine.model_zoo.models import mlp
    g = mlp(act=fn)
    op = next(o for o in g.ops if o.kind == "act")
    grad = _reading(Q(3))
    fwd = {op.inputs[0].name: _reading(Q(2), x=Mono.of(width=Q(-1, 2)))}
    r = cc._backward(op, 0, grad, fwd, None)
    _, lo, hi = cc.FLAT_DERIVATIVE[fn]
    assert isinstance(r, cc.Reading) and not r.exact
    assert cc.interval(r.ms.e, {}) == (3 * lo, 3 * lo) and cc.interval(r.ms_hi.e, {}) == (3 * hi, 3 * hi)
    assert "act_gaussian_brackets" in r.cites and r.abs is not None
    fwd = {op.inputs[0].name: _reading(Q(2), law="other", x=Mono.of(width=Q(-1, 2)))}
    assert isinstance(cc._backward(op, 0, grad, fwd, None), cc.Unavailable)


def test_residual_reading_is_gaussian_only_with_a_centred_branch():
    """A stream / residual reading is a (centred) Gaussian only if every summand is: a relu branch added straight
    into the stream makes the sum 'other', so a gelu reading the stream gets no reading (act_gelu_lower needs a
    centred Gaussian)."""
    from tensor_engine import Graph, Mono
    from tensor_engine.solve import derive_for
    from tensor_engine import ADAM
    def build(branch_act):
        g = Graph()
        tok, d = g.dim("vocab"), g.dim("d_model", width=1)
        h = g.stream(g.linear(g.input("tokens", tok), d, "embed"), "stream",
                     depth=Mono.of(depth=1))
        b = g.linear(g.norm(h, "ln"), d, "W_b")
        h = g.residual(h, g.act(b, branch_act, name="br") if branch_act else b, "res")
        g.loss(g.linear(g.act(h, "gelu", name="out_act"), tok, "unembed"), CROSS_ENTROPY)
        return g
    for branch_act, law in ((None, "gaussian"), ("relu", "other")):
        d = derive_for(build(branch_act), ADAM)
        fwd = cc.forward_readings(cc.Config(d.graph, d, parameterize(d, ADAM)))
        assert fwd["res"].law == law and fwd["stream"].law == law
        assert isinstance(fwd["out_act"], cc.Reading) == (law == "gaussian")


# ----- fixed-dimension norms, norm backward, residual-stream gradients (the deep transformer's new targets) --------------

@cache
def _fixed_norm_exact(d, v, eps):
    """E[ms / (ms + eps)] for ms = (v / d) chi^2_d, as 1 - E[eps / (ms + eps)] with the complement in closed form:
    E[a / (X + a)] = a int_0^inf e^(-ta) (1 + 2t)^(-d/2) dt = z e^z E_(d/2)(z), z = a / 2 = eps d / (2 v), evaluated
    at 40 digits (quadrature's extrapolation can return a negative complement)."""
    import mpmath
    with mpmath.workdps(40):
        z = mpmath.mpf(eps) * d / (2 * mpmath.mpf(v))
        return float(1 - z * mpmath.exp(z) * mpmath.expint(mpmath.mpf(d) / 2, z)) if eps else 1.0


FIXED_NORM_POINT = {"gain[q_norm]": 1.0, "eps_norm": 1e-12, "size[head_dim]": 1.0, "std[W_q]": 1.0,
                    "gain[ln_attn]": 1.0, "std[embed]": 1.0, "size[d_model]": 64.0}


@cache
def _fixed_norm_readings():
    _, d, _, _ = _certified("DeepTransformerAdam")
    cfg = cc.Config(d.graph, d, parameterize(d, optimizers()["DeepTransformerAdam"]))
    fwd = cc.forward_readings(cfg)
    return fwd["W_q"], fwd["q_norm"]



@pytest.mark.parametrize("d, v, eps", [(8, 1.0, 1e-3), (64, 0.3, 1e-6), (2, 4.0, 1e-3)])
def test_the_fixed_norm_closed_form_matches_quadrature_where_it_converges(d, v, eps):
    from scipy.integrate import quad
    from scipy.stats import chi2
    value, err, info = quad(lambda x: x * v / d / (x * v / d + eps) * chi2.pdf(x, d), 0, float("inf"), epsabs=0,
                            epsrel=1e-12, limit=500, full_output=1)[:3]
    assert info["last"] < 500 and _fixed_norm_exact(d, v, eps) == pytest.approx(value, abs=10 * err + 1e-15)

@pytest.mark.parametrize("d", [1, 2, 8, 64])
@pytest.mark.parametrize("v", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("eps", [0.0, 1e-12, 1e-6, 1e-3])
@pytest.mark.parametrize("delta", [0.01, 0.1, 0.5])
def test_fixed_norm_bound_lies_below_the_exact_expectation(d, v, eps, delta):
    """`fixed_norm_output_lower`, numerically: (1 - delta)(1 - sqrt(2 d t / (pi v))) <= E[ms / (ms + eps)] <= 1 with
    t = eps (1 - delta) / delta for iid N(0, v) coordinates. At delta = 0.1 also check the shipped coefficients."""
    t = eps * (1 - delta) / delta
    bound = (1 - delta) * (1 - math.sqrt(2 * d * t / (math.pi * v)))
    exact = _fixed_norm_exact(d, v, eps)
    assert bound <= exact <= 1
    if delta == 0.1:
        query, norm = _fixed_norm_readings()
        point = FIXED_NORM_POINT | {"size[head_dim]": float(d), "eps_norm": eps}
        # Set the input variance to v by rescaling the query projection's init.
        point["std[W_q]"] = math.sqrt(v / cc.value(query.ms.e, point))
        lower, upper = cc.value(norm.ms.e, point), cc.value(norm.ms_hi.e, point)
        assert lower == pytest.approx(bound, abs=1e-14, rel=0)
        assert upper == 1.0
        assert lower <= exact <= upper


def test_fixed_norm_reading_is_the_certified_expression():
    """The reading for the qk-norm's init scale: lower bound g^2 (9/10)(1 - sqrt(2 d t / (pi v))), t = 9 eps_norm, upper
    bound g^2; the exact value (iid Gaussian coordinates at the executed head size 1, v = 1) lies between."""
    _, r = _fixed_norm_readings()
    assert isinstance(r, cc.Reading) and not r.exact and r.law == "other" and r.abs is None
    assert "fixed_norm_output_lower" in r.cites and "rms_norm_output" in r.cites
    lower, upper = cc.value(r.ms.e, FIXED_NORM_POINT), cc.value(r.ms_hi.e, FIXED_NORM_POINT)
    assert upper == 1.0 and 0.89 < lower < 0.9
    assert lower <= _fixed_norm_exact(1, 1.0, 1e-12) <= upper


def _autograd_norm_backward(n, c, seed, eps=1e-12):
    """(ms(x), ms(u), ms(dx), E|dx|) for dx the autograd backward of the executed RMS norm over n entries at an input of
    mean square c and an independent Gaussian output gradient u."""
    from tensor_engine import torch_ops
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(n, generator=g, dtype=torch.float64) * c ** 0.5).requires_grad_(True)
    u = torch.randn(n, generator=g, dtype=torch.float64)
    (dx,) = torch.autograd.grad(torch_ops.norm(x, (-1,), eps=eps), x, grad_outputs=u)
    return x.pow(2).mean().item(), u.pow(2).mean().item(), dx.pow(2).mean().item(), dx.abs().mean().item()


@pytest.mark.parametrize("c", [0.25, 1.0, 4.0])
def test_norm_backward_reading_matches_autograd(c):
    """`_norm_backward`: dx is the centred Gaussian u / r in the width limit, so ms(dx) = ms(u) / (ms(x) + eps) and
    E|dx| = sqrt(2 ms(dx) / pi); and the upper bound ms(dx) <= ms(u) / (ms(x) + eps) holds for every draw
    (rms_norm_backward)."""
    import math
    n = 1 << 16
    for seed in range(3):
        ms_x, ms_u, ms_dx, abs_dx = _autograd_norm_backward(n, c, seed)
        assert ms_dx <= ms_u / (ms_x + 1e-12)                                    # deterministic, every draw
        assert ms_dx == pytest.approx(ms_u / (ms_x + 1e-12), rel=2.0 / n ** 0.5 + 4.0 / n)
        # mean |x| over sqrt(2 mean(x^2) / pi) of n iid Gaussians: relative variance (pi/2 - 3/2) / n (delta method)
        assert abs_dx == pytest.approx(math.sqrt(2 * ms_dx / math.pi),
                                       rel=bands.z(tests=3) * math.sqrt((math.pi / 2 - 1.5) / n))


def test_norm_backward_needs_both_bounds_of_the_input():
    """No upper bound on the input's mean square, no lower bound on the gradient: no reading."""
    _, d, _, _ = _certified("DeepTransformerAdam")
    cfg = cc.Config(d.graph, d, parameterize(d, optimizers()["DeepTransformerAdam"]))
    fwd = cc.forward_readings(cfg)
    ln_f = next(op for op in d.graph.ops if op.output.name == "ln_f")
    grad = fwd["unembed"]                                           # any centred Gaussian reading with an upper bound
    assert isinstance(cc._norm_backward(ln_f, grad, fwd, cfg), cc.Reading)
    stripped = dict(fwd)
    r = fwd["res_mlp"]
    stripped["res_mlp"] = cc.Reading(r.ms, None, r.abs, r.law, r.cites, r.assumptions)
    assert isinstance(cc._norm_backward(ln_f, grad, stripped, cfg), cc.Unavailable)


def test_stream_upper_bound_keeps_the_depth_supremum():
    """For alpha > 1/2, retain the branch term at its N=1 supremum instead of dropping it as N tends to infinity."""
    from tensor_engine.torch_model import GraphModel, Shape
    _, d, _, _ = _certified("DeepTransformerAdam")
    cfg = cc.Config(d.graph, d, parameterize(d, optimizers()["DeepTransformerAdam"]))
    fwd = cc.forward_readings(cfg)
    hi = fwd["res_mlp"].ms_hi
    assert hi is not None and hi.x == fwd["embed"].ms.x
    assert "blocks" in cc.thetas(hi.e)
    base = {"vocab": 10, "d_model": 64, "heads": 64, "head_dim": 1, "d_ff": 64}
    excess = {}
    for depth in (4.0, 32.0):
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, parameterize(d, optimizers()["DeepTransformerAdam"]),
                           Shape(base, {"width": 1.0, "depth": depth}, {"stream": 1}))
        with torch.no_grad():
            _, rec = model(torch.randint(0, 10, (4, 8)), record=True)
        excess[depth] = rec["res_mlp"][-1].pow(2).mean().item() / rec["embed"][0].pow(2).mean().item() - 1
    assert 0 < excess[32.0] < excess[4.0] / 4                       # ~ 1 / L: eight times the depth, a quarter or less


def test_a_depth_dominated_gradient_branch_has_a_uniform_threshold():
    """A depth-decaying use is retained with an exact conservative reverse-triangle threshold."""
    from tensor_engine import Mono
    big = _reading(Q(2))
    small = _reading(Q(3), x=Mono.of(depth=-1))
    combined = cc._combine_uses("g", [big, small])
    assert isinstance(combined, cc.Reading)
    assert combined is not big
    assert combined.depth_min == 4
    assert combined.depth_sides
    assert cc._combine_uses("g", [small, big]).depth_min == 4
    assert isinstance(cc._combine_uses("g", [big, _reading(Q(5))]), cc.Unavailable)
    assert isinstance(cc._combine_uses("g", [big, cc.Unavailable("x")]), cc.Unavailable)
    assert cc._combine_uses("g", [big]) is big


def test_add_pulls_a_shared_factor_out_of_a_difference():
    """a x - b x over a box of x: unfactored, interval arithmetic takes x at opposite ends in the two terms; factored,
    x (a - b) has the exact range. Same value at every point; a constant that may vanish is never pulled out."""
    x, eps = cc.theta("size[x]"), cc.theta("eps")
    diff = cc.sub(cc.mul(cc.lit(2), x), x)
    box = cc.box_of(cc.thetas(diff))
    assert cc.interval(cc.annotate(diff, box), box) == (Q(1), Q(2 ** 16))
    plain = ("add", cc.mul(cc.lit(2), x), cc.mul(cc.lit(-1), x))
    assert cc.interval(cc.annotate(plain, box), box)[0] < 0
    for point in ({"size[x]": 1.0}, {"size[x]": 300.0}):
        assert cc.value(diff, point) == cc.value(plain, point)
    kept = cc.sub(cc.mul(cc.lit(2), eps), eps)
    assert kept[0] == "add"


def _random_positive_tree(rng, depth=4):
    """A tree built from the rewriting constructors, positive on its default box (inverses and roots only of positive
    trees; eps only inside a sum with a positive term)."""
    if depth == 0 or rng.random() < 0.25:
        leaf = rng.choice(["size[a]", "size[b]", "keys", "eta", "std[w]", "gain[g]", "classes[v]", None])
        return cc.lit(Q(rng.randint(1, 9), rng.randint(1, 9))) if leaf is None else cc.theta(leaf)
    a, b = _random_positive_tree(rng, depth - 1), _random_positive_tree(rng, depth - 1)
    shape = rng.choice(["mul", "add", "inv", "sqrt", "eps_sum"])
    if shape == "mul":
        return cc.mul(a, b)
    if shape == "add":
        return cc.add(a, b)
    if shape == "eps_sum":
        return cc.add(a, cc.mul(cc.theta("eps"), b))
    return cc.inv(a) if shape == "inv" else cc.sqrt(a)


def _random_box_point(rng, names):
    point = {}
    for name in names:
        lo, hi = map(float, cc.BOXES[cc.kind_of(name)])
        point[name] = math.exp(rng.uniform(math.log(lo), math.log(hi))) if lo > 0 else rng.uniform(lo, hi)
    return point


def test_add_and_sqrt_rewrites_preserve_values_on_random_positive_trees():
    """value(add(a, b)) = value(a) + value(b) and value(sqrt(a)) = sqrt(value(a)) at random points of the default box
    (no exception is swallowed), on trees where the rewrites fire: shared factors pulled out of a sum, half powers out
    of a root."""
    rng = random.Random(20261031)
    pulled = rooted = 0
    for _ in range(2000):
        a, b = _random_positive_tree(rng), _random_positive_tree(rng)
        if not (cc._positive(a) and cc._positive(b)):
            continue
        point = _random_box_point(rng, cc.thetas(cc.add(a, b)))
        total = cc.add(a, b)
        assert cc.value(total, point) == pytest.approx(cc.value(a, point) + cc.value(b, point), rel=1e-9)
        root = cc.sqrt(a)
        assert cc.value(root, point) == pytest.approx(math.sqrt(cc.value(a, point)), rel=1e-9)
        pulled += total != ("add", a, b) and total[0] == "mul"
        rooted += root[0] == "mul"
    assert pulled > 20 and rooted > 20      # the rewrites are exercised, not only the plain constructors


def test_a_small_rational_depth_gap_has_an_exact_finite_threshold():
    """Exact threshold search must not overflow when a valid rational depth gap is very small."""
    from tensor_engine import Mono

    anchor = _reading(Q(1))
    decaying = _reading(Q(2), x=Mono.of(depth=Q(-1, 100_000)))
    combined = cc._combine_uses("g", [anchor, decaying])

    assert isinstance(combined, cc.Reading)
    assert combined.depth_min == 2 ** 200_000
    assert combined.depth_sides


def test_graph_depth_merge_propagates_its_finite_domain_through_activation():
    """A graph-derived depth sum keeps its threshold and positivity obligation through activation backward."""
    from tensor_engine import Graph, Mono, SGD, UnitInit, derive_for

    graph = Graph()
    width = graph.dim("width", width=1)
    classes = graph.dim("classes")
    preactivation = graph.linear(graph.input("token", width), width, "input")
    activated = graph.act(preactivation, "relu", name="activation")
    stream = graph.stream(activated, "stream", Mono())
    merged = graph.residual(stream, stream, "merged", scale=Mono.of(depth=-1))
    graph.loss(graph.linear(merged, classes, "read", free_axes=("width",)), CROSS_ENTROPY)
    derivation = derive_for(graph, SGD)
    cfg = cc.Config(graph, derivation, parameterize(derivation, SGD, UnitInit()))
    forward = cc.forward_readings(cfg)
    backward = cc.backward_readings(cfg, forward)
    depth_sum = backward[stream.name]
    propagated = backward[preactivation.name]
    assert isinstance(depth_sum, cc.Reading)
    assert isinstance(propagated, cc.Reading)
    assert depth_sum.depth_min > 1
    assert propagated.depth_min == depth_sum.depth_min
    assert propagated.depth_sides == depth_sum.depth_sides


def test_several_fresh_parts_cite_the_k_part_conditioning():
    """An anchor plus two parts, each with its own single-occurrence weight: mean squares add under
    `fresh_weight_conditioning_sum`; one weight read by both parts leaves no reading."""
    from dataclasses import replace

    def fresh(ms, weight):
        return replace(_reading(Q(ms)), centred_in=frozenset({weight}), occurrences=(weight,))

    combined = cc._combine_uses("h", [_reading(Q(1)), fresh(2, "W_1"), fresh(3, "W_2")])
    assert isinstance(combined, cc.Reading)
    assert cc.value(combined.ms.e, {}) == 6 and combined.exact
    assert combined.cites[-2:] == ("fresh_weight_conditioning_sum", "centred_sum_noncancel")
    reused = cc._combine_uses("h", [_reading(Q(1)), fresh(2, "W_1"), fresh(3, "W_1")])
    assert isinstance(reused, cc.Unavailable) and "none dominating" in reused.reason


def test_independent_single_use_weights_sum_without_cancellation_and_reuse_does_not():
    """Real graph traversal establishes freshness; tying either backward weight invalidates the same sum."""
    from tensor_engine import Graph, SGD, UnitInit, derive_for

    def traverse(shared):
        graph = Graph()
        width = graph.dim("width", width=1)
        classes = graph.dim("classes")
        hidden = graph.linear(graph.input("token", width), width, "input")
        left = graph.linear(hidden, classes, "left", free_axes=("width",))
        right = graph.linear(hidden, classes, "right", shared="left" if shared else None,
                             free_axes=("width",))
        graph.loss(left, CROSS_ENTROPY)
        graph.loss(right, CROSS_ENTROPY)
        derivation = derive_for(graph, SGD)
        cfg = cc.Config(graph, derivation, parameterize(derivation, SGD, UnitInit()))
        forward = cc.forward_readings(cfg)
        backward = cc.backward_readings(cfg, forward)
        return cfg, forward, backward, hidden, left, right

    cfg, forward, backward, hidden, left, right = traverse(False)
    combined = backward[hidden.name]
    assert isinstance(combined, cc.Reading)
    contributions = [
        cc._backward(output.producer, 0, backward[output.name], forward, cfg)
        for output in (right, left)
    ]
    assert all(isinstance(part, cc.Reading) for part in contributions)
    expected = cc.add(contributions[0].ms.e, contributions[1].ms.e)
    assert combined.ms.e == expected
    assert combined.ms_hi is combined.ms
    assert combined.abs == contributions[0].abs
    assert combined.occurrences == ("right", "left")
    # the fresh part's independence is the stated gradient_independence reading; the conditioning is proved
    assert combined.cites[-2:] == ("fresh_weight_conditioning", "centred_sum_noncancel")
    assert "gradient_independence" in contributions[0].assumptions
    assert set(combined.assumptions) == set(contributions[0].assumptions) | set(contributions[1].assumptions)
    from tensor_engine.claims import CLAIMS
    assert all(name in CLAIMS for name in ("fresh_weight_conditioning", "centred_sum_noncancel"))

    _, _, reused_backward, reused_hidden, _, _ = traverse(True)
    reused = reused_backward[reused_hidden.name]
    assert isinstance(reused, cc.Unavailable)
    assert "none dominating" in reused.reason


def test_fresh_unequal_depth_branches_separate_lower_bound_from_supremum():
    """A fresh decaying branch improves the upper bound, not the uniform lower bound."""
    from tensor_engine import Graph, Mono, SGD, UnitInit, derive_for

    graph = Graph()
    width = graph.dim("width", width=1)
    classes = graph.dim("classes")
    hidden = graph.linear(graph.input("token", width), width, "input")
    left = graph.linear(hidden, classes, "left", free_axes=("width",))
    right = graph.linear(hidden, classes, "right", free_axes=("width",))
    left_stream = graph.stream(left, "left_stream", Mono())
    graph.loss(graph.residual(left_stream, right, "merged", scale=Mono.of(depth=Fraction(-1, 2))), CROSS_ENTROPY)
    derivation = derive_for(graph, SGD)
    # Pin one valid init reading below the derived envelope so the graph exercises unequal depth exponents.
    derivation.params["right"].sigma -= Mono.of(depth=Fraction(1, 2))
    cfg = cc.Config(graph, derivation, parameterize(derivation, SGD, UnitInit()))
    forward = cc.forward_readings(cfg)
    backward = cc.backward_readings(cfg, forward)
    combined = backward[hidden.name]
    left_part = cc._backward(left.producer, 0, backward[left.name], forward, cfg)
    right_part = cc._backward(right.producer, 0, backward[right.name], forward, cfg)

    assert isinstance(combined, cc.Reading)
    assert isinstance(left_part, cc.Reading) and isinstance(right_part, cc.Reading)
    assert combined.ms == left_part.ms
    assert combined.ms_hi == cc._q_add_upper(right_part.ms_hi, left_part.ms_hi)
    assert not combined.exact
    assert "centred_sum_noncancel" in combined.cites
    point = cc.point_of(cc.thetas(combined.ms_hi.e))
    lower_coefficient = cc.value(combined.ms.e, point)
    left_coefficient = cc.value(left_part.ms.e, point)
    right_coefficient = cc.value(right_part.ms.e, point)
    for depth in (2, 10):
        claimed = lower_coefficient * depth ** float(combined.ms.x.get("depth"))
        actual = (left_coefficient * depth ** float(left_part.ms.x.get("depth"))
                  + right_coefficient * depth ** float(right_part.ms.x.get("depth")))
        assert claimed == left_coefficient
        assert claimed < actual


def _backward_for(graph, optimizer):
    from tensor_engine import UnitInit, derive_for

    derivation = derive_for(graph, optimizer)
    cfg = cc.Config(graph, derivation, parameterize(derivation, optimizer, UnitInit()))
    forward = cc.forward_readings(cfg)
    return cc.backward_readings(cfg, forward)


def test_a_sequentially_tied_weight_is_not_fresh_noise():
    from tensor_engine import Graph, SGD

    graph = Graph()
    width = graph.dim("width", width=1)
    hidden = graph.linear(graph.input("token", width), width, "input")
    first = graph.linear(hidden, width, "shared")
    second = graph.linear(first, width, "shared_again", shared="shared")
    classes = graph.dim("classes")
    graph.loss(graph.linear(first, classes, "read", free_axes=("width",)), CROSS_ENTROPY)
    graph.loss(graph.linear(second, classes, "read_again", shared="read", free_axes=("width",)), CROSS_ENTROPY)
    reading = _backward_for(graph, SGD)
    assert isinstance(reading[first.name], cc.Unavailable)
    assert "none dominating" in reading[first.name].reason


def test_a_weight_used_on_two_branches_is_not_fresh_noise():
    from tensor_engine import Graph, SGD

    graph = Graph()
    width = graph.dim("width", width=1)
    hidden = graph.linear(graph.input("token", width), width, "input")
    left = graph.linear(hidden, width, "shared")
    right = graph.linear(hidden, width, "shared_again", shared="shared")
    classes = graph.dim("classes")
    graph.loss(graph.linear(left, classes, "read", free_axes=("width",)), CROSS_ENTROPY)
    graph.loss(graph.linear(right, classes, "read_again", shared="read", free_axes=("width",)), CROSS_ENTROPY)
    reading = _backward_for(graph, SGD)
    assert isinstance(reading[hidden.name], cc.Unavailable)
    assert "none dominating" in reading[hidden.name].reason


def test_one_backward_contribution_feeding_both_parts_is_not_fresh_noise():
    from tensor_engine import Graph, Mono, SGD

    graph = Graph()
    width = graph.dim("width", width=1)
    classes = graph.dim("classes")
    hidden = graph.linear(graph.input("token", width), width, "input")
    stream = graph.stream(hidden, "stream", Mono())
    doubled = graph.residual(stream, stream, "doubled", scale=Mono())
    graph.loss(graph.linear(doubled, classes, "output", free_axes=("width",)), CROSS_ENTROPY)
    reading = _backward_for(graph, SGD)
    assert isinstance(reading[stream.name], cc.Unavailable)
    assert "none dominating" in reading[stream.name].reason


def test_identity_use_is_not_mistaken_for_conditionally_centred_noise():
    """An unmarked identity residual path still needs dominance rather than the conditional-centering rule."""
    a = _reading(Q(2))
    b = _reading(Q(3))
    combined = cc._combine_uses("g", [a, b])
    assert isinstance(combined, cc.Unavailable)
    assert "none dominating" in combined.reason


def test_transformer_forward_jacobians_prevent_a_false_fresh_weight_certificate():
    """The transformer's forward Jacobians prevent a false fresh-weight certificate."""
    _, d, _, _ = _certified("DeepTransformerAdam")
    cfg = cc.Config(d.graph, d, parameterize(d, optimizers()["DeepTransformerAdam"]))
    fwd = cc.forward_readings(cfg)
    bwd = cc.backward_readings(cfg, fwd)
    a = bwd["res_attn"]
    assert isinstance(a, cc.Reading)
    assert a.depth_min > 1 and a.depth_sides
    assert isinstance(bwd["stream"], cc.Unavailable)               # the attention path: no reading


def test_w_o_adam_certificate_holds_where_the_subtraction_bound_is_negative():
    """At this corner k E|delta| E|x| - eps < 0 (the subtraction pairing bound fails), while s^2 / (s + eps) stays
    positive and the certified tree there lies above its claimed lower enclosure. E|delta| is read at its depth floor
    L0 = 2^14 (tighter intervals lowered it from 2^26, a smaller lower bound valid at more depths: the signal here moved
    from 2.361e-9 to 2.302e-9)."""
    _, d, tgts, cert = _certified("DeepTransformerAdam")
    cfg = cc.Config(d.graph, d, parameterize(d, optimizers()["DeepTransformerAdam"]))
    fwd = cc.forward_readings(cfg)
    bwd = cc.backward_readings(cfg, fwd)
    op = next(op for op in d.graph.ops if op.param is not None and op.param.name == "W_o")
    delta = bwd[op.output.name]
    x = fwd[op.inputs[0].name]
    assert isinstance(delta, cc.Reading) and isinstance(x, cc.Reading)

    corner = {name: float(cc.BOXES[cc.kind_of(name)][0]) for name in cert.names}
    corner.update({
        "blocks": 1024.0, "classes[vocab]": 2.0, "eps": 1e-8, "eps_norm": 1e-12,
        "gain[ln_attn]": 0.5, "gain[ln_f]": 0.5, "gain[ln_mlp]": 2.0, "keys": 65536.0,
        "size[d_model]": 65536.0, "std[W_down]": 2.0, "std[W_o]": 2.0, "std[W_up]": 2.0,
        "std[W_v]": 0.5, "std[embed]": 2.0, "std[unembed]": 0.5,
    })
    signal = cc.value(delta.abs.e, corner) * cc.value(x.abs.e, corner)
    assert signal == pytest.approx(2.3018844104546246e-9)
    assert signal - corner["eps"] == pytest.approx(-7.698115589545376e-9)
    assert signal ** 2 / (signal + corner["eps"]) == pytest.approx(4.3072e-10, rel=1e-4)
    t = next(t for t in tgts if t.target == "mu[W_o]")
    expr, (lo, _) = next((e, claimed) for label, e, claimed in cert.coefs if label == t.entries[0].label)
    assert cc.value(expr, corner) >= lo > 0


def test_adam_pairing_bracket_by_exponent_case():
    """P (s / (s + nz eps))^2, P = s^2 here: equal exponents keep the exact quotient (positive even where s < eps), an
    eps smaller only in depth is lifted to its supremum at depth ratio 1, a width-dominated eps drops out, a dominating
    eps leaves no coefficient (the step is not at s's scale), and so does an incomparable one, with its own reason."""
    from tensor_engine import Mono
    one, signal = cc.C(1), cc.Q(cc.lit(Fraction(1, 2)))
    width, depth = Mono.of(width=1), Mono.of(depth=-1)

    def pairing(eps):
        return cc._pairing(one, one, one, signal, one, one, eps, one)
    assert cc.value(pairing(cc.C(1)).e, {}) == pytest.approx(1 / 36)               # 1/4 / (1 + 2)^2
    assert cc.value(pairing(cc.Q(cc.lit(1), depth)).e, {}) == pytest.approx(1 / 36)
    assert cc.value(pairing(cc.Q(cc.lit(1), -width)).e, {}) == pytest.approx(1 / 4)
    dominating = pairing(cc.Q(cc.lit(1), width))
    assert isinstance(dominating, cc.Unavailable) and "dominates the gradient entries" in dominating.reason
    incomparable = pairing(cc.Q(cc.lit(1), width + depth))
    assert isinstance(incomparable, cc.Unavailable) and "incomparable exponents" in incomparable.reason


def test_eta_range_outside_the_default_box_is_rejected():
    """Factors are judged positive over the default boxes, so a declared base-lr range must lie inside them."""
    from dataclasses import replace
    with pytest.raises(ValueError, match="not within the default box"):
        certify(replace(SHIPPED["MlpAdam"], eta_range=(Fraction(1, 10 ** 5), Fraction(1))))


@pytest.mark.parametrize("head_dim", [1, 4, 16])
def test_scores_reach_a_nonzero_theta_one_scale(head_dim):
    """alpha[scores] binds through the requirement 'input of softmax must be O(1)': attained iff the scores really are
    Theta(1) with a nonzero coefficient. The certified lower bound (the qk-norms' lower bounds multiplied, `contract_init_forward`,
    0.81) is below the executed model's mean square of the scores at init (about 1: unit-norm rows, factor 1 / sqrt(d))."""
    from tensor_engine.torch_model import GraphModel, Shape
    _, d, tgts, cert = _certified("DeepTransformerAdam")
    t = next(t for t in tgts if t.target == "alpha[scores]")
    assert t.certified and t.step == 0 and "contract_init_forward" in t.cites and "qk_independence" in t.assumptions
    point = cc.point_of(cert.names)
    point["size[head_dim]"] = float(head_dim)
    predicted = cc.value(t.entries[0].expr, point)
    base = {"vocab": 10, "d_model": 64, "heads": 64 // head_dim, "head_dim": head_dim, "d_ff": 64}
    torch.manual_seed(0)
    model = GraphModel(d.graph, d, parameterize(d, optimizers()["DeepTransformerAdam"]),
                       Shape(base, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    with torch.no_grad():
        _, rec = model(torch.randint(0, 10, (8, 32)), record=True)
    measured = rec["scores"][0].pow(2).mean().item()
    assert 0.8 < predicted < 0.82 and predicted <= measured <= 1.15


def test_readout_shift_bounds_are_claims_not_stated_assumptions():
    expected = {
        "MlpSiluSgd": "smooth_readout_bracket_silu",
        "MlpGeluAdam": "shift_adam_expectation",
        "MlpTanhAdam": "shift_monotone_expectation",
        "MlpSigmoidMuon": "shift_monotone_expectation",
    }
    for name, claim in expected.items():
        targets = _certified(name)[2]
        target = next(t for t in targets if t.target == "sigma[W_out]")
        assert claim in target.cites
        assert not {"smooth_shift_taylor", "monotone_shift_taylor"} & set(target.assumptions)

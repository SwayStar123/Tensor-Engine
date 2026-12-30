"""Claims of area Coefficients (`tensor_engine/claims/coefficients.py`): the interval checker's soundness, the atom
enclosures, analyticity and the cross-entropy gradient (uniform probabilities, exchangeable logits).

The Lean proofs are checked by `tests/test_claims.py -k Coefficients`. Here: the Python mirror of the checker
(`coefficient_certificates.interval`, used by the emitter and its `verify`) behaves as the Lean definitions say (sound
on random expressions and points, rejects what Lean's `check` rejects), the atom enclosures (sqrt, Gaussian moments, the
normal CDF, arctan) hold numerically, the cross-entropy claim matches torch's gradient, and the readout certificates
(a readout's init constant through its input's shifted layer: the Gaussian-CDF / orthant-probability targets) are what
the formulas say and what the executed model does (validation on CPU, never an input to a certificate)."""
import itertools
import math
import random
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensor_engine.claims import AREAS, CLAIMS, FORMAL, act_lower, coefficients
from tensor_engine.claims import coefficient_certificates as cc
from tensor_engine.parameterization import parameterize
from tests import bands
from tests.test_coefficient_certificates import _certified
from tools.coefficient_certificates import certify, optimizers
from tools.coefficient_certificates import CERTIFIED, SHIPPED

Q = Fraction


def test_area_and_claims_registered():
    assert AREAS["Coefficients"] is coefficients
    for name in ("coefficient_certificate", "atom_sqrt_enclosure", "atom_pi_enclosure", "atom_cdf_enclosure",
                 "atom_arctan_enclosure", "coef_algebraic_analytic", "cross_entropy_uniform_gradient",
                 "cross_entropy_exchangeable_gradient",
                 "relu_shift_tail_lower", "gaussian_regression", "adam_step_lower", "adam_step_half",
                 "fixed_norm_output_lower", "smooth_shift_lower", "smooth_readout_bracket_silu",
                 "smooth_readout_bracket_gelu"):
        assert name in CLAIMS
    nonzero = tuple(f"Coefficients.{n}.nonzero" for n in CERTIFIED)
    assert coefficients.EXTRA_THEOREMS[-len(nonzero):] == nonzero


def test_every_certified_derivation_is_applied_in_lean():
    proofs = (FORMAL / "TensorEngine" / "Proofs" / "Coefficients.lean").read_text(encoding="utf-8")
    for name in CERTIFIED:
        assert f"import TensorEngine.Proofs.Coefficients.{name}\n" in proofs
        assert f"theorem Coefficients.{name}.nonzero" in proofs
        assert f"coefficient_certificate_identity_holds _ Coefficients.{name}.checks" in proofs


# ----- the Python mirror of Lean's checker -----------------------------------------------------------------------

def test_pi_enclosure():
    lo, hi = cc.PI_INTERVAL
    assert lo < math.pi < hi
    assert (lo, hi) == (Q(3141592, 10 ** 6), Q(3141593, 10 ** 6))      # Lean's `piInterval`


@pytest.mark.parametrize("arg", [(Q(0), Q(0)), (Q(1, 3), Q(5, 2)), (Q(2), Q(2)), (Q(-1), Q(4)), (Q(10 ** -9), Q(1))])
def test_sqrt_atom_enclosure(arg):
    out = (cc._sqrt_lo(arg[0]), cc._sqrt_hi(arg[1]))
    assert cc.atom_ok_sqrt(arg, out)
    for x in (arg[0], (arg[0] + arg[1]) / 2, arg[1]):
        if x >= 0:
            assert out[0] <= math.sqrt(x) <= out[1] + 1e-15
    # a claimed enclosure that misses sqrt somewhere on the argument's interval is rejected
    if arg[1] > 0:
        assert not cc.atom_ok_sqrt(arg, (out[0], out[1] / 2))
    if arg[0] > 0:
        assert not cc.atom_ok_sqrt(arg, (2 * out[1], 3 * out[1]))


@pytest.mark.parametrize("q", [Q(1), Q(7, 3), Q(-123456789, 1000), Q(1, 10 ** 6), Q(9999999, 10 ** 7), Q(10 ** 5)])
def test_round_out_keeps_six_significant_digits_and_encloses(q):
    for up in (False, True):
        r = cc._round_out(q, up)
        assert (r >= q) == up or r == q
        assert abs(r - q) <= abs(q) * Q(1, 10 ** (cc.SIGNIFICANT - 1))
    assert cc._decimal_exponent(Q(10) ** 5) == 5 and cc._decimal_exponent(Q(99999, 10 ** 6)) == -2


@pytest.mark.parametrize("exponent", [-5000, -1001, 1001, 5000])
def test_round_out_beyond_the_float_range(exponent):
    """|q| = 10^+-1000 and beyond overflows / underflows math.log10 on a Fraction; the exact exponent does not."""
    for q in (Q(10) ** exponent, Q(3, 2) * Q(10) ** exponent, -Q(7, 3) * Q(10) ** exponent):
        assert cc._decimal_exponent(q) == exponent
        lo, hi = cc._round_out(q, up=False), cc._round_out(q, up=True)
        assert lo <= q <= hi and hi - lo <= abs(q) * Q(1, 10 ** (cc.SIGNIFICANT - 1))


def test_inverse_of_an_interval_containing_zero_fails():
    box = {"a": (Q(-1), Q(1)), "b": (Q(1), Q(2))}
    assert cc.interval(("inv", ("theta", "a")), box) is None
    assert cc.interval(("inv", ("theta", "b")), box) == (Q(1, 2), Q(1))
    assert cc.interval(("theta", "missing"), box) is None


def _random_expr(rng: random.Random, names, depth: int):
    if depth == 0 or rng.random() < 0.25:
        return rng.choice([cc.lit(Q(rng.randint(-5, 5), rng.randint(1, 4))), cc.theta(rng.choice(names)), cc.PI])
    kind = rng.choice(["add", "mul", "neg", "inv", "sqrt", "cdf", "arctan"])
    a = _random_expr(rng, names, depth - 1)
    if kind in ("add", "mul"):
        return (kind, a, _random_expr(rng, names, depth - 1))
    if kind == "sqrt":
        return ("sqrt", ("mul", a, a), None)                 # a nonnegative argument
    if kind == "cdf":
        return ("cdf", cc.CDF_TERMS, ("mul", cc.lit(Q(1, 3)), a), None)
    if kind == "arctan":
        return ("arctan", a, None)
    return (kind, a)


def test_cdf_series_cache_equals_a_fresh_computation_and_is_keyed_on_q_and_n():
    q, n = Q(3, 7), 12
    fresh = sum((Q(-1, 2) ** k / math.factorial(k) * q ** (2 * k + 1) / (2 * k + 1) for k in range(n)), Q(0))
    assert act_lower.cdf_series(q, n) == act_lower.cdf_series(q, n) == fresh
    assert act_lower.cdf_series(Q(3, 7), n + 1) != fresh
    assert act_lower.cdf_series(Q(4, 7), n) != fresh
    assert act_lower.cdf_series(Q(3, 7), n) == act_lower.cdf_series(Q(6, 14), n)


def test_interval_arithmetic_encloses_the_value_on_random_expressions():
    """Soundness of the mirror (Lean proves it for `evalI`): at random points of the box, the float value lies in the
    interval (up to float rounding)."""
    rng = random.Random(0)
    box = {"x": (Q(1, 2), Q(2)), "y": (Q(-3), Q(-1, 3)), "z": (Q(0), Q(1))}
    checked = 0
    for _ in range(400):
        e = cc.annotate(_random_expr(rng, list(box), 4), box)
        a = cc.interval(e, box)
        if a is None:
            continue
        for _ in range(5):
            point = {n: float(lo + (hi - lo) * Q(rng.randint(0, 100), 100)) for n, (lo, hi) in box.items()}
            try:
                v = cc.value(e, point)
            except (ZeroDivisionError, ValueError):
                continue
            tol = 1e-9 * max(1.0, abs(v))
            assert float(a[0]) - tol <= v <= float(a[1]) + tol, (e, a, point, v)
            checked += 1
    assert checked > 500


def test_products_are_normalised():
    """Constants and their inverses / roots cancel inside products, so dependency does not loosen the interval."""
    d = cc.theta("size[d]")
    assert cc.mul(d, cc.inv(d)) == cc.lit(1)
    assert cc.mul(cc.sqrt(d), cc.sqrt(d)) == d
    assert cc.mul(d, cc.inv(cc.sqrt(d))) == cc.sqrt(d)
    box = {"size[d]": (Q(1), Q(2 ** 16))}
    assert cc.interval(cc.annotate(cc.mul(d, cc.inv(d), cc.lit(3)), box), box) == (Q(3), Q(3))


def test_constants_whose_box_contains_zero_never_cancel():
    """eps * eps^-1 is 0 at eps = 0 (Lean: 0^-1 = 0), not 1: kept apart."""
    eps = cc.theta("eps")
    assert cc.mul(eps, cc.inv(eps)) != cc.lit(1)
    assert cc.mul(cc.sqrt(eps), cc.sqrt(eps)) != eps
    assert cc.value(cc.mul(eps, cc.inv(eps)), {"eps": 0.5}) == 1.0
    assert cc.interval(cc.mul(eps, cc.inv(eps)), {"eps": cc.BOXES["eps"]}) is None     # inverse of [0, ..]


# ----- cross_entropy_uniform_gradient -----------------------------------------------------------------------------

@pytest.mark.parametrize("classes", [2, 3, 10, 257])
def test_cross_entropy_gradient_at_uniform_probabilities(classes):
    logits = torch.zeros(1, classes, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([classes // 2])
    F.cross_entropy(logits, y).backward()
    g = logits.grad[0]
    assert g.pow(2).sum().item() == pytest.approx((classes - 1) / classes)
    assert g.abs().sum().item() == pytest.approx(2 * (classes - 1) / classes)
    assert bool((g != 0).all())


# ----- cross_entropy_exchangeable_gradient ------------------------------------------------------------------------

@pytest.mark.parametrize("classes", [2, 3, 5])
def test_cross_entropy_gradient_under_exchangeable_logits(classes):
    """The uniform law over the permutations of one logit vector (any label) is exchangeable: torch's gradient there has
    mean l1 norm 2 (V - 1)/V exactly, mean squared norm strictly inside [(V - 1)/V, 2 (V - 1)/V] and mean l2 norm at
    least sqrt((V - 1)/V); the per-sample l1 norm varies, so only its mean is exact."""
    gen = torch.Generator().manual_seed(classes)
    base = 3 * torch.randn(classes, dtype=torch.float64, generator=gen)
    perms = torch.tensor(list(itertools.permutations(range(classes))))
    logits = base[perms].requires_grad_(True)
    y = torch.full((len(perms),), classes - 1)
    F.cross_entropy(logits, y, reduction="sum").backward()
    g = logits.grad
    v = classes
    assert g.abs().sum(1).mean().item() == pytest.approx(2 * (v - 1) / v, rel=1e-12)
    assert (v - 1) / v < g.pow(2).sum(1).mean().item() < 2 * (v - 1) / v
    assert g.norm(dim=1).mean().item() >= math.sqrt((v - 1) / v)
    l1 = g.abs().sum(1)
    assert l1.max() - l1.min() > l1.mean() / 10


# ----- the Phi and arctan atoms (mirrors of Lean's `atomOk (.cdf m)` / `atomOk .arctan`) ---------------------------

def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


@pytest.mark.parametrize("arg", [(Q(0), Q(0)), (Q(-4), Q(4)), (Q(1, 3), Q(5, 2)), (Q(-7, 2), Q(-1, 10)), (Q(2), Q(2))])
def test_cdf_atom_enclosure(arg):
    out = act_lower.cdf_bracket(*arg, m=cc.CDF_TERMS)
    assert act_lower.cdf_ok(cc.CDF_TERMS, *arg, *out)
    for x in (arg[0], (arg[0] + arg[1]) / 2, arg[1]):
        assert float(out[0]) - 1e-12 <= _phi(float(x)) <= float(out[1]) + 1e-12
    # tight for |q| <= 4 (the claim's ~1e-12 plus the 9-digit rounding), and a wrong enclosure is rejected
    if arg[0] == arg[1]:
        assert float(out[1] - out[0]) < 3e-9
    assert not act_lower.cdf_ok(cc.CDF_TERMS, *arg, out[0], out[1] - Q(1, 10))
    assert not act_lower.cdf_ok(cc.CDF_TERMS, *arg, out[0] + Q(1, 10), out[1])


def test_cdf_atom_far_in_the_tail_is_valid_but_loose():
    """At q = 14 the 60-term series is far from converged: the bracket is valid (Phi in [1/2, hi]) and loose, so the
    certificates never apply the atom there (the readout's argument is L / sqrt(v), tiny)."""
    out = act_lower.cdf_bracket(14, 14, m=cc.CDF_TERMS)
    assert out[0] >= Q(1, 2) and out[1] > 1


@pytest.mark.parametrize("arg", [(Q(0), Q(1, 100)), (Q(1, 2), Q(3)), (Q(5), Q(10 ** 6)), (Q(-3), Q(2)), (Q(-9), Q(-2)),
                                 (Q(0), Q(0))])
def test_arctan_atom_enclosure(arg):
    out = cc._arctan_enclosure(arg)
    assert cc.atom_ok_arctan(arg, out)
    for x in (arg[0], (arg[0] + arg[1]) / 2, arg[1]):
        assert float(out[0]) - 1e-15 <= math.atan(float(x)) <= float(out[1]) + 1e-15
    # the carried enclosure is checked: one that misses arctan on the interval, or leaves the elementary bounds, fails
    assert not cc.atom_ok_arctan(arg, (out[0], out[0] - 1)) and not cc.atom_ok_arctan(arg, (out[1] + 1, out[1] + 2))
    if arg[0] >= 0:
        assert out[0] <= arg[0] / (1 + arg[0] ** 2) + Q(1, 10 ** 5) and out[1] <= max(arg[1], Q(15708, 10 ** 4))
        assert not cc.atom_ok_arctan(arg, (arg[0] / (1 + arg[0] ** 2) * 2 + 1, out[1]))     # above the lower bound


def test_atoms_in_expressions_use_the_box_and_the_checked_enclosure():
    box = {"std[v]": (Q(1, 4), Q(4)), "std[t]": (Q(1, 10), Q(10))}
    expr = cc.annotate(cc.sub(cc.ONE_E, cc.cdf(cc.mul(cc.lit(Q(1, 20000)), cc.inv(cc.sqrt(cc.theta("std[v]")))))), box)
    lo, hi = cc.interval(expr, box)
    assert 0.49995 < float(lo) < float(hi) < 0.50001                 # P(s >= 5e-5 / sqrt(v)) ~ 1/2
    arc = cc.annotate(cc.arctan(cc.sqrt(cc.mul(cc.theta("std[v]"), cc.inv(cc.theta("std[t]"))))), box)
    a = cc.interval(arc, box)
    assert 0 < a[0] < math.atan(math.sqrt(0.25 / 10)) + 1e-9 and a[1] >= math.atan(math.sqrt(4 / 0.1)) - 1e-9
    broken = ("arctan", arc[1], (a[1] * 2, a[1] * 3))
    assert cc.interval(broken, box) is None                                  # an enclosure that misses fails the check
    broken = ("cdf", cc.CDF_TERMS, ("lit", Q(1)), (Q(0), Q(1, 2)))           # Phi(1) = 0.84 is not <= 1/2
    assert cc.interval(broken, box) is None
    # Lean rendering of both atoms
    index = {n: i for i, n in enumerate(box)}
    assert ".atom (.cdf 30)" in cc._lean_expr(expr, index) and ".atom .arctan" in cc._lean_expr(arc, index)
    assert abs(cc.value(expr, {"std[v]": 1.0, "std[t]": 1.0}) - (1 - _phi(5e-5))) < 1e-12
    assert abs(cc.value(arc, {"std[v]": 1.0, "std[t]": 4.0}) - math.atan(0.5)) < 1e-12


def test_lean_atoms_and_proofs_are_registered():
    proofs = (FORMAL / "TensorEngine" / "Proofs" / "Coefficients.lean").read_text(encoding="utf-8")
    atoms = (FORMAL / "TensorEngine" / "Proofs" / "Coefficients" / "Atoms.lean").read_text(encoding="utf-8")
    check = (FORMAL / "TensorEngine" / "Proofs" / "Coefficients" / "Check.lean").read_text(encoding="utf-8")
    for name in ("atom_cdf_enclosure", "atom_arctan_enclosure", "fixed_norm_output_lower", "smooth_shift_lower"):
        assert f"theorem {name}_identity_holds" in proofs
    assert "import TensorEngine.Proofs.Coefficients.FixedNorm" in proofs
    assert "import TensorEngine.Proofs.Coefficients.SmoothShift" in proofs
    assert "| cdf (m : Nat)" in check and "| arctan" in check and "ActLower.cdfOk m arg.lo arg.hi" in check
    assert "ActLower.cdfOk_sound" in atoms and "theorem arctan_lower" in atoms


# ----- the readout certificates: a readout's init constant through its input's shifted layer ----------------------

READOUT = {"MlpSgd": "sigma[W_out]", "MlpAdam": "sigma[W_out]", "MlpMuon": "sigma[W_out]",
           "MlpTanhAdam": "sigma[W_out]", "MlpSigmoidMuon": "sigma[W_out]", "DeepTransformerAdam": "sigma[unembed]",
           "DeepTransformerSgd": "sigma[unembed]", "MlpSiluSgd": "sigma[W_out]", "MlpGeluAdam": "sigma[W_out]"}

def _target(name, target):
    return next(t for t in _certified(name)[2] if t.target == target)


@pytest.mark.parametrize("name", list(READOUT))
def test_readout_targets_are_certified(name):
    t = _target(name, READOUT[name])
    assert t.certified and t.step == 1 and t.entries
    assert {"init_independence", "readout_mean_lower_bound", "one_sample_one_position"} <= set(t.assumptions)
    assert "gaussian_regression" in t.cites
    assert ("adam_step_lower" in t.cites) == (name in ("DeepTransformerAdam", "MlpGeluAdam"))
    assert ("adam_step_half" in t.cites) == (name in ("MlpAdam", "MlpMuon", "MlpTanhAdam", "MlpSigmoidMuon"))
    cert = _certified(name)[3]
    assert cc.verify(cert) == []
    assert all(lo > 0 for lo, hi in t.intervals)
    # the Lean file carries it
    text = (cc.CERT_DIR / f"{name}.lean").read_text(encoding="utf-8")
    assert t.entries[0].label.split(":")[0] in text


@pytest.mark.generated("coefficient certificates")
@pytest.mark.parametrize("name", CERTIFIED)
def test_lean_certificate_files_carry_the_readout_targets(name):
    """The generated Lean file of each derivation is the emitter's current output (readout targets included)."""
    description, _, tgts, cert = _certified(name)
    path = cc.CERT_DIR / f"{name}.lean"
    assert path.read_text(encoding="utf-8") == cc.render_lean_file(name, description, tgts, cert)


def test_readout_atoms_by_case():
    sgd, adam = _target("MlpSgd", "sigma[W_out]"), _target("MlpAdam", "sigma[W_out]")
    muon, unembed = _target("MlpMuon", "sigma[W_out]"), _target("DeepTransformerAdam", "sigma[unembed]")
    assert "('arctan'" in repr(sgd.entries[0].expr) and "('cdf'" not in repr(sgd.entries[0].expr)
    assert "atom_arctan_enclosure" in sgd.cites and "orthant_probability" in sgd.assumptions and sgd.exact
    for t in (adam, muon):
        assert "('cdf'" in repr(t.entries[0].expr) and "('arctan'" not in repr(t.entries[0].expr)
        assert {"normal_cdf_brackets", "relu_shift_tail_lower"} <= set(t.cites)
        assert "relu_shift_lower_bound" in t.assumptions and not t.exact
        assert len(t.entries) == 2                                  # the Adam side condition
    assert "('cdf'" not in repr(unembed.entries[0].expr) and "('arctan'" not in repr(unembed.entries[0].expr)
    assert "rms_norm_output" in unembed.cites and not unembed.exact
    # tanh / sigmoid: the Adam step through an increasing activation, first order with the Gaussian-moment atom of F'(s)^2
    for name, moment in (("MlpTanhAdam", "tanh_d"), ("MlpSigmoidMuon", "sigmoid_d")):
        t = _target(name, "sigma[W_out]")
        text = repr(t.entries[0].expr)
        assert f"('gauss', '{moment}'" in text and "('cdf'" not in text and "('arctan'" not in text
        assert {"shift_monotone_pointwise", "shift_monotone_expectation"} <= set(t.cites) and not t.exact
        assert "monotone_shift_taylor" not in t.assumptions
        assert "elementary_sup_bounds" not in t.assumptions and "activation_derivative_sups" in t.cites
    for name in ("MlpSgd", "MlpAdam", "MlpMuon"):
        text = (cc.CERT_DIR / f"{name}.lean").read_text(encoding="utf-8")
        assert (".atom .arctan" in text) == (name == "MlpSgd") and (".atom (.cdf 30)" in text) == (name != "MlpSgd")


def test_adam_readout_through_gelu_is_certified_for_a_small_base_lr():
    """GELU under Adam retains the Taylor certificate and its small-step side condition."""
    name = "MlpGeluAdam"
    t = _target(name, "sigma[W_out]")
    assert t.certified and t.step == 1 and not t.exact
    assert "init_independence" in t.assumptions and "smooth_shift_taylor" not in t.assumptions
    assert "shift_adam_expectation" in t.cites
    assert "elementary_sup_bounds" not in t.assumptions and "activation_derivative_sups" in t.cites
    assert len(t.entries) >= 2 and all(lo > 0 for lo, hi in t.intervals)
    assert "adam_step_lower" in t.cites and "smooth_shift_lower" in t.cites
    _, _, targets, certificate = _certified(name)
    eta_box = certificate.box["eta"]
    assert eta_box == (Q(1, 10 ** 4), Q(1, 4))
    for target in targets:
        for entry in target.entries:
            if entry.side and "eta" in {cc.kind_of(theta) for theta in cc.thetas(entry.expr)}:
                box = cc.box_of(cc.thetas(entry.expr))
                box.update({theta: eta_box for theta in box if cc.kind_of(theta) == "eta"})
                assert cc.interval(cc.annotate(entry.expr, box), box)[0] > 0


@pytest.mark.parametrize("name", ["MlpGeluAdam"])
def test_declared_eta_range_rejects_nonpositive_side_condition(name):
    from dataclasses import replace
    with pytest.raises(ValueError, match=r"sigma\[W_out\]: side condition .*not certified positive.*eta range"):
        certify(replace(SHIPPED[name], eta_range=(Q(1, 10 ** 4), Q(10))))


def test_default_eta_range_certifies_all_default_learning_rates():
    spec = SHIPPED["MlpSiluSgd"]
    _, _, targets, certificate = _certified(spec.name)
    assert spec.eta_range == (Q(1, 10 ** 4), Q(10))
    assert certificate.box["eta"] == spec.eta_range
    assert all(t.certified for t in targets)
    assert cc.verify(certificate) == []


def test_default_eta_range_certifies_every_gelu_adam_target():
    spec = SHIPPED["MlpGeluAdam"]
    _, _, targets, certificate = _certified(spec.name)
    assert spec.eta_range == (Q(1, 10 ** 4), Q(1, 4))
    assert certificate.box["eta"] == spec.eta_range
    assert all(t.certified for t in targets)
    assert cc.verify(certificate) == []


def test_silu_sgd_readout_consumes_the_proved_uniform_bracket(monkeypatch):
    """The SiLU readout reads its uniform lower bound from the claim rather than copying its constant."""
    _, _, targets, _ = _certified("MlpSiluSgd")
    readout = next(t for t in targets if t.target == "sigma[W_out]")
    assert "smooth_readout_bracket_silu" in readout.cites
    assert "smooth_readout_bracket_gelu" not in readout.cites
    assert "smooth_shift_taylor" not in readout.assumptions
    from dataclasses import replace
    from tensor_engine.activations import ACTIVATIONS
    monkeypatch.setitem(ACTIVATIONS, "silu", replace(ACTIVATIONS["silu"], readout_bracket=None))
    _, _, targets, certificate = certify(SHIPPED["MlpSiluSgd"])
    readout = next(t for t in targets if t.target == "sigma[W_out]")
    assert not readout.certified
    assert readout.reason == "readout W_out through silu: activation 'silu' lacks proved uniform readout bracket facts"
    assert all("change of h1" not in label for label, _, _ in certificate.coefs)


def test_readout_bracket_claim_identity_comes_from_activation_record():
    from tensor_engine.activations import ACTIVATIONS
    for name, activation in ACTIVATIONS.items():
        if activation.readout_bracket is None:
            continue
        claim = next(c for c in coefficients.SMOOTH_READOUT_BRACKET_CLAIMS if c.activation == name)
        assert claim.activation == name
        assert activation.readout_bracket.derivative in claim.lean_identity


def test_smooth_readout_bracket_uses_lower_nonexact_gaussian_moment(monkeypatch):
    original = cc.backward_readings

    def nonexact(*args, **kwargs):
        readings = original(*args, **kwargs)
        u = readings["h1"]
        readings["h1"] = cc.Reading(u.ms * cc.C(Q(1, 2)), u.ms_hi, u.abs, u.law, u.cites, u.assumptions,
                                     u.nz, u.abs_cites)
        return readings

    _, _, baseline, _ = certify(SHIPPED["MlpSiluSgd"])
    monkeypatch.setattr(cc, "backward_readings", nonexact)
    _, _, bounded, _ = certify(SHIPPED["MlpSiluSgd"])
    baseline_readout = next(t for t in baseline if t.target == "sigma[W_out]")
    bounded_readout = next(t for t in bounded if t.target == "sigma[W_out]")
    point = cc.point_of(cc.thetas(baseline_readout.entries[0].expr))
    assert cc.value(bounded_readout.entries[0].expr, point) == pytest.approx(
        cc.value(baseline_readout.entries[0].expr, point) / 4
    )


# --- the formulas the readout certificates compose (Gaussian regression, the orthant probability, the Adam bound) ---

def _gauss(shape, seed, scale=1.0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64) * scale


@pytest.mark.parametrize("v,tau", [(1.0, 1.0), (0.25, 2.0), (3.0, 0.5)])
def test_relu_shift_orthant_formula(v, tau):
    """E[w min(w, a) 1[a > 0]] = tau^2 (1/4 + arctan(sqrt(v) / tau) / (2 pi)) for independent a ~ N(0, v), w ~ N(0, tau^2):
    the SGD readout's coherent factor (c = 1, E u^2 = tau^2)."""
    a, w = _gauss(4_000_000, 1, v ** 0.5), _gauss(4_000_000, 2, tau)
    draws = w * torch.minimum(w, a) * (a > 0)
    want = tau ** 2 * (0.25 + math.atan(math.sqrt(v) / tau) / (2 * math.pi))
    assert draws.mean().item() == pytest.approx(want, rel=bands.mean_rel(draws.numpy(), want))


def test_adam_readout_bound_formula():
    """-E[u G] >= H(L) (k E|u| - eps) / k with H(L) >= L (1 - Phi(L / sqrt(v))), L <= k eta / 2, for G = -1[s > 0] min(m, s),
    m = k eta psi(k u), psi(g) = g / (|g| + eps) (the Adam step on the bias), checked at several (k eta, eps, v)."""
    n = 4_000_000
    u = _gauss(n, 4)
    for k_eta, eps, v in ((0.01, 1e-8, 1.0), (0.3, 1e-3, 0.5), (4.0, 0.2, 2.0)):
        s = _gauss(n, 3, v ** 0.5)
        g = u * (s > 0)
        m = k_eta * g / (g.abs() + eps)
        shifted = torch.relu(s - m * (s > 0))
        G = shifted - torch.relu(s)
        measured = -(u * G).mean().item()
        L = k_eta / 2
        bound = L * (1 - _phi(L / v ** 0.5)) * (math.sqrt(2 / math.pi) - eps)
        assert measured >= bound * 0.98 and measured > 0, (k_eta, eps, v, measured, bound)


@pytest.mark.parametrize("fn,s2", [("tanh", 0.8), ("sigmoid", 0.1)])
def test_adam_smooth_readout_bound_formula(fn, s2):
    """For an increasing F (tanh, sigmoid): -E[u G] >= L (k E|u| (E[F'(s)^2] / sup F' - L S2 / 2) - eps) / k, L <= k eta / 2,
    S2 >= sup |F''|, G = F(s + Delta) - F(s), Delta = -k eta psi(g), g = k F'(s) u (the Adam step on the bias; k = 1), at
    several (k eta, eps, v); the bound is loose at large k eta (it uses the box's lower end L)."""
    n = 4_000_000
    act = {"tanh": torch.tanh, "sigmoid": torch.sigmoid}[fn]

    def deriv(z):
        z = z.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(act(z).sum(), z)
        return g.detach()
    assert float((deriv(torch.linspace(-6, 6, 4001, dtype=torch.float64)).abs().max())) <= 1.0
    u = _gauss(n, 8)
    mean_abs_u = u.abs().mean().item()
    for k_eta, eps, v in ((0.01, 1e-8, 1.0), (0.3, 1e-3, 0.5), (4.0, 0.2, 2.0)):
        s = _gauss(n, 7, v ** 0.5)
        dF = deriv(s)
        g = u * dF
        delta = -k_eta * g / (g.abs() + eps)
        G = act(s + delta) - act(s)
        measured = -(u * G).mean().item()
        L = k_eta / 2
        sup1 = {"tanh": 1.0, "sigmoid": 0.25}[fn]
        bound = L * (mean_abs_u * ((dF ** 2).mean().item() / sup1 - L * s2 / 2) - eps)
        assert measured >= bound * 0.98 and measured > 0, (fn, k_eta, eps, v, measured, bound)


def test_adam_gain_bound_formula():
    """-E[u G] >= eta (k E|x| E|u| - eps) for G = -k eta x psi(k x u) (a norm gain's Adam step): u G = -eta g psi(g)."""
    n = 4_000_000
    x, u = _gauss(n, 5), _gauss(n, 6, 0.7)
    g = x * u
    product = x.abs().mean().item() * u.abs().mean().item()
    for eta, eps in ((0.1, 1e-8), (1.0, 0.3)):
        G = -eta * x * g / (g.abs() + eps)
        measured = -(u * G).mean().item()
        assert measured >= eta * (product - eps) * 0.995


# --- the certified coefficient against the executed model (SGD exact; Adam lower bounds) ------------------------------

def _readout_change(name, ratios, seeds, base, vocab_in, positions, loss_at_last):
    """(certificate's value at the typical point, mean over seeds of ms(W_out(0) (F(s + k ds) - F(s))) in the executed
    model after one engine-optimizer step, exact flag): ds the change of the source of the readout's input (the bias of
    a relu layer, the final norm's gain) under its own update, F the activations between."""
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_ops import ACTIVATIONS
    from tensor_engine.torch_optim import EngineOptimizer
    _, d, tgts, cert = _certified(name)
    optimizer = optimizers()[name]
    target = READOUT[name]
    t = next(t for t in tgts if t.target == target)
    point = cc.point_of(cert.names)
    point.update({"keys": 16.0, "size[head_dim]": 1.0})
    predicted = cc.value(t.entries[0].expr, point)
    readout = cc._op_of(d.graph, target[:-1].split("[")[1])
    src, chain = cc._readout_source(readout)
    rules = parameterize(d, optimizer)
    shape = Shape(base, ratios, {"stream": 2} if positions > 1 else {})
    total = 0.0
    for seed in range(seeds):
        torch.manual_seed(seed)
        tokens = torch.randint(0, vocab_in, (1, positions))
        model = GraphModel(d.graph, d, rules, shape)
        opt = EngineOptimizer(param_groups(model, 1e-2, 1e-12, optimizer=optimizer, base_betas=(0.9, 0.99)))
        (logits,), rec = model(tokens, record=True)
        y = torch.randint(0, logits.shape[-1], (1,))
        loss = F.cross_entropy(logits[:, -1] if loss_at_last else logits[0], y)
        before = {f"{p.name}__0": model.params[f"{p.name}__0"].detach().clone()
                  for p in (src.param, readout.param)}
        out_t = rec[src.output.name][-1].detach().clone()
        pre = out_t.reshape(-1, out_t.shape[-1])[-1]
        loss.backward()
        opt.step()
        p, k = src.param.name, model.multiplier(src.param.name)
        dparam = (model.params[f"{p}__0"] - before[f"{p}__0"]) * k
        # a norm gain's change times x_hat = output / (gain k); a bias' change itself
        change = dparam * pre / (before[f"{p}__0"] * k) if src.kind == "norm" else dparam
        new = pre + change
        for fn in chain:
            pre, new = ACTIVATIONS[fn](pre), ACTIVATIONS[fn](new)
        dh = new - pre
        w = before[f"{readout.param.name}__0"] * model.multiplier(readout.param.name)
        out = w @ dh if w.shape[1] == dh.numel() else w.T @ dh
        total += out.pow(2).mean().item() / seeds
    return predicted, total, t.exact


def test_sgd_readout_coefficient_is_exact_on_the_executed_mlp():
    """MlpSgd, base sizes 64 / 64 / 10 classes, base lr 1e-2, width ratio 8, 10 seeds: the orthant formula (arctan atom)
    equals the measured mean square of W_out(0) (relu(a + k db) - relu(a)) within sampling error (one input column sets
    the hidden scale, so single seeds fluctuate by ~15%; 24 seeds at ratios 2 / 8 / 32 agree to a few percent)."""
    predicted, measured, exact = _readout_change("MlpSgd", {"width": 8.0}, 10, {"in": 64, "hidden": 64, "out": 10}, 64,
                                                 1, False)
    assert exact and measured / predicted == pytest.approx(1.0, abs=0.25)


@pytest.mark.parametrize("name", ["MlpAdam", "MlpMuon", "MlpTanhAdam", "MlpSigmoidMuon"])
def test_adam_readout_coefficient_lower_bounds_the_executed_mlp(name):
    predicted, measured, exact = _readout_change(name, {"width": 8.0}, 3, {"in": 64, "hidden": 64, "out": 10}, 64, 1,
                                                 False)
    assert not exact and measured >= predicted * 0.95 and predicted > 0


@pytest.mark.parametrize("name", ["MlpSiluSgd", "MlpGeluAdam"])
def test_taylor_readout_coefficient_lower_bounds_the_executed_mlp(name):
    """silu under SGD, gelu under Adam (first order minus a Taylor remainder): the certificate's value at the typical point
    (base lr 1e-2, inside the certified box) lower-bounds the measured mean square of W_out(0) (F(s + k ds) - F(s)) in the
    executed MLP (width ratio 8): silu / SGD nearly tight (measured / predicted 1.0 +- 0.04 over 24 seeds, ratios 2 / 8 / 32),
    gelu / Adam loose (about 2.8: Adam's sign step is bounded by g psi(g) >= |g| - eps, the pairing bound)."""
    seeds = 24 if name == "MlpSiluSgd" else 3       # SGD's bound is nearly tight: one input column sets the hidden scale, 3 seeds scatter by 25%
    predicted, measured, exact = _readout_change(name, {"width": 8.0}, seeds, {"in": 64, "hidden": 64, "out": 10}, 64, 1,
                                                 False)
    assert not exact and predicted > 0 and measured >= predicted * 0.92


# --- the smooth-activation readout bounds (first order minus a Taylor remainder) against Monte Carlo ----------------------

SECOND_DERIVATIVES = {
    "tanh": lambda x: -2 * np.tanh(x) / np.cosh(x) ** 2,
    "sigmoid": lambda x: (1 - 2 / (1 + np.exp(-x))) / (np.exp(x / 2) + np.exp(-x / 2)) ** 2,
    "silu": lambda x: (lambda s: s * (1 - s) * (2 + x * (1 - 2 * s)))(1 / (1 + np.exp(-x))),
    "gelu": lambda x: np.exp(-x * x / 2) / np.sqrt(2 * np.pi) * (2 - x * x),
}
FIRST_DERIVATIVES = {
    "tanh": lambda x: 1 - np.tanh(x) ** 2, "sigmoid": lambda x: (lambda s: s * (1 - s))(1 / (1 + np.exp(-x))),
    "silu": lambda x: (lambda s: s * (1 + x * (1 - s)))(1 / (1 + np.exp(-x))),
    "gelu": lambda x: 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2))) + x * np.exp(-x * x / 2) / np.sqrt(2 * np.pi),
}
FUNCTIONS = {"tanh": np.tanh, "sigmoid": lambda x: 1 / (1 + np.exp(-x)), "silu": lambda x: x / (1 + np.exp(-x)),
             "gelu": lambda x: 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))}


@pytest.mark.parametrize("fn", list(FUNCTIONS))
def test_elementary_suprema_of_the_derivatives(fn):
    """`activation_derivative_sups` (proved in Lean, Proofs/Coefficients/ActSups.lean): the claim's constants are what the
    certificates use, and on a grid they bound sup |F'| and sup |F''| of every activation the readout derivations use from
    above (a numerical sanity check of the statement, not the proof) within a factor 1.6 of the true suprema (a looser
    constant would weaken the certificates' E|F'| >= E F'^2 / sup |F'| and the Taylor remainder)."""
    sups = coefficients.ACTIVATION_DERIVATIVE_SUPS
    assert cc.SUP_DERIVATIVE[fn] == sups.value(f"{fn}_sup1") and cc.TAYLOR_OR_SUP[fn] == sups.value(f"{fn}_sup2")
    assert cc.SUP_PROVED[fn] == "activation_derivative_sups"
    x = np.linspace(-40, 40, 400001)
    first, second = np.abs(FIRST_DERIVATIVES[fn](x)).max(), np.abs(SECOND_DERIVATIVES[fn](x)).max()
    assert first <= float(cc.SUP_DERIVATIVE[fn]) < 1.6 * first
    assert second <= float(cc.TAYLOR_OR_SUP[fn]) < 1.6 * second


@pytest.mark.parametrize("fn", ["tanh", "sigmoid", "silu", "gelu"])
def test_sgd_taylor_readout_bound_formula(fn):
    """SGD: -E[u G] >= c E[F'(s)^2] (E u^2 - S2 sqrt(2/pi) c (E u^2)^(3/2)) for G = F(s - c F'(s) u) - F(s), s ~ N(0, v) and
    u ~ N(0, tau^2) independent (rho = c tau); and the bound is below the exact value (Stein: -E[u G] = c tau^2 E[F'(s)
    F'(s - c F'(s) u)])."""
    v, tau = 1.3, 0.8
    n = 3_000_000
    s, u = _gauss(n, 11, v ** 0.5).numpy(), _gauss(n, 12, tau).numpy()
    d1 = FIRST_DERIVATIVES[fn](s)
    initial = FUNCTIONS[fn](s)
    moment = (d1 ** 2).mean()
    for rho in (0.05, 0.3, 1.0):
        c = rho / tau
        shifted = s - c * d1 * u
        taylor = -(u * (FUNCTIONS[fn](shifted) - initial))
        stein_draws = c * tau ** 2 * d1 * FIRST_DERIVATIVES[fn](shifted)
        measured, stein = taylor.mean(), stein_draws.mean()
        assert measured == pytest.approx(stein, abs=bands.mean(taylor - stein_draws)), rho
        bound = c * moment * (tau ** 2 - float(cc.TAYLOR_OR_SUP[fn]) * math.sqrt(2 / math.pi) * c * tau ** 3)
        assert bound <= measured * (1 + 0.01) + 2e-4, rho


@pytest.mark.parametrize("fn", ["silu", "gelu"])
def test_adam_taylor_readout_bound_formula(fn):
    """Adam: -E[u G] >= eta (k E|u| (E F'(s)^2 / sup |F'| - S2 k eta / 2) - eps) for G = F(s - k eta psi(g)) - F(s), g = k F'(s) u
    (k = 1), s ~ N(0, v), u ~ N(0, tau^2) independent."""
    v, tau, eps = 1.3, 0.8, 1e-8
    n = 3_000_000
    s, u = _gauss(n, 13, v ** 0.5).numpy(), _gauss(n, 14, tau).numpy()
    d1 = FIRST_DERIVATIVES[fn](s)
    g = d1 * u
    initial = FUNCTIONS[fn](s)
    mean_abs_u, moment = np.abs(u).mean(), (d1 ** 2).mean()
    for eta in (0.01, 0.1, 0.25):
        step = eta * g / (np.abs(g) + eps)
        measured = -(u * (FUNCTIONS[fn](s - step) - initial)).mean()
        bound = eta * (mean_abs_u * (moment / float(cc.SUP_DERIVATIVE[fn])
                                    - float(cc.TAYLOR_OR_SUP[fn]) * eta / 2) - eps)
        assert 0 < bound <= measured * (1 + 0.01), eta


def test_unembed_readout_coefficient_through_the_final_norm_gain():
    """DeepTransformerAdam: sigma[unembed] = ms(U(0) dg x_hat) (Adam's sign step on the final norm gain, 16 positions,
    loss at the last): a lower bound that is nearly tight (eps is negligible: the step is sign-like)."""
    base = {"vocab": 10, "d_model": 64, "heads": 64, "head_dim": 1, "d_ff": 64}
    predicted, measured, exact = _readout_change("DeepTransformerAdam", {"width": 4.0, "depth": 1.0}, 4, base, 10, 16,
                                                 True)
    assert not exact and 0.85 <= measured / predicted <= 1.6      # a lower bound, within sampling error (4 seeds)

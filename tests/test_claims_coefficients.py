"""Claims of area Coefficients (`tensor_engine/claims/coefficients.py`): the interval checker's soundness, the atom
enclosures, analyticity and the cross-entropy gradient at uniform probabilities.

The Lean proofs are checked by `tests/test_claims.py -k Coefficients`. Here: the Python mirror of the checker
(`coefficient_certificates.interval`, used by the emitter and its `verify`) behaves as the Lean definitions say (sound
on random expressions and points, rejects what Lean's `check` rejects), the atom enclosures hold numerically, and the
cross-entropy claim matches torch's gradient."""
import math
import random
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F

from tensor_engine.claims import AREAS, CLAIMS, FORMAL, coefficients
from tensor_engine.claims import coefficient_certificates as cc
from tools.coefficient_certificates import CERTIFIED

Q = Fraction


def test_area_and_claims_registered():
    assert AREAS["Coefficients"] is coefficients
    for name in ("coefficient_certificate", "atom_sqrt_enclosure", "atom_pi_enclosure", "coef_algebraic_analytic",
                 "cross_entropy_uniform_gradient"):
        assert name in CLAIMS
    assert coefficients.EXTRA_THEOREMS == tuple(f"Coefficients.{n}.nonzero" for n in CERTIFIED)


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


def test_inverse_of_an_interval_containing_zero_fails():
    box = {"a": (Q(-1), Q(1)), "b": (Q(1), Q(2))}
    assert cc.interval(("inv", ("theta", "a")), box) is None
    assert cc.interval(("inv", ("theta", "b")), box) == (Q(1, 2), Q(1))
    assert cc.interval(("theta", "missing"), box) is None


def _random_expr(rng: random.Random, names, depth: int):
    if depth == 0 or rng.random() < 0.25:
        return rng.choice([cc.lit(Q(rng.randint(-5, 5), rng.randint(1, 4))), cc.theta(rng.choice(names)), cc.PI])
    kind = rng.choice(["add", "mul", "neg", "inv", "sqrt"])
    a = _random_expr(rng, names, depth - 1)
    if kind in ("add", "mul"):
        return (kind, a, _random_expr(rng, names, depth - 1))
    if kind == "sqrt":
        return ("sqrt", ("mul", a, a), None)                 # a nonnegative argument
    return (kind, a)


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

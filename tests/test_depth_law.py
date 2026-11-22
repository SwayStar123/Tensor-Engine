"""The finite-depth law (`depth_law`): each coefficient's factor L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind), its ends
and its local exponent read against the exponent solutions the engine derives (never hand-written numbers)."""
import dataclasses
import decimal
import math
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Beta, Coherence, RunCoherence, depth_factors, derive_for
from tensor_engine import depth_law
from tensor_engine.assumptions import ASSERTED_DEPTH_COHERENCE
from tensor_engine.depth_law import DEPTH_FREE_MAKEUP, OP_FACTOR, RUN_DEPTH_COHERENCE, _solution
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.parameterization import MultiplierFree, UnitInit
from tensor_engine.primitives.depth_read import attnres_graph
from tests.test_attnres_residual_reading import _derived

L0, L = 4, 32
CASES = {"prenorm adam": (deep_transformer, ADAM), "prenorm sgd": (deep_transformer, SGD),
         "attnres adam": (attnres_graph, ADAM)}


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request):
    graph, optimizer = CASES[request.param]
    derivation = derive_for(graph(), optimizer)
    solved = {how: _solution(derivation, optimizer, MultiplierFree(), how)[1]
              for how in (Coherence.ALIGNED, Coherence.INDEPENDENT, Beta("1/4"), Beta("3/4"))}
    return derivation, optimizer, solved


def test_rho_zero_and_one_are_the_independent_and_coherent_solutions(case):
    derivation, optimizer, solved = case
    for rho, how in ((Fraction(0), Coherence.INDEPENDENT), (Fraction(1), Coherence.ALIGNED)):
        law = depth_factors(derivation, optimizer, L0, L, RunCoherence(rho, 0))
        assert {RUN_DEPTH_COHERENCE, DEPTH_FREE_MAKEUP} <= set(law.rests_on) and not law.undetermined
        for key, factor in law.factors.items():
            assert factor.ratio == pytest.approx((L / L0) ** float(solved[how][key]), rel=1e-12), key


@pytest.mark.parametrize("beta", ("1/4", "3/4"))
def test_an_intermediate_rho_is_locally_the_solution_at_its_sum_exponent(case, beta):
    """At the rho where S(L)^1/2 grows locally as L^(1 - beta/2), the factor's local exponent is the solution derived
    with the blocks' changes summed so (a beta the law itself never derives)."""
    derivation, optimizer, solved = case
    b = 1 - Fraction(beta) / 2              # S^1/2's local exponent 1/2 + (1/2) L rho / (1 + (L - 1) rho) = b
    rho = (2 * b - 1) / (L - (2 * b - 1) * (L - 1))
    law = depth_factors(derivation, optimizer, L0, L, RunCoherence(rho, 0))
    h = 1e-6
    for key, factor in law.factors.items():
        local = (math.log(factor.at(L * (1 + h), rho)) - math.log(factor.at(L * (1 - h), rho))) / (2 * math.log1p(h))
        assert local == pytest.approx(float(solved[Beta(beta)][key]), abs=1e-6), key
        assert factor.bounds[0] - 1e-12 <= factor.ratio <= factor.bounds[1] + 1e-12, key


def test_a_positive_rho_recovers_the_coherent_exponent_asymptotically(case):
    derivation, optimizer, solved = case
    rho, far = Fraction(1, 10), 10 ** 8
    for key, factor in depth_factors(derivation, optimizer, L0, L, RunCoherence(rho, 0)).factors.items():
        slope = math.log2(factor.at(2 * far, rho) / factor.at(far, rho))
        assert slope == pytest.approx(float(solved[Coherence.ALIGNED][key]), abs=1e-6), key


def test_a_drifting_rho_recovers_the_solution_at_its_asymptotic_sum(case):
    """rho_T(L) = rho_0 (L / L0)^-g: the sum grows as L^(1 - g/2) far out, the solution with the blocks' changes summed
    so (a coherence beta of g)."""
    derivation, optimizer, solved = case
    coherence, far = RunCoherence(Fraction(1, 2), Fraction(1, 4)), 10 ** 12
    for key, factor in depth_factors(derivation, optimizer, L0, L, coherence).factors.items():
        slope = math.log2(factor.at(2 * far, coherence.at(2 * far, L0)) / factor.at(far, coherence.at(far, L0)))
        assert slope == pytest.approx(float(solved[Beta("1/4")][key]), abs=1e-3), key
        assert factor.bounds[0] - 1e-12 <= factor.ratio <= factor.bounds[1] + 1e-12, key


@pytest.mark.parametrize("drift", (Fraction(1), Fraction(3, 2)))
def test_a_drift_past_one_leaves_the_independent_sum(case, drift):
    """g >= 1: the sum grows as L^max(1/2, 1 - g/2) = L^1/2 far out, the independent solution."""
    derivation, optimizer, solved = case
    coherence, far = RunCoherence(Fraction(1, 2), drift), 10 ** 12
    for key, factor in depth_factors(derivation, optimizer, L0, L, coherence).factors.items():
        slope = math.log2(factor.at(2 * far, coherence.at(2 * far, L0)) / factor.at(far, coherence.at(far, L0)))
        assert slope == pytest.approx(float(solved[Coherence.INDEPENDENT][key]), abs=1e-3), key


def test_without_an_assertion_the_factor_is_undetermined_between_its_limits(case):
    """The ends' bounds, resting on the makeup premise; the ends' own coherence is the law's, not a user assertion."""
    derivation, optimizer, solved = case
    law = depth_factors(derivation, optimizer, L0, L)
    assert RUN_DEPTH_COHERENCE not in law.rests_on and DEPTH_FREE_MAKEUP in law.rests_on
    assert ASSERTED_DEPTH_COHERENCE not in law.rests_on
    for key, factor in law.factors.items():
        ends = sorted((L / L0) ** float(solved[how][key]) for how in (Coherence.INDEPENDENT, Coherence.ALIGNED))
        assert factor.ratio is None and factor.bounds == pytest.approx(tuple(ends), rel=1e-12), key


@pytest.mark.parametrize("rho", (None, Fraction(0), Fraction(1, 7), Fraction(1)))
def test_zero_query_attnres_and_prenorm_get_the_same_factors(rho):
    """One function at init: every coefficient they share gets the same factor at every rho."""
    coherence = None if rho is None else RunCoherence(rho, 0)
    laws = {a: depth_factors(_derived(a), ADAM, L0, L, coherence).factors for a in (True, False)}
    shared = laws[False].keys() & laws[True].keys()
    assert {k for k, f in laws[False].items() if f.independent or f.coherent} <= shared
    assert {k: laws[True][k] for k in shared} == {k: laws[False][k] for k in shared}


def test_a_split_not_affine_in_the_sum_is_refused(case, monkeypatch):
    derivation, optimizer, _ = case
    real = depth_law._solution

    def kinked(d, opt, gauge, how):
        found, exponents = real(d, opt, gauge, how)
        return found, {k: e + (1 if how == Beta("1/2") else 0) for k, e in exponents.items()}
    monkeypatch.setattr(depth_law, "_solution", kinked)
    with pytest.raises(DerivationError, match="not affine"):
        depth_factors(derivation, optimizer, L0, L)


def test_a_kink_the_midpoint_cannot_see_is_refused(case, monkeypatch):
    """Exponents kinked alike at beta = 1/4 and 3/4 keep their midpoint: the affinity is checked at all three."""
    derivation, optimizer, _ = case
    real = depth_law._solution

    def kinked(d, opt, gauge, how):
        found, exponents = real(d, opt, gauge, how)
        return found, {k: e + (1 if how in (Beta("1/4"), Beta("3/4")) else 0) for k, e in exponents.items()}
    monkeypatch.setattr(depth_law, "_solution", kinked)
    with pytest.raises(DerivationError, match="not affine"):
        depth_factors(derivation, optimizer, L0, L)


def test_absent_coefficients_have_no_factor_and_a_partly_absent_one_is_refused(monkeypatch):
    """A coefficient that does not exist (the zero-init queries' init) gets no factor, never L^0; one absent at some
    ends only is refused."""
    derivation, optimizer = derive_for(attnres_graph(), ADAM), ADAM
    rules = depth_law.parameterize(derivation, optimizer, MultiplierFree())
    absent = {(name, f) for name, rule in rules.items() for f in depth_law.PRODUCT_COEFFICIENTS
              if getattr(rule, f) is None}
    law = depth_factors(derivation, optimizer, L0, L)
    assert absent and not absent & law.factors.keys()
    real = depth_law._solution
    key = min(law.factors)

    def dropped(d, opt, gauge, how):
        found, exponents = real(d, opt, gauge, how)
        return found, {k: e for k, e in exponents.items() if how != Coherence.INDEPENDENT or k != key}
    monkeypatch.setattr(depth_law, "_solution", dropped)
    with pytest.raises(DerivationError, match="some ends"):
        depth_factors(derivation, optimizer, L0, L)


def test_the_multiplier_carries_the_depth_factor_under_unit_init():
    """Under `UnitInit` sigma's depth factor moves to the multiplier: the law reports it there, keyed apart from the
    derived op multipliers."""
    derivation = derive_for(deep_transformer(branch_scale=Mono()), ADAM)       # no multiplier: the init carries L
    free, unit = (depth_factors(derivation, ADAM, L0, L, gauge=g).factors for g in (MultiplierFree(), UnitInit()))
    moved = {name for (name, f), factor in free.items() if f == "init_std" and factor.coherent}
    assert moved and all(unit[name, "multiplier"].coherent == free[name, "init_std"].coherent for name in moved)
    assert all(f != OP_FACTOR or name in derivation.factors for name, f in unit)


def test_the_ends_issues_are_carried_labelled(case, monkeypatch):
    derivation, optimizer, _ = case
    real = depth_law._solution

    def flagged(d, opt, gauge, how):
        found, exponents = real(d, opt, gauge, how)
        extra = ["an issue of the independent end"] if how == Coherence.INDEPENDENT else []
        return dataclasses.replace(found, issues=found.issues + extra), exponents
    monkeypatch.setattr(depth_law, "_solution", flagged)
    law = depth_factors(derivation, optimizer, L0, L)
    assert law.issues == (f"at depth coherence {Coherence.INDEPENDENT}: an issue of the independent end",)


@pytest.mark.parametrize("rho", (Fraction(-1, 2), Fraction(3, 2), 0.1, True))
def test_rho_is_an_exact_rational_in_the_unit_interval(rho):
    with pytest.raises(ValueError):
        RunCoherence(rho, 0)


def test_extreme_drifts_neither_overflow_nor_underflow():
    """rho_T is evaluated in 60-digit logs: rho_0 = 0 stays 0 at any drift, a drift past float range is exact at the
    base depth and 0 below it, and a tiny rho_0 raised by a steep drift is exact."""
    assert RunCoherence(Fraction(0), Fraction(-2048)).at(8, 4) == 0
    huge = RunCoherence(Fraction(1, 2), Fraction(-(10 ** 400)))
    assert (huge.at(4, 4), huge.at(2, 4)) == (0.5, 0.0)
    tiny = RunCoherence(Fraction(1, 2 ** 2000), Fraction(-1000))
    assert tiny.at(8, 4) == pytest.approx(2.0 ** -1000, rel=1e-12, abs=0)
    for coherence, depth in ((RunCoherence(Fraction(1, 2), Fraction(-2048)), 8), (huge, 8)):
        with pytest.raises(ValueError, match="> 1"):
            coherence.at(depth, 4)


def test_rho_t_equal_to_one_is_decided_exactly():
    """At the boundary the sign is exact: rho_0 = 1/1000, g = -3 reaches exactly 1 at L / L0 = 10; a drift 1e-55
    steeper is past 1 and refused, one 1e-55 shallower is below 1 (1.0 in float)."""
    assert RunCoherence(Fraction(1, 1000), Fraction(-3)).at(40, 4) == 1
    with pytest.raises(ValueError, match="> 1"):
        RunCoherence(Fraction(1, 1000), -3 - Fraction(1, 10 ** 55)).at(40, 4)
    assert RunCoherence(Fraction(1, 1000), -3 + Fraction(1, 10 ** 55)).at(40, 4) == 1
    with pytest.raises(ValueError, match="> 1"):
        RunCoherence(Fraction(1, 1000), Fraction(-3)).at(41, 4)


def test_the_callers_decimal_context_is_not_read():
    """rho_T's logs run in their own context: a caller's low precision and trapped signals change nothing."""
    expected = [RunCoherence(Fraction(1, 2), g).at(8, 4) for g in (Fraction(0), Fraction(1, 2), Fraction(10 ** 400))]
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        for signal in (decimal.Inexact, decimal.Rounded, decimal.Underflow, decimal.Subnormal, decimal.Clamped):
            ctx.traps[signal] = True
        assert [RunCoherence(Fraction(1, 2), g).at(8, 4)
                for g in (Fraction(0), Fraction(1, 2), Fraction(10 ** 400))] == expected == [0.5, 0.5 * 2 ** -0.5, 0.0]


def test_the_drift_is_an_exact_rational_of_either_sign():
    assert RunCoherence(Fraction(1, 2), Fraction(-1, 4)).drift == Fraction(-1, 4)
    with pytest.raises(ValueError):
        RunCoherence(Fraction(1, 2), 0.5)


def test_a_negative_drift_is_the_formula_while_rho_stays_at_most_one(case):
    """Rising rho (g < 0) is admitted: the factor is the law's formula at rho_0 (L / L0)^-g, and a steep one leaves the
    ends' bounds; a g that takes rho past 1 at the target is refused."""
    derivation, optimizer, _ = case
    rho, drift = Fraction(1, 10), Fraction(-1, 10)
    target = float(rho) * (L / L0) ** 0.1
    for key, factor in depth_factors(derivation, optimizer, L0, L, RunCoherence(rho, drift)).factors.items():
        formula = ((L / L0) ** float(factor.independent) * ((1 + (L - 1) * target) / (1 + (L0 - 1) * float(rho)))
                   ** float(factor.coherent - factor.independent))
        assert factor.ratio == pytest.approx(formula, rel=1e-12), key
    steep = depth_factors(derivation, optimizer, L0, L, RunCoherence(rho, Fraction(-1))).factors.values()
    assert any(not f.bounds[0] <= f.ratio <= f.bounds[1] for f in steep if f.independent != f.coherent)
    with pytest.raises(ValueError, match="> 1"):
        depth_factors(derivation, optimizer, L0, L, RunCoherence(Fraction(1, 2), Fraction(-1, 2)))

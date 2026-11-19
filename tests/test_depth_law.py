"""The finite-depth law (`depth_law`): each coefficient's factor L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind), its ends
and its local exponent read against the exponent solutions the engine derives (never hand-written numbers)."""
import math
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Beta, Coherence, RunCoherence, depth_factors, derive_for
from tensor_engine import depth_law
from tensor_engine.depth_law import DEPTH_FREE_MAKEUP, RUN_DEPTH_COHERENCE, _solution
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.parameterization import MultiplierFree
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


def test_without_an_assertion_the_factor_is_undetermined_between_its_limits(case):
    derivation, optimizer, solved = case
    law = depth_factors(derivation, optimizer, L0, L)
    assert RUN_DEPTH_COHERENCE not in law.rests_on and DEPTH_FREE_MAKEUP in law.rests_on
    for key, factor in law.factors.items():
        ends = sorted((L / L0) ** float(solved[how][key]) for how in (Coherence.INDEPENDENT, Coherence.ALIGNED))
        assert factor.ratio is None and factor.bounds == pytest.approx(tuple(ends), rel=1e-12), key


@pytest.mark.parametrize("rho", (None, Fraction(0), Fraction(1, 7), Fraction(1)))
def test_zero_query_attnres_and_prenorm_get_the_same_factors(rho):
    """One function at init (research/depth_coherence identity control): every coefficient they share gets the same
    factor at every rho."""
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


@pytest.mark.parametrize("rho", (Fraction(-1, 2), Fraction(3, 2), 0.1, True))
def test_rho_is_an_exact_rational_in_the_unit_interval(rho):
    with pytest.raises(ValueError):
        RunCoherence(rho, 0)

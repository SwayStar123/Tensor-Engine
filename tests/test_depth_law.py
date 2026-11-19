"""The finite-depth law (`depth_law`): each coefficient's factor L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind), its ends
and its local exponent read against the exponent solutions the engine derives (never hand-written numbers)."""
import math
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Assumptions, Beta, Coherence, RunCoherence, depth_factors
from tensor_engine.depth_law import RUN_DEPTH_COHERENCE, _exponents
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.primitives.depth_read import attnres_graph
from tests.test_attnres_residual_reading import _derived

L0, L = 4, 32
GRAPHS = {"prenorm": deep_transformer, "attnres": attnres_graph}


@pytest.fixture(scope="module", params=sorted(GRAPHS))
def case(request):
    graph = GRAPHS[request.param]
    return graph, {how: _exponents(graph(), ADAM, Assumptions(depth_coherence=how))
                   for how in (Coherence.ALIGNED, Coherence.INDEPENDENT, Beta("1/2"))}


def test_rho_zero_and_one_are_the_independent_and_coherent_solutions(case):
    graph, solved = case
    for rho, how in ((Fraction(0), Coherence.INDEPENDENT), (Fraction(1), Coherence.ALIGNED)):
        law = depth_factors(graph(), ADAM, L0, L, RunCoherence(rho))
        assert law.rests_on == (RUN_DEPTH_COHERENCE,)
        for key, factor in law.factors.items():
            assert factor.ratio == pytest.approx((L / L0) ** float(solved[how][key]), rel=1e-12), key


def test_an_intermediate_rho_recovers_the_coherent_exponent_asymptotically(case):
    graph, solved = case
    law = depth_factors(graph(), ADAM, L0, L, RunCoherence(Fraction(1, 10)))
    far = 10 ** 8
    for key, factor in law.factors.items():
        slope = math.log2(factor.at(2 * far, Fraction(1, 10)) / factor.at(far, Fraction(1, 10)))
        assert slope == pytest.approx(float(solved[Coherence.ALIGNED][key]), abs=1e-6), key
        assert factor.bounds[0] - 1e-12 <= factor.ratio <= factor.bounds[1] + 1e-12, key


def test_the_local_exponent_is_the_derivation_at_that_depths_sum_exponent(case):
    """At rho = 1 / (L + 1) the sum S(L)^1/2 grows locally as L^3/4: the factor's local exponent there is the solution
    derived with the blocks' changes summed as L^3/4 (a coherence beta of 1/2)."""
    graph, solved = case
    rho, h = Fraction(1, L + 1), 1e-6
    for key, factor in depth_factors(graph(), ADAM, L0, L).factors.items():
        local = (math.log(factor.at(L * (1 + h), rho)) - math.log(factor.at(L * (1 - h), rho))) / (2 * math.log1p(h))
        assert local == pytest.approx(float(solved[Beta("1/2")][key]), abs=1e-6), key


def test_without_an_assertion_the_factor_is_undetermined_between_its_limits(case):
    graph, solved = case
    law = depth_factors(graph(), ADAM, L0, L)
    assert law.rests_on == ()
    for key, factor in law.factors.items():
        ends = sorted((L / L0) ** float(solved[how][key]) for how in (Coherence.INDEPENDENT, Coherence.ALIGNED))
        assert factor.ratio is None and factor.bounds == pytest.approx(tuple(ends), rel=1e-12), key


@pytest.mark.parametrize("rho", (None, Fraction(0), Fraction(1, 7), Fraction(1)))
def test_zero_query_attnres_and_prenorm_get_the_same_factors(rho):
    """The two networks are one function at init (research/depth_coherence identity control): every parameter they
    share gets the same depth factor."""
    laws = {}
    for attnres in (True, False):
        graph = _derived(attnres).graph
        laws[attnres] = depth_factors(graph, ADAM, L0, L, None if rho is None else RunCoherence(rho)).factors
    shared = laws[False].keys() & laws[True].keys()
    assert {k for k, f in laws[False].items() if f.independent or f.coherent} <= shared
    assert {k: laws[True][k] for k in shared} == {k: laws[False][k] for k in shared}


@pytest.mark.parametrize("rho", (Fraction(-1, 2), Fraction(3, 2), 0.1, True))
def test_rho_is_an_exact_rational_in_the_unit_interval(rho):
    with pytest.raises(ValueError):
        RunCoherence(rho)

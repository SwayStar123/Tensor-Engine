"""The finite-depth law (`depth_law`): each coefficient's factor L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind), its ends
and its local exponent read against the exponent solutions the engine derives (never hand-written numbers)."""
import dataclasses
import decimal
import math
import time
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Beta, Coherence, RunCoherence, depth_factors, derive_for
from tensor_engine import depth_law
from tensor_engine.assumptions import ASSERTED_DEPTH_COHERENCE
from tensor_engine.depth_law import (CONSTANT_MAKEUP_RATIO, DENOMINATOR_FLOOR, INTERMEDIATE_READ, OP_FACTOR, REDUCTION_SCOPE,
                                     RUN_DEPTH_COHERENCE, SCALE_DEPENDENT_STEP, SHALLOW_BASE_BIAS,
                                     UNNORMED_STREAM_READ, _solution)
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.graph import DENSE, Graph
from tensor_engine.model_zoo import models as depth_law_models
from tensor_engine.model_zoo.models import deep_transformer, readout_into_stack
from tensor_engine.objectives import CROSS_ENTROPY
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
        assert {RUN_DEPTH_COHERENCE, CONSTANT_MAKEUP_RATIO} <= set(law.rests_on) and not law.undetermined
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
    assert RUN_DEPTH_COHERENCE not in law.rests_on and CONSTANT_MAKEUP_RATIO in law.rests_on
    assert ASSERTED_DEPTH_COHERENCE not in law.rests_on
    for key, factor in law.factors.items():
        ends = sorted((L / L0) ** float(solved[how][key]) for how in (Coherence.INDEPENDENT, Coherence.ALIGNED))
        assert factor.ratio is None and factor.bounds == pytest.approx(tuple(ends), rel=1e-12), key


@pytest.mark.parametrize("rho", (None, Fraction(0), Fraction(1, 7), Fraction(1)))
def test_zero_query_attnres_and_prenorm_get_the_same_factors(rho):
    """One function at init: every coefficient they share gets the same factor at every rho (its premises differ:
    `DepthRead` declares no rescaling, so AttnRes states the gauge)."""
    coherence = None if rho is None else RunCoherence(rho, 0)
    laws = {a: {k: dataclasses.replace(f, rests_on=())
                for k, f in depth_factors(_derived(a), ADAM, L0, L, coherence).factors.items()} for a in (True, False)}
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
    """rho_0 = 0 stays 0 at any drift; a drift past float range is exact at the base depth, 0 below it, refused above
    it; a tiny rho_0 raised by a steep drift is exact."""
    assert RunCoherence(Fraction(0), Fraction(-2048)).at(8, 4) == 0
    huge = RunCoherence(Fraction(1, 2), Fraction(-(10 ** 400)))
    assert (huge.at(4, 4), huge.at(2, 4)) == (0.5, 0.0)
    with pytest.raises(ValueError, match="> 1"):
        huge.at(8, 4)
    tiny = RunCoherence(Fraction(1, 2 ** 2000), Fraction(-1000))
    assert tiny.at(8, 4) == pytest.approx(2.0 ** -1000, rel=1e-12, abs=0)


HUGE = 4 * 10 ** 6
NEAR = 10 ** 59


@pytest.mark.parametrize("rho, drift, depth, base", [
    (Fraction(1, 1000), Fraction(-3), 40, 4),
    ((Fraction(4.000844421851525) / 4) ** -2, Fraction(-2), 4.000844421851525, 4),     # a float depth's ratio near 1
    (Fraction(1, 4), Fraction(1, 2), 1, 16)])                                          # a fractional g below L0
def test_rho_t_equal_to_one_is_decided_exactly(rho, drift, depth, base):
    """rho_T = 1 exactly is admitted; a drift steeper by 1e-55 is refused, one shallower admitted."""
    assert RunCoherence(rho, drift).at(depth, base) == 1
    delta = Fraction(1, 10 ** 55) if drift > 0 else -Fraction(1, 10 ** 55)
    with pytest.raises(ValueError, match="> 1"):
        RunCoherence(rho, drift + delta).at(depth, base)
    assert RunCoherence(rho, drift - delta).at(depth, base) <= 1


def test_values_near_one_keep_their_digits():
    """Review cases: 1e-60 inside the endpoint is admitted; a ratio 1 + 1e-59 under g = 1e53 keeps its value
    (0.5 e^-1e-6, not the 0.5 a rounded log of each depth gives); 0.99 times a 4e6-bit endpoint is 0.99."""
    assert RunCoherence(Fraction(1, 1000), -3 + Fraction(1, 10 ** 60)).at(40, 4) == 1.0
    assert RunCoherence(Fraction(1, 2), Fraction(10 ** 53)).at(NEAR + 1, NEAR) == pytest.approx(
        0.5 * math.exp(-1e-6), rel=1e-14, abs=0)
    assert RunCoherence(Fraction(99, 100 << HUGE), Fraction(-HUGE)).at(8, 4) == pytest.approx(0.99, rel=1e-14, abs=0)


def test_a_huge_exact_endpoint_is_admitted_and_its_neighbours_decided():
    """rho_0 = 2^-4e6, g = -4e6, L / L0 = 2 is rho_T = 1 with a root of order 1: decided exactly, within seconds; a
    drift 1e-55 away either side is decided."""
    start = time.perf_counter()
    assert RunCoherence(Fraction(1, 1 << HUGE), Fraction(-HUGE)).at(8, 4) == 1
    assert time.perf_counter() - start < 10
    with pytest.raises(ValueError, match="> 1"):
        RunCoherence(Fraction(1, 1 << HUGE), -HUGE - Fraction(1, 10 ** 55)).at(8, 4)
    assert RunCoherence(Fraction(1, 1 << HUGE), -HUGE + Fraction(1, 10 ** 55)).at(8, 4) == 1.0


def test_an_exact_endpoint_is_decided_from_its_cheaper_side():
    """Review 6: rho_0 = 1/3, g = -1/2001, L / L0 = 3^2001 is rho_T = 1 exactly; the root is taken from rho_0's side
    (order 1), so it is admitted at once, not refused."""
    start = time.perf_counter()
    assert RunCoherence(Fraction(1, 3), Fraction(-1, 2001)).at(3 ** 2001, 1) == 1
    assert time.perf_counter() - start < 1


def test_an_exact_endpoint_behind_two_costly_roots_is_decided_exactly():
    """Outside the domain (a depth of 3^2003): rho_0 = 3^-2001, g = -2001/2003, L / L0 = 3^2003 is rho_T = 1 exactly,
    both roots past ROOT_BUDGET; the tie is decided over a coprime base (`certified.product_is_one`), no root taken."""
    assert RunCoherence(Fraction(1, 3 ** 2001), Fraction(-2001, 2003)).at(3 ** 2003, 1) == 1


@pytest.mark.parametrize("bits", (1100, 10 ** 5))
def test_the_transfer_keeps_huge_depths_relative(bits):
    """Review 5: L0 = 2^bits, L = 2 L0, rho_0 = 1/L0, g = -1: rho_T = 2 / L0 underflows a float but (L - 1) rho_T is
    about 4; a coefficient with exponents (-1/2, -1) transfers by 2^-1/2 ((1 + 4) / (1 + 1))^-1/2 = 5^-1/2, to a few
    roundings at any bits ((L - 1) rho_T one certified log, no cancellation growing with ln L)."""
    derivation = derive_for(deep_transformer(), ADAM)
    base = 2 ** bits
    law = depth_factors(derivation, ADAM, base, 2 * base, RunCoherence(Fraction(1, base), Fraction(-1)))
    exact = ((1 + (2 * base - 1) * Fraction(2, base)) / (1 + (base - 1) * Fraction(1, base)))
    branch = [f for f in law.factors.values() if (f.independent, f.coherent) == (Fraction(-1, 2), -1)]
    assert branch and all(f.ratio == pytest.approx(float(2 * exact) ** -0.5, rel=1e-15, abs=0) for f in branch)


def test_a_large_ratio_under_a_moderate_root_order_is_fast():
    """The review-4 hang: L / L0 = (2^3003000 + 1) / 3 under g = -1/1001: rho_0's side (root order 1) rejects equality
    without the 1001st root of a 3e6-bit integer, and the logs decide rho_T > 1, within seconds."""
    start = time.perf_counter()
    with pytest.raises(ValueError, match="> 1"):
        RunCoherence(Fraction(1, 3), Fraction(-1, 1001)).at(2 ** 3003000 + 1, 3)
    assert time.perf_counter() - start < 10


@pytest.mark.parametrize("depth", (0, -2.0, 0.0, float("inf"), float("nan")))
def test_a_depth_must_be_positive_and_finite(depth):
    with pytest.raises(ValueError, match="positive and finite"):
        RunCoherence(Fraction(1, 2), Fraction(1, 2)).at(depth, 1)


@pytest.mark.parametrize("power, outcome", ((4000, "> 1"), (6000, "undecided at precision")))
def test_a_comparison_past_the_operand_domain_is_decided_or_refused(power, outcome):
    """Outside the domain (a 13300-bit, a 19900-bit rho_0): rho_T = 1 + 10^-power relative is decided above 1 where the
    cap's digits resolve it, refused as undecided where they do not; never rounded to 1."""
    with pytest.raises(ValueError, match=outcome):
        RunCoherence(Fraction(10 ** power + 1, 10 ** power << 10), Fraction(-10)).at(8, 4)


def test_review_7_ties_and_admission_are_decided():
    """Review 7: the transfer of (-1/2, -1) at L0 = 1, L = 4, g = 0 equal to the midpoint m = 1/2 - 2^-55 rounds
    half-even to 0.5 (a rational rho_T's tie decided exactly); a rho_T just above the midpoint below 1 is admitted
    without rounding it, and its transfer is 0.5."""
    m = Fraction(1, 2) - Fraction(1, 2 ** 55)
    tie = RunCoherence((1 / (4 * m * m) - 1) / 3, 0)
    assert depth_law._transfer(tie, 1, 4, Fraction(-1, 2), Fraction(-1)) == 0.5
    near = RunCoherence((1 - Fraction(1, 2 ** 54)) * (1 + Fraction(1, 2 ** 10000)) / 2, Fraction(-1))
    near.admit(2, 1)
    assert depth_law._transfer(near, 1, 2, Fraction(-1, 2), Fraction(-1)) == 0.5


def test_the_callers_decimal_context_is_not_read():
    """rho_T's arithmetic runs in private contexts: a caller's low precision and trapped signals change nothing."""
    cases = [(Fraction(1, 2), Fraction(0), 4), (Fraction(1, 2), Fraction(0), 16), (Fraction(1, 2), Fraction(1, 2), 16),
             (Fraction(1, 2), Fraction(-1, 2), 16), (Fraction(1, 2), Fraction(10 ** 400), 16),
             (Fraction(1, 1000), -3 + Fraction(1, 10 ** 60), 40)]
    expected = [RunCoherence(rho, g).at(depth, 4) for rho, g, depth in cases]
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        for signal in (decimal.Inexact, decimal.Rounded, decimal.Underflow, decimal.Subnormal, decimal.Clamped):
            ctx.traps[signal] = True
        assert [RunCoherence(rho, g).at(depth, 4) for rho, g, depth in cases] == expected == [0.5, 0.5, 0.25, 1.0,
                                                                                              0.0, 1.0]
        for g in (Fraction(-1), -Fraction(10 ** 400)):
            with pytest.raises(ValueError, match="> 1"):
                RunCoherence(Fraction(1, 2), g).at(16, 4)


def test_the_drift_is_an_exact_rational_of_either_sign():
    assert RunCoherence(Fraction(1, 2), Fraction(-1, 4)).drift == Fraction(-1, 4)
    with pytest.raises(ValueError):
        RunCoherence(Fraction(1, 2), 0.5)


def test_a_negative_drift_is_the_formula_while_rho_stays_at_most_one(case):
    """Rising rho (g < 0) is admitted: the factor is the law's formula at rho_0 (L / L0)^-g, not the common-rho one, and
    a steep one leaves the ends' bounds; a g that takes rho past 1 at the target is refused."""
    derivation, optimizer, _ = case
    rho, drift = Fraction(1, 10), Fraction(-1, 10)
    target = float(rho) * (L / L0) ** 0.1
    for key, factor in depth_factors(derivation, optimizer, L0, L, RunCoherence(rho, drift)).factors.items():
        formula = ((L / L0) ** float(factor.independent) * ((1 + (L - 1) * target) / (1 + (L0 - 1) * float(rho)))
                   ** float(factor.coherent - factor.independent))
        assert factor.ratio == pytest.approx(formula, rel=1e-12), key
        if factor.independent != factor.coherent:            # P401: not the formula under a common rho
            common = factor.at(L, float(rho)) / factor.at(L0, float(rho))
            assert factor.ratio != pytest.approx(common, rel=1e-6), key
    steep = depth_factors(derivation, optimizer, L0, L, RunCoherence(rho, Fraction(-1))).factors.values()
    assert any(not f.bounds[0] <= f.ratio <= f.bounds[1] for f in steep if f.independent != f.coherent)
    with pytest.raises(ValueError, match="> 1"):
        depth_factors(derivation, optimizer, L0, L, RunCoherence(Fraction(1, 2), Fraction(-1, 2)))


def test_a_factor_rests_on_d6_only_where_it_moves_with_rho(case):
    """A coefficient both ends give one exponent has no rho dependence: it rests on the derivation alone."""
    derivation, optimizer, _ = case
    law = depth_factors(derivation, optimizer, L0, L, RunCoherence(Fraction(1, 7), 0))
    d6 = tuple(s for s in law.rests_on if s in (CONSTANT_MAKEUP_RATIO, RUN_DEPTH_COHERENCE) or s.name.startswith("d6"))
    assert d6[:5] == (CONSTANT_MAKEUP_RATIO, DENOMINATOR_FLOOR, SHALLOW_BASE_BIAS, REDUCTION_SCOPE, RUN_DEPTH_COHERENCE)
    moving = {k for k, f in law.factors.items() if f.independent != f.coherent}
    assert moving and moving != set(law.factors)
    for key, factor in law.factors.items():
        assert factor.rests_on == (d6 if key in moving else ()), key


def _side_read(at: str | None) -> Graph:
    """A two-sublayer pre-norm ReLU-MLP stack whose loss also reads, through its own norm, the state ``at`` ("mid":
    between the sublayers, "start": the stream's start; None: only the end)."""
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    states = {"start": g.stream(g.linear(g.input("x", d_in, encoding=DENSE), d, "W_e"), "stream",
                                depth=Mono.of(depth=1))}
    h = states["start"]
    for i in (1, 2):
        h = g.residual(h, g.linear(g.act(g.linear(g.norm(h, f"ln{i}"), d_ff, f"W_a{i}"), "relu", name=f"act{i}"), d,
                                   f"W_b{i}"), f"res{i}")
        states.setdefault("mid", h)
    logits = g.linear(g.norm(h, "ln_f"), d_out, "W_out")
    if at is not None:
        logits = g.add(logits, g.linear(g.norm(states[at], "ln_side"), d_out, "W_side"), "logits")
    g.loss(logits, CROSS_ENTROPY)
    return g


def _d6_structure(graph, optimizer=ADAM) -> dict[str, str]:
    law = depth_factors(derive_for(graph, optimizer), optimizer, L0, L)
    structure = {UNNORMED_STREAM_READ, SCALE_DEPENDENT_STEP, INTERMEDIATE_READ}
    return {s.name: s.statement for s in law.rests_on if s.name in structure}


@pytest.mark.parametrize("graph", (deep_transformer, lambda: _side_read(None)))
def test_a_normed_adam_stack_read_at_its_end_derives_the_gauge(graph):
    assert _d6_structure(graph()) == {}


def test_a_scale_dependent_step_breaks_the_gauge():
    found = _d6_structure(deep_transformer(), SGD)
    assert set(found) == {SCALE_DEPENDENT_STEP} and "W_o" in found[SCALE_DEPENDENT_STEP]


def test_an_unnormed_read_of_the_stream_breaks_the_gauge():
    found = _d6_structure(readout_into_stack(final_norm=False))
    assert set(found) == {UNNORMED_STREAM_READ} and found[UNNORMED_STREAM_READ].startswith("split read")
    assert _d6_structure(readout_into_stack(final_norm=True)) == {}


@pytest.mark.parametrize("at", ("mid", "start"))
def test_a_loss_reading_an_intermediate_state_is_stated(at):
    found = _d6_structure(_side_read(at))
    assert set(found) == {INTERMEDIATE_READ} and found[INTERMEDIATE_READ].startswith("ln_side read")


@pytest.mark.parametrize("graph, optimizer", ((deep_transformer, ADAM), (deep_transformer, SGD)))
def test_the_reductions_optimizer_half_is_certified_from_the_derivation(graph, optimizer):
    """Adam's same lr with eps tracking the branch factor, SGD's lr against it: read off the unit-init split."""
    law = depth_factors(derive_for(graph(), optimizer), optimizer, L0, L)
    assert {k: f.certified for k, f in law.factors.items() if f.certified} == {}


@pytest.mark.parametrize("field", ("lr", "eps", "init_std"))
def test_a_split_off_the_reduction_is_not_certified(monkeypatch, field):
    """The planted fault: one block parameter's unit-init exponent moved at one end."""
    real = depth_law._exponents

    def moved(d, optimizer, gauge):
        found = real(d, optimizer, gauge)
        key = ("W_up", field)
        return found | {key: found[key] + 1} if isinstance(gauge, UnitInit) and key in found else found
    monkeypatch.setattr(depth_law, "_exponents", moved)
    law = depth_factors(derive_for(deep_transformer(), ADAM), ADAM, L0, L)
    flagged = {k[0]: f.certified for k, f in law.factors.items() if f.certified}
    assert set(flagged) == {"W_up"} and flagged["W_up"].startswith(f"{field} exponent")


def _post_norm() -> Graph:
    """A post-norm stack: each block's write added, then the stream continued through a norm (a stream map)."""
    g = Graph()
    d_in, d, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in, encoding=DENSE), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(g.linear(h, d, "W_a"), "relu", name="act"), d, "W_b"), "res")
    g.loss(g.linear(g.stream_map(h, g.norm(h, "post"), "map"), d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("graph, form, names", (
    (deep_transformer, "summed", "2 write(s) per unit"),
    (lambda: depth_law_models.prenorm_mlp_stack(stream="normalized"), "chord", "normalised at res"),
    (_post_norm, "chord", "normalised at map"),
    (attnres_graph, "transported", "maps of read_out"),
))
def test_the_effective_writes_are_derived_from_the_stream_structure(graph, form, names):
    """One construction: a unit's writes carried by the realized stream maps to the read's normaliser; chords where
    the stream itself is normalised."""
    law = depth_factors(derive_for(graph(), ADAM), ADAM, L0, L)
    (found,) = [s for s in law.rests_on if s.name == "d6 effective writes"]
    assert found.statement.startswith(f"{form}: ") and names in found.statement


def _chained(enc_depth: Mono = Mono.of(depth=1)) -> Graph:
    """Two pre-norm stacks, the second's stream (along depth) starting at the first's end (an encoder, of
    ``enc_depth`` blocks, into a decoder)."""
    g = Graph()
    d_in, d, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding=DENSE), d, "W_e")
    for name, depth in (("enc", enc_depth), ("dec", Mono.of(depth=1))):
        h = g.stream(h, name, depth=depth)
        h = g.residual(h, g.linear(g.act(g.linear(g.norm(h, f"{name}.ln"), d, f"{name}.W_a"), "relu",
                                         name=f"{name}.act"), d, f"{name}.W_b"), f"{name}.res")
    g.loss(g.linear(g.norm(h, "ln_f"), d_out, "W_out"), CROSS_ENTROPY)
    return g


def test_a_stream_continued_into_the_next_is_not_a_read():
    law = depth_factors(derive_for(_chained(), ADAM), ADAM, L0, L)
    assert _d6_structure(_chained()) == {}
    (found,) = [s for s in law.rests_on if s.name == "d6 effective writes"]
    assert found.statement.startswith("summed: ")


def test_a_depth_free_stream_beside_a_depth_stream_is_not_a_depth_block():
    """The encoder's blocks do not repeat along depth: they are no depth unit, and its parameters step as any
    depth-free parameter's."""
    law = depth_factors(derive_for(_chained(Mono()), ADAM), ADAM, L0, L)
    assert {k: f.certified for k, f in law.factors.items() if f.certified} == {}
    (found,) = [s for s in law.rests_on if s.name == "d6 effective writes"]
    assert "enc:" not in found.statement and "dec: 1 write(s) per unit" in found.statement


def test_an_undetermined_unit_init_lr_is_reported_not_certified(monkeypatch):
    real = depth_law._exponents

    def undetermined(d, optimizer, gauge):
        found = real(d, optimizer, gauge)
        return found | {("W_up", "lr"): None} if isinstance(gauge, UnitInit) else found
    monkeypatch.setattr(depth_law, "_exponents", undetermined)
    law = depth_factors(derive_for(deep_transformer(), ADAM), ADAM, L0, L)
    assert {f.certified for k, f in law.factors.items() if k[0] == "W_up"} == {"lr undetermined"}

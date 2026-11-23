"""`finite_width`: the sign step's finite-width law (P300 (8), (10), (14), (15)) and its reading of a derivation at a
declared P_eff (`declare`, `report`): the meeting, the sides and drifts, the reads the law's premise covers, and that no
rule moves."""
import json
import math
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate

import tensor_engine
from tensor_engine import (ADAM, MUON, SGD, Graph, Mono, Sphere, derive_for, export_rules, load_rules,
                           parameterize)
from tensor_engine import effective_positions, primitives, provenance, solve
from tensor_engine import finite_width as fw
from tensor_engine.calculus import ADAM_MINI, Assignment, Chain, Elementwise, SecondMoment, Wrapper
from tensor_engine.assumptions import Stated
from tensor_engine.claims import SIGN_UPDATE_COHERENCE
from tensor_engine.effective_positions import (COLLISION_READ, COPIED_READ, LIMIT_READ, MODULATED_READ, SIGN_LAW,
                                               EffectivePositions,
                                               collisions, declared, from_kernels, gaussian)
from tensor_engine.errors import DerivationError
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.graph import ONE_HOT
from tensor_engine.primitives.dependence import Gather
from tensor_engine.update_norms import Clipped, UnitRMS
from tests.cached import cache

C0 = 2 / math.pi
SIGN = {"damping": 0.0}     # the sign limit, declared (a damped step has no default)


def law(p_eff: float, damping: float = 0.0) -> fw.SignAction:
    return fw.SignAction(declared(p_eff, "a test's declared P_eff"), damping)


def secant(a: fw.SignAction, low: float, high: float) -> float:
    """The log-log slope of A between two fan-ins (P300 (15))."""
    return math.log(a.action_sq(high) / a.action_sq(low)) / (2 * math.log(high / low))


def test_the_sign_law_is_p300_8_and_its_terms_meet_at_h():
    """A^2 = n s (1 + (2/pi)(n - 1) / P_eff) at every fan-in, its two terms equal at h = pi P_eff / 2 - 1; the claim's
    static constants (2/pi, 1) put the meeting one fan-in higher (P300 #7)."""
    for p in (1.0, 28.0, 85.3, 170.5, 42206.0):
        a = law(p)
        for n in (1, 8, 256, 2048):
            assert a.action_sq(n, 0.7) == pytest.approx(n * 0.7 * (1 + C0 * (n - 1) / p), rel=1e-13)
        h = a.meeting
        assert h == pytest.approx(math.pi * p / 2 - 1, rel=1e-13)
        assert C0 / p * h ** 2 == pytest.approx(a.own * h, rel=1e-12)
        static = SIGN_UPDATE_COHERENCE.term_constants
        assert p * static[1] / static[0] == pytest.approx(h + 1, rel=1e-13)
        assert a.constant() == pytest.approx(C0 / (1 - C0 / p), rel=1e-13)
        assert a.constant(fw.OWN) == pytest.approx((1 - C0 / p) / C0, rel=1e-13)
        assert (a.side(h * 0.999), a.side(h), 1 - a.slope(h)) == (fw.BEFORE, fw.AFTER, pytest.approx(0.25))


def test_p300_work_item_3_numbers():
    """The Llama probe's P_eff = 170.5: h = 266.82, lr secants by doubling from 256, the 0.05 slope onset about 2402
    and the 256 -> 4096 transfer 0.722; a meeting of 257 has the 10% lr onset 1096 (continuous 1095.63)."""
    a = law(170.5)
    assert a.meeting == pytest.approx(266.82, abs=0.005)
    secants = [-secant(a, 256 * 2 ** k, 512 * 2 ** k) for k in range(4)]
    assert secants == pytest.approx([-.7875, -.8645, -.9213, -.9572], abs=5e-5)
    assert a.onsets(0.05).slope == pytest.approx(2401.4, abs=0.05)
    assert a.delivered(4096, 256) == pytest.approx(0.722, abs=5e-4)
    onset = law(258 * C0).onsets(0.1).lr
    assert onset == pytest.approx(1095.63, abs=0.005) and math.ceil(onset) == 1096


@pytest.mark.parametrize("p_eff, h, slope, step", [(30, 46, -0.03, 0.93), (82, 128, -0.083, 0.84),
                                                   (170.5, 267, -0.14, 0.74), (1000, 1570, -0.34, 0.50),
                                                   (42206, 66295, -0.49, 0.36)])
def test_the_diagnosis_table_at_the_demo_widths(p_eff, h, slope, step):
    """Release-misses diagnosis section 5: h, the first step's slope on 256-2048 under lr ~ 1/n and its size at 2048
    over the proxy's, to the table's digits."""
    a = law(p_eff)
    assert a.meeting == pytest.approx(h, rel=2e-5 if h > 1000 else 0, abs=0.5)
    digits = 10 ** -len(str(slope).split(".")[1]) / 2
    assert secant(a, 256, 2048) - 1 == pytest.approx(slope, abs=digits)
    assert a.delivered(2048, 256) == pytest.approx(step, abs=0.005)
    assert a.delivered(2048, 256) == pytest.approx(8 ** (secant(a, 256, 2048) - 1), rel=1e-12)


def test_onsets_invert_the_two_term_law():
    """P300 (14): at each onset the amplitude, the lr and the slope are off the coherent term's by the tolerance."""
    a, tol = law(85.3), 0.07
    coherent = lambda n: math.sqrt(a.coherent * a.positions.inverse) * n       # noqa: E731
    onsets = a.onsets(tol)
    assert math.sqrt(a.action_sq(onsets.amplitude)) / coherent(onsets.amplitude) - 1 == pytest.approx(tol, rel=1e-12)
    assert 1 - coherent(onsets.lr) / math.sqrt(a.action_sq(onsets.lr)) == pytest.approx(tol, rel=1e-12)
    n = onsets.slope
    assert 1 - a.slope(n) == pytest.approx(tol, rel=1e-12)
    step = 1e-6
    assert 1 - secant(a, n * (1 - step), n * (1 + step)) == pytest.approx(tol, rel=1e-6)


def test_a_damped_first_adam_step_reads_p300_10():
    """u = eps / sqrt(Var G) > 0: A^2 = n D + n (n - 1) C from (10)'s three moments, by an independent quadrature; the
    sign limit is u = 0 and no overlap gives no meeting."""
    u, p = 0.5, 170.5
    a = law(p, u)

    def mean(f):
        return integrate.quad(lambda z: f(z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), -math.inf, math.inf,
                              epsabs=0, epsrel=1e-12)[0]
    step = lambda z: z / (abs(z) + u)                                           # noqa: E731
    zf, f2, z2f2 = mean(lambda z: z * step(z)), mean(lambda z: step(z) ** 2), mean(lambda z: (z * step(z)) ** 2)
    c, d = zf ** 2 / p, (1 - 1 / p) * f2 + z2f2 / p
    for n in (4, 300, 5000):
        assert a.action_sq(n) == pytest.approx(n * d + n * (n - 1) * c, rel=1e-10)
    assert a.meeting == pytest.approx((d - c) / c, rel=1e-10)
    assert law(p, 1e-9).meeting == pytest.approx(law(p).meeting, rel=1e-7)
    free = fw.SignAction(declared(math.inf, "no overlap"))
    assert free.meeting == math.inf and free.slope(10 ** 9) == 0.5 and secant(free, 4, 64) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="damping"):
        law(p, -1.0)


def head(base_uses=200, fan=None, **counts):
    """features (``fan``: width, base 32) -> W1 -> d (width, base 64) -> head -> vocab (fixed 50), ``base_uses`` uses
    per step (``counts``: their scale, `Graph.linear`'s ``uses`` / ``positions``)."""
    g = Graph()
    features, d = g.dim("features", base_size=32, **(fan or {"width": 1})), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W1", base_uses=base_uses, **counts)
    g.loss(g.linear(h, g.dim("vocab", base_size=50), "head", base_uses=base_uses, **counts))
    return g


def test_only_an_entrywise_sign_like_transform_has_a_law():
    """`Transform.action_law`: Adam's entrywise step has the sign law at the declared P_eff and damping, which it must
    be given; a row estimator, SGD, Muon and an input that is not a P_eff have none. A wrapper keeps the inner's only
    where it states its first step a scalar multiple of the inner's (`Wrapper.first_step_multiple`: AdEMAMix's
    1 + alpha_1 (1 - beta3_1), MARS's c_1 = g_1; an every-step `scalar_multiple` alone does not state it) and the scalar
    factors out: fixed given the init, or reading the step's RMS (`Wrapper.scalar_reads_step`) only where the law fixes
    it (the sign limit), not over damped Adam."""
    d = derive_for(head(), ADAM)
    p = declared(50.0, "a test's declared P_eff")
    results = d.params["W1"]

    def found(transform, given=p, **options):
        return transform.action_law(results.geometry, given, **options)
    adam = ADAM.transform_for(results.param, results.geometry)
    assert found(adam, **SIGN) == law(50.0) and found(adam, damping=0.5) == law(50.0, 0.5)
    with pytest.raises(ValueError, match="declare damping=u"):
        found(adam)
    for optimizer in (SGD, MUON):
        assert found(optimizer.transform_for(results.param, results.geometry)) is None
    assert found(Elementwise(moment=SecondMoment.ROWS)) is None
    assert found(adam, 50.0, **SIGN) is None
    for wrapper in (AdEMAMix(), Corrected()):      # a fixed scalar at step one, damped or not
        assert not wrapper.scalar_reads_step
        assert found(wrapper, **SIGN) == law(50.0) and found(wrapper, damping=0.5) == law(50.0, 0.5)

    @dataclass(frozen=True)
    class Unstated(Wrapper):
        name = "unstated"
        scalar_multiple = True
    assert found(Unstated(adam), **SIGN) is None
    actual = UnitRMS(Elementwise(memory_class="fixed"), by="actual")
    for wrapper in (Clipped(adam), actual):        # the scalar reads the realised step's RMS
        assert wrapper.scalar_reads_step and found(wrapper, **SIGN) == law(50.0)
        assert found(wrapper, damping=0.5) is None
    fixed = UnitRMS(adam, by="shape")
    assert not fixed.scalar_reads_step and found(fixed, damping=0.5) == law(50.0, 0.5)


@pytest.mark.parametrize("transform", [Elementwise(damped=False), Elementwise(power=2)], ids=["sign", "eps on g^2"])
def test_damping_is_refused_where_p300_10_does_not_hold(transform):
    """(10) is bias-corrected Adam's with eps on sqrt(V): a sign step (no eps, no damping to declare) and eps on g^2
    (declared u = 0) read the sign limit only."""
    geometry = derive_for(head(), ADAM).params["W1"].geometry
    p = declared(50.0, "a test's declared P_eff")
    assert transform.action_law(geometry, p, **SIGN) == fw.SignAction(p)
    if not transform.damped:
        assert transform.action_law(geometry, p) == fw.SignAction(p)
    with pytest.raises(ValueError, match="P300 \\(10\\)"):
        transform.action_law(geometry, p, damping=0.5)


def test_declaring_p_eff_moves_the_sign_crossovers_to_the_meeting_and_no_rule():
    """Each sign read's step-one crossover sits where its fan-in is h(P_eff), exact, with the read's exact constants;
    the hard count's stays past step one; scales, rules and the other crossovers are the derivation's."""
    d = derive_for(head(), ADAM)
    p = declared(40.0, "a test's declared P_eff")
    read = fw.declare(d, ADAM, p, **SIGN)
    a = fw.SignAction(p)
    assert parameterize(read, ADAM) == parameterize(d, ADAM)
    assert (read.forward, read.delta, read.params) == (d.forward, d.delta, d.params)
    old = {c for found in d.crossovers.values() for c in found}
    new = {c for found in read.crossovers.values() for c in found}
    assert {c for c in old if c.claim != SIGN_UPDATE_COHERENCE.name} == {c for c in new if not c.exact
                                                                        and c.regime == "any"}
    for tensor, fan_in in (("W1", 32), ("head", 64)):
        (hard,) = (c for c in old if (c.claim, c.tensor) == (SIGN_UPDATE_COHERENCE.name, tensor))
        (first,) = (c for c in new if c.exact and c.tensor == tensor)
        (later,) = (c for c in new if not c.exact and (c.claim, c.tensor) == (hard.claim, tensor))
        assert later == replace(hard, regime="past step one")
        assert first.crossover == pytest.approx(a.meeting / fan_in, rel=1e-13) and first.span == (first.crossover,) * 2
        assert first.constant == pytest.approx(C0 / (1 - C0 / 40), rel=1e-13)
        assert (first.regime, first.base[0].base, first.base[0].bound) == ("step one", 40.0, False)
        assert first.min_ratio(0.1) == pytest.approx(a.onsets(0.1).slope / fan_in, rel=1e-12)
        assert set(p.stated) | {fw.FIRST_STEP_SIGN_LAW} <= set(first.stated) <= set(read.stated)
        text = str(first)
        assert "P_eff (declared positions law) = 40" in text and fw.FIRST_STEP_SIGN_LAW.name in text
    assert [key for key, found in read.crossovers.items() if any(c.exact for c in found)] == [
        key for key, found in d.crossovers.items() if any(c.claim == SIGN_UPDATE_COHERENCE.name for c in found)]


def test_a_batch_scaled_use_count_is_read_along_the_width_and_undetermined_along_the_batch():
    """Uses growing with the batch: along the width (P_eff fixed, fan-in growing) the crossover is read at the meeting;
    along the batch P_eff is not fixed, so its step-one crossover is undetermined (recorded, crossed at every ratio,
    reported with why), not the hard count's; past step one the hard count's stays."""
    d = derive_for(head(uses=Mono.of(batch=1), positions=Mono.of(batch=1)), ADAM)
    batch = {c for found in d.crossovers.values() for c in found if c.axis == "batch"
             and c.claim == SIGN_UPDATE_COHERENCE.name}
    assert {c.tensor for c in batch} == {"W1", "head"}
    p = declared(40.0, "a test's declared P_eff")
    read = fw.declare(d, ADAM, p, **SIGN)
    signs = {c for found in read.crossovers.values() for c in found if c.claim == SIGN_UPDATE_COHERENCE.name}
    assert {(c.tensor, c.axis) for c in signs if c.exact} == {("W1", "width"), ("head", "width")}
    first = {c for c in signs if c.axis == "batch" and c.applies(1)}
    assert {c.tensor for c in first} == {"W1", "head"} and all(c.span == (0, math.inf) for c in first)
    assert {c for c in signs if c.axis == "batch" and not c.applies(1)} == {replace(c, regime="past step one")
                                                                            for c in batch}
    (record,) = (s for s in read.stated if s.name == "undetermined finite-width reads")
    reads = fw.report(d, ADAM, p, "batch", (1, 2), **SIGN)
    why = "crossover along batch undetermined: P_eff is not fixed along batch"
    assert {x.tensor for x in reads} == {"W1", "head"} and all(x.undetermined.startswith(why) for x in reads)
    assert all(f"{x.tensor}: {x.undetermined}" in record.statement for x in reads)


def test_rows_measured_before_the_meeting_are_crossed_at_step_one_only():
    """`Derivation.crossed_along`: ratios below a declared read's slope onset cross it at step one; ratios past it and
    the undeclared derivation (a bias under an upper bound) do not. For a change through k >= 2 steps step one's
    crossing is advisory (later updates may dominate or cancel it): the hard count's reading stays, as undeclared."""
    d = derive_for(head(), ADAM)
    read = fw.declare(d, ADAM, declared(40.0, "a test's declared P_eff"), **SIGN)
    onset = max(fw.SignAction(declared(40.0, "x")).onsets(0.25).slope / fan_in for fan_in in (32, 64))
    assert onset > 1
    before = read.crossed_along("width", (1, 2 * onset), step=1, tolerance=0.25)
    assert set(before) == {key for key, found in read.crossovers.items() if any(c.exact for c in found)}
    assert read.crossed_along("width", (onset * 1.001, 8 * onset), step=1, tolerance=0.25) == {}
    assert d.crossed_along("width", (1, 2 * onset), step=1, tolerance=0.25) == {}
    for step in (2, 5):
        later = read.crossovers_along("width", step=step)
        assert {(c.tensor, c.claim) for found in later.values() for c in found if c.span is None} == {
            (c.tensor, c.claim) for found in d.crossovers_along("width", step=step).values() for c in found}
        assert not any(c.span is not None for found in later.values() for c in found)
        assert read.crossed_along("width", (1, 2 * onset), step=step, tolerance=0.25) == d.crossed_along(
            "width", (1, 2 * onset), step=step, tolerance=0.25) == {}


def test_an_exact_crossover_of_unknown_slope_onset_may_be_crossed():
    """A saturated exact crossover whose slope onset loses its magnitude (`Crossover.min_ratio` None) is crossed:
    unknown, it may be."""
    read = fw.declare(derive_for(head(), ADAM), ADAM, declared(40.0, "a test's declared P_eff"), **SIGN)
    first = next(c for found in read.crossovers.values() for c in found if c.exact)
    saturated = replace(first, crossover=math.inf, span=(math.inf, math.inf),
                        base=tuple(replace(b, base=math.inf) for b in first.base))
    assert saturated.min_ratio(0.4) is None
    assert saturated.crossed_by(1, 2, 0.4) and saturated.crossed_by(1, 2)


def test_report_gives_each_read_its_side_and_drift_and_none_far_after():
    """Per sign read: before / after its meeting, the lr's drift h / (2 (n + h)), the delivered step over the base's
    and the onsets, labelled a conditional step-one prediction with its premises. Negative control: a fan far above
    the meeting has no drift and a step that no longer changes."""
    d = derive_for(head(), ADAM)
    p = declared(100.0, "a test's declared P_eff")
    a = fw.SignAction(p)
    h = a.meeting
    ratios = (1, 2, 4, 10 ** 6, 2 * 10 ** 6)
    reads = {r.param: r for r in fw.report(d, ADAM, p, "width", ratios, tolerance=0.05, **SIGN)}
    assert set(reads) == {"W1", "head"}
    for name, fan_in in (("W1", 32), ("head", 64)):
        r = reads[name]
        assert (r.tensor, r.axis, r.base_fan_in, r.law, r.undetermined) == (name, "width", fan_in, a, None)
        assert r.crossover == pytest.approx((h / fan_in,) * 2) and r.onsets == (a.onsets(0.05),) * 2
        for w in r.widths:
            n = fan_in * w.ratio
            assert (w.fan_in, w.side) == (n, fw.BEFORE if n < h else fw.AFTER)
            assert w.lr_drift == pytest.approx((h / (2 * (n + h)),) * 2, rel=1e-12)
            assert w.step == pytest.approx((math.sqrt((1 + h / n) / (1 + h / fan_in)),) * 2, rel=1e-12)
        assert [w.side for w in r.widths] == [fw.BEFORE if fan_in * q < h else fw.AFTER for q in ratios]
        *_, far, further = r.widths
        assert far.side == fw.AFTER and far.lr_drift[1] < 1e-5
        assert further.step[0] / far.step[0] == pytest.approx(1, abs=1e-5)
        text = str(r)
        assert name in text and "before" in text and "after" in text
        assert ("a step-one prediction conditional on declared positions law, Gaussian sign response and the "
                "declared damping u = 0" in text)
    assert fw.report(d, ADAM, {"head": p}, "width", ratios, tolerance=0.05, **SIGN) == (
        fw.Read("W1", "W1", "width", 32, undetermined="crossover undetermined: no input law is declared for it"),
        reads["head"])
    with pytest.raises(ValueError, match="declare damping=u"):       # Adam's eps: no default damping
        fw.report(d, ADAM, p, "width", ratios)
    for optimizer, given in ((SGD, p), (ADAM, 50.0)):     # no law at the declaration: refused, not empty
        with pytest.raises(DerivationError, match="no use has a first-step law"):
            fw.report(derive_for(head(), optimizer), optimizer, given, "width", ratios, **SIGN)
        with pytest.raises(DerivationError, match="no use has a first-step law"):
            fw.declare(derive_for(head(), optimizer), optimizer, given, **SIGN)


def test_a_sign_read_without_an_applicable_law_is_undetermined_not_the_hard_count():
    """A sign read with no law (not named in the declaration, or its transform has none at the input) keeps no
    hard-count crossover at step one: both `declare` (an undetermined crossover, recorded) and `report` say why; a read
    with no sign crossover (Muon's) is not one."""
    p = declared(40.0, "a test's declared P_eff")
    mixed = Assignment([(lambda param, _: param.name == "W1", ADAM_MINI, None), (lambda *_: True, ADAM, None)], "mixed")
    muon = Assignment([(lambda param, _: param.name == "W1", MUON, None), (lambda *_: True, ADAM, None)], "muon")
    cases = ((ADAM, {"head": p}, "no input law is declared for it"),
             (mixed, p, "its transform adam_mini_rows has no first-step law at the declared input"))
    for optimizer, given, why in cases:
        d = derive_for(head(), optimizer)
        (w1,) = (x for x in fw.report(d, optimizer, given, "width", (1, 2), **SIGN) if x.tensor == "W1")
        assert w1.undetermined == f"crossover undetermined: {why}" + ("" if why.endswith("it") else
                                                                       " (`Transform.action_law`)")
        read = fw.declare(d, optimizer, given, **SIGN)
        first = {c for found in read.crossovers.values() for c in found if c.tensor == "W1" and c.applies(1)
                 and c.claim == SIGN_UPDATE_COHERENCE.name}
        assert first and all(c.span == (0, math.inf) for c in first)
        (record,) = (s for s in read.stated if s.name == "undetermined finite-width reads")
        assert f"W1: {w1.undetermined}" in record.statement
    d = derive_for(head(), muon)
    assert not any(c.tensor == "W1" and c.claim == SIGN_UPDATE_COHERENCE.name
                   for found in d.crossovers.values() for c in found)
    assert [x.tensor for x in fw.report(d, muon, p, "width", (1, 2), **SIGN)] == ["head"]


def test_a_sign_read_of_unknown_fan_in_is_undetermined():
    """A fan-in with no base size: the read keeps no hard-count crossover at step one; both functions say why."""
    g = Graph()
    features, d = g.dim("features", width=1), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W1", base_uses=200)
    g.loss(g.linear(h, g.dim("vocab", base_size=50), "head", base_uses=200))
    derived = derive_for(g, ADAM)
    p = declared(40.0, "a test's declared P_eff")
    why = "crossover undetermined: its fan-in at the base build is unknown"
    reads = {x.tensor: x for x in fw.report(derived, ADAM, p, "width", (1, 2), **SIGN)}
    assert reads["W1"] == fw.Read("W1", "W1", "width", None, undetermined=why) and reads["head"].undetermined is None
    read = fw.declare(derived, ADAM, p, **SIGN)
    first = {c for found in read.crossovers.values() for c in found if c.tensor == "W1" and c.applies(1)
             and c.claim == SIGN_UPDATE_COHERENCE.name}
    assert first and all(c.span == (0, math.inf) for c in first)
    (record,) = (s for s in read.stated if s.name == "undetermined finite-width reads")
    assert f"W1: {why}" in record.statement


def test_an_estimate_of_unestimated_error_decides_no_side():
    """A one-draw kernel estimate (`EffectivePositions.estimated`: error None) is not bounded: its span is all of
    [0, 1], so its crossover is not exact, its sides are undetermined and its output says so."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 64))
    plug = from_kernels(x @ x.T / 64, rng.normal(size=(200, 8)))
    q = plug.estimated(plug.inverse, Stated("one draw", "a test's one-draw estimate"))
    assert q.error is None and q.span == (0.0, 1.0) and q.certified and q.stated[:-1] == plug.stated
    d = derive_for(head(), ADAM)
    (r,) = (x for x in fw.report(d, ADAM, q, "width", (1, 4, 16), **SIGN) if x.tensor == "W1")
    assert {w.side for w in r.widths} == {fw.UNDETERMINED_SIDE} and r.crossover[1] == math.inf
    assert "an estimate of unestimated error" in str(r)
    first = {c for found in fw.declare(d, ADAM, q, **SIGN).crossovers.values() for c in found
             if c.span is not None and c.tensor == "W1"}
    assert first and not any(c.exact for c in first) and all(c.crossed_by(10 ** 6, 10 ** 7, 0.1) for c in first)


def test_an_estimate_of_unestimated_error_is_read_at_its_bracket():
    """`EffectivePositions.estimated` on a bracketed law reads the certified bracket: its sides are decided outside the
    meeting's interval and its output says it is read there, not that P_eff is unbounded."""
    p = gaussian(np.eye(200))
    q = p.estimated(1.5 / 200, Stated("one draw", "a test's estimate"))
    (r,) = (x for x in fw.report(derive_for(head(), ADAM), ADAM, q, "width", (1e-3, 1, 1e3), **SIGN)
            if x.tensor == "W1")
    assert [w.side for w in r.widths] == [fw.BEFORE, fw.UNDETERMINED_SIDE, fw.AFTER]
    assert "read at its certified bracket" in str(r) and "not bounded" not in str(r)


def test_a_bracketed_p_eff_gives_intervals_and_no_side_inside_them():
    """P_eff known only to a bracket (`EffectivePositions.approximate`): the meeting, crossover, onsets, drift and step
    are intervals over its ends; a fan inside the meeting's interval has no side; `declare` installs the crossover's
    interval, its upper end a bound, not exact."""
    d = derive_for(head(), ADAM)
    p = EffectivePositions(0.015, (SIGN_LAW,), 0.005, (0.01, 0.02), approximate=True)
    low, high = (fw.SignAction(declared(x, "an end")) for x in (50.0, 100.0))
    assert [e.meeting for e in fw.SignAction(p).ends] == pytest.approx([low.meeting, high.meeting], rel=1e-12)
    with pytest.raises(ValueError, match="bracket"):
        fw.SignAction(p).meeting
    (r,) = (x for x in fw.report(d, ADAM, p, "width", (1, 2, 4, 8), **SIGN) if x.param == "W1")
    assert r.crossover == pytest.approx((low.meeting / 32, high.meeting / 32), rel=1e-12)
    assert r.onsets[0].lr == pytest.approx(low.onsets(0.1).lr) and r.onsets[1].lr == pytest.approx(high.onsets(0.1).lr)
    assert [w.side for w in r.widths] == [fw.BEFORE, fw.BEFORE, fw.UNDETERMINED_SIDE, fw.AFTER]
    inside = r.widths[2]
    assert inside.lr_drift == pytest.approx((1 - low.slope(128), 1 - high.slope(128)), rel=1e-12)
    assert inside.step == pytest.approx(tuple(sorted((low.delivered(128, 32), high.delivered(128, 32)))), rel=1e-12)
    assert "undetermined side" in str(r) and f"{low.meeting:.4g} to {high.meeting:.4g}" in str(r)
    read = fw.declare(d, ADAM, p, **SIGN)
    (first,) = {c for found in read.crossovers.values() for c in found if c.span is not None and c.tensor == "W1"}
    assert first.span == pytest.approx(r.crossover, rel=1e-12) and first.crossover == first.span[1]
    assert not first.exact and first.conservative and first.constant == pytest.approx(high.constant())
    assert "between" in str(first)


def test_a_p_eff_above_the_use_count_is_admitted_unless_its_law_bounds_it():
    """P_eff <= T holds only where the input law establishes it (`EffectivePositions.bounded`): two unit-variance uses
    at correlation 0.75 with Gaussian cotangents on their difference have P_eff = 8 at T = 2 by P300 (9) (the
    reviewer's example), read by both; a declared count above T is refused only where its law is declared bounded."""
    v = np.array([1.0, -1.0]) / math.sqrt(2)
    p = gaussian([[1, 0.75], [0.75, 1]], np.outer(v, v))
    assert p.value == pytest.approx(8, rel=1e-10) and not p.bounded
    d = derive_for(head(2), ADAM)
    reads = {r.param: r for r in fw.report(d, ADAM, p, "width", (1, 2), **SIGN)}
    assert all(r.undetermined is None and r.law.count == pytest.approx(8) for r in reads.values())
    first = {c.tensor: c for found in fw.declare(d, ADAM, p, **SIGN).crossovers.values() for c in found
             if c.span is not None}
    assert first.keys() == {"W1", "head"}       # read within the quadrature's error estimate
    assert all(c.span == pytest.approx((c.crossover,) * 2, rel=1e-12) for c in first.values())
    d = derive_for(head(), ADAM)
    for admitted in (declared(200, "a test's", bounded=True), declared(201.0, "a test's")):
        first = {c.tensor: c for found in fw.declare(d, ADAM, admitted, **SIGN).crossovers.values() for c in found
                 if c.exact}
        assert {name: c.crossover for name, c in first.items()} == pytest.approx(
            {name: fw.SignAction(admitted).meeting / fan_in for name, fan_in in (("W1", 32), ("head", 64))}, rel=1e-13)
        assert {c.base[0].base for c in first.values()} == {admitted.value}
    for p_eff in (201.0, math.inf):
        with pytest.raises(DerivationError, match="which its input law bounds it by"):
            fw.declare(d, ADAM, declared(p_eff, "a test's", bounded=True), **SIGN)
        with pytest.raises(DerivationError, match="which its input law bounds it by"):
            fw.report(d, ADAM, declared(p_eff, "a test's", bounded=True), "width", (1, 2), **SIGN)


def test_still_rows_scale_the_action_not_the_meeting():
    """P300 normalises by all m output rows: a row with d'Sd = 0 has a zero gradient and step. One moving and one
    still row: the executed sign step's A^2 = E ||U x_q||^2 / m (seeded draws) is the moving row's law times 1/2,
    within 4 standard errors; without the share (the pooled law alone) it is rejected."""
    s = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])     # uses 1 and 2 identical
    d = np.array([[1.0, 1.0], [0.5, -1.0], [0.7, 0.0]])                    # row 2 on the difference: still
    p = from_kernels(s, d)
    assert p.moving == 0.5
    n, draws = 16, 40000
    rng = np.random.default_rng(0)
    z = rng.normal(size=(draws, 2, n))
    x = np.stack([z[:, 0], z[:, 0], z[:, 1]], axis=1)                       # (draws, T, n) with covariance s
    u = np.sign(np.einsum("tm,btn->bmn", d, x))
    per = np.einsum("bmn,btn->btm", u, x) ** 2                             # (U x_q)_i^2 for each tested use q
    sample = per.sum(2).mean(1) / 2
    se = sample.std() / math.sqrt(draws)
    a = fw.SignAction(p)
    assert abs(sample.mean() - a.action_sq(n)) < 4 * se
    assert abs(sample.mean() - a.action_sq(n) / p.moving) > 20 * se
    assert a.meeting == fw.SignAction(replace(p, moving=1.0)).meeting


def test_a_read_traced_at_one_use_per_step_is_refused_by_both():
    d = derive_for(head(1), ADAM)
    assert not any(c.claim == SIGN_UPDATE_COHERENCE.name for found in d.crossovers.values() for c in found)
    for p_eff in (1, 40.0):
        with pytest.raises(DerivationError, match="one use per step"):
            fw.declare(d, ADAM, declared(p_eff, "a test's declared P_eff"), **SIGN)
        with pytest.raises(DerivationError, match="one use per step"):
            fw.report(d, ADAM, declared(p_eff, "a test's declared P_eff"), "width", (1, 2), **SIGN)


def test_a_mapping_naming_no_sign_read_is_refused_by_both():
    d = derive_for(head(), ADAM)
    p = declared(40.0, "a test's declared P_eff")
    for named in ({"W1": p, "nothing": p}, {"x": p}):
        with pytest.raises(DerivationError, match="no use there has a first-step law"):
            fw.declare(d, ADAM, named, **SIGN)
        with pytest.raises(DerivationError, match="no use there has a first-step law"):
            fw.report(d, ADAM, named, "width", (1, 2), **SIGN)
    with pytest.raises(DerivationError, match="no use there has a first-step law"):
        fw.declare(derive_for(head(), SGD), SGD, {"W1": p})


def test_a_declared_crossover_round_trips_the_rules_json():
    """A law's crossover (exact, bracketed, estimated or undetermined) exports its declared count, ratio, span and
    whether it is a bound through strict JSON; an infinite one (no overlap) as "inf"."""
    d = fw.declare(derive_for(head(), ADAM), ADAM, declared(40.0, "a test's declared P_eff"), **SIGN)
    bracketed = fw.declare(derive_for(head(), ADAM), ADAM,
                           EffectivePositions(0.015, (SIGN_LAW,), 0.005, (0.01, 0.02), approximate=True), **SIGN)
    infinite = {key: tuple(replace(c, crossover=math.inf, span=(math.inf, math.inf),
                                   base=tuple(replace(b, base=math.inf) for b in c.base))
                           if c.exact else c for c in found) for key, found in d.crossovers.items()}
    undetermined = fw.declare(derive_for(scoped("tanh"), ADAM), ADAM, collisions(8, 16, vocab=256), **SIGN)
    assert any(c.span == (0, math.inf) for found in undetermined.crossovers.values() for c in found)
    estimated = fw.declare(derive_for(scoped("norm"), ADAM), ADAM, collisions(8, 16, vocab=256), **SIGN)
    tiny = fw.declare(derive_for(head(), ADAM), ADAM, EffectivePositions(1 / 40, (SIGN_LAW,), 1e-20), **SIGN)
    for e in (estimated, tiny):     # an estimate's interval, and one at a point: neither exact nor conservative
        assert any(c.span is not None and c.crossover is not None and not c.exact and not c.conservative
                   for found in e.crossovers.values() for c in found)
    for e in (d, bracketed, replace(d, crossovers=infinite), undetermined, estimated, tiny):
        data = json.loads(json.dumps(export_rules(e, parameterize(e, ADAM), optimizer=ADAM,
                                                  base_sizes={"width": 32}), allow_nan=False))
        assert load_rules(data).crossovers == e.crossovers


@cache
def dense():
    from experiments.release_models import config, release
    return release(config("llama dense"))


@pytest.mark.slow
def test_the_release_dense_model_reads_the_collision_p_eff_only_where_its_premise_holds():
    """The CPU dense Llama (width 32, vocab 256, 8 x 16 tokens): the token-collision P_eff (inside its certified
    bracket, its estimated error below 1e-8, below the hard count 128) is read only by the matrices whose normed input
    is a lookup of the ids (block 0's Q / K / V, by structure), each stating its premise for its case (a norm between:
    the width-limit one; attention after it: a modulated cotangent) and its step-one crossover the meetings at its
    span's ends (`EffectivePositions.span`, P_eff
    +- its error: not exact, an estimate's and not a bound); every other sign read follows a token-mixing op and is
    undetermined. Only the declared reads' rows before their meeting are crossed at step one; the others' step-one
    crossover is undetermined (crossed at every ratio), each read recorded with why; past step one the derivation's
    crossings; no rule moves."""
    from tests.finite_width_measure import lookup_matrices
    r = dense()
    graph = r.traced.graph
    p = collisions(8, 16, vocab=256)
    lower, upper = p.bracket
    assert lower <= p.inverse <= upper and p.error < 1e-8 * p.inverse and p.value < 8 * 16
    reads = fw.report(r.derivation, ADAM, p, "width", (1, 4, 16, 64), **SIGN)
    params = {op.output.name: op.param.name for op in graph.ops if op.param is not None}
    lookups = set(lookup_matrices(graph))
    assert len(lookups) == 3
    assert {params[x.tensor] for x in reads if x.undetermined is None} == lookups
    mixed = [x for x in reads if x.undetermined is not None]
    assert mixed and all(x.law is None and not x.widths and "token-mixing" in x.undetermined for x in mixed)
    assert all(str(x).endswith(x.undetermined) and x.undetermined.startswith(
        "crossover undetermined: needs a declared joint input/cotangent law") for x in mixed)
    ops = {op.output.name: op for op in graph.ops}
    for x in reads:
        if x.undetermined is None:
            premise = COPIED_READ if copies_only(ops[x.tensor]) else LIMIT_READ
            assert premise is LIMIT_READ and x.law == fw.SignAction(replace(p, stated=tuple(
                y for s in p.stated for y in ((premise, MODULATED_READ) if s == COLLISION_READ else (s,)))))
            low, high = (end.meeting for end in x.law.ends)
            assert x.crossover == pytest.approx((low / x.base_fan_in, high / x.base_fan_in), rel=1e-13)
            assert low < x.law.meeting < high and high / low - 1 < 3 * p.error / p.inverse
            assert [w.side for w in x.widths] == [fw.BEFORE if w.fan_in < low else fw.AFTER for w in x.widths]
    read = fw.declare(r.derivation, ADAM, p, **SIGN)
    assert parameterize(read, ADAM) == parameterize(r.derivation, ADAM)
    laws = [c for found in read.crossovers.values() for c in found if c.span is not None]
    determined = {c for c in laws if c.crossover is not None}
    assert {params[c.tensor] for c in determined} == lookups
    fans = {x.tensor: x.base_fan_in for x in reads}
    for c in determined:        # the meetings at P_eff +- its error, no wider; the point value inside, not exact
        ends = sorted(fw.SignAction(replace(p, inverse=x, error=0.0)).meeting / fans[c.tensor] for x in p.span)
        point = fw.SignAction(replace(p, error=0.0)).meeting / fans[c.tensor]
        assert c.span == pytest.approx(ends, rel=1e-13) and c.span[0] < point < c.span[1] and not c.exact
        assert not c.conservative and c.crossover == c.span[1] and "; estimated at " in str(c)   # no bound: an estimate
    undetermined = {c for c in laws if c.crossover is None}
    assert {c.tensor for c in undetermined} == {x.tensor for x in mixed}
    assert all(c.crossover is None and c.span == (0, math.inf) and "undetermined under" in str(c)
               for c in undetermined)
    crossed = read.crossed_along("width", (1, 4, 16), step=1, tolerance=0.25)
    assert set(crossed) == {key for key, found in read.crossovers.items() if any(c.span is not None for c in found)}
    assert all(c.span is not None for found in crossed.values() for c in found)
    assert read.crossed_along("width", (64, 128), step=1, tolerance=0.25).keys() == {
        key for key, found in read.crossovers.items() if any(c in undetermined for c in found)}
    assert read.crossed_along("width", (1, 4, 16), step=2, tolerance=0.25) == r.derivation.crossed_along(
        "width", (1, 4, 16), step=2, tolerance=0.25)
    (record,) = (s for s in read.stated if s.name == "undetermined finite-width reads")
    assert all(f"{x.tensor}: {x.undetermined}" in record.statement for x in mixed)
    assert all(record in c.under for c in undetermined)
    assert r.derivation.crossed_along("width", (1, 4, 16), step=1, tolerance=0.25) == {}
    deep = next(x.tensor for x in mixed)
    by_read = fw.declare(r.derivation, ADAM, {deep: declared(60.0, "a test's per-read P_eff")}, **SIGN)
    by_span = {c for found in by_read.crossovers.values() for c in found if c.span is not None}
    assert {c.tensor for c in by_span if c.exact} == {deep}
    assert {c.tensor for c in by_span if not c.exact} == {c.tensor for c in laws} - {deep}     # not named: undetermined


SCOPES = ("norm", "tanh", "gelu", "dropout", "position", "segments", "tied", "dense", "linear", "zero table",
          "pretrained table", "gain table", "growing vocab", "unknown vocab", "unknown uses")


def scoped(case: str):
    """ids (one-hot, 256) -> embed -> ``case`` -> W (width) -> head, 8 x 16 = 128 uses per step: the collision law's
    premise holds for W after a norm, not after an activation (odd: not Gaussian, `Primitive.law`; gelu: a mean),
    dropout (fresh masks), an added position embedding, a linear map (coordinates correlated across the fan), a lookup
    of 4-id segments, on a dense input, from a zero-initialised, pretrained or constant (a gain's) table, an id count
    growing or unknown, unknown uses per step, nor for a head tied to the embedding."""
    g = Graph()
    sizes = {"growing vocab": {"base_size": 256, "width": 1}, "gain table": {"base_size": 256, "width": 1},
             "unknown vocab": {}}
    vocab, d = g.dim("vocab", **sizes.get(case, {"base_size": 256})), g.dim("d", width=1, base_size=32)
    ids = g.input("x", d, encoding="dense") if case == "dense" else g.input("ids", vocab)
    if case == "gain table":
        e = g.gain(ids, "embed", (vocab,))
    else:
        e = ids if case == "dense" else g.linear(ids, d, "embed", base_uses=128, zero_init=case == "zero table")
    if case == "pretrained table":
        g.freeze("embed", pretrained=True)
    if case == "linear":
        e = g.linear(e, g.dim("up", width=1, base_size=32), "W_up", base_uses=128)
    elif case in ("tanh", "gelu"):
        e = g.act(e, case, "act")
    elif case == "dropout":
        e = g.dropout(e, name="drop")
    elif case == "position":
        e = g.add(e, g.linear(g.input("pos", g.dim("seq", base_size=16), encoding="position_index"), d, "pos_embed",
                              base_uses=128), "sum")
    elif case == "segments":
        e = g.linear(g.input("segments", g.dim("segment", base_size=4)), d, "seg_embed", base_uses=128)
    h = g.linear(g.norm(e, "ln"), g.dim("ff", width=1, base_size=64), "W",
                 **({} if case == "unknown uses" else {"base_uses": 128}))
    if case == "tied":
        g.loss(g.linear(g.norm(e, "ln_f"), vocab, "head", shared="embed", parameter_transpose=True, base_uses=128))
    else:
        g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=128))
    return g


@pytest.mark.parametrize("case", SCOPES)
def test_the_collision_law_reads_only_a_centred_function_of_one_lookup(case):
    """`EffectivePositions.misses` on synthetic graphs: each case's read is determined or undetermined with the reason
    its structure gives."""
    reads = {x.tensor: x for x in fw.report(derive_for(scoped(case), ADAM), ADAM, collisions(8, 16, vocab=256), "width",
                                            (1, 4), **SIGN)}
    reason = {"norm": None, "tanh": "not Gaussian at init (`Primitive.law` gives 'steady')",
              "gelu": "act is not an odd map", "dropout": "drop reads another position",
              "position": "sum is not an odd map", "segments": "reads 4 ids, not the 256",
              "tied": "built from its own parameter", "dense": "not a function of a one-hot lookup",
              "linear": "W_up starts a new coordinate space", "zero table": "not a fresh i.i.d. draw",
              "pretrained table": "not a fresh i.i.d. draw", "gain table": "not a fresh i.i.d. draw",
              "growing vocab": "grows along an axis", "unknown vocab": "ids at the base build are unknown",
              "unknown uses": "uses per step at the base build are unknown"}[case]
    tensor = "head" if case == "tied" else "W"
    if reason is None:
        assert reads[tensor].undetermined is None and reads[tensor].law is not None
    else:
        assert reason in reads[tensor].undetermined and reads[tensor].law is None


def test_a_table_zeroed_by_the_derivations_init_is_undetermined():
    """`derive`'s init override (`provenance.zero_set`) zeroes the table: the law is not read there."""
    d = derive_for(scoped("norm"), ADAM, init={"embed": "zero"})
    (read,) = (x for x in fw.report(d, ADAM, collisions(8, 16, vocab=256), "width", (1, 4), **SIGN) if x.tensor == "W")
    assert "not a fresh i.i.d. draw" in read.undetermined and read.law is None


def copies_only(op) -> bool:
    """Whether every op between the read ``op`` and the one-hot lookup its input chain starts at copies entries
    (`dependence.Gather`)."""
    t, between = op.inputs[0], []
    while not (len(t.producer.inputs) == 1 and t.producer.inputs[0].encoding == ONE_HOT):
        between.append(t.producer)
        t = t.producer.inputs[0]
    return all(isinstance(primitives.of(o), Gather) for o in between)


@cache
def traced_lookup(normed: bool):
    """ids (256) -> nn.Embedding (width) -> ``normed``: an RMS norm -> W (width -> 2 width) -> head (10), traced at
    8 x 16 tokens."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Lookup(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(256, width)
            self.W = nn.Linear(width, 2 * width, bias=False)
            self.head = nn.Linear(2 * width, 10, bias=False)

        def forward(self, ids):
            e = self.embed(ids)
            return self.head(self.W(F.rms_norm(e, (e.shape[-1],)) if normed else e))
    return tensor_engine.trace(Lookup, lambda m: (torch.randint(0, 256, (8, 16)),), (32, 64), {"ids": "BT"}).graph


@pytest.mark.parametrize("normed", (False, True))
def test_a_collision_read_states_its_own_gaussian_coordinate_premise(normed):
    """Per covered read (`EffectivePositions.at`): exact where every op from the lookup to the read copies entries (the
    raw table), a width-limit approximation, O(1/fan-in), past any other op (a norm); `report` and `declare`'s step-one
    crossovers state that case's premise only, the unbound law both cases' record, a declared law its own."""
    graph = traced_lookup(normed)
    (op,) = (o for o in graph.ops if o.param is not None and o.param.name == "W.weight")
    copied = copies_only(op)
    assert copied != normed             # both cases are exercised
    premise, other = (COPIED_READ, LIMIT_READ) if copied else (LIMIT_READ, COPIED_READ)
    assert ("exact" in premise.name) == copied and ("width-limit approximation, O(1/fan-in)" in premise.name) != copied
    d = derive_for(graph, ADAM)
    p = collisions(8, 16, vocab=256)
    assert COLLISION_READ in p.stated
    (read,) = (x for x in fw.report(d, ADAM, p, "width", (1, 4), **SIGN) if x.tensor == op.output.name)
    assert read.undetermined is None
    stated = read.law.positions.stated
    assert premise in stated and other not in stated and COLLISION_READ not in stated
    assert f"conditional on {premise.name}, token law" in str(read) and other.name not in str(read)
    assert read.law.what == f"P_eff ({COLLISION_READ.name})"        # the count is labelled by the law, not the case
    first = [c for found in fw.declare(d, ADAM, p, **SIGN).crossovers.values() for c in found
             if c.span is not None and c.tensor == op.output.name]
    assert first and all(premise in c.under and other not in c.under and COLLISION_READ not in c.under
                         for c in first)
    assert all(premise.name in str(c) for c in first)
    q = declared(60.0, "a test's declared P_eff")
    assert q.at(graph, op, provenance.zero_set(d)) is q


def after_the_read(case: str):
    """ids (256) -> embed -> norm -> W -> ``case`` -> head, 8 x 16 = 128 uses per step: W's cotangent is the head's
    fixed linear image of the loss gradient ("linear"), or passes a tanh, a norm or a gate by another map of the
    same lookup."""
    g = Graph()
    vocab, d, ff = g.dim("vocab", base_size=256), g.dim("d", width=1, base_size=32), g.dim("ff", width=1, base_size=64)
    e = g.norm(g.linear(g.input("ids", vocab), d, "embed", base_uses=128), "ln")
    h = g.linear(e, ff, "W", base_uses=128)
    if case == "tanh":
        h = g.act(h, "tanh", "act")
    elif case == "norm":
        h = g.norm(h, "ln_f")
    elif case == "gate":
        h = g.mul(h, g.linear(e, ff, "W_gate", base_uses=128), "gated")
    g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=128))
    return g


@cache
def shared_mean():
    return collisions(8, 16, vocab=256, shared=0.05)


@pytest.mark.parametrize("case", ("linear", "tanh", "norm", "gate"))
def test_a_collision_read_states_a_modulated_cotangent_by_structure(case):
    """Per covered read (`EffectivePositions.at`): where an op between its output and the loss is not affine at a
    fixed parameter (an activation, a norm, a gate) the read states the modulated-cotangent approximation beside its
    coordinate premise, with or without a shared mean; behind the head alone it does not. `declare`'s step-one
    crossovers state the same."""
    d = derive_for(after_the_read(case), ADAM)
    for p in (collisions(8, 16, vocab=256), shared_mean()):
        assert MODULATED_READ not in p.stated
        reads = {x.tensor: x for x in fw.report(d, ADAM, p, "width", (1, 4), **SIGN)}
        covered = {"W", "W_gate"} if case == "gate" else {"W"}
        assert {t for t, x in reads.items() if x.undetermined is None} == covered
        first = [c for found in fw.declare(d, ADAM, p, **SIGN).crossovers.values() for c in found
                 if c.span is not None and c.tensor in covered]
        assert {c.tensor for c in first} == covered
        for tensor in covered:
            stated = reads[tensor].law.positions.stated
            assert stated[0] == LIMIT_READ and (stated[1] == MODULATED_READ) == (case != "linear")
            assert (MODULATED_READ in stated) == (MODULATED_READ.name in str(reads[tensor])) == (case != "linear")
        assert all((MODULATED_READ in c.under) == (case != "linear") for c in first)


def test_a_shared_mean_lowers_the_read_crossover_and_moves_no_rule():
    """`declare` and `report` at the shared-mean collision law (rho = 0.05 at 8 x 16 uses of 256 ids): the read's
    P_eff and meeting are below the independent-cotangent ones, its premises say so, and no rule moves."""
    d = derive_for(scoped("norm"), ADAM)
    plain, shared = collisions(8, 16, vocab=256), shared_mean()
    assert shared.value < plain.value and shared.bounded and shared.scope == plain.scope
    reads = [next(x for x in fw.report(d, ADAM, p, "width", (1, 4), **SIGN) if x.tensor == "W")
             for p in (plain, shared)]
    assert all(x.undetermined is None for x in reads)
    assert reads[1].law.meeting < reads[0].law.meeting and reads[1].crossover[1] < reads[0].crossover[0]
    assert "shared cotangent mean" in str(reads[1]) and "shared cotangent mean" not in str(reads[0])
    assert parameterize(fw.declare(d, ADAM, shared, **SIGN), ADAM) == parameterize(d, ADAM)


def test_the_collision_law_is_bound_to_its_trace_shape():
    """A collision P_eff computed for another T or id count is refused for the read, with the shape to trace at."""
    d = derive_for(scoped("norm"), ADAM)
    (read,) = (x for x in fw.report(d, ADAM, collisions(4, 16, vocab=256), "width", (1,), **SIGN) if x.tensor == "W")
    assert "traced at 128 uses per step, not the T = 64" in read.undetermined
    (read,) = (x for x in fw.report(d, ADAM, collisions(8, 16, vocab=255), "width", (1,), **SIGN) if x.tensor == "W")
    assert "reads 256 ids, not the 255" in read.undetermined
    above = collisions(16, 16, vocab=256)            # T = 256 above the trace's 128: the shape, not the use bound
    (read,) = (x for x in fw.report(d, ADAM, above, "width", (1,), **SIGN) if x.tensor == "W")
    assert "traced at 128 uses per step, not the T = 256" in read.undetermined
    first = {c for found in fw.declare(d, ADAM, above, **SIGN).crossovers.values() for c in found
             if c.span is not None}
    assert "W" in {c.tensor for c in first} and {c.crossover for c in first} == {None}


def test_an_uncovered_read_does_not_refuse_the_declaration():
    """A read the law does not cover (the head, past W's new space) is neither bound- nor crossover-checked; with one
    use per step it has no sign crossover, so `declare` records no undetermined read; declared for itself, there is no
    crossover to read, so it is refused."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=256), g.dim("d", width=1, base_size=32)
    e = g.linear(g.input("ids", vocab), d, "embed", base_uses=128)
    h = g.linear(g.norm(e, "ln"), g.dim("ff", width=1, base_size=64), "W", base_uses=128)
    g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=1))
    d_ = derive_for(g, ADAM)
    p = collisions(8, 16, vocab=256)
    reads = {x.tensor: x for x in fw.report(d_, ADAM, p, "width", (1, 4), **SIGN)}
    assert reads["W"].undetermined is None and "new coordinate space" in reads["head"].undetermined
    read = fw.declare(d_, ADAM, p, **SIGN)
    signs = {c.tensor for found in read.crossovers.values() for c in found if c.claim == SIGN_UPDATE_COHERENCE.name}
    assert signs == {"W"} and "undetermined finite-width reads" not in {s.name for s in read.stated}
    with pytest.raises(DerivationError, match="one use per step"):
        fw.declare(d_, ADAM, {"head": declared(40.0, "a test's declared P_eff")}, **SIGN)


def test_a_parameter_with_several_reads_is_undetermined_by_both():
    """A matrix used twice (shared): its step sums both uses' gradients, whose joint law is not declared, so neither
    use's step-one crossover, side nor drift is derived (`report`), nor installed (`declare`)."""
    g = Graph()
    features, d = g.dim("features", width=1, base_size=32), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W_in", base_uses=200)
    h = g.linear(g.act(g.linear(h, d, "A", base_uses=200), "tanh", "t"), d, "B", shared="A", base_uses=200)
    g.loss(g.linear(h, g.dim("vocab", base_size=50), "head", base_uses=200))
    d = derive_for(g, ADAM)
    p = declared(40.0, "a test's declared P_eff")
    reads = {x.tensor: x for x in fw.report(d, ADAM, p, "width", (1, 2), **SIGN)}
    for tensor in ("A", "B"):
        assert "2 uses" in reads[tensor].undetermined and "joint update law" in reads[tensor].undetermined
        assert reads[tensor].law is None and reads[tensor].crossover is None and not reads[tensor].widths
    assert reads["W_in"].undetermined is None and reads["W_in"].widths
    laws = {c for found in fw.declare(d, ADAM, p, **SIGN).crossovers.values() for c in found if c.span is not None}
    assert {c.tensor for c in laws if c.exact} == {"W_in", "head"}
    assert {c.tensor for c in laws if c.crossover is None} == {"A", "B"}


def test_a_tied_read_is_undetermined_when_the_law_misses_its_other_use():
    """W's first use is covered, its second (past gelu) is not: W's step still sums both uses' gradients."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=256), g.dim("d", width=1, base_size=32)
    e = g.norm(g.linear(g.input("ids", vocab), d, "embed", base_uses=128), "ln")
    h1 = g.linear(e, d, "W", base_uses=128)
    h2 = g.linear(g.act(h1, "gelu", "act"), d, "W2", shared="W", base_uses=128)
    g.loss(g.linear(h2, g.dim("out", base_size=10), "head", base_uses=128))
    reads = {x.tensor: x for x in fw.report(derive_for(g, ADAM), ADAM, collisions(8, 16, vocab=256), "width", (1, 4),
                                            **SIGN)}
    assert "2 uses" in reads["W"].undetermined and not reads["W"].widths
    assert "not an odd map" in reads["W2"].undetermined


def two_term(p_eff: float):
    """A^2(n) = C n^2 + V n of the sign limit, in closed form (P300 (8)), and its meeting h = V / C."""
    c, v = C0 / p_eff, 1 - C0 / p_eff
    return (lambda n: c * n * n + v * n), v / c


@pytest.mark.parametrize("fan, axis, held", [({"width": 1, "heads": -1}, "heads", fw.OWN),
                                             ({"width": 1, "heads": Fraction(-1, 2)}, "heads", fw.OWN),
                                             ({"width": 2}, "width", fw.COHERENT),
                                             ({"width": Fraction(1, 2)}, "width", fw.COHERENT)],
                         ids=["rate -1", "rate -1/2", "rate 2", "rate 1/2"])
def test_the_derived_lr_holds_the_term_leading_along_the_axis(fan, axis, held):
    """A fan-in of any rate along the axis: the derived lr holds the term its hard crossover leads with (the own one
    where the fan-in shrinks, so the derived exponent holds before the meeting). The drift, the delivered step, the
    onsets (P300 (14), low side z = n / h) and the declared crossover's constant and slope onset are the closed
    form's, computed here."""
    p, tol, base = 40.0, 0.1, 32
    rate = float(fan[axis])
    d = derive_for(head(fan=fan), ADAM)
    action_sq, h = two_term(p)
    given = declared(p, "a test's declared P_eff")
    ratios = (1, 2, 4, 64)
    (r,) = (x for x in fw.report(d, ADAM, given, axis, ratios, tolerance=tol, **SIGN) if x.tensor == "W1")
    assert r.held == held and r.crossover == pytest.approx(((h / base) ** (1 / rate),) * 2, rel=1e-12)
    lead = (lambda n: C0 / p * n * n) if held == fw.COHERENT else (lambda n: (1 - C0 / p) * n)
    for w in r.widths:
        n = base * w.ratio ** rate
        assert w.fan_in == pytest.approx(n) and w.side == (fw.BEFORE if n < h else fw.AFTER)
        assert w.step == pytest.approx((math.sqrt(action_sq(n) / action_sq(base) * lead(base) / lead(n)),) * 2,
                                       rel=1e-12)
        up, down = (base * (w.ratio * math.exp(e)) ** rate for e in (1e-5, -1e-5))
        holding = -math.log(action_sq(up) / action_sq(down)) / 4e-5        # the slope of the lr that holds the step
        derived = -math.log(lead(up) / lead(down)) / 4e-5
        assert w.lr_drift == pytest.approx((holding - derived,) * 2, abs=1e-7)
        assert w.lr_drift[0] > 0
    assert r.widths[-1].lr_drift[0] < r.widths[0].lr_drift[0]      # the largest ratio is furthest on the held side
    (onsets, _) = r.onsets
    assert abs(math.sqrt(action_sq(onsets.amplitude) / lead(onsets.amplitude)) - 1) == pytest.approx(tol, rel=1e-10)
    assert 1 - math.sqrt(lead(onsets.lr) / action_sq(onsets.lr)) == pytest.approx(tol, rel=1e-10)
    slope = math.log(action_sq(onsets.slope * (1 + 1e-6)) / action_sq(onsets.slope * (1 - 1e-6))) / (4e-6)
    assert abs(slope - float(held)) == pytest.approx(tol, rel=1e-5)
    held_side = (lambda n: n >= h) if held == fw.COHERENT else (lambda n: n <= h)
    assert all(held_side(x) for x in onsets)
    text = str(r)
    assert ("holds the own term, leading up to fan-in" if held == fw.OWN else
            "holds the coherent term, leading from fan-in") in text
    (first,) = {c for found in fw.declare(d, ADAM, given, **SIGN).crossovers.values() for c in found
                if c.exact and (c.tensor, c.axis) == ("W1", axis)}
    assert first.leading == held * Fraction(fan[axis]) and first.crossover == pytest.approx(r.crossover[0], rel=1e-12)
    coherent_over_own = C0 / (1 - C0 / p)
    assert first.constant == pytest.approx(coherent_over_own if held == fw.COHERENT else 1 / coherent_over_own)
    # the slope tolerance along the axis is |rate| times the fan-in's
    assert first.min_ratio(abs(rate) * tol) == pytest.approx((onsets.slope / base) ** (1 / rate), rel=1e-10)


def test_a_depth_tied_read_is_undetermined_by_both():
    """A matrix tied across a stream's L = 4 layers (`Graph.tie_depth`) is one op whose step sums the layers'
    gradients (`ParamGeometry.uses`: 4 x 64 terms): undetermined with that reason, as a shared matrix, also at a base
    depth of 1 (the layers grow along depth); its untied neighbours are read."""
    g = Graph()
    n = g.dim("n", width=1, base_size=32)
    h = g.stream(g.input("x", n, encoding="dense"), "stream", depth=Mono.of(depth=1))
    block = g.linear(g.act(g.linear(g.linear(h, n, "A", base_uses=64), n, "W", base_uses=64), "tanh", "t"), n, "B",
                     base_uses=64)
    g.loss(g.linear(g.residual(h, block, "res"), g.dim("out", base_size=8), "head", base_uses=64))
    g.tie_depth("W")
    g.base_depths["stream"] = 4
    d = derive_for(g, ADAM)
    assert (d.params["W"].geometry.base_uses, d.params["A"].geometry.base_uses) == (256, 64)
    p = declared(40.0, "a test's declared P_eff")
    reads = {x.tensor: x for x in fw.report(d, ADAM, p, "width", (1, 4), **SIGN)}
    assert "at each layer of stream it is tied across (4 at the base build" in reads["W"].undetermined
    assert "joint update law" in reads["W"].undetermined and reads["W"].law is None and not reads["W"].widths
    assert all(reads[name].undetermined is None and reads[name].widths for name in ("A", "B", "head"))
    read = fw.declare(d, ADAM, p, **SIGN)
    laws = {c for found in read.crossovers.values() for c in found if c.span is not None}
    assert {c.tensor for c in laws if c.crossover is None} == {"W"}
    assert {c.tensor for c in laws if c.exact} == {"A", "B", "head"}
    (record,) = (s for s in read.stated if s.name == "undetermined finite-width reads")
    assert f"W: {reads['W'].undetermined}" in record.statement
    g.base_depths["stream"] = 1
    (one,) = (x for x in fw.report(derive_for(g, ADAM), ADAM, p, "width", (1, 4), **SIGN) if x.tensor == "W")
    assert "at each layer of stream it is tied across (1 at the base build" in one.undetermined


@pytest.mark.parametrize("base_uses", (None, 64))
def test_a_read_tied_in_nested_streams_is_undetermined_whatever_its_counts(base_uses):
    """A matrix tied in two streams' blocks: how often its step repeats the use is not derived (`_tied_layers` leaves
    its base count unknown, as the use's own may be), so it is undetermined by structure, not by comparing counts."""
    uses = {} if base_uses is None else {"base_uses": base_uses}
    g = Graph()
    n = g.dim("n", width=1, base_size=32)
    outer = g.stream(g.input("x", n, encoding="dense"), "outer", depth=Mono.of(depth=1))
    inner = g.stream(outer, "inner", depth=Mono.of(depth=1))
    block = g.linear(g.act(g.linear(inner, n, "W", **uses), "tanh", "t"), n, "B", **uses)
    g.loss(g.linear(g.residual(outer, g.residual(inner, block, "ires"), "ores"), g.dim("out", base_size=8), "head",
                    **uses))
    g.tie_depth("W")
    g.base_depths.update(outer=3, inner=4)
    d = derive_for(g, ADAM)
    p = declared(40.0, "a test's declared P_eff")
    (read,) = (x for x in fw.report(d, ADAM, p, "width", (1, 4), **SIGN) if x.tensor == "W")
    assert "depth-tied in several streams' blocks (outer, inner)" in read.undetermined and read.law is None
    assert "joint update law" in read.undetermined


def test_a_tied_read_of_one_input_at_every_layer_is_read():
    """Tied in one stream's block but reading an input computed before it: its gradient is (sum_l delta_l) x^T, one
    layer's terms (`_tied_layers`), so the law reads it."""
    g = Graph()
    n = g.dim("n", width=1, base_size=32)
    x = g.input("x", n, encoding="dense")
    h = g.stream(g.linear(x, n, "E", base_uses=64), "stream", depth=Mono.of(depth=1))
    block = g.linear(g.add(g.act(g.linear(x, n, "W", base_uses=64), "tanh", "t"), h, "sum"), n, "B", base_uses=64)
    g.loss(g.linear(g.residual(h, block, "res"), g.dim("out", base_size=8), "head", base_uses=64))
    g.tie_depth("W")
    g.base_depths["stream"] = 4
    d = derive_for(g, ADAM)
    assert d.params["W"].geometry.base_uses == 64
    reads = {r.tensor: r for r in fw.report(d, ADAM, declared(40.0, "a test's"), "width", (1, 4), **SIGN)}
    assert reads["W"].undetermined is None and reads["W"].widths


def routed_members():
    """ids (256) -> embed -> norm -> W_gate, W_up (4 experts) -> W_down, top-2 routed by W_router, 128 uses per step:
    each member's step sums its share 64 of them."""
    g = Graph()
    vocab, d, ff = g.dim("vocab", base_size=256), g.dim("d", width=1, base_size=32), g.dim("ff", width=1, base_size=64)
    experts, top = g.dim("experts", base_size=4, experts=1), g.dim("topk", base_size=2)
    h = g.linear(g.input("tokens", vocab), d, "embed", base_uses=128)
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "W_router", base_uses=128), "sigmoid", "scores")
    gate = g.act(g.grouped(x, experts, ff, "W_gate", base_uses=128), "silu", "gate")
    y = g.grouped(g.mul(gate, g.grouped(x, experts, ff, "W_up", base_uses=128), "glu"), experts, d, "W_down",
                  base_uses=128)
    h = g.add(h, g.route(scores, y, experts, top, "routed", normalize=True), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed", base_uses=128))
    return g


def test_a_routed_member_is_not_read_at_the_uses_it_does_not_see():
    """A routed member's cotangent is zero at the uses not selecting it: the collision law (equal-variance cotangents
    over all T uses) leaves it undetermined, in `report` and `declare`, while the router's matrix, which every use
    reaches, is read. A bounded law's bound is the uses per step (128), not the member's expected share of them (64):
    each use selects it at most once, and its per-step count varies about the share."""
    d = derive_for(routed_members(), ADAM)
    terms = {b.input: b.base for b in primitives.of(d.graph.tensors["W_gate"].producer).base_counts(
        d.graph.tensors["W_gate"].producer, d.graph)}
    assert (terms["positions"], terms["cap"]) == (128, 64)
    p = collisions(8, 16, vocab=256)
    reads = {x.tensor: x for x in fw.report(d, ADAM, p, "width", (1, 4), **SIGN)}
    for member in ("W_gate", "W_up"):
        assert "routed member" in reads[member].undetermined and "routed share" in reads[member].undetermined
        assert reads[member].law is None and not reads[member].widths
    assert reads["W_router"].undetermined is None and reads["W_router"].widths
    first = {c.tensor: c for found in fw.declare(d, ADAM, p, **SIGN).crossovers.values() for c in found
             if c.span is not None and c.axis == "width"}
    assert first["W_gate"].crossover is None and first["W_up"].crossover is None
    assert first["W_router"].crossover is not None
    def gate(given):
        return next(x for x in fw.report(d, ADAM, {"W_gate": given}, "width", (1,), **SIGN) if x.tensor == "W_gate")
    for p_eff in (64, 65, 120, 128):
        assert gate(declared(p_eff, "a test's", bounded=True)).law.count == p_eff
    with pytest.raises(DerivationError, match=r"exceeds W_gate's uses per step \(batch x positions\) = 128"):
        gate(declared(129, "a test's", bounded=True))
    assert gate(declared(200, "a test's")).undetermined is None     # no bound declared: the user's premise


@pytest.mark.parametrize("uses", (2, 4, 16, 49))
def test_an_identity_gram_reads_p_eff_equal_to_its_uses(uses):
    """S = I has P_eff = T exactly, at the bound its isotropic law proves: its quadrature's rounding does not refuse
    it (the span is clipped at 1/T, the bound compared as 1/P_eff), while a P_eff wholly above the read's terms is."""
    p = gaussian(np.eye(uses))
    assert p.bounded and p.span[0] == 1 / uses == p.bracket[0] and p.span[1] - p.span[0] <= p.error
    assert not p.certified
    (r, _) = fw.report(derive_for(head(uses), ADAM), ADAM, p, "width", (1, 4), **SIGN)
    assert r.undetermined is None and r.law.ends[1].count == pytest.approx(uses, rel=1e-12)
    assert r.law.ends[1].positions.inverse >= 1 / uses
    assert "(P_eff's interval an estimate, its upper end a bound)" in str(r)
    (first,) = {c for found in fw.declare(derive_for(head(uses), ADAM), ADAM, p, **SIGN).crossovers.values()
                for c in found if c.span is not None and c.tensor == "W1"}
    assert first.conservative and not first.exact and first.crossover == first.span[1]     # its end from 1/T: a bound
    assert "(its upper end a bound)" in str(first) and "not an upper bound" not in str(first)
    with pytest.raises(DerivationError, match="which its input law bounds it by"):
        fw.report(derive_for(head(uses - 1), ADAM), ADAM, p, "width", (1, 4), **SIGN)


def test_an_estimated_interval_is_not_presented_as_a_bound():
    """A collision P_eff's quadrature error is an estimate: its step-one crossover is neither exact nor an upper bound
    and says "estimated", with equal formatted ends shown once; `report` says so too. Its span stays in the certified
    bracket. A bracket's ends are bounds (`test_a_bracketed_p_eff_gives_intervals_and_no_side_inside_them`)."""
    p = collisions(8, 16, vocab=256)
    assert p.error > 0 and not p.certified and p.bracket[0] <= p.span[0] < p.span[1] <= p.bracket[1]
    d = derive_for(scoped("norm"), ADAM)
    (first,) = {c for found in fw.declare(d, ADAM, p, **SIGN).crossovers.values() for c in found
                if c.span is not None and c.tensor == "W"}
    assert first.span[0] < first.span[1] and not first.exact and not first.conservative
    low, high = (f"{x:.4g}x" for x in first.span)
    assert low == high and f"; estimated at {low} under" in str(first) and "between" not in str(first)
    assert "not an upper bound" in str(first)
    wide = replace(first, span=(first.span[0] / 2, first.span[1]))
    assert f"; estimated between {first.span[0] / 2:.4g}x and {high} under" in str(wide)
    (read,) = (x for x in fw.report(d, ADAM, p, "width", (1,), **SIGN) if x.tensor == "W")
    assert "(P_eff's interval an estimate, not a bound)" in str(read)
    (exact, _) = fw.report(derive_for(head(), ADAM), ADAM, declared(40.0, "a test's"), "width", (1,), **SIGN)
    assert "an estimate" not in str(exact)


def test_an_estimate_below_one_ulp_is_still_an_estimate():
    """An estimate whose error rounds away (its span a point) is neither certified nor exact: its crossover says
    "estimated at", as `report` says its interval is an estimate; a point bracket is exact."""
    d = derive_for(head(), ADAM)
    tiny = EffectivePositions(1 / 40, (SIGN_LAW,), 1e-20)
    assert tiny.span[0] == tiny.span[1] and not tiny.certified
    (first,) = {c for found in fw.declare(d, ADAM, tiny, **SIGN).crossovers.values() for c in found
                if c.span is not None and c.tensor == "W1"}
    assert first.span[0] == first.span[1] and not first.exact and not first.conservative
    assert "; estimated at " in str(first) and "exact" not in str(first) and "not an upper bound" in str(first)
    (read,) = (x for x in fw.report(d, ADAM, tiny, "width", (1,), **SIGN) if x.tensor == "W1")
    assert "(P_eff's interval an estimate, not a bound)" in str(read)
    point = EffectivePositions(1 / 40, (SIGN_LAW,), 1e-20, (1 / 40, 1 / 40))
    (first,) = {c for found in fw.declare(d, ADAM, point, **SIGN).crossovers.values() for c in found
                if c.span is not None and c.tensor == "W1"}
    assert point.certified and first.exact and first.conservative and "; exact under " in str(first)


def test_an_undetermined_crossover_is_conservative():
    """An undetermined span (0, inf) is crossed at every ratio: it is refused unless marked conservative."""
    d = fw.declare(derive_for(scoped("tanh"), ADAM), ADAM, collisions(8, 16, vocab=256), **SIGN)
    undetermined = next(c for found in d.crossovers.values() for c in found if c.span == (0, math.inf))
    assert undetermined.conservative and undetermined.crossover is None
    with pytest.raises(ValueError, match="undetermined, conservative"):
        replace(undetermined, conservative=False)


@pytest.mark.parametrize("tolerance", (0, 0.5, 0.6, -0.1, math.nan))
def test_report_refuses_a_tolerance_its_onsets_do_not_take(tolerance):
    """P300 (14)'s onsets divide by 1 - 2 tolerance and are positive only for 0 < tolerance < 1/2."""
    with pytest.raises(ValueError, match="0 < tolerance < 1/2"):
        fw.report(derive_for(head(), ADAM), ADAM, declared(40.0, "a test's"), "width", (1, 4), tolerance=tolerance,
                  **SIGN)


def test_a_parameter_kept_on_a_manifold_is_undetermined_by_both():
    """`Sphere(ADAM)` steps by Adam's transform, then projects and retracts: the first-step law (the unconstrained
    step's action) is not derived for it, so each such read is undetermined, not read at the unconstrained law."""
    optimizer = Sphere(ADAM)
    d = derive_for(head(), optimizer)
    assert all(optimizer.manifold_for(r.param, r.geometry) is not None for r in d.params.values())
    p = declared(40.0, "a test's declared P_eff")
    reads = fw.report(d, optimizer, p, "width", (1, 4), **SIGN)
    assert {r.tensor for r in reads} == {"W1", "head"}
    assert all("kept on a manifold" in r.undetermined and r.law is None and not r.widths for r in reads)
    first = {c.tensor: c for found in fw.declare(d, optimizer, p, **SIGN).crossovers.values() for c in found
             if c.span is not None}
    assert first.keys() == {"W1", "head"} and all(c.span == (0, math.inf) for c in first.values())
    assert "manifold" in fw.FIRST_STEP_SIGN_LAW.statement


def test_damping_is_declared_per_read_beside_a_mapping():
    """``damping`` by output name, as the P_eff: each read's law carries its own u; a named read without one is
    refused as an undeclared damping, a name no read has as an unknown read."""
    d = derive_for(head(), ADAM)
    p = declared(40.0, "a test's declared P_eff")
    reads = {x.tensor: x for x in fw.report(d, ADAM, {"W1": p, "head": p}, "width", (1, 2),
                                            damping={"W1": 0.0, "head": 0.5})}
    assert (reads["W1"].law, reads["head"].law) == (fw.SignAction(p), fw.SignAction(p, 0.5))
    assert reads["head"].crossover[0] * 64 == pytest.approx(fw.SignAction(p, 0.5).meeting, rel=1e-12)
    first = {c.tensor: c for found in fw.declare(d, ADAM, p, damping={"W1": 0.0, "head": 0.5}).crossovers.values()
             for c in found if c.exact}
    assert first["head"].constant == pytest.approx(fw.SignAction(p, 0.5).constant(), rel=1e-12)
    assert first["W1"].constant == pytest.approx(fw.SignAction(p).constant(), rel=1e-12) != first["head"].constant
    with pytest.raises(ValueError, match="declare damping=u"):
        fw.report(d, ADAM, p, "width", (1, 2), damping={"W1": 0.0})
    with pytest.raises(DerivationError, match="no use there has a first-step law"):
        fw.report(d, ADAM, p, "width", (1, 2), damping={"W1": 0.0, "head": 0.0, "nothing": 0.0})


def test_a_declared_derivation_is_refused_as_declared():
    d = derive_for(head(), ADAM)
    p = declared(40.0, "a test's declared P_eff")
    read = fw.declare(d, ADAM, p, **SIGN)
    with pytest.raises(DerivationError, match="already carries a first-step law's crossovers"):
        fw.declare(read, ADAM, p, **SIGN)
    with pytest.raises(DerivationError, match="already carries a first-step law's crossovers"):
        fw.report(read, ADAM, p, "width", (1, 2), **SIGN)


def test_a_law_of_another_claim_does_not_read_the_sign_crossovers():
    """The generic paths read the claim of the law the transform returns: a law of a claim with no crossover here is
    refused for it, and the sign crossovers are not rewritten as its own."""
    class Other(fw.SignAction):
        claim = "another claim"

    @dataclass(frozen=True)
    class OtherStep(Elementwise):
        def action_law(self, geometry, declared, damping=None):
            return Other(declared)
    optimizer = Chain(OtherStep(), "other")
    d = derive_for(head(), optimizer)
    assert any(c.claim == SIGN_UPDATE_COHERENCE.name for found in d.crossovers.values() for c in found)
    p = declared(40.0, "a test's declared P_eff")
    with pytest.raises(DerivationError, match="no another claim crossover is recorded"):
        fw.declare(d, optimizer, p)
    with pytest.raises(DerivationError, match="no another claim crossover is recorded"):
        fw.report(d, optimizer, p, "width", (1, 2))


def test_a_declared_crossovers_two_copies_are_probed_once(monkeypatch):
    """`Derivation.crossover_reach`: a crossover's step-one and past-step-one copies read one claim reading, probed
    once, so the declared derivation runs the undeclared one's sweeps and both copies get its reach."""
    calls = []
    probed = solve._probed_rows

    def counted(*args, **kwargs):
        calls.append(1)
        return probed(*args, **kwargs)
    monkeypatch.setattr(solve, "_probed_rows", counted)
    d = derive_for(head(), ADAM)
    plain = d.crossover_reach("width")
    undeclared = len(calls)
    read = fw.declare(d, ADAM, declared(40.0, "a test's declared P_eff"), **SIGN)
    reach = read.crossover_reach("width")
    assert undeclared > 1 and len(calls) == 2 * undeclared
    assert reach.keys() == plain.keys()
    for key, found in plain.items():
        signs = [x for x in found if x.crossover.claim == SIGN_UPDATE_COHERENCE.name]
        copies = [x for x in reach[key] if x.crossover.claim == SIGN_UPDATE_COHERENCE.name]
        assert len(copies) == 2 * len(signs)
        assert {(x.direction, x.coefficient) for x in copies} == {(x.direction, x.coefficient) for x in signs}


def test_effective_positions_is_a_public_module():
    assert "effective_positions" in tensor_engine.__all__ and tensor_engine.effective_positions is effective_positions

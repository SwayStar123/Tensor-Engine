"""`finite_width`: the sign step's finite-width law (P300 (8), (10), (14), (15)) and its reading of a derivation at a
declared P_eff (`declare`, `report`): the meeting, the sides and drifts, the reads the law's premise covers, and that no
rule moves."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import integrate

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, export_rules, load_rules, parameterize
from tensor_engine import finite_width as fw
from tensor_engine.assumptions import Stated
from tensor_engine.calculus import ADAM_MINI, Assignment, Elementwise, SecondMoment
from tensor_engine.claims import SIGN_UPDATE_COHERENCE
from tensor_engine.effective_positions import (SIGN_LAW, EffectivePositions, collisions, declared, from_kernels,
                                             gaussian)
from tensor_engine.errors import DerivationError
from tensor_engine.filter_transforms import AdEMAMix
from tensor_engine.update_norms import Clipped, UnitRMS
from tests import bands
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
        static = SIGN_UPDATE_COHERENCE.term_constants      # 2/pi as an exact enclosure (lo, hi)
        assert all(p * static[1] / float(end) == pytest.approx(h + 1, rel=1e-13)
                   for end in (static[0].lo, static[0].hi))
        assert a.constant == pytest.approx(C0 / (1 - C0 / p), rel=1e-13)
        assert (a.side(h * 0.999), a.side(h), a.deficit(h)) == (fw.BEFORE, fw.AFTER, pytest.approx(0.25))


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
    assert a.deficit(n) == pytest.approx(tol, rel=1e-12)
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
    assert free.meeting == math.inf and free.deficit(10 ** 9) == 0.5 and secant(free, 4, 64) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="damping"):
        law(p, -1.0)


def head(base_uses=200, **counts):
    """features (width, base 32) -> W1 -> d (width, base 64) -> head -> vocab (fixed 50), ``base_uses`` uses per step
    (``counts``: their scale, `Graph.linear`'s ``uses`` / ``positions``)."""
    g = Graph()
    features, d = g.dim("features", width=1, base_size=32), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W1", base_uses=base_uses, **counts)
    g.loss(g.linear(h, g.dim("vocab", base_size=50), "head", base_uses=base_uses, **counts))
    return g


def test_only_an_entrywise_sign_like_transform_has_a_law():
    """`Transform.action_law`: Adam's entrywise step has the sign law at the declared P_eff and damping, which it must
    be given; a row estimator, SGD, Muon, a wrapper not declared a scalar multiple of the inner's
    (`Wrapper.scalar_multiple`) and an input that is not a P_eff have none; a scalar-multiple wrapper keeps the inner's
    where its scalar factors out: fixed given the init, or reading the step's RMS (`Wrapper.scalar_reads_step`) only
    where the law fixes it (the sign limit), not over damped Adam."""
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
    assert found(AdEMAMix()) is None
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
        assert set(a.stated) <= set(first.stated) <= set(read.stated)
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
        # only a read given no P_eff rests on an unlocated crossover by name (`unlocated`)
        named = "rests on W1's lr across its sign-coherence crossover, which is unlocated: P_eff undeclared"
        expected = named if isinstance(given, dict) else None
        assert {fw.unlocated(c, read) for c in first} == {expected}
        assert all((fw.UNDECLARED in c.under) == (expected is not None) for c in first)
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


def test_an_uncertified_estimate_decides_nothing():
    """An estimate standing in for the law's value with no certified interval (one kernel draw, error None; the
    Poissonized collision count, error estimated) has no span: each read's crossover is undetermined in `report`
    (the estimate shown as advisory) and `declare` (crossed at every ratio), not exact at the estimate."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 64))
    kernel = from_kernels(x @ x.T / 64, rng.normal(size=(200, 8)), coordinates=64)
    poisson = collisions(8, 16, vocab=256, targets=[0.7, 0.2, 0.1])
    assert poisson.stated[-1].statement.startswith("approximation: Poisson") and poisson.error is not None
    assert fw.SignAction(poisson).meeting == pytest.approx(math.pi * poisson.value / 2 - 1)    # a reading, no decision
    for q, d, tensor in ((kernel, derive_for(head(), ADAM), "W1"), (poisson, derive_for(scoped("raw"), ADAM), "W")):
        assert not q.certified and q.bracket is None and q.span is None
        (r,) = (x for x in fw.report(d, ADAM, q, "width", (1, 4, 16), **SIGN) if x.tensor == tensor)
        assert r.law is None and not r.widths and "uncertified estimate" in r.undetermined
        assert f"{q.value:.4g} (advisory" in str(r)
        read = fw.declare(d, ADAM, q, **SIGN)
        first = {c for found in read.crossovers.values() for c in found if c.span is not None and c.tensor == tensor}
        assert first and all(c.span == (0, math.inf) for c in first)
        (record,) = (s for s in read.stated if s.name == "undetermined finite-width reads")
        assert f"{tensor}: {r.undetermined}" in record.statement


def test_a_bracketed_p_eff_gives_intervals_and_no_side_inside_them():
    """P_eff known only to a bracket (not `EffectivePositions.certified`): the meeting, crossover, onsets, drift and step
    are intervals over its ends; a fan inside the meeting's interval has no side; `declare` installs the crossover's
    interval, its upper end a bound, not exact."""
    d = derive_for(head(), ADAM)
    p = EffectivePositions(0.015, (SIGN_LAW,), 0.005, (0.01, 0.02), certified=False)
    low, high = (fw.SignAction(declared(x, "an end")) for x in (50.0, 100.0))
    assert [e.meeting for e in fw.SignAction(p).ends] == pytest.approx([low.meeting, high.meeting], rel=1e-12)
    with pytest.raises(ValueError, match="only to its bracket"):
        fw.SignAction(p).meeting
    (r,) = (x for x in fw.report(d, ADAM, p, "width", (1, 2, 4, 8), **SIGN) if x.param == "W1")
    assert r.crossover == pytest.approx((low.meeting / 32, high.meeting / 32), rel=1e-12)
    assert r.onsets[0].lr == pytest.approx(low.onsets(0.1).lr) and r.onsets[1].lr == pytest.approx(high.onsets(0.1).lr)
    assert [w.side for w in r.widths] == [fw.BEFORE, fw.BEFORE, fw.UNDETERMINED_SIDE, fw.AFTER]
    inside = r.widths[2]
    assert inside.lr_drift == pytest.approx((low.deficit(128), high.deficit(128)), rel=1e-12)
    assert inside.step == pytest.approx(tuple(sorted((low.delivered(128, 32), high.delivered(128, 32)))), rel=1e-12)
    assert "undetermined side" in str(r) and f"{low.meeting:.4g} to {high.meeting:.4g}" in str(r)
    read = fw.declare(d, ADAM, p, **SIGN)
    (first,) = {c for found in read.crossovers.values() for c in found if c.span is not None and c.tensor == "W1"}
    assert first.span == pytest.approx(r.crossover, rel=1e-12) and first.crossover == first.span[1]
    assert not first.exact and first.conservative and first.constant == pytest.approx(high.constant)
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
    assert {c.tensor for found in fw.declare(d, ADAM, p, **SIGN).crossovers.values() for c in found if c.exact} == {
        "W1", "head"}
    d = derive_for(head(), ADAM)
    assert fw.declare(d, ADAM, declared(200, "a test's", bounded=True), **SIGN).crossovers != d.crossovers
    assert fw.declare(d, ADAM, declared(201.0, "a test's"), **SIGN).crossovers != d.crossovers
    for p_eff in (201.0, math.inf):
        with pytest.raises(DerivationError, match="which its input law bounds it by"):
            fw.declare(d, ADAM, declared(p_eff, "a test's", bounded=True), **SIGN)
        with pytest.raises(DerivationError, match="which its input law bounds it by"):
            fw.report(d, ADAM, declared(p_eff, "a test's", bounded=True), "width", (1, 2), **SIGN)


def test_still_rows_scale_the_action_not_the_meeting():
    """P300 normalises by all m output rows: a row with d'Sd = 0 has a zero gradient and step. One moving and one
    still row: the executed sign step's A^2 = E ||U x_q||^2 / m (seeded draws) is the moving row's law times 1/2,
    within its t band; without the share (the pooled law alone) it is rejected."""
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
    se = sample.std(ddof=1) / math.sqrt(draws)
    a = fw.SignAction(p)
    assert abs(sample.mean() - a.action_sq(n)) < bands.mean(sample)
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


def test_an_empty_mapping_leaves_every_sign_read_undetermined():
    """No read declared: each sign read's step-one crossover is undetermined in both, with why; no refusal."""
    d = derive_for(head(), ADAM)
    reads = fw.report(d, ADAM, {}, "width", (1, 2), **SIGN)
    assert {x.tensor for x in reads} == {"W1", "head"}
    assert all(x.law is None and x.undetermined == "crossover undetermined: no input law is declared for it"
               for x in reads)
    read = fw.declare(d, ADAM, {}, **SIGN)
    first = {c for found in read.crossovers.values() for c in found if c.span is not None}
    assert {c.tensor for c in first} == {"W1", "head"} and all(c.span == (0, math.inf) for c in first)
    (record,) = (s for s in read.stated if s.name == "undetermined finite-width reads")
    assert all(f"{x.tensor}: {x.undetermined}" in record.statement for x in reads)


def test_declare_records_the_supplied_damping():
    """The first-step law `declare` attaches states the declared u, as `report` prints it."""
    d = derive_for(head(), ADAM)
    for u in (0.0, 0.5):
        read = fw.declare(d, ADAM, declared(40.0, "a test's declared P_eff"), damping=u)
        first = {c for found in read.crossovers.values() for c in found if c.exact}
        assert first and all(Stated("declared damping", f"u = {u:g}") in c.under for c in first)
        assert all(fw.FIRST_STEP_SIGN_LAW in c.under for c in first)
        (r,) = (x for x in fw.report(d, ADAM, declared(40.0, "x"), "width", (1,), damping=u) if x.tensor == "W1")
        assert f"damping u = {u:g}" in str(r)


def test_a_declared_crossover_round_trips_the_rules_json():
    """A law's crossover (exact, bracketed or undetermined) exports its declared count, ratio and span through strict
    JSON; an infinite one (no overlap) as "inf"."""
    d = fw.declare(derive_for(head(), ADAM), ADAM, declared(40.0, "a test's declared P_eff"), **SIGN)
    bracketed = fw.declare(derive_for(head(), ADAM), ADAM,
                           EffectivePositions(0.015, (SIGN_LAW,), 0.005, (0.01, 0.02), certified=False), **SIGN)
    infinite = {key: tuple(replace(c, crossover=math.inf, span=(math.inf, math.inf),
                                   base=tuple(replace(b, base=math.inf) for b in c.base))
                           if c.exact else c for c in found) for key, found in d.crossovers.items()}
    undetermined = fw.declare(derive_for(scoped("tanh"), ADAM), ADAM, collisions(8, 16, vocab=256), **SIGN)
    assert any(c.span == (0, math.inf) for found in undetermined.crossovers.values() for c in found)
    for e in (d, bracketed, replace(d, crossovers=infinite), undetermined):
        data = json.loads(json.dumps(export_rules(e, parameterize(e, ADAM), optimizer=ADAM,
                                                  base_sizes={"width": 32}), allow_nan=False))
        assert load_rules(data).crossovers == e.crossovers


@cache
def dense():
    from experiments.release_models import release
    return release("llama dense", cpu=True)


def test_the_release_dense_model_places_no_collision_meeting_at_a_finite_width():
    """The CPU dense Llama (width 32, vocab 256, 8 x 16 tokens): block 0's Q / K / V read their lookup through an
    RMSNorm, so a certified collision P_eff covers them only as the width limit; every other sign read follows a
    token-mixing op. Every read's step-one crossover is undetermined (crossed at every ratio), each recorded with why;
    past step one the derivation's crossings; no rule moves; a per-read declared P_eff past a non-linear map (every
    read here) places nothing (`effective_positions._curved`)."""
    from tests.finite_width_measure import lookup_matrices
    r = dense()
    graph = r.traced.graph
    p = collisions(8, 16, vocab=256)
    reads = fw.report(r.derivation, ADAM, p, "width", (1, 4, 16, 64), **SIGN)
    params = {op.output.name: op.param.name for op in graph.ops if op.param is not None}
    lookups = set(lookup_matrices(graph))
    assert len(lookups) == 3
    assert all(x.law is None and not x.widths and str(x).endswith(x.undetermined) and x.undetermined.startswith(
        "crossover undetermined: ") for x in reads)
    assert {params[x.tensor] for x in reads if "Gaussian only in the width limit past" in x.undetermined} == lookups
    assert all("token-mixing" in x.undetermined for x in reads if params[x.tensor] not in lookups)
    read = fw.declare(r.derivation, ADAM, p, **SIGN)
    assert parameterize(read, ADAM) == parameterize(r.derivation, ADAM)
    laws = [c for found in read.crossovers.values() for c in found if c.span is not None]
    assert {c.tensor for c in laws} == {x.tensor for x in reads} and not any(c.exact for c in laws)
    assert all(c.crossover is None and c.span == (0, math.inf) and "undetermined under" in str(c) for c in laws)
    crossed = read.crossed_along("width", (1, 4, 16), step=1, tolerance=0.25)
    assert set(crossed) == {key for key, found in read.crossovers.items() if any(c.span is not None for c in found)}
    assert read.crossed_along("width", (1, 4, 16), step=2, tolerance=0.25) == r.derivation.crossed_along(
        "width", (1, 4, 16), step=2, tolerance=0.25)
    (record,) = (s for s in read.stated if s.name == "undetermined finite-width reads")
    assert all(f"{x.tensor}: {x.undetermined}" in record.statement for x in reads)
    assert r.derivation.crossed_along("width", (1, 4, 16), step=1, tolerance=0.25) == {}
    deep = next(x.tensor for x in reads if params[x.tensor] not in lookups)
    by_read = fw.declare(r.derivation, ADAM, {deep: declared(60.0, "a test's per-read P_eff")}, **SIGN)
    by_span = {c for found in by_read.crossovers.values() for c in found if c.span is not None}
    assert {c.tensor for c in by_span} == {c.tensor for c in laws}
    assert all(c.crossover is None and c.span == (0, math.inf) for c in by_span)


SCOPES = ("raw", "norm", "tanh", "gelu", "dropout", "position", "segments", "tied", "dense", "linear", "zero table",
          "pretrained table", "gain table", "growing vocab", "unknown vocab", "unknown uses", "copied heads",
          "heads table")


def scoped(case: str):
    """ids (one-hot, 256) -> embed -> ``case`` -> norm (not for "raw") -> W (width) -> head, 8 x 16 = 128 uses per step:
    the collision law's premise holds for W on the raw table at every width, after a norm only as the width limit
    (`effective_positions._limited`), not after an activation (odd: not Gaussian, `Primitive.law`; gelu: a mean),
    dropout (fresh masks), an added position embedding, a linear map (coordinates correlated across the fan), a lookup
    of 4-id segments, on a dense input, from a zero-initialised, pretrained or constant (a gain's) table, an id count
    growing or unknown, unknown uses per step, for a head tied to the embedding, the lookup copied into 2 fixed heads
    W reads at each, nor a table over 2 heads W reads at each (256 uses per step of 128 ids)."""
    g = Graph()
    sizes = {"growing vocab": {"base_size": 256, "width": 1}, "gain table": {"base_size": 256, "width": 1},
             "unknown vocab": {}}
    vocab, d = g.dim("vocab", **sizes.get(case, {"base_size": 256})), g.dim("d", width=1, base_size=32)
    ids = g.input("x", d, encoding="dense") if case == "dense" else g.input("ids", vocab)
    if case == "gain table":
        e = g.gain(ids, "embed", (vocab,))
    else:
        e = ids if case == "dense" else g.linear(ids, (g.dim("h", base_size=2), d) if case == "heads table" else d,
                                                 "embed", base_uses=128, zero_init=case == "zero table")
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
    elif case == "copied heads":
        e = g.expand(e, (g.dim("h", base_size=2), d), "copied", new=(0,))
    h = g.linear(e if case == "raw" else g.norm(e, "ln"), g.dim("ff", width=1, base_size=64), "W",
                 **({} if case == "unknown uses" else {"base_uses": 128}),
                 **({"over": (d,)} if case in ("copied heads", "heads table") else {}))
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
    reason = {"raw": None, "norm": "Gaussian only in the width limit past ln",
              "tanh": "not Gaussian at init (`Primitive.law` gives 'steady')",
              "gelu": "act is not an odd map", "dropout": "drop reads another position",
              "position": "sum is not an odd map", "segments": "reads 4 ids, not the 256",
              "tied": "built from its own parameter", "dense": "not a function of a one-hot lookup",
              "linear": "W_up starts a new coordinate space", "zero table": "not a fresh i.i.d. draw",
              "pretrained table": "not a fresh i.i.d. draw", "gain table": "not a fresh i.i.d. draw",
              "growing vocab": "grows along an axis", "unknown vocab": "ids at the base build are unknown",
              "unknown uses": "uses per step at the base build are unknown", "copied heads": "copied is not an odd map",
              "heads table": "traced at 256 uses per step, not the T = 128"}[case]
    tensor = "head" if case == "tied" else "W"
    if reason is None:
        assert reads[tensor].undetermined is None and reads[tensor].law is not None
    else:
        assert reason in reads[tensor].undetermined and reads[tensor].law is None


def test_a_table_zeroed_by_the_derivations_init_is_undetermined():
    """`derive`'s init override (`provenance.zero_set`) zeroes the table: the law is not read there."""
    d = derive_for(scoped("raw"), ADAM, init={"embed": "zero"})
    (read,) = (x for x in fw.report(d, ADAM, collisions(8, 16, vocab=256), "width", (1, 4), **SIGN) if x.tensor == "W")
    assert "not a fresh i.i.d. draw" in read.undetermined and read.law is None


def test_the_collision_law_is_bound_to_its_trace_shape():
    """A collision P_eff computed for another T or id count is refused for the read, with the shape to trace at."""
    d = derive_for(scoped("raw"), ADAM)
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
    """A read the law does not cover (the head, past W's new space) is neither bound- nor crossover-checked, only
    recorded; declared for itself, its one use per step records no crossover to read, so it is refused."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=256), g.dim("d", width=1, base_size=32)
    e = g.linear(g.input("ids", vocab), d, "embed", base_uses=128)
    h = g.linear(e, g.dim("ff", width=1, base_size=64), "W", base_uses=128)
    g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=1))
    d_ = derive_for(g, ADAM)
    p = collisions(8, 16, vocab=256)
    reads = {x.tensor: x for x in fw.report(d_, ADAM, p, "width", (1, 4), **SIGN)}
    assert reads["W"].undetermined is None and "new coordinate space" in reads["head"].undetermined
    (record,) = (s for s in fw.declare(d_, ADAM, p, **SIGN).stated if s.name == "undetermined finite-width reads")
    assert f"head: {reads['head'].undetermined}" in record.statement
    with pytest.raises(DerivationError, match="one use per step"):
        fw.declare(d_, ADAM, {"head": declared(40.0, "a test's declared P_eff")}, **SIGN)


@pytest.mark.parametrize("case", ["raw", "scale", "dropout", "rope", "tanh"])
def test_a_declared_law_passes_only_a_fixed_linear_scalar_map(case):
    """A dense Gaussian input read through ``case`` before W: a fixed multiplier keeps it Gaussian with independent
    coordinates, so a declared P_eff places W's meeting; dropout (random masks), a rotation (pairs coordinates) and an
    activation stop at the op (`effective_positions._curved`)."""
    g = Graph()
    d = g.dim("d", width=1, base_size=32)
    x = g.input("x", d, encoding="dense")
    maps = {"raw": lambda: x, "scale": lambda: g.scale(x, Mono(), "map", base_factor=2.0),
            "dropout": lambda: g.dropout(x, name="map"), "rope": lambda: g.rope(x, "map", over=d),
            "tanh": lambda: g.act(x, "tanh", "map")}
    h = g.linear(maps[case](), g.dim("ff", width=1, base_size=64), "W", base_uses=128)
    g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=128))
    reads = {x.tensor: x for x in fw.report(derive_for(g, ADAM), ADAM, declared(40.0, "a test's declared P_eff"),
                                            "width", (1, 4), **SIGN)}
    if case in ("raw", "scale"):
        assert reads["W"].undetermined is None and reads["W"].widths
    else:
        assert "past map" in reads["W"].undetermined and not reads["W"].widths


def test_a_parameter_with_several_reads_is_undetermined_by_both():
    """A matrix used twice (shared): its step sums both uses' gradients, whose joint law is not declared, so neither
    use's step-one crossover, side nor drift is derived (`report`), nor installed (`declare`). The head reads A (A h):
    not Gaussian given A h at a finite width (`effective_positions._curved`), undetermined too."""
    g = Graph()
    features, d = g.dim("features", width=1, base_size=32), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W_in", base_uses=200)
    h = g.linear(g.linear(h, d, "A", base_uses=200), d, "B", shared="A", base_uses=200)
    g.loss(g.linear(h, g.dim("vocab", base_size=50), "head", base_uses=200))
    d = derive_for(g, ADAM)
    p = declared(40.0, "a test's declared P_eff")
    reads = {x.tensor: x for x in fw.report(d, ADAM, p, "width", (1, 2), **SIGN)}
    for tensor in ("A", "B"):
        assert "2 uses" in reads[tensor].undetermined and "joint update law" in reads[tensor].undetermined
        assert reads[tensor].law is None and reads[tensor].crossover is None and not reads[tensor].widths
    assert reads["W_in"].undetermined is None and reads["W_in"].widths
    laws = {c for found in fw.declare(d, ADAM, p, **SIGN).crossovers.values() for c in found if c.span is not None}
    assert {c.tensor for c in laws if c.exact} == {"W_in"}
    assert {c.tensor for c in laws if c.crossover is None} == {"A", "B", "head"}
    assert "Gaussian only in the width limit past B" in reads["head"].undetermined


def test_a_tied_read_is_undetermined_when_the_law_misses_its_other_use():
    """W's first use is covered, its second (past gelu) is not: W's step still sums both uses' gradients."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=256), g.dim("d", width=1, base_size=32)
    e = g.linear(g.input("ids", vocab), d, "embed", base_uses=128)
    h1 = g.linear(e, d, "W", base_uses=128)
    h2 = g.linear(g.act(h1, "gelu", "act"), d, "W2", shared="W", base_uses=128)
    g.loss(g.linear(h2, g.dim("out", base_size=10), "head", base_uses=128))
    reads = {x.tensor: x for x in fw.report(derive_for(g, ADAM), ADAM, collisions(8, 16, vocab=256), "width", (1, 4),
                                            **SIGN)}
    assert "2 uses" in reads["W"].undetermined and not reads["W"].widths
    assert "not an odd map" in reads["W2"].undetermined


def test_a_declared_copy_reads_its_own_crossovers_at_the_first_step():
    """A copy's first-step reading (`validate.first_step_reading`, memoised on the derivation) carries its own
    crossovers: declared and undeclared copies of one derivation never share a memoised reading."""
    from tensor_engine.validate import first_step_reading
    d = derive_for(head(), ADAM)
    located = fw.declare(d, ADAM, declared(40.0, "a test's declared P_eff"), **SIGN)
    unlocated = fw.declare(d, ADAM, {}, **SIGN)

    def spans(copy):
        return {c.span for cs in first_step_reading(copy, ADAM)[1].crossovers.values() for c in cs if c.span}
    assert (0.0, math.inf) not in spans(located)
    assert spans(unlocated) == {(0.0, math.inf)}


UNIFORM_32 = (1 / 32,) * 32


def test_counted_derives_each_reads_p_eff_from_its_structure():
    """A traced MoE (`tests.test_frontend_moe`, ids uniform over 32, 8 tokens per step). The router, whose input is the
    embedding's row, gets the exact collision count only under declared white cotangents and declared token and target
    laws, else `ceiling`'s bracket at a declared token law ([1/T, 1] without one: `DataLaw()` declares none), the count
    `conditional`. The experts (2 of 4) and the head, whose inputs read the ids through a route, get P_eff >= 1 only,
    the interval up to `routed`'s count deciding under declared isotropy: isotropic cotangents, or, for the head (every
    use: a fixed count), white ones at a declared uniform target law; the routed experts' cap also needs their energy
    independent of their count, which white cotangents leave open. Past a non-linear map (down, head) the bound holds
    only in the width limit (`effective_positions._curved`)."""
    from tensor_engine.assumptions import DataLaw
    from tensor_engine.effective_positions import ISOTROPIC_COTANGENTS, WHITE_COTANGENTS, ceiling, routed
    from tests.test_frontend_moe import TOKENS, _trace
    d = derive_for(_trace(dispatch="scattered", normalize=False, softmax=True).graph, ADAM)
    tokens = math.prod(TOKENS(None)[0].shape)
    exact = collisions(1, tokens, vocab=32).inverse
    upper = {"up": routed(tokens, 2 / 4).inverse, "down": routed(tokens, 2 / 4).inverse,
             "head.weight": 1 / tokens}
    full = DataLaw(tokens=UNIFORM_32, targets=UNIFORM_32, tokens_of="embed_ids")
    for data in (None, DataLaw(), full):
        for cotangents in (None, ISOTROPIC_COTANGENTS, WHITE_COTANGENTS):
            found = fw.counted(d, data, cotangents)
            assert set(found) == {"router.weight", *upper}
            router = found.pop("router.weight")
            if data is full and cotangents is WHITE_COTANGENTS:
                assert router.certified and router.inverse == exact < 1 - 1e-9 and router.conditional is None
            else:
                bracket = ceiling(1, tokens, vocab=32).span if data is full else (1 / tokens, 1.0)
                assert router.span == bracket and router.span[0] < exact < router.span[1]
                assert router.conditional.certified and router.conditional.inverse == exact
            for name, law in found.items():
                assert not law.certified and law.stated[0].name == "correlated uses", name
                white = cotangents is WHITE_COTANGENTS and data is full and name == "head.weight"
                if (cotangents is ISOTROPIC_COTANGENTS or white) and name == "up":
                    assert law.span == (upper[name], 1.0) and law.bounded and law.conditional is None
                    assert ISOTROPIC_COTANGENTS in law.stated
                elif cotangents is ISOTROPIC_COTANGENTS or white:            # past the expert's activation
                    assert law.limit and law.span is None and law.bracket == (upper[name], 1.0)
                    assert ISOTROPIC_COTANGENTS in law.stated
                else:
                    assert law.limit is (name != "up") and law.bracket == (0.0, 1.0) and not law.bounded
                    assert law.conditional.span == (upper[name], 1.0)


def test_counted_reads_the_declared_token_law():
    """The router's collision count at a declared Zipf token law is `collisions`' at that law (below the uniform's). A
    token law of the wrong size is refused, and so is one naming no input (`DataLaw.tokens_of`); a named input without
    a law, or a lookup of another input, gets no token law ([1/T, 1]); two tables of the named input share it. Filled
    targets (`DataLaw.from_counts`) declare no target law; isotropy declared against a declared skewed one is
    refused."""
    from tensor_engine.assumptions import DataLaw
    from tensor_engine.effective_positions import ISOTROPIC_COTANGENTS, WHITE_COTANGENTS, ceiling
    from tests.test_frontend_moe import TOKENS, _trace
    d = derive_for(_trace(dispatch="scattered", normalize=False, softmax=True).graph, ADAM)
    tokens = math.prod(TOKENS(None)[0].shape)
    zipf = 1 / np.arange(1, 33)
    data = DataLaw(tokens=tuple(float(p) for p in zipf / zipf.sum()), targets=UNIFORM_32, tokens_of="embed_ids")
    router = fw.counted(d, data, WHITE_COTANGENTS)["router.weight"]
    assert router.inverse == collisions(1, tokens, list(data.tokens)).inverse > collisions(1, tokens, vocab=32).inverse
    with pytest.raises(DerivationError, match="DataLaw.tokens has 31 entries for the 32 ids"):
        fw.counted(d, DataLaw(tokens=(1 / 31,) * 31, tokens_of="embed_ids"))
    with pytest.raises(DerivationError, match="names no input"):
        fw.counted(d, DataLaw(tokens=data.tokens))
    with pytest.raises(DerivationError, match="isotropic cotangents declared against the declared skewed target law"):
        fw.counted(d, DataLaw.zipf(32), ISOTROPIC_COTANGENTS)
    assert fw.counted(d, DataLaw(tokens_of="embed_ids", targets=UNIFORM_32), WHITE_COTANGENTS)[
        "router.weight"].span == (1 / tokens, 1.0)
    filled = replace(DataLaw.from_counts(tokens=range(1, 33)), tokens_of="embed_ids")
    found = fw.counted(d, filled, ISOTROPIC_COTANGENTS)        # its skewed targets are filled, not declared
    assert not found["router.weight"].certified and found["router.weight"].conditional.certified
    assert not fw.counted(d, filled, WHITE_COTANGENTS)["router.weight"].certified
    uniform = DataLaw(tokens=(1 / 256,) * 256, tokens_of="ids_a")
    one, two = (fw.counted(derive_for(two_lookups(shared), ADAM), uniform) for shared in (True, False))
    assert one["W_a"].span == one["W_b"].span == two["W_a"].span == ceiling(1, 128, uniform.tokens).span
    assert two["W_b"].span == (1 / 128, 1.0)


def two_lookups(shared: bool) -> Graph:
    """Two 256-id tables, each read raw by W_a / W_b (128 uses per step), summed into a head; the tables read one token
    input if ``shared``, else one each."""
    g = Graph()
    d, ff = g.dim("d", width=1, base_size=32), g.dim("ff", width=1, base_size=64)
    vocab = g.dim("vocab", base_size=256)
    one = g.input("ids_a", vocab)
    tables = [g.linear(one if shared or k == "a" else g.input("ids_b", vocab), d, f"embed_{k}", base_uses=128)
              for k in "ab"]
    reads = [g.linear(e, ff, f"W_{k}", base_uses=128) for e, k in zip(tables, "ab")]
    g.loss(g.linear(g.add(*reads, "sum"), g.dim("out", base_size=10), "head", base_uses=128))
    return g


def test_the_dense_llamas_block_zero_qkv_read_t_with_distinct_ids_and_their_collisions_without():
    """The CPU dense Llama (256 ids, T = 128): block 0's Q / K / V read an RMSNorm of a lookup of the ids. Drawn
    distinct per step (`DataLaw.distinct`) their count is T, drawn i.i.d. the collision count, but past the norm (not
    linear in its input) each only as the width limit: no span (`effective_positions._limited`), the cotangent premise
    recorded as not established (attention downstream). The reads past attention are unchanged either way."""
    from tensor_engine.assumptions import DataLaw
    from tensor_engine.effective_positions import WHITE_COTANGENTS
    d = dense().derivation
    qkv = [f"blocks.0.mixer.w{k}.weight" for k in "qkv"]
    iid = DataLaw(tokens=(1 / 256,) * 256, tokens_of="tok_ids")
    distinct = DataLaw(tokens_of="tok_ids", distinct=True)
    skewed = replace(distinct, targets=(0.7,) + (0.3 / 255,) * 255)
    with_repeats, without = fw.counted(d, iid), fw.counted(d, distinct)
    for name in qkv:
        for law in (without[name], fw.counted(d, skewed, WHITE_COTANGENTS)[name]):
            assert law.span is None and law.limit and law.value == 128 and law.stated[0].name == "distinct-id read"
            assert {"cotangent premise not established", "width-limit input"} <= {s.name for s in law.stated}
        assert with_repeats[name].span is None and with_repeats[name].limit
        assert with_repeats[name].stated[0].name == "token-collision read"
    assert {n: law.span for n, law in without.items() if n not in qkv} == {
        n: law.span for n, law in with_repeats.items() if n not in qkv}


def test_an_id_law_past_a_norm_is_the_width_limits_count():
    """Two distinct rows at fan 2 through an RMSNorm (eps 0: rows on the circle of radius sqrt 2), cotangent (1, 1):
    the uses' mean squared sign response is 2 (quadrature over both angles); raw Gaussian rows give 2 + 2/pi
    (quadrature), the sign law at P_eff = T = 2. So past a norm (not linear in its input) distinct ids' T and the
    collision count are limits, no span (`effective_positions._limited`); on the raw table T is exact."""
    from tensor_engine.assumptions import DataLaw
    from tensor_engine.effective_positions import WHITE_COTANGENTS
    angle = (np.arange(2000) + 0.5) * 2 * np.pi / 2000
    rows = np.sqrt(2) * np.stack([np.cos(angle), np.sin(angle)], -1)
    first, second = rows[:, None, :], rows[None, :, :]
    sign = np.sign(first + second)
    assert ((sign * first).sum(-1) ** 2 + (sign * second).sum(-1) ** 2).mean() / 2 == pytest.approx(2, abs=1e-3)
    # raw Gaussian rows: independent coordinates, so E[(s . x)^2] = 2 + 2 E[sign(a + b) a]^2 over a, b ~ N(0, 1)
    a = np.linspace(-9, 9, 3001)
    weight = np.exp(-(a[:, None] ** 2 + a[None, :] ** 2) / 2) * (a[1] - a[0]) ** 2 / (2 * np.pi)
    paired = (weight * np.sign(a[:, None] + a[None, :]) * a[:, None]).sum()
    assert 2 + 2 * paired ** 2 == pytest.approx(fw.SignAction(declared(2.0, "T")).action_sq(2.0), abs=1e-3)
    distinct = DataLaw(tokens_of="ids", distinct=True)
    white = DataLaw(tokens=(1 / 256,) * 256, targets=(0.1,) * 10, tokens_of="ids")
    normed = derive_for(scoped("norm"), ADAM)
    for read in (fw.counted(normed, distinct)["W"], fw.counted(normed, white, cotangents=WHITE_COTANGENTS)["W"]):
        assert read.limit and read.span is None and not read.bounded
        assert "width-limit input" in {s.name for s in read.stated}
    assert fw.counted(normed, distinct)["W"].value == 128
    raw = fw.counted(derive_for(scoped("raw"), ADAM), distinct)["W"]
    assert raw.span == (1 / 128, 1 / 128) and not raw.limit
    whys = {op.output.name: why for op, _, _, why in fw._laws(normed, ADAM, fw.counted(normed, distinct),
                                                               {"damping": 0.0})}
    assert "is 128, the asymptotic count along the ray" in whys["W"]


def test_a_declared_or_dense_law_past_a_norm_places_no_meeting_at_a_finite_width():
    """Two independent Gaussian rows through an RMSNorm (eps 0) at fan 2, cotangent (1, 1): covariance count 2, response
    2, the sign law's 2 + 2/pi only as the width limit (quadratures: `test_an_id_law_past_a_norm_is_the_width_limits_
    count`). So past a norm a declared count decides nothing: past a normed lookup (Gaussian in the limit) it is the
    limit's, past a normed dense input (not Gaussian even there, `Primitive.law`) the sign law is not derived; the dense
    read's bracket is a limit. On the raw input both hold at every width."""
    from tests.plants.refusals_13 import _dense, _op
    lookup, dense, raw = derive_for(scoped("norm"), ADAM), derive_for(scoped("dense"), ADAM), _dense(None)
    read = fw.counted(dense)["W"]
    assert read.limit and read.span is None and read.bracket == (0.0, 1.0)
    assert not fw.counted(raw)["W"].limit and fw.counted(raw)["W"].span == (0.0, 1.0)
    given = {"W": declared(2.0, "T")}
    for d, why in ((lookup, "Gaussian only in the width limit past ln"), (dense, "past ln is not Gaussian at init")):
        assert why in given["W"].misses(d.graph, _op(d, "W"), {})
        assert why in {op.output.name: w for op, _, _, w in fw._laws(d, ADAM, given, {"damping": 0.0})}["W"]
    assert given["W"].misses(raw.graph, _op(raw, "W"), {}) is None


def test_a_limit_bracket_reaching_zero_renders_an_infinite_count():
    """A width-limit bracket (0, 1) on 1/P_eff is the count interval [1, inf]: formatted, not a division by zero."""
    from tests.plants.refusals_13 import _dense
    d = _dense(None)
    law = replace(declared(2.0, "T"), certified=False, limit=True, bracket=(0.0, 1.0))
    whys = {op.output.name: why for op, _, _, why in fw._laws(d, ADAM, {"W": law}, {"damping": 0.0})}
    assert "in [1, inf], the asymptotic count along the ray" in whys["W"]


def _sphere_read(fan: int, uses: int, eps: float = 0.0):
    """ids (4 x ``uses``) -> embed (fan ``fan``) -> RMSNorm (``eps``) -> W -> head, ``uses`` uses per step, derived."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=4 * uses), g.dim("d", width=1, base_size=fan)
    h = g.norm(g.linear(g.input("ids", vocab), d, "embed", base_uses=uses), "ln", eps=eps)
    h = g.linear(h, g.dim("ff", width=1, base_size=4), "W", base_uses=uses)
    g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=uses))
    return derive_for(g, ADAM)


def _sphere_law(d):
    from tensor_engine.assumptions import DataLaw
    from tensor_engine.effective_positions import WHITE_COTANGENTS
    return fw.counted(d, DataLaw(tokens_of="ids", distinct=True, targets=(0.1,) * 10), WHITE_COTANGENTS)["W"]


def _sphere_inverse(fan: int, uses: int, draws: int, seed: int) -> tuple[float, float]:
    """Monte Carlo (mean, standard error) of 1/P_eff = J for ``uses`` rows uniform on the sqrt(fan)-sphere and white
    cotangents, by A^2 = n[1 + (2/pi)(n - 1)J] over uses (SIGN_LAW's form)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((draws, uses, fan))
    x *= np.sqrt(fan) / np.linalg.norm(x, axis=-1, keepdims=True)
    s = np.sign(np.einsum("mt,mtn->mn", rng.standard_normal((draws, uses)), x))
    response = (np.einsum("mn,mtn->mt", s, x) ** 2).mean(1)
    scale = fan * 2 / np.pi * (fan - 1)
    return (response.mean() - fan) / scale, response.std() / np.sqrt(draws) / scale


def _outside(bracket: tuple[float, float], fan: int, uses: int) -> bool:
    """Whether the Monte Carlo J (`_sphere_inverse`) lies more than 5 standard errors outside ``bracket``."""
    mean, error = _sphere_inverse(fan, uses, 200_000, seed=0)
    return mean < bracket[0] - 5 * error or mean > bracket[1] + 5 * error


def test_spherical_rows_bracket_the_sign_response_at_fan_two():
    """Two distinct rows RMS-normalised at fan 2 (on the circle of radius sqrt 2), white cotangents: J = 2 E a^2 - 1, a
    the first row's cosine to the gradient (P413's identity; quadrature over the cotangent's and the rows' angles),
    J = 1 - 2/pi (the referee's closed form; A^2 = 2.4627) within the engine's bracket (0, 1/T], the proved end alone,
    which has no certified ends to read a meeting at (`SignAction.ends`); the fixed cotangent (1, 1) gives J = 0
    (A^2 = 2); Gaussian rows give 2 + 2/pi."""
    angle = (np.arange(1000) + 0.5) * 2 * np.pi / 1000
    phi, theta = angle[:, None], angle[None, :]
    cosine = (np.cos(phi) + np.sin(phi) * np.cos(theta)) ** 2 / (1 + np.sin(2 * phi) * np.cos(theta))
    white = 2 * cosine.mean() - 1
    fixed = 2 * (np.cos(theta / 2) ** 2).mean() - 1
    assert white == pytest.approx(1 - 2 / np.pi, abs=1e-5) and fixed == pytest.approx(0.0, abs=1e-9)
    law = _sphere_law(_sphere_read(2, 2))
    assert law.sphere and not law.limit and not law.bounded and law.span == (0.0, 0.5)
    assert 0 < white < 0.5 and fw.SignAction(declared(2.0, "T")).action_sq(2.0) == pytest.approx(2 + 2 / np.pi)
    assert law.stated[0].name == "spherical rows" and SIGN_LAW not in law.stated
    with pytest.raises(ValueError, match="lower end is not proved"):
        fw.SignAction(law).ends


def test_the_spherical_bracket_holds_where_a_wrong_one_is_caught():
    """At fan 8, T = 4 the Monte Carlo J (rows on the sphere, white cotangents) lies in the engine's bracket (0, 1/T];
    the planted bracket [1/T, (1 + 2/n)/T] (P_eff's bracket misread as J's) is caught by the same check. It decides at
    damping 0 only; `report` leaves its drift and step open."""
    from tensor_engine.assumptions import DataLaw
    d = _sphere_read(8, 4)
    law = _sphere_law(d)
    assert law.span == (0.0, 1 / 4) and not _outside(law.span, 8, 4) and _outside((1 / 4, 1.5 / 4), 8, 4)
    whys = {op.output.name: w for op, _, _, w in fw._laws(d, ADAM, {"W": law}, {"damping": 0.1})}
    assert "derived in the sign limit only" in whys["W"]
    assert {op.output.name: w for op, _, _, w in fw._laws(d, ADAM, {"W": law}, {"damping": 0.0})}["W"] is None
    assert "bounded on one side only" in {r.tensor: r for r in fw.report(d, ADAM, {"W": law}, "width", (1, 2),
                                                                         damping=0.0)}["W"].undetermined
    assert fw.counted(d, DataLaw(tokens_of="ids", distinct=True, targets=(0.1,) * 10))["W"].limit   # no white ones


@pytest.mark.parametrize("fan", [32, 128])
def test_spherical_rows_certify_no_row_after_their_meeting(fan):
    """T = 32 distinct ids on the sphere: only J <= 1/T is proved, so every fan-in below the meeting there, 16 pi - 1 =
    49.3, is before it (recorded, read by lint), and none is certified after (the unproved lower end decides nothing):
    at base fan 128, past it, the step-one change row is still crossed at every ratio, with or without a slope
    tolerance, also through an export."""
    d = _sphere_read(fan, 32)
    declared_ = fw.declare(d, ADAM, {"W": _sphere_law(d)}, damping=0.0)
    (c,) = {c for found in declared_.crossovers.values() for c in found
            if c.tensor == "W" and c.span is not None and c.axis == "width"}       # one crossover, reached by two rows
    assert fan * c.span[0] == pytest.approx(16 * np.pi - 1, rel=1e-9) and c.span[1] == c.crossover == math.inf
    assert not c.slope and c.min_ratio(0.1) is None and "spherical rows" in {s.name for s in c.under}
    assert "its after side open" in str(c) and "before below" in str(c) and "float range" not in str(c)
    assert c.crossed_by(1.0, 4.0) and c.crossed_by(1.0, 4.0, tolerance=0.1)
    assert any(c in found for found in declared_.crossed_along("width", (1, 2, 4), step=1).values())
    loaded = load_rules(export_rules(declared_, parameterize(declared_, ADAM), optimizer=ADAM,
                                     base_sizes={"width": fan}))
    assert loaded.crossovers == declared_.crossovers


@pytest.mark.parametrize("case", ["layer norm", "dropped lookup", "no target law", "eps"])
def test_the_spherical_bracket_needs_an_rms_norm_of_the_lookup_at_eps_0_and_a_uniform_target_law(case):
    """A layer norm (centred: not on the sphere), dropout between the lookup and the norm (masked rows: not uniform on
    it), white cotangents without a declared uniform target law, or an RMSNorm with eps 0.9 (its output radius moves
    with the row's mean square, about 1 here) each leave the read the width limit's."""
    from tensor_engine.assumptions import DataLaw
    from tensor_engine.effective_positions import WHITE_COTANGENTS
    g = Graph()
    vocab, dim = g.dim("vocab", base_size=16), g.dim("d", width=1, base_size=8)
    e = g.linear(g.input("ids", vocab), dim, "embed", base_uses=4)
    if case == "dropped lookup":
        e = g.dropout(e, name="drop")
    h = g.norm(e, "ln", eps=0.9 if case == "eps" else 0.0, kind="layer" if case == "layer norm" else "rms")
    g.loss(g.linear(g.linear(h, g.dim("ff", width=1, base_size=4), "W", base_uses=4), g.dim("out", base_size=10),
                    "head", base_uses=4))
    targets = None if case == "no target law" else (0.1,) * 10
    law = fw.counted(derive_for(g, ADAM), DataLaw(tokens_of="ids", distinct=True, targets=targets),
                     WHITE_COTANGENTS)["W"]
    assert law.limit and not law.sphere


@pytest.mark.parametrize("case", ["copied axis", "norm ball", "repeated view", "transposed view"])
def test_a_declared_law_needs_each_fan_coordinate_its_own_stored_entry(case):
    """A one-hot row copied along d and read by A over the vocabulary (output (d, d)), W contracting both: d copies of
    one Gaussian vector; a lookup whose executed rows are clipped into a norm ball (`Graph.limit_columns`); a
    parameter view broadcasting one stored axis (`frontend.ParameterMap`, axes (None, 0)): none is a fresh Gaussian
    with independent coordinates across W's fan, so a declared P_eff places no meeting (`effective_positions._curved`).
    A transposing view (axes (1, 0), as the traced release embedding's) reads each entry once: its meeting is placed."""
    from tensor_engine.frontend import ParameterMap
    from tensor_engine.norm_ball import NormBall
    g = Graph()
    vocab, d = g.dim("vocab", base_size=4), g.dim("d", width=1, base_size=2)
    ids = g.input("ids", vocab)
    if case == "copied axis":
        e = g.linear(g.expand(ids, (d, vocab), "copied", new=(0,)), d, "A", base_uses=2, over=(vocab,))
        over = (d, d)
    else:
        e = g.linear(ids, d, "A", base_uses=2)
        if case == "norm ball":
            g.limit_columns(e, NormBall(1.0))
        else:
            e.producer.attrs["parameter_map"] = ParameterMap(
                0.0, 1.0, lambda w: w, storage_shape=(vocab, d) if case == "transposed view" else (vocab,),
                axes=(1, 0) if case == "transposed view" else (None, 0))
        over = (d,)
    h = g.linear(e, g.dim("ff", width=1, base_size=4), "W", base_uses=2, over=over)
    g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=2))
    (read,) = (r for r in fw.report(derive_for(g, ADAM), ADAM, declared(2.0, "T"), "width", (1, 2), damping=0.0)
               if r.param == "W")
    if case == "transposed view":
        assert read.undetermined is None and read.crossover is not None
    else:
        assert read.undetermined is not None and "past A" in read.undetermined and read.crossover is None


def test_distinct_ids_through_a_computed_id_map_are_refused():
    """8 tokens read modulo 4 (`graph.IdMap`): distinct tokens 0 and 4 read one row, so `DataLaw.distinct` there is
    refused by `counted` and by `validate.draw_inputs`."""
    from tests.plants.engine import _distinct_reads
    from tests.plants.refusals_7 import _distinct_ids
    with pytest.raises(DerivationError, match="computed from its tokens"):
        _distinct_reads(256, True)
    with pytest.raises(ValueError, match="computed from its tokens"):
        _distinct_ids(1, True)


def test_an_id_law_needs_one_id_per_use():
    """A table over 2 heads, W read at each: 256 uses per step read 128 ids, each twice, so neither the distinct-id
    nor the collision law applies (`EffectivePositions.misses`), P_eff >= 1 only (the lookup copied into fixed heads
    stops at the copy, not an odd map: `scoped`). 128 distinct ids per step of 64 are refused (`counted`)."""
    from tensor_engine.assumptions import DataLaw
    d = derive_for(scoped("heads table"), ADAM)
    for data in (DataLaw(tokens_of="ids", distinct=True), DataLaw(tokens=(1 / 256,) * 256, tokens_of="ids")):
        read = fw.counted(d, data)["W"]
        assert read.limit and read.bracket == (0.0, 1.0) and "not one id per use" in read.stated[0].statement
    g = Graph()
    d = g.dim("d", width=1, base_size=32)
    e = g.linear(g.input("ids", g.dim("vocab", base_size=64)), d, "embed", base_uses=128)
    g.loss(g.linear(g.norm(e, "ln"), g.dim("out", base_size=10), "head", base_uses=128))
    with pytest.raises(DerivationError, match="reads 128 ids per step of the 64 of ids"):
        fw.counted(derive_for(g, ADAM), DataLaw(tokens_of="ids", distinct=True))


def test_counted_records_a_cotangent_premise_that_structure_downstream_does_not_establish():
    """The CPU dense Llama, nothing declared: block 0's Q / K / V get the bracket and the collision count conditional,
    both width limits past their RMSNorm, with their cotangent premise recorded as not established (attention reads
    other positions downstream); the head, with nothing downstream, records none."""
    r = dense()
    found = fw.counted(r.derivation)
    params = {op.output.name: op.param.name for op in r.traced.graph.ops if op.param is not None}

    def noted(law):
        return any(s.name == "cotangent premise not established" for s in law.stated)
    lookups = {params[name] for name, law in found.items() if law.conditional is not None and law.conditional.limit}
    assert len(lookups) == 3
    for name, law in found.items():
        if params[name] in lookups:
            assert law.span is None and law.limit and law.bracket == (1 / 128, 1.0)
            assert noted(law) and noted(law.conditional)
    whys = {op.output.name: why for op, _, _, why in fw._laws(r.derivation, ADAM, found, {"damping": 0.0})}
    assert all("is in [1, 128], the asymptotic count" in whys[name] for name, law in found.items()
               if params[name] in lookups)
    (head,) = (params[t.producer.output.name] for t in r.traced.graph.loss_inputs)
    statement = found[next(name for name, p in params.items() if p == head)].stated[0].statement
    assert "isotropy not established: no target law is declared" in statement and "downstream" not in statement


def _routes(tied: bool):
    """Over 2 experts growing with ``experts``, a route of fixed top 2 (each member's share 1 at the base, k / N
    along the ray), and with ``tied`` a route of every member (top growing with the experts) reading the same
    experts' W_up; each route from its own tokens and router, 128 uses per step, derived under Adam."""
    from tensor_engine.objectives import CROSS_ENTROPY
    g = Graph()
    vocab, d = g.dim("vocab", base_size=64), g.dim("d_model", base_size=32, width=1)
    experts = g.dim("experts", base_size=2, experts=1)
    tops = {"two": g.dim("top_two", base_size=2)} | ({"all": g.dim("top_all", base_size=2, experts=1)} if tied else {})
    outs = []
    for k, top in tops.items():
        x = g.linear(g.input(f"tokens_{k}", vocab), d, f"embed_{k}", base_uses=128)
        scores = g.act(g.linear(x, experts, f"router_{k}", base_uses=128), "sigmoid", f"scores_{k}")
        y = g.grouped(x, experts, d, f"up_{k}", base_uses=128, param_name="W_up")
        outs.append(g.route(scores, y, experts, top, f"routed_{k}"))
    g.loss(g.linear(g.add(*outs, "sum") if tied else outs[0], vocab, "unembed"), CROSS_ENTROPY)
    return derive_for(g, ADAM)


def test_a_member_whose_share_moves_along_the_ray_is_routed_at_a_full_base_exposure():
    """Top-2 of 2 experts at the base, the expert count growing: the share is 1 at the base but k / N along the ray,
    so the read is a routed member, its P_eff not the dense T: a declared Gram concentration is refused, and white
    cotangents at uniform targets leave it at P_eff >= 1 (its count of uses moves), the dense router at [1/T, 1]."""
    from tensor_engine.assumptions import DataLaw
    from tensor_engine.effective_positions import WHITE_COTANGENTS
    d = _routes(tied=False)
    with pytest.raises(DerivationError, match="declared on a routed member"):
        fw.counted(d, DataLaw(concentrated=("up_two",)))
    found = fw.counted(d, DataLaw(targets=(1 / 64,) * 64), cotangents=WHITE_COTANGENTS)
    assert found["up_two"].span == (0.0, 1.0) and "a routed member (exposure 1 at the base)" in (
        found["up_two"].stated[0].statement)
    assert found["router_two"].span == (1 / 128, 1.0)


def test_a_tied_weights_reads_each_take_their_own_share_and_their_joint_step_is_undetermined():
    """W_up read by a route of every expert (share 1 everywhere) and one of fixed top 2 (share 1 at the base, k / N
    along the ray): each read is classified at its own share (dense; a member), and `declare` leaves both crossovers
    undetermined, the tied weight's step summing both reads' gradients."""
    d = _routes(tied=True)
    found = fw.counted(d)
    assert found["up_all"].span == (1 / 128, 1.0) and found["up_two"].span == (0.0, 1.0)
    whys = {op.output.name: why for op, _, _, why in fw._laws(d, ADAM, found, {"damping": 0.0})
            if op.param.name == "W_up"}
    assert set(whys) == {"up_all", "up_two"} and all("W_up has 2 uses (tied or shared)" in w for w in whys.values())

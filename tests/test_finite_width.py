"""`finite_width`: the sign step's finite-width law (P300 (8), (10), (14), (15)) and its reading of a derivation at a
declared P_eff (`declare`, `report`): the meeting, the sides and drifts, and that no rule moves."""
import math
from dataclasses import replace
from fractions import Fraction

import pytest
from scipy import integrate

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, export_rules, load_rules, parameterize
from tensor_engine import finite_width as fw
from tensor_engine.calculus import Elementwise, SecondMoment
from tensor_engine.claims import SIGN_UPDATE_COHERENCE
from tensor_engine.effective_positions import collisions, declared
from tensor_engine.errors import DerivationError
from tests.cached import cache

C0 = 2 / math.pi


def law(p_eff: float, damping: float = 0.0) -> fw.SignAction:
    return fw.SignAction(declared(p_eff, "a test's declared P_eff"), damping)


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
        assert a.coherent / a.own == pytest.approx(C0 / (1 - C0 / p), rel=1e-13)
        assert (a.side(h * 0.999), a.side(h), a.deficit(h)) == (fw.BEFORE, fw.AFTER, pytest.approx(0.25))


def test_p300_work_item_3_numbers():
    """The Llama probe's P_eff = 170.5: h = 266.82, lr secants by doubling from 256, the 0.05 slope onset about 2402
    and the 256 -> 4096 transfer 0.722; a meeting of 257 has the 10% lr onset 1096 (continuous 1095.63)."""
    a = law(170.5)
    assert a.meeting == pytest.approx(266.82, abs=0.005)
    secants = [-a.secant(256 * 2 ** k, 512 * 2 ** k) for k in range(4)]
    assert secants == pytest.approx([-.7875, -.8645, -.9213, -.9572], abs=5e-5)
    assert a.slope_onset(0.05) == pytest.approx(2401.4, abs=0.05)
    assert a.delivered(4096, 256) == pytest.approx(0.722, abs=5e-4)
    onset = law(258 * C0).lr_onset(0.1)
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
    assert a.secant(256, 2048) - 1 == pytest.approx(slope, abs=digits)
    assert a.delivered(2048, 256) == pytest.approx(step, abs=0.005)
    assert a.delivered(2048, 256) == pytest.approx(8 ** (a.secant(256, 2048) - 1), rel=1e-12)


def test_onsets_invert_the_two_term_law():
    """P300 (14): at each onset the amplitude, the lr and the slope are off the coherent term's by the tolerance."""
    a, tol = law(85.3), 0.07
    coherent = lambda n: math.sqrt(a.coherent * a.positions.inverse) * n       # noqa: E731
    n = a.amplitude_onset(tol)
    assert math.sqrt(a.action_sq(n)) / coherent(n) - 1 == pytest.approx(tol, rel=1e-12)
    n = a.lr_onset(tol)
    assert 1 - coherent(n) / math.sqrt(a.action_sq(n)) == pytest.approx(tol, rel=1e-12)
    n = a.slope_onset(tol)
    assert a.deficit(n) == pytest.approx(tol, rel=1e-12)
    step = 1e-6
    assert 1 - a.secant(n * (1 - step), n * (1 + step)) == pytest.approx(tol, rel=1e-6)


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
    assert free.meeting == math.inf and free.deficit(10 ** 9) == 0.5 and free.secant(4, 64) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="damping"):
        law(p, -1.0)


def test_only_an_entrywise_sign_like_transform_gives_a_meeting():
    """`Transform.action_meeting`: Adam's entrywise step has the law's; a row estimator, SGD and Muon have none."""
    d = derive_for(head(), ADAM)
    p = declared(50.0, "a test's declared P_eff")
    results = d.params["W1"]

    def meeting(optimizer):
        return optimizer.transform_for(results.param, results.geometry).action_meeting(p, results.geometry)
    assert meeting(ADAM) == law(50.0).meeting
    assert meeting(SGD) is None and meeting(MUON) is None
    rows = Elementwise(moment=SecondMoment.ROWS)
    assert rows.action_meeting(p, results.geometry) is None


def head(uses=200):
    """features (width, base 32) -> W1 -> d (width, base 64) -> head -> vocab (fixed 50), ``uses`` uses per step."""
    g = Graph()
    features, d = g.dim("features", width=1, base_size=32), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W1", base_uses=uses)
    g.loss(g.linear(h, g.dim("vocab", base_size=50), "head", base_uses=uses))
    return g


def test_declaring_p_eff_moves_the_sign_crossovers_to_the_meeting_and_no_rule():
    """Each sign read's step-one crossover sits where its fan-in is h(P_eff), with the read's exact constants; the hard
    count's stays past step one; scales, rules and the other crossovers are the derivation's."""
    d = derive_for(head(), ADAM)
    p = declared(40.0, "a test's declared P_eff")
    read = fw.declare(d, ADAM, p)
    a = fw.SignAction(p)
    assert parameterize(read, ADAM) == parameterize(d, ADAM)
    assert (read.forward, read.delta, read.params) == (d.forward, d.delta, d.params)
    old = {c for found in d.crossovers.values() for c in found}
    new = {c for found in read.crossovers.values() for c in found}
    assert {c for c in old if c.claim != SIGN_UPDATE_COHERENCE.name} == {c for c in new if not c.declared
                                                                        and c.regime == "any"}
    for tensor, fan_in in (("W1", 32), ("head", 64)):
        (hard,) = (c for c in old if (c.claim, c.tensor) == (SIGN_UPDATE_COHERENCE.name, tensor))
        (first,) = (c for c in new if c.declared and c.tensor == tensor)
        (later,) = (c for c in new if not c.declared and (c.claim, c.tensor) == (hard.claim, tensor))
        assert later == replace(hard, regime="past step one")
        assert first.crossover == pytest.approx(a.meeting / fan_in, rel=1e-13)
        assert first.constant == pytest.approx(C0 / (1 - C0 / 40), rel=1e-13) and not first.conservative
        assert (first.regime, first.base[0].base, first.base[0].bound) == ("step one", 40.0, False)
        assert first.min_ratio(0.1) == pytest.approx(a.slope_onset(0.1) / fan_in, rel=1e-12)
        assert set(p.stated) | {fw.FIRST_STEP_SIGN_LAW} <= set(first.stated) <= set(read.stated)
        assert "declared P_eff" in str(first) and "40" in str(first)
    assert [key for key, found in read.crossovers.items() if any(c.declared for c in found)] == [
        key for key, found in d.crossovers.items() if any(c.claim == SIGN_UPDATE_COHERENCE.name for c in found)]


def test_rows_measured_before_the_meeting_are_crossed_at_step_one_only():
    """`Derivation.crossed_along`: ratios below a declared read's slope onset cross it; ratios past it, a later step
    and the undeclared derivation (a bias under an upper bound) do not."""
    d = derive_for(head(), ADAM)
    read = fw.declare(d, ADAM, declared(40.0, "a test's declared P_eff"))
    onset = max(fw.SignAction(declared(40.0, "x")).slope_onset(0.25) / fan_in for fan_in in (32, 64))
    assert onset > 1
    before = read.crossed_along("width", (1, 2 * onset), step=1, tolerance=0.25)
    assert set(before) == {key for key, found in read.crossovers.items() if any(c.declared for c in found)}
    assert read.crossed_along("width", (onset * 1.001, 8 * onset), step=1, tolerance=0.25) == {}
    assert read.crossed_along("width", (1, 2 * onset), step=2, tolerance=0.25) == {}
    assert d.crossed_along("width", (1, 2 * onset), step=1, tolerance=0.25) == {}


def test_report_gives_each_read_its_side_and_drift_and_none_far_after():
    """Per sign read: before / after its meeting, the lr's drift h / (2 (n + h)) and the delivered step over the
    base's. Negative control: a fan far above the meeting has no drift and a step that no longer changes."""
    d = derive_for(head(), ADAM)
    p = declared(100.0, "a test's declared P_eff")
    h = fw.SignAction(p).meeting
    ratios = (1, 2, 4, 10 ** 6, 2 * 10 ** 6)
    reads = {r.param: r for r in fw.report(d, ADAM, p, "width", ratios)}
    assert set(reads) == {"W1", "head"}
    for name, fan_in in (("W1", 32), ("head", 64)):
        r = reads[name]
        assert (r.tensor, r.axis, r.base_fan_in, r.law.meeting) == (name, "width", fan_in, h)
        assert r.crossover == pytest.approx(h / fan_in)
        for w in r.widths:
            n = fan_in * w.ratio
            assert (w.fan_in, w.side) == (n, fw.BEFORE if n < h else fw.AFTER)
            assert w.lr_drift == pytest.approx(h / (2 * (n + h)), rel=1e-12)
            assert w.step == pytest.approx(math.sqrt((1 + h / n) / (1 + h / fan_in)), rel=1e-12)
        assert [w.side for w in r.widths] == [fw.BEFORE if fan_in * q < h else fw.AFTER for q in ratios]
        *_, far, further = r.widths
        assert far.side == fw.AFTER and far.lr_drift < 1e-5
        assert further.step / far.step == pytest.approx(1, abs=1e-5)
        assert name in str(r) and "before" in str(r) and "after" in str(r)
    assert fw.report(d, ADAM, {"head": p}, "width", ratios) == (reads["head"],)
    assert fw.report(derive_for(head(), SGD), SGD, p, "width", ratios) == ()


def test_a_read_traced_at_one_use_per_step_is_refused():
    d = derive_for(head(uses=1), ADAM)
    assert not any(c.claim == SIGN_UPDATE_COHERENCE.name for found in d.crossovers.values() for c in found)
    with pytest.raises(DerivationError, match="one use per step"):
        fw.declare(d, ADAM, declared(40.0, "a test's declared P_eff"))


def test_a_declared_crossover_round_trips_the_rules_json():
    d = fw.declare(derive_for(head(), ADAM), ADAM, declared(40.0, "a test's declared P_eff"))
    data = export_rules(d, parameterize(d, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    assert load_rules(data).crossovers == d.crossovers


@cache
def dense():
    from experiments.release_models import release
    return release("llama dense", cpu=True)


def test_the_release_dense_model_reads_the_collision_p_eff():
    """The CPU dense Llama (width 32, vocab 256, 8 x 16 tokens): every hidden matrix and the head read the uniform
    ids' collision P_eff (85.3 at 128 tokens; the hard count read 128), the meeting pi P_eff / 2 - 1 past every
    width the checks ran (32 to 512 for a fan-in of 32)."""
    r = dense()
    p = collisions(8, 16, vocab=256)
    assert p.value == pytest.approx(1 / (1 / 128 + 1 / 256), rel=0.01)
    reads = fw.report(r.derivation, ADAM, p, "width", (1, 4, 16, 64))
    graph = r.traced.graph
    matrices = {op.output.name for op in graph.ops if op.kind == "linear" and op.param is not None
                and op.param.trainable and not op.attrs.get("selects") and op.inputs[0].producer is not None}
    assert matrices <= {x.tensor for x in reads} and len(reads) >= 29
    h = math.pi * p.value / 2 - 1
    for x in reads:
        assert x.law.meeting == pytest.approx(h, rel=1e-12)
        assert [w.side for w in x.widths] == [fw.BEFORE if w.fan_in < h else fw.AFTER for w in x.widths]
        assert x.widths[0].lr_drift == pytest.approx(Fraction(1, 2) * h / (x.base_fan_in + h))
    read = fw.declare(r.derivation, ADAM, p)
    assert parameterize(read, ADAM) == parameterize(r.derivation, ADAM)
    crossed = read.crossed_along("width", (1, 4, 16), step=1, tolerance=0.25)
    assert {("delta", name) for name in matrices} <= set(crossed)
    assert r.derivation.crossed_along("width", (1, 4, 16), step=1, tolerance=0.25) == {}

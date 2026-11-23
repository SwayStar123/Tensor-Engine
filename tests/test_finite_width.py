"""`finite_width`: the sign step's finite-width law (P300 (8), (10), (14), (15)) and its reading of a derivation at a
declared P_eff (`declare`, `report`): the meeting, the sides and drifts, the reads the law's premise covers, and that no
rule moves."""
import json
import math
from dataclasses import replace

import pytest
from scipy import integrate

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, export_rules, load_rules, parameterize
from tensor_engine import finite_width as fw
from tensor_engine.calculus import Elementwise, SecondMoment
from tensor_engine.claims import SIGN_UPDATE_COHERENCE
from tensor_engine.effective_positions import collisions, declared
from tensor_engine.errors import DerivationError
from tensor_engine.filter_transforms import AdEMAMix
from tensor_engine.update_norms import Clipped
from tests.cached import cache

C0 = 2 / math.pi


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
    """`Transform.action_law`: Adam's entrywise step has the sign law at the declared P_eff; a row estimator, SGD,
    Muon, a wrapper not declared a scalar multiple of the inner's (`Wrapper.scalar_multiple`) and an input that is not
    a P_eff have none; a scalar-multiple wrapper keeps the inner's."""
    d = derive_for(head(), ADAM)
    p = declared(50.0, "a test's declared P_eff")
    results = d.params["W1"]

    def found(transform, given=p, **options):
        return transform.action_law(results.geometry, given, **options)
    adam = ADAM.transform_for(results.param, results.geometry)
    assert found(adam) == law(50.0) and found(adam, damping=0.5) == law(50.0, 0.5)
    for optimizer in (SGD, MUON):
        assert found(optimizer.transform_for(results.param, results.geometry)) is None
    assert found(Elementwise(moment=SecondMoment.ROWS)) is None
    assert found(adam, 50.0) is None
    assert found(Clipped(adam)) == law(50.0)
    assert found(AdEMAMix()) is None


@pytest.mark.parametrize("transform", [Elementwise(damped=False), Elementwise(power=2)], ids=["sign", "eps on g^2"])
def test_damping_is_refused_where_p300_10_does_not_hold(transform):
    """(10) is bias-corrected Adam's with eps on sqrt(V): a sign step (no eps) and eps on g^2 read the sign limit
    only."""
    geometry = derive_for(head(), ADAM).params["W1"].geometry
    p = declared(50.0, "a test's declared P_eff")
    assert transform.action_law(geometry, p) == fw.SignAction(p)
    with pytest.raises(ValueError, match="P300 \\(10\\)"):
        transform.action_law(geometry, p, damping=0.5)


def test_declaring_p_eff_moves_the_sign_crossovers_to_the_meeting_and_no_rule():
    """Each sign read's step-one crossover sits where its fan-in is h(P_eff), exact, with the read's exact constants;
    the hard count's stays past step one; scales, rules and the other crossovers are the derivation's."""
    d = derive_for(head(), ADAM)
    p = declared(40.0, "a test's declared P_eff")
    read = fw.declare(d, ADAM, p)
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
        assert first.crossover == pytest.approx(a.meeting / fan_in, rel=1e-13)
        assert first.constant == pytest.approx(C0 / (1 - C0 / 40), rel=1e-13)
        assert (first.regime, first.base[0].base, first.base[0].bound) == ("step one", 40.0, False)
        assert first.min_ratio(0.1) == pytest.approx(a.onsets(0.1).slope / fan_in, rel=1e-12)
        assert set(p.stated) | {fw.FIRST_STEP_SIGN_LAW} <= set(first.stated) <= set(read.stated)
        text = str(first)
        assert "P_eff (declared positions law) = 40" in text and fw.FIRST_STEP_SIGN_LAW.name in text
    assert [key for key, found in read.crossovers.items() if any(c.exact for c in found)] == [
        key for key, found in d.crossovers.items() if any(c.claim == SIGN_UPDATE_COHERENCE.name for c in found)]


def test_a_batch_scaled_use_count_reads_only_its_fixed_axis():
    """Uses growing with the batch: along the batch the fan-in is the fixed count and P_eff is not fixed, so that
    crossover stays; along the width (P_eff fixed, fan-in growing) it is read at the meeting."""
    d = derive_for(head(uses=Mono.of(batch=1), positions=Mono.of(batch=1)), ADAM)
    batch = {c for found in d.crossovers.values() for c in found if c.axis == "batch"}
    assert any(c.claim == SIGN_UPDATE_COHERENCE.name for c in batch)
    read = fw.declare(d, ADAM, declared(40.0, "a test's declared P_eff"))
    assert {c for found in read.crossovers.values() for c in found if c.axis == "batch"} == batch
    exact = {(c.tensor, c.axis) for found in read.crossovers.values() for c in found if c.exact}
    assert exact == {("W1", "width"), ("head", "width")}
    assert fw.report(d, ADAM, declared(40.0, "a test's declared P_eff"), "batch", (1, 2)) == ()


def test_rows_measured_before_the_meeting_are_crossed_and_a_later_change_through_them_may_cross():
    """`Derivation.crossed_along`: ratios below a declared read's slope onset cross it at step one, and a change through
    k >= 2 steps contains step one's update, so it may cross too; ratios past it and the undeclared derivation (a bias
    under an upper bound) do not."""
    d = derive_for(head(), ADAM)
    read = fw.declare(d, ADAM, declared(40.0, "a test's declared P_eff"))
    onset = max(fw.SignAction(declared(40.0, "x")).onsets(0.25).slope / fan_in for fan_in in (32, 64))
    assert onset > 1
    before = read.crossed_along("width", (1, 2 * onset), step=1, tolerance=0.25)
    assert set(before) == {key for key, found in read.crossovers.items() if any(c.exact for c in found)}
    assert read.crossed_along("width", (onset * 1.001, 8 * onset), step=1, tolerance=0.25) == {}
    assert read.crossed_along("width", (1, 2 * onset), step=2, tolerance=0.25) == before
    assert read.crossed_along("width", (onset * 1.001, 8 * onset), step=2, tolerance=0.25) == {}
    assert d.crossed_along("width", (1, 2 * onset), step=1, tolerance=0.25) == {}


def test_an_exact_crossover_of_unknown_slope_onset_may_be_crossed():
    """A saturated exact crossover whose slope onset loses its magnitude (`Crossover.min_ratio` None) is crossed:
    unknown, it may be."""
    read = fw.declare(derive_for(head(), ADAM), ADAM, declared(40.0, "a test's declared P_eff"))
    first = next(c for found in read.crossovers.values() for c in found if c.exact)
    saturated = replace(first, crossover=math.inf, base=tuple(replace(b, base=math.inf) for b in first.base))
    assert saturated.min_ratio(0.4) is None
    assert saturated.crossed_by(1, 2, 0.4) and saturated.crossed_by(1, 2)


def test_report_gives_each_read_its_side_and_drift_and_none_far_after():
    """Per sign read: before / after its meeting, the lr's drift h / (2 (n + h)), the delivered step over the base's
    and the onsets. Negative control: a fan far above the meeting has no drift and a step that no longer changes."""
    d = derive_for(head(), ADAM)
    p = declared(100.0, "a test's declared P_eff")
    a = fw.SignAction(p)
    h = a.meeting
    ratios = (1, 2, 4, 10 ** 6, 2 * 10 ** 6)
    reads = {r.param: r for r in fw.report(d, ADAM, p, "width", ratios, tolerance=0.05)}
    assert set(reads) == {"W1", "head"}
    for name, fan_in in (("W1", 32), ("head", 64)):
        r = reads[name]
        assert (r.tensor, r.axis, r.base_fan_in, r.law, r.undetermined) == (name, "width", fan_in, a, None)
        assert r.crossover == pytest.approx(h / fan_in) and r.onsets == a.onsets(0.05)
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
    assert fw.report(d, ADAM, {"head": p}, "width", ratios, tolerance=0.05) == (reads["head"],)
    for optimizer, given in ((SGD, p), (ADAM, 50.0)):     # no law at the declaration: refused, not empty
        with pytest.raises(DerivationError, match="no use has a first-step law"):
            fw.report(derive_for(head(), optimizer), optimizer, given, "width", ratios)
        with pytest.raises(DerivationError, match="no use has a first-step law"):
            fw.declare(derive_for(head(), optimizer), optimizer, given)


def test_a_read_traced_at_one_use_per_step_is_refused_by_both():
    d = derive_for(head(1), ADAM)
    p = declared(40.0, "a test's declared P_eff")
    assert not any(c.claim == SIGN_UPDATE_COHERENCE.name for found in d.crossovers.values() for c in found)
    with pytest.raises(DerivationError, match="one use per step"):
        fw.declare(d, ADAM, declared(1, "a test's declared P_eff"))
    with pytest.raises(DerivationError, match="one use per step"):
        fw.report(d, ADAM, declared(1, "a test's declared P_eff"), "width", (1, 2))
    with pytest.raises(DerivationError, match=r"uses per step \(batch x positions\) = 1, which the derivation"):
        fw.report(d, ADAM, p, "width", (1, 2))


def test_a_mapping_naming_no_sign_read_is_refused_by_both():
    d = derive_for(head(), ADAM)
    p = declared(40.0, "a test's declared P_eff")
    for named in ({"W1": p, "nothing": p}, {"x": p}):
        with pytest.raises(DerivationError, match="no use there has a first-step law"):
            fw.declare(d, ADAM, named)
        with pytest.raises(DerivationError, match="no use there has a first-step law"):
            fw.report(d, ADAM, named, "width", (1, 2))
    with pytest.raises(DerivationError, match="no use there has a first-step law"):
        fw.declare(derive_for(head(), SGD), SGD, {"W1": p})


def test_a_declared_p_eff_above_the_stated_use_bound_is_refused_by_both():
    """The derivation states P_eff <= the read's uses per step (`BaseCount.bound`): 200 is admitted, more refused."""
    d = derive_for(head(), ADAM)
    assert fw.declare(d, ADAM, declared(200, "a test's declared P_eff")).crossovers != d.crossovers
    for p_eff in (201.0, math.inf):
        with pytest.raises(DerivationError, match="states bounds it"):
            fw.declare(d, ADAM, declared(p_eff, "a test's declared P_eff"))
        with pytest.raises(DerivationError, match="states bounds it"):
            fw.report(d, ADAM, declared(p_eff, "a test's declared P_eff"), "width", (1, 2))


def test_a_declared_crossover_round_trips_the_rules_json():
    """An exact crossover's declared count and ratio export through strict JSON; an infinite one (a count whose use
    bound is unknown) as "inf"."""
    d = fw.declare(derive_for(head(), ADAM), ADAM, declared(40.0, "a test's declared P_eff"))
    infinite = {key: tuple(replace(c, crossover=math.inf, base=tuple(replace(b, base=math.inf) for b in c.base))
                           if c.exact else c for c in found) for key, found in d.crossovers.items()}
    for crossovers in (d.crossovers, infinite):
        e = replace(d, crossovers=crossovers)
        data = json.loads(json.dumps(export_rules(e, parameterize(e, ADAM), optimizer=ADAM,
                                                  base_sizes={"width": 32}), allow_nan=False))
        assert load_rules(data).crossovers == crossovers


@cache
def dense():
    from experiments.release_models import release
    return release("llama dense", cpu=True)


def test_the_release_dense_model_reads_the_collision_p_eff_only_where_its_premise_holds():
    """The CPU dense Llama (width 32, vocab 256, 8 x 16 tokens): the token-collision P_eff (exact, inside its certified
    bracket, below the hard count 128) is read only by the matrices whose normed input is a lookup of the ids (block
    0's Q / K / V, by structure); every other sign read follows a token-mixing op and is undetermined. Only the
    declared reads' rows before their meeting are crossed (at step one, and a change through later steps may cross);
    the others are recorded with why; no rule moves."""
    from tests.finite_width_measure import lookup_matrices
    r = dense()
    graph = r.traced.graph
    p = collisions(8, 16, vocab=256)
    lower, upper = p.bracket
    assert lower <= p.inverse <= upper and p.error < 1e-8 * p.inverse and p.value < 8 * 16
    reads = fw.report(r.derivation, ADAM, p, "width", (1, 4, 16, 64))
    params = {op.output.name: op.param.name for op in graph.ops if op.param is not None}
    lookups = set(lookup_matrices(graph))
    assert len(lookups) == 3
    assert {params[x.tensor] for x in reads if x.undetermined is None} == lookups
    mixed = [x for x in reads if x.undetermined is not None]
    assert mixed and all(x.law is None and not x.widths and "token-mixing" in x.undetermined for x in mixed)
    for x in reads:
        if x.undetermined is None:
            assert x.law == fw.SignAction(p)
            assert x.crossover == pytest.approx(x.law.meeting / x.base_fan_in, rel=1e-12)
            assert [w.side for w in x.widths] == [fw.BEFORE if w.fan_in < x.law.meeting else fw.AFTER
                                                  for w in x.widths]
    read = fw.declare(r.derivation, ADAM, p)
    assert parameterize(read, ADAM) == parameterize(r.derivation, ADAM)
    exact = {c for found in read.crossovers.values() for c in found if c.exact}
    assert {params[c.tensor] for c in exact} == lookups
    crossed = read.crossed_along("width", (1, 4, 16), step=1, tolerance=0.25)
    assert crossed and set(crossed) == {key for key, found in read.crossovers.items() if any(c.exact for c in found)}
    assert all(c.exact for found in crossed.values() for c in found)
    assert read.crossed_along("width", (1, 4, 16), step=2, tolerance=0.25) == crossed
    (record,) = (s for s in read.stated if s.name == "undetermined finite-width reads")
    assert all(x.tensor in record.statement for x in mixed)
    assert r.derivation.crossed_along("width", (1, 4, 16), step=1, tolerance=0.25) == {}
    deep = next(x.tensor for x in mixed)
    by_read = fw.declare(r.derivation, ADAM, {deep: declared(60.0, "a test's per-read P_eff")})
    assert {c.tensor for found in by_read.crossovers.values() for c in found if c.exact} == {deep}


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
                                            (1, 4))}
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
    (read,) = (x for x in fw.report(d, ADAM, collisions(8, 16, vocab=256), "width", (1, 4)) if x.tensor == "W")
    assert "not a fresh i.i.d. draw" in read.undetermined and read.law is None


def test_the_collision_law_is_bound_to_its_trace_shape():
    """A collision P_eff computed for another T or id count is refused for the read, with the shape to trace at."""
    d = derive_for(scoped("norm"), ADAM)
    (read,) = (x for x in fw.report(d, ADAM, collisions(4, 16, vocab=256), "width", (1,)) if x.tensor == "W")
    assert "traced at 128 uses per step, not the T = 64" in read.undetermined
    (read,) = (x for x in fw.report(d, ADAM, collisions(8, 16, vocab=255), "width", (1,)) if x.tensor == "W")
    assert "reads 256 ids, not the 255" in read.undetermined
    above = collisions(16, 16, vocab=256)            # T = 256 above the trace's 128: the shape, not the use bound
    (read,) = (x for x in fw.report(d, ADAM, above, "width", (1,)) if x.tensor == "W")
    assert "traced at 128 uses per step, not the T = 256" in read.undetermined
    assert fw.declare(d, ADAM, above).crossovers == d.crossovers


def test_an_uncovered_read_does_not_refuse_the_declaration():
    """A read the law does not cover (the head, past W's new space) is neither bound- nor crossover-checked, only
    recorded; declared for itself, its one use per step bounds the declared P_eff by 1 and the bound check refuses."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=256), g.dim("d", width=1, base_size=32)
    e = g.linear(g.input("ids", vocab), d, "embed", base_uses=128)
    h = g.linear(g.norm(e, "ln"), g.dim("ff", width=1, base_size=64), "W", base_uses=128)
    g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=1))
    d_ = derive_for(g, ADAM)
    p = collisions(8, 16, vocab=256)
    reads = {x.tensor: x for x in fw.report(d_, ADAM, p, "width", (1, 4))}
    assert reads["W"].undetermined is None and "new coordinate space" in reads["head"].undetermined
    (record,) = (s for s in fw.declare(d_, ADAM, p).stated if s.name == "undetermined finite-width reads")
    assert "head" in record.statement
    with pytest.raises(DerivationError, match="which the derivation states bounds it"):
        fw.declare(d_, ADAM, {"head": declared(40.0, "a test's declared P_eff")})


def test_a_parameter_with_several_reads_has_its_drift_undetermined():
    """A matrix used twice (shared): each use keeps its meeting, but which sets the lr is not derived, so no drift."""
    g = Graph()
    features, d = g.dim("features", width=1, base_size=32), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W_in", base_uses=200)
    h = g.linear(g.act(g.linear(h, d, "A", base_uses=200), "tanh", "t"), d, "B", shared="A", base_uses=200)
    g.loss(g.linear(h, g.dim("vocab", base_size=50), "head", base_uses=200))
    reads = {x.tensor: x for x in fw.report(derive_for(g, ADAM), ADAM, declared(40.0, "a test's declared P_eff"),
                                            "width", (1, 2))}
    for tensor in ("A", "B"):
        assert "2 uses" in reads[tensor].undetermined and not reads[tensor].widths
        assert reads[tensor].law == law(40.0)
    assert reads["W_in"].undetermined is None and reads["W_in"].widths


def test_a_tied_read_is_undetermined_when_the_law_misses_its_other_use():
    """W's first use is covered, its second (past gelu) is not: W still has two uses setting its lr, so no drift."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=256), g.dim("d", width=1, base_size=32)
    e = g.norm(g.linear(g.input("ids", vocab), d, "embed", base_uses=128), "ln")
    h1 = g.linear(e, d, "W", base_uses=128)
    h2 = g.linear(g.act(h1, "gelu", "act"), d, "W2", shared="W", base_uses=128)
    g.loss(g.linear(h2, g.dim("out", base_size=10), "head", base_uses=128))
    reads = {x.tensor: x for x in fw.report(derive_for(g, ADAM), ADAM, collisions(8, 16, vocab=256), "width", (1, 4))}
    assert reads["W"].law is not None and "2 uses" in reads["W"].undetermined and not reads["W"].widths
    assert reads["W2"].law is None

"""Contractions as user terms: compare kernels, VJPs and coefficient problems."""
from dataclasses import replace

import pytest

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, measurable, parameterize
from tensor_engine.assumptions import CONTRACT_FORWARD_PRODUCT_LAW
from tensor_engine.defn import term as t
from tensor_engine.objectives import CROSS_ENTROPY
from tests.test_defn_canonical import _execution


def _result(g, y):
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    result = derive_for(g, ADAM)
    rules = parameterize(result, ADAM)
    assert not result.unsettled and not result.issues and not result.unsound and not result.violations
    assert result.stepped == rules.keys() == g.params.keys() and all(not r.refused for r in rules.values())
    return ({k: (r.init_std, r.multiplier, r.lr, r.eps, r.weight_decay) for k, r in rules.items()},
            result.forward, result.numeric_scales, result.stated)


def _coefficients(case, define):
    g = Graph(seq=Mono.of(seq=1)) if case == "broadcast_key" else Graph()
    d = g.dim("d", width=1, base_size=8)
    h = g.linear(g.input("x", g.dim("in", base_size=4), encoding="dense"), d, "lift")
    if case in ("transposed_weight", "linear_transpose", "linear_weight_first"):
        out_dim = g.dim("transposed", width=1, base_size=5) if case == "transposed_weight" else d
        i, j = t.feature(out_dim, "/out"), t.feature(d)
        x = t.Input((t.B, t.P, j), 0)
        w = t.Param((j, i) if case != "linear_weight_first" else (i, j))
        args = (x, w) if case == "linear_transpose" else (w, x)
        source = t.ein((t.B, t.P, i), *args)
        if not define:
            return _result(g, g.linear(h, out_dim, "probe"))
        y = g.define(t.Defn(source), [h], "probe")
        _execution(case, source, [h], [y.producer], y)
        return _result(g, y)

    head = (g.dim("groups", base_size=2),) if case in ("grouped", "broadcast_key", "two_features") else ()
    dims = (*head, d)
    q, k = [g.linear(h, dims, name) for name in "qk"]
    # At growing length, avoid a shared-input overlap with vanishing logits (only an upper bound).
    context = g.input("context", h.dims, encoding="dense") if case == "broadcast_key" else h
    v = g.linear(context, dims, "v")
    key = t.Label("index", t.KEY)
    x, z, values = (t.Input((t.B, axis, *t.features(dims)), i) for i, axis in enumerate((t.P, key, key)))
    over = dims if case == "two_features" else (d,)
    out = (t.B, t.P, key, *t.features(dims[:-len(over)]))
    scores = t.ein(out, *((z, x) if case == "swap" else (x, z)))
    if case == "scores_reduce":
        scores = t.red("sum", x.labels[-1:], t.co("mul", x, z))
    xs = [q, k]
    source = scores
    gate = {"sigmoid_attention": "sigmoid", "reverse_gate": "sigmoid",
            "tanh_attention": "tanh", "silu_attention": "silu"}.get(case)
    if gate:
        weights = t.co(gate, t.co("mul", scores, t.Const((), .25)))
        source = t.ein(x.labels, *((values, weights) if case == "reverse_gate" else (weights, values)))
        xs.append(v)
    elif case == "temperature":
        source = t.co("div", scores, t.Const((), 2))
    elif case == "broadcast_key":
        weights = t.Input((t.B, t.P, *t.features(head)), 2)
        source = t.ein((t.B, t.P, key), scores, weights)
        xs.append(g.linear(h, head, "per_query"))
    start = len(g.ops)
    if define:
        y = g.define(t.Defn(source), xs, "probe")
        _execution(case, source, xs, g.ops[start:], y)
    else:
        y = g.contract(q, k, over, "probe" if source is scores else "probe_0")
        if gate:
            y = g.scale(y, Mono(), "probe_1", base_factor=.25)
            y = g.attend(g.act(y, gate, "probe_2"), v, "probe")
        elif case == "temperature":
            y = g.scale(y, Mono(), "probe", base_factor=.5)
        elif case == "broadcast_key":
            y = g.mix(xs[-1], y, head, "probe", keys=g.counts.seq)
    if not gate:
        y = g.attend(g.softmax(y, "weights", mask="none"), v, "mix")
    return _result(g, y)


@pytest.mark.parametrize("case", ["scores_ein", "scores_reduce", "transposed_weight", "sigmoid_attention",
                                  "linear_transpose", "linear_weight_first", "swap", "grouped", "broadcast_key",
                                  "two_features", "temperature", "reverse_gate", "tanh_attention", "silu_attention"])
def test_coefficients(case):
    assert _coefficients(case, True) == _coefficients(case, False)


def test_key_counts_are_checked_and_product_evidence_needs_the_core(monkeypatch):
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    xs = [g.linear(x, d, name) for name in "qk"]
    q, key = t.P, t.Label("key", t.KEY, count=g.counts.seq)
    a, b = [t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((q, key))]
    score = t.ein((t.B, q, key), a, b)
    wrong = replace(key, count=Mono.of(width=1))
    with pytest.raises(DerivationError):
        g.define(t.Defn(t.ein((t.B, q, wrong), a, replace(b, labels=(t.B, wrong, t.feature(d))))), xs, "bad")
    op = g.define(t.Defn(score), xs, "scores").producer
    facts = measurable.analyse(g)
    assert CONTRACT_FORWARD_PRODUCT_LAW in measurable.discharged(op, facts)
    monkeypatch.setattr(core, "_LIB", None)
    assert CONTRACT_FORWARD_PRODUCT_LAW not in measurable.discharged(op, facts)
    with pytest.raises(DerivationError, match="verified contraction moments"):
        g.define(t.Defn(score), xs, "unproved")


def test_mixed_value_with_extra_position_and_swapped_ports():
    def coefficients(define):
        g = Graph()
        d, n = g.dim("d", width=1, base_size=8), g.dim("copies", base_size=2)
        x = g.input("x", g.dim("feats", base_size=4), encoding="dense")
        x.layout = (*x.layout[:2], 2, *x.dims)
        h = g.linear(x, d, "lift")
        w, v = g.linear(h, n, "w"), g.linear(h, (n, d), "v")
        lead = (t.B, t.P, t.Label("replica", t.POSITION, width=1))
        values = t.Input((*lead, *t.features(v.dims)), 0)
        weights = t.Input((*lead, *t.features(w.dims)), 1)
        out = t.ein((*lead, t.feature(d)), values, weights)
        if define:
            ambiguous = replace(lead[-1], width=None)

            def unplaced(x):
                return replace(x, labels=tuple(ambiguous if l == lead[-1] else l for l in x.labels))

            wrong = replace(unplaced(out), args=(unplaced(values), unplaced(weights)))
            with pytest.raises(DerivationError, match="variable-width"):
                g.define(t.Defn(wrong), [v, w], "bad")
        y = g.define(t.Defn(out), [v, w], "mix") if define else g.mix(w, v, n, "mix")
        assert y.producer.inputs == (w, v)
        if define:
            _execution("mix", out, [v, w], (y.producer,), y, (2, 3, 2))
        return _result(g, y)

    assert coefficients(True) == coefficients(False)


def test_coefficient_uses_the_declared_obligation_not_its_name(monkeypatch):
    from tensor_engine import claims, rulelang as r
    from tensor_engine.assumptions import UNCORRELATED_SUMMED_COORDINATES
    from tests.test_defn_premises import _mix

    g, op, primitive = _mix()
    facts = measurable.analyse(g)
    dw, dv = primitive.rule_set.backward

    def discharged(law, count=None, factor=None):
        monkeypatch.setattr(claims, "OTHER", law, raising=False)
        call = replace(dw.e.e, name="OTHER")
        guard = replace(dw, e=replace(dw.e, e=call))
        if count is not None or factor is not None:
            args = dict(call.args)
            count = count or args["count"]
            args["factor"] = factor or args["factor"]
            args.update(count=count, mean=r.Sum(args["noise"], r.common_part(count, r.Str("gradient_coherence"))))
            call = replace(call, args=tuple(args.items()))
            guard = replace(dw, over=count, e=replace(dw.e, over=count, e=call))
        primitive.rule_set = replace(primitive.rule_set, backward=(guard, dv))
        return primitive.certificates(op)[UNCORRELATED_SUMMED_COORDINATES](facts, op)

    law = replace(claims.COEFFICIENT_GRADIENT, name="other", used_by="new reader")
    terms = tuple(tuple((k, v * 2 if k == "count" else v) for k, v in row) for row in law.terms)
    assert not discharged(replace(law, rests=()))
    assert not discharged(replace(law, terms=terms))
    assert 0 in primitive.unattained_inputs(op, law, g)
    assert not discharged(law, r.ONE_)
    assert 0 in primitive.unattained_inputs(op, law, g)
    assert not discharged(law, r.If(r.Flag("factor_unknown"), dw.over, r.ONE_))
    assert 0 in primitive.unattained_inputs(op, law, g)
    assert not discharged(law, factor=r.ONE_)
    assert 0 in primitive.unattained_inputs(op, law, g)
    with monkeypatch.context() as m:
        primitive.rule_set = replace(primitive.rule_set, backward=(dw, dv))
        m.setattr(claims, "COEFFICIENT_GRADIENT", replace(claims.COEFFICIENT_GRADIENT, terms=terms))
        assert not primitive.certificates(op)[UNCORRELATED_SUMMED_COORDINATES](facts, op)
        assert 0 in primitive.unattained_inputs(op, law, g)
        m.setitem(claims.CLAIMS, claims.COEFFICIENT_GRADIENT.name, claims.COEFFICIENT_GRADIENT)
        assert not primitive.certificates(op)[UNCORRELATED_SUMMED_COORDINATES](facts, op)
        assert 0 in primitive.unattained_inputs(op, law, g)
    with monkeypatch.context() as m:
        common = claims.EQUICORRELATED_SUM
        wrong = replace(common, terms=tuple(tuple((k, v * 2) for k, v in row) for row in common.terms))
        m.setattr(claims, "EQUICORRELATED_SUM", wrong)
        m.setitem(claims.CLAIMS, common.name, wrong)
        assert not discharged(law)
        assert 0 in primitive.unattained_inputs(op, law, g)
    assert discharged(law)
    assert not primitive.unattained_inputs(op, law, g)
    monkeypatch.setattr(core, "_LIB", None)
    assert not discharged(law)
    assert 0 in primitive.unattained_inputs(op, law, g)


def test_permuted_result_or_one_sided_sum_is_not_the_same_contraction():
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    groups = g.dim("groups", base_size=3)
    xs = [g.input(s, (groups, d), encoding="dense") for s in ("q", "k")]
    key = t.Label("index", t.KEY)
    h, f = t.features((groups, d))
    a, b = [t.Input((t.B, axis, h, f), i) for i, axis in enumerate((t.P, key))]
    for wrong in (t.ein((t.B, key, t.P, h), a, b), t.ein((t.B, t.P, key, f), a, b),
                  t.ein((t.B, t.P, key, h), a, replace(b, labels=(t.B, key, h, t.feature(d, "/independent"))))):
        with pytest.raises(DerivationError):
            g.define(t.Defn(wrong), xs, "bad")
        assert not g.ops
    assert g.define(t.Defn(t.ein((t.B, t.P, key, h), a, b)), xs, "ok").dims == (groups,)


def test_a_key_and_feature_sum_needs_a_joint_law():
    g = Graph()
    d = g.dim("d", width=1)
    f = t.feature(d)
    key = t.Label("index", t.KEY)
    w, v = t.Input((t.B, t.P, key, f), 0), t.Input((t.B, key, f), 1)
    a, b = [g.input(s, d, encoding="dense") for s in ("w", "v")]
    a.layout = ("batch", g.counts.seq, g.counts.seq, d)
    with pytest.raises(DerivationError, match="joint sum law for feature label d and key label index"):
        g.define(t.Defn(t.ein((t.B, t.P), w, v)), [a, b], "mixed")


def _missing_block_laws():
    g = Graph()
    d, h = t.features((g.dim("d", width=1), g.dim("head", base_size=2)))
    b, p = t.Label("examples", t.BATCH), t.Label("site", t.POSITION)
    q, k = t.Label("query", t.POSITION), t.Label("memory", t.KEY)
    other = t.Label("context", t.KEY)
    entries = t.Label("layers", t.ENTRIES)
    yield (b, p, d), (b, q, d), (b, p, q), "adjoint sum law for multiple query labels site and query"
    yield (b, p, d), (p, d), (b, p), "adjoint sum law for exclusive batch label examples"
    yield (b, p, d), (b, k, d), (p, k), "sum law for summed batch label examples"
    yield (b, p, d), (b, p, d, h), (b, h), "sum law for summed position label site"
    yield (b, p, d), (b, k, d, h), (b, p, k, h), "joint sum law for feature label head and key label memory"
    yield (b, p, k, h), (b, k, d), (b, p, h, d), "joint sum law for feature label head and position label site"
    yield (b, p, d), (b, k, d, h), (b, p, k), "one-sided sum law for label head"
    yield (b, p, d), (b, k, d), (b, p, k, h), "broadcast law for new output label head"
    yield (b, k, d), (b, other, d), (b, k, other), "sum law for multiple key labels memory and context"
    yield (b, p, d), (b, entries, d), (b, p, entries), "block law for label layers"
    yield (b, p, d), (b, d), (b, p), "adjoint sum law for query label site without a key"
    yield (b, k, d), (b, k, d, h), (b, d, h), "sum law for key label memory without a query"
    yield (b, p, k, d), (b, k, d), (b, p, k), "pair law for key label memory retained on both operands"
    yield (b, p, k, d), (b, d), (b, p, k), "pair law for key label memory retained only on the query operand"


@pytest.mark.parametrize("left,right,out,missing", _missing_block_laws())
def test_missing_block_law_names_the_labels(left, right, out, missing):
    g = Graph()
    xs = [g.input(name, tuple(l.dim for l in labels if l.dim is not None), encoding="dense")
          for name, labels in (("x", left), ("y", right))]
    source = t.ein(out, t.Input(left, 0), t.Input(right, 1))
    with pytest.raises(DerivationError, match=missing):
        g.define(t.Defn(source), xs, "unsupported")
    assert not g.ops


def _check_conditional_premises(monkeypatch, g, source, xs, primitive):
    from tensor_engine.primitives.base import Primitive
    reader = type(primitive).own_stated

    def missing(self, op, assumptions=None):
        return reader(self, op) if assumptions is None else Primitive.own_stated(self, op, assumptions)

    with monkeypatch.context() as m:
        m.setattr(type(primitive), "own_stated", missing)
        with pytest.raises(DerivationError, match="premises"):
            g.define(source, xs, "missing")
        assert "missing" not in g.tensors


def test_a_kernel_with_a_missing_adjoint_cannot_bind_the_derived_program(monkeypatch):
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1)
    xs = [g.input(s, d, encoding="dense") for s in ("q", "k")]
    key = t.Label("index", t.KEY)
    a, b = [t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key))]
    scores = t.Defn(t.ein((t.B, t.P, key), a, b))
    y = g.define(scores, xs, "clean")
    primitive = of(y.producer)
    declared = primitive.rule_set
    _check_conditional_premises(monkeypatch, g, scores, xs, primitive)
    from tensor_engine.primitives.base import Primitive
    with monkeypatch.context() as m:
        m.setattr(type(primitive), "own_stated", Primitive.own_stated)
        with pytest.raises(DerivationError, match="premises"):
            g.define(scores, xs, "missing")
    da, db = declared.backward
    left, right = dict(da.args), dict(db.args)
    left["count"] = right["count"]
    left["mean"] = type(left["mean"])(left["noise"], right["mean"].parts[-1])
    wrong = replace(da, args=tuple(left.items()))
    monkeypatch.setitem(vars(primitive), "rule_set", replace(declared, backward=(wrong, db)))
    with pytest.raises(DerivationError, match="counts|adjoint sum laws"):
        g.define(scores, xs, "broken")
    monkeypatch.setitem(vars(primitive), "rule_set", replace(declared, backward=declared.backward[:1]))
    with pytest.raises(DerivationError, match="claim program|adjoint sum laws"):
        g.define(scores, xs, "broken")
    assert "broken" not in g.tensors


def test_a_summed_square_of_one_subterm_reads_the_square_sum_law_and_a_shared_source_product_refuses():
    """|x|^2 spelled three ways is a sum of nonnegative squares (its mean n E[x^2]), read under `SQUARE_KURTOSIS`
    (`sum_of_squares`): entries of n^(-1/2) sum to exactly order 1. x tanh(x) over two ports multiplies two different
    subterms of one source: still refused."""
    from tensor_engine.assumptions import SQUARE_KURTOSIS
    for k in range(3):
        g = Graph()
        d = g.dim("d", width=1)
        raw = g.scale(g.input("x", d, encoding="dense"), Mono.of(width="-1/2"), "small")
        x, z = (t.Input((t.B, t.P, t.feature(d)), i) for i in range(2))
        dot = (t.ein((t.B, t.P), x, x), t.ein((t.B, t.P), x, z), t.red("sum", x.labels[-1:], t.co("mul", x, z)))[k]
        y = g.define(t.Defn(dot), [raw, raw], "dot")
        square = y.producer.inputs[0].producer
        assert (y.producer.kind, square.kind, square.inputs) == ("feature_reduce", "mul", (raw, raw)), k
        assert SQUARE_KURTOSIS in g.stated, k
        g.loss(g.linear(g.expand(y, (g.dim("one", base_size=1),), "lift", new=(0,)), g.dim("out"), "head"))
        forward = derive_for(g, ADAM).forward
        assert (forward[square.output.name], forward["dot"]) == (Mono.of(width=-1), Mono()), k
    g = Graph()
    d = g.dim("d", width=1)
    raw = g.input("x", d, encoding="dense")
    x, z = (t.Input((t.B, t.P, t.feature(d)), i) for i in range(2))
    with pytest.raises(DerivationError, match="joint fourth-moment"):
        g.define(t.Defn(t.ein((t.B, t.P), x, z)), [raw, g.act(raw, "tanh", "y")], "dot")
    assert SQUARE_KURTOSIS not in g.stated


def test_equal_counts_do_not_identify_query_and_key_axes():
    from tensor_engine.defn.queries import carries
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    p = g.softmax(g.contract(q, k, d, "scores"), "weights", mask="none")
    op = g.attend(p, v, "read").producer
    out = of(op).defn(op).out
    w, values = out.args
    batch, query, key = w.labels
    assert query.count == key.count and carries(op, out)
    swapped = replace(w, labels=(batch, key, query))
    assert carries(op, replace(out, args=(swapped, values))) is None
    assert carries(op, replace(out, labels=out.labels[::-1])) is None
    for invalid in (t.Label("row", t.POSITION), t.feature(d, "/batch")):
        def change(x):
            return replace(x, labels=(invalid, *x.labels[1:]))
        assert carries(op, replace(change(out), args=(change(w), change(values)))) is None


def test_weighted_sum_requires_its_premises_and_the_core(monkeypatch):
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1)
    n = g.dim("n", base_size=3)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    probs = g.softmax(g.contract(q, k, d, "scores"), "weights", mask="none")
    weights = g.input("w", n, encoding="dense")
    values = g.input("x", (n, d), encoding="dense")
    for axis, xs in [(t.Label("index", t.KEY, width=1), [probs, v]), (t.feature(n), [weights, values])]:
        a = t.Input((t.B, t.P, axis), 0)
        lead = (t.B,) if axis.sort == t.KEY else (t.B, t.P)
        b = t.Input((*lead, axis, t.feature(d)), 1)
        source = t.Defn(t.ein((t.B, t.P, t.feature(d)), a, b))
        y = g.define(source, xs, "clean_" + axis.name)
        _check_conditional_premises(monkeypatch, g, source, xs, of(y.producer))
        with monkeypatch.context() as m:
            from tensor_engine.primitives.base import Primitive
            m.setattr(type(of(y.producer)), "own_stated", Primitive.own_stated)
            with pytest.raises(DerivationError, match="premises"):
                g.define(source, xs, "missing")
        with monkeypatch.context() as m:
            m.setitem(vars(of(y.producer)), "assumes", ())
            with pytest.raises(DerivationError, match="premises"):
                g.define(source, xs, "missing")
        with monkeypatch.context() as m:
            m.setattr(core, "_LIB", None)
            with pytest.raises(DerivationError, match="verified contraction moments"):
                g.define(source, xs, "missing")
        assert "missing" not in g.tensors


@pytest.mark.parametrize("q_extent,k_extent", [(2, None), (None, 2), (None, "independent")])
def test_position_multiplicity_follows_the_physical_axis(q_extent, k_extent):
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import key_position_count
    from tensor_engine.rulelang.semantics import quantity

    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    q, k = [g.input(s, d, encoding="dense") for s in ("q", "k")]
    query = g.counts.seq if q_extent is None else Mono()
    keys = g.counts.seq if k_extent is None else Mono()
    if q_extent is not None:
        q.layout = ("batch", q_extent, d)
    if k_extent == "independent":
        keys = Mono.of(context=1)
        k.layout = ("batch", keys, d)
        g.counts.position_extents[k.name, 1] = (5, keys)
        k_extent = ("input", k.name, 1)
    elif k_extent is not None:
        k.layout = ("batch", k_extent, d)
    a, b = [t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate(
        (t.position(query), t.Label("index", t.KEY, count=keys)))]
    out = t.ein((t.B, a.labels[1], b.labels[1]), a, b)
    op = g.define(t.Defn(out), [q, k], "pairs").producer
    da, db = of(op).rule_set.backward
    assert quantity(dict(da.args)["count"], op) == keys
    assert quantity(dict(db.args)["count"], op) == query
    assert key_position_count(op) == k_extent


@pytest.mark.parametrize("repeated", [False, True])
def test_partial_coherence_still_needs_the_orthogonal_complement(monkeypatch, repeated):
    from tensor_engine.assumptions import Assumptions, CONTRACT_FORWARD_MOMENTS
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import Primitive

    g = Graph()
    d = g.dim("a", width=1)
    dims = (d, d, d) if repeated else (d, g.dim("b", heads=1), g.dim("c", groups=1))
    xs = [g.input(s, dims, encoding="dense") for s in ("q", "k")]
    key = t.Label("index", t.KEY)
    a, b = [t.Input((t.B, axis, *t.features(dims)), i) for i, axis in enumerate((t.P, key))]
    scores = t.Defn(t.ein((t.B, t.P, key), a, b))
    op = g.contract(*xs, dims, "reference").producer
    primitive = of(op)
    reader = type(primitive).own_stated
    partial = Assumptions(init_coherent=((op.output, tuple(d.name for d in dims[:2])),))
    assert CONTRACT_FORWARD_MOMENTS in primitive.own_stated(op, partial)

    def missing(self, op, assumptions=None):
        if assumptions and assumptions.init_coherent and len(assumptions.init_coherent[0][1]) == 2:
            return Primitive.own_stated(self, op, assumptions)
        return reader(self, op, assumptions)

    clean = g.define(scores, xs, "clean").producer
    bound = Assumptions(init_coherent=((clean.output, tuple(d.name for d in dims[:2])),))
    assert primitive.own_stated(clean, bound) == primitive.own_stated(op, partial)
    monkeypatch.setattr(type(primitive), "own_stated", missing)
    assert CONTRACT_FORWARD_MOMENTS not in primitive.own_stated(op, partial)
    with pytest.raises(DerivationError, match="premises"):
        g.define(scores, xs, "missing")


def test_a_carried_position_cannot_hide_a_broadcast_adjoint():
    g = Graph(seq=Mono.of(seq=1))
    n, d = g.dim("copies", base_size=3), g.dim("d", width=1)
    w = g.input("w", n, encoding="dense")
    v = g.input("v", (n, d), encoding="dense")
    a, b = [t.Input((t.B, t.P, *t.features(x.dims)), i) for i, x in enumerate((w, v))]
    source = t.Defn(t.ein((t.B, t.P, t.feature(d)), a, b))
    w.layout = ("batch", 1, n)
    with pytest.raises(DerivationError, match="carried position"):
        g.define(source, [w, v], "hidden")


def test_key_insertion_and_carried_extents_are_bound_to_executed_pair_axes():
    g = Graph(seq=Mono.of(seq=1))
    n, d = g.dim("copies", base_size=3), g.dim("d", width=1)
    w = g.input("w", n, encoding="dense")
    v = g.input("v", (n, d), encoding="dense")
    w.layout = ("batch", g.counts.seq, 2, n)
    v.layout = ("batch", g.counts.seq, 2, 2, n, d)
    key = t.Label("index", t.KEY, width=1)
    carried = t.Label("replica", t.POSITION, width=1)
    lead = (t.B, t.P, carried)
    weights = t.Input((*lead, t.feature(n)), 0)
    values = t.Input((*lead, key, t.feature(n), t.feature(d)), 1)
    out = t.ein((*lead, key, t.feature(d)), weights, values)
    # Equal extents do not permit inserting a singleton before the replica instead of after.
    with pytest.raises(DerivationError, match="key insertion"):
        g.define(t.Defn(out), [w, v], "ambiguous")

    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "values")]
    q.layout = k.layout = ("batch", g.counts.seq, 1, d)
    v.layout = ("batch", g.counts.seq, g.counts.seq, d)
    a, b, values = (t.Input((t.B, axis, carried, t.feature(d)), i)
                    for i, axis in enumerate((t.P, key, key)))
    scores = t.ein((t.B, t.P, key, carried), a, b)
    out = t.ein(a.labels, scores, values)
    with pytest.raises(DerivationError, match="carried position"):
        g.define(t.Defn(out), [q, k, v], "broadcast")
    assert not g.ops


def test_key_gram_requires_no_other_position_on_the_values():
    from types import SimpleNamespace
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    p = g.softmax(g.contract(q, k, d, "scores"), "weights", mask="none")
    op = g.attend(p, v, "read").producer
    ctx = SimpleNamespace(notes={}, seq_len=3, position_count=lambda _: 3, position_axis=None)
    weights = of(p.producer).predict(p.producer, [(1., 0.)], ctx)
    moments = [weights, (1., 0.)]
    assert of(op).predict(op, moments, ctx)[0] > 0
    v.layout = (*v.layout[:2], 2, d)
    with pytest.raises(FirstStepRefused, match="moment law"):
        of(op).predict(op, moments, ctx)


@pytest.mark.parametrize("queries", [1, 2])
def test_pair_mixture_cannot_conflate_fixed_and_sequence_query_extents(queries):
    g = Graph()
    d, h = g.dim("d", width=1), g.dim("heads", base_size=2)
    q, k = [g.input(s, (h, d), encoding="dense") for s in ("q", "k")]
    q.layout = ("batch", queries, h, d)
    w = g.input("w", h, encoding="dense")
    key = t.Label("index", t.KEY)
    a, b = [t.Input((t.B, axis, *t.features((h, d))), i) for i, axis in enumerate((t.P, key))]
    scores = t.ein((t.B, t.P, key, t.feature(h)), a, b)
    weights = t.Input((t.B, t.P, t.feature(h)), 2)
    out = t.Defn(t.ein((t.B, t.P, key), scores, weights))
    with pytest.raises(DerivationError, match="carried position"):
        g.define(out, [q, k, w], "bad")
    assert not g.ops
    w.layout = ("batch", queries, h)
    assert g.define(out, [q, k, w], "retry").dims == ()


@pytest.mark.parametrize("positions", [1, 2])
def test_projection_preserves_the_recorded_position_witness(positions):
    from tensor_engine.primitives.base import key_position_count

    g = Graph()
    d, h = g.dim("d", width=1), g.dim("heads", base_size=2)
    q, k = [g.input(s, (h, d), encoding="dense") for s in ("q", "k")]
    memory = g.input("memory", d, encoding="dense")
    g.linear(q, d, "warm")  # populate the incremental axis map before recording the memory extent
    g.counts.position_extents[memory.name, 1] = (positions, Mono())
    w = g.linear(memory, h, "w")
    projected = g.linear(memory, (h, d), "projected")
    key = t.Label("index", t.KEY)
    a, b = [t.Input((t.B, axis, *t.features((h, d))), i) for i, axis in enumerate((t.P, key))]
    score = t.ein((t.B, t.P, key, t.feature(h)), a, b)
    weights = t.Input((t.B, t.P, t.feature(h)), 2)
    mixture = t.Defn(t.ein((t.B, t.P, key), score, weights))
    with pytest.raises(DerivationError, match="carried position"):
        g.define(mixture, [q, k, w], "bad")
    pair = g.define(t.Defn(score), [q, projected], "pairs")
    assert key_position_count(pair.producer) == ("input", memory.name, 1)
    assert g.define(mixture, [projected, k, w], "matched").dims == ()


def test_key_row_keeps_the_finite_count_for_first_step_score_energy():
    from types import SimpleNamespace
    from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import key_position_count
    from tensor_engine.primitives.softmax import first_step_rows

    g = Graph()
    d = g.dim("d", width=1)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    k.layout = v.layout = ("batch", 2, d)
    key = t.Label("index", t.KEY)
    a, b, values = (t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key, key)))
    scores = t.ein((t.B, t.P, key), a, b)
    term = t.Defn(t.ein(a.labels, t.softmax(scores, key), values))
    g.define(term, [q, k, v], "read")
    score, row, read = g.ops
    assert all(key_position_count(op) == 2 for op in (score, row, read))
    explicit = g.softmax(g.contract(q, k, d, "dot", key_count=2), "p", mask="none", key_count=2)

    def energy(op):
        ctx = SimpleNamespace(notes={}, seq_len=1, position_count=lambda n: 1 if n is None else n, position_axis=None)
        of(op).predict(op, [(1., 0.)], ctx)
        sc = SimpleNamespace(ctx=ctx, extent=lambda _: 1, seq_len=1)
        rows = first_step_rows(op, [SimpleNamespace(score_classes=None)], sc, SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
        return 0 if rows is None else rows.energy

    assert energy(row) == energy(explicit.producer) > 0


def test_precomputed_rows_use_their_own_key_and_query_scales():
    from tensor_engine.primitives.base import key_position_count
    from tensor_engine.primitives.softmax import ATTENDING, VISIBLE
    from tensor_engine.rulelang.semantics import quantity

    g = Graph(seq=Mono.of(seq=1))
    h, d = g.dim("heads", base_size=2), g.dim("width", width=1)
    scores = g.input("scores", h, encoding="dense")
    scores.layout = ("batch", g.counts.seq, 2, h)
    v = g.input("v", (h, d), encoding="dense")
    v.layout = ("batch", 2, h, d)
    key = t.Label("index", t.KEY, width=1)
    a = t.Input((t.B, t.P, key, t.feature(h)), 0)
    b = t.Input((t.B, key, *t.features(v.dims)), 1)
    out = t.ein((t.B, t.P, *t.features(v.dims)), t.softmax(a, key), b)
    y = g.define(t.Defn(out), [scores, v], "read")
    p = g.softmax(scores, "weights", mask="none", keys=Mono(), queries=g.counts.seq, key_count=2)
    ref = g.attend(p, v, "ref", keys=Mono(), queries=g.counts.seq, key_count=2)

    def coefficients(op):
        return -quantity(VISIBLE, op), quantity(ATTENDING, op), key_position_count(op)

    assert coefficients(g.ops[0]) == coefficients(p.producer) == (Mono(), g.counts.seq, 2)
    assert coefficients(y.producer) == coefficients(ref.producer)


def test_permuted_pair_needs_a_layout_transport():
    g = Graph()
    d = g.dim("d", width=1)
    xs = [g.input(s, d, encoding="dense") for s in ("q", "k")]
    key = t.Label("index", t.KEY)
    a, b = [t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key))]
    with pytest.raises(DerivationError, match="permutation"):
        g.define(t.Defn(t.ein((t.B, key, t.P), a, b)), xs, "transposed")
    assert not g.ops
    assert g.define(t.Defn(t.ein((t.B, t.P, key), a, b)), xs, "ordered").dims == ()


def test_lowering_is_independent_of_duplicate_declarations(monkeypatch):
    from tensor_engine.primitives import PRIMITIVES, of

    g = Graph()
    d = g.dim("d", width=1)
    xs = [g.input(s, d, encoding="dense") for s in ("q", "k")]
    primitive = of(g.contract(*xs, d, "reference").producer)
    class Incompatible(type(primitive)):
        @staticmethod
        def contract(*args, **kwargs):
            raise AssertionError("an unrelated declaration selected a builder")

    monkeypatch.setitem(PRIMITIVES, "another", Incompatible())
    assert _coefficients("scores_ein", True) == _coefficients("scores_ein", False)


def test_count_provenance_follows_the_quantity_reader(monkeypatch):
    from tensor_engine import rulelang as r
    from tensor_engine.primitives import of
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.rulelang import semantics
    from tensor_engine.rulelang.vocabulary import VARS, Size

    g = Graph()
    n, d = (g.dim(name, base_size=3) for name in ("copies", "features"))
    w = g.input("w", n, encoding="dense")
    v = g.input("v", (n, d), encoding="dense")
    a, b = [t.Input((t.B, t.P, *t.features(x.dims)), i) for i, x in enumerate((w, v))]
    source = t.Defn(t.ein((t.B, t.P, t.feature(d)), a, b))
    primitive = of(g.mix(w, v, n, "reference").producer)
    dw, dv = primitive.rule_set.backward
    leaf = count = r.Var("renamed")
    # A shared diamond of empty counts must not expand into a tree of evaluations.
    for _ in range(14):
        count = r.Sum(count, count)
    changed = replace(dv, over=count, e=r.Sum(dv.e.parts[0], r.aligned_gain(count, r.Str("gradient_coherence"))))
    monkeypatch.setitem(vars(primitive), "rule_set", replace(primitive.rule_set, backward=(dw, changed)))
    calls = []
    original = semantics._EVALUATORS[r.Var]

    def measured(node, env):
        if node is leaf:
            calls.append(node)
        return original(node, env)

    monkeypatch.setitem(semantics._EVALUATORS, r.Var, measured)
    monkeypatch.setitem(VARS, "renamed", Size("targets"))
    op = g.define(source, [w, v], "clean").producer
    calls.clear()
    assert primitive.backward(op, [Mono(), Mono()], Mono(), None, Mono(), Assumptions()) == [Mono(), Mono()]
    assert len(calls) == 1
    monkeypatch.setitem(VARS, "renamed", VARS["input_size"])
    with pytest.raises(DerivationError, match="counts"):
        g.define(source, [w, v], "wrong")


def test_matrix_premises_are_checked_even_without_count_holes(monkeypatch):
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import Primitive

    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    i, j = t.feature(d, "/out"), t.feature(d)
    source = t.Defn(t.ein((t.B, t.P, i), t.Input((t.B, t.P, j), 0), t.Param((i, j))))
    y = g.define(source, [x], "clean")
    monkeypatch.setattr(type(of(y.producer)), "own_stated", Primitive.own_stated)
    with pytest.raises(DerivationError, match="premises"):
        g.define(source, [x], "missing")
    assert "missing" not in g.params


def test_a_mutated_claim_export_cannot_redefine_the_pair_law(monkeypatch):
    from tensor_engine import claims

    g = Graph()
    d = g.dim("d", width=1)
    xs = [g.input(s, d, encoding="dense") for s in ("q", "k")]
    key = t.Label("index", t.KEY)
    a, b = [t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key))]
    scores = t.Defn(t.ein((t.B, t.P, key), a, b))
    assert g.define(scores, xs, "clean").dims == ()
    law = claims.CONTRACT_INIT_FORWARD
    changed = replace(law, terms=claims.CONTRACT_SELF_DIAGONAL.terms)
    monkeypatch.setattr(claims, "CONTRACT_INIT_FORWARD", changed)
    monkeypatch.setitem(claims.CLAIMS, law.name, changed)
    with pytest.raises(DerivationError, match="claim program"):
        g.define(scores, xs, "coherent")
    assert "coherent" not in g.tensors


def test_pair_join_requires_the_same_physical_keys():
    g = Graph()
    d = g.dim("d", width=1)
    q, k, z = (g.input(s, d, encoding="dense") for s in ("q", "k", "z"))
    key = t.Label("index", t.KEY)
    x, y, w = (t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key, key)))
    a, b = (t.ein((t.B, t.P, key), x, other) for other in (y, w))
    source = t.Defn(t.co("add", a, b))
    z.layout = ("batch", 1, d)
    with pytest.raises(DerivationError, match="broadcast adjoint"):
        g.define(source, [q, k, z], "missing")
    assert not g.ops
    k.layout = z.layout
    assert g.define(source, [q, k, z], "clean").dims == ()


def test_an_equivalent_guard_cannot_activate_an_inactive_rank(monkeypatch):
    from copy import deepcopy
    from tensor_engine import claims
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("pair", base_size=2)
    op = g.norm(g.input("x", d, encoding="dense"), "projection", gain=False).producer
    primitive = of(op)
    monkeypatch.setitem(vars(primitive), "rule_set", deepcopy(primitive.rule_set))
    assert not primitive.unattained_inputs(op, claims.RMS_NORM_BACKWARD, g)
    assert primitive.unattained_inputs(op, claims.LAYER_NORM_BACKWARD, g) == {0}


def test_reconstructed_premise_program_must_keep_its_conditions(monkeypatch):
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1)
    q, k, v = (g.input(s, d, encoding="dense") for s in ("q", "k", "v"))
    key = t.Label("index", t.KEY)
    x, y, w = (t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key, key)))
    a = t.ein((t.B, t.P, key), x, y)
    source = t.Defn(t.ein(x.labels, t.softmax(a, key), w))
    ref = g.attend(g.softmax(g.contract(q, k, d, "scores"), "row", mask="none"), v, "ref")
    cls = type(of(ref.producer))
    equivalent = replace(cls.own_stated)
    monkeypatch.setattr(cls, "own_stated", equivalent)
    assert g.define(source, [q, k, v], "ok").dims == ref.dims
    monkeypatch.setattr(cls, "own_stated", replace(equivalent, overlap=()))
    with pytest.raises(DerivationError, match="premises"):
        g.define(source, [q, k, v], "missing")


def test_cartesian_features_and_two_nonempty_adjoint_blocks(monkeypatch):
    def coefficients(define):
        g = Graph()
        n, m, target = [g.dim(name, base_size=2) for name in ("rows", "columns", "target")]
        d = g.dim("d", width=1, base_size=8)
        x = g.input("x", d, encoding="dense")
        w, v = (g.linear(x, (n, m, free), name) for free, name in ((target, "w"), (d, "v")))
        a, b = [t.Input((t.B, t.P, *t.features(u.dims)), i) for i, u in enumerate((w, v))]
        source = t.ein((t.B, t.P, *t.features((target, d))), b, a)
        if define:
            with monkeypatch.context() as patch:
                patch.setattr(core, "_LIB", None)
                with pytest.raises(DerivationError, match="verified contraction moments"):
                    g.define(t.Defn(source), [w, v], "mix")
            y = g.define(t.Defn(source), [w, v], "mix")
            _execution("cartesian", source, [w, v], (y.producer,), y)
        else:
            y = g.mix(w, v, (n, m), "mix")
        return _result(g, y)

    assert coefficients(True) == coefficients(False)


def test_carried_position_join_cannot_expand_before_feature_sum():
    g = Graph(seq=Mono.of(seq=1))
    n, d = g.dim("copies", base_size=3), g.dim("width", width=1)
    w, z = [g.input(s, n, encoding="dense") for s in ("w", "z")]
    v = g.input("v", (n, d), encoding="dense")
    xs = [w, z, v]
    a, b, values = (t.Input((t.B, t.P, *t.features(x.dims)), i) for i, x in enumerate(xs))
    source = t.Defn(t.ein((t.B, t.P, t.feature(d)), t.co("add", a, b), values))
    z.layout = ("batch", 1, n)
    with pytest.raises(DerivationError, match="broadcast adjoint"):
        g.define(source, xs, "hidden")
    assert not g.ops
    z.layout = w.layout
    assert g.define(source, xs, "clean").dims == (d,)


def test_two_growing_feature_counts_cannot_be_replaced_by_one(monkeypatch):
    from tensor_engine import rulelang as r
    from tensor_engine.primitives import of
    from tensor_engine.rulelang.semantics import quantity

    g = Graph()
    d, h = g.dim("d", width=1), g.dim("h", heads=1)
    xs = [g.input(s, (h, d), encoding="dense") for s in ("q", "k")]
    key = t.Label("index", t.KEY)
    x, y = [t.Input((t.B, p, *t.features((h, d))), i) for i, p in enumerate((t.P, key))]
    source = t.Defn(t.ein((t.B, t.P, key), x, y))
    with monkeypatch.context() as m:
        m.setattr(core, "_LIB", None)
        with pytest.raises(DerivationError, match="verified contraction moments"):
            g.define(source, xs, "unsupported")
    op = g.define(source, xs, "joint").producer
    primitive = of(op)
    f = primitive.rule_set.forward
    args = dict(f.then.args)
    assert quantity(args["size"], op) == h.size + d.size
    args["size"] = r.Var("output_size")
    wrong = replace(f, then=replace(f.then, args=tuple(args.items())))
    monkeypatch.setitem(vars(primitive), "rule_set", replace(primitive.rule_set, forward=wrong))
    with pytest.raises(DerivationError, match="counts"):
        g.define(source, xs, "bad")


def test_coefficient_sum_over_the_stream_complement_preserves_the_write():
    """Only the transported coefficient acts on a carried value; the write has its own fresh branch."""
    from tensor_engine.claims import COEFFICIENT_GRADIENT
    from tensor_engine.primitives import of
    from tensor_engine.primitives.hyper_residual import conformance_graph

    g = conformance_graph()
    op = g.tensors["res"].producer
    primitive = of(op)
    fold = primitive.defn(op).out
    transport, _ = fold.step.args
    mixing, = (x for x in transport.args if x is not fold.stream)
    assert primitive.unattained_inputs(op, COEFFICIENT_GRADIENT, g) == {mixing.index}


def test_partial_coherence_cannot_erase_a_fixed_nontrivial_complement():
    from tensor_engine.assumptions import Assumptions, CONTRACT_FORWARD_MOMENTS
    from tensor_engine.primitives import of

    g = Graph()
    d, group = g.dim("d", width=1), g.dim("group", base_size=3)
    dims = d, group
    xs = [g.input(s, dims, encoding="dense") for s in ("q", "k")]
    key = t.Label("index", t.KEY)
    x, y = [t.Input((t.B, axis, *t.features(dims)), i) for i, axis in enumerate((t.P, key))]
    op = g.define(t.Defn(t.ein((t.B, t.P, key), x, y)), xs, "pair").producer

    def stated(*axes):
        conditions = Assumptions(init_coherent=((op.output, tuple(a.name for a in axes)),))
        return of(op).own_stated(op, conditions)

    assert CONTRACT_FORWARD_MOMENTS in stated(d)
    assert CONTRACT_FORWARD_MOMENTS not in stated(d, group)


def test_an_extra_summand_cannot_supply_a_projection_certificate(monkeypatch):
    from tensor_engine import claims, rulelang as r
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("pair", base_size=2)
    op = g.norm(g.input("x", d, encoding="dense"), "projection", gain=False).producer
    primitive = of(op)
    law = claims.RMS_NORM_BACKWARD
    assert not primitive.unattained_inputs(op, law, g)
    grad, = primitive.rule_set.backward
    monkeypatch.setitem(vars(primitive), "rule_set", replace(primitive.rule_set, backward=(r.Sum(grad, r.G),)))
    assert primitive.unattained_inputs(op, law, g) == {0}


def test_position_pullbacks_follow_the_input_edges_not_argument_order():
    from tensor_engine.defn.queries import carries
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1)
    q, k = [g.input(s, d, encoding="dense") for s in ("q", "k")]
    op = g.contract(q, k, d, "scores").producer
    out = of(op).defn(op).out
    dot, factor = out.args
    swapped = replace(out, args=(replace(dot, args=dot.args[::-1]), factor))
    assert carries(op, out) and carries(op, swapped) == carries(op, out)


@pytest.mark.parametrize("spelling", ["sq", "mul", "pow", "unscaled"])
def test_a_univariate_self_product_states_its_higher_moment(spelling):
    from tensor_engine.assumptions import CHART_LAW
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1, base_size=5)
    v = g.input("v", d, encoding="dense")
    x = t.Input((t.B, t.P, t.feature(d)), 0)
    args = {"sq": (x,), "mul": (x, x), "pow": (x, t.Const((), 2))}
    moved = (t.co("mul", x, x) if spelling == "unscaled" else
             t.co("mul", t.Const((), 3.), t.co(spelling, *args[spelling])))
    source = t.red("sum", (t.feature(d),), moved)
    result = g.define(t.Defn(source), [v], "energy")
    _execution(spelling, source, [v], g.ops, result)
    pointwise, _ = g.ops
    assert CHART_LAW in of(pointwise).own_stated(pointwise)


def test_independent_scalar_contraction_and_reduced_product_agree(monkeypatch):
    g = Graph()
    d = g.dim("d", width=1, base_size=5)
    xs = [g.input(s, d, encoding="dense") for s in ("x", "z")]
    x, z = (t.Input((t.B, t.P, t.feature(d)), i) for i in range(2))
    from tensor_engine.assumptions import Assumptions, Coherence
    from tensor_engine.primitives import of
    from tests.test_streammix import _Ctx
    changes = []
    for label, dot in (("contracted", t.ein((t.B, t.P), x, z)),
                       ("reduced", t.red("sum", (t.feature(d),), t.co("mul", x, z)))):
        start = len(g.ops)
        y = g.define(t.Defn(dot), xs, label)
        _execution(label, dot, xs, g.ops[start:], y)
        import torch
        multiply, reduce = g.ops[start:]
        observed = []
        for n in (d.base_size, 3 * d.base_size):
            u = torch.ones(n)
            v = torch.full((n,), 2.)
            observed.append(((u + 1.) * (v + 1.) - u * v).sum().item())
        gains = []
        for alignment in (Coherence.INDEPENDENT, Coherence.ALIGNED):
            ctx = _Ctx(Assumptions(activation_alignment=alignment))
            dx = of(multiply).delta(multiply, [Mono(), Mono()], [Mono(), Mono()], None, ctx)
            moved = [term for change in dx for term in of(reduce).delta(reduce, [Mono()], [change], None, ctx)]
            # The separate reduction states aligned changes, the envelope reached by this common shift.
            assert max(x.value({"width": 3}) for x in moved) == observed[1] / observed[0]
            gains.append(moved)
        changes.append(gains)
    assert changes[0] == changes[1] and all(changes[0])
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match="verified contraction"):
        g.define(t.Defn(t.ein((t.B, t.P), x, z)), xs, "unverified")


@pytest.mark.parametrize("gate", ["sigmoid", "tanh", "silu"])
def test_key_change_on_a_common_value_matches_the_finite_difference(gate):
    import torch
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.primitives import of
    from tensor_engine.primitives.attend import attend
    from tests.test_streammix import _Ctx

    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    key = t.Label("index", t.KEY)
    a, b, values = (t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key, key)))
    score = t.ein((t.B, t.P, key), a, b)
    result = t.ein(a.labels, t.co(gate, score), values)
    op = g.define(t.Defn(result), [q, k, v], "moved").producer
    gains = of(op).delta(op, [Mono(), Mono()], [Mono(), None], None, _Ctx(Assumptions()))

    def change(n):
        weights = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "silu": torch.nn.functional.silu}[gate]
        raw = torch.ones(1, 1, n, dtype=torch.float64)
        common = torch.ones(1, n, 2, dtype=torch.float64)
        return attend(weights(raw * 2), common) - attend(weights(raw), common)

    small, large = change(3), change(9)
    assert torch.all(small != 0)
    torch.testing.assert_close(large, small * max(x.value({"seq": 3}) for x in gains))


def test_rectangular_two_axis_action_against_orthogonal_and_coherent_products():
    """Evaluate the RMS on an exact orthogonal ensemble and an aligned finite change on the same labels."""
    import torch
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.primitives import of
    from tests.test_streammix import _Ctx

    g = Graph()
    i, j = g.dim("i", width=1), g.dim("j", heads=1)
    target, value = g.dim("target", base_size=2), g.dim("value", base_size=3)
    w, v = [g.input(s, (i, j, tail), encoding="dense") for s, tail in (("w", target), ("v", value))]
    a, b = [t.Input((t.B, t.P, *t.features(x.dims)), k) for k, x in enumerate((w, v))]
    source = t.Defn(t.ein((t.B, t.P, t.feature(target), t.feature(value)), b, a))
    op = g.define(source, [w, v], "action").producer
    ctx = _Ctx(Assumptions(init_coherent=()))
    init = of(op).forward(op, [Mono(), Mono()], None, ctx)
    change = of(op).delta(op, [Mono(), Mono()], [Mono(), None], None, ctx)

    def measures(m, n):
        # The rows of the identity times sqrt(m*n) have identity second moment.
        basis = torch.eye(m * n, dtype=torch.float64).reshape(-1, m, n, 1) * (m * n)**.5
        weights = basis.expand(-1, -1, -1, 2)
        values = torch.ones(m * n, m, n, 3, dtype=torch.float64)

        def evaluate(w):
            return torch.einsum("bijt,bijv->btv", w, values)
        before = evaluate(weights)
        diff = evaluate(weights + 1.) - before
        return [x.square().mean().sqrt().item() for x in (before, diff)]

    base, grown = measures(2, 2), measures(4, 6)
    for predicted, small, large in zip((init, change), base, grown, strict=True):
        assert large / small == pytest.approx(max(x.value({"width": 2, "heads": 3}) for x in predicted))


def test_reversing_factors_preserves_the_actual_covered_gradient():
    from tensor_engine.assumptions import UNCORRELATED_SUMMED_COORDINATES
    from tensor_engine.claims import COEFFICIENT_GRADIENT
    from tests.test_defn_premises import _mix

    g, op, primitive = _mix()
    facts = measurable.analyse(g)
    dot, factor = primitive.out.args
    primitive.out = t.co("mul", factor, replace(dot, args=dot.args[::-1]))
    assert primitive.certificates(op)[UNCORRELATED_SUMMED_COORDINATES](facts, op)
    assert not primitive.unattained_inputs(op, COEFFICIENT_GRADIENT, g)
    impostor = replace(COEFFICIENT_GRADIENT, statement="unrelated obligation")
    assert primitive.unattained_inputs(op, impostor, g) == {0, 1}


def test_reversed_parameter_keeps_its_actual_source_binding():
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE
    from tests.test_defn_premises import Instruction

    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    y = g.linear(x, d, "w")
    i, j = t.feature(d, "/read"), t.feature(d, "/write")
    w = t.Param((j, i), (("out_dims", 0), ("in_dims", 0)))
    reader = Instruction(t.ein((j,), w, t.Input((i,), 1)))
    op = replace(y.producer, inputs=(y, x), attrs={})
    assert reader.certificates(op)[RANDOM_FORWARD_INDEPENDENCE](measurable.analyse(g), op)


@pytest.mark.parametrize("queries", [1, 2])
def test_row_gram_has_the_finite_query_extent(queries):
    from types import SimpleNamespace
    from tensor_engine.defn import laws
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", width=1)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    q.layout = ("batch", queries, d)
    key = t.Label("index", t.KEY)
    x, y, z = [t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key, key))]
    p = t.softmax(t.ein((t.B, t.P, key), x, y), key)
    out = g.define(t.Defn(t.ein(x.labels, p, z)), [q, k, v], "read")
    _, row, op = g.ops
    direct = g.attend(row.output, v, "direct")
    for result in (out, direct):
        op = result.producer
        ctx = SimpleNamespace(notes={}, seq_len=5, position_count=lambda n: 5 if n is None else n, position_axis=None)
        weight = of(row).predict(row, [(1., 0.)], ctx)
        ctx.moments = {row.output: laws.opaque(weight), v: laws.opaque((1., 0.))}
        _, rho = of(op).predict(op, [weight, (1., 0.)], ctx)
        gram = ctx.moments[result].gram[t.POSITION]
        assert gram.matrix(queries).shape == (queries, queries)
        if queries == 1:
            assert rho == 1.
    with pytest.raises(TypeError, match="query_count"):
        g.attend(row.output, v, "forged", query_count=4)


def test_signed_key_mass_cancellation_is_not_an_unconditional_moment():
    import torch
    from tensor_engine.assumptions import VALUE_INDEPENDENCE
    from tensor_engine.primitives import of
    from tensor_engine.primitives.attend import attend

    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    xs = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    key = t.Label("index", t.KEY)
    x, y, z = [t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key, key))]
    p = t.co("tanh", t.ein((t.B, t.P, key), x, y))
    op = g.define(t.Defn(t.ein(x.labels, p, z)), xs, "signed").producer
    for length in (4, 8):
        alternating = torch.tensor([1., -1.]).repeat(length // 2).tanh().reshape(1, 1, length)
        common = torch.ones(1, length, 2)
        assert not attend(alternating, common).any() and attend(alternating.abs(), common).all()
    assert VALUE_INDEPENDENCE in of(op).own_stated(op)
    assert "row mass" in VALUE_INDEPENDENCE.statement and "row energy" in VALUE_INDEPENDENCE.statement


@pytest.mark.parametrize("position", [False, True])
def test_unfused_product_reduction_on_a_nonprefix_axis(position):
    g = Graph()
    h, d = g.dim("h", base_size=2), g.dim("d", width=1, base_size=4)
    xs = [g.input(s, (h, d), encoding="dense") for s in ("x", "z")]
    x, z = [t.Input((t.B, t.P, *t.features((h, d))), i) for i in range(2)]
    axis = t.P if position else t.feature(d)
    source = t.red("sum", (axis,), t.co("mul", x, z))
    y = g.define(t.Defn(source), xs, "sum")
    _execution("unfused", source, xs, g.ops, y)


def test_unequal_permuted_result_cannot_swap_query_and_key_witnesses():
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    q, k = [g.input(s, d, encoding="dense") for s in ("q", "k")]
    q.layout = ("batch", 1, d)
    key = t.Label("memory", t.KEY)
    x, y = [t.Input((t.B, axis, t.feature(d)), i) for i, axis in enumerate((t.P, key))]
    with pytest.raises(DerivationError, match="permutation"):
        g.define(t.Defn(t.ein((t.B, key, t.P), x, y)), [q, k], "transposed")
    assert not g.ops


def test_symmetric_products_do_not_assign_cancellation_by_port_number():
    g = Graph()
    d = g.dim("d", width=1, base_size=5)
    centred = g.norm(g.input("x", d, encoding="dense"), "centred", kind="layer", gain=False)
    copies = g.expand(g.input("z", (), encoding="dense"), (d,), "copies", new=(0,))
    x, y = [t.Input((t.B, t.P, t.feature(d)), i) for i in range(2)]
    for wrapped in (centred, g.scale(centred, Mono(), "unit", base_factor=1.), g.stop_gradient(centred, "detached")):
        for inputs in ([wrapped, copies], [copies, wrapped]):
            for source in (t.ein((t.B, t.P), x, y), t.red("sum", (t.feature(d),), t.co("mul", x, y))):
                with pytest.raises(DerivationError, match="fixed-sum"):
                    g.define(t.Defn(source), inputs, "unsupported")


def test_a_count_leaf_is_not_a_guarded_adjoint():
    from tensor_engine.defn import evidence
    for wire in ("1 count", "2 call 0 0 0 0 count"):
        assert not evidence.proves("active", wire, wire, 0)


def test_carried_coordinate_does_not_contribute_to_the_summed_change():
    """Compare the propagated change with the aligned finite difference separately at each carried group."""
    import torch
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.primitives import of
    from tests.test_streammix import _Ctx

    g = Graph()
    h, d = g.dim("group", heads=1, base_size=2), g.dim("channel", width=1, base_size=3)
    xs = [g.input(s, (h, d), encoding="dense") for s in ("x", "z")]
    x, z = [t.Input((t.B, t.P, *t.features(u.dims)), i) for i, u in enumerate(xs)]
    source = t.ein((t.B, t.P, t.feature(h)), z, x)
    result = g.define(t.Defn(source), xs, "dot")
    _execution("carried", source, xs, g.ops, result)
    times, reduce = g.ops
    ctx = _Ctx(Assumptions())
    dx = of(times).delta(times, [Mono(), Mono()], [Mono(), None], None, ctx)
    dy = of(reduce).delta(reduce, [Mono()], [max(dx, key=lambda x: x.value({}))], None, ctx)

    def difference(groups, channels):
        left = torch.full((groups, channels), 3.)
        right = torch.arange(1., groups + 1.)[:, None].expand_as(left)
        return torch.einsum("gd,gd->g", left + 1., right) - torch.einsum("gd,gd->g", left, right)

    base = difference(2, 3)
    grown = difference(4, 9)
    torch.testing.assert_close(grown[:len(base)], base * max(x.value({"heads": 2, "width": 3}) for x in dy))


def test_reassociated_transports_and_multiple_writes_use_the_recorded_edges():
    from tensor_engine.defn.contract_premises import product
    from tensor_engine.primitives import of
    from tensor_engine.primitives.hyper_residual import conformance_graph

    g = conformance_graph()
    op = g.tensors["res"].producer
    fold = of(op).defn(op).out
    transport, update = fold.step.args
    k, factors = update.args
    write, branch = factors.args
    add = t.co("mul", t.co("mul", replace(write, index=4), k), replace(branch, index=5))
    step = t.co("add", t.co("add", add, update), replace(transport, args=transport.args[::-1]))
    actions = product(replace(fold, step=step))
    assert {(w.index, v.index, carried) for w, v, _, carried in actions.edges()} == {
        (1, 0, True), (2, 3, False), (4, 5, False)}


def test_the_pointwise_monomial_fallback_cannot_certify_a_reduced_product(monkeypatch):
    g = Graph()
    d = g.dim("d", width=1)
    xs = [g.input(s, d, encoding="dense") for s in ("x", "z")]
    a, b = [t.Input((t.B, t.P, t.feature(d)), i) for i in range(2)]
    product = t.co("mul", a, b)
    monkeypatch.setattr(core, "_LIB", None)
    pointwise = g.define(t.Defn(product), xs, "monomial")
    for node, inputs in ((product, xs), (a, [pointwise])):
        with pytest.raises(DerivationError, match="verified core unavailable"):
            g.define(t.Defn(t.red("sum", (t.feature(d),), node)), inputs, "unverified")


def test_row_specific_alignment_controls_the_value_change_premise():
    from tensor_engine.assumptions import Assumptions, Coherence, VALUE_CHANGE_COHERENCE
    from tensor_engine.primitives import of
    from tests.test_streammix import _Ctx

    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    p = g.softmax(g.contract(q, k, d, "scores"), "row", mask="none")
    op = g.attend(p, v, "read").producer
    primitive = of(op)
    for default, override in ((Coherence.INDEPENDENT, Coherence.ALIGNED),
                              (Coherence.ALIGNED, Coherence.INDEPENDENT)):
        base = Assumptions(value_independence="1/2", activation_alignment=override)
        local = replace(base, activation_alignment=default, activation_alignments=((op.output.name, override),))

        def delta(a):
            return primitive.delta(op, [Mono(), Mono()], [None, Mono()], None, _Ctx(a))

        assert delta(local) == delta(base)
        assert (VALUE_CHANGE_COHERENCE in primitive.own_stated(op, local)) == (override == Coherence.INDEPENDENT)


def test_unit_multiplier_neither_creates_nor_consumes_pair_roles():
    from tensor_engine.defn.queries import carries
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d", width=1)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    score = g.contract(q, k, d, "scores")
    read = g.attend(g.softmax(score, "row", mask="none"), v, "read")
    for result in (score, read):
        op = result.producer
        out = of(op).defn(op).out
        dot = out if isinstance(out, t.Ein) else out.args[0]
        expected = carries(op, out)
        assert expected
        for args in (dot.args, dot.args[::-1]):
            bare = replace(dot, args=args)
            for form in (bare, t.co("mul", t.Fac(), bare), t.co("mul", bare, t.Fac())):
                assert carries(op, form) == expected


def test_pair_count_tracks_a_renamed_shape_witness(monkeypatch):
    from tensor_engine import rulelang as r
    from tensor_engine.defn import ein, rules
    from tensor_engine.primitives import of, softmax

    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    q, k = [g.input(s, d, encoding="dense") for s in ("q", "k")]
    op = g.contract(q, k, d, "score").producer
    primitive = of(op)
    alias = r.Attr("memory")
    op.attrs[alias.name] = g.counts.seq
    monkeypatch.setattr(softmax, "VISIBLE", r.Need(alias, "memory"))
    out = primitive.defn(op).out
    dot, _ = out.args
    reader = rules.read(dot)
    _, db = primitive.rule_set.backward
    da = ein.emit(ein.position_sum(r.G, r.Input(1), alias, t.KEY))
    bound = replace(primitive.rule_set, backward=(da, db))
    assert rules.instantiate(op, out, bound, requested=reader) is bound
    with pytest.raises(DerivationError, match="counts"):
        rules.instantiate(op, out, primitive.rule_set, requested=reader)


def test_copy_correction_binds_a_renamed_occurrence(monkeypatch):
    from tensor_engine import rulelang as r
    from tensor_engine.defn import ein, rules
    from tensor_engine.primitives import mix, of

    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n", base_size=3)
    w = g.input("w", n, encoding="dense")
    v = g.input("v", (n, d), encoding="dense")
    op = g.mix(w, v, n, "mix").producer
    primitive = of(op)
    op.attrs["summand"] = n
    monkeypatch.setattr(mix, "AXIS", "summand")
    out = primitive.defn(op).out
    dot, _ = out.args
    reader = rules.read(dot)
    delta = ein.emit(ein.copy_change(r.X, r.DX, mix.VALUES, r.Change(1), mix.GAIN, mix.CHANGE,
                                     mix.VALUES_CHANGE, "summand"))
    bound = replace(primitive.rule_set, delta=delta)
    assert rules.instantiate(op, out, bound, requested=reader) is bound
    with pytest.raises(DerivationError, match="fixed-sum guard"):
        rules.instantiate(op, out, primitive.rule_set, requested=reader)


def test_symmetric_shapes_must_not_erase_position_multiplicity():
    g = Graph()
    d = g.dim("d", width=1)
    x, z = [g.input(s, d, encoding="dense") for s in ("x", "z")]
    a, b = [t.Input((t.B, t.P, t.feature(d)), i) for i in range(2)]
    g.counts.position_extents[x.name, 1] = (2, Mono())
    for different in (1, 3):
        g.counts.position_extents[z.name, 1] = (different, Mono())
        for dot in (t.ein((t.B, t.P), a, b), t.red("sum", (t.feature(d),), t.co("mul", a, b))):
            with pytest.raises(DerivationError, match="broadcast adjoint"):
                g.define(t.Defn(dot), [x, z], "mismatch")
            assert not g.ops


def test_joint_centering_cannot_disappear_in_a_complete_contraction():
    g = Graph()
    h, d = g.dim("h", base_size=2), g.dim("d", width=1)
    shape = h, d
    centred = g.norm(g.input("x", shape, encoding="dense"), "centred", kind="layer", over=shape, gain=False)
    copies = g.expand(g.input("z", (), encoding="dense"), shape, "copies", new=(0, 1))
    a, b = [t.Input((t.B, t.P, *t.features(shape)), i) for i in range(2)]
    for inputs in ([centred, copies], [copies, centred]):
        for dot in (t.ein((t.B, t.P), a, b), t.red("sum", t.features(shape), t.co("mul", a, b))):
            with pytest.raises(DerivationError, match="fixed-sum"):
                g.define(t.Defn(dot), inputs, "cancelled")


def test_a_weaker_remainder_cannot_bind_the_row_law(monkeypatch):
    from tensor_engine.assumptions import SPREAD_ATTENTION
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d", width=1)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    p = g.softmax(g.contract(q, k, d, "score"), "row", mask="none")
    key = t.Label("index", t.KEY)
    x = t.Input((t.B, t.P, key), 0)
    y = t.Input((t.B, key, t.feature(d)), 1)
    source = t.Defn(t.ein((t.B, t.P, t.feature(d)), x, y))
    rule = of(g.define(source, [p, v], "clean").producer)
    weak = replace(SPREAD_ATTENTION, remainder=None)
    assert weak == SPREAD_ATTENTION
    monkeypatch.setitem(vars(rule), "assumes", tuple(weak if a == SPREAD_ATTENTION else a for a in rule.assumes))
    with pytest.raises(DerivationError, match="premises"):
        g.define(source, [p, v], "missing")


@pytest.mark.parametrize("heads", [False, True])
def test_row_evidence_needs_full_eligibility_and_the_core(monkeypatch, heads):
    from tensor_engine.assumptions import ALIGNED_HEAD_CHANGE, HEAD_AVERAGED_SCORES
    from tensor_engine.defn.key_sum import row_source
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", base_size=4) if heads else g.dim("d", width=1)
    dims = (g.dim("heads", heads=1), d) if heads else (d,)
    q, k, v = [g.input(s, dims, encoding="dense") for s in ("q", "k", "v")]
    scores = g.contract(q, k, d, "scores")
    weights = g.softmax(scores, "row", mask="none")
    op = g.attend(weights, v, "read").producer
    reader = of(op)

    def disclosed():
        if heads:
            return HEAD_AVERAGED_SCORES in reader.own_stated(op)
        return any(r.ratio_of is scores and ALIGNED_HEAD_CHANGE in r.assumes for r in reader.declared_regime_reads(op))

    assert row_source(weights) is scores and disclosed()
    assert reader.averaging(op, 1) is not None
    with monkeypatch.context() as m:
        m.setattr(core, "_LIB", None)
        assert row_source(weights) is None and reader.averaging(op, 1) is None
        assert disclosed()
    primitive = of(weights.producer)
    definition = primitive.defn(weights.producer)
    e, total = definition.out.args
    for inverse in (t.co("reciprocal", total), t.co("pow", total, t.Const((), -1.))):
        with monkeypatch.context() as m:
            alternative = replace(definition, out=t.co("mul", e, inverse))
            m.setitem(vars(primitive), "defn", lambda op: alternative)
            assert disclosed()
    from tensor_engine.defn.canonical import rebuild
    rebuilt = {}
    for node in t.walk(definition.out):
        new = rebuild(node, rebuilt)
        if isinstance(node, t.Red) and node.how == "max":
            new = replace(new, first=t.Const(node.arg.labels, 0.))
        rebuilt[node] = new
    monkeypatch.setitem(vars(primitive), "defn", lambda op: replace(definition, out=rebuilt[definition.out]))
    assert row_source(weights) is None and reader.averaging(op, 1) is None
    assert disclosed()


def test_row_consumers_share_the_checked_product_under_multiplier_reordering(monkeypatch):
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("d", width=1)
    q, k, v = [g.input(s, d, encoding="dense") for s in ("q", "k", "v")]
    p = g.softmax(g.contract(q, k, d, "score"), "weights", mask="none")
    op = g.attend(p, v, "read").producer
    rule = of(op)
    definition = rule.defn(op)
    expected = rule.averaging(op, 1)
    assert expected is not None
    for args in ((t.Fac(), definition.out), (definition.out, t.Fac())):
        with monkeypatch.context() as m:
            m.setitem(vars(rule), "defn", lambda _: replace(definition, out=t.co("mul", *args)))
            assert rule.averaging(op, 1) == expected
            assert set(rule.assumes) <= set(rule.own_stated(op))


def test_count_condition_is_independent_of_boolean_spelling(monkeypatch):
    from tensor_engine import rulelang as r
    from tensor_engine.primitives import mix, of
    g = Graph()
    n, d = g.dim("copies", base_size=3), g.dim("width", width=1)
    w, v = g.input("w", n, encoding="dense"), g.input("v", (n, d), encoding="dense")
    a, b = [t.Input((t.B, t.P, *t.features(x.dims)), i) for i, x in enumerate((w, v))]
    source = t.Defn(t.ein((t.B, t.P, t.feature(d)), a, b))
    op = g.define(source, [w, v], "ordinary").producer
    primitive = of(op)
    old = mix.SUMMED
    count = r.If(r.Not(old.cond), old.orelse, old.then)
    from tensor_engine.defn import ein
    _, dv = primitive.rule_set.backward
    dw = ein.emit(ein.coefficient_sum(r.G, mix.VALUES, r.K, count))
    monkeypatch.setitem(vars(primitive), "rule_set", replace(primitive.rule_set, backward=(dw, dv)))
    assert g.define(source, [w, v], "reversed").dims == op.output.dims


def test_a_projection_without_execution_metadata_cannot_borrow_room():
    from tensor_engine import claims
    from tensor_engine.primitives import of
    g = Graph()
    d = g.dim("pair", base_size=2)
    op = g.norm(g.input("x", d, encoding="dense"), "projection", gain=False).producer
    from tensor_engine.defn.contract_premises import unattained_inputs
    rule = of(op)
    assert unattained_inputs(rule, rule.defn(op).out, replace(op, attrs={}),
                             claims.RMS_NORM_BACKWARD, g) == {0}


def test_earliest_layer_cannot_change_a_certified_write_count(monkeypatch):
    from tensor_engine import rulelang as r
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.claims import COEFFICIENT_GRADIENT
    from tensor_engine.defn import ein
    from tensor_engine.primitives import of
    from tensor_engine.primitives.hyper_residual import conformance_graph

    g = conformance_graph()
    op = g.tensors["res"].producer
    primitive = of(op)
    rule = primitive.rule_set
    stream, mixing, write, branch = rule.backward
    a = Assumptions(earliest=(op.output.name, Graph.stream_of(op.output).name))

    def executed(assumptions):
        return primitive.backward(op, [Mono()] * len(op.inputs), Mono(), None, Mono(), assumptions)

    clean = executed(a)
    assert 2 not in primitive.unattained_inputs(op, COEFFICIENT_GRADIENT, g)
    count = r.If(r.Le(r.Attr("depth"), r.Var("copy_axis_size")), r.ONE_, write.over)
    changed = ein.emit(ein.coefficient_sum(r.G, r.Input(3), r.K, count, collapse=True))
    monkeypatch.setitem(vars(primitive), "rule_set", replace(rule, backward=(stream, mixing, changed, branch)))
    assert executed(Assumptions()) == clean
    assert executed(a)[2] != clean[2]
    assert 2 in primitive.unattained_inputs(op, COEFFICIENT_GRADIENT, g)


def test_separated_pointwise_product_executes():
    g = Graph()
    d = g.dim("d", width=1, base_size=5)
    xs = [g.input(s, d, encoding="dense") for s in ("x", "z")]
    x, z = (t.Input((t.B, t.P, t.feature(d)), i) for i in range(2))
    product = t.co("mul", x, z)
    y = g.define(t.Defn(product), xs, "separated")
    _execution("separated", product, xs, g.ops, y)


def test_an_extra_normalizer_slot_is_not_an_unknown_unit_mass_row(monkeypatch):
    import torch
    from tensor_engine.assumptions import HEAD_AVERAGED_SCORES
    from tensor_engine.primitives import of

    g = Graph()
    h, d = g.dim("h", heads=1, base_size=2), g.dim("d", base_size=4)
    q, k, v = [g.input(s, (h, d), encoding="dense") for s in ("q", "k", "v")]
    scores = g.contract(q, k, d, "scores")
    weights = g.sink_softmax(scores, "row", mask="none")
    op = g.attend(weights, v, "read").producer
    row = weights.producer
    logits = torch.zeros(1, 2, 3, h.base_size)
    actual = of(row).run(row, [logits], torch.zeros(h.base_size), None)
    assert (actual.sum(dim=2) < logits.softmax(dim=2).sum(dim=2)).all()
    assert HEAD_AVERAGED_SCORES not in of(op).own_stated(op)
    assert not of(op).declared_regime_reads(op)
    monkeypatch.setattr(core, "_LIB", None)
    assert HEAD_AVERAGED_SCORES in of(op).own_stated(op)


def test_two_free_blocks_cannot_assign_fixed_sum_cancellation_by_output_order():
    import torch
    from tensor_engine.graph import Reduction

    g = Graph()
    d = g.dim("d", width=1, base_size=5)
    a, b = g.dim("a", base_size=2), g.dim("b", base_size=3)
    raw = g.input("x", (d, a), encoding="dense")
    centred = g.norm(raw, "centred", over=Reduction((d,), (2,), rank=4), kind="layer", gain=False)
    copies = g.expand(g.input("z", b, encoding="dense"), (d, b), "copies", new=(0,))
    x, y = [t.Input((t.B, t.P, *t.features(v.dims)), i) for i, v in enumerate([centred, copies])]
    u = torch.arange(d.base_size * a.base_size).reshape(d.base_size, a.base_size).double()
    v = torch.arange(b.base_size).double().expand(d.base_size, -1)
    for axes, layout in (((a, b), "ab"), ((b, a), "ba")):
        result = torch.einsum("ia,ib->" + layout, u - u.mean(dim=0), v)
        torch.testing.assert_close(result, torch.zeros_like(result))
        dot = t.ein((t.B, t.P, *t.features(axes)), x, y)
        with pytest.raises(DerivationError, match="symmetric fixed-sum"):
            g.define(t.Defn(dot), [centred, copies], layout)


def test_separate_definitions_preserve_the_fixed_sum_product_obligation():
    g = Graph()
    d = g.dim("d", width=1, base_size=5)
    raw = g.input("x", d, encoding="dense")
    centred = g.norm(raw, "centred", kind="layer", gain=False)
    copies = g.expand(g.input("z", (), encoding="dense"), (d,), "copies", new=(0,))
    x, y = [t.Input((t.B, t.P, t.feature(d)), i) for i in range(2)]
    product = t.co("mul", x, y)
    reduce = t.Defn(t.red("sum", (t.feature(d),), x))
    ordinary = g.define(t.Defn(product), [raw, copies], "product")
    clean = g.define(reduce, [ordinary], "sum")
    _execution("split", t.red("sum", (t.feature(d),), product), [raw, copies], g.ops[-2:], clean)
    risky = g.define(t.Defn(product), [centred, copies], "risky")
    with pytest.raises(DerivationError, match="symmetric fixed-sum"):
        g.define(reduce, [risky], "after")


def test_a_contextual_size_cannot_witness_a_feature_count(monkeypatch):
    from tensor_engine.primitives import of
    from tensor_engine.rulelang.vocabulary import VARS, Size
    from tensor_engine.assumptions import Assumptions
    from tests.test_streammix import _Ctx

    class Contextual(Size):
        def __call__(self, env, index=None):
            return Mono() if env.direction == "forward" else super().__call__(env, index)

    g = Graph()
    n, d = g.dim("n", width=1), g.dim("d", base_size=3)
    xs = [g.input("w", n, encoding="dense"), g.input("v", (n, d), encoding="dense")]
    a, b = [t.Input((t.B, t.P, *t.features(x.dims)), i) for i, x in enumerate(xs)]
    source = t.Defn(t.ein((t.B, t.P, t.feature(d)), a, b))
    op = g.define(source, xs, "clean").producer

    def execute():
        return of(op).forward(op, [Mono(), Mono()], None, _Ctx(Assumptions(init_coherent=())))

    clean = execute()
    monkeypatch.setitem(VARS, "over_size", Contextual("over"))
    assert execute() != clean
    with pytest.raises(DerivationError, match="counts"):
        g.define(source, xs, "dynamic")


def test_rank_requires_the_executing_branch_of_the_mathematical_claim(monkeypatch):
    from tensor_engine import claims
    from tensor_engine.defn import normalise
    from tensor_engine.primitives import of
    from tensor_engine.rulelang import semantics

    g = Graph()
    d = g.dim("features", base_size=4)
    op = g.norm(g.input("x", d, encoding="dense"), "projection", kind="layer", gain=False).producer
    rule = of(op)
    law = claims.LAYER_NORM_BACKWARD
    assert semantics.condition(normalise.CENTRED, op)
    assert not rule.unattained_inputs(op, law, g)
    assert not rule.unattained_inputs(op, replace(law, name="alias", used_by="other"), g)
    with monkeypatch.context() as m:
        m.setattr(core, "_LIB", None)
        assert rule.unattained_inputs(op, law, g) == {0}
    monkeypatch.setitem(semantics.STRS, normalise.CENTRED.s.name, lambda env: "rms")
    assert not semantics.condition(normalise.CENTRED, op)
    for queried in (law, claims.RMS_NORM_BACKWARD):
        assert rule.unattained_inputs(op, queried, g) == {0}


@pytest.mark.parametrize("form", ["sum", "ein", "factored"])
def test_product_support_survives_fusion_and_rule_repackaging(monkeypatch, form):
    from tensor_engine import rulelang as r
    from tensor_engine.assumptions import SQUARE_KURTOSIS
    from tensor_engine.primitives import of

    g = Graph()
    d, a = g.dim("d", width=1, base_size=5), g.dim("a", base_size=3)
    raw, other = (g.input(s, d, encoding="dense") for s in ("x", "z"))
    clean = g.mul(raw, other, "independent")
    shared = g.mul(raw, raw, "shared")
    values = g.input("values", (d, a), encoding="dense")
    x, y = [t.Input((t.B, t.P, *t.features(v.dims)), i) for i, v in enumerate([clean, values])]
    over = (t.feature(d),)
    source = {"sum": t.red("sum", over, x), "ein": t.ein((t.B, t.P, t.feature(a)), x, y),
              "factored": t.red("sum", over, t.co("mul", x, y))}[form]
    rest = [] if form == "sum" else [values]
    inputs = [clean, *rest]
    output = g.define(t.Defn(source), inputs, "clean")
    _execution(form, source, inputs, [output.producer], output)
    producer = of(shared.producer)
    for rule in (producer.rule_set, r.RuleSet(**vars(producer.rule_set))):
        monkeypatch.setitem(vars(producer), "rule_set", rule)
        if form == "sum":       # a sum of squares of one subterm: `sum_of_squares` under its kurtosis premise
            assert g.define(t.Defn(source), [shared], f"squares_{len(g.ops)}").producer.inputs == (shared,)
            assert SQUARE_KURTOSIS in g.stated
            continue
        with pytest.raises(DerivationError, match="joint fourth-moment"):
            g.define(t.Defn(source), [shared, *rest], "invalid")


def test_guard_bookkeeping_cannot_replace_a_gradient_premise():
    from tensor_engine.assumptions import UNCORRELATED_SUMMED_COORDINATES
    from tensor_engine.claims import COEFFICIENT_GRADIENT
    from tests.test_defn_premises import _mix

    g, op, primitive = _mix()
    facts = measurable.analyse(g)

    def discharged():
        return primitive.certificates(op)[UNCORRELATED_SUMMED_COORDINATES](facts, op)

    assert discharged() and not primitive.unattained_inputs(op, COEFFICIENT_GRADIENT, g)
    dw, dv = primitive.rule_set.backward
    guard = replace(dw.e, stated=tuple(replace(s, convention=True) for s in dw.e.stated))
    primitive.rule_set = replace(primitive.rule_set, backward=(replace(dw, e=guard), dv))
    assert not discharged()
    assert 0 in primitive.unattained_inputs(op, COEFFICIENT_GRADIENT, g)


def test_nested_claim_premises_are_not_just_names(monkeypatch):
    from tensor_engine import claims

    g = Graph()
    d = g.dim("d", width=1)
    q, k = [g.input(s, d, encoding="dense") for s in ("q", "k")]
    key = t.Label("index", t.KEY)
    x, y = [t.Input((t.B, p, t.feature(d)), i) for i, p in enumerate((t.P, key))]
    source = t.Defn(t.ein((t.B, t.P, key), x, y))
    assert g.define(source, [q, k], "clean").dims == ()
    law = claims.CONTRACT_BACKWARD_KEYS
    altered = replace(law, rests=tuple(replace(s, convention=True) for s in law.rests))
    monkeypatch.setattr(claims, "CONTRACT_BACKWARD_KEYS", altered)
    with pytest.raises(DerivationError, match="claim program"):
        g.define(source, [q, k], "weakened")

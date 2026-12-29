import pytest
from dataclasses import replace
from tests import rulecheck_differential_shared as s


def _owed(patch, args, key):
    s._use_attribute_call(patch, args)
    with pytest.raises(AssertionError, match=key):
        witnesses = s._build_attribute_encoding_witnesses(only=(args[2].kind, key))
        s._assert_attribute_encoding(witnesses)


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_a_constructor_can_refuse_on_an_absent_key(monkeypatch, direction):
    g = s.Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    op = (g.act(x, "relu") if direction == "forward" else g.add(x, x, "sum")).producer
    args = next(s._attribute_rule_args({direction: getattr(s.rules, direction)}, op))
    primitive = s.primitives.of(op)
    real = primitive.defn

    def refuse(owner):
        if owner.attrs.get("unmodelled"):
            raise s.solve.DerivationError("unmodelled")
        return real(owner)

    monkeypatch.setitem(vars(primitive), "defn", refuse)
    assert s._expected_answer(*args) != s.ERROR
    with monkeypatch.context() as edit:
        edit.setitem(op.attrs, "unmodelled", True)
        assert s._expected_answer(*args) == s.ERROR
    _owed(monkeypatch, args, "unmodelled")


def test_a_chart_does_not_certify_an_independent_reader_of_origins(monkeypatch):
    op = s.chart_graph().tensors["region0"].producer
    source, = op.inputs
    primitive = s.primitives.of(source.producer)
    real = primitive.defn

    def extra(owner):
        return replace(real(owner), origins=() if owner.attrs.get("foreign_term") else (0,))

    def consumer(owner, *args):
        d = s.term_memo.term_for(primitive, source.producer)
        return [s.Mono.of(width=len(d.origins))]

    monkeypatch.setitem(vars(primitive), "defn", extra)
    args = next(s._attribute_rule_args({"forward": consumer}, op))
    assert s._expected_answer(*args)[0] == (s.Mono.of(width=1),)
    with monkeypatch.context() as edit:
        edit.setitem(source.producer.attrs, "foreign_term", True)
        assert s._expected_answer(*args)[0] == (s.Mono(),)
    _owed(monkeypatch, args, "foreign_term")


@pytest.mark.parametrize("same_answer", [True, False])
def test_a_fixed_sum_reader_shares_the_rule_memo(monkeypatch, same_answer):
    g = s.Graph()
    n, d = g.dim("n", width=1), g.dim("d")
    weights = g.act(g.input("w", n, encoding="dense"), "relu")
    values = g.input("v", (n, d), encoding="dense")
    op = g.mix(weights, values, n, "mixed").producer
    original = s.semantics.fixes_sums

    @s.term_memo.dependent
    def marker(owner):
        return object()

    def delta(owner, *args):
        nonlocal saved
        saved = marker(owner)
        return s.rules.delta(owner, *args)

    def condition(owner, *args):
        if marker(owner) is saved:
            bit = owner.attrs.get("hidden", True)
            if not same_answer:
                return bit
        return original(owner, *args)

    saved = None
    monkeypatch.setattr(s.semantics, "fixes_sums", condition)
    args = next(s._attribute_rule_args({"delta": delta}, op))
    with s.term_memo.scope():
        expected = s._expected_answer(*args)
    assert len(expected[0]) == (3 if same_answer else 2), expected
    reads = {}
    if same_answer:
        assert s._instrument_attribute_call(args, reads)[1] == expected
        _owed(monkeypatch, args, "hidden")
    else:
        # The independent encoder still says false: the changed answer must not pass as ordinary.
        with pytest.raises(AssertionError, match="fixed_sums"):
            s._instrument_attribute_call(args, reads)


def test_attributes_subclass_lookup_is_still_an_obligation(monkeypatch):
    from tensor_engine.attributes import Attributes

    class Child(Attributes):
        pass

    def extra(op, *args):
        return [op.attrs.get("unmodelled", s.Mono())]

    args = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))
    op = args[2]
    op.attrs = Child(op.attrs)
    call = ({"forward": extra}, *args[1:])
    assert s._expected_answer(*call)[0] == (s.Mono(),)
    with monkeypatch.context() as edit:
        edit.setitem(op.attrs, "unmodelled", s.Mono.of(width=1))
        assert s._expected_answer(*call)[0] == (s.Mono.of(width=1),)
    _owed(monkeypatch, call, "unmodelled")


def test_cold_branches_are_not_lost_to_prebinding():
    from tensor_engine.primitives import route

    op = s.route_graph(normalize=False).tensors["routed"].producer
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    with s.BranchRecorder([route]) as recorder:
        query, answer = s._call(*args)
        expected = recorder.arms()
    with s.BranchRecorder([route]) as recorder:
        assert s._instrument_attribute_call(args, {}) == (query, answer)
        actual = recorder.arms()
    assert any(arm.function == "Route.defn" and taken for arm, taken in expected)
    assert actual == expected


def test_private_controls_do_not_count_as_compared_branches():
    from tensor_engine.primitives import norm

    with s.BranchRecorder([norm]) as recorder:
        assert s._mask_frontier_queries()
        taken = {a.key for a, yes in recorder.arms() if yes}
    assert any(fn == "Norm.defn" for _, fn, *_ in taken)
    assert not any(test == "shape is None" and arm == "false" or test == "not reduction.extents" and arm == "true"
                   for _, _, _, test, arm in taken)


def test_an_equal_answer_cannot_hide_a_reference_only_read():
    original = s.semantics.holds

    def inspect(op, *args):
        if s.semantics.holds is original:
            op.attrs.get("ordinary_only")
        return [s.Mono()]

    args = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))
    with pytest.raises(AssertionError, match="ordinary_only"):
        s._instrument_attribute_call(({"forward": inspect}, *args[1:]), {})


def test_an_unsent_call_earns_no_branch_credit(monkeypatch):
    from tensor_engine.primitives import route

    op = s.route_graph(normalize=False).tensors["routed"].producer
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))

    def refuse(*a):
        raise s.rf.Piecewise("requires projection")

    monkeypatch.setattr(s, "_call_fields", refuse)
    with s.BranchRecorder([route]) as recorder:
        with pytest.raises(s.rf.Piecewise):
            s._instrument_attribute_call(args, {})
    assert not recorder.arms()


def test_a_constructor_operand_cannot_be_dropped_or_redirected(monkeypatch):
    from tests import rulecheck_operands as loads

    op = s.route_graph().tensors["routed"].producer
    projection = loads.Loads()
    reads = {loads.Lookup("normalize"), loads.Lookup("top_dim")}
    projection.record(op, reads)
    frame = loads.frame

    def change(table, requested):
        store = frame(table, requested)
        store["at.top_dim"] = store.pop("at.normalize")
        return store

    monkeypatch.setattr(loads, "frame", change)
    with pytest.raises(AssertionError, match="normalize"):
        projection.record(op, reads)

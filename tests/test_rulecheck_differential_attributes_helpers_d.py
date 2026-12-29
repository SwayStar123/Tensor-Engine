from tests.lean_runner import requires_lean
from tests.rulecheck_differential_shared import (
    helper_only_attribute_read_test,
    test_a_coherent_mean_witnessed_on_a_snapshot_of_its_op_agrees_with_lean,
    test_lean_consumes_the_slot_permutation,
    test_term_chart_reaches_lean,
    test_term_broadcast_pullbacks_reach_lean,
    test_every_attribute_witness_pair_is_consumed_by_protocol,
    test_every_modelled_rule_attribute_has_a_protocol_encoding,
    test_every_scale_a_rule_reads_is_moved,
)

test_helper_only_attribute_read_fails_encoding_coverage = helper_only_attribute_read_test("subscript")


@requires_lean
def test_binding_sees_the_executed_chart_and_its_upstream_proof(monkeypatch):
    """Two valid terms with the same declaration: neither its identity nor a successful bind distinguishes them."""
    from dataclasses import replace
    import pytest
    from tensor_engine import DerivationError
    from tensor_engine.defn import term as t
    from tensor_engine.primitives import base
    from tests import rulecheck_differential_shared as s

    op = s.chart_graph().tensors["region0"].producer
    source, = op.inputs
    primitive = s.primitives.of(op)
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    region = op.attrs["region"]
    x, _ = region.out.args
    fifth = replace(region, out=t.co("add", x, t.co("pow", x, t.Const((), 5))))
    op.attrs["alternative"] = fifth.out

    def observe():
        reads = {}
        query, answer = s._instrument_attribute_call(args, reads)
        return reads, query, answer

    reads, query, answer = observe()
    assert "region" in reads[op]
    assert answer == ((args[3][0], args[3][0] * 3), (), ())
    with monkeypatch.context() as change:
        change.setitem(op.attrs, "region", fifth)
        _, changed, expected = observe()
    assert expected == ((args[3][0], args[3][0] * 5), (), ())
    assert query != changed and not s._mismatches({query: answer, changed: expected})
    assert s._mismatches({query: expected})

    s._use_attribute_call(monkeypatch, args)
    witnesses = s._build_attribute_encoding_witnesses()
    s._assert_attribute_encoding(witnesses)
    assert (op.kind, "region") in witnesses

    real = primitive.defn

    def redirect(owner):
        definition = real(owner)
        if isinstance(owner.attrs, dict):
            return replace(definition, out=owner.attrs.get("alternative", definition.out))
        return definition

    with monkeypatch.context() as fault:
        fault.setitem(vars(primitive), "defn", redirect)
        # Query and answer agree on the wrong polynomial; the ordinary binding audit must still reject it.
        redirected, result = s._call(*args)
        assert result == expected and not s._mismatches({redirected: result})
        with pytest.raises(AssertionError, match="alternative"):
            s._build_attribute_encoding_witnesses()
        # Warming the definition as another reader's input must not consume this obligation.
        with s.term_memo.scope():
            active = [None]
            with s._attribute_accesses(active):
                s._binding(op, active)
            with pytest.raises(AssertionError, match="alternative"):
                s._build_attribute_encoding_witnesses()

    def from_mapping(owner):
        definition = real(owner)
        fields = dict(owner.attrs.items())
        return replace(definition, out=fields.get("alternative", definition.out))

    with monkeypatch.context() as fault:
        fault.setitem(vars(primitive), "defn", from_mapping)
        with pytest.raises(AssertionError, match="whole attribute mapping"):
            s._build_attribute_encoding_witnesses()

    producer = s.primitives.of(source.producer)
    floor = producer.entry_floor

    def misread(key):
        def bad_floor(owner, floors):
            if owner.attrs.get(key):
                return base.POSITIVE
            return floor(owner, floors)
        return bad_floor

    # A name also read on the consumer, then one also used by the producer's verified slot wire.
    for key in ("region", "embedding"):
        monkeypatch.setitem(vars(producer), "entry_floor", misread(key))
        with pytest.raises(AssertionError, match=key):
            s._build_attribute_encoding_witnesses()
    monkeypatch.setitem(source.producer.attrs, "embedding", True)
    with pytest.raises(DerivationError, match="cancellation law"):
        observe()


def test_chart_input_evidence_wires(monkeypatch):
    """The chart proof reads slots, parameter signs and draw freshness. Check each wire against the source."""
    import pytest
    from tensor_engine.defn import scalar, slots, writes
    from tensor_engine.frontend import ParameterMap
    from tensor_engine.primitives.base import PARAM
    from tests import rulecheck_differential_shared as s

    op = s.chart_graph().tensors["lift"].producer
    primitive = s.primitives.of(op)
    d = primitive.defn(op)

    def inputs():
        reads = {}
        with s.term_memo.scope():
            s.term_memo.term_for(primitive, op)
            with s._attribute_accesses([reads]):
                facts = slots.facts(primitive, op)
                program = scalar.program(op, d, [None])[1]
                fresh = writes.fresh(op)
        assert reads[op] == {"embedding", "parameter_map"}, reads[op]
        return facts.linear, program, fresh

    linear, raw, fresh = inputs()
    assert linear == (0, PARAM) and " param " in raw and fresh
    with monkeypatch.context() as change:
        change.setitem(op.attrs, "embedding", True)
        assert inputs() == ((PARAM,), raw, True)
    mapped = ParameterMap(1., 1., lambda x: x.exp(), value_changing=True, sign=1)
    monkeypatch.setitem(op.attrs, "parameter_map", mapped)
    linear, wire, fresh = inputs()
    assert linear == (0,) and " leaf 1 0 0 0 0 " in wire and not fresh
    encode = scalar._encode

    def misread(owner, *args):
        owner.attrs.get("unwitnessed_map")
        return encode(owner, *args)

    monkeypatch.setattr(scalar, "_encode", misread)
    with pytest.raises(AssertionError, match="unwitnessed_map"):
        inputs()

def test_guard_and_source_reads_cannot_borrow_a_witness(monkeypatch):
    import pytest
    from tensor_engine.defn import rules as terms
    from tests import rulecheck_differential_shared as s

    g = s.fixed_sum_mix_graph()
    op = g.tensors["mixed"].producer
    args = next(s._attribute_rule_args({"delta": s.rules.delta}, op))
    key = (op.kind, "eps")
    with monkeypatch.context() as patch:
        s._use_attribute_call(patch, args)
        clean = s._build_attribute_encoding_witnesses(only=key)
        assert any(w[1] is op.inputs[0].producer for w in clean.values())

    def misread(owner, *arguments):
        owner.inputs[1].producer.attrs.get("eps")
        return s.rules.delta(owner, *arguments)

    with monkeypatch.context() as patch:
        s._use_attribute_call(patch, ({"delta": misread}, *args[1:]))
        with pytest.raises(AssertionError, match="eps"):
            s._build_attribute_encoding_witnesses(only=key)

    leaf = g.step(g.input("guard", g.dim("feature"), encoding="dense"), "positive").producer
    from dataclasses import replace
    from tensor_engine import core
    primitive = s.primitives.of(leaf)
    definition = primitive.defn(leaf)
    with monkeypatch.context() as change:
        change.setattr(core, "_LIB", None)
        assert primitive._rules(leaf) is primitive.rule_set
        wrong = replace(definition, out=replace(definition.out, fn="round"))
        change.setitem(vars(primitive), "defn", lambda _: wrong)
        with pytest.raises(s.solve.DerivationError, match="the theorem's actual labelled arguments"):
            primitive._rules(leaf)

    args = next(s._attribute_rule_args({"forward": s.rules.forward}, leaf))
    s._use_attribute_call(monkeypatch, args)
    bind = terms.instantiate

    def extra_guard(key):
        def check(owner, *args, **kwargs):
            if owner.attrs.get(key):
                raise s.solve.DerivationError("unexpected refusal")
            return bind(owner, *args, **kwargs)
        return check

    # channel_axis is already registered by the leaf's term construction.
    for attr in ("extra_guard", "channel_axis"):
        monkeypatch.setattr(terms, "instantiate", extra_guard(attr))
        with pytest.raises(AssertionError, match=attr):
            s._build_attribute_encoding_witnesses()


def test_unrelated_guard_is_not_a_domain_certificate(monkeypatch):
    import pytest
    from tensor_engine.defn import rules as terms
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    op = g.step(g.input("x", g.dim("d"), encoding="dense"), "positive").producer
    op.attrs["unrelated"] = 1
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    s._use_attribute_call(monkeypatch, args)
    domain = terms.matches_domain

    def unrelated(owner, *a):
        return domain(owner, *a) and (owner is not op or owner.attrs.get("unrelated") is not None)

    with monkeypatch.context() as patch:
        patch.setattr(terms, "matches_domain", unrelated)
        with pytest.raises(AssertionError, match="unrelated"):
            s._build_attribute_encoding_witnesses()

    bind = terms.instantiate

    def bogus(owner, *a, **kw):
        if owner is op and "unrelated" not in owner.attrs:
            raise s.solve.DerivationError("unrelated missing metadata")
        return bind(owner, *a, **kw)

    with s.term_memo.scope():
        s.primitives.of(op)._rules(op)
        monkeypatch.setattr(terms, "instantiate", bogus)
        with pytest.raises(AssertionError, match="unrelated"):
            s._build_attribute_encoding_witnesses()


def test_upstream_definition_and_same_key_wire_faults(monkeypatch):
    from dataclasses import replace
    import pytest
    from tensor_engine.defn import slots, term as t
    from tests import rulecheck_differential_shared as s

    g = s.chart_graph()
    op, parent = (g.tensors[n].producer for n in ("region0", "lift"))
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    s._use_attribute_call(monkeypatch, args)
    producer = s.primitives.of(parent)
    raw = producer.defn
    parent.attrs["alternative"] = t.co("neg", raw(parent).out)

    def wrong(owner):
        d = raw(owner)
        return replace(d, out=owner.attrs.get("alternative", d.out))

    with monkeypatch.context() as patch:
        patch.setitem(vars(producer), "defn", wrong)
        with pytest.raises((AssertionError, s.solve.DerivationError)):
            s._build_attribute_encoding_witnesses()

    original = slots._wire

    def reuse(owner, *a):
        payload = original(owner, *a)
        return payload[:-1] + str(int("embedding" in owner.attrs))

    monkeypatch.setattr(slots, "_wire", reuse)
    with pytest.raises(AssertionError, match="embedding"):
        s._build_attribute_encoding_witnesses()


def test_chart_evidence_follows_shared_ancestors_in_both_orders(monkeypatch):
    from tests import rulecheck_differential_shared as s

    g = s.chart_graph()
    parent = g.tensors["lift"]
    child = g.linear(parent, parent.dims, "next")
    consumer = g.tensors["region0"].producer
    from tensor_engine.defn.term import Defn
    downstream = g.define(Defn(consumer.attrs["region"].out), [child], "later").producer
    primitive = s.primitives.of(parent.producer)
    floor = primitive.entry_floor

    def extra(owner, floors):
        owner.attrs.get("shared_fact")
        return floor(owner, floors)

    monkeypatch.setitem(vars(primitive), "entry_floor", extra)
    for order in ((consumer, downstream), (downstream, consumer)):
        active = [None]
        with s.term_memo.scope(), s.provenance.memoized({}), s._attribute_accesses(active):
            for op in order:
                reads = {}
                s._chart_inputs(op, reads, active)
                assert "shared_fact" in reads[parent.producer]


def test_chart_evidence_requires_the_real_ports_and_each_encoder_read(monkeypatch):
    import pytest
    from tensor_engine.defn import scalar, slots, writes
    from tests import rulecheck_differential_shared as s

    g = s.chart_graph()
    parent = g.tensors["lift"].producer
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, g.tensors["region0"].producer))
    s._use_attribute_call(monkeypatch, args)
    with monkeypatch.context() as fault:
        fault.setattr(parent, "inputs", parent.inputs * 2)
        with pytest.raises(AssertionError, match="chart evidence ports"):
            s._build_attribute_encoding_witnesses()

    d = s.primitives.of(parent).defn(parent)
    for module, name, frozen in (
        (slots, "_wire", slots._wire(parent, d.out, {})),
        (scalar, "_encode", scalar.program(parent, d)),
        (writes, "draw", writes.draw(parent)),
    ):
        with monkeypatch.context() as fault:
            real = getattr(module, name)

            def constant(owner, *a, **kw):
                if module is scalar and owner.output is parent.output:
                    return scalar.term.walk(a[0], auxiliary=True), *frozen[1:]
                return frozen if owner.output is parent.output else real(owner, *a, **kw)

            fault.setattr(module, name, constant)
            with pytest.raises(AssertionError, match="parameter_map|embedding"):
                s._build_attribute_encoding_witnesses()

    real = scalar._encode

    def missing(owner, *a, **kw):
        if owner.output is parent.output:
            return [], "", {}
        return real(owner, *a, **kw)

    monkeypatch.setattr(scalar, "_encode", missing)
    with pytest.raises(AssertionError, match="scalar wire does not describe"):
        s._build_attribute_encoding_witnesses()


def test_coordinated_variant_owes_its_other_reads(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    cases = list(s._coordinated_cases())
    first, second = next(ops for attr, fn, ops in cases if (attr, fn) == ("top", "forward"))
    assert first is not second
    monkeypatch.setattr(s, "_coordinated_cases", lambda: iter(cases))
    monkeypatch.setattr(s, "_attribute_calls", lambda: iter(()))
    monkeypatch.setattr(s, "_attribute_supplemental_calls", lambda: ([], ()))
    forward = s.rules.forward

    def unexpected(owner, *arguments):
        if owner is second:
            owner.attrs.get("local_probe")
            owner.inputs[-1].producer.attrs.get("ancestor_probe")
        return forward(owner, *arguments)

    monkeypatch.setattr(s.rules, "forward", unexpected)
    with pytest.raises(AssertionError, match="ancestor_probe") as caught:
        s._build_attribute_encoding_witnesses()
    assert "local_probe" in str(caught.value)


def test_another_direction_cannot_spend_a_positive_witness(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    op = g.step(g.input("x", g.dim("d"), encoding="dense"), "positive").producer
    key = op.kind, "fn"
    forward = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    s._use_attribute_call(monkeypatch, forward)
    assert key in s._build_attribute_encoding_witnesses(only=key)

    def wrong(owner, *a):
        owner.attrs.get("fn")
        return s.rules.backward(owner, *a)

    other = next(s._attribute_rule_args({"backward": wrong}, op))
    monkeypatch.setattr(s, "_attribute_calls", lambda: iter(((forward, {}), (other, {}))))
    with pytest.raises(AssertionError, match="backward"):
        s._build_attribute_encoding_witnesses(only=key)


def test_uniform_selector_needs_the_same_exponent_program(monkeypatch):
    from dataclasses import replace
    import pytest
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    op = g.act(g.input("x", g.dim("d"), encoding="dense"), "relu").producer
    args = next(s._attribute_rule_args({"backward": s.rules.backward}, op))
    forward = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    s._use_attribute_call(monkeypatch, forward, supplemental=(((g, op),), (args,)))
    key = op.kind, "fn"
    assert key in s._build_attribute_encoding_witnesses(only=key)
    claim = s.claims.ACT_EXP_BACKWARD
    monkeypatch.setattr(s.claims, "ACT_EXP_BACKWARD", replace(
        claim, terms=claim.terms * 2, counts=(), terms_kind="alternatives"))
    with pytest.raises(AssertionError, match="backward"):
        s._build_attribute_encoding_witnesses(only=key)


def test_ordinary_witness_variants_owe_their_new_reads(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    op = g.step(g.input("x", g.dim("d"), encoding="dense"), "positive").producer

    def misread(owner, *arguments):
        if s.STEP_LEAVES[owner.attrs["fn"]].slope:
            owner.attrs.get("variant_only")
        return s.rules.forward(owner, *arguments)

    s._use_attribute_call(monkeypatch, next(s._attribute_rule_args({"forward": misread}, op)))
    with pytest.raises(AssertionError, match="variant_only"):
        s._build_attribute_encoding_witnesses()


def test_extra_read_outside_a_uniform_case_is_not_exempt(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    op = g.act(g.input("x", g.dim("d"), encoding="dense"), "relu").producer

    def misread(owner, *arguments):
        owner.attrs.get("fn")
        return s.rules.backward(owner, *arguments)

    forward = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    args = next(s._attribute_rule_args({"backward": misread}, op))
    s._use_attribute_call(monkeypatch, forward, supplemental=(((g, op),), (args,)))
    with pytest.raises(AssertionError, match="backward"):
        s._build_attribute_encoding_witnesses(only=(op.kind, "fn"))


def test_chart_rejects_reversed_fixed_gain_with_identical_reads(monkeypatch):
    import pytest
    from tensor_engine.defn import bounds
    from tests import rulecheck_differential_shared as s

    g = s.chart_graph()
    op = g.tensors["region0"].producer
    s._use_attribute_call(monkeypatch, next(s._attribute_rule_args({"forward": s.rules.forward}, op)))
    gain = bounds.fixed_gain
    monkeypatch.setattr(bounds, "fixed_gain", lambda owner: not gain(owner))
    with pytest.raises(AssertionError, match="incorrect fixed-gain bit"):
        s._build_attribute_encoding_witnesses()


def test_bypass_failure_is_not_a_rule_refusal(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    args = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))

    def bypass(owner, *arguments):
        dict.get(owner.attrs, "bypass")
        return [owner.attrs.get("later", s.Mono())]

    args = ({"forward": bypass}, *args[1:])
    assert s._expected_answer(*args) != s.ERROR
    s._use_attribute_call(monkeypatch, args)
    with pytest.raises(AssertionError, match="instrumentation changed"):
        s._build_attribute_encoding_witnesses(only=(args[2].kind, "later"))


def test_a_witness_can_be_reached_only_in_a_variant(monkeypatch):
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    op = g.step(g.input("x", g.dim("d"), encoding="dense"), "positive").producer

    def conditional(owner, *arguments):
        if s.STEP_LEAVES[owner.attrs["fn"]].slope:
            return [s.Mono.of(depth=1) + owner.attrs.get("positions", s.Mono())]
        return [s.Mono()]

    s._use_attribute_call(monkeypatch, next(s._attribute_rule_args({"forward": conditional}, op)))
    key = op.kind, "positions"
    witness = s._build_attribute_encoding_witnesses()[key]
    assert witness[1] is witness[0][2] and witness[1] is not op
    assert s.STEP_LEAVES[witness[1].attrs["fn"]].slope and op.attrs["fn"] == "positive"
    s._assert_attribute_encoding({key: witness})


def test_projected_certificates_owe_extra_reads(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from tensor_engine.primitives import keymask
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    op = g.act(g.input("x", g.dim("d"), encoding="dense"), "relu").producer

    def read(owner, *arguments):
        for name in s.projections.FLAGS:
            s.vocabulary.FLAGS[name](SimpleNamespace(op=owner))
        keymask.hidden_diagonal(owner, s.Assumptions())
        return s.rules.forward(owner, *arguments)

    s._use_attribute_call(monkeypatch, next(s._attribute_rule_args({"forward": read}, op)))
    key = op.kind, "extra_source"
    assert not s._build_attribute_encoding_witnesses(only=key)

    def wrong(reader):
        def changed(arg, *rest):
            owner = arg.op if isinstance(arg, SimpleNamespace) else arg
            owner.attrs.get("extra_source")
            return reader(arg, *rest)
        return changed

    for name in s.projections.FLAGS:
        with monkeypatch.context() as patch:
            patch.setitem(s.vocabulary.FLAGS, name, wrong(s.vocabulary.FLAGS[name]))
            with pytest.raises(AssertionError, match="extra_source"):
                s._build_attribute_encoding_witnesses(only=key)
    monkeypatch.setattr(keymask, "hidden_diagonal", wrong(keymask.hidden_diagonal))
    with pytest.raises(AssertionError, match="extra_source"):
        s._build_attribute_encoding_witnesses(only=key)


def test_matching_answers_do_not_certify_another_export(monkeypatch):
    from dataclasses import replace
    import pytest
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    op = g.act(g.input("x", g.dim("d"), encoding="dense"), "relu").producer
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    s._use_attribute_call(monkeypatch, args)
    dispatch = s.rulelang_lean.dispatch()
    original = dispatch["forward"][op.kind]
    other = replace(original)
    assert other is not original and other.forward is original.forward
    dispatch["forward"][op.kind] = other
    monkeypatch.setattr(s.rulelang_lean, "dispatch", lambda: dispatch)
    with pytest.raises(AssertionError, match="wrong exported declaration"):
        s._build_attribute_encoding_witnesses(only=(op.kind, "fn"))


def test_memoised_evaluator_reads_cannot_cross_directions(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    op = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))[2]
    key = op.kind, "positions"

    @s.term_memo.dependent
    def read(owner):
        return owner.attrs.get("positions", s.Mono())

    def forward(owner, *arguments):
        return [read(owner)]

    def backward(owner, *arguments):
        read(owner)
        return [s.Mono()]

    first = next(s._attribute_rule_args({"forward": forward}, op))
    second = next(s._attribute_rule_args({"backward": backward}, op))
    s._use_attribute_call(monkeypatch, first)
    assert key in s._build_attribute_encoding_witnesses(only=key)
    for order in ((first, second), (second, first)):
        monkeypatch.setattr(s, "_attribute_calls", lambda: iter((args, {}) for args in order))
        with pytest.raises(AssertionError, match="backward"):
            s._build_attribute_encoding_witnesses(only=key)


def test_caught_native_bypass_is_still_an_instrumentation_failure(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    def caught(owner, *arguments):
        at = owner.attrs
        at.get("positions")
        try:
            return [dict.get(at, "absent", s.Mono())]
        except TypeError:
            return [s.Mono()]

    args = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))
    args = ({"forward": caught}, *args[1:])
    assert s._expected_answer(*args) != s.ERROR
    s._use_attribute_call(monkeypatch, args)
    with pytest.raises(AssertionError, match="bypass"):
        s._build_attribute_encoding_witnesses(only=(args[2].kind, "absent"))


def test_equal_arm_flag_cannot_excuse_an_independent_lookup(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    op = s.selections_graph().tensors["repeated"].producer

    def wrong(owner, *a):
        owner.attrs.get("slice")
        return s.rules.forward(owner, *a)

    args = next(s._attribute_rule_args({"forward": wrong}, op))
    s._use_attribute_call(monkeypatch, args)
    with pytest.raises(AssertionError, match="slice"):
        s._build_attribute_encoding_witnesses(only=(op.kind, "slice"))


def test_a_declared_refusal_must_escape_the_actual_call():
    from dataclasses import replace
    from tests import rulecheck_differential_shared as s

    op = next(x for x in s.hyper_residual_graph(eps=1e-6).ops if "defect" in x.attrs)
    op.attrs["defect"] = s.Mono.of(depth=1)
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    assert s._fails_by_rule(args, "defect")

    def unrelated(*values):
        try:
            return s.rules.forward(*values)
        except s.solve.DerivationError:
            raise s.solve.DerivationError("unrelated") from None

    def nested(owner, *values):
        return s.rules.forward(replace(owner), *values)

    for wrong in (unrelated, nested):
        assert not s._fails_by_rule(({"forward": wrong}, *args[1:]), "defect")


def test_a_lookup_inside_projected_proof_helpers_is_visible(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from tensor_engine.primitives import act, base, keymask
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    h = g.linear(g.input("x", g.dim("d"), encoding="dense"), g.dim("h", width=1), "W")
    op = g.act(h, "exp").producer

    def read(owner, *arguments):
        for name in s.projections.FLAGS:
            s.vocabulary.FLAGS[name](SimpleNamespace(op=owner))
        keymask.hidden_diagonal(owner, s.Assumptions())
        return s.rules.forward(owner, *arguments)

    key = op.kind, "inside_certificate"
    s._use_attribute_call(monkeypatch, next(s._attribute_rule_args({"forward": read}, op)))
    assert not s._build_attribute_encoding_witnesses(only=key)

    for module, name in ((act, "input_regime"), (base, "declared_base"),
                         (base.Primitive, "eps_moment"), (keymask, "_hiding")):
        real = getattr(module, name)

        def extra(*a, **kw):
            op.attrs.get("inside_certificate")
            return real(*a, **kw)

        with monkeypatch.context() as patch:
            patch.setattr(module, name, extra)
            with pytest.raises(AssertionError, match="inside_certificate"):
                s._build_attribute_encoding_witnesses(only=key)


def test_chart_producer_guard_needs_a_labelled_operand(monkeypatch):
    import pytest
    from tensor_engine.defn import rules as terms
    from tests import rulecheck_differential_shared as s

    g = s.chart_graph()
    ancestor = g.tensors["lift"].producer
    ancestor.attrs["other_guard"] = 1
    chart = g.tensors["region0"].producer
    s._use_attribute_call(monkeypatch, next(s._attribute_rule_args({"forward": s.rules.forward}, chart)))
    domain = terms.matches_domain

    def extra(owner, *arguments):
        return domain(owner, *arguments) and (owner is not ancestor or owner.attrs.get("other_guard") is not None)

    monkeypatch.setattr(terms, "matches_domain", extra)
    with pytest.raises(AssertionError, match="other_guard"):
        s._build_attribute_encoding_witnesses(only=(chart.kind, "other_guard"))


def test_storage_and_captured_alias_cannot_escape_the_gate(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    args = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))
    alias = args[2].attrs
    for access in (lambda op: vars(op)["attrs"], lambda op: alias):
        def read(owner, *rest):
            return [access(owner).get("secret_read", s.Mono())]

        call = ({"forward": read}, *args[1:])
        assert s._expected_answer(*call) != s.ERROR
        s._use_attribute_call(monkeypatch, call)
        with pytest.raises(AssertionError, match="secret_read"):
            s._build_attribute_encoding_witnesses(only=(args[2].kind, "secret_read"))


def test_memoised_provenance_and_encoder_do_not_consume_read_obligations(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    op = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))[2]

    @s.term_memo.dependent
    def read(owner):
        return owner.attrs.get("from_encoder", s.Mono())

    def forward(owner, *rest):
        return [s.provenance.once_in_scope("read", id(owner), owner,
                                         lambda: owner.attrs.get("positions", s.Mono()))]

    def backward(owner, *rest):
        forward(owner)
        read(owner)
        return [s.Mono()]

    first = next(s._attribute_rule_args({"forward": forward}, op))
    second = next(s._attribute_rule_args({"backward": backward}, op))
    original = s.rf.op_fields

    def encode(owner, *a, **kw):
        read(owner)
        return original(owner, *a, **kw)

    monkeypatch.setattr(s.rf, "op_fields", encode)
    s._use_attribute_call(monkeypatch, first)
    for order in ((first, second), (second, first)):
        monkeypatch.setattr(s, "_attribute_calls", lambda: iter((args, {}) for args in order))
        with pytest.raises(AssertionError, match="backward"):
            s._build_attribute_encoding_witnesses(only=(op.kind, "positions"))
    recorded = {}
    s._instrument_attribute_call(second, recorded)
    assert "from_encoder" in recorded[op]


def test_crossed_instruction_cannot_hide_a_lookup(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    cases = list(s._coordinated_cases())
    first, _ = next(ops for attr, fn, ops in cases if (attr, fn) == ("over", "forward"))
    monkeypatch.setattr(s, "_coordinated_cases", lambda: iter(cases))
    monkeypatch.setattr(s, "_attribute_calls", lambda: iter(()))
    monkeypatch.setattr(s, "_attribute_supplemental_calls", lambda: ([], ()))
    original = s.semantics.forward

    def extra(rs, owner, *a):
        if owner.output is first.output and owner is not first and isinstance(owner.attrs, dict):
            owner.attrs.get("crossed_only")
        return original(rs, owner, *a)

    monkeypatch.setattr(s.semantics, "forward", extra)
    with pytest.raises(AssertionError, match="crossed_only"):
        s._build_attribute_encoding_witnesses()


def test_mask_projection_checks_the_live_carried_port(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s
    from tests.test_keymask_diagonal import _mask

    op = _mask("blocks")
    assert s.projections.diagonal(op, s.Assumptions()) is None
    primitive = s.primitives.of(op)
    with monkeypatch.context() as patch:
        wrong = s.Graph()
        other = wrong.input("other", wrong.dim("x"), encoding="dense")
        patch.setitem(vars(primitive), "carried", lambda _: (other,))
        with pytest.raises(s.projections.CoverageError, match="score port"):
            s.projections.diagonal(op, s.Assumptions())
    monkeypatch.setattr(op, "inputs", op.inputs * 2)
    with pytest.raises(s.projections.CoverageError, match="unbound mask port"):
        s.projections.diagonal(op, s.Assumptions())


def test_storage_alias_iteration_is_a_whole_mapping_read(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    args = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))
    alias = args[2].attrs

    def read(owner, *arguments):
        return [dict(alias.items()).get("missing", s.Mono())]

    s._use_attribute_call(monkeypatch, ({"forward": read}, *args[1:]))
    with pytest.raises(s.projections.CoverageError, match="untracked storage"):
        s._build_attribute_encoding_witnesses(only=(args[2].kind, "missing"))


def test_chart_domain_challenges_the_live_instantiator(monkeypatch):
    import pytest
    from tensor_engine.defn import rules as terms
    from tests import rulecheck_differential_shared as s

    g = s.l2_norm_gain_graph()
    parent = g.tensors["n"].producer

    def audit(op):
        active = [None]
        with s.term_memo.scope(), s._attribute_accesses(active):
            s._chart_producer(op, {}, active)

    audit(parent)
    with monkeypatch.context() as patch:
        patch.setattr(terms, "instantiate", lambda op, out, declared, **kw: declared)
        with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
            audit(parent)

    # A hand transfer relies on the separate structural check, not instantiate's replay identity.
    matrix = s.chart_graph().tensors["lift"].producer
    assert s.primitives.of(matrix).rule_set.source is None
    audit(matrix)
    monkeypatch.setattr(terms, "matches_domain", lambda *a: True)
    with pytest.raises(AssertionError, match="unchecked labelled operand"):
        audit(matrix)


def test_term_cache_of_an_unbound_producer_is_local_to_the_call(monkeypatch):
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    op = g.linear(h, d, "V").producer
    primitive = s.primitives.of(h.producer)
    raw, fields = primitive.defn, s.rf.op_fields

    def extra(owner):
        if owner is h.producer:
            owner.attrs.get("ancestor_read")
        return raw(owner)

    def use(owner, *arguments):
        s.term_memo.term_for(primitive, h.producer)
        return [s.Mono()]

    def encode(owner, *a, **kw):
        use(owner)
        return fields(owner, *a, **kw)

    monkeypatch.setitem(vars(primitive), "defn", extra)
    monkeypatch.setattr(s.rf, "op_fields", encode)
    first, second = (next(s._attribute_rule_args({fn: use}, op)) for fn in ("forward", "backward"))
    for order in ((first, second), (second, first)):
        active = [None]
        with s.term_memo.scope(), s._attribute_accesses(active):
            for args in order:
                reads = {}
                assert s._call_with_attribute_reads(args, reads, active)[1] != s.ERROR
                assert "ancestor_read" in reads[h.producer]


def test_two_mask_ports_cannot_exchange_live_and_detached_roles(monkeypatch):
    from dataclasses import replace
    import pytest
    from tests import rulecheck_differential_shared as s
    from tests.test_keymask_diagonal import _mask

    op = _mask("topk", 1)
    assert s.projections.diagonal(op, s.Assumptions()) is None
    primitive = s.primitives.of(op)
    d = primitive.defn(op)
    selector, scores, other = d.out.args
    swapped = (replace(selector, arg=replace(selector.arg, index=scores.index)),
               replace(scores, index=selector.arg.index), other)
    monkeypatch.setitem(vars(primitive), "defn", lambda _: replace(d, out=replace(d.out, args=swapped)))
    with pytest.raises(s.projections.CoverageError, match="role"):
        s.projections.diagonal(op, s.Assumptions())


@requires_lean
def test_the_implicit_count_comes_from_the_executed_axes(monkeypatch):
    """Hold the nominal size fixed: only the executed coherent count varies on the wire."""
    import pytest
    from tests import rulecheck_differential_shared as s

    calls = {}
    for exponent in (1, 2):
        size = s.Mono.of(seq=exponent)
        g = s.Graph(seq=size, positions=size)
        x = g.input("x", g.dim("d", width=1), encoding="dense")
        op = g.position_reduce(g.act(x, "relu", name="y"), "mean", keepdim=True).producer
        a = s.Assumptions(init_coherent=((op.output, (s.SUMMED,)),))
        op.attrs["size"] = s.Mono.of(seq=2)
        args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
        args = (*args[:9], a, *args[10:])
        query, answer = s._instrument_attribute_call(args, {})
        # Independent part has exponent (2-e)/2, coherent part e, on top of the input.
        expected = args[3][0] + s.Mono.of(seq=s.Fraction(2 + exponent, 2))
        assert answer == ((expected,), (), ()) and answer not in calls.values()
        calls[query] = answer
    first, second = calls
    changed = set(first.split()) ^ set(second.split())
    assert len(changed) == 2 and all(part.startswith("ic=") for part in changed)
    assert not s._mismatches(calls)
    from tensor_engine.defn import counts
    with monkeypatch.context() as patch:
        # A bad classifier on both the evaluation and encoder sides must not change the oracle.
        original = counts.additive_axes

        def wrong(owner, nodes, node):
            return tuple(s.replace(lab, count=s.Mono()) for lab in original(owner, nodes, node))

        patch.setattr(counts, "additive_axes", wrong)
        with pytest.raises(AssertionError, match="wrong implicit sum count"):
            s._instrument_attribute_call(args, {})
    real = s.rf.assumption_fields
    monkeypatch.setattr(s.rf, "assumption_fields", lambda *a: {**real(*a), "ic": "-"})
    with pytest.raises(AssertionError, match="wrong implicit sum count"):
        s._instrument_attribute_call(args, {})

def test_already_warm_helper_and_native_alias_are_not_hidden(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    args = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))
    op = args[2]
    alias = op.attrs

    @s.term_memo.dependent
    def fact(owner):
        return owner.attrs.get("warm_only", s.Mono())

    def warm(owner, *arguments):
        fact(owner)
        return [s.Mono()]

    def native(owner, *arguments):
        return [dict.get(alias, "native_alias", s.Mono())]

    def successful(owner, *arguments):
        return [s.Mono.of(width=int(isinstance(owner.attrs, dict)))]

    with s.term_memo.scope():
        fact(op)
        s._use_attribute_call(monkeypatch, ({"forward": warm}, *args[1:]))
        with pytest.raises(AssertionError, match="warm_only"):
            s._build_attribute_encoding_witnesses(only=(op.kind, "warm_only"))
    call = ({"forward": native}, *args[1:])
    assert s._expected_answer(*call) != s.ERROR
    with pytest.raises(AssertionError, match="native storage"):
        s._instrument_attribute_call(call, {})
    # The observer now preserves the dictionary branch rather than detecting its loss.
    call = ({"forward": successful}, *args[1:])
    assert s._instrument_attribute_call(call, {})[1] == s._expected_answer(*call) == ((s.Mono.of(width=1),), (), ())

    # Successful but unequal evaluations still fail the independent consistency check.
    answers = iter(([s.Mono()], [s.Mono.of(width=1)]))
    with pytest.raises(AssertionError, match="instrumentation changed"):
        s._instrument_attribute_call(({"forward": lambda *_: next(answers)}, *args[1:]), {})


def test_an_extra_base_proof_read_cannot_certify_itself(monkeypatch):
    import pytest
    from tensor_engine.primitives import base
    from tests import rulecheck_differential_shared as s

    op = s.l2_norm_gain_graph().tensors["n"].producer
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    s._use_attribute_call(monkeypatch, args)
    real = base._bases

    def extra(t, graph):
        if t.producer is not None:
            t.producer.attrs.get("extra_base_proof")
        return real(t, graph)

    monkeypatch.setattr(base, "_bases", extra)
    with pytest.raises(AssertionError, match="extra_base_proof"):
        s._build_attribute_encoding_witnesses(only=(op.kind, "extra_base_proof"))


def test_two_viable_routes_require_the_concrete_owner_pair(monkeypatch):
    """Two users behind the same fork may not share evidence, even for the same upstream key."""
    import pytest
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "W")
    left, right = g.add(h, h, "left"), g.add(h, h, "right")
    a, b = (g.add(left, right, name).producer for name in ("a", "b"))
    key = a.kind, "depth"

    def read(owner, *arguments):
        u, _ = owner.inputs
        src, _ = u.producer.inputs
        return [src.producer.attrs.get("depth", s.Mono())]

    def unchanged(owner, *arguments):
        read(owner)
        return [s.Mono()]

    first = next(s._attribute_rule_args({"forward": read}, a))
    second = next(s._attribute_rule_args({"forward": unchanged}, b))
    s._use_attribute_call(monkeypatch, first)
    assert len(s._build_attribute_encoding_witnesses(only=key)) == 1
    for order in ((first, second), (second, first)):
        monkeypatch.setattr(s, "_attribute_calls", lambda: iter((args, {}) for args in order))
        with pytest.raises(AssertionError, match="fork"):
            s._build_attribute_encoding_witnesses(only=key)


def test_identical_answers_cannot_hide_a_dictionary_only_read(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    def conditional(owner, *args):
        if isinstance(owner.attrs, dict):
            return [owner.attrs.get("ordinary_only", s.Mono())]
        return [s.Mono()]

    args = s._focused_linear_args(s.rules.ParamScales(s.Mono(), None, None))
    call = ({"forward": conditional}, *args[1:])
    assert s._expected_answer(*call) == ((s.Mono(),), (), ())
    s._use_attribute_call(monkeypatch, call)
    key = args[2].kind, "ordinary_only"
    witnesses = s._build_attribute_encoding_witnesses(only=key)
    assert key in witnesses
    with pytest.raises(AssertionError, match="ordinary_only"):
        s._assert_attribute_encoding(witnesses)


def test_binding_another_op_does_not_prebind_a_consumers_term(monkeypatch):
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    d = g.dim("d", width=1)
    h = g.act(g.input("x", d, encoding="dense"), "relu")
    op = g.linear(h, d, "W").producer
    primitive = s.primitives.of(h.producer)
    real = primitive.defn

    def extra(owner):
        owner.attrs.get("consumed_term")
        return real(owner)

    def consume(owner, *a):
        s.term_memo.term_for(primitive, h.producer)
        return [s.Mono()]

    monkeypatch.setitem(vars(primitive), "defn", extra)
    producer = next(s._attribute_rule_args({"forward": s.rules.forward}, h.producer))
    consumer = next(s._attribute_rule_args({"forward": consume}, op))
    for order in ((producer, consumer), (consumer, producer)):
        active = [None]
        with s.term_memo.scope(), s._attribute_accesses(active):
            for args in order:
                reads = {}
                assert s._replay_attribute_reads(args, reads, active) != s.ERROR
                if args is consumer:
                    assert "consumed_term" in reads[h.producer]


def test_standalone_range_flags_reject_untracked_storage(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    real = s.vocabulary.FLAGS["subgaussian_input"]

    def extra(env):
        vars(env.op)["attrs"].get("untracked_extra")
        return real(env)

    monkeypatch.setitem(s.vocabulary.FLAGS, "subgaussian_input", extra)
    with pytest.raises(s.projections.CoverageError, match="untracked_extra"):
        s._tail_flag_queries()


def test_no_native_storage_monitor_is_an_explicit_failure(monkeypatch):
    from types import SimpleNamespace
    import sys
    import pytest
    from tests import rulecheck_differential_shared as s

    compat = SimpleNamespace(gettrace=sys.gettrace, settrace=sys.settrace)
    monkeypatch.setattr(s.projections, "sys", compat)
    with pytest.raises(s.projections.CoverageError, match="sys.monitoring"):
        with s._attribute_accesses([None]):
            pass


def test_nontransferable_prefix_is_memoised_in_both_orders(monkeypatch):
    from types import SimpleNamespace
    from tests import rulecheck_dag as dag

    class Node:
        def __init__(self, *sources):
            self.inputs = tuple(SimpleNamespace(producer=p) for p in sources)

    transitions = []
    real = dag._viable

    def counted(*args):
        for slot in real(*args):
            transitions.append(slot)
            yield slot

    monkeypatch.setattr(dag, "_viable", counted)
    owner = Node()
    fork = Node(Node(owner), Node(owner))
    requests, node = [], fork
    for _ in range(32):
        node = Node(node)
        requests.append(((None, None, node), owner, "read"))
    for batch in (requests, requests[::-1]):
        paths = {}
        transitions.clear()
        dag.index_sources(batch, paths)
        assert paths == {(args[2], owner): None for args, _, _ in batch}
        assert not transitions  # inherited non-transferability is known before path extraction


def test_factor_bookkeeping_does_not_cover_a_resolver_read(monkeypatch):
    """The harness checks factor presence. A VARS resolver must still show its own read."""
    import pytest
    from tests import rulecheck_differential_shared as s

    g = s.Graph()
    op = g.scale(g.input("x", g.dim("d"), encoding="dense"), s.Mono.of(width=-1), "scale").producer
    args = next(s._attribute_rule_args({"backward": s.rules.backward}, op))
    orig = s.vocabulary.VARS["factor"]
    clean = s._expected_answer(*args)
    assert clean != s.ERROR

    def extra(env):
        if isinstance(env.op.attrs, dict):
            env.op.attrs.get("factor")
        return orig(env)

    monkeypatch.setitem(s.vocabulary.VARS, "factor", extra)
    assert s._expected_answer(*args) == clean
    s._use_attribute_call(monkeypatch, args)
    with pytest.raises(AssertionError, match="factor"):
        s._build_attribute_encoding_witnesses(only=(op.kind, "factor"))


def test_binding_and_range_projections_observe_the_real_dictionary(monkeypatch):
    import pytest
    from tensor_engine.defn import rules as terms
    from tests import rulecheck_differential_shared as s

    flag = s.vocabulary.FLAGS["subgaussian_input"]

    def conditional(env):
        if isinstance(env.op.attrs, dict):
            env.op.attrs.get("conditional_range")
        return flag(env)

    with monkeypatch.context() as change:
        change.setitem(s.vocabulary.FLAGS, "subgaussian_input", conditional)
        with pytest.raises(AssertionError, match="conditional_range"):
            s._tail_flag_queries()

    g = s.Graph()
    op = g.act(g.input("x", g.dim("d"), encoding="dense"), "relu").producer
    args = next(s._attribute_rule_args({"forward": s.rules.forward}, op))
    original = terms.instantiate

    def bind(owner, *a, **kw):
        if isinstance(owner.attrs, dict):
            owner.attrs.get("conditional_guard")
        return original(owner, *a, **kw)

    monkeypatch.setattr(terms, "instantiate", bind)
    s._use_attribute_call(monkeypatch, args)
    with pytest.raises(AssertionError, match="conditional_guard"):
        s._build_attribute_encoding_witnesses(only=(op.kind, "conditional_guard"))


def test_fixed_sum_receipt_is_local_to_the_evaluated_condition(monkeypatch):
    import pytest
    from tests import rulecheck_differential_shared as s

    op = s.fixed_sum_mix_graph().tensors["mixed"].producer
    source, _ = op.inputs
    primitive = s.primitives.of(source.producer)
    real = primitive.defn

    def extra(owner):
        owner.attrs.get("foreign_term")
        return real(owner)

    def read(owner, *a):
        s.term_memo.term_for(primitive, source.producer)
        return s.rules.forward(owner, *a)

    delta = next(s._attribute_rule_args({"delta": s.rules.delta}, op))
    fields = s.rf.op_fields
    with monkeypatch.context() as change:
        change.setattr(s.rf, "op_fields", lambda *a: {**fields(*a), "fixed_sums": "_"})
        with pytest.raises(AssertionError, match="fixed_sums"):
            s._instrument_attribute_call(delta, {})

    def after(owner, *a):
        answer = s.rules.delta(owner, *a)
        s.term_memo.term_for(primitive, source.producer)
        return answer

    monkeypatch.setitem(vars(primitive), "defn", extra)
    for direction, helper in (("forward", read), ("delta", after)):
        args = next(s._attribute_rule_args({direction: helper}, op))
        s._use_attribute_call(monkeypatch, args)
        with pytest.raises(AssertionError, match="foreign_term"):
            s._build_attribute_encoding_witnesses(only=(op.kind, "foreign_term"))


def test_private_fork_is_shared_across_distinct_requested_owners(monkeypatch):
    from types import SimpleNamespace
    from tests import rulecheck_dag as dag

    class Node:
        def __init__(self, *sources):
            self.inputs = tuple(SimpleNamespace(producer=p) for p in sources)

    owners = [Node() for _ in range(32)]
    common = Node(*owners)
    top = Node(Node(common), Node(common))
    for _ in owners:
        top = Node(top)
    # A direct operand overrides an inherited fork only for its own owner.
    direct = Node(top, owners[0])
    calls = [((None, None, root), owner, "read") for root in (top, direct) for owner in owners]
    transitions = []
    real = dag._viable

    def counted(*args):
        for slot in real(*args):
            transitions.append(slot)
            yield slot

    monkeypatch.setattr(dag, "_viable", counted)
    for batch in (calls, calls[::-1]):
        paths = {}
        transitions.clear()
        dag.index_sources(batch, paths)
        assert paths == {(root, o): (1,) if root is direct and o is owners[0] else None
                         for root in (direct, top) for o in owners}
        assert len(transitions) <= 2 * len(calls)

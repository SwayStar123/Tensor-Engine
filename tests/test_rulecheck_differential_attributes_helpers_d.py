from tests.lean_runner import requires_lean
from tests.rulecheck_differential_shared import (
    helper_only_attribute_read_test,
    test_a_coherent_mean_witnessed_on_a_snapshot_of_its_op_agrees_with_lean,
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
        return replace(definition, out=owner.attrs.get("alternative", definition.out))

    with monkeypatch.context() as fault:
        fault.setattr(primitive, "defn", redirect)
        # Query and answer agree on the wrong polynomial; the ordinary binding audit must still reject it.
        redirected, result = s._call(*args)
        assert result == expected and not s._mismatches({redirected: result})
        with pytest.raises(AssertionError, match="alternative"):
            s._build_attribute_encoding_witnesses()

    producer = s.primitives.of(source.producer)
    floor = producer.entry_floor

    def bad_floor(owner, floors):
        if owner.attrs.get("wrong_positive"):
            return base.POSITIVE
        return floor(owner, floors)

    monkeypatch.setattr(producer, "entry_floor", bad_floor)
    with pytest.raises(AssertionError, match="wrong_positive"):
        s._build_attribute_encoding_witnesses()
    monkeypatch.setitem(source.producer.attrs, "wrong_positive", True)
    with pytest.raises(DerivationError, match="cancellation law"):
        observe()

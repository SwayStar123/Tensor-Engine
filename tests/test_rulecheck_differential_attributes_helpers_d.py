import pytest

from tests.plants.coverage import BULK_READS
from tests.rulecheck_differential_shared import (
    helper_only_attribute_read_test, requires_lean,
    test_a_coherent_mean_witnessed_on_a_snapshot_of_its_op_agrees_with_lean,
    test_every_attribute_witness_pair_is_consumed_by_protocol,
    test_every_modelled_rule_attribute_has_a_protocol_encoding,
    test_every_scale_a_rule_reads_is_moved,
)

test_helper_only_attribute_read_fails_encoding_coverage = helper_only_attribute_read_test("subscript", "view")


def _assert_binding_inputs(ops, witnesses, expected):
    """Cold-bind every distinct snapshot. A set of observed reads, never a selector for which reads to record."""
    import weakref
    from tests import rulecheck_differential_shared as shared

    seen = weakref.WeakSet()
    reads = set()
    with shared._attribute_accesses([None]) as recorded:
        for op in ops:
            if op not in seen:
                reads.update(shared._binding_inputs(op, recorded))
                seen.add(op)
    remaining = reads - witnesses
    assert remaining == expected, (sorted(remaining - expected), sorted(expected - remaining))


def test_binding_only_read_is_audited(monkeypatch, rulecheck_corpus):
    """The executable runs Gen's declared rule on OpInfo (Rules/Forward.forwardPrim), not graph admission.
    instantiate checks that identity on real graphs. Freeze the other term inputs separately: even a read
    with no effect on a single answer must not appear or disappear without review.
    """
    import itertools
    from tests import rulecheck_differential_shared as shared
    from tests.plants.coverage import binding_only_read

    # Layout and indexing, execution constants and tables, counts and masks used in constructing the term.
    # These are observed after removing same-owner admission checks and differing-answer wire witnesses.
    # No entry exempts an evaluation read from the independent encoding gate.
    # consumer<-upstream kinds; a bare consumer denotes the op's own attributes.
    expected = """
act<-act,add,bias,grouped,linear,scale,shortconv: physical_shape
add: channel_axis
add<-act,add,gain,linear,norm,pool,route,scale,scan,zero: physical_index physical_shape position_index
attend<-bias,concat,linear: physical_shape
bias: channel_axis embedding param_slice parameter_map
bias<-linear,norm: physical_shape
concat: along axis joined physical_axis
concat<-act: fn physical_shape
concat<-contract: base_factor keys over physical_shape position_count queries
concat<-keymask: block count given keys mode physical_shape position_count queries score_axes
concat<-linear: batched kernel physical_shape support_over transpose
concat<-pool: physical_shape
contract: position_count
contract<-bias,gain,linear,norm,rope: physical_shape
delta_rule<-act: fn
delta_rule<-linear: base_factor batched kernel parameter_map physical_shape support_over transpose
delta_rule<-norm: base_factor channel_axis clamp constant_gain default_eps eps norm_kind over parameter_map physical_shape
depth_push<-depth_stack: depth
depth_push<-linear: physical_shape
depth_read<-linear: physical_shape
depth_stack: depth
depth_stack<-linear: physical_shape
dropout: attention_layout base_factor channel_axis factor p
dropout<-act,linear: physical_shape
expand: sources
expand<-linear,reshape: physical_shape
feature_reduce: keepdim operation reduce_axes
feature_reduce<-linear: physical_shape
feature_softmax: groups
feature_softmax<-linear: physical_shape
gain: channel_axis parameter_map
gain<-linear,mul,norm: physical_shape
grouped: kernel physical_shape
grouped<-act,linear,mul,norm: physical_shape
hyper_residual<-stream: physical_shape
keymask: block count keys mode position_count queries
keymask<-contract: keys over physical_shape position_count queries
keymask<-linear,norm: physical_shape
lerp: channel_axis parameter_map
lerp<-reshape,residual: physical_index physical_shape position_index
linear: batched kernel physical_shape spatial
linear<-act,add,attend,concat,dropout,expand,feature_reduce,linear,mul,norm: physical_shape
linear<-pointwise,pool,position_reduce,reshape,residual,rope,route,scale,scan,shortconv: physical_shape
linear<-sink_softmax,stop_gradient,stream,stream_map: physical_shape
mix: values_order
mix<-act,sinkhorn: physical_shape
mul: channel_axis
mul<-act,expand,grouped,linear,norm,offset,scale: physical_index physical_shape position_index
norm: channel_axis parameter_map
norm<-add,depth_read,hyper_residual,linear,mix,norm,pool,reshape,residual,scale,stream: physical_shape
offset: buffer channel_axis table table_value value
offset<-act,linear: physical_shape
pointwise: region
pointwise<-linear: batched embedding kernel parameter_map physical_shape support_over transpose
pool: overlap
pool<-linear: physical_shape
position_reduce: keepdim operation reduce_axes
position_reduce<-act,reshape: physical_shape
reshape: order physical_identity physical_index physical_shape position_index select slice source_batch_axis
reshape<-act: fn physical_shape
reshape<-attend,delta_rule,expand,grouped,residual,spatial_pool,spatial_transform,unfold: physical_shape
reshape<-linear: batched kernel physical_shape support_over transpose
residual: channel_axis parameter_map
residual<-bias,dropout,linear,mul,norm,residual,stream,stream_map: physical_index physical_shape position_index
rope: base buffer frequencies inverse position_axis position_scale
rope<-norm: physical_shape
route<-act,feature_softmax,grouped,linear: physical_shape
scale: base_factor buffer channel_axis table_divide table_dtype table_selection table_value
scale<-act,linear,reshape: physical_shape
scan: axis
scan<-act,linear: physical_shape
score_bias: index_table
score_bias<-contract: physical_shape
shortconv<-linear: physical_shape
sink_softmax: mask position_count queries
sink_softmax<-contract: keys over physical_shape position_count queries
sink_softmax<-keymask: block count keys mode physical_shape position_count queries
sink_softmax<-linear: physical_shape
sinkhorn: iters
sinkhorn<-bias,linear: physical_shape
softmax: mask position_count queries
softmax<-bias,gain,norm,rope: physical_shape
softmax<-concat: along physical_axis physical_shape
softmax<-contract: base_factor keys over physical_shape position_count queries
softmax<-keymask: block count given keys mode physical_shape position_count queries score_axes
softmax<-linear: batched kernel physical_shape support_over transpose
softmax<-score_bias: index_table physical_shape
spatial_pool: input_shape spatial_pool
spatial_transform: input_shape
stop_gradient: channel_axis
stop_gradient<-act,linear: physical_shape
stream: channel_axis
stream<-add,expand,lerp,linear,norm: physical_shape
stream_map: channel_axis
stream_map<-bias,residual: physical_index physical_shape position_index
unfold: unfold
zero: channel_axis
zero<-linear: physical_shape
"""
    footprint = set()
    for line in expected.strip().splitlines():
        label, names = line.split(":")
        consumer, arrow, sources = label.partition("<-")
        for source in sources.split(","):
            footprint.update((consumer + arrow + source, key) for key in names.split())
    ops = itertools.chain((args[2] for args, _ in shared._attribute_calls()),
                          (op for _, op in shared._attribute_candidates()))
    witnesses = set(shared._attribute_encoding_witnesses())
    _assert_binding_inputs(ops, witnesses, footprint)

    # Same gate on one real op, first clean then with a lookup only in defn.
    args = shared._focused_linear_args(shared.rules.ParamScales(shared.Mono(), None, None))
    op = args[2]
    with shared._attribute_accesses([None]) as recorded:
        clean = set(shared._binding_inputs(op, recorded)) - witnesses
    assert clean <= footprint
    binding_only_read(monkeypatch, shared.primitives.of(op))
    with pytest.raises(AssertionError, match="unencoded_binding_input") as failure:
        _assert_binding_inputs([op], witnesses, clean)
    assert "unencoded_view_input" in str(failure.value)
    assert "unencoded_pop_input" in str(failure.value)


@requires_lean
def test_certified_profile_fields_reach_the_rule():
    """x+x³ has degrees 1,3 and slope degrees 0,2. exp(-x) on signed inputs has only the unit regime."""
    from tests import rulecheck_differential_shared as shared

    names = ("chart_mode", "chart_value", "chart_value_outer", "chart_slope", "chart_slope_outer")
    unit = ("unit", "flat", "same", "flat", "same")
    cube = ("free", "3", "same", "2", "same")   # d(x³)/dx = 3x²
    profiles = (("free", "1", "3", "flat", "2"), unit, cube)
    regions = [op for op in shared.chart_graph().ops if shared.rf._chart_fields(shared.primitives.of(op).rule_set)]
    queries, swapped = {}, {}
    for op, expected, other in zip(regions, profiles, (unit, cube, unit), strict=True):
        for fn in ("forward", "backward", "delta"):
            args = next(shared._attribute_rule_args({fn: getattr(shared.rules, fn)}, op))
            query, answer = shared._call(*args)
            fields = dict(token.split("=", 1) for token in query.split()[1:])
            assert tuple(fields[name] for name in names) == expected
            assert answer != shared.ERROR
            queries[query] = answer
            fields.update(zip(names, other))
            swapped[shared.rf.query(fn, fields)] = answer
    assert not shared._mismatches(queries)
    for query, answer in swapped.items():
        assert shared._mismatches({query: answer}), query


@pytest.mark.parametrize("marker, read", BULK_READS, ids=("unpack", "dict", "list", "length", "eq", "ne", "or", "ror"))
def test_rule_bulk_read_is_owed_a_witness(monkeypatch, marker, read):
    """The same forward call passes clean but cannot hide a bulk read that changes no answer."""
    from tests import rulecheck_differential_shared as shared

    args = shared._focused_linear_args(shared.rules.ParamScales(shared.Mono(), None, None))
    shared._use_attribute_call(monkeypatch, args)
    clean = shared._instrument_attribute_call(args, {})
    assert clean[1] != shared.ERROR
    key = shared._binding_key(args[2], args[2], marker)
    assert not shared._build_attribute_encoding_witnesses(only=key)
    forward = args[0]["forward"]

    def planted(op, *rest):
        read(op.attrs)
        return forward(op, *rest)

    monkeypatch.setitem(args[0], "forward", planted)
    assert shared._instrument_attribute_call(args, {}) == clean
    with pytest.raises(AssertionError, match=f"No differing Python answers for attributes: .*{marker}"):
        shared._build_attribute_encoding_witnesses(only=key)

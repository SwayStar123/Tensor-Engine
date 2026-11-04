"""`Primitive.position_wise` against execution: permuting the (batch, position) slots of the inputs permutes the
outputs of every op declaring True, and an op that reads another slot, a slot's index or fresh randomness does not."""
import pytest
import torch

from tensor_engine import Graph, Mono
from tensor_engine.graph import Count, Reduction
from tensor_engine.parameterize import Rule
from tensor_engine.primitives import of
from tensor_engine.roles import parameter_roles
from tensor_engine.torch_model import GraphModel, Shape

BATCH, POSITIONS = 2, 4
SLOTS = BATCH * POSITIONS


def _slots(value, order):
    return value.reshape(SLOTS, *value.shape[2:])[order].reshape(value.shape)


def _model(g, base, ratios, depths):
    roles = parameter_roles(g)
    rules = {name: Rule(name, "check", Mono(), Mono(), Mono(), Mono(), role=roles[name], plain_step=True)
             for name in g.params}
    fixed = {d.name: d.base_size for d in g.dims.values() if d.base_size is not None}
    return GraphModel(g, None, rules, Shape(fixed | base, {"width": 1.0, "depth": 1.0} | dict(ratios), depths)).double()


def _executed(g, base, ratios=None, depths=None, training=False):
    """Per op (in order): whether every input permutes with the slots, and whether its output does, each over the
    layers the op runs in; the inputs are random dense tensors."""
    torch.manual_seed(0)
    model = _model(g, base, ratios or {}, depths or {}).train(training)
    inputs = {t.name: torch.randn(BATCH, POSITIONS, *(model.shape.size(g, d.name) for d in t.dims),
                                  dtype=torch.float64)
              for t in g.tensors.values() if t.producer is None}
    order = torch.randperm(SLOTS)
    _, plain = model(None, inputs=inputs, record=True)
    _, moved = model(None, inputs={name: _slots(x, order) for name, x in inputs.items()}, record=True)
    permutes = {name: True for name in inputs}
    rows = []
    for op in g.ops:
        name = op.output.name
        permutes[name] = all(a.shape[:2] == (BATCH, POSITIONS) and torch.allclose(_slots(a, order), b)
                             for a, b in zip(plain[name], moved[name]))
        rows.append((op, all(permutes[t.name] for t in op.inputs), permutes[name]))
    return rows


def _declared_true(g, base, **kwargs):
    """The kinds checked: every op fed permuting inputs and declaring position_wise must permute its output."""
    kinds = set()
    for op, inputs_permute, output_permutes in _executed(g, base, **kwargs):
        if inputs_permute and of(op).position_wise(op):
            assert output_permutes, f"{op.output.name} ({op.kind}) declares position_wise but does not permute"
            kinds.add(op.kind)
    return kinds


def _fires(g, base, names, **kwargs):
    """Ops ``names`` fed permuting inputs declare not position_wise, and their outputs do not permute."""
    seen = {}
    for op, inputs_permute, output_permutes in _executed(g, base, **kwargs):
        if op.output.name in names:
            seen[op.output.name] = (inputs_permute, output_permutes, of(op).position_wise(op))
    assert seen == {name: (True, False, False) for name in names}


def _dense(g, name, *dims):
    return g.input(name, dims, encoding="dense")


def _pointwise():
    g = Graph()
    d, ff, h, hd = g.dim("d", width=1), g.dim("ff", width=1), g.dim("h", base_size=2), g.dim("hd", width=1)
    x, y = _dense(g, "x", d), _dense(g, "y", d)
    z = g.act(g.bias(g.gain(g.norm(x, "ln", kind="layer"), "gain", (d,)), "b"), "gelu", "act")
    z = g.add(z, g.mul(z, y, "mul"), "add")
    z = g.offset(g.scale(z, Mono(), "scale_free"), "offset", value=1.0)
    z = g.lerp(z, y, "lerp", "w")
    z = g.scale(z, Mono.of(width=1), "scale_fixed")
    z = g.stop_gradient(g.zero(z, "zeroed"), "detached")
    z = g.linear(z, ff, "W")
    one, copies, cls = g.dim("one", base_size=1), g.dim("copies", base_size=2), g.dim("cls", base_size=3)
    g.loss(g.expand(g.feature_reduce(z, ff, one, "pooled", "mean", (2,), True), (copies, one), "expanded"))
    split = g.reshape(z, (h, hd), "split")
    g.loss(g.concat([split, split], (h, g.dim("hd2", width=1)), "cat_features"))
    g.loss(g.feature_softmax(g.linear(z, cls, "W_cls"), cls, "soft"))
    return g, {"d": 4, "ff": 6, "hd": 3, "hd2": 6}


def test_declared_true_permutes_pointwise_ops():
    g, base = _pointwise()
    assert _declared_true(g, base) == {"norm", "gain", "bias", "act", "add", "mul", "offset", "scale", "lerp",
                                       "stop_gradient", "zero", "linear", "reshape", "concat", "feature_reduce",
                                       "expand", "feature_softmax"}


def _stream_ops():
    g = Graph()
    d, ff, n = g.dim("d", width=1), g.dim("ff", width=1), g.dim("n", base_size=2)
    x = _dense(g, "x", d)
    s = g.stream(g.linear(x, d, "embed"), "stream", depth=Mono.of(depth=1))
    mlp = g.linear(g.act(g.linear(g.norm(s, "ln"), ff, "W_up"), "relu", "act"), d, "W_down")
    out = g.residual(s, mlp, "res", scale=Mono.of(depth=-1))
    stack = g.depth_stack(x, "stack", depth=Mono.of(depth=1))
    block = g.linear(x, d, "W_block")
    g.loss(g.depth_read(stack, "read", partial=block))
    g.loss(g.depth_push(stack, block, "push"))
    hyper = g.stream(g.expand(g.linear(x, d, "embed_n"), (n, d), "copies"), "hyper", depth=Mono.of(depth=1))
    xh = g.norm(hyper, "xh", gain=False)
    mixing = g.sinkhorn(g.bias(g.linear(xh, (n, n), "W_mix"), "S_mix"), n, n, "mixing", eps=0.0)
    write = g.act(g.bias(g.linear(xh, (n,), "W_write"), "S_write"), "sigmoid", "write")
    branch = g.linear(g.norm(g.mix(write, hyper, n, "read_in"), "ln_in"), d, "W_branch")
    g.loss(g.hyper_residual(hyper, mixing, write, branch, "res_hyper", scale=Mono.of(depth=-1)))
    g.loss(out)
    return g, {"d": 4, "ff": 6}


def test_stream_fixed_points_permute():
    g, base = _stream_ops()
    assert _declared_true(g, base, depths={"stream": 2, "stack": 2, "hyper": 2}) == {
        "linear", "norm", "act", "stream", "residual", "depth_stack", "depth_read", "depth_push", "bias", "expand",
        "sinkhorn", "mix", "hyper_residual"}


def test_route_and_mix_permute():
    g = Graph()
    members, hidden = g.dim("members", base_size=4), g.dim("hidden", width=1)
    x = _dense(g, "x", g.dim("in", width=1))
    scores, values = g.linear(x, members, "W_scores"), g.linear(x, (members, hidden), "W_values")
    g.loss(g.route(scores, values, members, g.dim("top", base_size=2), "routed", scale=Mono()))
    g.loss(g.mix(scores, values, members, "mixed"))
    assert _declared_true(g, {"in": 3, "hidden": 5}) == {"linear", "route", "mix"}


def test_reshape_branches():
    g = Graph()
    h, hd = g.dim("h", base_size=2), g.dim("hd", base_size=3)
    x, y = _dense(g, "x", h, hd), _dense(g, "y", h, hd)
    g.loss(g.reshape(x, (hd, h), "feature_order", order=(0, 1, 3, 2)))
    g.loss(g.slice(x, (g.dim("half", base_size=1), hd), "feature_slice", select={0: (0, 0.5)}))
    same = g.reshape(y, (h, hd), "same")
    same.producer.attrs["physical_identity"] = True
    g.loss(same)
    assert _declared_true(g, {}) == {"reshape"}
    assert {op.output.name for op, ok, out in _executed(g, {}) if of(op).position_wise(op)} == {
        "feature_order", "feature_slice", "same"}
    moved = Graph()
    h, hd = moved.dim("h", base_size=2), moved.dim("hd", base_size=3)
    x = _dense(moved, "x", h, hd)
    moved.loss(moved.reshape(x, (h, hd), "position_axis_moved", order=(1, 0, 2, 3)))
    moved.loss(moved.slice(x, (h, hd), "position_selected", position_index=(1, 0)))
    _fires(moved, {}, {"position_axis_moved", "position_selected"})


def test_norm_over_slots_does_not_permute():
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    x = _dense(g, "x", d)
    layout = ("batch", g.seq, d)
    over = {"batch_norm": (0,), "position_norm": (1,)}
    for name, axes in over.items():
        extents = tuple(Count(Mono.of(batch=1), "batch") if layout[a] == "batch" else Count(g.seq) for a in axes)
        g.loss(g.norm(x, name, gain=False, kind="l2", eps=0.0, over=Reduction.of(g, extents, "norm", (axes, 3))))
    _fires(g, {"d": 3}, set(over))


def test_tables_and_positions_do_not_permute():
    g = Graph()
    d = g.dim("d", width=1)
    x = _dense(g, "x", d)
    table = [[[1.0 + k] for k in range(POSITIONS)]]                    # one entry per position, shared by the batch
    scaled = g.scale(x, Mono(), "scale_table")
    scaled.producer.attrs["table_value"] = table
    shifted = g.offset(x, "offset_table", table="positions")
    shifted.producer.attrs["table_value"] = table
    g.loss(scaled)
    g.loss(shifted)
    g.loss(g.concat([x, x], (d,), "cat_positions", along="positions"))
    two = g.dim("two", base_size=2)
    g.loss(g.rope(_dense(g, "q", g.dim("pairs", width=1), two), "rotated", over=two))
    _fires(g, {"d": 4, "pairs": 3}, {"scale_table", "offset_table", "cat_positions", "rotated"})


# Not executed here: a convolution, spatial_pool and unfold (their spatial attributes come from the frontend's trace)
# and pairwise ops (attend, contract, softmax, keyed mix: tensors over (query, key) pairs, not slots).


def test_dropout_in_training_does_not_permute():
    g = Graph()
    g.loss(g.dropout(_dense(g, "x", g.dim("d", width=1)), 0.5, "dropped"))
    _fires(g, {"d": 8}, {"dropped"}, training=True)


@pytest.mark.parametrize("attribute", ["buffer", "table_value", "table_selection", "table_dtype", "table_divide"])
def test_a_table_attribute_makes_scale_not_position_wise(attribute):
    g = Graph()
    scaled = g.scale(_dense(g, "x", g.dim("d")), Mono(), "scaled")
    assert of(scaled.producer).position_wise(scaled.producer)
    scaled.producer.attrs[attribute] = ()
    assert not of(scaled.producer).position_wise(scaled.producer)


def test_pair_values_of_mix_are_not_position_wise():
    """Keyed pair values come from other positions' keys; slot permutation of given tensors cannot show that."""
    g = Graph()
    n = g.dim("n", base_size=2)
    mixed = g.mix(_dense(g, "w", n), _dense(g, "v", n), n, "mixed", keys=Mono.of(keys=1))
    assert not of(mixed.producer).position_wise(mixed.producer)

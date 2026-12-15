"""The returned coefficients must not silently rely on a refuted premise."""
import pytest
import torch

from dataclasses import replace

from tensor_engine import ADAM, CoreUnavailableWarning, Graph, UnitInit, core, derive_for, parameterize
from tensor_engine.assumptions import BOUNDED_CENTRED_SHARE, LAYER_NORM_UNCORRELATED, Decision
from tensor_engine.errors import DerivationError, FirstStepRefused
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Reduction
from tensor_engine.measurable import rows
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.onset import copies_at_init
from tensor_engine.parameterization import rule_for
from tensor_engine.primitives import of
from tensor_engine.primitives.base import UndeclaredSums
from tensor_engine.primitives.residual import UNCORRELATED_WRITES, _write_correlation_failure
from tensor_engine.rules_data import _decided, _load_decided
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tests.plants.premise_violations import model


@pytest.mark.parametrize("written,eps,residue,premise", [
    (False, 0, True, BOUNDED_CENTRED_SHARE),
    (False, 1e-6, True, BOUNDED_CENTRED_SHARE),
    (True, 0, True, UNCORRELATED_WRITES),
    (True, 0, False, UNCORRELATED_WRITES),
])
def test_refuted_premise_refuses_rules(written, eps, residue, premise):
    d = derive_for(model(written=written, eps=eps, residue=residue), ADAM)
    assert premise not in d.stated
    failed = [p for p in d.decided if p.outcome is Decision.FAILED and p.reason.startswith("y:")]
    expected = [(premise.name, "width=1" if residue else None)]
    if not written:
        expected.append((LAYER_NORM_UNCORRELATED.name, "width=1"))
        assert LAYER_NORM_UNCORRELATED not in d.stated
    assert [(p.name, p.ray) for p in failed] == expected
    op = d.graph.tensors["y"].producer
    with pytest.raises(UndeclaredSums, match=premise.name):
        of(op).accumulations(op, d)
    rules = parameterize(d, ADAM)
    for name in ("W_in", "W_out", "step" if written else "y"):
        assert premise not in rules[name].assumes
        with pytest.raises(DerivationError, match=f"refuted premise: {premise.name}"):
            rule_for(rules, name, trainable=True)


def _row(change, *, growing=True, eps=1e-6):
    g = Graph()
    i, k = g.dim("i", base_size=8), g.dim("k", base_size=8)
    h = g.dim("h", width=int(growing), base_size=8)
    x = g.linear(g.input("x", i, encoding="dense"), h, "W_in")
    y = g.norm(change(g, x), "y", kind="layer", eps=eps, gain=True)
    g.loss(g.linear(y, k, "W_out"), CROSS_ENTROPY)
    return derive_for(g, ADAM)


def _model(d, rules, *, width=1, with_derivation=True, **kwargs):
    shape = Shape({n: dim.base_size for n, dim in d.graph.dims.items()}, {"width": width}, {})
    return GraphModel(d.graph, d if with_derivation else None, rules, shape, **kwargs)


@pytest.mark.parametrize("growing,eps", [(True, 1e-6), (True, 1), (False, 1e-6)])
def test_shift_refutes_the_constant_not_the_exponents(growing, eps):
    d = _row(lambda g, x: g.offset(x, "shift", value=1), growing=growing, eps=eps)
    assert d.refuted_premises == {("y", LAYER_NORM_UNCORRELATED.name)}
    assert LAYER_NORM_UNCORRELATED not in d.stated
    assert BOUNDED_CENTRED_SHARE in d.stated
    rules = parameterize(d, ADAM)
    for name in ("W_in", "y", "W_out"):
        rule = rule_for(rules, name, trainable=True)
        assert not rule.refused and LAYER_NORM_UNCORRELATED not in rule.assumes
    op = d.graph.tensors["y"].producer
    mean, = [s for s in of(op).accumulations(op, d) if s.what == "mean"]
    assert mean.gain == mean.length and not mean.assumes
    for supplied in (True, False):
        m = _model(d, rules, width=32, with_derivation=supplied)
        with pytest.raises(FirstStepRefused, match=LAYER_NORM_UNCORRELATED.name):
            m.predicted_rms(1)
        with pytest.raises(FirstStepRefused, match=LAYER_NORM_UNCORRELATED.name):
            step_constants(m, ADAM, betas=(0.9, 0.99))
        with pytest.raises(FirstStepRefused, match=f"unit constant.*{LAYER_NORM_UNCORRELATED.name}"):
            _model(d, parameterize(d, ADAM, UnitInit()), with_derivation=supplied, unit=True, seq_len=1)


def test_shifted_exact_copies_refute_both_premises():
    g = Graph()
    i, h = g.dim("i", base_size=8), g.dim("h", width=1, base_size=8)
    r, flat = g.dim("r", width=1, base_size=8), g.dim("flat", width=2, base_size=64)
    u = g.linear(g.input("data", i, encoding="dense"), h, "W_in")
    x = g.offset(g.expand(u, (h, r), "copy", new=(1,)), "shift", value=1)
    y = g.norm(x, "y", kind="layer", over=(r,), eps=1e-6)
    g.loss(g.linear(g.reshape(y, (flat,), "merge"), i, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    for premise in (BOUNDED_CENTRED_SHARE, LAYER_NORM_UNCORRELATED):
        assert ("y", premise.name) in d.refuted_premises
        assert premise not in d.stated
    assert parameterize(d, ADAM)["W_in"].refused


@pytest.mark.parametrize("offset,scale", [(1, -1), (-1, -1), (1, 0)])
def test_relu_needs_dominance_on_a_nonzero_branch(offset, scale):
    def change(g, x):
        z = g.scale(x, Mono.of(width=scale), "scale")
        return g.act(g.offset(z, "shift", value=offset), "relu", name="activation")
    d = _row(change)
    if offset > 0 and scale < 0:
        assert d.refuted_premises == {("y", p.name) for p in (BOUNDED_CENTRED_SHARE, LAYER_NORM_UNCORRELATED)}
    else:
        assert not d.refuted_premises


def test_cancelled_shifts_leave_the_premise_open():
    d = _row(lambda g, x: g.offset(g.offset(x, "positive", value=1), "negative", value=-1))
    assert not d.refuted_premises


def test_a_fixed_size_row_without_a_cross_moment_certificate_is_open():
    d = _row(lambda g, x: g.offset(g.norm(x, "centered", kind="layer", gain=False), "shift", value=1),
             growing=False)
    assert not d.refuted_premises


@pytest.mark.parametrize("scale", [ONE, Mono.of(width=-1)])
@pytest.mark.parametrize("constant", [True, False])
def test_unit_activation_scale_can_cancel_a_shift(scale, constant):
    def change(g, x):
        z = g.offset(g.zero(x, "zero"), "two", value=2) if constant else x
        branch = g.act(g.scale(z, scale, "scaled"), "abs", name="branch")
        if constant:
            return g.add(x, g.offset(branch, "minus", value=-1), "sum")
        return g.offset(branch, "sum", value=1)
    d = _row(change)
    assert not d.refuted_premises
    rules = parameterize(d, ADAM, UnitInit())
    for width in (1, 4, 16):
        m = _model(d, rules, width=width, with_derivation=False, unit=True, seq_len=1)
        _, seen = m(None, record=True, inputs={"x": torch.ones(2, 1, 8)})
        if constant:
            assert torch.equal(seen["sum"][0], seen["W_in"][0])
        else:
            assert seen["sum"][0].var(dim=-1).min() > 0


@pytest.mark.parametrize("unit", [False, True])
def test_unit_own_row_rescaling_can_undo_a_shrinking_summand(unit):
    g = Graph()
    vocab, h, k = g.dim("vocab", base_size=8), g.dim("h", width=1, base_size=64), g.dim("k", base_size=8)
    x = g.linear(g.input("tokens", vocab, encoding="one_hot"), h, "W")
    small = g.scale(x, Mono.of(depth=-1), "small")
    tied = g.linear(small, vocab, "tied", shared="W", parameter_transpose=True)
    y = g.norm(g.offset(tied, "shift", value=1), "y", kind="layer", eps=1e-6)
    g.loss(g.linear(y, k, "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert not d.refuted_premises
    assert BOUNDED_CENTRED_SHARE in d.stated
    rules = parameterize(d, ADAM, UnitInit()) if unit else parameterize(d, ADAM)
    base = {n: dim.base_size for n, dim in g.dims.items()}
    for depth in (1, 16, 256):
        shape = Shape(base, {"width": 1, "depth": depth}, {})
        model_at_depth = GraphModel(g, d, rules, shape, unit=unit, seq_len=1)
        if depth == 1:
            initial = model_at_depth.state_dict()
        else:
            model_at_depth.load_state_dict(initial)
        _, seen = model_at_depth(torch.arange(base["vocab"]).view(-1, 1), record=True)
        if depth == 1:
            reference = seen["tied"][0]
            assert reference.var(dim=-1).min() > 0
        assert torch.equal(seen["tied"][0], reference if unit else reference / depth)


@pytest.mark.parametrize("written", [False, True])
def test_cancelled_source_is_not_a_nonzero_witness(written):
    g = Graph()
    i, h = g.dim("i", base_size=8), g.dim("h", width=1, base_size=8)
    u = g.linear(g.input("x", i, encoding="dense"), h, "W")
    z = g.add(u, g.scale(u, ONE, "negative", base_factor=-1), "cancel")
    if written:
        x = g.stream(g.norm(z, "start", gain=False, eps=1e-6), "stream", depth=ONE)
        g.base_depths["stream"] = 1
        fresh = g.linear(g.input("noise", i, encoding="dense"), h, "W_noise")
        y = g.residual(x, g.add(g.stop_gradient(x, "echo"), fresh, "write"), "y", normalized="step")
    else:
        r, flat = g.dim("r", width=1, base_size=8), g.dim("flat", width=2, base_size=64)
        copied = g.expand(z, (h, r), "copy", new=(1,))
        y = g.norm(copied, "y", kind="layer", over=(r,), eps=1e-6)
        y = g.reshape(y, (flat,), "merge")
    g.loss(g.linear(y, i, "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert not d.refuted_premises
    if written:
        op = d.graph.tensors["y"].producer
        depth, = [s for s in of(op).accumulations(op, d) if s.what == "depth"]
        assert UNCORRELATED_WRITES in depth.assumes
    else:
        assert LAYER_NORM_UNCORRELATED in d.stated and BOUNDED_CENTRED_SHARE in d.stated


def test_missing_core_refuses_shift_as_unchecked(monkeypatch):
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.warns(CoreUnavailableWarning):
        d = derive_for(model(shrink=ONE), ADAM)
    assert core.UNAVAILABLE in d.stated
    for premise in (LAYER_NORM_UNCORRELATED, BOUNDED_CENTRED_SHARE):
        assert ("y", premise.name) in d.refuted_premises
        decided = [p for p in d.decided if p.name == premise.name]
        assert decided and all(p.outcome is Decision.FAILED and "init lineage unchecked" in p.reason for p in decided)


def test_equal_scale_remainder_without_a_cross_moment_proof_is_open():
    d = derive_for(model(written=True, shrink=ONE, wrapper="opaque"), ADAM)
    assert not d.refuted_premises
    assert not any(rule.refused for rule in parameterize(d, ADAM).values())


def test_equal_scale_fresh_write_refutes_correlation_but_not_with_an_unattained_stream():
    d = derive_for(model(written=True, shrink=ONE), ADAM)
    op = d.graph.tensors["y"].producer
    stream = op.inputs[0].name
    assert any(p.name == UNCORRELATED_WRITES.name and p.outcome is Decision.FAILED and p.ray is None
               for p in d.decided)
    assert d.attained_forward[stream] == d.forward[stream]
    assert not rows(d).exact(op.inputs[0])  # the extra fact cannot admit a floor reading
    smaller = d.attained_forward[stream] + Mono.of(width=-1)
    bounded = replace(d, attained_forward={**d.attained_forward, stream: smaller})
    assert _write_correlation_failure(op, bounded) is None


@pytest.mark.parametrize("written,wrapper", [
    (False, "bias"), (False, "zero"), (False, "reshape"), (False, "scale"),
    (True, "bias"), (True, "zero"), (True, "scale"), (True, "reshape"),
])
def test_exact_rewrites_keep_the_witness(written, wrapper):
    d = derive_for(model(written=written, wrapper=wrapper, residue=False), ADAM)
    premise = UNCORRELATED_WRITES if written else BOUNDED_CENTRED_SHARE
    assert ("y", premise.name) in d.refuted_premises


@pytest.mark.parametrize("written,premise", [(False, BOUNDED_CENTRED_SHARE), (True, UNCORRELATED_WRITES)])
def test_zero_init_override_keeps_the_affine_witness(written, premise):
    graph = model(written=written, wrapper="bias", residue=False)
    declared = derive_for(graph, ADAM)
    graph.params["zero_bias"].zero_init = False
    drawn = derive_for(graph, ADAM)
    overridden = derive_for(graph, ADAM, init={"zero_bias": "zero"})
    assert ("y", premise.name) not in drawn.refuted_premises
    assert ("y", premise.name) in overridden.refuted_premises == declared.refuted_premises


def test_joint_ray_is_recorded_without_a_coordinate_axis_witness():
    g = Graph()
    i, h, k = g.dim("in", base_size=8), g.dim("h", width=1, heads=1, base_size=64), g.dim("k", base_size=8)
    x = g.input("x", i, encoding="dense")
    u = g.scale(g.linear(x, h, "W_u"), Mono.of(width=-1), "small_w")
    v = g.scale(g.linear(x, h, "W_v"), Mono.of(heads=-1), "small_h")
    y = g.norm(g.offset(g.add(u, v), "offset", value=1), "y", kind="layer", eps=1e-6)
    g.loss(g.linear(y, k, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    (verdict,) = [p for p in d.decided if p.name == BOUNDED_CENTRED_SHARE.name]
    assert verdict.outcome is Decision.FAILED
    assert verdict.ray == "heads=1, width=1"
    assert _load_decided(_decided(verdict), "refutation") == verdict


@pytest.mark.parametrize("axis,layout", [(None, True), (3, True), (2, True), (2, False), (3, False), (None, False)],
                         ids=["implicit", "explicit", "wrong-physical-axis", "unknown-wrong-axis", "unknown-layout", "implicit-unknown-layout"])
@pytest.mark.parametrize("mixed", [False, True])
def test_exact_copies_must_cover_the_whole_statistic(axis, layout, mixed):
    g = Graph()
    i, h = g.dim("in", base_size=8), g.dim("h", width=1, base_size=64)
    r = g.dim("r", width=1, base_size=64)
    k = g.dim("k", base_size=8)
    data = g.input("x", i, encoding="dense")
    x = g.linear(data, h, "W_in")
    tiled = g.expand(x, (h, r), "copied", new=(1,))
    over = r
    if mixed:
        over = g.dim("joined", width=1, base_size=128)
        varying = g.linear(data, (h, r), "W_varying")
        tiled = g.concat([tiled, varying], (h, over), "mixed")
    flat = g.dim("flat", width=2, base_size=64 * over.base_size)
    tiled.layout = ("batch", g.counts.seq, h, over) if layout else None
    statistic = (over,) if axis is None else Reduction.of(g, (over,), "explicit", executed=((axis,), 4))
    if axis is not None and (axis == 2 or not layout):     # axis 2 holds h; without a layout the axes place no feature
        with pytest.raises(ValueError, match="not hold" if layout else "do not determine where the features"):
            g.norm(tiled, "y", kind="layer", over=statistic, eps=1e-6)
        return
    y = g.norm(tiled, "y", kind="layer", over=statistic, eps=1e-6)
    g.loss(g.linear(g.reshape(y, (flat,), "flat"), k, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert (("y", BOUNDED_CENTRED_SHARE.name) in d.refuted_premises) is (not mixed and axis != 2 and layout)


def test_a_gradient_cut_stops_upstream_refusal_without_cutting_value_reads():
    g = Graph()
    i, h, k = g.dim("i", base_size=8), g.dim("h", width=1, base_size=64), g.dim("k", base_size=8)
    x = g.linear(g.input("x", i, encoding="dense"), h, "W_in")
    small = g.scale(g.stop_gradient(x, "detach"), Mono.of(width=-1), "small")
    y = g.norm(g.offset(small, "offset", value=1), "y", kind="layer", eps=1e-6)
    g.loss(g.linear(y, k, "W_bad_head"), CROSS_ENTROPY)
    g.loss(g.linear(x, k, "W_clean_head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    assert rules["W_bad_head"].refused
    assert not rules["W_in"].refused
    assert not rules["W_clean_head"].refused


@pytest.mark.parametrize("write,refuted", [
    ("dominated", False), ("antiparallel", True), ("zero-factor", True), ("free-zero-factor", True),
    ("cancelled", False), ("opaque-cancelled", True),
])
def test_residual_combines_copy_powers_and_compares_the_remainder(write, refuted):
    g = Graph()
    i, h, k = g.dim("i", base_size=8), g.dim("h", width=1, base_size=64), g.dim("k", base_size=8)
    x = g.linear(g.input("x", i, encoding="dense"), h, "W_in")
    x = g.stream(g.norm(x, "start", gain=False), "stream", depth=ONE)
    sx = g.stop_gradient(x, "detach")
    shrink = Mono.of(width=-1)
    echo = g.scale(sx, shrink if write == "dominated" else ONE, "negative", base_factor=-1)
    if write == "cancelled":
        echo = g.add(echo, sx, "cancel")
    if write == "antiparallel":
        rest = g.scale(sx, shrink, "negative_small", base_factor=-1)
    elif write in ("zero-factor", "free-zero-factor"):
        rest = g.scale(sx, None if write == "free-zero-factor" else ONE, "zero_factor", base_factor=0)
    else:
        rest = g.linear(g.input("noise", i, encoding="dense"), h, "W_write")
        if write == "opaque-cancelled":
            u = g.act(rest, "relu", name="opaque")
            rest = g.add(u, g.scale(u, ONE, "negate", base_factor=-1), "cancel")
    y = g.residual(x, g.add(echo, rest, "write"), "y", normalized="step")
    g.loss(g.linear(y, k, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert (("y", UNCORRELATED_WRITES.name) in d.refuted_premises) is refuted
    op = d.graph.tensors["y"].producer
    if refuted:
        with pytest.raises(UndeclaredSums, match=UNCORRELATED_WRITES.name):
            of(op).accumulations(op, d)
    else:
        sums = of(op).accumulations(op, d)
        assert UNCORRELATED_WRITES in next(s.assumes for s in sums if s.what == "depth")


def test_downstream_parameter_not_reading_norm_scale_is_not_refused():
    g = model()
    y = g.tensors["y"]
    k = g.loss_inputs[0].dims[0]
    z = g.offset(g.zero(y, "cut"), "constant", value=1)
    g.loss(g.linear(z, k, "W_cut"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert ("y", BOUNDED_CENTRED_SHARE.name) in d.refuted_premises
    assert d.graph.tensors["cut"].producer.inputs == (d.graph.tensors["y"],)
    assert not parameterize(d, ADAM)["W_cut"].refused


def test_refutation_does_not_remove_another_norms_open_premise():
    g = model()
    d_in, d, d_out = g.tensors["data"].dims[0], g.tensors["W_in"].dims[0], g.loss_inputs[0].dims[0]
    x = g.linear(g.input("other", d_in, encoding="dense"), d, "W_clean")
    y = g.norm(x, "clean", kind="layer")
    g.loss(g.linear(y, d_out, "clean_head"), g.objectives[g.loss_inputs[0]])
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    assert BOUNDED_CENTRED_SHARE in d.stated
    assert BOUNDED_CENTRED_SHARE in rules["W_clean"].assumes
    assert BOUNDED_CENTRED_SHARE not in rules["W_in"].assumes
    assert not rules["W_clean"].refused


@pytest.mark.parametrize("base_depth", [None, 1, 2], ids=["undeclared", "one-block", "two-blocks"])
def test_copy_witness_cannot_use_an_unexecuted_block(base_depth):
    g = Graph()
    i, n, h = g.dim("i", base_size=8), g.dim("n", base_size=4), g.dim("h", width=1, base_size=64)
    k, flat = g.dim("k", base_size=8), g.dim("flat", width=1, base_size=256)
    start = g.linear(g.input("x", i, encoding="dense"), (n, h), "W_in")
    x = g.stream(start, "stream", depth=ONE)
    if base_depth is not None:
        g.base_depths["stream"] = base_depth
    over = Reduction.of(g, (n,), "stream axis", executed=((2,), 4))
    y = g.norm(x, "y", kind="layer", over=over, eps=1e-6, gain=False)
    b = g.feature_reduce(g.act(y, "relu", "relu"), (n,), (h,), "branch", operation="mean",
                         axes=(2,), keepdim=False)
    logits = g.zero(g.input("mix", (n, n), encoding="dense"), "zero_mix")
    m = g.sinkhorn(logits, n, n, "mixing", eps=0)
    write = g.act(g.zero(g.input("weight", n, encoding="dense"), "zero_weight"), "sigmoid", "write")
    z = g.hyper_residual(x, m, write, b, "update", scale=ONE)
    g.loss(g.linear(g.reshape(z, (flat,), "merge"), k, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    # stated at every depth until the copy-recurrence energy witness returns (todo R10)
    assert ("y", BOUNDED_CENTRED_SHARE.name) not in d.refuted_premises and BOUNDED_CENTRED_SHARE in d.stated
    recurrence = copies_at_init(d.graph, frozenset())
    assert 0 not in recurrence.at(0)[1]["stream"]
    assert 0 in recurrence.at(len(recurrence.states) + 2)[1]["stream"]


@pytest.mark.parametrize("depth", [ONE, Mono.of(depth=1)], ids=["fixed", "growing"])
@pytest.mark.parametrize("zero_write", [False, True], ids=["live-write", "zero-write"])
def test_copied_statistic_after_the_stream_holds_at_every_final_depth(depth, zero_write):
    g = Graph()
    i, h = g.dim("i", base_size=8), g.dim("h", width=1, base_size=64)
    r, flat = g.dim("r", width=1, base_size=64), g.dim("flat", width=2, base_size=4096)
    k = g.dim("k", base_size=8)
    data = g.input("x", i, encoding="dense")
    x = g.stream(g.linear(data, h, "W_in"), "stream", depth=depth)
    g.base_depths["stream"] = 5
    b = g.linear(data, h, "W_write")
    z = g.residual(x, g.zero(b, "zero_write") if zero_write else b, "update", scale=ONE)
    y = g.norm(g.expand(z, (h, r), "tile", new=(1,)), "y", kind="layer", over=(r,), eps=1e-6)
    g.loss(g.linear(g.reshape(y, (flat,), "merge"), k, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    # a zero write is stated until the copy-recurrence energy witness returns (todo R10)
    assert (("y", BOUNDED_CENTRED_SHARE.name) in d.refuted_premises) != zero_write

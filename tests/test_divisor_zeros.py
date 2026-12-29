"""Zero and epsilon rules of the ops that divide (norm, normalised residual, normalised route) agree with their executed
divisor: an identically zero statistic over a floor is eps-set, over no floor 0 / 0 (no zero claimed), a zero branch
over a nonzero stream is neither, a sum of scores not certified positive may vanish, a fully masked softmax row is
0 / 0, and each is decided in the executed dtype."""
import types

import pytest
import torch

from tensor_engine import Graph, Mono
from tensor_engine.errors import DerivationError
from tensor_engine.onset import eps_dominated, zero_at_init
from tensor_engine.primitives import of
from tensor_engine.primitives.dependence import Step


def _step(op, constants, out_shape, dtype=torch.float64, kinds=()):
    """A per-entry rule's view of ``op`` given its inputs' known values, executed in ``dtype`` (a route selects two
    of its members: the scores' last axis)."""
    ctx = types.SimpleNamespace(dtype=dtype, factor=lambda op: 1.0,
                                size=lambda dim: 2 if dim.name == "topk" else constants[0].shape[-1])
    return Step(op, ctx, [tuple(c.shape) for c in constants], out_shape, None,
                constants, None, (None,) * len(constants), kinds)


def _residual(zero_stream: bool):
    g = Graph()
    d = g.dim("d", width=1)
    stream = g.stream(g.linear(g.input("x", d, encoding="dense"), d, "W_in"), "s", depth=Mono.of(depth=1))
    branch = g.linear(stream, d, "W_branch")
    g.loss(g.linear(g.residual(stream, branch, "res", normalized="step"), g.dim("out"), "head"))
    return g, ({"W_in"} if zero_stream else {"W_branch"})


def test_a_normalised_residual_is_eps_set_only_where_its_stream_is_zero():
    for zero_stream, dominated in ((False, False), (True, True)):
        g, zero = _residual(zero_stream)
        assert ("res" in eps_dominated(g, zero)) is dominated


def _norm(eps: float, entries: Mono | int, constant_gain: float = 1.0):
    g = Graph()
    d = g.dim("d", base_size=entries) if isinstance(entries, int) else g.dim("d", **{"width": 1})
    x = g.linear(g.input("x", d, encoding="dense"), d, "W")
    g.loss(g.linear(g.norm(x, "n", gain=False, kind="layer", eps=eps, constant_gain=constant_gain), g.dim("out"),
                    "head"))
    return g


def test_a_norm_of_a_zero_input_is_eps_set_only_over_a_floor():
    """Over a floor it is eps-set; without one 0 / 0, a constant neither evaluated nor certified nonzero: refused."""
    assert "n" in eps_dominated(_norm(1e-6, Mono()), {"W"})
    with pytest.raises(DerivationError, match="n: computed from constants at init"):
        eps_dominated(_norm(0.0, Mono()), {"W"})


def test_an_eps_free_one_entry_layer_norm_claims_no_zero():
    """x - mean(x) over one entry is 0, over an eps-free divisor 0 / 0: executed NaN, not the zero a floor gives."""
    for eps, zero in ((1e-6, True), (0.0, False)):
        _, zeros = zero_at_init(_norm(eps, 1))
        assert zeros["n"] is zero
        executed = torch.nn.functional.layer_norm(torch.randn(3, 1), (1,), eps=eps)
        assert bool((executed == 0).all()) is zero


def test_an_eps_free_one_entry_layer_norm_has_no_constant_zero_entry():
    """The per-entry constants path agrees with `forward_zero`: 0 / 0 without a floor, the eps-set 0 over one."""
    for eps, zero in ((1e-6, True), (0.0, False)):
        g = _norm(eps, 1)
        op = next(op for op in g.ops if op.kind == "norm")
        step = _step(op, [torch.full((3, 1), float("nan"))], (3, 1))
        assert bool((of(op).constants(op, step).value == 0).all()) is zero


def test_a_traced_zero_gain_carries_no_row_direction():
    """A traced constant overrides the default gain even without the zero_init flag."""
    g = Graph()
    g.init_laws["n"], g.init_constants["n"] = "const", 0.0
    x = g.input("x", g.dim("d", base_size=3), encoding="dense")
    op = g.norm(x, "n").producer
    ctx = types.SimpleNamespace(unit=False, dtype=torch.float64)
    w = of(op).init(op, (3,), 1, ctx)
    assert not of(op).run(op, [torch.ones(1, 1, 3)], w, ctx).any()
    assert not of(op).row_multiple(op, x.dims)
    assert not of(op).renormalises_output(op)


def test_a_zero_gain_certifies_zero_only_over_a_nonzero_divisor():
    """A known row [1, 1] into an eps-free layer norm of gain 0: centred to zero, 0 * 0 / 0 executes as NaN, so no zero
    is certified; over a floor it is 0, and a row of nonzero spread is 0 either way."""
    row = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    for eps, zero in ((0.0, [False, True]), (1e-6, [True, True])):
        op = next(op for op in _norm(eps, 2, constant_gain=0.0).ops if op.kind == "norm")
        step = _step(op, [row], (2, 2))
        assert (of(op).constants(op, step).value == 0).all(-1).tolist() == zero
        executed = 0.0 * torch.nn.functional.layer_norm(row, (2,), eps=eps)
        assert (executed == 0).all(-1).tolist() == zero


def test_a_statistic_within_rounding_is_no_evidence():
    """A known row [0.1] x 3 centres to a rounding residue here but executes as 0 / 0: no zero is certified."""
    op = next(op for op in _norm(0.0, 3, constant_gain=0.0).ops if op.kind == "norm")
    row = torch.full((1, 3), 0.1, dtype=torch.float64)
    assert not (of(op).constants(op, _step(op, [row], (1, 3))).value == 0).any()
    assert bool(torch.nn.functional.layer_norm(row.float(), (3,), eps=0.0).isnan().all())


def test_the_divisor_is_decided_in_the_executed_dtype():
    """[1e-30, -1e-30] has a positive variance in float64 but underflows to 0 in float32, where an eps-free layer norm
    of gain 0 executes as NaN: certified zero in float64 only."""
    op = next(op for op in _norm(0.0, 2, constant_gain=0.0).ops if op.kind == "norm")
    row = torch.tensor([[1e-30, -1e-30]], dtype=torch.float64)
    for dtype, zero in ((torch.float64, True), (torch.float32, False)):
        assert bool((of(op).constants(op, _step(op, [row], (1, 2), dtype)).value == 0).all()) is zero
        assert bool((0.0 * torch.nn.functional.layer_norm(row.to(dtype), (2,), eps=0.0) == 0).all()) is zero


def test_an_eps_the_executed_dtype_cannot_hold_is_no_floor():
    """eps = 1e-50 underflows in float32: a zero row's norm executes as 0 / 0 there, eps-set to 0 in float64."""
    op = next(op for op in _norm(1e-50, 2).ops if op.kind == "norm")
    row = torch.zeros(1, 2, dtype=torch.float64)
    for dtype, zero in ((torch.float64, True), (torch.float32, False)):
        assert bool((of(op).constants(op, _step(op, [row], (1, 2), dtype)).value == 0).all()) is zero
        assert bool((torch.nn.functional.layer_norm(row.to(dtype), (2,), eps=1e-50) == 0).all()) is zero


def test_a_known_zero_score_row_wins_over_a_positive_floor():
    """A row of known zero scores is 0 / 0, no zero; a row of known positive ones keeps the zero values' zero."""
    op = _route("bounded_decay")
    scores = torch.tensor([[0.0, 0.0], [0.5, 0.5]], dtype=torch.float64)
    known = of(op).constants(op, _step(op, [scores, torch.zeros(2, 2, 3, dtype=torch.float64)], (2, 3))).value
    assert (known == 0).all(-1).tolist() == [False, True]


def test_a_fully_masked_softmax_row_certifies_nothing():
    """Every logit of a row at -inf (a fully padded row) executes as NaN: neither softmax certifies its zeros there,
    while a row keeping a finite logit certifies its masked entries."""
    from tensor_engine.primitives import conformance_cases
    from tests.derivation_grid import GRAPHS
    inf = float("-inf")
    for op, logits, row in (
            (next(op for op in GRAPHS["transformer"]().ops if op.kind == "softmax"),
             torch.tensor([[[0.0, inf], [inf, inf]]], dtype=torch.float64).unsqueeze(-1), (0, 1)),     # (b, p, k, heads)
            (next(op for op in conformance_cases()["feature_softmax"].graph().ops if op.kind == "feature_softmax"),
             torch.tensor([[0.0, inf], [inf, inf]], dtype=torch.float64), (1,))):
        known = of(op).constants(op, _step(op, [logits], tuple(logits.shape))).value
        assert bool(of(op).run(op, [logits], None, None)[row].isnan().all())
        assert known[row].isnan().all() and (~known.isnan()).any()


def _sink_rows():
    """A causal sink softmax, its constants rule's view of two queries (the second sees only -inf scores) and the
    executions at sinks far below, at and far above the scores."""
    from tensor_engine.primitives import conformance_cases
    op = next(op for op in conformance_cases()["sink_softmax"].graph().ops if op.kind == "sink_softmax")
    logits = torch.tensor([[[0.0, 0.0], [float("-inf"), float("-inf")]]], dtype=torch.float64).unsqueeze(-1)
    return op, logits


def test_a_sink_softmax_certifies_the_zeros_of_hidden_and_fully_masked_entries_only_over_its_own_sink():
    """The sink is in the shift (max(row max, sink)) and the divisor: one of them is the shift, so the divisor is at
    least 1 and every masked entry is an exact 0, a fully masked row included; a divisor adding another
    exp(c - shift) is no such sum and certifies none."""
    from dataclasses import replace
    from tensor_engine.defn import term
    from tensor_engine.defn.constants import constants
    op, logits = _sink_rows()
    defn = of(op).defn(op)
    for dtype in (torch.float64, torch.float32):
        step = _step(op, [logits], tuple(logits.shape), dtype)
        step = replace(step, w_shape=(1,))
        known = of(op).constants(op, step).value
        assert known.isnan().flatten().tolist() == [True, False, False, False]
        assert (known.flatten()[1:] == 0).all()
        for sink in (-90.0, 0.0, 90.0):
            executed = defn.executes_as([logits.to(dtype)], torch.tensor([sink], dtype=dtype), None)
            assert (executed.flatten()[1:] == 0).all()
        den = defn.out.args[1]
        other = term.co("exp", term.co("sub", term.Const((), 0.0), den.args[1].args[0].args[1]))
        planted = replace(defn.out, args=(defn.out.args[0], replace(den, args=(den.args[0], other))))
        assert constants(replace(defn, out=planted), op, step).value.isnan().all()
        # a second operand of the shift varying along the keys (2 x scores): the shift differs per key, no entry is exp(0)
        scores = defn.out.args[0].args[0].args[0]
        key = next(label for label in scores.labels if label.name == "k")
        varying = term.softmax(scores, key, sink=term.co("add", scores, scores))
        unknown = replace(step, constants=[torch.full_like(logits, float("nan"))])
        assert constants(replace(defn, out=varying), op, unknown).value.isnan().all()


def _route(router: str, eps: float = 0.0):
    from tensor_engine.primitives.route import moe_block
    return next(op for op in moe_block(router=router, eps=eps).ops if op.kind == "route")


def test_a_route_eps_the_executed_dtype_cannot_hold_is_no_floor():
    """eps = 1e-50 underflows in float32: a zero score row's weights execute as 0 / 0 there, 0 / eps = 0 in float64."""
    from tensor_engine import torch_ops
    op = _route("bounded_decay", eps=1e-50)
    scores, values = torch.zeros(1, 2, dtype=torch.float64), torch.ones(1, 2, 3, dtype=torch.float64)
    for dtype, zero in ((torch.float64, True), (torch.float32, False)):
        known = of(op).constants(op, _step(op, [scores, values], (1, 3), dtype)).value
        assert bool((known == 0).all()) is zero
        executed = torch_ops.route(scores.to(dtype), values.to(dtype), 2, normalize=True, eps=1e-50)
        assert bool((executed == 0).all()) is zero


def test_a_negative_route_eps_is_refused():
    """S + eps vanishes at S = -eps, nonnegative scores included."""
    with pytest.raises(ValueError, match="negative eps"):
        _route("bounded_decay", eps=-0.5)


def _router_kinds(op, dtype=torch.float64):
    """The kinds of ``op``'s scores as their producer's own derived constants prove them."""
    producer = op.inputs[0].producer
    nan = torch.full((1, 2), float("nan"), dtype=torch.float64)
    return of(producer).constants(producer, _step(producer, [nan] * len(producer.inputs), (1, 2), dtype)).kind


def test_a_normalised_route_over_unsigned_scores_claims_no_zero():
    """Selected scores (1, -1) sum to zero: zero values give 0 / 0 when executed, so neither `forward_zero` nor the
    per-entry constants claim a zero, nor over merely nonnegative scores (a relu's, an underflowed sigmoid's or
    exp's, all zero at the selection); scores their producer proved positive never sum to zero and keep the claim."""
    from tensor_engine import torch_ops
    executed = torch_ops.route(torch.tensor([[1.0, -1.0]]), torch.zeros(1, 2, 3), 2, normalize=True)
    assert bool(executed.isnan().all())
    values = torch.zeros(1, 2, 3, dtype=torch.float64)
    for router in ("tanh", "sigmoid", "relu", "exp", "bounded_decay"):
        op, claimed = _route(router), router == "bounded_decay"
        assert of(op).forward_zero(op, [False, True], None) is claimed
        kinds = (_router_kinds(op), None)
        for scores, zero in ((torch.full((1, 2), float("nan")), claimed), (torch.tensor([[1.0, -1.0]]), False)):
            step = _step(op, [scores.double(), values], (1, 3), kinds=kinds)
            assert bool((of(op).constants(op, step).value == 0).all()) is zero, router


def test_a_route_change_across_a_singular_sum_is_a_change():
    """Zero values, selected scores [1, -1] -> [1, 1]: the output goes from NaN to 0, a change `changes` must report;
    over scores certified positive the zero values give 0 at both ends, no change."""
    from tensor_engine import torch_ops
    before, after = (torch_ops.route(torch.tensor([s]), torch.zeros(1, 2, 3), 2) for s in ([1.0, -1.0], [1.0, 1.0]))
    assert bool(before.isnan().all()) and bool((after == 0).all())
    for router, changes in (("tanh", True), ("bounded_decay", False)):
        op = _route(router)
        assert of(op).changes(op, [True, False], [False, True], [False, True], False, None) is changes


def test_a_normalised_route_of_zero_scores_has_no_structural_zero():
    from tensor_engine.primitives.route import moe_block
    op = next(op for op in moe_block().ops if op.kind == "route")
    k, n, dm = 2, 4, 3
    for normalize, varies in ((True, True), (False, False)):        # 0 / 0 is no structural zero; 0 * v is
        op.attrs["normalize"] = normalize
        step = _step(op, [torch.zeros(k, n, dtype=torch.float64), torch.full((k, n, dm), float("nan"))], (k, dm))
        assert bool(of(op).constants(op, step).value.isnan().all()) is varies


def test_single_key_is_flat_unless_a_sink_competes():
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    scores = g.contract(x, x, d, "scores", key_count=1)
    z = torch.zeros(1, 1, 1, requires_grad=True)
    for y, w in ((g.softmax(scores, "p"), None), (g.sink_softmax(scores, "q"), torch.tensor(0.))):
        op = y.producer
        dz, = torch.autograd.grad(of(op).run(op, [z], w, None).sum(), z)
        flat = not bool(dz.any())
        assert flat == (w is None)
        assert of(op).flat_at(op, [None], g)[0] == [flat]


def test_an_upstream_window_witnesses_a_key_but_an_empty_block_does_not():
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    scores = g.contract(x, x, d, "scores")
    window = g.keymask(scores, "near", "window", count=2)
    blocks = g.keymask(scores, "earlier", "blocks", block=g.dim("block", base_size=1))
    for masked in (window, blocks):
        op = g.softmax(masked, f"p_{masked.name}", mask="none").producer
        ctx = types.SimpleNamespace(size=lambda dim: dim.base_size, dtype=torch.float64)
        z = of(masked.producer).run(masked.producer, [torch.ones(1, 3, 3)], None, ctx)
        finite = bool(of(op).run(op, [z], None, ctx).isfinite().all())
        assert finite == (masked is window)
        assert of(op).divisor_nonzero(op, [False]) == finite


def test_window_guard_reads_the_term_mask_and_the_score_slot(monkeypatch):
    from tensor_engine.defn import term as t
    from tensor_engine.defn.run import interpret
    from tensor_engine.primitives import base

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    z = g.input("z", d, encoding="dense")
    op = g.pool(x, z, g.dim("block", base_size=2), "pool", bias=False).producer
    rule = of(op)
    assert rule.divisor_nonzero(op, [True, False])
    out = rule.defn(op).out
    weights, values = out.arg.args
    scores = weights.args[0].args[0].args[0]
    axis, = out.over
    # Only the operand supplying scores needs a visible slot, even when the roles swap.
    with monkeypatch.context() as patch:
        restriction = base.KeyRestriction(None, base.MASKED, "unknown coverage", empty=True)
        patch.setattr(base, "visible_keys", lambda tensor: restriction if tensor is z else None)
        assert not rule.divisor_nonzero(op, [False, False])
        swapped = t.Defn(t.red("sum", (axis,), t.co("mul", t.softmax(values, axis), scores)))
        patch.setattr(type(rule), "defn", lambda self, op: swapped)
        assert rule.divisor_nonzero(op, [False, False])
    # No slot precedes itself. The invalid row must not inherit the plain window's zero rule.
    hidden = t.co("where", t.pred(("<", axis, axis)), scores, t.Const((), -torch.inf))
    planted = t.Defn(t.red("sum", (axis,), t.co("mul", t.softmax(hidden, axis), values)))
    ctx = types.SimpleNamespace(size=lambda dim: dim.base_size, dtype=torch.float64)
    xs = [torch.zeros(1, 2, 2), torch.ones(1, 2, 2)]
    assert interpret(planted, op, xs, None, ctx).isnan().all()
    monkeypatch.setattr(type(rule), "defn", lambda self, op: planted)
    assert not rule.divisor_nonzero(op, [True, False])
    assert not rule.forward_zero(op, [True, False], None)


def test_only_trailing_features_can_witness_a_floor_row():
    from tensor_engine.graph import Count, Reduction

    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    for axis, extent in enumerate((Count(Mono.of(batch=1), "batch"), Count(Mono(), 1), d)):
        over = Reduction.of(g, (extent,), "stat", ((axis,), 3))
        op = g.norm(x, f"n{axis}", gain=False, over=over).producer
        assert of(op).floor_rows(op) == ((d,) if axis == 2 else None)


def test_missing_core_cannot_clear_a_fold_floor_or_certify_a_row(monkeypatch):
    from tensor_engine import core
    from tensor_engine.primitives.base import count_rate_stated
    from tensor_engine.assumptions import KEY_COUNT_SCORE_RATE

    g, _ = _residual(True)
    op = g.tensors["res"].producer
    x = op.inputs[0]
    scores = g.contract(x, x, x.dims, "scores", key_count=1)
    weights = g.softmax(scores, "weights").producer
    monkeypatch.setattr(core, "_LIB", None)
    assert of(op).floored(op) is True and of(op).eps_dominated(op, [True, False])
    assert not of(op).renormalises_output(op)
    assert not of(weights).divisor_nonzero(weights, [False])
    assert of(weights).flat_at(weights, [None], g) == ([False], False)
    assert KEY_COUNT_SCORE_RATE in count_rate_stated(weights)

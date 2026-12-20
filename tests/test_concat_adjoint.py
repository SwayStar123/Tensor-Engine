"""Contraction adjoints restrict to matching blocks, independently of the optimizer."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.models_coverage import paired_blocks as _two_blocks

import tensor_engine as te
from tensor_engine import core, measurable, primitives, rule_memo, solve
from tensor_engine.assumptions import (CONTRACTED_CONCAT_AXIS, EPS_DAMPED_ONSET, INPUT_PROPORTIONAL_UPDATE,
                                       REPRESENTATIVE_SELECTION, Assumptions)
from tensor_engine.calculus import ADAM_MINI
from tensor_engine.defn import term as t
from tensor_engine.errors import DerivationError
from tensor_engine.frontend import multiplier
from tensor_engine.defn.run import interpret
from tensor_engine.objectives import MSE
from tensor_engine.primitives.rope import rotary
from tensor_engine.onset import (_blocks, _live_gradients, _values, changed_alone, init_forward, init_reading,
                                 onset, orders)


class Pair(nn.Module):
    def __init__(self, n, joined, rotate, marker=False):
        super().__init__()
        self.h = n // 4
        self.joined = joined
        self.rotate = rotate
        self.marker = marker
        self.embed = nn.Embedding(64, n)
        self.q, self.qr, self.k, self.v = [nn.Linear(n, n, bias=False) for _ in range(4)]
        self.kr = nn.Linear(n, 4, bias=False)
        self.head = nn.Linear(n, 64, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        batch, seq, _ = x.shape

        def heads(y, rotate=False):
            y = y.view(batch, seq, self.h, 4)
            return (rotary(y) if rotate else y).transpose(1, 2)

        q, qr, k, v = heads(self.q(x)), heads(self.qr(x), self.rotate), heads(self.k(x)), heads(self.v(x))
        shared = self.kr(x)
        kr = (rotary(shared) if self.rotate else shared).unsqueeze(2).expand(batch, seq, self.h, 4).transpose(1, 2)
        if self.joined:
            query = torch.cat((q, qr), -1)
            if self.marker:
                query = multiplier(query, "gain")
            scores = query @ torch.cat((k, kr), -1).transpose(-1, -2)
        else:
            scores = q @ k.transpose(-1, -2) + qr @ kr.transpose(-1, -2)
        y = scores.softmax(-1) @ v
        return self.head(y.transpose(1, 2).reshape(batch, seq, -1))


@pytest.mark.parametrize("rotate", [False, True])
def test_a_shared_key_sets_its_matching_query_epsilon_in_both_spellings(rotate):
    opt = te.Assignment([(lambda p, g: p.name == "embed.weight", te.ADAM, None),
                         (lambda p, g: True, te.MUON, None)], "split")

    def rules(joined):
        trace = te.trace(lambda n: Pair(n, joined, rotate), lambda m: (torch.randint(0, 64, (2, 8)),),
                         (32, 64), {"idx": "BT"}, objective=te.CROSS_ENTROPY)
        d = te.derive_for(trace.graph, opt)
        assert not d.issues and d.settled
        return te.parameterize(d, opt)

    joint, split = rules(True), rules(False)
    assert joint["qr.weight"].eps == split["qr.weight"].eps == te.Mono.of(width=Fraction(-1, 2))
    assert joint["q.weight"].eps == te.Mono()
    for name in split:
        for field in ("init_std", "multiplier", "lr", "eps", "weight_decay"):
            assert getattr(joint[name], field) == getattr(split[name], field), (name, field)
    assert {CONTRACTED_CONCAT_AXIS, REPRESENTATIVE_SELECTION, INPUT_PROPORTIONAL_UPDATE}.isdisjoint(
        joint["qr.weight"].assumes)


def _mix(form="ein", power=-1, mismatch=False, grow=0):
    """Two labelled joins, weighted sums over their common axis, no attention or head dimension."""
    g = te.Graph()
    source = g.dim("source", base_size=3)
    left = t.feature(g.dim("target", base_size=2))
    right = left if form == "dot" else t.feature(g.dim("value", base_size=5))
    cuts = tuple(t.feature(g.dim(f"part{i}", base_size=k, width=grow if not i else 0))
                 for i, k in enumerate((3, 4)))
    joined = t.feature(g.dim("joint", base_size=7, width=grow))
    # Exercise distinct reader coordinate programs: grouped contraction, two free value
    # axes, and a vector of weights with no target axis (operands reversed).
    group = (t.feature(g.dim("bank", base_size=3)),) if form == "rectified" else ()
    extra = (t.feature(g.dim("channel", base_size=3)),) if form == "sum" else ()
    inputs = []

    def join(labels, axes, prefix):
        x = g.input(prefix + "x", source, encoding="dense")
        args = []
        for i, axis in enumerate(axes):
            dims = tuple(l.dim for l in (*group, axis, *labels))
            y = g.linear(x, dims, f"{prefix}{i}")
            if prefix == "V" and i == 1:
                y = g.scale(y, te.Mono.of(width=power), name="scaled")
            args.append(t.Input((t.B, t.P, *group, axis, *labels), len(inputs)))
            inputs.append(y)
        if prefix == "V":
            if form == "rectified":
                args[1] = t.co("relu", args[1])
            if form == "sum":
                args[1] = t.co("silu", args[1])
            if form == "reverse":
                args[0] = t.co("tanh", args[0])
        return t.move((t.B, t.P, *group, joined, *labels), t.Cat(joined, axes), *args)

    a = join((left,), cuts, "W")
    b = join(() if form == "reverse" else (right, *extra), cuts[::-1] if mismatch else cuts, "V")
    if form == "dot":
        out = t.ein((t.B, t.P, left), a, b)
    elif form == "sum":
        out = t.red("sum", (joined,), t.co("mul", a, b))
    elif form == "reverse":
        out = t.ein((t.B, t.P, left), b, a)
    else:
        out = t.ein((t.B, t.P, left, right), a, b)
    definition = t.Defn(out)
    g.loss(g.define(definition, inputs, "mix"), MSE)
    return g, definition


@pytest.mark.parametrize("form,power,opt", [
    ("rectified", -1, te.ADAM), ("sum", -2, ADAM_MINI), ("reverse", -1, te.ADAM), ("ein", 0, te.ADAM)])
def test_the_executed_block_sets_its_own_adjoint_scale(form, power, opt):
    g, definition = _mix(form, power)
    d = te.derive_for(g, opt)
    rules = te.parameterize(d, opt)
    ports = sorted((n for n in t.walk(definition.out) if isinstance(n, t.Input)), key=lambda n: n.index)
    xs = [torch.ones(1, 1, *(l.dim.extent for l in n.labels[2:]), dtype=torch.float64, requires_grad=True)
          for n in ports]
    xs[-1] = xs[-1] * 2.**power
    y = interpret(definition, None, xs, None, None)
    a, b = torch.autograd.grad(y.sum(), xs[:2])
    va = xs[2].tanh() if form == "reverse" else xs[2]
    vb = torch.nn.functional.silu(xs[3]) if form == "sum" else xs[3]
    for grad, value in ((a, va), (b, vb)):
        # Every free value coordinate is summed by the pullback.
        expected = value.reshape(*grad.shape[:-1], -1).sum(-1, keepdim=True)
        torch.testing.assert_close(grad, expected.expand_as(grad))
    assert d.grad["W1"] == te.Mono.of(width=power)
    # These are the exported estimates; the one-sided reader has no undamped-onset certificate.
    assert d.params["W1"].eps_gradient is None and EPS_DAMPED_ONSET in rules["W1"].assumes
    assert rules["W0"].eps == te.Mono()
    assert rules["W1"].eps == te.Mono.of(width=power)
    assert any(s.name == "contraction block moments" for s in rules["W1"].assumes)
    expected = "unequal" if power else "equal"
    assert any("W1 paired with" in row.reason and f"{te.Mono.of(width=power)} vs 1: {expected}" in row.reason
               for row in d.decided)


def test_a_small_block_can_be_above_the_whole_rms():
    g, _ = _mix(power=0, grow=1)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert rules["W0"].eps == d.forward["V0"] == te.Mono.of(width=-1)
    assert rules["W1"].eps == d.forward["scaled"] == te.Mono.of(width=Fraction(-1, 2))


def test_a_zero_peer_delays_only_its_matching_block():
    g, _ = _mix()
    with rule_memo.scope():
        start = onset(g, zero=("V1",))
        assert start.update == {"W0": 1, "W1": 2, "V0": 1, "V1": 1}
        # Replacing a seed by one directly on the join bypasses the zero block, even in this memo scope.
        g.loss(g.tensors["V0"], MSE)
        assert onset(g, zero=("V1",)).update["W1"] == 2
        g.loss_inputs[-1] = g.tensors["mix_0"]
        g.objectives[g.loss_inputs[-1]] = g.objectives.pop(g.tensors["V0"])
        assert onset(g, zero=("V1",)).update["W1"] == 1


@pytest.mark.parametrize("permanent", [False, True])
def test_a_zero_block_contributes_nothing_to_a_shared_input_before_it_grows(permanent):
    g = te.Graph()
    x = g.input("x", g.dim("in", base_size=3), encoding="dense")
    part, joint = g.dim("part", base_size=2), g.dim("joint", base_size=4)
    left, right = g.dim("left", base_size=5), g.dim("right", base_size=6)
    w = g.linear(x, (part, left), "W")
    a = g.concat([w, w], (joint, left), "A")
    small = te.Mono.of(width=-1)
    v = (g.input("V0", (part, right), encoding="dense") if permanent
         else g.linear(x, (part, right), "V0"))
    zero = g.zero(v, "V1") if permanent else g.linear(x, (part, right), "V1", zero_init=True)
    b = g.concat([g.scale(v, small, name="small"), zero], (joint, right), "B")
    g.loss(g.mix(a, b, joint, "response"), MSE)
    d = te.derive_for(g, te.ADAM)
    run = orders(d, te.ADAM)
    assert run.grad[0]["W"] == run.tensor_grad[0]["A"] == init_reading(d).grad["W"] == small
    if permanent:
        assert all(step["W"] == small for step in run.grad)
        assert te.parameterize(d, te.ADAM)["W"].eps == d.grad["W"] == d.grad["A"] == small
    else:
        assert run.grad[1]["W"] == te.Mono()
    assert any("W paired with small (init n^-1 vs n^-1: equal" in row.reason and
               "W paired with V1 (init zero" in row.reason for row in d.decided)


def test_a_retained_product_axis_requires_a_cotangent_law():
    from tensor_engine.defn import blocks
    g, definition = _mix("dot")
    # Same-label products lower to a pointwise kernel and a separate reduction.
    xs = [torch.ones(1, 1, n, 2, requires_grad=True) for n in (3, 4, 3, 4)]
    xs[-1] = xs[-1] * 0.5
    a, b = torch.autograd.grad(interpret(definition, None, xs, None, None).sum(), xs[:2])
    assert torch.all(a == 1) and torch.all(b == 0.5)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W1"]
    assert blocks.UNRESOLVED in rule.assumes


def test_same_total_but_different_cuts_do_not_pair():
    g, _ = _mix(mismatch=True)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W1"]
    assert any(s.name == "concat block gradients undetermined" for s in rule.assumes)
    assert CONTRACTED_CONCAT_AXIS in rule.assumes


def test_no_core_does_not_identify_differently_spelled_position_lengths(monkeypatch):
    from tensor_engine import index_maps
    g = te.Graph()
    p = g.dim("p", base_size=3)
    x, y = (g.input(k, p, encoding="dense") for k in ("x", "y"))
    x.layout = ("batch", 2, p)
    y.layout = ("batch", ("add", 1, 1), p)
    monkeypatch.setattr(core, "_LIB", None)
    extents = index_maps.extents(g)
    assert extents[y].axis == ("add", 1, 1)
    assert index_maps.broadcast_extent([extents[x], extents[y]]).axis is None


def test_without_core_unequal_blocks_are_not_certified(monkeypatch):
    from tensor_engine.defn import blocks
    g, _ = _mix()
    assert blocks.peers(g)
    monkeypatch.setattr(core, "_LIB", None)
    assert not blocks.peers(g)
    join = g.tensors["mix_0"].producer
    with rule_memo.scope(fresh=True):
        assert {REPRESENTATIVE_SELECTION, INPUT_PROPORTIONAL_UPDATE, blocks.UNRESOLVED} <= set(
            measurable.stated(join, measurable.analyse(g)))
        assert CONTRACTED_CONCAT_AXIS in primitives.of(join).upstream_stated(join, SimpleNamespace(graph=g), te.ADAM)
        zero = {p: p == "V1" for p in g.params}
        assert "W1" in _live_gradients(g, _values(g, zero), zero)[0]
        ctx = solve._EvalContext(g, Assumptions(gradient_scale="init"), {})
        scales = {p: solve.ParamScales(te.Mono(), te.Mono(), te.Mono()) for p in g.params}
        fwd = dict.fromkeys(g.tensors.values(), te.Mono())
        fwd[g.tensors["scaled"]] = te.Mono.of(width=-1)
        grad, _, _ = solve._backward_sweep(g, fwd, scales, ctx, {}, {}, {}, frozenset())
        assert grad[g.tensors["W1"]] == te.Mono()
    with rule_memo.scope(fresh=True), pytest.warns(te.CoreUnavailableWarning), pytest.raises(
            DerivationError, match=core.UNAVAILABLE.name):
        te.derive_for(g, te.ADAM)


def test_evaluate_reuses_the_plan_through_premise_export(monkeypatch):
    from tensor_engine.defn import blocks
    from collections import Counter
    g, _ = _mix()
    # Another independent pair of joins in the same graph.
    x = g.input("second", g.dim("in", base_size=3), encoding="dense")
    part, joint = g.dim("part", base_size=2), g.dim("j", base_size=4)

    def join(name, width):
        d = g.dim(name, base_size=width)
        return g.concat([g.linear(x, (part, d), f"{name}{i}") for i in range(2)], (joint, d), name)

    for i in range(3):
        g.loss(g.mix(join(f"a{i}", 3), join(f"b{i}", 4), joint, f"response{i}"), MSE)
    # The number of loss-list traversals must not grow with the number of premise reads.
    scans = []
    original = type(g.loss_inputs).__iter__

    def scan(values):
        if values is g.loss_inputs:
            scans.append(values)
        return original(values)
    from tensor_engine.defn.memo import data_pass
    # Match the shipped immutable premise traversal; standalone queries rebind the factory.
    with rule_memo.scope(fresh=True), data_pass(), monkeypatch.context() as patch:
        patch.setattr(type(g.loss_inputs), "__iter__", scan)
        for op in g.ops:
            if op in blocks.peers(g):
                assert blocks.MOMENTS in blocks.stated(g, op, primitives.of(op).stated(op))
        assert scans == [g.loss_inputs]

    d = te.derive_for(g, te.ADAM)
    visits = Counter()
    read = blocks._join

    def counted(op):
        visits[op] += 1
        return read(op)
    monkeypatch.setattr(blocks, "_join", counted)
    checked = solve.evaluate(g, d.scales, d.assumptions)
    assert checked.grad == d.grad and blocks.MOMENTS in checked.stated
    assert visits == Counter(g.ops)
    from tensor_engine import certificate
    visits.clear()
    certificate._premise_lines(d)
    # Certificate export validates both the original and the solved graph, once per actual op.
    assert visits == Counter([*g.ops, *d.graph.ops])
    visits.clear()
    solve.forward_premises(d, "mix")
    assert visits == Counter(d.graph.ops)


def test_complementary_zeros_delay_the_head_or_leave_an_exact_saddle(monkeypatch):
    g = te.Graph()
    x = g.input("x", g.dim("in", base_size=3), encoding="dense")
    part, joint = g.dim("p", base_size=2), g.dim("j", base_size=4)

    def join(name, n, zero):
        d = g.dim(name, base_size=n)
        return g.concat([g.linear(x, (part, d), f"{name}{i}", zero_init=i == zero)
                         for i in range(2)], (joint, d), name)

    y = g.mix(join("W", 5, 0), join("V", 6, 1), joint, "response")
    g.loss(g.linear(y, g.dim("out", base_size=3), "head"), MSE)
    start = onset(g)
    assert start.nonzero["response"] == 1
    assert start.update == {"W0": 1, "W1": 2, "V0": 2, "V1": 1, "head": 2}
    stuck = onset(g, zero=("head",), strict=False)
    assert stuck.nonzero["response"] is None and set(stuck.never) == set(g.params)
    assert "response" not in changed_alone(g, "W1")
    d = te.derive_for(g, te.ADAM)
    reading = init_reading(d)
    assert init_forward(d)["response"] is reading.forward["response"] is None
    assert reading.params["head"].grad is orders(d, te.ADAM).grad[0]["head"] is None
    for name in ("W", "V"):
        g.loss(g.tensors[name], MSE)
    assert onset(g).update["head"] == 2
    zero = {name: p.zero_init for name, p in g.params.items()}
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True):
        assert _values(g, zero)["response"] is None
        assert "response" in changed_alone(g, "W1")
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            _blocks(g, zero)
        fallback = init_reading(d)
        # Without a disjoint-support proof the original whole-operand bound remains live.
        assert fallback.forward["response"] == fallback.params["head"].grad == te.Mono()


def test_a_reordered_cat_uses_its_own_cuts_not_the_output_slot():
    from tensor_engine.defn import blocks
    g = te.Graph()
    joined, left, right, u, v = [t.feature(g.dim(name, base_size=n)) for name, n in
                                 (("j", 6), ("a", 3), ("b", 3), ("u", 2), ("v", 4))]

    def side(name, label, parts):
        xs = [g.input(f"{name}{i}", (label.dim, p.dim), encoding="dense") for i, p in enumerate(parts)]
        for x in xs:
            x.layout = ("batch", 1, *x.dims)
        args = [t.Input((t.B, t.P, label, p), i) for i, p in enumerate(parts)]
        out = g.input(name, (joined.dim, label.dim), encoding="dense")
        return SimpleNamespace(inputs=xs, output=out), t.move((t.B, t.P, joined, label), t.Cat(joined, parts), *args)

    joins = [side("A", left, (u, v)), side("B", right, (v, u))]
    reader = SimpleNamespace(inputs=[op.output for op, _ in joins])
    a, b = [t.Input((t.B, t.P, joined, label), i) for i, label in enumerate((left, right))]
    product = t.ein((t.B, t.P, left, right), a, b)
    d = t.Defn(product)
    assert blocks._pair(reader, d, 0, joins) != "true"
    xs = [torch.ones(1, 1, 3, n, requires_grad=True) for n in (2, 4, 4, 2)]
    xs[-1] = torch.zeros_like(xs[-1])
    terms = [interpret(t.Defn(out), None, values, None, None)
             for (_, out), values in zip(joins, (xs[:2], xs[2:]))]
    grad, = torch.autograd.grad(interpret(d, None, terms, None, None).sum(), xs[1])
    assert grad[0, 0, 0].tolist() == [3., 3., 0., 0.]  # straddles the supposedly zero block
    joins[1] = side("C", right, (u, v))
    reader.inputs[1] = joins[1][0].output
    # A shared intermediate with the multiplier on the left still restricts exactly.
    out = t.co("mul", t.Fac(), t.co("add", product, product))
    assert blocks._pair(reader, t.Defn(out), 0, joins) == "true"
    ctx = SimpleNamespace(factor=lambda _: 3., dtype=torch.float32)
    inputs = [torch.ones(1, 1, 3, n, requires_grad=True) for n in (2, 4, 2, 4)]
    inputs[-1] = torch.zeros_like(inputs[-1])
    terms = [interpret(t.Defn(node), None, args, None, ctx)
             for (_, node), args in zip(joins, (inputs[:2], inputs[2:]))]
    grads = torch.autograd.grad(interpret(t.Defn(out), reader, terms, None, ctx).sum(), inputs[:2])
    assert torch.all(grads[0] == 18) and torch.all(grads[1] == 0)
    # A broadcast multiplies the first Cat pullback even when all feature cuts align.
    joins[0][0].inputs[1].layout = ("batch", 4, left.dim, v.dim)
    assert blocks._pair(reader, d, 0, joins) != "true"
    xs = [torch.ones(1, n, 3, k, requires_grad=True) for n, k in ((1, 2), (4, 4), (4, 2), (4, 4))]
    terms = [interpret(t.Defn(node), None, args, None, ctx)
             for (_, node), args in zip(joins, (xs[:2], xs[2:]))]
    grads = torch.autograd.grad(interpret(d, reader, terms, None, ctx).sum(), xs[:2])
    assert torch.all(grads[0] == 12) and torch.all(grads[1] == 3)


def test_disjoint_support_also_stays_zero_when_other_losses_move_both_operands():
    g = te.Graph()
    p, j = g.dim("p", base_size=2), g.dim("j", base_size=4)
    left, right = g.dim("left", base_size=3), g.dim("right", base_size=5)
    x = g.input("x", g.dim("in", base_size=2), encoding="dense")
    a, b = [g.linear(x, (p, d), n) for d, n in [(left, "a"), (right, "b")]]
    y = g.mix(g.concat([a, g.zero(a)], (j, left), "A"), g.concat([g.zero(b), b], (j, right), "B"), j, "y")
    for t0 in (y, a, b):
        g.loss(t0, MSE)
    start = onset(g)
    assert start.nonzero["y"] is start.change["y"] is None
    assert "y" not in changed_alone(g, "a")
    assert orders(te.derive_for(g, te.ADAM), te.ADAM).delta[0]["y"] is None


@pytest.mark.parametrize("transport", ["identity", "balanced", "unknown"])
def test_a_uniform_gain_transports_the_partition_and_an_unknown_map_keeps_the_warning(transport):
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, l, r = [g.dim(name, base_size=n) for name, n in zip(("p", "j", "l", "r"), (2, 4, 3, 5))]
    x = g.input("x", g.dim("x", base_size=3), encoding="dense")
    a = g.concat([g.linear(x, (p, l), "a"), g.linear(x, (p, l), "b")], (j, l), "A")
    small = te.Mono.of(width=-1)
    b = g.concat([g.linear(x, (p, r), "c"), g.scale(g.linear(x, (p, r), "d"), small)], (j, r), "B")
    if transport == "identity":
        b = g.scale(b, te.Mono())
    elif transport == "balanced":
        a = g.scale(g.scale(a, small), -small)
    else:
        b = g.act(b, "sigmoid")
    g.loss(g.mix(a, b, j, "response"), MSE)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["b"]
    if transport == "unknown":
        assert blocks.UNRESOLVED in rule.assumes
    else:
        # A growing factor can overflow even in an algebraically balanced product.
        # It transports the symbolic scale, not an unconditional exact delay.
        assert onset(g, zero=("d",)).update["b"] == (1 if transport == "balanced" else 2)
        assert (blocks.DOMAIN in rule.assumes) == (transport == "balanced")
        assert rule.eps == small and blocks.MOMENTS in rule.assumes


@pytest.mark.parametrize("resize", [False, True])
def test_a_position_resize_broadcasts_the_cat_pullback(monkeypatch, resize):
    from tensor_engine.defn import blocks
    g = te.Graph(seq=te.Mono.of(seq=1))
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.linear(g.input("src", p, encoding="dense"), p, "W")
    u = g.reshape(x, (p,), "u")
    v = g.input("v", (p, r), encoding="dense")
    g.counts.position_extents["src", 1] = (4, g.counts.seq)
    for tensor in g.tensors.values():
        tensor.layout = ("batch", ("input", "src", 1), *tensor.dims)
    a = g.concat([u, x], (j,), "A")
    b = g.concat([v, v], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    prim = primitives.of(u.producer)
    labels = prim.defn(u.producer).out.labels
    pos = labels[1]

    def move(op):
        out = t.move(labels, t.Mod(pos, pos, extent=1 if resize else pos), t.Input(labels, 0))
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", move)
    for n in (4, 8):
        vals = {"W": torch.ones(1, n, 2, requires_grad=True), "v": torch.ones(1, n, 2, 3)}
        _, grad = _executed_reader(g, vals)
        assert tuple(grad[0, :, 0]) == ((3 * (n + 1),) + (3,) * (n - 1) if resize else (6,) * n)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert (a.producer in blocks.peers(g)) != resize
    if resize:
        assert blocks.UNRESOLVED in rule.assumes and REPRESENTATIVE_SELECTION in rule.assumes
    else:
        assert blocks.MOMENTS in rule.assumes and rule.eps is not None


@pytest.mark.parametrize("resize", [False, True])
def test_a_batch_radix_cannot_broadcast_a_direct_slice(monkeypatch, resize):
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    src = g.input("src", p, encoding="dense")
    src.layout = ("batch", 1 if resize else 4, p)
    w = g.linear(src, p, "W")
    u = g.reshape(w, (p,), "u")
    h = g.input("h", p, encoding="dense")
    v = g.input("v", (p, r), encoding="dense")
    for tensor in (u, h, v):
        tensor.layout = ("batch", 4, *tensor.dims)
    a = g.concat([u, h], (j,), "A")
    b = g.concat([v, v], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    prim = primitives.of(u.producer)
    labels = prim.defn(u.producer).out.labels

    def move(op):
        ix = t.Radix(labels[:2], labels[:2], (1 if resize else labels[0], 4))
        out = t.move(labels, ix, t.Input(labels, 0))
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", move)
    vals = {"W": torch.ones(4, src.layout[1], 2, requires_grad=True),
            "h": torch.ones(4, 4, 2), "v": torch.ones(4, 4, 2, 3)}
    _, grad = _executed_reader(g, vals)
    assert (grad == (12 if resize else 3)).all()
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert bool(blocks.guarded(g)) != resize
    assert (blocks.UNRESOLVED in rule.assumes) == (REPRESENTATIVE_SELECTION in rule.assumes) == resize
    assert (blocks.MOMENTS in rule.assumes) != resize and rule.eps is not None


@pytest.mark.parametrize("positions", [1, 2, 3])
def test_shared_row_labels_must_broadcast_before_an_exact_cut(positions):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    x.layout = ("batch", 2, p)
    w = g.linear(x, p, "W")
    a = g.concat([g.zero(w), w], (j,), "A")
    v = g.input("v", (p, r), encoding="dense")
    v.layout = ("batch", positions, p, r)
    b = g.concat([v, g.zero(v)], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    allowed = positions != 3
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rules["W"].lr is None) == allowed
    model = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {}))

    def apply():
        return model(None, inputs={"x": torch.ones(1, 2, 2), "v": torch.ones(1, positions, 2, 3)})[0][0]

    if allowed:
        out = apply()
        assert not out.count_nonzero() and not torch.autograd.grad(out.sum(), model.params["W__0"])[0].count_nonzero()
    else:
        assert blocks.UNRESOLVED in rules["W"].assumes
        with pytest.raises(RuntimeError, match="size"):
            apply()


def test_a_permuted_position_is_not_the_declared_feature_cut():
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, l, r = [g.dim(name, base_size=n) for name, n in zip("pjlr", (2, 2, 3, 5))]
    x = g.input("x", (p, l), encoding="dense")
    y = g.input("y", (p, r), encoding="dense")
    first = g.slice(x, (p, l), "first", position_index=(1, slice(0, 1)))

    def join(tensor, d, name):
        view = g.reshape(tensor, (p, d), name + "swap", order=(0, 2, 1, 3))
        return g.concat([view], (j, d), name)
    a, b = join(first, l, "A"), join(y, r, "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    assert not blocks.peers(g)
    assert blocks.UNRESOLVED in measurable.stated(a.producer, measurable.analyse(g))
    ctx = SimpleNamespace(size=lambda d: d.extent, factor=lambda op: 1.)
    for masked, expected in ((False, 20), (True, 5)):
        xs = {"x": torch.ones(1, 4, 2, 3, requires_grad=True), "y": torch.ones(1, 4, 2, 5)}
        if masked:
            xs["y"][:, 1:] = 0
        for op in g.ops:
            execute = primitives.of(op).defn(op).executes_as
            xs[op.output.name] = execute([xs[tensor.name] for tensor in op.inputs], None, ctx)
        grad, = torch.autograd.grad(xs["read"].sum(), xs["x"])
        assert torch.all(grad[:, :1] == expected) and not grad[:, 1:].count_nonzero()


@pytest.mark.parametrize("path", ["add", "product", "shared"])
def test_a_dead_reader_does_not_swamp_a_live_path(path):
    g = te.Graph()
    p, j, l, r, h = [g.dim(name, base_size=n) for name, n in zip("pjlrh", (2, 4, 5, 6, 3))]
    x = g.input("x", g.dim("in", base_size=3), encoding="dense")
    if path == "shared":
        x.layout = ("batch", 1, *x.dims)

    def join(name, d, off):
        return g.concat([g.linear(x, (p, d), name + str(i), zero_init=i == off)
                         for i in range(2)], (j, d), name)
    y = g.mix(join("A", l, 0), join("B", r, 1), j, "y")
    small = te.Mono.of(width=-1)
    if path == "product":
        w = g.linear(x, (l, r), "W")
        g.loss(g.mul(w, y, "product"), MSE)
        g.loss(g.scale(w, small), MSE)
    elif path == "add":
        v = g.input("v", (l, r), encoding="dense")
        g.loss(g.linear(g.add(y, g.scale(v, small), "u"), h, "W"), MSE)
    else:
        k = g.dim("joined", base_size=10)
        w = g.linear(x, (l, h), "W")
        a = g.concat([w, w], (k, h), "left")
        y.layout = ("batch", 1, *y.dims)
        b = g.concat([g.scale(g.linear(x, (l, r), "v"), small), y], (k, r), "u")
        g.loss(g.mix(a, b, k, "final"), MSE)
    d = te.derive_for(g, te.ADAM)
    reading = init_reading(d)
    if path != "product":
        assert init_forward(d)["u"] == reading.forward["u"] == small
    assert reading.params["W"].grad == orders(d, te.ADAM).grad[0]["W"] == small
    rule = te.parameterize(d, te.ADAM)["W"]
    if path == "shared":
        assert EPS_DAMPED_ONSET in rule.assumes  # the shared mix has only an upper reading
    else:
        assert rule.eps == small


@pytest.mark.parametrize("wrong", [False, True])
def test_forward_masks_require_the_actual_reader_occurrence(monkeypatch, wrong):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g, y = _two_blocks()
    b = g.tensors["B"]
    gain = g.scale(b, te.Mono(), "gain")
    g.ops[-1], g.ops[-2] = g.ops[-2], g.ops[-1]
    y.producer.inputs = (g.tensors["A"], gain)
    g.loss(y, MSE)
    lineage = blocks._lineage

    def plant(graph, roots, transports, candidates):
        altered = [(op, d, [parts[0], parts[0]]) for op, d, parts in candidates]
        return lineage(graph, roots, transports, altered)

    if wrong:
        monkeypatch.setattr(blocks, "_lineage", plant)
    assert ("y" in blocks.permanent(g)) == ("W" in gradient_free(g)) == (not wrong)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert (rule.lr is None) == (not wrong)
    assert (blocks.UNRESOLVED in rule.assumes) == wrong


def test_a_movement_wrapped_reader_retains_the_unresolved_qualification(monkeypatch):
    from tensor_engine.defn import blocks
    g, _ = _mix()
    op = g.loss_inputs[0].producer
    prim = primitives.of(op)
    original = prim.defn(op)
    out = original.out
    axis = out.labels[-1]
    wrapped = t.move(out.labels, t.Radix((axis,), (axis,), (axis,)), out)
    d = t.Defn(wrapped)
    xs = [torch.randn(1, 2, 7, n, requires_grad=True) for n in (2, 5)]
    ctx = SimpleNamespace(factor=lambda _: 1., dtype=torch.float32)
    torch.testing.assert_close(interpret(d, op, xs, None, ctx), interpret(original, op, xs, None, ctx))
    monkeypatch.setattr(prim, "defn", lambda _: d)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W1"]
    assert blocks.UNRESOLVED in rule.assumes and REPRESENTATIVE_SELECTION in rule.assumes


def test_a_shared_partition_is_bound_and_swept_once():
    from tensor_engine.defn import blocks
    from unittest.mock import patch
    g = te.Graph()
    n = 8
    p, j, l, r = [g.dim(name, base_size=k) for name, k in zip("pjlr", (2, 2*n, 3, 5))]
    a = g.concat([g.input("a", (p, l), encoding="dense")] * n, (j, l), "A")
    b = g.concat([g.input("b", (p, r), encoding="dense")] * n, (j, r), "B")
    for i in range(n):
        g.loss(g.mix(a, b, j, f"out{i}"), MSE)
        if i < n - 1:
            a = g.scale(a, te.Mono(), name=f"view{i}")
    # Each reader has a different program; neither descriptions nor support depend on the scalar literals.
    prim = primitives.of(g.loss_inputs[0].producer)
    variants = {}
    for i, y in enumerate(g.loss_inputs):
        original = prim.defn(y.producer)
        value = t.co("mul", t.co("mul", original.out, t.Const((), 2.**i)), t.Const((), 2.**-i))
        variants[y.producer] = t.Defn(value, original.executes_as)
    blocks._reply.cache_clear()
    # Both sweeps belong to the same immutable reading, not to independent API calls.
    from tensor_engine.defn.memo import reading
    with reading(), patch.object(prim, "defn", variants.__getitem__), patch.object(
            core, "ask", wraps=core.ask) as ask:
        plans = blocks.readers(g)
        motion = blocks.readers(g)
    requests = [c.args[0] for c in ask.call_args_list]
    assert sum(r.startswith("blocks.join ") for r in requests) == 2
    assert len({r for r in requests if r.startswith("blocks.effects ")}) == n
    assert not blocks.peers(g)  # auxiliary readers through the gain chain
    seen = []

    def zero(x):
        seen.append(x.name)
        return False

    for op in g.ops:
        if op in plans:
            assert not blocks.disjoint(plans[op], zero)
    assert seen == ["a"] * n + ["b"] * n  # one complete support row per join, reusable across pairings
    before = dict.fromkeys(g.tensors, False)
    after = before.copy()
    changed = dict.fromkeys(g.tensors, True)
    with patch.object(core, "ask", wraps=core.ask) as ask:
        for op in g.ops:
            if op in motion:
                assert not blocks.still(motion[op], changed, before, after)
    assert sum(c.args[0].startswith("blocks.still ") for c in ask.call_args_list) == 1


def test_permanent_zero_peer_is_unused_not_an_initialization_saddle():
    from tensor_engine.onset import gradient_cuts, gradient_free, gradient_reach
    g = te.Graph()
    p, j, l, r = [g.dim(name, base_size=k) for name, k in zip("pjlr", (2, 4, 5, 6))]
    x = g.input("x", g.dim("in", base_size=3), encoding="dense")
    a = g.concat([g.linear(x, (p, l), "a"), g.linear(x, (p, l), "b")], (j, l), "A")
    c = g.linear(x, (p, r), "c")
    b = g.concat([c, g.zero(c)], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    start = onset(g)
    assert start.unused == ["b"] and start.never == []
    assert gradient_free(g) == {"b"} and gradient_cuts(g)[1]["A"] == {1}
    rules = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)
    assert rules["b"].lr is rules["b"].eps is None
    assert rules["a"].lr == rules["c"].lr == te.Mono()
    with rule_memo.scope():
        assert gradient_free(g) == {"b"} and gradient_reach(g)[1] == {"a", "c"}
        g.loss(a, MSE)
        assert not gradient_free(g) and gradient_reach(g)[1] == {"a", "b", "c"}
        assert not gradient_cuts(g)[1]["A"]
        assert te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["b"].lr is not None


def _average(g, x, keep):
    # The table witnesses a nonempty four-position mean; "infer" alone gives the divisor guard no lower bound.
    if keep == "table":
        return g.position_reduce(x, "avg", keepdim=True, operation="table", table=((.25,) * 4,))
    return g.position_reduce(x, "avg", keepdim=keep)


@pytest.mark.parametrize("keep", [False, True, "table"])
def test_a_removed_position_cannot_shift_the_readers_contracted_axis(keep):
    from tensor_engine.defn import blocks
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, r = [g.dim(name, base_size=k) for name, k in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    v = g.input("v", (p, r), encoding="dense")
    u = _average(g, x, keep)
    a = g.concat([u, g.zero(u)], (j,), "A")
    b = g.concat([g.zero(v), v], (j, r), "B")
    y = g.mix(a, b, j, "y")
    g.loss(y, MSE)
    model = GraphModel(g, None, {}, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {}))
    data = torch.ones(1, 4, 2, requires_grad=True)
    value = model(None, inputs={"x": data, "v": torch.ones(1, 4, 2, 3)})[0][0]
    grad, = torch.autograd.grad(value.sum(), data)
    # Without the position slot the kernel sums positions instead of features, leaving the last two rows live.
    target = torch.zeros_like(value)
    if not keep:
        target[:, 2:] = 2
    assert torch.equal(value, target) and torch.all(grad == (0 if keep else 1.5))
    assert (onset(g).nonzero["y"] is None) == (keep == "table")
    assert (a.producer in blocks.peers(g)) == bool(keep)
    if keep == "table":
        # A non-singleton outside the four-column table's input domain.
        with pytest.raises(DerivationError, match="avg: executed input shape"):
            model(None, inputs={"x": torch.ones(1, 3, 2), "v": torch.ones(1, 4, 2, 3)})
    if keep is True:
        assert blocks.DOMAIN in measurable.stated(a.producer, measurable.analyse(g))
    if not keep:
        assert blocks.UNRESOLVED in measurable.stated(a.producer, measurable.analyse(g))


@pytest.mark.parametrize("form", ["reversed", "shared", "split_gain", "reduction"])
def test_distinct_labelled_reader_programs_reach_the_export(monkeypatch, form):
    from tensor_engine.defn import blocks
    # The public lowering canonicalizes einsums. Substitute equivalent kernels at its
    # Defn boundary so the adjoint checker actually sees different instructions.
    g, _ = _mix()
    op = g.loss_inputs[0].producer
    prim = primitives.of(op)
    original = prim.defn(op)
    definition = _variant(original, form)
    ctx = SimpleNamespace(factor=lambda _: 2., dtype=torch.float64)
    xs = [torch.randn(1, 2, 7, n, requires_grad=True, dtype=ctx.dtype) for n in (2, 5)]
    actual = interpret(definition, op, xs, None, ctx)
    expected = original.executes_as(xs, None, ctx)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), xs), torch.autograd.grad(expected.sum(), xs))
    monkeypatch.setattr(prim, "defn", lambda _: definition)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W1"]
    if form == "reduction":
        assert blocks.UNRESOLVED in rule.assumes  # no certified transpose of this explicit reduction
    else:
        assert rule.eps == te.Mono.of(width=-1) and blocks.MOMENTS in rule.assumes


def _variant(original, form):
    product, gain = original.out.args
    a, b = product.args
    if form == "shared":
        value = t.co("mul", t.co("add", product, product), t.co("mul", gain, t.Const((), 0.5)))
    elif form == "split_gain":
        value = t.co("mul", t.co("mul", product, t.Const((), 2.)), t.co("mul", gain, t.Const((), 0.5)))
    elif form == "reversed":
        value = t.co("mul", gain, t.ein(product.labels, b, a))
    else:
        value = t.co("mul", t.red("sum", (a.labels[2],), t.co("mul", a, b)), gain)
    return t.Defn(value)


def test_a_position_run_cannot_move_a_joined_slot():
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j = (t.feature(g.dim(n, base_size=k)) for n, k in [("p", 2), ("j", 4)])
    pre, post = (t.Label(n, t.POSITION, width=1) for n in ("pre", "post"))
    wide = t.Label("wide", t.POSITION, width=2)

    def side(name):
        xs = [g.input(f"{name}{i}", p.dim, encoding="dense") for i in range(2)]
        for x in xs:
            x.layout = ("batch", 1, p.dim, 4)
        y = g.input(name, j.dim, encoding="dense")
        y.layout = ("batch", 1, j.dim, 4)
        args = [t.Input((t.B, pre, p, post), i) for i in range(2)]
        return SimpleNamespace(inputs=xs, output=y), t.move((t.B, pre, j, post), t.Cat(j, (p, p)), *args)

    joins = [side("a"), side("b")]
    reader = SimpleNamespace(inputs=[op.output for op, _ in joins])
    a, b = t.Input((t.B, pre, j, post), 0), t.Input((t.B, wide, j, t.P), 1)
    definition = t.Defn(t.ein((t.B, pre, post, wide, t.P), a, b))
    assert blocks._pair(reader, definition, 0, joins) != "true"
    xs = [torch.full((1, 1, 2, 4), v, requires_grad=True) for v in (0., 1., 1., 0.)]
    values = [interpret(t.Defn(out), None, inputs, None, None)
              for (_, out), inputs in zip(joins, (xs[:2], xs[2:]))]
    y = interpret(definition, reader, values, None, None)
    assert y.sum() == 16 and torch.all(torch.autograd.grad(y.sum(), xs[1])[0] == 2)


@pytest.mark.parametrize("fault", ["transpose", "zero divisor"])
def test_a_direction_alone_cannot_transport_a_gradient_cut(monkeypatch, fault):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, l = [g.dim(n, base_size=k) for n, k in zip("pjl", (2, 4, 5))]
    x = g.input("x", l, encoding="dense")
    a = g.concat([g.linear(x, (p, l), n) for n in ("a", "b")], (j, l), "A")
    c = g.linear(x, (p, j), "c")
    b = g.concat([c, g.zero(c)], (j, j), "B")
    if fault == "transpose":
        u = g.reshape(b, (j, j), "u", order=(0, 1, 3, 2))
    else:
        u = g.scale(b, te.Mono(), "u")
        u.producer.attrs.update(table_value=0., table_divide=True)
    y = g.mix(a, u, j, "read")
    g.loss(y, MSE)
    prim = primitives.of(u.producer)
    original = prim.defn(u.producer)
    if fault == "transpose":
        m, n = t.features((j, j))
        value = t.co("mul", t.Const((t.B, t.P, n, m), 1.), t.Input((t.B, t.P, m, n), 0))
        monkeypatch.setattr(prim, "defn", lambda _: t.Defn(value, original.executes_as))
    data = torch.ones(1, 1, 4, 5, requires_grad=True)
    peer = torch.cat((torch.ones(1, 1, 2, 4), torch.zeros(1, 1, 2, 4)), 2)
    ctx = SimpleNamespace(dtype=torch.float32, size=lambda d: d.extent, factor=lambda _: 1.)
    transformed = interpret(prim.defn(u.producer), u.producer, [peer], None, ctx)
    torch.testing.assert_close(transformed, original.executes_as([peer], None, ctx), equal_nan=True)
    result = primitives.of(y.producer).defn(y.producer).executes_as([data, transformed], None, ctx)
    grad = torch.autograd.grad(result.sum(), data)[0][:, :, 2:]
    assert torch.isnan(grad).all() if fault == "zero divisor" else (grad == 2).all()
    assert not blocks.peers(g) and "b" not in gradient_free(g)
    assert blocks.UNRESOLVED in measurable.stated(a.producer, measurable.analyse(g))


def test_a_native_zero_cut_cannot_survive_core_removal_in_the_same_scope(monkeypatch):
    # Exercise a cut actually supplied by disjoint blocks, not an unrelated sibling zero.
    g, y = _two_blocks()
    w = g.linear(g.tensors["x"], y.dims, "w")
    g.loss(g.mul(w, y, "dead"), MSE)
    ctx = solve._EvalContext(g, Assumptions(gradient_scale="init"), {})
    scales = {p: solve.ParamScales(te.Mono(), te.Mono(), te.Mono()) for p in g.params}

    def gradient():
        return solve._backward_sweep(g, dict.fromkeys(g.tensors.values(), te.Mono()), scales, ctx,
                                     {}, {}, {}, frozenset())[0][w]
    with rule_memo.scope():
        assert gradient() is None
        monkeypatch.setattr(core, "_LIB", None)
        assert gradient() == te.Mono()
        with rule_memo.scope(fresh=True):
            assert gradient() == te.Mono()


def test_a_separate_paired_reader_does_not_change_other_components():
    from tensor_engine.defn import blocks

    def standalone(g):
        x = g.input("other", g.dim("features", base_size=3), encoding="dense")
        w = g.linear(x, g.dim("outputs", base_size=4), "head")
        g.loss(g.scale(w, te.Mono.of(width=-1)), MSE)
        g.loss(g.mul(w, g.zero(w), "silent"), MSE)
        d = te.derive_for(g, te.ADAM)
        rule = te.parameterize(d, te.ADAM)["head"]
        assert {blocks.UNRESOLVED, blocks.MOMENTS}.isdisjoint(rule.assumes)
        return d.grad["head"], init_reading(d).params["head"].grad, rule.lr, rule.eps

    assert standalone(_mix()[0]) == standalone(te.Graph())


def _executed_mix(g, r):
    return _executed_reader(g, {"W": torch.ones(1, 4, 2, requires_grad=True), "v": torch.ones(1, 4, 2, r.extent)})


def _executed_reader(g, vals, loss=torch.sum):
    ctx = SimpleNamespace(ratios={}, runtime_size=lambda *args: 1, size=lambda d: d.extent,
                          factor=lambda _: 1., dtype=vals["W"].dtype)
    for op in g.ops[1:]:
        execute = primitives.of(op).defn(op).executes_as
        vals[op.output.name] = execute([vals[tensor.name] for tensor in op.inputs], None, ctx)
    grad, = torch.autograd.grad(loss(vals["y"]), vals["W"])
    return vals["y"], grad


@pytest.mark.parametrize("keep", [False, True, "table"])
def test_the_value_operand_cannot_lose_a_position_and_pair_its_feature_instead(keep):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, r = [g.dim(name, base_size=k) for name, k in zip("pjr", (2, 4, 4))]
    x = g.linear(g.input("src", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    u = _average(g, v, keep)
    a = g.concat([x, g.zero(x)], (j,), "A")
    b = g.concat([g.zero(u), u], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    output, grad = _executed_mix(g, r)
    expected = torch.zeros_like(grad)
    if not keep:
        assert output.tolist() == [[0., 0., 2., 2.]]
        expected[:, 2:] = 1
    assert torch.equal(grad, expected)
    assert (onset(g).nonzero["y"] is None) == ("W" in gradient_free(g)) == (keep == "table")
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert (rule.lr is None) == (keep == "table")
    if keep is True:
        assert blocks.DOMAIN in rule.assumes
    if not keep:
        assert blocks.UNRESOLVED in rule.assumes


@pytest.mark.parametrize("phase", ["init", "training"])
def test_rereading_keeps_the_qualified_gradient(phase):
    from tensor_engine.defn import blocks
    g, _ = _mix()
    d = init_reading(te.derive_for(g, te.ADAM, Assumptions(gradient_scale=phase)))
    assert d.grad["W1"] == te.Mono.of(width=-1)
    assert {blocks.MOMENTS, EPS_DAMPED_ONSET} <= set(d.param_stated["W1"]) & set(d.stated)
    assert {"concat block restriction", "concat block scales"} <= {r.name for r in d.decided}


def test_no_native_reading_survives_core_removal(monkeypatch):
    from tensor_engine.defn import blocks
    from tensor_engine.readings import step_one_orders
    g, _ = _mix()
    d = te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init"))
    with rule_memo.scope():
        for read in (orders, step_one_orders):
            for damping in (False, True):
                assert read(d, te.ADAM, damping).grad[0]["W1"] == te.Mono.of(width=-1)
        monkeypatch.setattr(core, "_LIB", None)
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            te.parameterize(d, te.ADAM)
        fallback = init_reading(d)
        assert fallback.grad["W1"] == te.Mono()
        assert {core.UNAVAILABLE, blocks.UNRESOLVED} <= set(fallback.stated)
        assert blocks.MOMENTS not in fallback.stated
        assert set(d.stated) - {blocks.MOMENTS} <= set(fallback.stated)
        assert set(d.param_stated["W1"]) - {blocks.MOMENTS} <= set(fallback.param_stated["W1"])
        assert CONTRACTED_CONCAT_AXIS in fallback.param_stated["W1"]
        assert not any(row.name == "concat block restriction" for row in fallback.decided)
        for cold in (False, True):
            if cold:
                d.orders_memo.clear()
            for read in (orders, step_one_orders):
                for damping in (False, True):
                    with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
                        read(d, te.ADAM, damping)


@pytest.mark.parametrize("n", [3, 9])
def test_a_dense_reader_graph_does_not_rescan_each_partition_per_partner(n):
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, l, r = [g.dim(name, base_size=k) for name, k in zip("pjlr", (2, 2*n, 3, 5))]
    x = g.input("x", (p, l), encoding="dense")
    y = g.input("y", (p, r), encoding="dense")
    left = [g.concat([x]*n, (j, l), f"A{i}") for i in range(n)]
    right = [g.concat([y]*n, (j, r), f"B{i}") for i in range(n)]
    for a in left:
        for b in right:
            g.loss(g.mix(a, b, j, a.name + b.name), MSE)
    with rule_memo.scope():
        assert not blocks.peers(g)
        plans = blocks.readers(g)
        if n == 9:
            # Even distinct masks must fit in the input-edge budget.
            assert not plans
            op = left[0].producer
            assert blocks.UNRESOLVED in blocks.stated(g, op, primitives.of(op).stated(op))
        else:
            assert set(plans) == {tensor.producer for tensor in g.loss_inputs}
            seen = []
            for binding in plans.values():
                assert not blocks.disjoint(binding, lambda t: seen.append(t) or False)
            assert seen.count(x) == seen.count(y) == n*n
            assert all(blocks.disjoint(binding, lambda t: t is x) for binding in plans.values())


def test_reader_bias_is_not_shared_with_the_partitions_support_cache(monkeypatch):
    from tensor_engine.defn import blocks
    g, _ = _mix()
    first = g.loss_inputs[0].producer
    a, b = first.inputs
    second = g.mix(a, b, a.dims[0], "other").producer
    prim = primitives.of(first)
    definition = prim.defn(first)
    biased = t.Defn(t.co("add", definition.out, t.Const((), 1.)))
    monkeypatch.setattr(prim, "defn", {first: definition, second: biased}.__getitem__)
    plans = blocks.readers(g)
    ctx = SimpleNamespace(factor=lambda _: 1., dtype=torch.float32)
    inputs = [torch.zeros(1, 1, 7, 2), torch.ones(1, 1, 7, 5)]
    for op, value in [(first, 0), (second, 1)]:
        actual = interpret(prim.defn(op), op, inputs, None, ctx)
        assert torch.all(actual == value)
        assert blocks.disjoint(plans[op], lambda t: t in a.producer.inputs) == (value == 0)


def test_an_inserted_key_needs_a_matching_query_slot():
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, r = [g.dim(name, base_size=k) for name, k in zip("pjr", (2, 4, 3))]
    x = g.linear(g.input("src", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    u = g.position_reduce(x, "avg", keepdim=False)
    a = g.concat([u, g.zero(u)], (j,), "A")
    b = g.concat([g.zero(v), v], (j, r), "B")
    g.loss(g.mix(a, b, j, "y", keys=te.Mono()), MSE)
    _, grad = _executed_mix(g, r)
    assert torch.all(grad == 1.5)
    assert onset(g).nonzero["y"] == 0 and not gradient_free(g)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert rule.lr == te.Mono() and blocks.UNRESOLVED in rule.assumes


def test_a_solved_adjoint_loses_exclusivity_when_its_loss_boundary_changes():
    from tensor_engine.defn import blocks
    from tensor_engine.readings import step_one_orders
    g, _ = _mix()
    d = te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init"))

    def check(expected):
        reading = init_reading(d)
        assert reading.grad["W1"] == expected
        for read in (orders, step_one_orders):
            assert read(d, te.ADAM).grad[0]["W1"] == expected
        return reading

    with rule_memo.scope():
        assert blocks.MOMENTS in check(te.Mono.of(width=-1)).stated
        d.graph.loss(d.graph.tensors["mix_0"], MSE)
        with pytest.raises(DerivationError, match="concat evidence changed"):
            te.parameterize(d, te.ADAM)
        current = check(te.Mono())
        assert blocks.UNRESOLVED in current.param_stated["W1"]
        assert not any(r.name == "concat block restriction" and "mix_0" in r.reason for r in current.decided)
        d.orders_memo.clear()
        check(te.Mono())


def test_overlapping_concat_prefixes_visit_each_leading_map_once():
    from tensor_engine.defn import blocks
    from tensor_engine.primitives import concat
    from unittest.mock import patch
    g = te.Graph()
    p, j = g.dim("p", base_size=2), g.dim("j", base_size=4)
    x = g.input("x", p, encoding="dense")
    xs = [x]
    for i in range(8):
        xs.append(g.scale(xs[-1], te.Mono(), f"map{i}"))
    for i, part in enumerate(reversed(xs[1:])):
        g.concat([part, xs[-1]], (j,), f"join{i}")
    with patch.object(concat, "term_for", wraps=concat.term_for) as visit:
        assert not blocks.peers(g)
        assert [c.args[1] for c in visit.call_args_list] == [part.producer for part in reversed(xs[1:])]


def test_rebinding_one_term_must_recheck_the_broadcast_frame():
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, l = [t.feature(g.dim(n, base_size=k)) for n, k in zip("pjl", (2, 4, 3))]
    r = t.feature(l.dim, "second")

    def side(name, positions):
        xs = [g.input(f"{name}{i}", (p.dim, l.dim), encoding="dense") for i in range(2)]
        for x, n in zip(xs, positions):
            x.layout = ("batch", n, p.dim, l.dim)
        return SimpleNamespace(inputs=xs, output=g.input(name, (j.dim, l.dim), encoding="dense"))

    a, b = side("a", (4, 4)), side("b", (1, 4))
    reader = SimpleNamespace(inputs=(a.output, b.output))
    join = t.move((t.B, t.P, j, l), t.Cat(j, (p, p)), *(t.Input((t.B, t.P, p, l), i) for i in (0, 1)))
    d = t.Defn(t.ein((t.B, t.P, l, r), t.Input((t.B, t.P, j, l), 0), t.Input((t.B, t.P, j, r), 1)))
    xs = [torch.ones(1, k, 2, 3, requires_grad=True) for k in (4, 4, 1, 4)]
    values = [interpret(t.Defn(join), None, v, None, None) for v in (xs[:2], xs[2:])]
    grad = torch.autograd.grad(interpret(d, reader, values, None, None).sum(), xs[2:])
    assert torch.all(grad[0] == 12) and torch.all(grad[1] == 3)
    assert blocks._pair(reader, d, 1, [(a, join), (b, join)]) != "true"
    b.inputs[0].layout = b.inputs[1].layout
    assert blocks._pair(reader, d, 1, [(a, join), (b, join)]) == "true"


def test_an_unbound_run_is_rejected_only_once_per_partition():
    from tensor_engine.defn import blocks
    from unittest.mock import patch
    g = te.Graph()
    n = 9
    p, j, l, r = [g.dim(name, base_size=k) for name, k in zip("pjlr", (2, 2*n, 3, 5))]
    x = g.input("x", (p, l), encoding="dense")
    y = g.input("y", (p, r), encoding="dense")
    for tensor in (x, y):
        tensor.layout = ("batch", 2, 3, *tensor.dims)
    a = g.concat([x] * n, (j, l), "A")
    b = g.concat([y] * n, (j, r), "B")
    for i in range(n):
        g.loss(g.mix(a, b, j, f"out{i}"), MSE)
    from tensor_engine.defn.memo import reading
    with patch.object(blocks, "_wire", wraps=blocks._wire) as read, reading():
        assert not blocks.readers(g)
        assert all(blocks.UNRESOLVED in blocks.stated(g, op, primitives.of(op).stated(op))
                   for op in (a.producer, b.producer))
        assert [c.args[0] for c in read.call_args_list] == [a.producer]


def test_rewiring_a_cut_invalidates_rereading_even_without_a_new_op():
    from tensor_engine.defn import blocks
    from tensor_engine.readings import step_one_orders
    g, _ = _mix()
    d = te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init"))

    def read():
        return (init_reading(d).grad["W1"], orders(d, te.ADAM).grad[0]["W1"],
                step_one_orders(d, te.ADAM).grad[0]["W1"])

    with rule_memo.scope():
        assert read() == (te.Mono.of(width=-1),) * 3
        join = d.graph.tensors["mix_1"].producer
        join.inputs = tuple(reversed(join.inputs))
        assert not blocks.peers(d.graph)
        assert read() == (te.Mono(),) * 3
        assert blocks.UNRESOLVED in init_reading(d).param_stated["W1"]
        d.orders_memo.clear()
        assert read() == (te.Mono(),) * 3


@pytest.mark.parametrize("mask", ["zero", "stop", "edit"])
def test_a_phase_view_keeps_refusals_and_can_still_be_parameterized(mask):
    from tests.plants.premise_violations import model
    from tensor_engine.assumptions import BOUNDED_CENTRED_SHARE
    g = model(shrink=te.Mono()) if mask == "edit" else model()
    p, j, l, r = [g.dim(n, base_size=k) for n, k in zip("pjlr", (2, 4, 3, 5))]
    x = g.input("src", g.dims["in"], encoding="dense")
    if mask == "stop":
        x = g.stop_gradient(x, "stopped")

    def join(dim, name):
        v = g.linear(x, (p, dim), name + "0")
        second = g.zero(v) if mask == "zero" and name == "a" else g.linear(x, (p, dim), name + "1")
        return g.concat([v, second], (j, dim), name)

    g.loss(g.mix(join(l, "a"), join(r, "b"), j, "read"), MSE)
    d = te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init"))
    old = te.parameterize(d, te.ADAM)
    if mask == "edit":
        assert not old["W_in"].refused
        d.graph.tensors["small"].producer.attrs["factor"] = te.Mono.of(width=-1)
        old = te.parameterize(te.derive_for(d.graph, te.ADAM, d.assumptions), te.ADAM)
    e = init_reading(d)
    if mask == "zero":
        assert e.forward["zero(a0)"] is None
    assert ("y", BOUNDED_CENTRED_SHARE.name) in e.refuted_premises
    assert BOUNDED_CENTRED_SHARE not in e.stated + e.param_stated["W_in"]
    if mask == "edit":
        # The edited rows still report the refutation, but no old coefficient is exportable.
        assert old["W_in"].refused and old["W_in"].refused[0] in e.issues
        with pytest.raises(DerivationError, match="concat evidence changed"):
            te.parameterize(e, te.ADAM)
        return
    new = te.parameterize(e, te.ADAM)
    assert old["W_in"].refused and old["W_in"].refused == new["W_in"].refused
    assert new["a0"].eps == old["a0"].eps == te.Mono()


@pytest.mark.parametrize("form", ["original", "shared", "split_gain", "reversed"])
def test_a_permanent_zero_summand_cannot_change_the_training_solution(monkeypatch, form):
    opt = te.SGD if form in ("original", "split_gain") else te.ADAM

    def solve_head(joined):
        g, y = _two_blocks()
        v = g.input("v", y.dims, encoding="dense")
        small = g.scale(v, te.Mono.of(width=-1), "small")
        g.loss(g.linear(g.add(y, small, "u") if joined else small, g.dims["s"], "head"), MSE)
        for name in ("W", "Z"):
            g.loss(g.tensors[name], MSE)
        if joined and form != "original":
            prim = primitives.of(y.producer)
            definition = _variant(prim.defn(y.producer), form)
            monkeypatch.setattr(prim, "defn", lambda _: definition)
        d = te.derive_for(g, opt)
        if joined:
            assert onset(g).change["y"] is d.delta["y"] is d.attained_delta["y"] is None
            e = init_reading(d)
            assert e.trained("y") is e.vanishing()["y"] is None
            assert "y" not in e.lazy()
            assert te.parameterize(e, opt)["W"].lr is not None
            assert all(step["head"] == te.Mono.of(width=-1) for step in orders(d, opt).grad)
        rule = te.parameterize(d, opt)["head"]
        return d.params["head"].grad, rule.init_std, rule.lr, rule.eps

    expected = solve_head(False)
    assert expected[0] == te.Mono.of(width=-1) and expected[1] == te.Mono.of(width=1)
    assert solve_head(True) == expected


@pytest.mark.parametrize("divisor", [1., 0.])
def test_constant_source_precedence_agrees_in_the_proof_and_kernel(divisor):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks(invalid=True)
    g.tensors["bad"].producer.attrs.update(table_value=1., value=divisor)
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rules["W"].lr is None) == bool(divisor)
    model = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {}))
    out = model(None, inputs={"x": torch.ones(1, 1, 2)})[0][0]
    gradients = torch.autograd.grad(out.square().sum(), tuple(model.parameters()))
    if divisor:
        assert not out.count_nonzero() and all(not x.count_nonzero() for x in gradients)
    else:
        assert out.isnan().all() and all(x.isnan().all() for x in gradients)


def test_application_carries_the_verified_component_not_a_second_proposal(monkeypatch):
    from tensor_engine.defn import blocks
    g, y = _two_blocks()
    g.loss(y, MSE)
    original = blocks._connected
    calls = []

    def omit_later(edges, seeds):
        calls.append(None)
        return original(edges, seeds) if len(calls) == 1 else set()

    with monkeypatch.context() as edit:
        edit.setattr(blocks, "_connected", omit_later)
        key = blocks.boundary(g)
        assert key.checks.carrier == frozenset(op.output.name for op in g.ops)
        assert len(calls) == 1
    # A proposal omitting a connected input cannot authorize a freeze.
    with monkeypatch.context() as edit:
        edit.setattr(blocks, "_connected", lambda edges, seeds: original(edges, seeds) - {g.tensors["x"]})
        assert not blocks.guarded(g) and not blocks.peers(g)


@pytest.mark.parametrize("operation", ["literal", "mul", "add", "sub"])
@pytest.mark.parametrize("divisor", [2., 0.])
def test_closed_denominator_arithmetic_has_the_same_cut_and_rate(monkeypatch, operation, divisor):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks(invalid=True)
    g.loss(y, MSE)
    op = g.tensors["bad"].producer
    prim = primitives.of(op)
    x = t.Input(prim.defn(op).out.labels, 0)
    unit = t.Const((), 1.)
    den = t.Const((), divisor)
    if operation == "mul":
        den = t.co("mul", den, unit)
    elif operation == "add":
        den = t.co("add", t.Const((), divisor - 1), unit)
    elif operation == "sub":
        den = t.co("sub", t.Const((), divisor + 1), unit)
    out = t.co("mul", t.co("div", x, den), t.Fac())

    def scale(op):
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", scale)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rules["W"].lr is None) == bool(divisor)
    m = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {})).half()
    with torch.no_grad():
        for par in m.parameters():
            par.fill_(1)
    value = m(None, inputs={"x": torch.ones(1, 1, 2).half()})[0][0]
    grad, = torch.autograd.grad(value.square().sum(), m.params["W__0"])
    if divisor:
        assert not value.count_nonzero() and not grad.count_nonzero()
    else:
        assert value.isnan().all() and grad.isnan().all() and rules["W"].lr == te.Mono()


def test_a_block_with_an_undefined_producer_cannot_witness_disjointness():
    from tensor_engine.defn import blocks
    g, y = _two_blocks(invalid=True)
    for tensor in (y, g.tensors["W"], g.tensors["Z"]):
        g.loss(tensor, MSE)
    bad = g.tensors["bad"].producer
    ctx = SimpleNamespace(dtype=torch.float32, size=lambda d: d.extent, factor=lambda _: 1.)
    z = torch.ones(1, 1, 2, 3)
    v = primitives.of(bad).defn(bad).executes_as([z], None, ctx)
    inputs = [torch.tensor([[[0., 0., 1., 1.]]]), torch.cat([v, torch.zeros_like(z)], dim=2)]
    assert primitives.of(y.producer).defn(y.producer).executes_as(inputs, None, ctx).isnan().all()
    assert not blocks.guarded(g) and onset(g).nonzero["y"] == 0
    d = te.derive_for(g, te.ADAM)
    assert init_forward(d)["y"] is not None and blocks.DOMAIN in d.stated


def test_an_unpaired_join_does_not_require_a_rational_transport():
    g = te.Graph()
    p, j = g.dim("p", base_size=2), g.dim("j", base_size=4)
    w = g.linear(g.input("x", p, encoding="dense"), p, "W")
    g.loss(g.scale(g.concat([w, w], (j,), "A"), te.Mono(), base_factor=float("inf")), MSE)
    assert onset(g).update["W"] == 1
    assert te.derive_for(g, te.ADAM).grad["W"] == te.Mono()


def test_rebinding_recomputes_both_the_steady_forward_and_the_loss_seed():
    from tensor_engine.objectives import Objective
    from tensor_engine.readings import step_one_orders
    g, y = _two_blocks(disjoint=False)
    g.loss(g.linear(y, g.dim("h", width=1, base_size=3), "head"), MSE)
    d = te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init"))
    out, = d.graph.loss_inputs
    b = d.graph.tensors["B"].producer

    def check(seed, grad):
        e = init_reading(d)
        assert e.grad["head"] == seed and e.params["head"].grad == grad
        for read in (orders, step_one_orders):
            run = read(d, te.ADAM)
            assert run.tensor_grad[0]["head"] == seed and run.grad[0]["head"] == grad

    small = te.Mono.of(width=-1)
    with rule_memo.scope():
        check(small, small)
        d.graph.objectives[out] = Objective("mse", "sum", "mean", "mean")
        check(te.Mono(), te.Mono())
        b.inputs = (b.inputs[1],) * 2
        check(te.Mono(), small)


def test_order_keys_keep_the_graph_after_the_last_reader_is_removed():
    from tensor_engine.objectives import Objective
    from tensor_engine.readings import step_one_orders
    g, y = _two_blocks(disjoint=False)
    g.loss(g.linear(y, g.dim("h", width=1, base_size=3), "head"), MSE)
    d = te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init"))
    out, = d.graph.loss_inputs
    op = d.graph.tensors["y"].producer
    a, b = op.inputs
    op.inputs = (a, d.graph.input("plain", b.dims, encoding="dense"))
    d.graph.loss(b, MSE)

    def gradients():
        return (init_reading(d).grad["head"], orders(d, te.ADAM).tensor_grad[0]["head"],
                step_one_orders(d, te.ADAM).tensor_grad[0]["head"])

    assert gradients() == (te.Mono.of(width=-1),) * 3
    d.graph.objectives[out] = Objective("mse", "sum", "mean", "mean")
    warm = gradients()
    d.orders_memo.clear()
    assert warm == gradients() == (te.Mono(),) * 3


def test_physical_extent_dags_are_not_hashed_as_trees():
    from tensor_engine.defn import blocks

    class Counted(int):
        hits = 0

        def __hash__(self):
            Counted.hits += 1
            return super().__hash__()

    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    x.layout = ("batch", Counted(2), p)
    for i in range(10):
        x = g.concat([x, x], (p,), f"repeat{i}", along="positions")
    a = g.concat([x, x], (j,), "A")
    v = g.input("v", (p, r), encoding="dense")
    b = g.concat([v, v], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    Counted.hits = 0
    with rule_memo.scope():
        assert blocks.peers(g)[a.producer] is b.producer
        hash(blocks.boundary(g))
    assert Counted.hits <= len(g.ops)


@pytest.mark.parametrize("permuted", [True, False, "edited"])
def test_flattening_contracted_features_must_preserve_the_stride_of_the_join(permuted):
    from tensor_engine.defn import blocks
    from tensor_engine.objectives import Objective
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    s, p, j, d = [g.dim(n, base_size=k) for n, k in zip("spjd", (4, 2, 4, 2))]
    dims = (s, p, d)
    x = g.linear(g.input("src", dims, encoding="dense"), dims, "W")
    v = g.input("v", dims, encoding="dense")
    order = (0, 1, 4, 3, 2)
    w = g.reshape(v, dims, "w", order=order if permuted is True else tuple(range(5)))
    a = g.concat([x, g.zero(x)], (s, j, d), "A")
    b = g.concat([g.zero(w), w], (s, j, d), "B")
    g.loss(g.contract(a, b, (s, j, d), "y"), Objective("mse", None, "mean", "mean"))
    if permuted == "edited":
        with rule_memo.scope():
            assert "W" in gradient_free(g)
            w.producer.attrs["order"] = order
            assert not blocks.guarded(g) and "W" not in gradient_free(g)
    vals = {"W": torch.ones(1, 4, 4, 2, 2, requires_grad=True), "v": torch.ones(1, 4, 4, 2, 2)}
    output, grad = _executed_reader(g, vals)
    assert torch.all(output == (8 if permuted else 0))
    assert grad.sum() == (128 if permuted else 0)
    assert ("W" in gradient_free(g)) == (not permuted)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert (rule.lr is not None) == bool(permuted)
    if permuted:
        assert blocks.UNRESOLVED in rule.assumes


def test_a_rewire_can_create_the_first_pair_after_a_reading_was_cached():
    from tensor_engine.readings import step_one_orders
    g, _ = _mix()
    op = g.loss_inputs[0].producer
    a, b = op.inputs
    op.inputs = (a, g.input("initial", b.dims, encoding="dense"))
    g.loss(b, MSE)
    d = te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init"))
    with rule_memo.scope():
        for fn in (orders, step_one_orders):
            assert fn(d, te.ADAM).grad[0]["W1"] == te.Mono()
        op = d.graph.tensors["mix"].producer
        op.inputs = (op.inputs[0], d.graph.tensors[b.name])
        assert init_reading(d).grad["W1"] == te.Mono.of(width=-1)
        for fn in (orders, step_one_orders):
            assert fn(d, te.ADAM).grad[0]["W1"] == te.Mono.of(width=-1)


@pytest.mark.parametrize("mask", ["infinite gain", "float32 overflow", "gain chain", "masked key"])
def test_disjointness_requires_unmasked_finite_operands(mask):
    from tensor_engine.defn import blocks
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, d = [g.dim(n, base_size=k) for n, k in zip("pjd", (2, 4, 2))]
    x = g.input("x", p, encoding="dense")
    v = g.input("v", (p, d), encoding="dense")
    if mask == "masked key":
        bad = g.keymask(v, "bad", mode="window", count=1)
    else:
        bad = v
        gains = {"infinite gain": [float("inf")], "float32 overflow": [1e39], "gain chain": [1e20, 1e20]}
        for i, gain in enumerate(gains[mask]):
            bad = g.scale(bad, te.Mono(), f"bad{i}", base_factor=gain)
    a = g.concat([g.zero(x), x], (j,), "A")
    b = g.concat([bad, g.zero(bad)], (j, d), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    model = GraphModel(g, None, {}, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {}))
    value = model(None, inputs={"x": torch.ones(1, 4, 2), "v": torch.ones(1, 4, 2, 2)})[0][0]
    assert value.isnan().any()
    assert not blocks.guarded(g) and onset(g, strict=False).nonzero["read"] == 0
    assert blocks.DOMAIN in measurable.stated(a.producer, measurable.analyse(g))


def test_unrelated_equal_extent_dags_are_compared_once_per_node():
    from tensor_engine.defn import blocks

    class Counted(int):
        hits = 0
        __hash__ = int.__hash__

        def __eq__(self, value):
            Counted.hits += 1
            return super().__eq__(value)

    g = te.Graph()
    p, j, r, s = [g.dim(n, base_size=k) for n, k in zip("pjrs", (2, 4, 2, 3))]
    x = g.input("x", p, encoding="dense")
    v = g.input("v", (p, r), encoding="dense")
    for tensor in (x, v):
        size = Counted(2)
        for _ in range(12):
            size = ("add", size, size)
        tensor.layout = ("batch", size, *tensor.dims)
    u = g.mix(x, v, p, "begin")
    a = g.concat([u, u], (j,), "A")
    y = g.input("y", (r, s), encoding="dense")
    b = g.concat([y, y], (j, s), "B")
    g.loss(g.mix(a, b, j, "end"), MSE)
    Counted.hits = 0
    assert not blocks.readers(g)
    assert Counted.hits < 2 * 12
    twin = g.input("twin", p, encoding="dense")
    twin.layout = (*v.layout[:2], p)
    Counted.hits = 0
    joined = g.concat([x, twin], (j,), "same")
    assert joined.physical_layout[1] is x.layout[1]
    assert Counted.hits < 4 * 12   # include graph construction, not only analysis


@pytest.mark.parametrize("keep", [0.5, 2.**-17])
def test_a_fixed_draw_needs_a_representable_training_bound(keep):
    from tensor_engine.defn import blocks
    g, y = _two_blocks()
    drop = g.dropout(y, p=1 - keep, name="drop")
    g.loss(drop, MSE)
    # A possible kept sample of the executed inverted law, not its mean.
    law = next(n.law for n in t.walk(primitives.of(drop.producer).defn(drop.producer).out)
               if isinstance(n, t.Draw))
    kept = torch.ones((), dtype=torch.float16).div_(1 - law.rate)
    assert bool(blocks.guarded(g)) == bool(kept.isfinite())
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert (rule.lr is None) == bool(kept.isfinite())


@pytest.mark.parametrize("power", [0, 128])
def test_a_balanced_gain_can_overflow_before_it_cancels(power):
    from tensor_engine.defn import blocks
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    w = g.linear(g.input("x", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    u = g.scale(g.scale(v, te.Mono.of(width=-power), "tiny"), te.Mono.of(width=power), "big")
    a = g.concat([g.zero(w), w], (j,), "A")
    b = g.concat([u, g.zero(v)], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    shape = Shape({k: d.base_size for k, d in g.dims.items()}, {"width": 2}, {})
    model = GraphModel(g, d, rules, shape)
    value = model(None, inputs={"x": torch.ones(1, 1, 2), "v": torch.ones(1, 1, 2, 3)})[0][0]
    assert (value.isnan().all() if power else not value.count_nonzero())
    assert ("read" in blocks.permanent(g)) == (rules["W"].lr is None) == (not power)


@pytest.mark.parametrize("table", [(0,), (0, 1, 2)])
def test_predicate_table_lookups_need_an_independent_domain_proof(monkeypatch, table):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g, y = _two_blocks()
    u = g.scale(y, te.Mono(), "scaled")
    g.loss(u, MSE)
    prim = primitives.of(u.producer)
    labels = prim.defn(u.producer).out.labels
    axis = labels[-1]
    mask = t.pred(("=", axis, ("table", table, axis)))
    value = t.co("mul", t.co("mul", t.Input(labels, 0), mask), t.Fac())
    d = t.Defn(value)
    monkeypatch.setattr(prim, "defn", lambda op: d)
    ctx = SimpleNamespace(size=lambda d: d.extent, factor=lambda op: 1., dtype=torch.float32)
    data = torch.ones(1, 1, 3)
    if len(table) == 1:
        with pytest.raises(IndexError):
            interpret(d, u.producer, [data], None, ctx)
    else:
        torch.testing.assert_close(interpret(d, u.producer, [data], None, ctx), data)
    assert not blocks.guarded(g) and not gradient_free(g)


@pytest.mark.parametrize("squares", [None, 1, 3])
def test_numeric_coordinates_are_not_unit_indicators(monkeypatch, squares):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g, y = _two_blocks()
    g.loss(y, MSE)
    prim = primitives.of(y.producer)
    original = prim.defn

    def scaled(op):
        d = original(op)
        value = t.Const((), 1.) if squares is None else t.size(d.out.args[0].args[0].labels[2])
        for _ in range(squares or 0):
            value = t.co("mul", value, value)
        out = t.co("mul", d.out, value)
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", scaled)
    vals = {"W": torch.ones(1, 1, 2, dtype=torch.float16, requires_grad=True),
            "Z": torch.ones(1, 1, 2, 3, dtype=torch.float16)}
    ctx = SimpleNamespace(dtype=torch.float16, factor=lambda _: 1., size=lambda d: d.extent)
    for op in g.ops:
        if op.output.name not in vals:
            vals[op.output.name] = primitives.of(op).defn(op).executes_as([vals[x.name] for x in op.inputs], None, ctx)
    grad, = torch.autograd.grad(vals["y"].sum(), vals["W"])
    assert grad.isnan().all() if squares == 3 else not grad.count_nonzero()
    # Numeric size expressions have no certified range even when this build fits.
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rule.lr is None) == (squares is None)


def test_table_bindings_survive_function_transforms_and_structural_copies():
    import copy
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks(disjoint=False, invalid=True)
    g.tensors["bad"].producer.attrs.update(table_value=torch.ones(1, 1, 2, 3), table_divide=False)
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    shape = Shape({k: d.base_size for k, d in g.dims.items()}, {"width": 1.}, {})
    clone = copy.deepcopy(g)
    model = GraphModel(clone, d, rules, shape)

    def loss(x):
        return model(None, inputs={"x": x})[0][0].sum()

    x = torch.ones(1, 1, 2, requires_grad=True)
    value = loss(x)
    grad, = torch.autograd.grad(value, x)
    torch.testing.assert_close(torch.func.grad(loss)(x), grad)
    primal, tangent = torch.func.jvp(loss, (x,), (x.detach(),))
    torch.testing.assert_close(primal, value)
    torch.testing.assert_close(tangent, (grad * x).sum())
    clone.tensors["bad"].producer.attrs["table_value"].zero_()
    with pytest.raises(DerivationError, match="concat evidence changed"):
        loss(x)
    assert g.tensors["bad"].producer.attrs["table_value"].all()


@pytest.mark.parametrize("frequency", [1., 100000.])
def test_simplifying_a_value_does_not_certify_the_retained_kernel_domain(frequency):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=m) for k, m in zip("pjr", (2, 4, 2))]
    x = g.input("x", p, encoding="dense")
    w = g.linear(x, p, "W")
    a = g.concat([g.zero(w), w], (j,), "A")
    z = g.linear(x, (p, r), "Z")
    turned = g.rope(g.zero(z), "turned", r, position_scale=0, frequencies=(frequency,))
    b = g.concat([z, turned], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    rules_at = te.derive_for(g, te.ADAM)
    rules = te.parameterize(rules_at, te.ADAM)
    shape = Shape({k: d.base_size for k, d in g.dims.items()}, {}, {})
    model = GraphModel(g, rules_at, rules, shape).half()
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1)
    out = model(None, inputs={"x": torch.ones(1, 1, 2).half()})[0][0]
    grad, = torch.autograd.grad(out.sum(), model.params["W__0"])
    if frequency == 1:
        assert not out.count_nonzero() and not grad.count_nonzero()
    else:
        assert out.isnan().all() and grad.isnan().all()
    # Both programs simplify to identity. Neither proves the hidden arithmetic safe.
    assert not blocks.guarded(g) and "W" not in gradient_free(g)
    assert rules["W"].lr is not None and blocks.DOMAIN in rules["W"].assumes


@pytest.mark.parametrize("constant", [1., 512.])
def test_constant_parameter_values_enter_the_carrier_screen(constant):
    from tensor_engine.defn import blocks
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks()
    g.init_laws["c"] = "const"
    g.init_constants["c"] = constant
    v = g.input("v", y.dims, encoding="dense")
    c = g.bias(g.zero(v), "c", zero_init=False)
    g.loss(g.mul(g.mul(c, c, "sq"), y, "R"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    model = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {})).half()
    inputs = {"x": torch.ones(1, 1, 2).half(), "v": torch.ones(1, 1, 3).half()}
    value = model(None, inputs=inputs)[0][0]
    grad, = torch.autograd.grad(value.sum(), model.params["W__0"])
    if constant == 1:
        assert not grad.count_nonzero() and rules["W"].lr is None and blocks.guarded(g)
    else:
        assert grad.isnan().all() and rules["W"].lr is not None and not blocks.guarded(g)


@pytest.mark.parametrize("spelling", ["direct", "unit", "product"])
def test_a_sibling_head_keeps_the_same_permanent_zero_under_respelling(spelling):
    from tensor_engine.defn import blocks
    g, y = _two_blocks()
    g.loss(y, MSE)
    x = g.input("new", g.dims["p"], encoding="dense")
    z = g.tensors["zero(W)"]
    small = te.Mono.of(width=-1)
    peer = g.scale(x, small, "small")
    if spelling == "unit":
        z = g.scale(z, te.Mono(), "silent")
    elif spelling == "product":
        z = g.mul(z, x, "silent")
    g.loss(g.linear(g.add(peer, z, "u"), g.dims["r"], "head"), MSE)
    d = te.derive_for(g, te.ADAM)
    rule = te.parameterize(d, te.ADAM)["head"]
    assert z.name in blocks.permanent(d.graph)
    assert d.forward["u"] == init_reading(d).forward["u"] == small
    assert rule.init_std == -small and rule.eps == orders(d, te.ADAM).grad[0]["head"] == small


def test_a_sibling_reading_a_masked_operand_needs_the_zero_premise():
    from tensor_engine.assumptions import GRADIENT_CUT_PARAMETER, ZERO_PRODUCTS
    from tensor_engine.onset import gradient_cut
    g, y = _two_blocks()
    g.loss(y, MSE)
    extra = g.linear(g.tensors["x"], g.dims["p"], "extra")
    g.loss(g.mul(g.tensors["zero(W)"], extra, "other"), MSE)
    assert not gradient_cut(g)
    d = te.derive_for(g, te.ADAM)
    rule = te.parameterize(d, te.ADAM)["extra"]
    assert rule.lr is None and ZERO_PRODUCTS in d.unstepped["extra"]
    assert ZERO_PRODUCTS in rule.assumes and GRADIENT_CUT_PARAMETER not in rule.assumes


def test_portable_rules_do_not_claim_to_carry_live_block_evidence():
    import json
    from tensor_engine.rules_data import export_rules, load_rules
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks()
    g.loss(y, MSE)
    shape = Shape({k: d.base_size for k, d in g.dims.items()}, {}, {})
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    data = export_rules(d, rules, optimizer=te.ADAM, base_sizes={})
    loaded = load_rules(json.loads(json.dumps(data))).rules
    assert data["requires_block_evidence"] and loaded["W"].lr is rules["W"].lr is None
    GraphModel(g, d, rules, shape)
    with pytest.raises(DerivationError, match="unavailable after loading"):
        GraphModel(g, d, loaded, shape)
    a = g.tensors["A"].producer
    a.inputs = a.inputs[::-1]
    with pytest.raises(DerivationError, match="unavailable after loading"):
        GraphModel(g, d, loaded, shape)
    assert te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"].lr == te.Mono()


def test_stock_optimizers_cannot_skip_a_parameter_on_unchecked_block_rules():
    from tensor_engine.rules_data import export_rules, load_rules
    from tensor_engine.torch_bridge import param_groups
    g, y = _two_blocks()
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    loaded = load_rules(export_rules(d, rules, optimizer=te.ADAM, base_sizes={})).rules
    params = {"W": torch.nn.Parameter(torch.ones(2, 2))}

    def groups(r, graph=None, stock=True):
        return param_groups(params, r, {}, .01, base_betas=(.9, .999), stock=stock,
                            optimizer=None if stock else te.ADAM, graph=graph)

    for stock in (False, True):
        assert groups(rules, g, stock) == []
        params["W"] = torch.nn.Parameter(torch.ones(3, 2))
        with pytest.raises(DerivationError, match="parameter storage"):
            groups(rules, g, stock)
        params["W"] = torch.nn.Parameter(torch.ones(2, 2))
        with pytest.raises(DerivationError, match="unavailable after loading"):
            groups(loaded, g, stock)
    for r in (rules, loaded):
        with pytest.raises(DerivationError, match="matching graph"):
            groups(r)
    a = g.tensors["A"].producer
    a.inputs = a.inputs[::-1]
    with pytest.raises(DerivationError, match="concat evidence changed"):
        groups(rules, g)


def test_optimizer_validates_and_executes_one_name_binding():
    from tensor_engine.torch_bridge import param_groups
    g, y = _two_blocks()
    g.loss(y, MSE)
    g.loss(g.tensors["Z"], MSE)
    rules = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)
    assert rules["W"].lr is None and rules["Z"].lr is not None
    params = {"raw": torch.nn.Parameter(torch.ones(2, 3, 2))}
    names = iter(("Z", "W"))

    def groups(resolve):
        return param_groups(params, rules, {}, .01, 1e-8, base_betas=(.9, .999),
                            stock=True, graph=g, engine_name=resolve)

    group, = groups(lambda name: next(names))
    assert next(names) == "W" and group["params"][0] is params["raw"]
    with pytest.raises(DerivationError, match="parameter storage"):
        groups(lambda name: "W")


def test_only_parameters_supplying_the_certificate_need_concrete_storage():
    from tensor_engine.torch_bridge import param_groups
    g, y = _two_blocks()
    g.loss(y, MSE)
    src = g.input("other", g.dim("input_size"), encoding="dense")
    g.loss(g.linear(src, g.dim("output_size"), "head"), MSE)
    rules = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)
    params = {"head": torch.nn.Parameter(torch.ones(2, 2))}

    def groups(r):
        return param_groups(params, r, {}, .01, 1e-8, base_betas=(.9, .999), stock=True, graph=g)

    head, = groups(rules)
    assert head["params"][0] is params["head"] and head["lr"] == .01
    with pytest.raises(DerivationError, match="concat evidence changed"):
        groups({"head": rules["W"]})


def test_limit_model_cannot_install_stale_or_nonportable_freezes():
    from tensor_engine.rules_data import export_rules, load_rules
    from tensor_engine.tp.program import LimitModel
    g, y = _two_blocks()
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    loaded = load_rules(export_rules(d, rules, optimizer=te.ADAM, base_sizes={})).rules

    def limit(r):
        return LimitModel(g, d, r, te.ADAM, {k: v.base_size for k, v in g.dims.items()}, virtual=2, sample=2)

    model = limit(rules)
    caller = dict(rules)
    from_plain = limit(caller)
    assert model.hyper["W"].lr is None
    with pytest.raises(DerivationError, match="unavailable after loading"):
        limit(loaded)
    a = g.tensors["A"].producer
    a.inputs = a.inputs[::-1]
    with pytest.raises(DerivationError, match="concat evidence changed"):
        limit(rules)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        model.step(1)
    caller.update(te.parameterize(te.derive_for(g, te.ADAM), te.ADAM))
    assert caller["W"].lr is not None and from_plain.hyper["W"].lr is None
    with pytest.raises(DerivationError, match="concat evidence changed"):
        from_plain.step(1)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        from_plain.forward(torch.ones(1, 1, dtype=torch.long), inputs={"x": torch.ones(1, 1, 2)})


def test_an_evaluation_has_no_second_unbound_source():
    from tensor_engine.defn import blocks
    g, _ = _mix()
    d = te.derive_for(g, te.ADAM)
    evaluated = solve.evaluate(g, d.scales, d.assumptions)
    rules = te.parameterize(evaluated, te.ADAM)
    assert blocks.check_rules(g, rules) and rules["W1"].eps == te.Mono.of(width=-1)
    op = g.loss_inputs[0].producer
    a, b = op.inputs
    op.inputs = (a, g.input("initial", b.dims, encoding="dense"))
    g.loss(b, MSE)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        blocks.check_rules(g, rules)
    assert te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W1"].eps == te.Mono()


def test_parameter_free_execution_preserves_the_derivation_checks():
    from tensor_engine.rules_data import export_rules, load_rules
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    v, z = (g.input(k, (p, r), encoding="dense") for k in ("v", "z"))
    for tensor in (v, z):
        tensor.layout = ("batch", 1, *tensor.dims)
    a = g.concat([g.zero(x), x], (j,), "A")
    b = g.concat([v, g.zero(z)], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    data = export_rules(d, rules, optimizer=te.ADAM, base_sizes={})
    assert not rules and data["requires_block_evidence"]
    shape = Shape({k: d.base_size for k, d in g.dims.items()}, {}, {})
    loaded = load_rules(data).rules
    for retained in (loaded, loaded.copy()):
        with pytest.raises(DerivationError, match="unavailable after loading"):
            GraphModel(g, None, retained, shape)

    def apply(n):
        return model(None, inputs={"x": torch.ones(1, 1, 2), "v": torch.ones(1, 1, n, 3),
                                   "z": torch.ones(1, 1, 4-n, 3)})[0][0]

    for supplied in (rules, rules.copy(), dict(rules), dict(loaded)):
        model = GraphModel(g, None, supplied, shape)
        assert not apply(2).count_nonzero()
        with pytest.raises(DerivationError, match="executed input shape"):
            apply(3)


def test_a_fully_pruned_pair_has_no_solved_execution_obligations():
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.torch_bridge import param_groups
    from tensor_engine.rules_data import export_rules, load_rules
    g, _ = _two_blocks()
    g.loss(g.tensors["W"], MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    # Even a solved graph with no joins needs its own identity when the source has candidates.
    assert d.source_block_boundary is not None and not d.block_boundary.checks.joins
    loaded = load_rules(export_rules(d, rules, optimizer=te.ADAM, base_sizes={})).rules
    for graph in (g, d.graph):
        for use in (rules, loaded):
            model = GraphModel(graph, d, use, Shape({k: d.base_size for k, d in graph.dims.items()}, {}, {}))
            assert not model._block_checks
            assert model(None, inputs={"x": torch.ones(1, 1, 2)})[0][0].shape == (1, 1, 2)

    g.loss(g.tensors["Z"], MSE)
    changed = g.reaching()
    params = {name: torch.nn.Parameter(torch.ones(*(k.extent for k in p.shape)))
              for name, p in changed.params.items()}

    def groups(r):
        return param_groups(params, r, {}, .01, 1e-8, base_betas=(.9, .999), stock=True, graph=changed)

    for supplied in (rules, loaded):
        with pytest.raises(DerivationError, match="concat evidence changed"):
            groups(supplied)
    fresh = te.parameterize(te.derive_for(changed, te.ADAM), te.ADAM)
    assert {id(r["params"][0]) for r in groups(fresh)} == set(map(id, params.values()))


def test_unresolved_addition_of_joins_remains_portable():
    import json
    from tensor_engine.defn import blocks
    from tensor_engine.rules_data import export_rules, load_rules
    from tensor_engine.torch_bridge import param_groups
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j = g.dim("p", base_size=2), g.dim("j", base_size=4)
    x = g.input("x", p, encoding="dense")
    pieces = [g.linear(x, p, f"w{i}") for i in range(4)]
    a, b = g.concat(pieces[:2], (j,), "a"), g.concat(pieces[2:], (j,), "b")
    g.loss(g.add(a, b, "sum"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    data = export_rules(d, rules, optimizer=te.ADAM, base_sizes={})
    assert not data["requires_block_evidence"] and blocks.UNRESOLVED in rules["w0"].assumes
    loaded = load_rules(json.loads(json.dumps(data))).rules
    shape = Shape({"p": 2, "j": 4}, {}, {})
    original = GraphModel(g, d, rules, shape)
    model = GraphModel(g, d, loaded, shape)
    model.load_state_dict(original.state_dict())
    values = {"x": torch.ones(1, 1, 2)}
    torch.testing.assert_close(original(None, inputs=values)[0][0], model(None, inputs=values)[0][0])
    params = {name: torch.nn.Parameter(torch.ones(2, 2)) for name in rules}
    for supplied in (rules, loaded):
        groups = param_groups(params, supplied, {}, .01, 1e-8, base_betas=(.9, .999), stock=True)
        assert {id(row["params"][0]) for row in groups} == set(map(id, params.values()))


def test_a_pickled_binding_preserves_live_and_stale_graph_checks():
    from tensor_engine.defn import blocks
    import pickle
    g, _ = _mix()
    d = pickle.loads(pickle.dumps(te.derive_for(g, te.ADAM)))
    rules = pickle.loads(pickle.dumps(te.parameterize(d, te.ADAM)))
    assert rules["W1"].eps == te.Mono.of(width=-1)
    blocks.check_rules(g, rules)
    join = next(iter(blocks.peers(d.graph)))
    join.inputs = join.inputs[::-1]
    with pytest.raises(DerivationError, match="concat evidence changed"):
        te.parameterize(d, te.ADAM)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        blocks.check_rules(d.graph, rules)


def test_shared_tensor_uses_can_read_different_coordinates_in_the_range_pass():
    from tensor_engine.defn import blocks, scalar
    g = te.Graph()
    p = g.dim("p", base_size=2)
    op = SimpleNamespace(inputs=[g.input(k, p, encoding="dense") for k in ("x", "v")], param=None, attrs={})
    axis = t.feature(p)
    labels = (t.B, t.P, axis)
    a, b = t.Input(labels, 0), t.Input(labels, 1)

    def pick(fn, k):
        return t.move(labels[:2], t.Gat(axis, None, k), t.co(fn, a, b))

    d = t.Defn(t.co("mul", pick("add", 0), pick("sub", 1)))
    nodes, wire, _ = scalar.program(op, d, carrier=True)
    evidence = blocks.sequence(blocks._range_evidence(op, nodes))
    level = core.ask(f"blocks.range 2 0 0 {evidence} {wire}")
    value = interpret(d, op, [torch.ones(1, 1, 2), torch.tensor([[[1., -1.]]])], None, None)
    assert value.item() == 2 ** int(level) == 4


@pytest.mark.parametrize("prune", [False, True])
@pytest.mark.parametrize("width", [2, 3])
def test_storage_not_just_nominal_feature_names_sets_the_cuts(width, prune):
    from tensor_engine.defn import blocks
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    s, p, j, r = [g.dim(k, base_size=n) for k, n in zip("spjr", (2, 2, 4, 3))]
    x = g.input("x", s, encoding="dense")
    w, u = g.linear(x, p, "W"), g.linear(x, p, "U")
    w.producer.attrs["parameter_shape"] = (g.dim("actualW", base_size=width), s)
    u.producer.attrs["parameter_shape"] = (g.dim("actualU", base_size=4-width), s)
    if prune:
        w, u = g.linear(x, p, "Wlive", shared="W"), g.linear(x, p, "Ulive", shared="U")
    v, z = g.linear(x, (p, r), "V"), g.linear(x, (p, r), "Z")
    a = g.concat([w, g.zero(u)], (j,), "A")
    b = g.concat([g.zero(v), z], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    model = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {}))
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1)
    value = model(None, inputs={"x": torch.ones(1, 1, 2)})[0][0]
    grad, = torch.autograd.grad(value.sum(), model.params["W__0"])
    assert grad.abs().sum() == (0 if width == 2 else 12)
    assert bool(blocks.guarded(g)) == (rules["W"].lr is None) == (width == 2)
    assert (blocks.UNRESOLVED in rules["W"].assumes) == (width == 3)


@pytest.mark.parametrize("unused", [False, True])
def test_an_actual_batch_or_feature_broadcast_cannot_keep_a_rendered_freeze(unused):
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    w = g.linear(x, p, "W")
    v, z = (g.input(k, (p, r), encoding="dense") for k in ("v", "z"))
    for tensor in (v, z):
        tensor.layout = ("batch", 1, *tensor.dims)
    a = g.concat([g.zero(w), w], (j,), "A")
    b = g.concat([v, g.zero(z)], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    if unused:
        for i, t0 in enumerate((a, b)):
            g.scale(t0, te.Mono(), f"unused{i}", base_factor=2.)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert rules["W"].lr is None
    model = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {}))

    def run(width, batch=2):
        return model(None, inputs={"x": torch.ones(2, 1, 2), "v": torch.ones(batch, 1, width, 3),
                                   "z": torch.ones(2, 1, 4-width, 3)})[0][0]

    assert not run(2).count_nonzero()
    for args in ((3,), (2, 1)):
        with pytest.raises(DerivationError, match="executed input shape"):
            run(*args)


def test_absence_of_a_candidate_is_part_of_the_exported_binding():
    from tensor_engine.defn import blocks
    g, _ = _mix()
    op = g.loss_inputs[0].producer
    a, b = op.inputs
    op.inputs = (a, g.input("initial", b.dims, encoding="dense"))
    g.loss(b, MSE)

    def coefficients():
        return te.parameterize(te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init")), te.ADAM)

    rules = coefficients()
    assert rules["W1"].eps == te.Mono() and not blocks.check_rules(g, rules)
    op.inputs = (a, b)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        blocks.check_rules(g, rules)
    assert coefficients()["W1"].eps == te.Mono.of(width=-1)


@pytest.mark.parametrize("ratio", [0.5, 1.])
def test_a_nonexpanding_ray_bound_is_not_a_license_to_shrink(ratio):
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    g, y = _two_blocks()
    g.loss(g.scale(y, te.Mono.of(width=-128), "gain"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert rules["W"].lr is None
    model = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {"width": ratio}, {}))

    def value():
        return model(None, inputs={"x": torch.ones(1, 1, 2)})[0][0]

    def groups(stock):
        return param_groups(model, .01, base_betas=(.9, .999), stock=stock,
                            optimizer=None if stock else te.ADAM)

    if ratio == 1:
        assert not value().count_nonzero()
        assert groups(True) == groups(False) == []
    else:
        for apply in (value, lambda: groups(True), lambda: groups(False)):
            with pytest.raises(DerivationError, match="executed gain"):
                apply()


@pytest.mark.parametrize("permuted", [False, True])
def test_sibling_volume_uses_the_current_physical_permutation(permuted):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    s, p, j, d = [g.dim(k, base_size=n) for k, n in zip("spjd", (2, 1, 2, 64))]
    x = g.input("x", s, encoding="dense")
    w, z = [g.linear(x, (p, d), k) for k in ("W", "Z")]
    a = g.concat([g.zero(w), w], (j, d), "A")
    b = g.concat([z, g.zero(z)], (j, d), "B")
    dead = g.mix(a, b, j, "y")
    v = g.input("v", (p, d), encoding="dense")
    moved = g.reshape(v, (p, d), "moved", order=(0, 1, 2, 3))
    big = g.offset(g.zero(moved), "big", value=1024.)
    g.loss(g.mul(dead, g.mix(moved, big, p, "o"), "result"), MSE)
    if permuted:
        moved.producer.attrs["order"] = (0, 1, 3, 2)
    ctx = SimpleNamespace(dtype=torch.float16, factor=lambda _: 1., size=lambda d: d.extent)
    vals = {k: torch.ones(1, 1, 1, 64, dtype=ctx.dtype, requires_grad=k == "W") for k in ("W", "Z", "v")}
    for op in g.ops:
        if op.output.name not in vals:
            xs = [vals[t.name] for t in op.inputs]
            vals[op.output.name] = primitives.of(op).defn(op).executes_as(xs, None, ctx)
    grad, = torch.autograd.grad(vals["result"].square().sum(), vals["W"])
    assert grad.isnan().all() if permuted else not grad.count_nonzero()
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rule.lr is None) == (not permuted)


def test_runtime_volume_witness_in_a_sibling_contraction():
    from tensor_engine.torch_model import GraphModel, Shape
    g, dead = _two_blocks()
    p, r = g.dims["p"], g.dims["r"]
    h = g.input("h", p, encoding="dense")
    v = g.input("v", (p, r), encoding="dense")
    big = g.offset(g.zero(v, "zero2"), "big", value=512.)
    g.loss(g.mul(dead, g.mix(h, big, p, "o"), "result"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert rules["W"].lr is None
    model = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {})).half()

    def value(n):
        return model(None, inputs={"x": torch.ones(1, 1, 2).half(), "h": torch.ones(1, 1, n).half(),
                                   "v": torch.ones(1, 1, n, 3).half()})[0][0]

    assert not value(2).count_nonzero()
    with pytest.raises(DerivationError, match="executed input shape"):
        value(128)


def test_nested_movement_counts_also_resolve_dimensions_by_name(monkeypatch):
    from dataclasses import replace
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, r, u, h = [g.dim(k, base_size=n) for k, n in zip("pjruh", (2, 4, 3, 2, 2))]
    x = g.linear(g.input("src", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    xx, xx0 = g.reshape(x, (p,), "xx"), g.reshape(x, (p,), "xx0")
    vv, vv0 = g.reshape(v, (p, r), "vv"), g.reshape(v, (p, r), "vv0")
    prim = primitives.of(xx.producer)
    original = prim.defn

    def resize(op):
        labels = original(op).out.labels
        axis = labels[2]
        width = h if op.output.name in ("xx0", "vv0") else u
        out = t.move(labels, t.Mod(axis, axis, extent=("add", width, 0)), t.Input(labels, 0))
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", resize)
    for tensor in g.tensors.values():
        tensor.layout = ("batch", 1, *tensor.dims)
    a = g.concat([xx, g.zero(xx0)], (j,), "A")
    b = g.concat([g.zero(vv0), vv], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    for n in (2, 3):
        g.dims.update(u=replace(u, base_size=n), h=replace(h, base_size=4-n))
        vals = {"W": torch.ones(1, 1, 2, requires_grad=True), "v": torch.ones(1, 1, 2, 3)}
        ctx = SimpleNamespace(dtype=torch.float32, factor=lambda _: 1., size=lambda d: g.dims[d.name].extent)
        for op in g.ops:
            if op.output.name not in vals:
                xs = [vals[z.name] for z in op.inputs]
                vals[op.output.name] = primitives.of(op).defn(op).executes_as(xs, None, ctx)
        grad, = torch.autograd.grad(vals["y"].sum(), vals["W"])
        rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
        assert (grad == (0 if n == 2 else 3)).all()  # two live indices each sum three columns
        assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rule.lr is None) == (n == 2)
        assert (blocks.UNRESOLVED in rule.assumes) == (n == 3)


def test_the_dimension_registry_controls_the_executed_cuts():
    from dataclasses import replace
    from tensor_engine.defn import blocks
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    s, p, q, j, r = [g.dim(k, base_size=n) for k, n in zip("spqjr", (2, 2, 2, 4, 3))]
    x = g.input("x", s, encoding="dense")
    w, u = g.linear(x, p, "W"), g.linear(x, q, "U")
    v, z = g.linear(x, (q, r), "V"), g.linear(x, (p, r), "Z")
    a = g.concat([w, g.zero(u)], (j,), "A")
    b = g.concat([g.zero(v), z], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)

    def gradient(d, rules):
        m = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {}))
        with torch.no_grad():
            for value in m.parameters():
                value.fill_(1.)
        y = m(None, inputs={"x": torch.ones(1, 1, 2)})[0][0]
        return torch.autograd.grad(y.sum(), m.params["W__0"])[0].abs().sum()

    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert rules["W"].lr is None and gradient(d, rules) == 0
    g.dims.update(p=replace(p, base_size=3), q=replace(q, base_size=1))
    with pytest.raises(DerivationError, match="concat evidence changed"):
        gradient(d, rules)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        te.parameterize(d, te.ADAM)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert gradient(d, rules) == 24 and rules["W"].lr is not None
    assert blocks.UNRESOLVED in rules["W"].assumes


def test_an_exported_freeze_does_not_survive_an_operand_swap():
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.assumptions import GRADIENT_CUT_PARAMETER, ZERO_PRODUCTS
    g, y = _two_blocks()
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    shape = Shape({k: d.base_size for k, d in g.dims.items()}, {}, {})
    model = GraphModel(g, d, rules, shape)

    def groups():
        return param_groups(model, 1e-3, 1e-8, optimizer=te.ADAM, base_betas=(0.9, 0.999))

    def value():
        return model(None, inputs={"x": torch.ones(1, 1, 2)})[0][0]

    assert ZERO_PRODUCTS in rules["W"].assumes and GRADIENT_CUT_PARAMETER not in rules["W"].assumes
    assert not value().count_nonzero() and not groups()
    join = g.tensors["A"].producer

    def direct():
        return model.execute(join, [torch.zeros(1, 1, 2), torch.ones(1, 1, 2)], 0)

    assert direct().tolist() == [[[0., 0., 1., 1.]]]
    join.inputs = join.inputs[::-1]
    for read in (value, direct, groups, lambda: GraphModel(g, d, rules, shape)):
        with pytest.raises(DerivationError, match="concat evidence changed"):
            read()
    assert te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"].lr == te.Mono()


def test_a_permanent_zero_is_neither_a_noise_source_nor_a_unit_witness():
    g, y = _two_blocks()
    for t0 in (g.dropout(y, name="drop"), g.tensors["W"], g.tensors["Z"]):
        g.loss(t0, MSE)
    d = te.derive_for(g, te.ADAM)
    assert init_reading(d).forward["drop"] is None
    for data in (d, init_reading(d)):
        assert data.noise.get("drop") is None
        assert "drop" not in data.noise_ratio()
    g.require_unit(y)
    with pytest.raises(DerivationError, match="an exact zero at init cannot have unit scale"):
        te.derive_for(g, te.ADAM)


@pytest.mark.parametrize("divisor", [0., 1.])
def test_gradient_cut_needs_the_entire_cotangent_path(divisor):
    from tensor_engine.onset import gradient_cut, gradient_free
    from tensor_engine.assumptions import ZERO_PRODUCTS
    g, y = _two_blocks()
    u = g.linear(g.tensors["x"], y.dims, "U")
    v = g.scale(u, te.Mono(), "v")
    v.producer.attrs.update(table_value=divisor, table_divide=True)
    product = g.mul(v, y, "product")
    for tensor in (g.tensors["W"], g.tensors["Z"], product):
        g.loss(tensor, MSE)
    ctx = SimpleNamespace(dtype=torch.float32, size=lambda d: d.extent, factor=lambda _: 1.)
    data = torch.ones(1, 1, 3, requires_grad=True)
    value = primitives.of(v.producer).defn(v.producer).executes_as([data], None, ctx)
    result = primitives.of(product.producer).defn(product.producer).executes_as(
        [value, torch.zeros_like(data)], None, ctx)
    grad, = torch.autograd.grad(result.sum(), data)
    assert (grad == 0).all() if divisor else grad.isnan().all()
    assert "U" not in gradient_cut(g)  # zero products require finite arithmetic, not just graph structure
    assert ("U" in gradient_free(g)) == bool(divisor)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["U"]
    assert (rule.lr is None) == bool(divisor)
    if divisor:
        assert ZERO_PRODUCTS in rule.assumes


def test_losing_the_last_pair_restores_the_consumer_premise():
    g, _ = _mix()
    d = te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init"))
    a, b = d.graph.loss_inputs[0].producer.inputs
    d.graph.loss_inputs[0].producer.inputs = (a, d.graph.input("plain", b.dims, encoding="dense"))
    d.graph.loss(b, MSE)
    e = init_reading(d)
    assert e.grad["W1"] == te.Mono()
    assert CONTRACTED_CONCAT_AXIS in e.param_stated["W1"]
    # Rebinding restores the diagnostic premises, not permission to export the old solve.
    with pytest.raises(DerivationError, match="concat evidence changed"):
        te.parameterize(e, te.ADAM)
    fresh = te.derive_for(d.graph, te.ADAM, d.assumptions)
    assert CONTRACTED_CONCAT_AXIS in te.parameterize(fresh, te.ADAM)["W1"].assumes


@pytest.mark.parametrize("change", ["new loss", "source", "no core"])
def test_a_frozen_parameter_requires_its_original_cut(monkeypatch, change):
    g, y = _two_blocks()
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    assert te.parameterize(d, te.ADAM)["W"].lr is None
    if change == "new loss":
        d.graph.loss(d.graph.tensors["W"], MSE)
    elif change == "source":
        g.loss(g.tensors["W"], MSE)
    else:
        monkeypatch.setattr(core, "_LIB", None)
    for run in (lambda: init_reading(d), lambda: orders(d, te.ADAM), lambda: te.parameterize(d, te.ADAM)):
        with pytest.raises(DerivationError, match="concat evidence changed"):
            run()


def test_a_callable_loss_does_not_need_to_be_hashable():
    from dataclasses import dataclass
    from tensor_engine.objectives import Objective

    @dataclass
    class Law:
        def __call__(self, y, targets):
            return y - targets

    g, y = _two_blocks(disjoint=False)
    g.loss(y, Objective(Law(), "mean", "mean", "mean"))
    d = te.derive_for(g, te.ADAM)
    assert orders(d, te.ADAM).grad[0]["W"] == d.grad["W"] == te.Mono()


def test_qualification_indexes_mismatched_join_consumers_once():
    from tensor_engine.defn import blocks

    class Tracked(list):
        visits = 0

        def __iter__(self):
            for op in list.__iter__(self):
                self.visits += 1
                yield op

    g = te.Graph()
    p, q, j, d = [g.dim(name, base_size=k) for name, k in zip("pqjd", (2, 3, 5, 4))]
    x = g.input("x", p, encoding="dense")
    for i in range(8):
        a = g.concat([g.linear(x, p, f"W{i}"), g.linear(x, q, f"U{i}")], (j,), f"A{i}")
        b = g.concat([g.linear(x, (q, d), f"Z{i}"), g.linear(x, (p, d), f"T{i}")], (j, d), f"B{i}")
        g.loss(g.mix(a, b, j, f"out{i}"), MSE)
    g.ops = Tracked(g.ops)
    from tensor_engine.defn.memo import reading
    with reading():
        joins = blocks.joins(g)
        assert not blocks.peers(g)
        g.ops.visits = 0
        e = SimpleNamespace(graph=g, params=g.params, stated=(), param_stated={})
        solve._state_upstream_premises(e, None, uses=joins)
        assert g.ops.visits == 2 * len(g.ops)
        assert all(CONTRACTED_CONCAT_AXIS in e.param_stated[p] for p in g.params)
        e.grad = dict.fromkeys(g.tensors, te.Mono())
        e.assumptions = Assumptions(gradient_scale="training")
        g.ops.visits = 0
        assert not solve._concat_consumers(e, te.ADAM, {})
        assert g.ops.visits <= 3 * len(g.ops)


def test_conditional_freezes_and_unreached_parameters_survive_phase_views():
    from tensor_engine.assumptions import ZERO_PRODUCTS
    from tensor_engine import certificate
    g, y = _two_blocks()
    g.loss(y, MSE)
    g.linear(g.tensors["x"], g.dims["p"], "unused")
    d = te.derive_for(g, te.ADAM)
    e = init_reading(d)
    old, new = (te.parameterize(view, te.ADAM) for view in (d, e))
    assert new.keys() == old.keys() == {"W", "Z", "unused"}
    assert e.unreached == {"unused"}
    assert {p: new[p].status for p in new} == {p: old[p].status for p in old}
    for view in (d, e):
        assert ZERO_PRODUCTS in view.stated
        assert any(certificate.token(ZERO_PRODUCTS.name) in line for line in certificate._premise_lines(view))
        for p in ("W", "Z"):
            assert ZERO_PRODUCTS in view.unstepped[p] and ZERO_PRODUCTS in new[p].assumes
    e.graph.loss(e.graph.tensors["W"], MSE)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        te.parameterize(e, te.ADAM)


def test_overflowing_reciprocal_does_not_prove_a_cut():
    from tensor_engine.defn import blocks
    g, y = _two_blocks(invalid=True)
    bad = g.tensors["bad"].producer
    bad.attrs["table_value"] = 1e-5
    g.loss(y, MSE)
    ctx = SimpleNamespace(dtype=torch.float16, size=lambda d: d.extent, factor=lambda _: 1.)
    z = torch.ones(1, 1, 2, 3, dtype=ctx.dtype, requires_grad=True)
    w = torch.ones(1, 1, 2, dtype=ctx.dtype, requires_grad=True)
    b = primitives.of(bad).defn(bad).executes_as([z], None, ctx)
    inputs = [torch.cat([torch.zeros_like(w), w], 2), torch.cat([b, torch.zeros_like(b)], 2)]
    out = primitives.of(y.producer).defn(y.producer).executes_as(inputs, None, ctx)
    assert out.isnan().all() and all(v.isnan().all() for v in torch.autograd.grad(out.square().sum(), (w, z)))
    assert not blocks.guarded(g) and not te.derive_for(g, te.ADAM).unstepped


def test_a_hidden_table_entry_is_not_a_display_string_cache_key():
    from tensor_engine.defn import blocks
    g, y = _two_blocks(invalid=True)
    g.tensors["bad"].producer.attrs["table_value"] = torch.ones(1, 200, 2, 3)
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    table = d.graph.tensors["bad"].producer.attrs["table_value"]
    with rule_memo.scope():
        assert blocks.boundary(d.graph) == d.block_boundary
        before = repr(table)
        table[0, 100, 0, 0] = 0
        assert repr(table) == before
        with pytest.raises(DerivationError, match="concat evidence changed"):
            te.parameterize(d, te.ADAM)


def test_a_shared_attr_extent_is_preserved_and_never_pretty_printed_for_caching():
    from tensor_engine.defn import blocks

    class Counted(int):
        hits = 0

        def __repr__(self):
            Counted.hits += 1
            return super().__repr__()

    g, _ = _mix()
    size = Counted(1)
    for _ in range(12):
        size = ("add", size, size)
    # The evidence and the current source must agree; conflicting placements now refuse.
    source = g.tensors["Wx"]
    source.layout = ("batch", size, *source.dims)
    for name in ("W0", "W1"):
        x = g.tensors[name]
        x.producer.attrs["physical_shape"] = ("batch", size, *x.dims)
        _, a, b = x.physical_layout[1]
        assert a is b
    with rule_memo.scope():
        assert blocks.peers(g)
        Counted.hits = 0
        hash(blocks.boundary(g))
        assert not Counted.hits


def test_table_changes_refresh_pre_solve_freezes_in_the_same_scope():
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g, y = _two_blocks(invalid=True)
    table = torch.zeros(1, 1, 2, 3)
    g.tensors["bad"].producer.attrs.update(table_value=table, table_divide=False)
    join = g.tensors["A"].producer
    join.inputs = join.inputs[::-1]
    g.loss(y, MSE)

    def coefficients():
        d = te.derive_for(g, te.ADAM)
        rules = te.parameterize(d, te.ADAM)
        return d.grad["W"], rules["W"].lr, rules["Z"].lr

    with rule_memo.scope():
        assert coefficients() == (None, None, None)
        table.fill_(1)
        assert not gradient_free(g) and "y" not in blocks.permanent(g)
        changed = coefficients()
    assert changed == coefficients() == (te.Mono(),) * 3


@pytest.mark.parametrize("stride", [0, 5])
def test_one_element_tables_need_not_have_unit_stride(stride):
    g, y = _two_blocks(invalid=True)
    g.tensors["bad"].producer.attrs["table_value"] = torch.ones(5).as_strided((1,), (stride,))
    g.loss(y, MSE)
    rules = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)
    assert rules["W"].lr == rules["Z"].lr == te.Mono()


def test_a_paired_component_cannot_override_an_outside_domain_refusal():
    from tests.joint_router import EMPIRICAL_RAY, joint_router
    g = joint_router(free=True).along(EMPIRICAL_RAY)
    p, j, r = [g.dim("extra_" + n, base_size=k) for n, k in zip("pjr", (2, 4, 3))]
    x = g.input("extra_x", p, encoding="dense")
    v = g.input("extra_v", (p, r), encoding="dense")
    a = g.concat([x, x], (j,), "A")
    b = g.concat([v, v], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    d = te.derive_for(g, te.MUON)
    rules = te.parameterize(d, te.MUON)
    assert rules.keys() == g.params.keys()
    assert all(rule.refused == (d.outside_domain.reason,) for rule in rules.values())
    result = init_reading(d, d.assumptions.gradient_scale)
    assert result is d and te.parameterize(result, te.MUON)["embed"].refused == rules["embed"].refused


@pytest.mark.parametrize("gain", [1., 1000.])
def test_shared_support_requires_a_finite_carrier_even_without_an_exclusive_adjoint(gain):
    from tensor_engine.assumptions import ZERO_PRODUCTS
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    w = g.linear(x, p, "W")
    a = g.concat([g.zero(w), w], (j,), "A")
    z = g.linear(x, (p, r), "Z")
    big = z
    data = torch.ones(1, 1, 2, 3, dtype=torch.float16)
    ctx = SimpleNamespace(dtype=data.dtype, factor=lambda _: 1., size=lambda d: d.extent)
    for i in range(2):
        big = g.scale(big, te.Mono(), f"tab{i}")
        big.producer.attrs.update(table_value=gain)
        data = primitives.of(big.producer).defn(big.producer).executes_as([data], None, ctx)
    b = g.concat([big, g.zero(z)], (j, r), "B")
    y = g.mix(a, b, j, "y")
    inputs = [torch.tensor([[[0., 0., 1., 1.]]], dtype=data.dtype), torch.cat([data, torch.zeros_like(data)], 2)]
    out = primitives.of(y.producer).defn(y.producer).executes_as(inputs, None, ctx)
    v = g.input("v", r, encoding="dense")
    g.loss(g.linear(g.add(y, g.scale(v, te.Mono.of(width=-1)), "u"), p, "head"), MSE)
    for tensor in (w, z, a, b):
        g.loss(tensor, MSE)
    d = te.derive_for(g, te.ADAM)
    head = te.parameterize(d, te.ADAM)["head"]
    if gain == 1.:
        assert not out.count_nonzero() and "y" in blocks.permanent(g)
        assert head.init_std == te.Mono.of(width=1) and ZERO_PRODUCTS in head.assumes
    else:
        assert out.isnan().all() and "y" not in blocks.permanent(g)
        assert blocks.UNRESOLVED in head.assumes and head.init_std == te.Mono()


def test_the_native_domain_query_handles_a_wide_partition():
    from tensor_engine.defn import blocks
    g = te.Graph()
    n = 256  # the public scalar protocol's countLimit on the backward zero flags
    p, j, r = [g.dim(name, base_size=k) for name, k in zip("pjr", (2, 2*n, 3))]
    x = g.input("x", p, encoding="dense")
    v = g.input("v", (p, r), encoding="dense")
    a = g.concat([x]*n, (j,), "A")
    b = g.concat([v]*n, (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    assert blocks.guarded(g) == {a.producer: b.producer, b.producer: a.producer}
    # The native domain wire has no zero flags; test larger arity and nonsequential input numbering.
    from tensor_engine.defn import scalar
    axis, piece = t.feature(j), t.feature(p)
    n = 1024
    wide = t.move((t.B, t.P, axis), t.Cat(axis, (piece,) * n),
                  *(t.Input((t.B, t.P, piece), i) for i in reversed(range(n))))
    _, wire, _ = scalar.program(SimpleNamespace(inputs=[x]*n), t.Defn(wide))
    assert core.ask(f"blocks.real 0 {wire}") == "true"


def test_support_checks_the_divisor_before_and_after_dtype_rounding():
    from tensor_engine.defn import blocks
    g, y = _two_blocks(invalid=True)
    bad = g.tensors["bad"].producer
    bad.attrs["table_value"] = 0.9999
    g.loss(y, MSE)
    assert torch.tensor(.9999, dtype=torch.float16) == 1
    ctx = SimpleNamespace(dtype=torch.float32, size=lambda d: d.extent, factor=lambda _: 1.)
    z = torch.full((1, 1, 2, 3), torch.finfo(ctx.dtype).max, requires_grad=True)
    w = torch.ones(1, 1, 2, requires_grad=True)
    b = primitives.of(bad).defn(bad).executes_as([z], None, ctx)
    inputs = [torch.cat([torch.zeros_like(w), w], 2), torch.cat([b, torch.zeros_like(b)], 2)]
    out = primitives.of(y.producer).defn(y.producer).executes_as(inputs, None, ctx)
    assert out.isnan().all() and all(v.isnan().all() for v in torch.autograd.grad(out.square().sum(), (w, z)))
    assert not blocks.guarded(g) and not te.derive_for(g, te.ADAM).unstepped


def test_a_phase_view_is_not_a_new_solve_on_changed_evidence():
    g, y = _two_blocks()
    v = g.input("v", y.dims, encoding="dense")
    small = g.scale(v, te.Mono.of(width=-1), "small")
    g.loss(g.linear(g.add(y, small, "u"), g.dims["s"], "head"), MSE)
    for name in ("W", "Z"):
        g.loss(g.tensors[name], MSE)
    d = te.derive_for(g, te.ADAM)
    assert te.parameterize(d, te.ADAM)["head"].init_std == te.Mono.of(width=1)
    a = d.graph.tensors["A"].producer
    a.inputs = a.inputs[::-1]
    diagnostic = init_reading(d)
    assert diagnostic.forward["u"] == te.Mono()
    for view in (d, diagnostic, init_reading(diagnostic)):
        with pytest.raises(DerivationError, match="concat evidence changed"):
            te.parameterize(view, te.ADAM)
    assert te.parameterize(te.derive_for(d.graph, te.ADAM), te.ADAM)["head"].init_std == te.Mono()


@pytest.mark.parametrize("collection", ["unit_tensors", "return_inputs"])
def test_warm_and_cold_exports_reject_a_changed_graph_boundary(collection):
    from tensor_engine.defn import blocks
    g, y = _two_blocks()
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    with rule_memo.scope():
        assert blocks.boundary(d.graph) == d.block_boundary
        if collection == "unit_tensors":
            d.graph.require_unit(d.graph.tensors["y"])
        else:
            d.graph.return_inputs.append(d.graph.tensors["W"])
        with pytest.raises(DerivationError, match="concat evidence changed"):
            te.parameterize(d, te.ADAM)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        te.parameterize(d, te.ADAM)


def test_torch_is_not_required_for_symbolic_block_derivation(monkeypatch):
    from tensor_engine.defn import blocks
    import sys
    monkeypatch.setitem(sys.modules, "torch", None)
    with rule_memo.scope(fresh=True):
        g, y = _two_blocks()
        g.loss(y, MSE)
        assert not blocks.guarded(g)
        assert onset(g, strict=False).nonzero["y"] == 0
        d = te.derive_for(g, te.ADAM)
        assert not d.issues and blocks.DOMAIN in te.parameterize(d, te.ADAM)["W"].assumes


def test_table_checks_are_per_sweep_not_per_unit_requirement():
    from tensor_engine.defn import blocks, memo
    from unittest.mock import patch

    def visits(count):
        g = te.Graph()
        p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (2, 4, 3))]
        x = g.input("x", p, encoding="dense")
        v = g.input("v", (p, r), encoding="dense")
        a = g.concat([g.zero(x), x], (j,), "A")
        b = g.concat([v, g.zero(v)], (j, r), "B")
        y = g.mix(a, b, j, "y")
        for i in range(count):
            y = g.scale(y, te.Mono(), str(i))
            y.producer.attrs.update(table_value=torch.ones(1, 1, 3))
            g.require_unit(y)
        g.loss(y, MSE)
        with rule_memo.scope():
            assert blocks.guarded(g)
            with patch.object(memo, "table_key", wraps=memo.table_key) as read:
                ctx, *_ = solve._sweep(g, {}, te.Assumptions(), {})
                assert any("exactly zero, not unit" in issue for issue in ctx.issues)
                return read.call_count

    few = visits(4)
    assert few and visits(16) == 4 * few


@pytest.mark.parametrize("runtime", [False, True])
def test_table_broadcast_can_move_a_nominally_matching_cut(runtime):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (1, 2, 3))]
    x = g.linear(g.input("src", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    left = g.scale(x, te.Mono(), "wideW")
    left.producer.attrs.update(table_value=torch.ones(1, 1, 2))
    right = g.scale(v, te.Mono(), "wideV")
    right.producer.attrs.update(table_value=torch.ones(1, 1, 2, 3))
    if runtime:
        for tensor, shape in ((left, (1, 1, 2)), (right, (1, 1, 2, 3))):
            tensor.producer.attrs.update(table_value=torch.ones(1, 1, 1, *shape[3:]),
                                         table_selection=(("expand", shape),))
    a = g.concat([left, g.zero(x)], (j,), "A")
    b = g.concat([g.zero(v), right], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    vals = {"W": torch.ones(1, 1, 1, requires_grad=True), "v": torch.ones(1, 1, 1, 3)}
    output, grad = _executed_reader(g, vals)
    assert torch.all(output == 1) and grad.item() == 3  # executed cuts [2,1] vs [1,2]
    assert not blocks.peers(g) and "W" not in gradient_free(g)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert blocks.UNRESOLVED in rule.assumes and rule.lr == te.Mono()


def test_large_table_evidence_is_stack_safe():
    import subprocess
    import sys
    script = """
from tests.test_concat_adjoint import _two_blocks, torch, MSE
from tensor_engine.onset import gradient_free
g, y = _two_blocks(invalid=True)
g.tensors['bad'].producer.attrs.update(table_value=torch.ones(1, 32768, 2, 3), table_divide=False)
g.loss(y, MSE)
assert not gradient_free(g)  # no witness of the matching position extent
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_one_table_is_serialized_once_per_shared_reading():
    from unittest.mock import patch
    from tensor_engine.defn import blocks
    g, y = _two_blocks()
    table = torch.ones(1, 1, 3)
    for i in range(12):
        y = g.scale(y, te.Mono(), f"tab{i}")
        y.producer.attrs.update(table_value=table)
    g.loss(y, MSE)
    from tensor_engine.defn import bounds
    with rule_memo.scope(), patch.object(core, "ask", wraps=core.ask) as query, patch.object(
            bounds, "_extrema", wraps=bounds._extrema) as extrema:
        assert blocks.guarded(g)
    assert sum(c.args[0] is table for c in extrema.call_args_list) == 1
    requests = [c.args[0] for c in query.call_args_list]
    assert [int(r.split()[1]) for r in requests if r.startswith("blocks.tableValues ")] == [table.numel()]
    assert all(int(r.split()[1]) == 1 for r in requests if r.startswith("blocks.real "))


def test_a_scale_reread_cannot_revalidate_an_obsolete_freeze(monkeypatch):
    from tensor_engine.readings import reading
    from tensor_engine.assumptions import ZERO_PRODUCTS
    g, y = _two_blocks()
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    from tensor_engine import certificate
    e = reading(d, d.scales)
    assert ZERO_PRODUCTS in e.stated and ZERO_PRODUCTS in e.param_stated["W"]
    assert any(certificate.token(ZERO_PRODUCTS.name) in line for line in certificate._premise_lines(e))
    assert ZERO_PRODUCTS in te.parameterize(e, te.ADAM)["W"].assumes
    with monkeypatch.context() as patch:
        patch.setattr(core, "_LIB", None)
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            reading(d, d.scales)
    d.graph.loss(d.graph.tensors["W"], MSE)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        reading(d, d.scales)


@pytest.mark.parametrize("delayed", [True, False])
def test_phase_reports_do_not_replace_the_optimizer_solution(delayed):
    from tensor_engine.readings import reading
    g, _ = _mix()
    g.loss(g.zero(g.tensors["W0"]), MSE)
    d = te.derive_for(g, te.ADAM, Assumptions(gradient_scale="init"),
                      init={"V1": "zero"} if delayed else None)
    for view in (init_reading(d), reading(d, d.scales)):
        expected = te.parameterize(d, te.ADAM)["W1"]
        actual = te.parameterize(view, te.ADAM)["W1"]
        assert (actual.lr, actual.eps) == (expected.lr, expected.eps)
        for opt in (te.SGD, te.MUON, te.SHAMPOO2):
            with pytest.raises(ValueError) as original:
                te.parameterize(d, opt)
            with pytest.raises(ValueError) as attempt:
                te.parameterize(view, opt)
            assert str(attempt.value) == str(original.value)


def test_table_signs_are_shared_only_within_one_pass():
    from tensor_engine.onset import gradient_free
    g, y = _two_blocks(invalid=True)
    table = torch.zeros(1, 1, 2, 3)
    bad = g.tensors["bad"].producer
    bad.attrs.update(table_value=table, table_divide=False)
    a = g.tensors["A"].producer
    a.inputs = a.inputs[::-1]
    other = g.scale(g.tensors["Z"], te.Mono(), "other").producer
    other.attrs.update(table_value=table)
    g.loss(y, MSE)
    with rule_memo.scope():
        assert primitives.of(other).forward_zero(other, [False], None)
        table.fill_(1)
        assert not primitives.of(bad).forward_zero(bad, [False], None)
        assert not gradient_free(g)
    assert not gradient_free(g)


@pytest.mark.parametrize("edit", ["core", "loss"])
def test_outer_reading_caches_require_valid_evidence(monkeypatch, edit):
    from tensor_engine.bounds import _independent
    from tensor_engine.validate import first_step_reading
    g, _ = _mix()
    d = te.derive_for(g, te.ADAM)
    assert first_step_reading(d, te.ADAM)[1].grad["W1"] == _independent(d, ()).grad["W1"] == te.Mono.of(width=-1)
    if edit == "core":
        monkeypatch.setattr(core, "_LIB", None)
    else:
        d.graph.loss(d.graph.tensors["mix_0"], MSE)
    for cold in (False, True):
        if cold:
            d.orders_memo.clear()
        with pytest.raises(DerivationError):
            first_step_reading(d, te.ADAM)
        assert isinstance(_independent(d, ()), DerivationError)


def test_reader_label_keys_do_not_unfold_the_extent_tree():
    from dataclasses import replace
    from tensor_engine.defn import blocks

    class Counted(int):
        hits = 0

        def __hash__(self):
            Counted.hits += 1
            return super().__hash__()

    def position():
        size = Counted(1)
        for _ in range(12):
            size = ("add", size, size)
        return replace(t.P, extent=size)

    g, y = _two_blocks(False)
    op = y.producer
    original = primitives.of(op).defn(op)
    a, b = [t.Input((t.B, position(), *n.labels[2:]), n.index)
            for n in t.walk(original.out) if isinstance(n, t.Input)]
    d = t.Defn(t.ein((t.B, position(), *original.out.labels[2:]), a, b))
    joins = [(x.producer, blocks._join(x.producer)) for x in op.inputs]
    assert blocks._pair(op, d, 0, joins) == "true"
    assert Counted.hits < 3 * 12


@pytest.mark.parametrize("divide", [False, True])
def test_a_standalone_read_revalidates_its_own_table(divide):
    from tensor_engine.onset import gradient_free
    g, y = _two_blocks(invalid=True)
    table = torch.zeros(1, 1, 2, 3)
    bad = g.tensors["bad"].producer
    bad.attrs.update(table_value=table, table_divide=divide)
    g.loss(y, MSE)

    def flags():
        prim = primitives.of(bad)
        return (prim.forward_zero(bad, [False], None), prim.divisor_nonzero(bad, [False]),
                prim.backward_zero(bad, [False], None)[0][0])

    with rule_memo.scope():
        assert flags() == (not divide, not divide, not divide)
        table.fill_(1)
        assert flags() == (False, True, False)
        table.zero_()
        gradient_free(g)
        warm = flags()
    assert warm == flags() == (not divide, not divide, not divide)


def test_a_scalar_read_before_the_first_plan_also_watches_its_table():
    g, y = _two_blocks(invalid=True)
    table = torch.zeros(1, 1, 2, 3)
    bad = g.tensors["bad"].producer
    bad.attrs.update(table_value=table, table_divide=False)
    a = g.tensors["A"].producer
    a.inputs = a.inputs[::-1]
    g.loss(y, MSE)

    def rates():
        rules = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)
        return rules["W"].lr, rules["Z"].lr

    with rule_memo.scope():
        assert primitives.of(bad).forward_zero(bad, [False], None)
        table.fill_(1)
        warm = rates()
    assert warm == rates() == (te.Mono(), te.Mono())


@pytest.mark.parametrize("disjoint", [False, True])
@pytest.mark.parametrize("backward", [False, True])
def test_siblings_sharing_only_a_source_do_not_import_block_masks(backward, disjoint):
    from tensor_engine.assumptions import ZERO_PRODUCTS

    def head(with_mix):
        g, y = _two_blocks(disjoint=disjoint)
        x = g.tensors["x"]
        if with_mix:
            g.loss(y, MSE)
        small = te.Mono.of(width=-1)
        if backward:
            w = g.linear(x, g.dims["r"], "head")
            g.loss(g.scale(w, small), MSE)
            g.loss(g.mul(w, g.zero(w), "silent"), MSE)
        else:
            u = g.add(g.mul(x, g.zero(x), "silent"), g.scale(x, small), "u")
            g.loss(g.linear(u, g.dims["r"], "head"), MSE)
        d = te.derive_for(g, te.ADAM)
        rule = te.parameterize(d, te.ADAM)["head"]
        assert ZERO_PRODUCTS not in rule.assumes
        return d.grad["head"], rule.init_std, rule.eps

    assert head(True) == head(False)


@pytest.mark.parametrize("edit", ["core", "rewire"])
def test_ray_and_rendered_rules_reject_the_same_stale_evidence(monkeypatch, edit):
    from tensor_engine.parameterization import refusal
    from tensor_engine.sde import Undetermined
    g, y = _two_blocks()
    v = g.input("v", y.dims, encoding="dense")
    small = g.scale(v, te.Mono.of(width=-1), "small")
    g.loss(g.linear(g.add(y, small, "u"), g.dims["s"], "head"), MSE)
    for name in ("W", "Z"):
        g.loss(g.tensors[name], MSE)
    d = te.derive_for(g, te.ADAM)
    ray = {"width": 1}
    assert d.exponent_at("sigma", "head", ray) == d.rules_along(ray)["sigma[head]"] == 1
    if edit == "core":
        monkeypatch.setattr(core, "_LIB", None)
    else:
        a = d.graph.tensors["A"].producer
        a.inputs = a.inputs[::-1]
    for view in (d, init_reading(d)):
        why = refusal(view, te.ADAM)
        assert isinstance(why, DerivationError)
        for result in (view.rules_along(ray), view.exponent_at("sigma", "head", ray)):
            assert isinstance(result, Undetermined) and result.reason == str(why)
        with pytest.raises(DerivationError) as raised:
            te.parameterize(view, te.ADAM)
        assert str(raised.value) == str(why)


@pytest.mark.parametrize("scoped", [False, True])
def test_overlapping_label_roots_share_their_structural_keys(scoped):
    from contextlib import nullcontext
    from dataclasses import replace

    class Counted(int):
        hits = 0

        def __hash__(self):
            Counted.hits += 1
            return super().__hash__()

    def chain(n):
        size = Counted(1)
        labels = []
        with rule_memo.scope() if scoped else nullcontext():
            for i in range(n):
                size = ("add", size, Counted(i + 1))
                labels.append(replace(t.P, extent=size))
        return labels

    roots = chain(64)
    assert len(set(map(hash, roots))) == len(roots)
    assert Counted.hits < 6 * len(roots)
    assert all(v._extent.value[1] is u._extent.value for u, v in zip(roots, roots[1:]))
    other = chain(64)
    Counted.hits = 0
    assert roots == other
    assert Counted.hits <= len(roots)  # comparing roots from distinct scopes must not revisit prefixes


def test_phase_projection_does_not_repeat_the_zero_limit():
    g, _ = _mix()
    d = te.derive_for(g, te.ADAM, init={"V1": "zero"})
    phase = init_reading(d)
    again = init_reading(phase)
    assert phase.scales == again.scales and phase.grad == again.grad


def test_a_nested_cat_cannot_pass_its_declared_width_off_as_its_actual_total():
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    s, p, j, r = [g.dim(n, base_size=k) for n, k in zip("spjr", (1, 1, 3, 3))]
    x = g.linear(g.input("src", s, encoding="dense"), s, "W")
    v = g.input("v", (s, r), encoding="dense")
    x = g.slice(x, (s,), "first", position_index=(1, [0]))
    v = g.slice(v, (s, r), "second", position_index=(1, [0]))
    xx, vv = g.concat([x, x], (p,), "xx"), g.concat([v, v], (p, r), "vv")
    a = g.concat([xx, g.zero(x)], (j,), "A")
    b = g.concat([g.zero(v), vv], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    vals = {"W": torch.ones(1, 1, 1, requires_grad=True), "v": torch.ones(1, 1, 1, 3)}
    output, grad = _executed_reader(g, vals)
    assert torch.all(output == 1) and grad.item() == 3
    assert not blocks.peers(g) and "W" not in gradient_free(g)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert blocks.UNRESOLVED in rule.assumes and rule.lr == te.Mono()


def test_a_phase_view_keeps_the_solved_mixed_ray_domain():
    from tests.joint_router import EMPIRICAL_RAY, joint_router
    from tensor_engine.sde import Undetermined
    g = joint_router(free=True)
    p, j, r = [g.dim("extra_" + n, base_size=k) for n, k in zip("pjr", (2, 4, 3))]
    x = g.input("extra_x", p, encoding="dense")
    v = g.input("extra_v", (p, r), encoding="dense")
    a = g.concat([g.zero(x), x], (j,), "A")
    b = g.concat([v, v], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    d = te.derive_for(g, te.MUON, Assumptions(gradient_scale="init"))
    why = d.ray_refusal(EMPIRICAL_RAY)
    assert isinstance(why, Undetermined)
    phase = init_reading(d, d.assumptions.gradient_scale)
    assert phase.exponent_at("sigma", "embed", EMPIRICAL_RAY) == phase.rules_along(EMPIRICAL_RAY) == why
    assert phase.face_readings is d.face_readings


def test_runtime_executes_the_same_reader_program_it_validates(monkeypatch):
    from tensor_engine.defn.memo import term_for
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks()
    g.loss(y, MSE)
    prim = primitives.of(y.producer)
    original, shift = prim.defn, 0

    def reader(op):
        d = original(op)
        if not shift:
            return d
        product, gain = d.out.args
        a, b = product.args
        axis = b.labels[2]
        value = t.move(b.labels, t.Mod(axis, axis, shift), b)
        out = t.co("mul", t.ein(product.labels, a, value), gain)
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", reader)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    model = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {}))
    assert rules["W"].lr is None
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1)
    with rule_memo.scope():
        shift = 2
        term_for(prim, y.producer)
        shift = 0
        out = model(None, inputs={"x": torch.ones(1, 1, 2)})[0][0]
        grad, = torch.autograd.grad(out.sum(), model.params["W__0"])
        assert not out.count_nonzero() and not grad.count_nonzero()


def test_a_stable_factory_can_change_the_index_program(monkeypatch):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g, y = _two_blocks()
    g.loss(y, MSE)
    prim = primitives.of(y.producer)
    original, shift = prim.defn, 0

    def reader(op):
        d = original(op)
        if not shift:
            return d
        product, gain = d.out.args
        a, b = product.args
        axis = b.labels[2]
        value = t.move(b.labels, t.Mod(axis, axis, shift), b)
        return t.Defn(t.co("mul", t.ein(product.labels, a, value), gain))

    monkeypatch.setattr(prim, "defn", reader)
    d = te.derive_for(g, te.ADAM)
    assert te.parameterize(d, te.ADAM)["W"].lr is None
    from tensor_engine import certificate
    with rule_memo.scope():
        from tensor_engine.onset import copies_at_init

        def copies():
            zero, tied = copies_at_init(g, frozenset()).states[0]
            return zero["y"], tied["y"]

        assert copies() == (True, {0})
        assert blocks.boundary(g) == d.source_block_boundary
        assert blocks.MOMENTS in solve.forward_premises(d, "y")
        assert certificate._premise_lines(d)
        assert gradient_free(g) == {"W", "Z"} and onset(g, strict=False).update["W"] is None
        shift = 2
        assert not blocks.peers(g) and "y" not in blocks.permanent(g)
        assert copies() == (False, set())
        current = solve.forward_premises(d, "y")
        assert blocks.UNRESOLVED in current and blocks.MOMENTS not in current
        with pytest.raises(DerivationError, match="concat evidence changed"):
            certificate._premise_lines(d)
        assert blocks.UNRESOLVED in measurable.stated(g.tensors["A"].producer, measurable.analyse(g))
        assert not gradient_free(g) and onset(g, strict=False).update["W"] == 1
        assert not te.derive_for(g, te.ADAM).unstepped
        w = torch.tensor([[[0., 0., 1., 1.]]], requires_grad=True)
        b = torch.tensor([[[[1.]*3, [1.]*3, [0.]*3, [0.]*3]]])
        ctx = SimpleNamespace(factor=lambda _: 1., dtype=torch.float32)
        out = interpret(reader(y.producer), y.producer, [w, b], None, ctx)
        assert torch.autograd.grad(out.sum(), w)[0].tolist() == [[[0., 0., 3., 3.]]]
        with pytest.raises(DerivationError, match="concat evidence changed"):
            te.parameterize(d, te.ADAM)
    assert copies() == (False, set())
    assert te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"].lr == te.Mono()
    shift = 0
    graph, _ = _mix()
    d = te.derive_for(graph, te.ADAM)
    with rule_memo.scope():
        assert init_reading(d).grad["W1"] == orders(d, te.ADAM).grad[0]["W1"] == te.Mono.of(width=-1)
        shift = 2
        assert init_reading(d).grad["W1"] == orders(d, te.ADAM).grad[0]["W1"] == te.Mono()


def test_public_premise_and_peer_reads_recheck_table_edits_immediately():
    from tensor_engine.defn import blocks
    g, y = _two_blocks(invalid=True)
    g.loss(y, MSE)
    table = torch.ones(1, 1, 2, 3)
    g.tensors["bad"].producer.attrs.update(table_value=table, table_divide=False)
    join = g.tensors["A"].producer
    with rule_memo.scope():
        facts = measurable.analyse(g)
        from tensor_engine.assumptions import ZERO_PRODUCTS
        assert ZERO_PRODUCTS in measurable.stated(join, facts)
        table.fill_(1000)
        assert blocks.DOMAIN in measurable.stated(join, facts)
        table.resize_(1, 1, 2, 3, 1).fill_(1)
        assert not blocks.peers(g)
        assert blocks.UNRESOLVED in measurable.stated(join, facts)


def test_unavailable_table_placement_cannot_enable_pairing(monkeypatch):
    from tensor_engine.defn import blocks
    import sys
    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (1, 2, 3))]
    x = g.linear(g.input("src", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    left = g.offset(x, "wideW", table="wide")
    left.producer.attrs.update(table_value=[1., 1.])
    right = g.offset(v, "wideV", table="big")
    right.producer.attrs.update(table_value=[[1., 1., 1.], [1., 1., 1.]])
    a = g.concat([left, g.zero(x)], (j,), "A")
    b = g.concat([g.zero(v), right], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    vals = {"W": torch.ones(1, 1, 1, requires_grad=True), "v": torch.ones(1, 1, 1, 3)}
    output, grad = _executed_reader(g, vals)
    assert torch.all(output == 4) and grad.item() == 6
    with rule_memo.scope():
        for lib in (torch, None):
            monkeypatch.setitem(sys.modules, "torch", lib)
            assert not blocks.peers(g)
            op = a.producer
            assert {REPRESENTATIVE_SELECTION, INPUT_PROPORTIONAL_UPDATE, blocks.UNRESOLVED} <= set(
                blocks.stated(g, op, primitives.of(op).stated(op)))


def test_losing_the_carrier_guard_invalidates_export_without_losing_the_core(monkeypatch):
    import sys
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g, y = _two_blocks()
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    with rule_memo.scope():
        assert blocks.guarded(g) and gradient_free(g) == {"W", "Z"}
        monkeypatch.setitem(sys.modules, "torch", None)
        assert core.available() and not blocks.guarded(g) and not gradient_free(g)
        with pytest.raises(DerivationError, match="concat evidence changed"):
            te.parameterize(d, te.ADAM)
    with pytest.raises(DerivationError, match="concat evidence changed"):
        te.parameterize(d, te.ADAM)


def test_a_full_rise_pass_checks_each_distinct_table_once():
    from tensor_engine.defn import blocks, memo
    from unittest.mock import patch
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    v = g.input("v", (p, r), encoding="dense")
    tables = []
    for i in range(8):
        k = g.scale(v, te.Mono(), f"t{i}")
        tables.append(torch.ones(1, 1, 2, 3))
        k.producer.attrs.update(table_value=tables[-1])
        a = g.concat([x, x], (j,), f"A{i}")
        b = g.concat([k, k], (j, r), f"B{i}")
        g.loss(g.mix(a, b, j, f"y{i}"), MSE)
    with rule_memo.scope():
        assert blocks.guarded(g)
        with patch.object(memo, "table_key", wraps=memo.table_key) as read:
            solve._rises(g, SimpleNamespace(assumptions=Assumptions()), te.ADAM, {})
        assert [id(c.args[0].value) for c in read.call_args_list] == list(map(id, tables))


def test_a_shared_radix_substitution_preserves_the_extent_dag(monkeypatch):
    from tensor_engine.defn import blocks, layout
    from unittest.mock import patch
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.reshape(g.input("x", p, encoding="dense"), (p,), "id")
    v = g.input("v", (p, r), encoding="dense")
    a = g.concat([x, x], (j,), "A")
    b = g.concat([v, v], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    prim = primitives.of(x.producer)
    axes = prim.defn(x.producer).out.labels
    pos = extent = axes[1]
    for _ in range(1200):
        extent = ("floordiv", ("add", extent, extent), 2)
    val = t.move(axes, t.Radix((pos,), (pos,), (extent,)), t.Input(axes, 0))
    monkeypatch.setattr(prim, "defn", lambda op: t.Defn(val))
    with patch.object(layout, "_extent", wraps=layout._extent) as visits:
        assert blocks.peers(g)[a.producer] is b.producer
        assert visits.call_count == 1
    data = torch.ones(1, 5, 2)
    torch.testing.assert_close(interpret(t.Defn(val), x.producer, [data], None, None), data)
    image = layout._extent(extent, {pos: (5,)})
    assert image[1][1] is image[1][2] and te.graph.count_value(image, lambda _: 0) == 5


def test_repeated_radices_substitute_static_count_nodes_once(monkeypatch):
    from tensor_engine.defn import blocks, memo
    from unittest.mock import patch
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.reshape(g.input("x", p, encoding="dense"), (p,), "id")
    v = g.input("v", (p, r), encoding="dense")
    a = g.concat([x, x], (j,), "A")
    b = g.concat([v, v], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    prim = primitives.of(x.producer)
    axes = prim.defn(x.producer).out.labels
    pos = axes[1]
    extent = 5
    for _ in range(32):
        extent = ("floordiv", ("add", extent, extent), 2)
    val = t.Input(axes, 0)
    for _ in range(32):
        val = t.move(axes, t.Radix((pos,), (pos,), (extent,)), val)
    monkeypatch.setattr(prim, "defn", lambda op: t.Defn(val))
    visits = []
    original = memo.map_tuples

    def track(root, leaf, **options):
        entries = options.setdefault("memo", {})
        before = len(entries)
        result = original(root, leaf, **options)
        if root is extent:
            visits.append(len(entries) - before)
        return result

    with patch.object(memo, "map_tuples", track):
        assert blocks.peers(g)[a.producer] is b.producer
    assert visits[0] > 0 and not any(visits[1:])


def test_sibling_radices_share_their_physical_substitution(monkeypatch):
    from tensor_engine.defn import blocks, memo
    from unittest.mock import patch

    def cost(n):
        g = te.Graph()
        p, j, r = [g.dim(k, base_size=m) for k, m in zip("pjr", (2, 2*n, 3))]
        x = g.input("x", p, encoding="dense")
        xs = [g.reshape(x, (p,), f"view{i}") for i in range(n)]
        a = g.concat(xs, (j,), "A")
        v = g.input("v", (p, r), encoding="dense")
        b = g.concat([v]*n, (j, r), "B")
        g.loss(g.mix(a, b, j, "read"), MSE)
        prim = primitives.of(xs[0].producer)
        labels = prim.defn(xs[0].producer).out.labels
        pos = size = labels[1]
        for _ in range(n):
            size = ("floordiv", ("add", size, size), 2)
        d = t.Defn(t.move(labels, t.Radix((pos,), (pos,), (size,)), t.Input(labels, 0)))
        original, visits = memo.map_tuples, []

        def track(root, leaf, **options):
            entries = options.setdefault("memo", {})
            before = len(entries)
            value = original(root, leaf, **options)
            if root is size:
                visits.append(len(entries) - before)
            return value

        with monkeypatch.context() as edit, patch.object(memo, "map_tuples", track):
            edit.setattr(prim, "defn", lambda op: d)
            assert blocks.peers(g)[a.producer] is b.producer
        return sum(visits)

    a, b, c = map(cost, (8, 16, 24))
    assert 0 < b - a == c - b


def test_singleton_broadcast_layout_does_not_hash_an_unfolded_count():
    from tensor_engine.defn import blocks

    class Counted(int):
        hits = 0

        def __hash__(self):
            Counted.hits += 1
            return super().__hash__()

    g = te.Graph()
    p, j, r = [g.dim(k, base_size=m) for k, m in zip("pjr", (2, 4, 3))]
    x, z = (g.input(k, p, encoding="dense") for k in ("x", "z"))
    size = Counted(7)
    for _ in range(14):
        size = ("floordiv", ("add", size, size), 2)
    x.layout, z.layout = ("batch", size, p), ("batch", 1, p)
    w = g.add(x, z, "w")
    a = g.concat([w, w], (j,), "A")
    v = g.input("v", (p, r), encoding="dense")
    b = g.concat([v, v], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    Counted.hits = 0
    assert blocks.peers(g)[a.producer] is b.producer
    assert Counted.hits < 64


def test_a_shared_batch_addition_is_one_example_axis(monkeypatch):
    from tensor_engine import counts, index_maps
    g, y = _two_blocks()
    g.loss(y, MSE)
    size = "batch"
    for _ in range(32):
        size = ("add", size, size)
    x = g.tensors["x"]
    x.layout = (size, 1, *x.dims)
    classify, calls = counts._example_axis, []

    def watch(entry):
        calls.append(id(entry))
        return classify(entry)

    monkeypatch.setattr(counts, "_example_axis", watch)
    assert index_maps.extents(g)[x].count.scale == te.Mono()
    assert classify(size) and len(calls) <= 8 * len(g.ops)


def test_a_fixed_slice_folds_a_shared_extent_once():
    import tensor_engine.graph as graph
    from tensor_engine.defn import blocks
    from unittest.mock import patch
    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    x.layout = ("batch", 2, p)
    for i in range(12):
        x = g.concat([x, x], (p,), f"repeat{i}", along="positions")
    x = g.slice(x, (p,), "sliced", position_index=(1, slice(0, 2)))
    a = g.concat([x, x], (j,), "A")
    v = g.input("v", (p, r), encoding="dense")
    b = g.concat([v, v], (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    with patch.object(graph, "count_value", wraps=graph.count_value) as count:
        assert blocks.peers(g)[a.producer] is b.producer
        assert count.call_count <= len(g.ops)
    calls = []
    size = ("input", "x", 1)
    for _ in range(12):
        size = ("add", size, size)
    assert graph.count_value(size, lambda x: calls.append(x) or 2) == 8192
    assert calls == [("input", "x", 1)]


@pytest.mark.parametrize("offset", [2., 60000.])
@pytest.mark.parametrize("callback", [False, True])
def test_constant_arithmetic_must_fit_the_numerical_carrier(monkeypatch, offset, callback):
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (2, 4, 3))]
    w = g.linear(g.input("src", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    z = g.zero(v)
    shifted = g.offset(g.offset(z, "one", value=offset), "two", value=offset)
    if callback:
        from dataclasses import replace
        prim = primitives.of(shifted.producer)
        original = prim.defn

        def factory(op):
            d = original(op)
            return replace(d, out=t.co("add", d.out.args[0], t.Const((), lambda ctx: offset, scale=te.Mono())))

        monkeypatch.setattr(prim, "defn", factory)
    a = g.concat([g.zero(w), w], (j,), "A")
    b = g.concat([shifted, z], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    vals = {"W": torch.ones(1, 1, 2, dtype=torch.float16, requires_grad=True),
            "v": torch.ones(1, 1, 2, 3, dtype=torch.float16)}
    output, grad = _executed_reader(g, vals, lambda y: y.square().sum())
    d = te.derive_for(g, te.ADAM)
    rule = te.parameterize(d, te.ADAM)["W"]
    if offset == 2:
        assert not output.count_nonzero() and not grad.count_nonzero()
    else:
        assert output.isnan().all() and grad.isnan().all()
    if not callback and offset == 2:
        assert "y" in blocks.permanent(g) and rule.lr is None
    else:
        # A callback has no certified range even when it happens to evaluate to 2.
        assert "y" not in blocks.permanent(g) and rule.lr is not None and blocks.DOMAIN in rule.assumes


def test_diagnostic_readings_compose_but_cannot_be_exported():
    from tensor_engine.readings import reading
    from tensor_engine.validate import first_step_reading, held_reading
    g, _ = _mix()
    d = te.derive_for(g, te.ADAM)
    diagnostic = reading(d, d.scales, gradient_scale="init")
    for view in (reading(diagnostic, diagnostic.scales), first_step_reading(diagnostic, te.ADAM)[1]):
        assert view.grad["W1"] == te.Mono.of(width=-1)
        with pytest.raises(DerivationError, match="diagnostic"):
            te.parameterize(view, te.ADAM)
    delayed = te.derive_for(g, te.ADAM, init={"V1": "zero"})
    scales, first = first_step_reading(delayed, te.ADAM)
    assert scales["W1"].mu is None
    for view in (first, held_reading(delayed, scales)):
        with pytest.raises(DerivationError, match="diagnostic"):
            te.parameterize(view, te.ADAM)
    sgd = te.derive_for(g, te.SGD, init={"V1": "zero"})
    assert orders(init_reading(sgd), te.SGD).grad == orders(sgd, te.SGD).grad


def test_rewiring_a_broadcast_invalidates_the_old_layout_through_the_join():
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (1, 3, 2))]
    src = g.input("src", p, encoding="dense")
    src.layout = ("batch", 1, p)
    x = g.linear(src, (p, r), "W")
    v = g.input("v", (p, r), encoding="dense")
    v.layout = ("batch", 1, p, r)

    def wide(tensor, name):
        g.reshape(tensor, (p, r), name + "swap", order=(0, 1, 3, 2))
        return g.add(tensor, tensor, name)

    left, right = wide(x, "left"), wide(v, "right")
    a = g.concat([left, g.zero(x)], (j, r), "A")
    b = g.concat([g.zero(v), right], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    for name in ("left", "right"):
        op = g.tensors[name].producer
        op.inputs = (g.tensors[name + "swap"], op.inputs[1])
    vals = {"W": torch.ones(1, 1, 1, 2, requires_grad=True), "v": torch.ones(1, 1, 1, 2)}
    output, grad = _executed_reader(g, vals)
    assert torch.all(output == 4) and grad.flatten().tolist() == [4., 12.]
    assert "W" not in gradient_free(g) and not blocks.peers(g)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert blocks.UNRESOLVED in rule.assumes and rule.lr == te.Mono()


def test_a_fixed_nonlinear_program_without_a_range_proof_cannot_freeze():
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (2, 4, 3))]
    w = g.linear(g.input("src", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    z = g.zero(v)
    shifted = g.act(z, "tanh")
    for i in range(4):
        shifted = g.act(shifted, "exp", f"e{i}")
    a = g.concat([g.zero(w), w], (j,), "A")
    b = g.concat([shifted, z], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    vals = {"W": torch.ones(1, 1, 2, requires_grad=True, dtype=torch.float16),
            "v": torch.ones(1, 1, 2, 3, dtype=torch.float16)}
    output, grad = _executed_reader(g, vals, lambda y: y.square().sum())
    assert output.isnan().all() and grad.isnan().all()
    assert not blocks.guarded(g)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert rule.lr == te.Mono() and blocks.DOMAIN in rule.assumes


def test_removing_the_last_pair_does_not_make_another_phase_exportable():
    from tensor_engine.readings import reading
    g, y = _two_blocks()
    v = g.input("v", y.dims, encoding="dense")
    small = g.scale(v, te.Mono.of(width=-1), "small")
    g.loss(g.linear(g.add(y, small, "u"), g.dims["s"], "head"), MSE)
    for name in ("W", "Z"):
        g.loss(g.tensors[name], MSE)
    d = te.derive_for(g, te.ADAM)
    a, b = d.graph.tensors["y"].producer.inputs
    d.graph.tensors["y"].producer.inputs = (a, d.graph.input("plain", b.dims, encoding="dense"))
    d.graph.loss(b, MSE)
    e = init_reading(d)
    for view in (e, reading(e, e.scales), init_reading(e, "training")):
        with pytest.raises(DerivationError, match="concat evidence changed"):
            te.parameterize(view, te.ADAM)


def test_broadcast_shares_singleton_evidence_across_fanout_and_prefixes(monkeypatch):
    from tensor_engine import graph, index_maps
    from tensor_engine.defn.memo import scope

    class Visits(dict):
        reads = 0

        def __contains__(self, key):
            self.reads += 1
            return super().__contains__(key)

    real = graph.count_value
    visits = Visits()

    def track(expr, leaf, *, _memo):
        return real(expr, leaf, _memo=_memo.setdefault("instrumented", visits))

    monkeypatch.setattr(graph, "count_value", track)
    with scope(fresh=True):
        expr = ("input", "x", 1)
        for _ in range(128):
            expr = ("slice", expr, 0, None, 1)
            assert index_maps._broadcast([expr] * 8 + [1]) is expr
        assert index_maps._broadcast([expr] * 128) is expr
    assert 0 < visits.reads < 16 * 128


def test_symbolic_position_dags_reach_derivation_without_unfolding(monkeypatch):
    from tensor_engine import index_maps
    g, y = _two_blocks(disjoint=False)
    g.loss(y, MSE)
    src = g.tensors["x"]
    size = ("input", "x", 1)
    for _ in range(32):
        size = ("floordiv", ("add", size, size), 2)
    src.layout = ("batch", size, *src.dims)
    widths = []
    encode = index_maps._Encoder.expr

    def counted(self, expr):
        wire = encode(self, expr)
        widths.append(len(wire.split()))
        return wire

    monkeypatch.setattr(index_maps._Encoder, "expr", counted)
    d = te.derive_for(g, te.ADAM)
    assert te.parameterize(d, te.ADAM)["W"].lr == te.Mono()
    assert max(widths) < 256 and len(widths) < 256


@pytest.mark.parametrize("declared", [1, 2])
def test_cat_rebinds_its_first_input_before_later_counts(declared):
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, k, singleton = [g.dim(name, base_size=n) for name, n in zip("pjks", (2, 4, declared, 1))]
    a, b, c = map(t.feature, (p, j, k))
    xs = [g.input(name, d, encoding="dense") for name, d in zip("xyz", (p, p, singleton))]
    for x in xs:
        x.layout = ("batch", 1, *x.dims)
    u, v, w = [t.Input((t.B, t.P, a), i) for i in range(3)]
    cat = t.move((t.B, t.P, b), t.Cat(b, (a, a)), u, v)
    view = t.move((t.B, t.P, c), t.Mod(b, c, extent=a), cat)
    d = t.Defn(t.co("mul", view, w))
    op = SimpleNamespace(inputs=xs, output=g.input("out", (k, singleton), encoding="dense"), param=None)
    actual = interpret(d, op, [torch.ones(1, 1, n) for n in (2, 2, 1)], None, None)
    assert actual.shape == (1, 1, 2, 1)
    assert blocks._partitions(op, d, {}, None)
    assert blocks._images(op, d, blocks.TupleIndex()) == (declared == 2)


def test_invalidated_count_ancestors_are_not_walked_again(monkeypatch):
    from tensor_engine.defn import memo
    p = t.Label("pos", t.POSITION, width=1)

    class Parents(dict):
        visits = 0

        def pop(self, key, default=None):
            self.visits += 1
            return super().pop(key, default)

        def get(self, key, default=None):
            self.visits += 1
            return super().get(key, default)

    parents = Parents()
    init = memo.CountMemo.__init__

    def observe(self, label):
        init(self, label)
        self.parents = parents

    monkeypatch.setattr(memo.CountMemo, "__init__", observe)
    x = t.Input((t.B, p), 0)
    count = p
    for _ in range(64):
        count = ("floordiv", ("add", count, count), 2)
    x = t.move(x.labels, t.Mod(p, p, extent=count), x)
    for i in range(64):
        x = t.move(x.labels, t.Mod(p, p, extent=3-i%2), x)
    data = torch.tensor([[2., 3.]])
    torch.testing.assert_close(interpret(t.Defn(x), None, [data], None, None), data)
    assert 0 < parents.visits < 4 * 64


def test_label_aliases_are_interned_before_image_compilation():
    from tensor_engine.defn import blocks
    from unittest.mock import patch
    g = te.Graph()
    p = g.dim("p", base_size=2)
    x = g.input("x", p, encoding="dense")
    x.layout = ("batch", 2, p)
    op = g.scale(x, te.Mono()).producer
    pos = t.Label("pos", t.POSITION, width=1)
    source = t.Input((t.B, pos, t.feature(p)), 0)
    original = t.Label.__hash__

    def cost(n):
        hits = []

        def observe(label):
            hits.append(id(label))
            return original(label)

        with patch.object(t.Label, "__hash__", observe):
            ref = pos
            for i in range(n):
                ref = t.Label(f"alias{i}", t.POSITION, extent=ref, width=1)
            out = t.move(source.labels, t.Mod(pos, pos, extent=("add", ref, 0)), source)
            assert blocks._images(op, t.Defn(out), blocks.TupleIndex())
            data = torch.ones(1, 2, 2)
            torch.testing.assert_close(interpret(t.Defn(out), op, [data], None, None), data)
        return len(hits)

    assert cost(1200) < 3 * cost(600)


@pytest.mark.parametrize("aliases", [0, 1, 3, 1200, "arithmetic"])
def test_runtime_count_memo_tracks_shape_rebindings(aliases):
    p = t.Label("pos", t.POSITION, width=1)
    x = t.Input((t.B, p), 0)
    reference = p
    for i in range(400 if aliases == "arithmetic" else aliases):
        extent = ("add", reference, 0) if aliases == "arithmetic" else reference
        reference = t.Label(f"alias{i}", t.POSITION, extent=extent, width=1)
    count = ("add", reference, 1)
    for _ in range(3):
        x = t.move(x.labels, t.Mod(p, p, extent=count), x)
    result = interpret(t.Defn(x), None, [torch.tensor([[2., 3.]])], None, None)
    assert result.tolist() == [[2., 3., 2., 2., 2.]]


@pytest.mark.parametrize("reference", [False, True, "sibling", "equal_copy"])
def test_repeated_movements_share_their_bound_count_program(reference):
    from tensor_engine.defn import blocks, memo
    from unittest.mock import patch
    g = te.Graph()
    p = g.dim("p", base_size=2)
    op = g.scale(g.input("x", p, encoding="dense")).producer
    a = t.feature(p)

    def cost(n):
        extent = a if reference else 2
        for _ in range(n):
            extent = ("floordiv", ("add", extent, extent), 2)
        sibling = reference == "sibling"
        x = source = t.Input((t.B, t.P, a), 0)
        from dataclasses import replace
        for _ in range(n):
            b = t.feature(replace(p)) if reference == "equal_copy" else a
            moved = t.move((t.B, t.P, b), t.Mod(a, b, extent=extent), source if sibling else x)
            x = t.co("add", x, moved) if sibling else moved
        with patch.object(core, "ask", wraps=core.ask) as ask:
            assert blocks._images(op, t.Defn(x), blocks.TupleIndex())
            wire = int(ask.call_args[0][0].split()[1])
        visits = []
        store = memo.CountMemo.__setitem__

        def track(self, key, entry):
            visits.append(key)
            store(self, key, entry)

        with patch.object(memo.CountMemo, "__setitem__", track):
            data = torch.ones(1, 1, 2)
            expected = data * (n + 1) if sibling else data
            torch.testing.assert_close(interpret(t.Defn(x), op, [data], None, None), expected)
        return wire, len(visits)

    for first, middle, last in zip(*map(cost, (8, 16, 24))):
        assert 0 < middle - first == last - middle


def test_arithmetic_extents_reach_the_gather_execution_check():
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    x.layout = ("batch", ("add", 1, 1), p)
    first = g.slice(x, (p,), "selected", position_index=(1, (1,)))
    w = g.linear(first, p, "W")
    a = g.concat([g.zero(w), w], (j,), "A")
    z = g.linear(first, (p, r), "Z")
    b = g.concat([z, g.zero(z)], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert rules["W"].lr is None
    model = GraphModel(g, d, rules, Shape({k: d.base_size for k, d in g.dims.items()}, {}, {}))

    def apply(n):
        return model(None, inputs={"x": torch.ones(1, n, 2)})[0][0]

    assert not apply(2).count_nonzero()
    for n in (1, 3):
        with pytest.raises(DerivationError, match="executed input shape"):
            apply(n)


@pytest.mark.parametrize("axis", [1, 2, 7])
def test_labelled_constants_resolve_runtime_extents_before_expansion(monkeypatch, axis):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    w = g.linear(x, p, "W")
    u = g.reshape(w, (p,), "piece")
    a = g.concat([g.zero(w), u], (j,), "A")
    z = g.linear(x, (p, r), "Z")
    b = g.concat([z, g.zero(z)], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    prim = primitives.of(u.producer)
    labels = prim.defn(u.producer).out.labels
    k = t.Label("fresh", t.POSITION, width=1, count=te.Mono(), extent=("input", "x", axis))
    dot = t.ein((), t.Const((k,), .5), t.Const((k,), torch.ones(2)))
    out = t.co("mul", t.Input(labels, 0), dot)

    def view(op):
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", view)
    ctx = SimpleNamespace(dtype=torch.float32, runtime_size=lambda name, i: (1, 1, 2)[i])
    data = torch.ones(1, 1, 2)
    if axis == 2:
        torch.testing.assert_close(interpret(view(u.producer), u.producer, [data], None, ctx), data)
    else:
        # Axis one exists but is too short for the two-entry table.
        with pytest.raises(RuntimeError if axis == 1 else IndexError):
            interpret(view(u.producer), u.producer, [data], None, ctx)
    d = te.derive_for(g, te.ADAM)
    rule = te.parameterize(d, te.ADAM)["W"]
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rule.lr is None) == (axis == 2)
    if axis == 2:
        assert ("x", 3) in d.block_boundary.checks.runtime


@pytest.mark.parametrize("shared", [False, True, "fresh", "suffix", "symbolic", "dimensions", "movement"])
def test_movement_count_evidence_is_shared_across_consumers(monkeypatch, shared):
    from tensor_engine.defn import blocks
    from unittest.mock import patch

    def cost(n):
        g = te.Graph()
        p, j, r = [g.dim(k, base_size=m) for k, m in zip("pjr", (2, 2*n, 3))]
        x = g.input("x", p, encoding="dense")
        xs = [g.reshape(x, (p,), f"view{i}") for i in range(n)]
        a = g.concat(xs, (j,), "A")
        v = g.input("v", (p, r), encoding="dense")
        b = g.concat([v]*n, (j, r), "B")
        g.loss(g.mix(a, b, j, "y"), MSE)
        prim = primitives.of(xs[0].producer)
        labels = prim.defn(xs[0].producer).out.labels
        size = labels[-1] if shared else 2
        if shared == "symbolic":
            size = ("input", "x", 1)
        for _ in range(n):
            size = ("mul", size, 1) if shared == "symbolic" else ("floordiv", ("add", size, size), 2)

        if shared == "dimensions":
            size = ("add", *(g.dim(f"count{i}", base_size=1) for i in range(n)))
        if shared == "movement":
            prefix = t.Input(labels, 0)
            for _ in range(n):
                prefix = t.move(labels, t.Mod(labels[-1], labels[-1], shift=2), prefix)

        def make(op):
            if shared == "movement":
                shift = 2 * int(op.output.name[4:])
                return t.Defn(t.move(labels, t.Mod(labels[-1], labels[-1], shift=shift), prefix))
            shift = ("add", size, int(op.output.name[4:])) if shared == "suffix" else size
            if shared == "symbolic":
                shift = ("mul", size, int(op.output.name[4:]) + 1)
            return t.Defn(t.move(labels, t.Mod(labels[-1], labels[-1], shift=shift), t.Input(labels, 0)))

        d = make(xs[0].producer)
        with monkeypatch.context() as edit, patch.object(core, "ask", wraps=core.ask) as calls:
            edit.setattr(prim, "defn", lambda op: d if shared in (True, "dimensions") else make(op))
            with patch.object(t, "children", wraps=t.children) as visits:
                assert blocks.guarded(g)[a.producer] is b.producer
            if shared == "movement":
                common = set(t.walk(prefix))
                assert sum(c.args[0] in common for c in visits.call_args_list) <= 2 * len(common)
        if shared == "symbolic":
            with monkeypatch.context() as edit:
                edit.setattr(prim, "defn", make)
                assert ("x", 3) in blocks.boundary(g).checks.runtime
        return tuple(sum(int(c.args[0].split()[1]) for c in calls.call_args_list
                         if c.args[0].startswith(query)) for query in ("blocks.images ", "blocks.frame "))

    for a, b, c in zip(*map(cost, (8, 16, 24))):
        assert 0 < b - a == c - b


def test_fixed_count_evidence_is_shared_across_independent_consumers():
    from tensor_engine.defn import blocks
    from unittest.mock import patch

    def cost(n):
        g = te.Graph()
        p, j, r = [g.dim(k, base_size=m) for k, m in zip("pjr", (2, 2*n, 3))]
        x = g.input("x", p, encoding="dense")
        size = 2
        for _ in range(n):
            size = ("floordiv", ("add", size, size), 2)
        x.layout = ("batch", size, p)
        xs = [g.slice(x, (p,), f"slice{i}", position_index=(1, slice(0, None, 1))) for i in range(n)]
        a = g.concat(xs, (j,), "A")
        v = g.input("v", (p, r), encoding="dense")
        b = g.concat([v]*n, (j, r), "B")
        g.loss(g.mix(a, b, j, "y"), MSE)
        with patch.object(core, "ask", wraps=core.ask) as calls:
            assert blocks.guarded(g)[a.producer] is b.producer
        return sum(int(c.args[0].split()[1]) for c in calls.call_args_list if c.args[0].startswith("blocks.images "))

    a, b, c = map(cost, (8, 16, 24))
    assert 0 < b - a == c - b


def test_overlapping_symbolic_slice_chains_cache_unsolved_counts():
    from tensor_engine.defn import blocks
    from tensor_engine import physical_layout
    from unittest.mock import patch

    class Visits(dict):
        reads = 0

        def __contains__(self, key):
            self.reads += 1
            return super().__contains__(key)

    def cost(n):
        g = te.Graph()
        p, j, r = [g.dim(name, base_size=k) for name, k in zip("pjr", (2, 4, 3))]
        x = g.input("x", p, encoding="dense")
        x.layout = ("batch", ("input", "x", 1), p)
        for i in range(n):
            x = g.slice(x, (p,), f"slice{i}", position_index=(1, slice(0, None, 1)))
        a = g.concat([x, x], (j,), "A")
        v = g.input("v", (p, r), encoding="dense")
        b = g.concat([v, v], (j, r), "B")
        g.loss(g.mix(a, b, j, "y"), MSE)
        memo = Visits()
        evaluate = physical_layout.count_value

        def tracked(expr, leaf, *, _memo):
            return evaluate(expr, leaf, _memo=_memo.setdefault("instrumented", memo))

        with patch.object(physical_layout, "count_value", tracked), patch.object(core, "ask", wraps=core.ask) as calls:
            assert blocks.peers(g)[a.producer] is b.producer
        wire = sum(len(c.args[0].split()) for c in calls.call_args_list if c.args[0].startswith("blocks.images "))
        return memo.reads, wire

    for a, b, c in zip(*map(cost, (16, 32, 48))):
        assert 0 < b - a == c - b  # equal increments in DAG size add equal work


def test_a_wide_join_shares_the_broadcast_count_once_per_axis():
    g = te.Graph()
    p, j = g.dim("p", base_size=2), g.dim("j", base_size=32)
    parts = [g.input(f"x{i}", p, encoding="dense") for i in range(16)]
    op = g.concat(parts, (j,), "joined").producer
    counts = [n.ix.extent for n in t.walk(primitives.of(op).defn(op).out)
              if isinstance(n, t.Move) and isinstance(n.ix, t.Mod)]
    assert len(counts) == 2 * len(parts)
    assert len(set(map(id, counts))) == 2
    assert all(c[0] == "broadcast" and len(c) == len(parts) + 1 for c in counts)


@pytest.mark.parametrize("shift,error", [
    (("input", "x", 1), None), (("input", "x", 7), IndexError), (("input", "absent", 1), KeyError),
    (("input", "x", 0), None), ("batch", ValueError), (("input", "x", 1.), TypeError), (1., TypeError),
    (t.Label("offset", t.POSITION, extent=("input", "x", 1.)), TypeError),
    (2**64 + 1, None)])
def test_modular_shifts_require_an_actual_axis_or_a_defined_integer(monkeypatch, shift, error):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    from tensor_engine.torch_ops import Context
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    w = g.linear(x, p, "W")
    first = g.reshape(w, (p,), "first")
    u = g.reshape(first, (p,), "piece")
    a = g.concat([g.zero(w), u], (j,), "A")
    z = g.linear(x, (p, r), "Z")
    b = g.concat([z, g.zero(z)], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    prim = primitives.of(u.producer)
    labels = prim.defn(u.producer).out.labels

    # Visit both spellings on the same physical frame, in both orders.
    axis = ("input", "x", 1)
    prime = t.Label("offset", t.POSITION, extent=axis) if isinstance(shift, t.Label) else (
        axis if isinstance(shift, tuple) else 1)
    offsets = {first.name: prime, u.name: shift}

    def view(op):
        out = t.move(labels, t.Mod(labels[-1], labels[-1], shift=offsets[op.output.name]), t.Input(labels, 0))
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", view)
    shapes = {"x": (1, 1, 2)}
    ctx = SimpleNamespace(runtime_size=lambda name, i: shapes[name][i], batch=None)
    ctx.position_count = Context.position_count.__get__(ctx)
    data = torch.tensor([[[1., 2.]]])
    if error is None:
        # The large shift is reduced modulo two before int64 indexing.
        assert interpret(view(u.producer), u.producer, [data], None, ctx).tolist() == [[[2., 1.]]]
    else:
        with pytest.raises(error):
            interpret(view(u.producer), u.producer, [data], None, ctx)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rule.lr is None) == (error is None)
    offsets.update({first.name: shift, u.name: prime})
    assert bool(blocks.guarded(g)) == (error is None)


@pytest.mark.parametrize("movement", ["drop", "radix", "shift", "alias"])
@pytest.mark.parametrize("fault", [False, True])
def test_movement_domain_precedes_any_gradient_cut(monkeypatch, movement, fault):
    from tensor_engine.defn import blocks
    from tensor_engine.defn.run import UnboundLayout
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    w = g.linear(x, p, "W")
    u = g.reshape(w, (p,), "piece")
    a = g.concat([g.zero(w), u], (j,), "A")
    z = g.linear(x, (p, r), "Z")
    b = g.concat([z, g.zero(z)], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    prim = primitives.of(u.producer)
    labels = prim.defn(u.producer).out.labels
    axis = labels[-1]
    leaf = t.Input(labels, 0)
    if movement == "drop":
        single = t.feature(g.dim("single", base_size=1))
        selected = leaf if fault else t.move((*labels[:-1], single), t.Gat(axis, single, (0,)), leaf)
        only = t.move(labels[:-1], t.Drop(axis if fault else single), selected)
        value = t.move(labels, t.Bc(axis, 2), only)
        error = UnboundLayout
    elif movement == "radix":
        mid = t.feature(g.dim("mid", base_size=3 if fault else 2))
        inner = t.move((*labels[:-1], mid), t.Radix((axis,), (mid,), (mid.dim,)), leaf)
        value = t.move(labels, t.Radix((mid,), (axis,), (2,)), inner)
        error = RuntimeError
    else:
        shift = ("floordiv", 1, 0 if fault else 1)
        if movement == "alias":
            shift = t.Label("offset", t.POSITION, extent=shift, width=1)
        value = t.move(labels, t.Mod(axis, axis, shift=shift), leaf)
        error = ZeroDivisionError

    def view(op):
        return t.Defn(value, lambda xs, w, ctx: interpret(t.Defn(value), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", view)
    ctx = SimpleNamespace(size=lambda d: d.extent)
    if fault:
        with pytest.raises(error):
            interpret(view(u.producer), u.producer, [torch.ones(1, 1, 2)], None, ctx)
    else:
        actual = interpret(view(u.producer), u.producer, [torch.ones(1, 1, 2)], None, ctx)
        assert actual.tolist() == [[[1., 1.]]]
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rule.lr is None) == (not fault)


@pytest.mark.parametrize("index,valid", [(-1, True), (0, True), (-2, False), (7, False)])
def test_gather_must_have_a_source_coordinate_before_freezing(monkeypatch, index, valid):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (1, 2, 3))]
    w = g.linear(g.input("src", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    x = g.reshape(w, (p,), "piece")
    prim = primitives.of(x.producer)
    labels = prim.defn(x.producer).out.labels
    axis = labels[2]

    def gather(op):
        out = t.move(labels, t.Gat(axis, axis, (index,)), t.Input(labels, 0))
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", gather)
    a = g.concat([x, g.zero(w)], (j,), "A")
    b = g.concat([g.zero(v), v], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    vals = {"W": torch.ones(1, 1, 1, requires_grad=True), "v": torch.ones(1, 1, 1, 3)}
    if valid:
        out, grad = _executed_reader(g, vals)
        assert not out.count_nonzero() and not grad.count_nonzero()
    else:
        with pytest.raises(IndexError):
            _executed_reader(g, vals)
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rule.lr is None) == valid


@pytest.mark.parametrize("indices", [-2, 1, slice(0, None, 0)])
def test_invalid_integer_gather_and_zero_slice_stride_are_not_guarded(indices):
    from tensor_engine.defn import blocks
    g = te.Graph()
    p = g.dim("p", base_size=1)
    axis = t.feature(p)
    x = t.Input((t.B, t.P, axis), 0)
    op = g.scale(g.input("x", p, encoding="dense")).producer
    lab = axis if isinstance(indices, slice) else None
    d = t.Defn(t.move(x.labels if lab else x.labels[:2], t.Gat(axis, lab, indices), x))
    with pytest.raises((IndexError, ValueError)):
        interpret(d, op, [torch.ones(1, 1, 1)], None, None)
    assert not blocks._images(op, d, blocks.TupleIndex())


@pytest.mark.parametrize("embedded", ["direct", "cat", "mod"])
@pytest.mark.parametrize("indices", [(0,), (0, 0)])
def test_feature_gather_cardinality_binds_the_actual_cuts(monkeypatch, indices, embedded):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    g = te.Graph()
    p, j, r = [g.dim(n, base_size=k) for n, k in zip("pjr", (1, 1 + len(indices) if embedded == "direct" else 2, 3))]
    x = g.linear(g.input("src", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    xx, vv = g.reshape(x, (p,), "xx"), g.reshape(v, (p, r), "vv")
    prim = primitives.of(xx.producer)
    original = prim.defn

    def gather(op):
        d = original(op)
        labels = d.out.labels
        axis = labels[2]
        source = t.Input(labels, 0)
        if embedded == "mod":
            h = t.Label("selected", t.POSITION, extent=1)
            picked = t.move((*labels[:2], h, *labels[3:]), t.Gat(axis, h, indices), source)
            node = t.move(labels, t.Mod(h, axis), picked)
        elif embedded == "cat":
            cat = t.move(labels, t.Cat(axis, (axis,) * len(indices)), *([source] * len(indices)))
            node = t.co("mul", cat, t.Const((), 1.))
        else:
            node = t.move(labels, t.Gat(axis, axis, indices), source)
        return t.Defn(node, lambda xs, w, ctx: interpret(t.Defn(node), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", gather)
    for tensor in g.tensors.values():
        tensor.layout = ("batch", 1, *tensor.dims)
    a = g.concat([xx, g.zero(x)], (j,), "A")
    b = g.concat([g.zero(v), vv], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    vals = {"W": torch.ones(1, 1, 1, requires_grad=True), "v": torch.ones(1, 1, 1, 3)}
    out, grad = _executed_reader(g, vals)
    singleton = len(indices) == 1
    assert out.sum() == grad.item() == (0 if singleton else 3)
    assert ("W" in gradient_free(g)) == singleton
    rule = te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"]
    assert (rule.lr is None) == singleton
    if not singleton:
        assert blocks.UNRESOLVED in rule.assumes


@pytest.mark.parametrize("declared", [1, 16])
def test_a_contraction_needs_the_actual_cat_total_before_any_connected_freeze(declared):
    from tensor_engine.defn import blocks
    g, dead = _two_blocks()
    p, r = g.dims["p"], g.dims["r"]
    h = g.input("h", p, encoding="dense")
    big = g.offset(g.zero(g.tensors["Z"], "zero2"), "big", value=4096.)
    j = g.dim("j2", base_size=declared)
    a = g.concat([h]*8, (j,), "aa")
    b = g.concat([big]*8, (j, r), "bb")
    o = g.mix(a, b, j, "o")
    g.loss(g.mul(dead, o, "result"), MSE)
    vals = {"h": torch.ones(1, 1, 2, dtype=torch.float16), "W": torch.ones(1, 1, 2, dtype=torch.float16,
            requires_grad=True), "Z": torch.ones(1, 1, 2, 3, dtype=torch.float16)}
    ctx = SimpleNamespace(dtype=torch.float16, factor=lambda _: 1., size=lambda d: d.extent)
    for op in g.ops:
        if op.output.name not in vals:
            vals[op.output.name] = primitives.of(op).defn(op).executes_as([vals[t.name] for t in op.inputs], None, ctx)
    grad, = torch.autograd.grad(vals["result"].square().sum(), vals["W"])
    assert vals["o"].isinf().all() and vals["result"].isnan().all() and grad.isnan().all()
    assert not blocks.guarded(g)
    assert te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"].lr is not None


def test_attribute_ownership_and_evidence_do_not_recurse_with_extent_depth():
    from tensor_engine.attributes import Attributes
    from tensor_engine.defn import blocks, memo
    expr = 1
    for _ in range(1200):
        expr = ("add", expr, 1)
    g = te.Graph()
    p = g.dim("p", base_size=2)
    x = g.input("x", p, encoding="dense")
    x.layout = ("batch", expr, p)
    joined = g.concat([x] * 64, (g.dim("joint", base_size=128),), "A")
    assert blocks._join(joined.producer).ix.out.dim.extent == 128
    stored = Attributes({"physical_shape": expr})["physical_shape"]
    assert te.graph.count_value(stored, lambda _: 0) == 1201
    assert len(memo.snapshot(stored)[0]) == 1202
    g, y = _two_blocks()
    g.loss(y, MSE)
    x = g.tensors["x"]
    x.layout = ("batch", expr, *x.dims)
    assert blocks.boundary(g) is not None
    d = te.derive_for(g, te.ADAM)
    assert te.parameterize(d, te.ADAM)["W"].lr is None


def test_a_radix_can_read_its_size_from_a_locally_defined_label(monkeypatch):
    from tensor_engine.defn import blocks
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    w = g.linear(x, p, "W")
    u = g.reshape(w, (p,), "piece")
    a = g.concat([g.zero(w), u], (j,), "A")
    z = g.linear(x, (p, r), "Z")
    b = g.concat([z, g.zero(z)], (j, r), "B")
    g.loss(g.mix(a, b, j, "y"), MSE)
    for tensor in g.tensors.values():
        tensor.layout = ("batch", 2, *tensor.dims)
    prim = primitives.of(u.producer)
    labels = prim.defn(u.producer).out.labels
    new = t.Label("new", t.POSITION, width=1, extent=2)
    alias = t.Label("alias", t.POSITION, width=1, extent=2)
    value = t.move((labels[0], new, labels[-1]), t.Radix((labels[1],), (new,), (alias,)), t.Input(labels, 0))

    def view(op):
        return t.Defn(value, lambda xs, w, ctx: interpret(t.Defn(value), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", view)
    data = torch.arange(4.).reshape(1, 2, 2)
    torch.testing.assert_close(interpret(view(u.producer), u.producer, [data], None, None), data)
    assert blocks.guarded(g)[a.producer] is b.producer
    assert te.parameterize(te.derive_for(g, te.ADAM), te.ADAM)["W"].lr is None


def test_a_position_join_cannot_broadcast_the_batch_after_a_frozen_contraction():
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks()
    x = g.input("extra", y.dims, encoding="dense")
    z = g.concat([y, x], y.dims, "joined", along="positions", physical_axis=1)
    g.loss(z, MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert rules["Z"].lr is None
    model = GraphModel(g, d, rules, Shape({k: v.base_size for k, v in g.dims.items()}, {}, {}))

    def run(batch):
        return model(None, inputs={"x": torch.ones(1, 2, 2), "extra": torch.ones(batch, 2, 3)})[0][0]

    assert run(1).shape == (1, 4, 3)
    with pytest.raises(DerivationError, match="joined: executed input shape"):
        run(2)


def test_portable_rule_validation_does_not_render_a_shared_count_as_a_tree():
    from tensor_engine.defn import blocks
    from tensor_engine.rules_data import export_rules, load_rules

    class Counted(int):
        visits = 0

        def __repr__(self):
            Counted.visits += 1
            return super().__repr__()

    g = te.Graph()
    p = g.dim("p", base_size=2)
    w = g.linear(g.input("x", p, encoding="dense"), p, "W")
    g.loss(w, MSE)
    d = te.derive_for(g, te.ADAM)
    rules = load_rules(export_rules(d, te.parameterize(d, te.ADAM), optimizer=te.ADAM, base_sizes={})).rules
    size = Counted(1)
    for _ in range(12):
        size = ("floordiv", ("add", size, size), 2)
    w.producer.attrs["physical_shape"] = ("batch", size, p)
    assert blocks.check_rules(g, rules) is None
    assert Counted.visits <= 1


@pytest.mark.parametrize("size", [1, 2, 3])
def test_an_intermediate_gather_must_broadcast_at_the_contracted_label(monkeypatch, size):
    from tensor_engine.defn import blocks
    from tensor_engine.onset import gradient_free
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks()
    x = g.tensors["x"]
    x.layout = ("batch", 2, *x.dims)
    g.loss(y, MSE)
    side = g.reshape(x, x.dims, "side")
    g.loss(side, MSE)
    axis = t.Label("h", t.POSITION, extent=size, width=1)
    f = t.feature(g.dims["s"])
    source = t.Input((t.B, axis, f), 0)
    gathered = t.move(source.labels, t.Gat(axis, axis, (0, 1, 0)[:size]), source)
    out = t.move((t.B, t.P, f), t.Bc(t.P, 2), t.ein((t.B, f), source, gathered))

    def view(op):
        return t.Defn(out, lambda xs, w, ctx: interpret(t.Defn(out), op, xs, w, ctx))

    monkeypatch.setattr(primitives.of(side.producer), "defn", view)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert bool(blocks.guarded(g)) == ("W" in gradient_free(g)) == (rules["W"].lr is None) == (size != 3)
    model = GraphModel(g, d, rules, Shape({k: v.base_size for k, v in g.dims.items()}, {}, {}))
    if size == 3:
        with pytest.raises(RuntimeError, match="einsum"):
            model(None, inputs={"x": torch.ones(1, 2, 2)})
    else:
        _, result = model(None, inputs={"x": torch.ones(1, 2, 2)})[0]
        torch.testing.assert_close(result, torch.full((1, 2, 2), 2.))


def test_native_support_does_not_survive_core_removal_during_a_reading(monkeypatch):
    from tensor_engine.defn import blocks, memo
    g, y = _two_blocks()
    g.loss(y, MSE)
    g.loss(g.mix(*y.producer.inputs, g.dims["j"], "other"), MSE)
    with memo.reading():
        first, second = blocks.readers(g).values()
        assert blocks.region(g)[1] == {"W", "Z"}
        assert blocks.disjoint(first, lambda x: x.name.startswith("zero("))
        monkeypatch.setattr(core, "_LIB", None)
        assert not blocks.readers(g)
        assert not blocks.disjoint(second, lambda _: False)
        warm = blocks.region(g)
        assert not blocks.permanent(g)
    assert warm == blocks.region(g) == (frozenset(), frozenset())


@pytest.mark.parametrize("depth", [0, 8, "symbolic"])
def test_one_key_refuses_query_and_key_updates_even_for_a_shared_count_dag(depth):
    if depth == "symbolic":
        size = ("input", "x", 1)
        for _ in range(7):
            size = ("add", size, size)
        size = ("slice", size, 0, 1, 1)
    else:
        size = 1
        for _ in range(depth):
            size = ("mul", size, size)
    g = te.Graph()
    p = g.dim("p", base_size=3)
    x = g.input("x", p, encoding="dense")
    x.layout = ("batch", size, p)
    scores = g.contract(g.linear(x, p, "Q"), g.linear(x, p, "K"), p, "scores")
    masked = g.keymask(scores, "masked", "window", count=4)
    weights = g.softmax(masked, "weights", mask="none")
    g.loss(g.attend(weights, x, "out"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert primitives.of(masked.producer).index_map(masked.producer).mask.singleton
    for name in ("Q", "K"):
        assert d.grad[name] is None and name not in rules
        assert any(f"parameter {name} reaches the loss only" in str(issue) for issue in d.issues)


@pytest.mark.parametrize("factor", [1., 1e-12, 1e-4])
def test_a_gain_rounded_to_zero_cannot_transport_a_partition(factor):
    from tensor_engine.defn import blocks
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks(False)
    a, b = y.producer.inputs
    gain = g.scale(b, te.Mono(), "gain", base_factor=factor)
    if factor == 1e-4:
        gain.producer.attrs["table_value"] = factor
    g.loss(g.mix(a, gain, g.dims["j"], "result"), MSE)
    g = g.reaching()
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    model = GraphModel(g, d, rules, Shape({k: v.base_size for k, v in g.dims.items()}, {"width": 1}, {})).half()
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1)
    result = model(None, inputs={"x": torch.ones(1, 1, 2).half()})[0][0]
    grad, = torch.autograd.grad(result.sum(), model.params["W__0"])
    assert bool(grad.count_nonzero()) == bool(blocks.guarded(g)) == (factor == 1.)
    assert (blocks.UNRESOLVED in rules["W"].assumes) == (factor != 1.)


def test_a_downstream_attenuation_does_not_need_to_transport_any_partition():
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks()
    g.loss(g.scale(y, te.Mono(), "out", base_factor=1e-20), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert rules["W"].lr is None
    model = GraphModel(g, d, rules, Shape({k: v.base_size for k, v in g.dims.items()}, {}, {}))
    result = model(None, inputs={"x": torch.ones(1, 1, 2)})[0][0]
    assert result.dtype == torch.float32 and not result.count_nonzero()


def test_key_mask_construction_does_not_hash_shared_positions_as_a_tree():
    from tensor_engine.primitives.keymask import score_axes

    class Name(str):
        calls = 0

        def __hash__(self):
            Name.calls += 1
            return str.__hash__(self)

    g = te.Graph()
    p = g.dim("p", base_size=3)
    x = g.input("x", p, encoding="dense")
    size = ("input", Name("x"), 1)
    for _ in range(12):
        size = ("floordiv", ("add", size, size), 2)
    x.layout = ("batch", size, p)
    scores = g.contract(g.linear(x, p, "Q"), g.linear(x, p, "K"), p, "scores")
    Name.calls = 0
    q, k = score_axes(g, scores)
    assert q is k
    masked = g.keymask(scores, "masked", "window", count=4)
    assert primitives.of(masked.producer).index_map(masked.producer).mask.one == 0
    assert Name.calls < 128


def test_a_projected_extent_is_interned_with_the_projected_dimension():
    g = te.Graph()
    s = g.dim("s", base_size=3, width=1)
    w = g.linear(g.input("x", s, encoding="dense"), s, "W")
    g.loss(w, MSE)
    original = t.Label("k", t.POSITION, extent=("mul", s, 2))
    w.producer.attrs["lab"] = original
    projected = g.along({"width": 2})
    actual = projected.tensors["W"].producer.attrs["lab"]
    expected = t.Label("k", t.POSITION, extent=("mul", projected.dims["s"], 2))
    assert actual.extent == expected.extent and {actual, original} == {expected, original}
    assert actual != original


@pytest.mark.parametrize("reference", [False, True])
def test_renamed_position_prefixes_preserve_history_without_replaying_the_path(monkeypatch, reference):
    from tensor_engine.defn import blocks, layout
    from unittest.mock import patch

    def cost(n):
        g = te.Graph()
        p, j, r = [g.dim(k, base_size=m) for k, m in zip("pjr", (2, 2*n, 3))]
        x = g.input("x", p, encoding="dense")
        x.layout = ("batch", 5, p)
        ops = [g.reshape(x, (p,), f"part{i}").producer for i in range(n)]
        prim = primitives.of(ops[0])
        labels = prim.defn(ops[0]).out.labels
        before = labels[1]
        roots = {}
        value = t.Input(labels, 0)
        for i, op in enumerate(ops):
            new = t.Label(f"position{i}", t.POSITION, extent=5, width=1)
            value = t.move((labels[0], new, labels[2]), t.Radix((before,), (new,), (before if reference else 5,)), value)
            roots[op] = t.Defn(value)
            before = new
        a = g.concat([op.output for op in ops], (j,), "A")
        v = g.input("v", (p, r), encoding="dense")
        b = g.concat([v]*n, (j, r), "B")
        g.loss(g.mix(a, b, j, "read"), MSE)
        with monkeypatch.context() as edit, patch.object(layout, "_extent", wraps=layout._extent) as visits:
            edit.setattr(prim, "defn", roots.__getitem__)
            hashes = 0
            original = t.Label.__hash__

            def counted(label):
                nonlocal hashes
                hashes += 1
                return original(label)

            edit.setattr(t.Label, "__hash__", counted)
            with patch.object(core, "ask", wraps=core.ask) as calls:
                assert blocks.peers(g)[a.producer] is b.producer
        wire = sum(int(c.args[0].split()[1]) for c in calls.call_args_list if c.args[0].startswith("blocks.images "))
        return visits.call_count, wire, hashes

    for a, b, c in zip(*map(cost, (8, 16, 24))):
        assert 0 < b - a == c - b


@pytest.mark.parametrize("disjoint", [True, False])
def test_transport_precision_is_bound_at_forward_and_group_application(disjoint):
    from tensor_engine.errors import LimitRefusal
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.tp.program import LimitModel
    g, y = _two_blocks(disjoint)
    a, b = y.producer.inputs
    gain = g.scale(b, te.Mono.of(width=-1), "gain")
    g.loss(g.mix(a, gain, g.dims["j"], "result"), MSE)
    g = g.reaching()
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    base = {k: v.base_size for k, v in g.dims.items()}
    model = GraphModel(g, d, rules, Shape(base, {"width": 2**32}, {}))
    data = torch.ones(1, 1, 2)

    def groups():
        return param_groups(model, .01, 1e-8, base_betas=(.9, .999), stock=True)

    def run():
        return model(None, inputs={"x": data.to(model.ctx.dtype)})[0][0]

    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1)
    grad, = torch.autograd.grad(run().sum(), model.params["W__0"])
    assert bool(grad.count_nonzero()) == bool(groups()) == (not disjoint)
    with torch.autocast("cpu", dtype=torch.float16):
        for apply in (run, groups):
            with pytest.raises(DerivationError, match="nonzero concat transport"):
                apply()
    model.half()
    for apply in (run, groups):
        with pytest.raises(DerivationError, match="nonzero concat transport"):
            apply()

    limit = LimitModel(g, d, rules, te.ADAM, base, virtual=2, sample=2)
    with pytest.raises(LimitRefusal, match="along features"):
        limit.forward(torch.ones(1, 1, dtype=torch.long), inputs={"x": data})


def test_each_repeated_concat_operand_must_match_its_own_declared_cut():
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 6, 3))]
    w = g.linear(g.input("x", p, encoding="dense"), p, "W")
    v = g.input("v", (p, r), encoding="dense")
    a = g.concat([w]*3, (j,), "A")
    b = g.concat([v]*3, (j, r), "B")
    g.loss(g.mix(a, b, j, "read"), MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    model = GraphModel(g, d, rules, Shape({k: v.base_size for k, v in g.dims.items()}, {}, {}))

    def apply(widths):
        return model.execute(a.producer, [torch.ones(1, 1, n) for n in widths], 0)

    assert apply((2, 2, 2)).shape == (1, 1, 6)
    for widths in ((1, 3, 2), (2, 3, 1)):
        with pytest.raises(DerivationError, match="executed input shape"):
            apply(widths)


@pytest.mark.parametrize("live", [True, False])
def test_a_nonzero_output_can_be_stationary_when_every_moving_block_has_a_zero_peer(live):
    from tensor_engine.torch_model import GraphModel, Shape
    g = te.Graph()
    p, j, r = [g.dim(k, base_size=n) for k, n in zip("pjr", (2, 4, 3))]
    x = g.input("x", p, encoding="dense")
    w = g.linear(x, p, "W")
    v = g.input("v", (p, r), encoding="dense")
    a = g.concat([x, w], (j,), "A")
    b = g.concat([v, v if live else g.zero(v)], (j, r), "B")
    y = g.mix(a, b, j, "y")
    g.loss(w, MSE)
    g.loss(y, MSE)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    model = GraphModel(g, d, rules, Shape({k: v.base_size for k, v in g.dims.items()}, {}, {}))

    def at(value):
        with torch.no_grad():
            model.params["W__0"].fill_(value)
            return model(None, inputs={"x": torch.ones(1, 1, 2), "v": torch.ones(1, 1, 2, 3)})[0][1]

    assert at(1.).count_nonzero() and bool((at(1.) - at(2.)).count_nonzero()) == live
    assert (onset(g).change["y"] is not None) == live
    expected = te.Mono() if live else None
    assert d.delta["y"] == d.attained_delta["y"] == init_reading(d).delta["y"] == expected
    assert all(step["y"] == expected for step in orders(d, te.ADAM).delta)
    assert ("non-lazy tensor at y" in {s.name for s in d.stated}) == live


def test_a_runtime_dimension_is_bound_at_the_executed_width(monkeypatch):
    from tensor_engine.torch_model import GraphModel, Shape
    g, y = _two_blocks()
    g.loss(y, MSE)
    mid = g.dim("mid", base_size=2, width=1)
    piece = g.reshape(g.linear(g.tensors["x"], mid, "L"), (mid,), "piece")
    extra = g.input("extra", mid, encoding="dense")
    extra.layout = ("batch", 1, mid)
    g.loss(extra, MSE)
    g.loss(piece, MSE)
    prim = primitives.of(piece.producer)
    labels = prim.defn(piece.producer).out.labels
    axis = labels[-1]
    value = t.move(labels, t.Radix((axis,), (axis,), (("input", "extra", 2),)), t.Input(labels, 0))

    def view(op):
        return t.Defn(value, lambda xs, w, ctx: interpret(t.Defn(value), op, xs, w, ctx))

    monkeypatch.setattr(prim, "defn", view)
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert rules["W"].lr is None
    base = {k: v.base_size for k, v in g.dims.items()}

    def run(ratio, width):
        model = GraphModel(g, d, rules, Shape(base, {"width": ratio}, {}))
        return model(None, inputs={"extra": torch.ones(1, 1, width), "x": torch.ones(1, 1, 2)})[0][-1]

    assert run(1, 2).shape == (1, 1, 2)
    assert run(2, 4).shape == (1, 1, 4)
    for ratio, width in ((1, 3), (2, 2)):
        with pytest.raises(DerivationError, match=f"extra axis 2 expected {ratio*2}, got {width}"):
            run(ratio, width)


def test_ray_projection_copies_shared_and_deep_label_extents_once():
    class Counted(int):
        copies = 0

        def __deepcopy__(self, memo):
            Counted.copies += 1
            return self

    g = te.Graph()
    p = g.dim("p", base_size=2)
    w = g.linear(g.input("x", p, encoding="dense"), p, "W")
    g.loss(w, MSE)
    shared = Counted(1)
    for _ in range(12):
        shared = ("add", shared, shared)
    deep = shared
    for _ in range(1200):
        deep = ("add", deep, 1)
    w.producer.attrs["lab"] = t.Label("axis", t.POSITION, extent=deep)
    mapped = g.along({"width": 2}).tensors["W"].producer.attrs["lab"]
    assert Counted.copies == 1
    assert te.graph.count_value(mapped.extent, lambda _: 0) == 4096 + 1200


@pytest.mark.parametrize("refusal", ["negative", "bad_index"])
def test_failed_prefixes_do_not_replay_or_poison_earlier_views(refusal):
    from tensor_engine.defn import blocks, memo
    from unittest.mock import patch

    def cost(n):
        g = te.Graph()
        p = g.dim("p", base_size=2)
        op = g.reshape(g.input("x", p, encoding="dense"), (p,), "view").producer
        labels = primitives.of(op).defn(op).out.labels
        a = labels[-1]
        leaf = t.Input(labels, 0)
        clean = t.move(labels, t.Mod(a, a, 1), leaf)
        ix = t.Mod(a, a, -1) if refusal == "negative" else t.Gat(a, a, (0, 2))
        prefix = t.move(labels, ix, clean)
        if refusal == "negative":
            data = torch.tensor([[[1., 2.]]])
            torch.testing.assert_close(interpret(t.Defn(prefix), op, [data], None, None), data)
        index = blocks.TupleIndex()
        with memo.reading(), patch.object(core, "ask", wraps=core.ask) as calls:
            for _ in range(n):
                prefix = t.move(labels, t.Mod(a, a, 1), prefix)
                assert not blocks._images(op, t.Defn(prefix), index)
            assert blocks._images(op, t.Defn(clean), index)
        return sum(int(c.args[0].split()[1]) for c in calls.call_args_list if c.args[0].startswith("blocks.images "))

    assert 0 < cost(8) == cost(24)


@pytest.mark.parametrize("spelling", ["direct", "shared", "unresolved"])
def test_a_shared_count_retains_the_build_threshold_on_a_sliced_projection(spelling):
    from tensor_engine import index_maps
    size = source = ("input", "x", 1)
    if spelling == "shared":
        for _ in range(7):
            size = ("floordiv", ("add", size, size), 2)
    if spelling == "unresolved":
        for _ in range(10):
            size = ("floordiv", ("add", size, size, 1), 2)
    g = te.Graph()
    p = g.dim("p", base_size=3)
    x = g.input("x", p, encoding="dense")
    x.layout = ("batch", size, p)
    g.least_built = {source: 1}
    h = g.linear(x, p, "W")
    g.loss(g.slice(h, (p,), "cut", position_index=(1, slice(1, None))), MSE)
    d = te.derive_for(g, te.ADAM)
    assert te.parameterize(d, te.ADAM)["W"].lr == te.Mono()
    if spelling == "unresolved":
        assert "read thresholds undetermined" in {s.name for s in d.stated}
    else:
        assert index_maps.uncertified_builds(g) == ((source, 1, 2),)
        assert "build below certified reads" in {s.name for s in d.stated}


def test_rejected_view_prefixes_are_not_rewalked_by_layout_or_transport(monkeypatch):
    from tensor_engine.defn import blocks, layout, memo
    from unittest.mock import patch

    class Arguments(tuple):
        visits = 0

        def __iter__(self):
            Arguments.visits += 1
            return super().__iter__()

    def cost(n):
        g, _ = _two_blocks()
        a = g.tensors["A"]
        ops = [g.reshape(a, a.dims, f"v{i}").producer for i in range(n)]
        prim = primitives.of(ops[0])
        labels = prim.defn(ops[0]).out.labels
        axis = labels[-1]
        source = t.Input(labels, 0)
        prefix = t.move(labels, t.Gat(axis, axis, slice(0, None, 2)), source)
        roots = {}
        Arguments.visits = 0
        with memo.reading(), monkeypatch.context() as edit:
            edit.setattr(prim, "defn", roots.__getitem__)
            for op in ops:
                prefix = t.Move(labels, Arguments([prefix]), t.Mod(axis, axis, 1))
                roots[op] = t.Defn(prefix)
                assert layout.output_layout(op, roots[op]) is None
            visits = Arguments.visits
            with patch.object(core, "ask", wraps=core.ask) as calls:
                assert a.producer not in blocks.peers(g)
            assert not any(" copy " in c.args[0] for c in calls.call_args_list if c.args[0].startswith("blocks.gain "))
        return visits

    a, b, c = map(cost, (8, 16, 24))
    assert 0 < b - a == c - b


def test_a_disconnected_zero_projection_cannot_be_pruned_as_an_identity():
    g, y = _two_blocks()
    g.params["W"].zero_init = True
    g.loss(y, MSE)
    with pytest.raises(DerivationError, match="W: zero at init .* not the identity"):
        te.derive_for(g, te.ADAM)


@pytest.mark.parametrize("depth", [4, 8])
@pytest.mark.parametrize("operation", ["slice", "quotient", "convolution"])
def test_shared_read_counts_must_be_defined_before_substitution(depth, operation):
    from tensor_engine import index_maps
    size = 1
    for _ in range(depth):
        size = ("add", size, size)
    for step in (1, 0):
        expr = {"slice": ("slice", size, None, None, step),
                "quotient": ("add", size, ("floordiv", 1, step)),
                "convolution": ("conv", size, 1, step, 0, 1)}[operation]
        if step:
            assert te.graph.count_value(expr, lambda v: v) >= 1
        else:
            with pytest.raises(ValueError if operation == "slice" else ZeroDivisionError):
                te.graph.count_value(expr, lambda v: v)
        assert index_maps.at_least(expr, 1) == bool(step)


@pytest.mark.parametrize("free", [True, False])
def test_optimizer_groups_use_the_same_resolved_transport_as_forward(free):
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    g, y = _two_blocks(False)
    a, b = y.producer.inputs
    gain = g.scale(b, None if free else te.Mono(), "gain")
    g.loss(g.mix(a, gain, g.dims["j"], "result"), MSE)
    g = g.reaching()
    d = te.derive_for(g, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    model = GraphModel(g, d, rules, Shape({k: v.base_size for k, v in g.dims.items()}, {"width": 1}, {}))

    def groups():
        return param_groups(model, .01, 1e-8, base_betas=(.9, .999), stock=True)

    def run():
        return model(None, inputs={"x": torch.ones(1, 1, 2, dtype=model.ctx.dtype)})[0][0]

    assert model.factor(model.graph.tensors["gain"].producer) == 1 and run().isfinite().all()
    assert {group["name"] for group in groups()} == {"W__0", "Z__0"}
    if free:
        model.half()
        model.factors["gain"] = 2.**-32
        for apply in (run, groups):
            with pytest.raises(DerivationError, match="nonzero concat transport"):
                apply()


@pytest.mark.parametrize("bound", [False, True])
def test_each_movement_prefix_reuses_the_same_unchanged_count(monkeypatch, bound):
    from tensor_engine.defn import blocks
    from unittest.mock import patch

    def cost(n):
        g = te.Graph()
        p, j, r = [g.dim(k, base_size=m) for k, m in zip("pjr", (2, 2*n, 3))]
        x = g.input("x", p, encoding="dense")
        ops = [g.reshape(x, (p,), f"part{i}").producer for i in range(n)]
        prim = primitives.of(ops[0])
        labels = prim.defn(ops[0]).out.labels
        size = labels[-1] if bound else 2
        for _ in range(n):
            size = ("floordiv", ("add", size, size), 2)
        roots = {}
        value = t.Input(labels, 0)
        for op in ops:
            value = t.move(labels, t.Mod(labels[-1], labels[-1], extent=size), value)
            roots[op] = t.Defn(value)
        a = g.concat([op.output for op in ops], (j,), "A")
        v = g.input("v", (p, r), encoding="dense")
        b = g.concat([v]*n, (j, r), "B")
        g.loss(g.mix(a, b, j, "read"), MSE)
        with monkeypatch.context() as edit, patch.object(core, "ask", wraps=core.ask) as calls:
            edit.setattr(prim, "defn", roots.__getitem__)
            assert blocks.guarded(g)[a.producer] is b.producer
        return sum(int(c.args[0].split()[1]) for c in calls.call_args_list if c.args[0].startswith("blocks.images "))

    a, b, c = map(cost, (8, 16, 24))
    assert 0 < b - a == c - b


def test_frontend_checks_rendered_and_installed_concat_gains(monkeypatch):
    from tensor_engine import frontend
    from tensor_engine.parameterization import factor_branches
    monkeypatch.setattr(frontend, "_MULTIPLIERS", {})

    def build(n):
        return Pair(n, True, False, marker=True)

    tr = te.trace(build, lambda m: (torch.randint(0, 64, (2, 8)),), (32, 64), {"idx": "BT"},
                  objective=te.CROSS_ENTROPY)
    d = te.derive_for(tr.graph, te.ADAM)
    rules = te.parameterize(d, te.ADAM)
    assert d.factors["gain"] == te.Mono()
    # Adam also carries the common gradient scale; compare the relative block orders.
    assert rules["qr.weight"].eps == rules["q.weight"].eps + te.Mono.of(width=Fraction(-1, 2))
    branches = factor_branches(d)
    scale = {"width": 64}
    model = build(64)
    tr.apply_multipliers(model, rules, scale, d.factors, branches=branches, derivation=d)
    with pytest.raises(DerivationError, match="nonzero concat transport"):
        tr.init_plan(model, rules, scale)

    def groups():
        return tr.param_groups(model, rules, scale, .01, 1e-8, reference=scale, base_betas=(.9, .999), stock=True)

    tr.set_multipliers(d.factors, scale, branches=branches)
    assert tr.init_plan(model, rules, scale) and groups()
    tiny = {"gain": te.Mono.of(width=-200)}
    tr.set_multipliers(tiny, scale, branches=branches)
    for apply in (lambda: tr.apply_multipliers(build(64), rules, scale, tiny, branches=branches, derivation=d),
                  lambda: tr.init_plan(model, rules, scale), groups):
        with pytest.raises(DerivationError, match="nonzero concat transport"):
            apply()


def test_shared_scalar_transport_roots_share_one_program_per_binding(monkeypatch):
    from tensor_engine.defn import blocks
    from unittest.mock import patch

    def cost(n):
        g, _ = _two_blocks()
        a, b = g.tensors["A"], g.tensors["B"]
        ops = [g.scale(a, te.Mono(), f"v{i}").producer for i in range(n)]
        for i, op in enumerate(ops):
            g.loss(g.mix(op.output, b, g.dims["j"], f"read{i}"), MSE)
        prim = primitives.of(ops[0])
        value = t.Input(prim.defn(ops[0]).out.labels, 0)
        roots = {}
        for op in ops:
            value = t.co("mul", value, t.Const((), 1.))
            roots[op] = t.Defn(value)
        with monkeypatch.context() as edit, patch.object(core, "ask", wraps=core.ask) as calls:
            edit.setattr(prim, "defn", roots.__getitem__)
            shared = set(t.walk(value))
            with patch.object(t, "children", wraps=t.children) as visits:
                assert len(blocks.readers(g)) == n + 1
        return (sum(c.args[0].count("co mul") for c in calls.call_args_list),
                sum(c.args[0] in shared for c in visits.call_args_list))

    for a, b, c in zip(*map(cost, (8, 16, 24))):
        assert 0 < b - a == c - b

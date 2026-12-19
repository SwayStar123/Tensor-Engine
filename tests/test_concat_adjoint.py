"""Contraction adjoints restrict to matching blocks, independently of the optimizer."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import tensor_engine as te
from tensor_engine import core, measurable, primitives, rule_memo, solve
from tensor_engine.assumptions import (CONTRACTED_CONCAT_AXIS, EPS_DAMPED_ONSET, INPUT_PROPORTIONAL_UPDATE,
                                       REPRESENTATIVE_SELECTION, Assumptions)
from tensor_engine.calculus import ADAM_MINI
from tensor_engine.defn import blocks, term as t
from tensor_engine.errors import DerivationError
from tensor_engine.defn.run import interpret
from tensor_engine.objectives import MSE
from tensor_engine.onset import _live_gradients, _values, init_reading, onset, orders


class Pair(nn.Module):
    def __init__(self, n, joined):
        super().__init__()
        self.h = n // 4
        self.joined = joined
        self.embed = nn.Embedding(64, n)
        self.q, self.qr, self.k, self.v = [nn.Linear(n, n, bias=False) for _ in range(4)]
        self.kr = nn.Linear(n, 4, bias=False)
        self.head = nn.Linear(n, 64, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        batch, seq, _ = x.shape

        def heads(y):
            return y.view(batch, seq, self.h, 4).transpose(1, 2)

        q, qr, k, v = heads(self.q(x)), heads(self.qr(x)), heads(self.k(x)), heads(self.v(x))
        kr = self.kr(x).unsqueeze(2).expand(batch, seq, self.h, 4).transpose(1, 2)
        if self.joined:
            scores = torch.cat((q, qr), -1) @ torch.cat((k, kr), -1).transpose(-1, -2)
        else:
            scores = q @ k.transpose(-1, -2) + qr @ kr.transpose(-1, -2)
        y = scores.softmax(-1) @ v
        return self.head(y.transpose(1, 2).reshape(batch, seq, -1))


def test_a_shared_key_sets_its_matching_query_epsilon_in_both_spellings():
    opt = te.Assignment([(lambda p, g: p.name == "embed.weight", te.ADAM, None),
                         (lambda p, g: True, te.MUON, None)], "split")

    def rules(joined):
        trace = te.trace(lambda n: Pair(n, joined), lambda m: (torch.randint(0, 64, (2, 8)),),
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
    inputs = []

    def join(label, axes, prefix):
        x = g.input(prefix + "x", source, encoding="dense")
        args = []
        for i, axis in enumerate(axes):
            y = g.linear(x, (axis.dim, label.dim), f"{prefix}{i}")
            if prefix == "V" and i == 1:
                y = g.scale(y, te.Mono.of(width=power), name="scaled")
            args.append(t.Input((t.B, t.P, axis, label), len(inputs)))
            inputs.append(y)
        if prefix == "V":
            if form == "rectified":
                args[1] = t.co("relu", args[1])
            if form == "sum":
                args[1] = t.co("silu", args[1])
            if form == "reverse":
                args[0] = t.co("tanh", args[0])
        return t.move((t.B, t.P, joined, label), t.Cat(joined, axes), *args)

    a = join(left, cuts, "W")
    b = join(right, cuts[::-1] if mismatch else cuts, "V")
    if form == "dot":
        out = t.ein((t.B, t.P, left), a, b)
    elif form == "sum":
        out = t.red("sum", (joined,), t.co("mul", a, b))
    elif form == "reverse":
        out = t.ein((t.B, t.P, right, left), b, a)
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
    # With a unit seed and constant peer entries, every W gradient sums five equal terms.
    xs = [torch.ones(1, 1, n, k, dtype=torch.float64, requires_grad=True) for k in (2, 5) for n in (3, 4)]
    xs[-1] = xs[-1] * 2.**power
    y = interpret(definition, None, xs, None, None)
    a, b = torch.autograd.grad(y.sum(), xs[:2])
    va = xs[2].tanh() if form == "reverse" else xs[2]
    vb = torch.nn.functional.silu(xs[3]) if form == "sum" else xs[3]
    torch.testing.assert_close(a, va.sum(-1, keepdim=True).expand_as(a))
    torch.testing.assert_close(b, vb.sum(-1, keepdim=True).expand_as(b))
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


def test_without_core_unequal_blocks_are_not_certified(monkeypatch):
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
    from collections import Counter
    g, _ = _mix()
    # Another independent pair of joins in the same graph.
    x = g.input("second", g.dim("in", base_size=3), encoding="dense")
    part, joint = g.dim("part", base_size=2), g.dim("j", base_size=4)

    def join(name, width):
        d = g.dim(name, base_size=width)
        return g.concat([g.linear(x, (part, d), f"{name}{i}") for i in range(2)], (joint, d), name)

    g.loss(g.mix(join("a", 3), join("b", 4), joint, "response"), MSE)
    d = te.derive_for(g, te.ADAM)
    visits = Counter()
    read = blocks._join

    def counted(op):
        visits[op.output.name] += 1
        return read(op)
    monkeypatch.setattr(blocks, "_join", counted)
    checked = solve.evaluate(g, d.scales, d.assumptions)
    assert checked.grad == d.grad and blocks.MOMENTS in checked.stated
    assert visits == Counter(op.output.name for op in g.ops)

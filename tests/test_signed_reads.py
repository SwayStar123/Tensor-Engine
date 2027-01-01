"""Loss gradients through reconverging, differently indexed paths."""
import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import (ADAM, CROSS_ENTROPY, MSE, SGD, SHAMPOO2, Assumptions, CoreUnavailableWarning, Graph,
                           Mono, certificate, core, derive, derive_for, onset, parameterize, rule_memo, solve)
from tensor_engine.defn.signed_reads import cancelled
from tensor_engine.primitives import of
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.frontend import trace


def antisymmetric(z):
    return z - z.transpose(1, 2)


def matrix(z):
    z = z.permute(0, 3, 1, 2)
    return z - z.mT


def cotangent(out):
    # Independent integer entries: no roundoff in the signed broadcast reduction.
    return torch.randint(-20, 21, out.shape, generator=torch.Generator().manual_seed(42)).to(out)


def example(read, rows=False, project=lambda a: a):
    class Module(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W = nn.Linear(width, 3, bias=False)

        def forward(self, x, y):
            a = project(self.W(x))
            z = y + (a[:, :, None, :] if rows else a[:, None, None, :])
            return read(z)

    def inputs(m):
        size = (2, 3) if rows else (2,)
        x = (torch.arange(m.W.in_features) % 4 + 1).float().expand(*size, -1)
        if rows:
            x = x + torch.arange(3).square().reshape(-1, 1)
        return x, torch.randn(2, 3, 3, 3)

    m = Module(8)
    out = m(*inputs(m))
    if isinstance(out, tuple):
        out = out[0]
    grad, = torch.autograd.grad(out, m.W.weight, cotangent(out))
    graph = trace(Module, inputs, (8, 16), dict(x="BHF" if rows else "BF", y="BHWF"), objective=MSE).graph
    return graph, grad


@pytest.mark.parametrize("read", [
    antisymmetric, matrix, lambda z: z.transpose(1, 2) - z, lambda z: torch.sub(z, z.transpose(1, 2)),
    lambda z: z + (-1) * z.permute(0, 2, 1, 3), lambda z: z - z.flip(1),
    lambda z: (antisymmetric(z), -z), lambda z: (antisymmetric(z), torch.sigmoid(z)),
])
def test_cancelled_broadcast_gets_no_gradient_or_step(read):
    graph, grad = example(read)
    assert not grad.any()
    d = derive_for(graph, ADAM)
    w = d.params["W.weight"]
    assert (d.grad["W.weight"], w.grad, w.mu) == (None, None, None)
    assert "W.weight" in d.unstepped and "W.weight" not in d.gradient_uses
    assert solve.position_reads(graph)[0][graph.tensors["W.weight"]].unread
    assert parameterize(d, ADAM)["W.weight"].lr is None


def test_reflection_symmetric_but_not_constant():
    graph, grad = example(lambda z: z - torch.flip(input=z, dims=(1,)), rows=True,
                          project=lambda a: a + a.flip(1))
    assert not grad.any()
    d = derive_for(graph, ADAM)
    assert d.params["W.weight"].grad is None and "W.weight" in d.unstepped


@pytest.mark.parametrize("read, rows", [
    (lambda z: z - 2 * z.transpose(1, 2), False), (antisymmetric, True),
    (lambda z: z.flip(1) - z.flip(1).flip(1), True),
])
def test_surviving_broadcast_keeps_its_conditional_gradient(read, rows):
    graph, grad = example(read, rows)
    assert grad.any()
    d = derive_for(graph, ADAM)
    assert d.params["W.weight"].grad == Mono() and d.params["W.weight"].mu is not None
    audit = solve.evaluate(graph, d.scales, d.assumptions, d.evaluated_factors)
    for result in (d, audit):
        assert "consumer-sum noncancellation" in {s.name for s in result.param_stated["W.weight"]}
    if not rows:
        assert "consumer-sum noncancellation" in {s.name for s in derive(graph).param_stated["W.weight"]}


def test_lag_difference_only_trains_the_varying_projection(monkeypatch):
    class Difference(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W = nn.Linear(width, 3, bias=False)
            self.V = nn.Linear(width, 3)

        def forward(self, x, y):
            z = self.V(y) + self.W(x)[:, None, None, :]
            return z - z.roll(1, 1)

    def inputs(m):
        n = m.W.in_features
        return torch.randn(2, n), torch.randn(2, 4, 3, n)

    m = Difference(8)
    out = m(*inputs(m))
    w, v, b = torch.autograd.grad(out, (m.W.weight, m.V.weight, m.V.bias), cotangent(out))
    assert not w.any() and v.any() and not b.any()
    g = trace(Difference, inputs, (8, 16), dict(x="BF", y="BHWF"), objective=MSE).graph
    d, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    assert d.params["W.weight"].grad is None and d.params["V.weight"].grad == Mono()
    assert d.params["V.bias"].grad is None and "V.bias" in d.unstepped
    assert {v.owner for e in emitted for v in e.variables if v.kind == "mu"} == {"V.weight"}

    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True), pytest.warns(CoreUnavailableWarning):
        fallback = derive_for(g, ADAM)
    assert not fallback.unstepped and all(r.lr is not None for r in parameterize(fallback, ADAM).values())
    assert {core.UNAVAILABLE.name, "consumer-sum noncancellation"} <= {s.name for s in fallback.stated}


def test_an_activation_named_neg_is_not_proof_of_negation(monkeypatch):
    from tensor_engine import torch_ops
    from tensor_engine.activations import ACTIVATIONS

    monkeypatch.setitem(ACTIVATIONS, "neg", ACTIVATIONS["identity"])
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "neg", torch_ops.ACTIVATIONS["identity"])
    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    h = g.act(x, "neg")
    # Exercise the kernel guard independently of the unit-gain boundary.
    monkeypatch.setitem(vars(of(h.producer)), "unit_constant", False)
    g.loss(g.add(x, h), MSE)
    a = torch.ones(1, 2, 3, requires_grad=True)
    b = of(h.producer).run(h.producer, [a], None, None)
    grad, = torch.autograd.grad((a + b).sum(), a)
    assert grad.all() and x not in cancelled(g).tensors


def test_without_core_no_signed_cut(monkeypatch):
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True):
        from tensor_engine.errors import FrontendError
        from tensor_engine.primitives import traced_functions
        assert torch.flip not in traced_functions() and torch.Tensor.flip not in traced_functions()
        with pytest.raises(FrontendError, match="flip"):
            example(lambda z: z - torch.flip(input=z, dims=(1,)))
        graph, _ = example(antisymmetric)
        assert not cancelled(graph).tensors
        assert not solve.position_reads(graph)[0][graph.tensors["W.weight"]].unread
        with pytest.warns(CoreUnavailableWarning):
            d = derive_for(graph, ADAM)
        assert core.UNAVAILABLE in d.stated and "W.weight" not in d.unstepped
        assert d.params["W.weight"].mu is not None and parameterize(d, ADAM)["W.weight"].lr is not None
        assert "consumer-sum noncancellation" in {s.name for s in d.stated}
        with pytest.warns(CoreUnavailableWarning):
            plain = derive(graph)
        audit = solve.evaluate(graph, d.scales, d.assumptions, d.evaluated_factors)
        for result in (plain, audit):
            assert {core.UNAVAILABLE.name, "consumer-sum noncancellation"} <= {s.name for s in result.stated}


def test_symmetric_sum_on_a_shared_dag_and_independent_boundary():
    """2**25 paths, no singleton axis. Cutting a summand or seeding the sum independently breaks cancellation."""

    g = Graph()
    d = g.dim("d", base_size=3)
    x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
    x.layout = y.layout = ("batch", 4, 4, d)

    def transpose(t):
        return g.reshape(t, (d,), t.name + "_T", order=(0, 2, 1, 3))

    a = x
    for i in range(25):
        a = g.add(a, a, f"double{i}")
    sym = g.add(a, transpose(a), "sym")
    z = g.add(y, sym, "z")
    g.loss(g.add(z, g.scale(transpose(z), Mono(), base_factor=-1), "out"), MSE)
    from tensor_engine.onset import loss_ignored
    dead = loss_ignored(g)
    assert x.name in dead and y.name not in dead and sym.name not in dead
    assert solve.position_reads(g)[0][x].unread
    assert x not in cancelled(g, frozenset({(id(sym.producer), 1)})).tensors
    g.loss(z, MSE)
    assert x not in cancelled(g).tensors


@pytest.mark.parametrize("complete", [True, False])
def test_three_axis_orbit_projector(complete):
    """The cyclic sum of a nonconstant volume is invariant; omitting one copy breaks the symmetry."""
    def cycle(t):
        return t.permute(0, 2, 3, 1, 4)

    class Volume(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W = nn.Linear(width, 2, bias=False)

        def forward(self, x, y):
            a = self.W(x)
            z = y + a + cycle(a)
            if complete:
                z = z + cycle(cycle(a))
            return z - cycle(z)

    def inputs(m):
        return torch.randn(2, 3, 3, 3, m.W.in_features), torch.randn(2, 3, 3, 3, 2)

    m = Volume(8)
    out = m(*inputs(m))
    grad, = torch.autograd.grad(out, m.W.weight, cotangent(out))
    assert bool(grad.any()) != complete
    g = trace(Volume, inputs, (8, 16), dict(x="BDHWF", y="BDHWF"), objective=MSE).graph
    d = derive_for(g, ADAM)
    assert d.params["W.weight"].grad == (None if complete else Mono())
    assert ("W.weight" in d.unstepped) == complete
    if not complete:
        assert "consumer-sum noncancellation" in {s.name for s in d.param_stated["W.weight"]}


def test_a_branch_with_a_unit_multiplier_can_break_affine_cancellation():
    """Identity on an RMS-two input gets a factor of one half in a unit execution."""
    from copy import deepcopy
    from tensor_engine import UnitInit, provenance
    from tensor_engine.assumptions import Decision

    g = Graph()
    n, d = g.dim("n", base_size=8, width=1), g.dim("d", base_size=3)
    x = g.input("x", n, encoding="dense")
    h = g.scale(g.linear(x, d, "W"), Mono(), "twice", base_factor=2)
    a = g.act(h, "identity", "normalized")
    b = g.scale(h, Mono(), "negative", base_factor=-1)
    joined = deepcopy(g)
    joined.loss(joined.add(joined.tensors[a.name], joined.tensors[b.name]), MSE)
    # The unscaled sum is still refused. Execute its two branches before joining them as a torch loss.
    g.loss(a, MSE)
    g.loss(b, MSE)
    prefix = derive_for(g, ADAM)
    shape = Shape({"n": 8, "d": 3}, {"width": 1.0}, {})
    model = GraphModel(g, prefix, parameterize(prefix, ADAM, UnitInit()), shape, unit=True, seq_len=2)
    (left, right), _ = model(None, inputs={"x": torch.ones(1, 2, 8)})
    grad, = torch.autograd.grad((left + right).sum(), model.params[model.key("W", 0)])
    assert model.op_scale[(a.producer, 0)] == pytest.approx(.5) and grad.any()
    result = derive_for(joined, ADAM)
    assert result.params["W"].grad == Mono() and "W" not in result.unstepped
    refused = parameterize(result, ADAM, UnitInit())["W"].refused
    assert refused and not any("identically zero" in why for why in refused)
    name = provenance.NONCANCELLING.name
    assert {o.outcome for o in result.decided if o.name == name} == {Decision.UNDECIDED}
    assert joined.loss_inputs[0].name in {t for s in result.stated if s.name == name for t in s.at}


def test_empty_axis_permutations_preserve_the_input():
    graph, grad = example(lambda z: torch.flip(input=z.flip(()), dims=()))
    assert grad.any() and derive_for(graph, ADAM).params["W.weight"].grad == Mono()


def test_a_near_constant_multiplier_is_not_an_exact_opposite():
    from tensor_engine.errors import FrontendError

    class Contrast(nn.Module):
        def __init__(self, width, changed_at=16):
            super().__init__()
            self.W = nn.Linear(width, 3, bias=False)
            self.c = -1. - (2. ** -21 if width >= changed_at else 0.)

        def forward(self, x, y):
            z = y + self.W(x)[:, None, None, :]
            return z + self.c * z.transpose(1, 2)

    def inputs(m):
        return torch.ones(2, m.W.in_features), torch.randn(2, 3, 3, 3)

    m = Contrast(16)
    grad, = torch.autograd.grad(m(*inputs(m)).sum(), m.W.weight)
    assert grad.all()
    layouts = dict(x="BF", y="BHWF")
    with pytest.raises(FrontendError, match="exact constant"):
        trace(Contrast, inputs, (8, 16), layouts, objective=MSE)
    traced = trace(lambda n: Contrast(n, 64), inputs, (8, 16), layouts, objective=MSE)
    with pytest.raises(FrontendError, match="exact constant"):
        traced.check_forward(Contrast(64), {"width": 64})


def test_an_inexact_product_does_not_fuse_to_an_exact_opposite():
    a, b = 1 + 2. ** -24, 1 - 2. ** -24 + 2. ** -48
    graph, grad = example(lambda z: z - (z.transpose(1, 2) * a) * b)
    assert a * b == 1 and grad.any()
    d = derive_for(graph, ADAM)
    assert d.params["W.weight"].grad == Mono() and parameterize(d, ADAM)["W.weight"].lr is not None


def _shared_read(factor, shifted):
    class Shared(nn.Module):
        def __init__(self, width):
            super().__init__()
            features = 3 if shifted == "period" else width
            self.V = nn.Linear(width, features, bias=False)
            self.b = nn.Parameter(torch.randn(features))

        def forward(self, x, y):
            a = x + (self.b.detach() if shifted == "detach" else self.b)
            b = self.V(y) + self.b
            if shifted == "period":
                return a - b.roll((1, 3), (1, -1))
            if shifted == "conjugate":
                return a.flip(-1).roll(1, -1) - b.roll(-1, -1).flip(-1)
            return a - factor * b.transpose(1, 2)

    def inputs(m):
        return torch.randn(2, 3, 3, m.b.numel()), torch.randn(2, 3, 3, m.V.in_features)

    m = Shared(8)
    out = m(*inputs(m))
    grad, = torch.autograd.grad(out, m.b, cotangent(out))
    assert bool(grad.any()) == (factor != 1 or shifted == "detach")
    g = trace(Shared, inputs, (8, 16), dict(x="BHWF", y="BHWF"), objective=MSE).graph
    d, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    return g, d, emitted


@pytest.mark.parametrize("factor, shifted", [
    (1, False), (2, False), (1, "conjugate"), (1, "period"),
])
def test_shared_storage_total_is_not_an_individual_zero(factor, shifted, monkeypatch):
    from tensor_engine.onset import invariances

    g, d, emitted = _shared_read(factor, shifted)
    # The live projection forces a width solve. No checked update for a cancelled total.
    report, = certificate.check(emitted)
    assert {v.owner for v in report.verdicts if v.kind == "mu"} == (
        {"V.weight"} if factor == 1 else {"V.weight", "b"})
    assert not invariances(g).null_uses
    assert d.params["b"].grad == (None if factor == 1 else Mono.of(width=-1))
    assert (parameterize(d, ADAM)["b"].lr is None) == (factor == 1)
    certified = {v.kind for v, status in report.verdicts.items() if v.owner == "b" and status == "certified"}
    assert certified == ({"sigma"} if factor == 1 else {"sigma", "mu"})
    # This upper-change LP has no attained-change row. Its mu is not evidence for the gradient sum.
    assert not any(v.kind.startswith("A") for v in emitted[0].variables)
    if factor == 1 and not shifted:
        with monkeypatch.context() as patch, rule_memo.scope(fresh=True):
            patch.setattr(core, "_LIB", None)
            with pytest.warns(CoreUnavailableWarning):
                fallback = derive_for(g, ADAM)
            assert core.UNAVAILABLE in fallback.stated and "b" not in fallback.unstepped
        # An unrelated repeated block does not change the bias's storage binding.
        from tensor_engine.onset import untrained
        feature = g.dim("extra", base_size=4)
        stream = g.stream(g.input("extra_x", feature, encoding="dense"), "stream", Mono.of(depth=1))
        g.loss(g.residual(stream, g.act(stream, "tanh"), "residual"), MSE)
        assert "b" in untrained(g)
        # Execute a detached occurrence; its live peer still contributes a gradient.
        detached, live, _ = _shared_read(1, "detach")
        assert not invariances(detached).null["b"] and live.params["b"].grad is not None


def test_surviving_shared_joins_charge_their_common_owner(monkeypatch):
    from tensor_engine import affine_lineage, provenance

    g = Graph()
    d = g.dim("d", base_size=3)
    h = g.linear(g.input("x", g.dim("n", base_size=8, width=1), encoding="dense"), d, "W")
    source, joins = h, set()
    for i in range(8):
        joins.add(h.name)
        h = g.add(h, h, f"double{i}")
    for i in range(16):
        h = g.add(h, source, f"wide{i}")
    g.loss(h, MSE)
    calls, expand = [], affine_lineage._Lineage.expand

    def counted(self, t):
        if self.fixed:
            calls.append(t)
        return expand(self, t)

    with monkeypatch.context() as patch:
        patch.setattr(affine_lineage._Lineage, "expand", counted)
        provenance.correlated_operands(g)
    assert len(calls) <= len(g.tensors)
    result = derive_for(g, ADAM)
    assert result.params["W"].grad == Mono()
    assert {t for s in result.param_stated["W"] if s.name == "consumer-sum noncancellation" for t in s.at} == joins


@pytest.mark.parametrize("divisor", [8, 10])
def test_division_does_not_turn_a_rounded_reciprocal_into_an_exact_copy(divisor):
    graph, grad = example(lambda z: z / divisor - (1 / divisor) * z.transpose(1, 2))
    exact = divisor == 8
    assert bool(grad.any()) != exact
    d = derive_for(graph, ADAM)
    assert ("W.weight" in d.unstepped) == exact
    assert (d.params["W.weight"].grad is None) == exact


@pytest.mark.parametrize("alpha, rounded", [(41, False), (41, True), (8, True)])
def test_alpha_on_a_broadcast_parameter_preserves_the_unscaled_input(alpha, rounded):
    class Shift(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W = nn.Linear(width, 3, bias=False)
            self.b = nn.Parameter(torch.randn(3))

        def forward(self, x, y):
            z = y + self.W(x)[:, None, None, :]
            other = z.transpose(1, 2)
            if rounded:
                other = (other * (1 / alpha)) * alpha
            return torch.add(z, self.b, alpha=alpha) - other

    def inputs(m):
        return torch.randn(2, m.W.in_features), torch.randn(2, 3, 3, 3)

    m = Shift(8)
    out = m(*inputs(m))
    w, b = torch.autograd.grad(out, (m.W.weight, m.b), cotangent(out))
    exact = not rounded or alpha == 8
    assert bool(w.any()) != exact and b.any()
    g = trace(Shift, inputs, (8, 16), dict(x="BF", y="BHWF"), objective=MSE).graph
    d = derive_for(g, ADAM)
    assert (d.params["W.weight"].grad is None) == exact and d.params["b"].grad is not None


def test_a_second_reflected_axis_cannot_appear_only_in_a_later_build():
    from tensor_engine.errors import FrontendError

    class Vary(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W = nn.Linear(width, 3, bias=False)
            self.axes = (1,) if width == 8 else (1, 2)

        def forward(self, x):
            z = self.W(x)
            return z - z.flip(*self.axes)

    with pytest.raises(FrontendError, match="fixed axes"):
        trace(Vary, lambda m: (torch.randn(2, 3, 3, m.W.in_features),), (8, 16), dict(x="BHWF"), objective=MSE)


def test_independent_shared_joins_charge_all_owners(monkeypatch):
    count = 8

    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", g.dim("n", base_size=8, width=1), encoding="dense")
    from dataclasses import replace
    visits, comparisons = [], []

    class Sites(tuple):
        def __eq__(self, other):
            equal = super().__eq__(other)
            if not equal and len(self) == len(other):
                comparisons.append(len(self))
            return equal

        def __hash__(self):
            visits.append(len(self))
            return super().__hash__()

    build = solve.consumer_sum_noncancellation

    def counted(sums):
        premise = build(sums)
        return replace(premise, at=Sites(premise.at))

    monkeypatch.setattr(solve, "consumer_sum_noncancellation", counted)
    owners = {f"p{i}" for i in range(count)}
    heads = [g.linear(x, d, name) for name in sorted(owners)]
    for h in heads:
        g.loss(g.add(h, h), MSE)
    result = derive_for(g, ADAM)
    assert sum(visits) <= 2 * count  # constant traversals of the sites, not one per owner
    for name in owners:
        assert result.params[name].grad == Mono()
        assert {t for s in result.param_stated[name] if s.name == "consumer-sum noncancellation"
                for t in s.at} == owners

    # Distinct readings can share all but the last site. Compare them only at the
    # statement table, not afresh for every owner in their common prefix.
    for last in sorted(owners)[-2:]:
        solve._state_consumer_sums(result, names=owners - {last}, recurrence=True)
    assert sum(comparisons) <= 2 * count


def test_cancelled_zero_bias_chain_is_bypassed_as_a_whole():
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 4, d)
    z = x
    for i in range(24):
        z = g.bias(z, f"b{i}")
    g.return_inputs.append(z)
    g.require_unit(g.tensors["b3"])
    g.require_unit(z)
    flipped = g.spatial_transform(z, "reverse", ("roll", (None,), (1,)), input_shape=x.layout)
    g.loss(g.add(z, g.scale(flipped, Mono(), base_factor=-1), "delta"), MSE)
    stepped, _, reasons = solve.unstepped_graph(g, None)
    assert set(reasons) == set(g.params) and not stepped.params
    assert stepped.return_inputs == stepped.unit_tensors == [stepped.tensors["x"]]
    assert stepped.tensors["reverse"].producer.inputs == (stepped.tensors["x"],)


def test_integer_coefficients_agree_in_both_directions():
    from tensor_engine import affine_lineage

    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    large = g.scale(x, Mono(), "large", base_factor=2**53 + 1)
    opposite = g.scale(x, Mono(), "opposite", base_factor=-(2**53))
    residual = g.add(large, opposite, "residual")
    g.loss(residual, MSE)
    assert list(affine_lineage.terms(residual, lambda _: False).values()) == [1]
    assert x not in cancelled(g).tensors


@pytest.mark.parametrize("intermediate", [False, True])
def test_a_movements_declared_frame_cannot_override_the_actual_roll_period(intermediate):
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 4, d)
    source, a = x, torch.ones(1, 4, 3, requires_grad=True)
    declared = ("batch", d, 4)
    if intermediate:
        source = g.spatial_transform(x, "first", ("roll", (0,), (1,)), input_shape=declared)
    moved = g.spatial_transform(source, "moved", ("roll", (3,), (1,)), input_shape=declared)
    g.loss(g.add(source, g.scale(moved, Mono(), base_factor=-1)), MSE)
    original = of(source.producer).run(source.producer, [a], None, None) if intermediate else a
    b = of(moved.producer).run(moved.producer, [original], None, None)
    grad, = torch.autograd.grad(original - b, a, cotangent(a))
    assert grad.any() and x not in cancelled(g).tensors


def test_without_core_a_dominance_candidate_keeps_the_premise(monkeypatch):
    from dataclasses import replace
    from tensor_engine.activations import ACTIVATIONS

    # The registry caches parity for the lifetime of the loaded library. Use fresh entries
    # so the simulated missing library neither inherits nor poisons the process's parity.
    for name in ("relu", "tanh"):
        monkeypatch.setitem(ACTIVATIONS, name, replace(ACTIVATIONS[name]))
    # A witnessed relu branch above a smaller competitor (see test_bound_types).
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W")
    small = g.scale(g.act(h, "tanh"), Mono.of(width="-1/2"), "small")
    g.loss(g.linear(g.add(g.act(h, "relu"), small), g.dim("out"), "W_out"))
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True), pytest.warns(CoreUnavailableWarning):
        d = derive_for(g, ADAM)
    assert core.UNAVAILABLE in d.stated
    assert any(s.name == "consumer-sum noncancellation" and "W" in s.at for s in d.param_stated["W"])


@pytest.mark.parametrize("intermediate", [False, True])
def test_feature_padding_preserves_axis_links_not_periods(intermediate):
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 4, d)
    a = torch.ones(1, 4, 3, requires_grad=True)

    def move(t, v, name, transform):
        y = g.spatial_transform(t, name, transform, input_shape=x.layout)
        return y, of(y.producer).run(y.producer, [v], None, None)

    z, v = move(x, a, "padded", ("pad", (0, 1), 0.))
    if intermediate:
        z, v = move(z, v, "via", ("roll", (1,), (-1,)))
    l, left = move(z, v, "left", ("roll", (0,), (-1,)))
    r, right = move(z, v, "right", ("roll", (3,), (-1,)))
    g.loss(g.add(l, g.scale(r, Mono(), base_factor=-1)), MSE)
    grad, = torch.autograd.grad(left - right, a, cotangent(left))
    assert grad.any() and z not in cancelled(g).tensors


@pytest.mark.parametrize("factor", [1, 2])
def test_a_repeated_read_is_not_a_single_small_competitor(factor):
    from types import SimpleNamespace

    g = Graph()
    d = g.dim("d", base_size=3)
    h = g.linear(g.input("x", g.dim("n", base_size=8, width=1), encoding="dense"), d, "W")
    stream = g.stream(g.input("y", d, encoding="dense"), "stream", Mono.of(depth=1))
    step = g.residual(stream, h, "step", scale=Mono.of(depth=-1))
    g.loss(g.add(h, g.scale(step, Mono(), base_factor=-factor)), MSE)
    a = torch.ones(1, 2, 3, requires_grad=True)
    state = torch.ones_like(a)
    for _ in range(4):
        state = of(step.producer).run(step.producer, [state, a], None, SimpleNamespace(factor=lambda _: .25))
    grad, = torch.autograd.grad((a - factor * state).sum(), a)
    assert bool(grad.any()) == (factor != 1)
    for d in (derive(g), derive_for(g, ADAM)):
        assert "W" not in d.unstepped
        assert any(s.name == "consumer-sum noncancellation" and "W" in s.at for s in d.param_stated["W"])


@pytest.mark.parametrize("reverse_first, shift, split", [
    (True, 3, True), (False, 3, True), (True, 3, False), (False, 1, False)])
def test_mixed_permutations_preserve_unaffected_periods(reverse_first, shift, split):
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 4, d)
    z = g.bias(x, "b", zero_init=False)
    transform = ("roll", (None, shift), (1, -1)) if reverse_first else ("roll", (shift, None), (-1, 1))
    moves = [("roll", (s,), (k,)) for s, k in zip(*transform[1:])] if split else [transform]
    bias = torch.arange(3., requires_grad=True)
    a = torch.randn(1, 4, 3) + bias
    moved, b = z, a
    for i, move in enumerate(moves):
        moved = g.spatial_transform(moved, f"move{i}", move, input_shape=x.layout)
        b = of(moved.producer).run(moved.producer, [b], None, None)
    g.loss(g.add(z, g.scale(moved, Mono(), base_factor=-1)), MSE)
    grad, = torch.autograd.grad(a - b, bias, cotangent(a))
    assert bool(grad.any()) == (shift == 1)
    result = derive_for(g, ADAM)
    assert ("b" in result.unstepped) == (shift == 3)
    assert (result.params["b"].grad is None) == (shift == 3)


@pytest.mark.parametrize("buffer", [True, False])
def test_traced_integer_factor_is_not_its_binary64_rounding(buffer):
    class Large(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W = nn.Linear(width, 3, bias=False)
            if buffer:
                self.register_buffer("a", torch.tensor(2**53 + 1, dtype=torch.int64))
            else:
                self.a = 2**53 + 1

        def forward(self, x, y):
            z = y + self.W(x)[:, None, None, :]
            return z * self.a - z.transpose(1, 2) * 2**53

    def inputs(m):
        return torch.ones(2, m.W.in_features), torch.randn(2, 3, 3, 3)

    g = trace(Large, inputs, (8, 16), dict(x="BF", y="BHWF"), objective=MSE).graph
    assert any(op.attrs.get("base_factor") == 2**53 + 1 for op in g.ops)
    d = derive_for(g, ADAM)
    assert "W.weight" not in d.unstepped and d.params["W.weight"].grad == Mono()


@pytest.mark.parametrize("rows", [4, 1])
def test_a_declared_singleton_must_be_present_in_the_actual_frame(rows):
    g = Graph()
    d = g.dim("d", base_size=3)
    x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
    x.layout, y.layout = ("batch", rows, d), ("batch", 4, d)
    moved = g.spatial_transform(x, "via", ("roll", (0,), (1,)), input_shape=("batch", 1, d))
    z = g.add(moved, y)
    shifted = g.spatial_transform(z, "shifted", ("roll", (1,), (1,)), input_shape=y.layout)
    g.loss(g.add(z, g.scale(shifted, Mono(), base_factor=-1)), MSE)

    def run(t, *xs):
        return of(t.producer).run(t.producer, list(xs), None, None)

    a = torch.ones(1, rows, 3, requires_grad=True)
    b = run(z, run(moved, a), torch.randn(1, 4, 3))
    grad, = torch.autograd.grad(b - run(shifted, b), a, cotangent(b))
    assert bool(grad.any()) == (rows == 4)
    assert (x in cancelled(g).tensors) == (rows == 1)


def test_fresh_bias_is_not_an_odd_input_pullback():
    g = Graph()
    d = g.dim("d", base_size=3)
    h = g.linear(g.input("x", g.dim("n", base_size=8, width=1), encoding="dense"), d, "W")
    a, b = (g.bias(h, name, zero_init=False) for name in ("left", "right"))
    identity = g.act(b, "identity")
    g.loss(g.add(a, g.scale(identity, Mono(), base_factor=-1)), MSE)
    x = torch.randn(1, 4, 3, requires_grad=True)
    l, r = (of(t.producer).run(t.producer, [x], torch.randn(3), None) for t in (a, b))
    out = l - of(identity.producer).run(identity.producer, [r], None, None)
    grad, = torch.autograd.grad(out, x, cotangent(out))
    assert out.any() and not grad.any()
    init = Assumptions(gradient_scale="init")
    for result in (derive(g, init), derive_for(g, ADAM, init)):
        assert any(s.name == "consumer-sum noncancellation" and "W" in s.at for s in result.param_stated["W"])


def test_overlapping_stream_windows_repeat_side_computations_not_diagnostic_seeds():
    g = Graph()
    d = g.dim("d", base_size=3)
    x, v, y, z = (g.input(k, d, encoding="dense") for k in ("x", "v", "y", "z"))
    a = g.stream(y, "a", Mono.of(depth=1))
    b = g.stream(z, "b", Mono.of(depth=1))
    side = g.scale(x, Mono(), "side", base_factor=2)
    other = g.scale(v, Mono(), "other", base_factor=3)
    live = g.residual(a, side, "live", scale=Mono())
    diagnostic = g.residual(b, other, "diagnostic", scale=Mono())
    g.return_inputs.append(diagnostic)
    direct = g.add(live, g.scale(x, Mono(), "negative", base_factor=-2))
    diff = g.add(v, g.scale(v, Mono(), "opposite", base_factor=-1))
    g.loss(g.add(direct, diff), MSE)
    model = GraphModel(g, None, {}, Shape({"d": 3}, {"depth": 1.}, {"a": 2, "b": 3}))
    inputs = {t.name: torch.randn(1, 2, 3, requires_grad=True) for t in (x, v, y, z)}
    (out,), tape = model(None, inputs=inputs, record=True)
    gx, gv = torch.autograd.grad(out.sum(), (inputs["x"], inputs["v"]))
    assert len(tape["side"]) == 2 and len(tape["other"]) == 3
    assert (gx == 2).all() and not gv.any()
    dead = cancelled(g).tensors
    assert x not in dead and v in dead


def test_dominance_has_to_hold_on_the_coordinate_faces():
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    h = g.bias(x, "b", zero_init=False)
    negative = g.scale(h, Mono.of(width=-1), "opposite", base_factor=-1)
    small = g.scale(h, Mono.of(depth=-1), "remainder")
    g.loss(g.add(g.add(h, negative), small), MSE)
    result = derive_for(g, ADAM)
    assert any(s.name == "consumer-sum noncancellation" and "b" in s.at for s in result.param_stated["b"])
    # Along the depth-only ray the direct term and the negative copy cancel, leaving 1/depth.
    shape = Shape({"d": 3}, {"width": 1., "depth": 4.}, {})
    model = GraphModel(g, result, parameterize(result, ADAM), shape)
    a = torch.ones(1, 2, 3, requires_grad=True)
    (out,), _ = model(None, inputs={"x": a})
    grad, = torch.autograd.grad(out.sum(), a)
    assert (grad == .25).all()


@pytest.mark.parametrize("declared", [True, False])
def test_grown_zero_init_cannot_witness_a_consumer_sum(declared):
    g = Graph()
    d = g.dim("d", base_size=3)
    h = g.linear(g.input("x", g.dim("n", base_size=8, width=1), encoding="dense"), d, "W")
    main = g.linear(h, d, "main", zero_init=declared)
    other = g.scale(h, Mono.of(width=-1), "small")
    g.loss(g.add(main, other), MSE)
    result = derive_for(g, ADAM, init={} if declared else {"main": "zero"})
    assert result.scales["main"].sigma is None
    assert ("main", 0) in result.unattained_cuts
    assert any(s.name == "consumer-sum noncancellation" and "W" in s.at for s in result.param_stated["W"])


def test_signed_zero_uses_do_not_trigger_copy_recovery_per_alias(monkeypatch):
    from tensor_engine.model_zoo.models import copy_sum

    g = copy_sum()
    x = g.input("extra", g.dims["slot"], encoding="dense")
    x.layout = ("batch", 4, *x.dims)
    live = g.bias(x, "live_bias", zero_init=False, param_name="b")
    g.loss(live, MSE)
    for i in range(6):
        a = g.bias(x, f"dead{i}", zero_init=False, param_name="b")
        r = g.spatial_transform(a, f"moved{i}", ("roll", (1,), (1,)), input_shape=x.layout)
        g.loss(g.add(a, g.scale(r, Mono(), base_factor=-1)), MSE)

    calls = []
    original = onset.loss_upstream

    def track(graph):
        calls.append(graph)
        return original(graph)

    # Count the walks of one resolved sweep, not solver restarts.
    d = derive_for(g, ADAM, Assumptions(gradient_scale="init"))
    monkeypatch.setattr(onset, "loss_upstream", track)
    result = solve.evaluate_resolved(d.graph, d.scales, d.assumptions, d.evaluated_factors)
    assert "live_bias" in result.gradient_uses and result.params["b"].grad is not None
    assert not result.gradient_uses.intersection(f"dead{i}" for i in range(6))
    assert len(calls) < 6


def _gate_graph(scaled):
    g = Graph()
    d, n = g.dim("d", base_size=3), g.dim("n", base_size=8, width=1)
    x = g.input("x", d, encoding="dense")
    h = g.linear(x, n, "W")
    gate = g.linear(x, n, "gate")
    direct = g.act(h, "relu")
    if scaled:
        direct = g.scale(direct, Mono.of(width=-1), "direct")
    joined = g.add(direct, g.mul(h, gate, "product"))
    g.loss(g.linear(joined, d, "out"), MSE)
    return g


def _gate_sum(optimizer, *, scaled=False):
    return derive(_gate_graph(scaled), Assumptions(gradient_scale="init"),
                  init={"gate": Mono.of(width=-2)}, optimizer=optimizer)


def _conditional(result):
    return any(s.name == "consumer-sum noncancellation" and "W" in s.at for s in result.param_stated["W"])


def test_sizing_eps_also_reports_the_other_scales_join():
    # At init the relu pullback dominates. At the grown gate's scale the two contributions tie.
    plain = _gate_sum(None)
    sized = _gate_sum(ADAM)
    assert not _conditional(plain)
    assert sized.params["W"].eps_gradient == Mono.of(width=-1) and _conditional(sized)


def test_a_falling_step_keeps_the_premise_of_its_retained_eps(monkeypatch):
    monkeypatch.setattr(solve, "labelled_eps_readings", lambda *args, **kwargs: None)
    d = _gate_sum(SHAMPOO2)
    assert "W" in d.strict_consumers and d.params["W"].eps_gradient == Mono.of(width=-1)
    assert _conditional(d)


@pytest.mark.parametrize("raise_gate", [False, True])
def test_a_damped_tie_requires_a_new_consumer_premise(monkeypatch, raise_gate):
    from tensor_engine.onset import orders

    if raise_gate:
        original = solve.eps_readings

        def raised(*args, **kwargs):
            sizes, regimes, steps = original(*args, **kwargs)
            sizes["gate"] += Mono.of(width=1)
            return sizes, regimes, steps
        monkeypatch.setattr(solve, "eps_readings", raised)
    d = _gate_sum(ADAM, scaled=True)
    free, damped = orders(d, ADAM, damping=False), orders(d, ADAM)
    assert "W" in free.uniform_consumers & free.lower.uniform_consumers
    assert damped.update[0]["gate"] == Mono.of(width=-int(raise_gate))
    assert damped.tensor_grad[1]["W"] == Mono.of(width=-1-int(raise_gate))
    assert _conditional(d) is raise_gate


def test_a_later_update_is_a_consumer_of_an_intermediate_blocks_input(monkeypatch):
    from tensor_engine.assumptions import SGD_PEAK

    monkeypatch.setattr(solve, "gradient_premises", lambda *args: {})
    monkeypatch.setattr(solve, "nonlinear_gradients", lambda *args: frozenset())
    g = Graph()
    d = g.dim("d", base_size=3)
    h = g.linear(g.input("x", g.dim("n", base_size=8, width=1), encoding="dense"), d, "W")
    s = g.stream(g.input("y", d, encoding="dense"), "s", Mono.of(depth=1))
    out = g.add(s, h, "inside")
    g.residual(s, h, "step", scale=Mono.of(depth=-1))
    g.loss(out, MSE)
    r = derive_for(g, SGD)
    assert _conditional(r) and SGD_PEAK in r.param_stated["W"]


@pytest.mark.parametrize("before", [False, True])
def test_an_earliest_layer_mix_cannot_use_the_representative_dominance_witness(before):
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    def projection():
        return g.linear(g.input("cond", vocab), d, "W_c")
    if before:
        c = projection()
        direct = g.scale(c, Mono(), "direct", base_factor=2)
        mixed = g.scale(c, Mono(), "mixed", base_factor=3)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack", depth=Mono.of(depth=1))
    if not before:
        direct = mixed = projection()
    read = g.depth_read(stack, "read")
    h = g.add(direct, g.mul(read, mixed, "mix"), "joined")
    stack = g.depth_push(stack, g.linear(h, d, "W_out"), "push")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out"), "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    result = derive_for(g, ADAM)
    assert "W_c" in result.adjusted_consumers
    assert any(s.name == "consumer-sum noncancellation" and "W_c" in s.at for s in result.param_stated["W_c"])


def test_an_init_tie_is_not_discharged_by_the_training_sgd_peak(monkeypatch):
    from tensor_engine.assumptions import PEAK_STEP_ONSET, SGD_PEAK

    # Isolate the consumer premise from the separate moment and nonlinearity premises.
    monkeypatch.setattr(solve, "gradient_premises", lambda *args: {})
    monkeypatch.setattr(solve, "nonlinear_gradients", lambda *args: frozenset())
    result = derive_for(_gate_graph(True), SGD, init={"gate": Mono.of(width=-1)})
    assert result.forward["gate"] == result.forward["direct"] == Mono.of(width=-1)
    assert result.trained("gate") == Mono() and result.params["W"].grad_peak is not None
    assert any(s.name == "consumer-sum noncancellation" and "W" in s.at for s in result.param_stated["W"])
    assert SGD_PEAK in result.param_stated["W"]
    assert not any(o.name in {SGD_PEAK.name, PEAK_STEP_ONSET.name} and o.reason.startswith("W:") for o in result.decided)


def test_an_intermediate_tie_sizes_adam_eps_despite_strict_endpoint_dominance():
    from tensor_engine.onset import orders

    g = Graph()
    d, n = g.dim("d", base_size=3), g.dim("n", base_size=8, width=1)
    x = g.input("x", d, encoding="dense")
    h = g.linear(x, n, "W")
    small = g.scale(g.act(h, "relu"), Mono.of(width=-1), "small")
    u = g.linear(x, n, "u", zero_init=True)
    v = g.linear(x, n, "v", zero_init=True)
    g.loss(u, MSE)
    # First u moves. Until v moves as well, the gate is u/n, tied with the direct read.
    gate = g.add(g.mul(u, v), g.scale(u, Mono.of(width=-1)), "gate")
    joined = g.add(small, g.mul(h, gate, "product"))
    g.loss(g.linear(joined, d, "out"), MSE)
    initial = derive(g, Assumptions(gradient_scale="init"))
    d = derive_for(g, ADAM)
    assert "W" in initial.strict_consumers & d.strict_consumers
    lower = orders(d, ADAM, damping=False).lower
    assert lower.update[0]["u"] is not None and lower.update[0]["v"] is None
    assert lower.tensor_grad[1]["small"] == lower.tensor_grad[1]["product"] == Mono.of(width=-1)
    assert lower.tensor_grad[1]["W"] == d.params["W"].eps_gradient == Mono.of(width=-2)
    assert any(s.name == "consumer-sum noncancellation" and "W" in s.at for s in d.param_stated["W"])


def _execute(g, inputs, blocks=None, width=1., r=None):
    if r is None:
        r = derive_for(g, ADAM)
    rules = parameterize(r, ADAM)
    shape = Shape({n: d.base_size for n, d in g.dims.items()}, {"width": width, "depth": 1.}, blocks or {})
    model = GraphModel(g, r, rules, shape)
    outputs, tape = model(None, inputs=inputs, record=True)
    return r, rules, model, outputs, tape


@pytest.mark.parametrize("stack, diagnostic", [(False, False), (True, False), (False, True), (True, True)])
def test_feedback_survives_a_cancelled_direct_path(stack, diagnostic, monkeypatch):
    g = Graph()
    n, d = g.dim("n", base_size=8, width=1), g.dim("d", base_size=3)
    h = g.linear(g.input("x", n, encoding="dense"), d, "W")
    a = g.scale(h, Mono(), "A", base_factor=2)
    s = (g.depth_stack if stack else g.stream)(g.input("y", d, encoding="dense"), "s", Mono.of(depth=1))
    base = g.depth_read(s, "read") if stack else s
    out = g.add(g.add(base, a, "z"), g.scale(a, Mono(), "minus", base_factor=-1), "out")
    step = g.depth_push(s, h, "step") if stack else g.residual(s, h, "step", scale=Mono.of(depth=-1))
    g.loss(out, MSE)
    if diagnostic:
        g.return_inputs.append(step)
    if stack:       # a depth read's forward obligation binds per consumer: no certificate (`certificate.emit`)
        with pytest.raises(solve.DerivationError, match="read: no certificate for a context-dependent forward domain"):
            certificate.emit(lambda: derive_for(g, ADAM))
        r, emitted = derive_for(g, ADAM), []     # no certificate: the witness checks below are the flat stream's
    else:
        r, emitted = certificate.emit(lambda: derive_for(g, ADAM))
        assert emitted
    _, rules, model, (v,), tape = _execute(g, {"x": torch.ones(1, 2, 8), "y": torch.ones(1, 2, 3)}, {"s": 3}, r=r)
    for cert, report in zip(emitted, certificate.check(emitted), strict=True):
        write, = (line.split() for line in cert.text.splitlines() if line.startswith("op ") and "feedback=1" in line)
        assert "out=step" in write and "loss=0" in write and report.rows is not None
        without = certificate.rebound(cert, [line.replace("feedback=1", "feedback=0") for line in cert.text.splitlines()])
        assert "live true" in core.ask("witness\n" + cert.text).splitlines()
        assert "live false:" in core.ask("witness\n" + without.text)
    w = model.params[model.key("W", 0)]
    grad, = torch.autograd.grad(v.sum(), w)
    assert len(tape["step"]) == 3
    torch.testing.assert_close(grad, torch.full_like(grad, 4 / 3 if stack else 4))
    assert "W" not in onset.untrained(g) and "W" in onset.gradient_reach(g)[1]
    assert r.grad["W"] is not None and r.params["W"].grad is not None and rules["W"].lr is not None
    if not diagnostic:
        monkeypatch.setattr(core, "_LIB", None)
        with rule_memo.scope(fresh=True):
            assert "W" in onset.gradient_reach(g)[1] and "W" not in onset.untrained(g)


def test_gather_table_rank_cannot_hide_a_varying_coordinate():
    from tensor_engine.defn import term

    # Advanced indexing adds a physical axis, unlike a vector gather.
    ids = ((0, 1, 2),)
    a = torch.arange(9.).reshape(1, 3, 3).requires_grad_()
    take = a[:, ids, :]
    z = take + torch.ones_like(a)
    out = z - z.roll(1, -2)
    grad, = torch.autograd.grad(out.square().sum(), a)
    assert take.shape == (1, 1, 3, 3) and grad[0, :, 0].tolist() == [-18., 0., 18.]
    def inputs():
        g = Graph()
        d = g.dim("d", base_size=3)
        x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
        x.layout = y.layout = ("batch", 3, d)
        return g, d, x, y

    g, d, x, _ = inputs()
    # Even an empty matrix must not become a vector by conversion to a list.
    for table in (ids, torch.empty((0, 3), dtype=torch.long)):
        with pytest.raises(ValueError, match="one-dimensional"):
            g.slice(x, (d,), "nested", position_index=(1, table))
        with pytest.raises(ValueError, match="one-dimensional"):
            term.Gat(term.P, term.P, table)
    for indices in ((0,), (0, 1, 2)):
        g, d, x, y = inputs()
        t = g.slice(x, (d,), "take", position_index=(1, indices))
        z = g.add(t, y)
        b = g.spatial_transform(z, "roll", ("roll", (1,), (-2,)), input_shape=z.physical_layout)
        end = g.add(z, g.scale(b, Mono(), "neg", base_factor=-1))
        g.loss(end, MSE)
        values = {x: a, y: torch.ones_like(a)}
        from types import SimpleNamespace
        for op in g.ops:
            values[op.output] = of(op).run(op, [values[i] for i in op.inputs], None,
                                          SimpleNamespace(factor=lambda _: -1., size=lambda dim: dim.base_size))
        grad, = torch.autograd.grad(values[end].square().sum(), a)
        assert ("x" in onset.loss_ignored(g)) == solve.position_reads(g)[0][x].unread == (not grad.any())


def _position_projection(index):
    g = Graph()
    n, d = g.dim("n", base_size=8, width=1), g.dim("d", base_size=3)
    x = g.input("x", n, encoding="dense")
    x.layout = ("batch", 4, n)
    return g, g.slice(g.linear(x, d, "W"), (d,), "take", position_index=(1, index))


@pytest.mark.parametrize("index", [np.uint8(1), np.array([3, 1], np.int16), np.array([3, 1], np.uint16)],
                         ids=["uint8-pick", "int16-vector", "uint16-vector"])
def test_position_integer_indices_keep_their_executed_rows_and_step(index):
    g, take = _position_projection(index)
    g.loss(take, MSE)
    r, rules, model, (out,), tape = _execute(g, {"x": torch.arange(32.).reshape(1, 4, 8)})
    assert torch.equal(out, tape["W"][0][:, index, :])
    grad, = torch.autograd.grad(out.sum(), model.params[model.key("W", 0)])
    assert grad[0, :3].tolist() == ([8, 9, 10] if np.isscalar(index) else [32, 34, 36])
    assert r.params["W"].grad == Mono() and rules["W"].lr == Mono.of(width=-1) and not rules["W"].refused


@pytest.mark.parametrize("index", [slice(1, 1, -1), slice(0, 1, -1), slice(2, 1, -1), slice(None, None, -1)])
def test_negative_stride_concat_needs_a_supported_position_map(index):
    def run():
        g, take = _position_projection(index)
        y = g.input("y", *take.dims, encoding="dense")
        y.layout = ("batch", 4, *take.dims)
        z = g.concat([y, take], take.dims, "combined", along="positions", physical_axis=1)
        g.loss(z, MSE)
        g.return_inputs.append(z)
        inputs = {"x": torch.ones(1, 4, 8), "y": torch.ones(1, 4, 3)}
        r, rules, model, (out,), tape = _execute(g, inputs)
        grad, = torch.autograd.grad(out.square().mean(), model.params[model.key("W", 0)])
        expected = torch.cat([inputs["y"], tape["W"][0][:, list(range(4)[index])]], dim=1)
        assert torch.equal(out, expected)
        assert bool(grad.any()) == (r.params["W"].grad is not None and rules["W"].lr is not None)
        assert out.shape[1] == 8 and grad.any() and not rules["W"].refused

    if index.start is None:
        run()
    else:
        with pytest.raises(ValueError, match="negative stride"):
            run()


def test_typed_position_tables_are_indices_not_masks():
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 3, d)
    a = torch.arange(9.).reshape(1, 3, 3).requires_grad_()
    mask = torch.ones(3, dtype=torch.uint8)
    with pytest.warns(UserWarning, match="uint8"):
        all_rows = a[:, mask]
        grad, = torch.autograd.grad(all_rows.sum(), a)
    assert torch.equal(a, all_rows) and (grad == 1).all()
    for bad in (mask, torch.empty(0)):
        with pytest.raises(ValueError, match="one-dimensional|mask"):
            g.slice(x, (d,), "bad", position_index=(1, bad))
    ids = mask.long()
    y = g.slice(x, (d,), "take", position_index=(1, ids))
    g.loss(y, MSE)
    model = GraphModel(g, None, {}, Shape({"d": 3}, {}, {}))
    (picked,), _ = model(None, inputs={"x": a})
    grad, = torch.autograd.grad(picked.sum(), a)
    assert torch.equal(picked, a[:, ids]) and grad[0, :, 0].tolist() == [0., 3., 0.]


def test_a_reverse_slice_executes_the_map_the_signed_reader_uses():
    from tensor_engine.defn.signed_reads import zero_values

    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 3, d)
    pick = 1, slice(None, None, -1)
    first = g.slice(x, (d,), "first", position_index=pick)
    second = g.slice(first, (d,), "second", position_index=pick)
    out = g.add(x, g.scale(second, Mono(), base_factor=-1))
    g.loss(out, MSE)
    a = torch.arange(9.).reshape(1, 3, 3).requires_grad_()
    model = GraphModel(g, None, {}, Shape({"d": 3}, {}, {}))
    (value,), tape = model(None, inputs={"x": a}, record=True)
    grad, = torch.autograd.grad(value.sum(), a)
    assert torch.equal(tape["first"][0], a.flip(1)) and not value.any() and not grad.any()
    assert x in cancelled(g).tensors and out.name in zero_values(g)


@pytest.mark.parametrize("normalise", [False, True])
def test_mask_sentinel_is_not_a_real_zero(normalise):
    g = Graph()
    n, heads, d = g.dim("n", base_size=8, width=1), g.dim("heads", base_size=2), g.dim("d", base_size=3)
    x = g.input("x", n, encoding="dense")
    q, k, v = (g.linear(x, (heads, d), name) for name in ("W", "K", "V"))
    a = g.contract(q, k, d, "dot")
    b = g.keymask(a, "window", "window", count=2)
    if normalise:
        b = g.softmax(b, "p", mask="none")
    s = g.add(b, g.contract(v, k, d, "other"), "mixed")
    out = g.add(s, g.scale(g.add(s, a, "sum"), Mono(), "neg", base_factor=-1), "out")
    g.loss(out, CROSS_ENTROPY)
    g.return_inputs.append(out)
    r, _, model, (logits,), _ = _execute(g, {"x": torch.randn(1, 4, 8)})
    loss = nn.functional.cross_entropy(logits.movedim(2, 1), torch.zeros(1, 4, 2, dtype=torch.long))
    grad, = torch.autograd.grad(loss, model.params[model.key("V", 0)])
    assert (not grad.any()) if normalise else grad.isnan().any()
    if not normalise:
        dead = cancelled(g)
        live = {b, v, g.tensors["other"], s}
        assert not live & dead.tensors and v.producer not in dead.uses
        assert not {t.name for t in live} & onset.loss_ignored(g)
        positions, _ = solve.position_reads(g)
        assert not any(positions[t].unread for t in live)
    assert ("V" in r.unstepped) == normalise


@pytest.mark.parametrize("mode", ["transpose", "flip", "twice", "offset"])
def test_forward_annihilation_also_removes_the_downstream_update(mode, monkeypatch):
    class Module(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W = nn.Linear(8, width, bias=False)
            self.head = nn.Linear(width, 3, bias=False)

        def forward(self, x, y):
            a = self.W(x)
            move = (lambda t: t.flip(1)) if mode == "flip" else (lambda t: t.transpose(1, 2))
            z = a + move(a)
            u = a - move(move(a)) if mode == "twice" else (z + 2 if mode == "offset" else z) - move(z)
            return y + self.head(u)

    inputs = lambda _: (torch.randn(2, 3, 3, 8), torch.randn(2, 3, 3, 3))  # noqa: E731
    m = Module(8)
    x, y = inputs(m)
    out = m(x, y)
    w, head = torch.autograd.grad(out.square().mean(), (m.W.weight, m.head.weight))
    assert not w.any() and bool(head.any()) == (mode == "offset")
    g = trace(Module, inputs, (8, 16), dict(x="BHWF", y="BHWF"), objective=MSE).graph
    r = derive_for(g, ADAM)
    rule = parameterize(r, ADAM)["head.weight"]
    assert "W.weight" in r.unstepped
    if mode == "offset":
        assert r.params["head.weight"].grad is not None and not rule.refused
    else:
        assert torch.equal(out, y)
        assert any("identically zero" in why for why in rule.refused)
    if mode == "transpose":
        from tensor_engine.defn.signed_reads import zero_values
        monkeypatch.setattr(core, "_LIB", None)
        with rule_memo.scope(fresh=True):
            assert not zero_values(g) and not cancelled(g).tensors
            with pytest.warns(CoreUnavailableWarning):
                fallback = derive_for(g, ADAM)
            assert core.UNAVAILABLE in fallback.stated and "W.weight" not in fallback.unstepped
            assert parameterize(fallback, ADAM)["W.weight"].lr is not None


@pytest.mark.parametrize("third", [False, True])
def test_a_consumed_loss_seed_is_a_competitor(third):
    from tensor_engine.objectives import Objective

    g = Graph()
    n, d = g.dim("n", base_size=8, width=1), g.dim("d", base_size=3)
    h = g.linear(g.input("x", n, encoding="dense"), d, "W")
    for t in (h, g.scale(h, Mono(), "negative", base_factor=-1)):
        g.loss(t, Objective("value", "sum", "mean", "mean"))
    if third:
        g.loss(g.scale(h, Mono.of(width=-1), "small"), Objective("value", "sum", "mean", "mean"))
    g.return_inputs.extend(g.loss_inputs)
    r, _, model, outputs, _ = _execute(g, {"x": torch.ones(1, 2, 32)}, width=4.)
    grad, = torch.autograd.grad(sum(t.mean((0, 1)).sum() for t in outputs), model.params[model.key("W", 0)])
    assert (grad == (.25 if third else 0.)).all()
    audit = solve.evaluate(g, r.scales, r.assumptions, r.evaluated_factors)
    for result in (r, audit):
        assert "W" not in result.strict_consumers and _conditional(result)


@pytest.mark.parametrize("diagnostic", [False, True])
def test_nonfinite_padding_cannot_supply_a_real_affine_identity(diagnostic):
    from tensor_engine.defn.signed_reads import zero_values

    g = Graph()
    d = g.dim("d", base_size=3)
    x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
    x.layout, y.layout = ("batch", 2, d), ("batch", 4, d)
    pad = g.spatial_transform(x, "pad", ("pad", (0, 0, 1, 1), -torch.inf), input_shape=x.layout)
    s = g.add(pad, y)
    out = g.add(s, g.scale(s, Mono(), base_factor=-1))
    g.loss(y if diagnostic else out, MSE)
    g.return_inputs.append(out)
    padded = of(pad.producer).run(pad.producer, [torch.ones(1, 2, 3)], None, None)
    a = torch.ones(1, 4, 3, requires_grad=True)
    b = padded + a
    grad, = torch.autograd.grad((b - b).square().sum(), a)
    assert grad.isnan().any()
    from tensor_engine import provenance
    assert y not in cancelled(g).tensors and out.name not in zero_values(g)
    assert not any(c.op == out.name and c.cancels for c in provenance.correlated_operands(g)[0])


@pytest.mark.parametrize("eps", [0., .1])
def test_unknown_divisor_cannot_authorize_an_affine_cut(eps):
    g = Graph()
    d = g.dim("d", base_size=3)
    x, y = (g.input(k, d, encoding="dense") for k in ("x", "y"))
    zero = g.add(x, g.scale(x, Mono(), base_factor=-1))
    norm = g.norm(zero, "norm", gain=False, eps=eps)
    s = g.add(norm, y)
    g.loss(g.add(s, g.scale(s, Mono(), base_factor=-1)), MSE)
    a = torch.ones(1, 2, 3, requires_grad=True)
    b = of(norm.producer).run(norm.producer, [a - a], None, None) + a
    grad, = torch.autograd.grad((b - b).square().sum(), a)
    assert (not grad.any()) if eps else grad.isnan().any()
    assert (y in cancelled(g).tensors) == bool(eps)


def test_cancelled_prefix_has_one_refusal_walk_after_doubling(monkeypatch):
    visits = []
    real = solve.rests_on

    class Edges(tuple):
        def __iter__(self):
            visits.append(len(self))
            return super().__iter__()

    def counted(*args, **kw):
        if not kw.get("structural_vjp"):
            return real(*args, **kw)
        edges = {op: op.inputs for op in args[0].ops}
        try:
            for op, xs in edges.items():
                object.__setattr__(op, "inputs", Edges(xs))
            return real(*args, **kw)
        finally:
            for op, xs in edges.items():
                object.__setattr__(op, "inputs", xs)

    monkeypatch.setattr(solve, "rests_on", counted)
    g = Graph()
    n, d = g.dim("n", base_size=8, width=1), g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    h = g.linear(x, n, "W")
    for i in range(24):
        h = g.scale(h, Mono(), f"chain{i}", base_factor=2)
    g.loss(h, MSE)
    v = h
    for i in range(2):
        v = g.spatial_transform(v, f"flip{i}", ("roll", (None,), (1,)), input_shape=h.physical_layout)
    u = g.add(h, g.scale(v, Mono(), "negative", base_factor=-1), "root")
    for i in range(10):
        u = g.add(u, u, f"again{i}")
    g.loss(g.linear(u, d, "head"), MSE)
    g.loss(g.linear(x, d, "independent"), MSE)
    result = derive_for(g, ADAM)
    rules = parameterize(result, ADAM)
    assert any("identically zero" in why for why in rules["head"].refused)
    assert "W" not in result.unstepped and result.params["W"].grad is not None
    assert not rules["independent"].refused
    assert rules["W"].refused  # the surviving loss keeps W live, not independently justified
    assert 0 < sum(visits) <= 16 * sum(len(op.inputs) for op in g.ops)


def _head_read(g, inputs=None):
    # The refused rule cannot initialize a model. Test the actual pullback
    # at an independently supplied initialization, not hypothetical coefficients.
    from tensor_engine.parameterization import Rule, Status
    from tensor_engine.roles import parameter_roles
    supplied = {p: Rule(p, "check", Mono(), Mono(), Mono(), Mono(), role=r, stock=None, status=Status.STEPPED)
                for p, r in parameter_roles(g).items()}
    model = GraphModel(g, None, supplied, Shape({k: d.base_size for k, d in g.dims.items()}, {"width": 1.}, {}))
    (v, *_), _ = model(None, inputs=inputs or {"x": torch.randn(1, 2, 3)})
    grad, = torch.autograd.grad(v.sum(), model.params[model.key("head", 0)])
    return grad, parameterize(derive_for(g, ADAM), ADAM)["head"]


@pytest.mark.parametrize("shared, offset", [(True, False), (False, False), (True, True)])
def test_reconstructed_storage_is_one_value_not_just_one_gradient(shared, offset):
    g = Graph()
    d, n = g.dim("d", base_size=3), g.dim("n", base_size=8, width=1)
    h = g.linear(g.input("x", d, encoding="dense"), n, "W")
    l = g.bias(h, "left", zero_init=False, param_name="b")
    r = g.bias(h, "right", zero_init=False, param_name="b" if shared else "c")
    if offset:
        l = g.offset(l, "offset", value=2.)
    u = g.add(l, g.scale(r, Mono(), "minus", base_factor=-1.), "diff")
    g.loss(g.linear(u, d, "head"), MSE)
    grad, rule = _head_read(g)
    assert bool(grad.any()) == (not shared or offset)
    assert any("identically zero" in why for why in rule.refused) == (shared and not offset)


def test_an_independent_unsupported_domain_does_not_remove_a_refusal():
    from tests.plants.premise_violations import cancelled as contrast

    g = contrast()
    x = g.input("p", g.dim("extra", base_size=3), encoding="dense")
    x.layout = ("batch", 2, *x.dims)
    pad = g.spatial_transform(x, "pad", ("pad", (0, 0, 1, 1), 1.), input_shape=x.layout)
    g.loss(pad, MSE)
    assert of(pad.producer).run(pad.producer, [torch.ones(1, 2, 3)], None, None).isfinite().all()
    rules = parameterize(derive_for(g, ADAM), ADAM)
    assert any("identically zero" in why for why in rules["head"].refused)


@pytest.mark.parametrize("doubled", [False, True])
def test_a_unary_zero_is_a_refusal_origin(doubled):
    g = Graph()
    d, n = g.dim("d", base_size=3), g.dim("n", base_size=8, width=1)
    h = g.linear(g.input("x", d, encoding="dense"), n, "W")
    a = g.scale(h, Mono(), "a", base_factor=0.)
    g.loss(g.linear(g.add(a, a) if doubled else a, d, "head"), MSE)
    grad, rule = _head_read(g)
    assert not grad.any() and any("identically zero" in why for why in rule.refused)


@pytest.mark.parametrize("late", [False, True])
def test_a_stream_name_can_refer_to_two_executed_values(late):
    from tensor_engine.defn.signed_reads import zero_values

    g = Graph()
    d = g.dim("d", base_size=3)
    y, h = (g.input(k, d, encoding="dense") for k in ("y", "h"))
    s = g.stream(y, "s", Mono.of(depth=1))
    before = g.scale(s, Mono(), "before", base_factor=-1)
    if not late:
        out = g.add(s, before, "out")
    g.residual(s, h, "step", scale=Mono())
    g.loss(g.add(s, before, "out") if late else out, MSE)
    m = GraphModel(g, None, {}, Shape({"d": 3}, {"depth": 1.}, {"s": 3}))
    (v,), _ = m(None, inputs={"y": torch.ones(1, 2, 3), "h": torch.ones(1, 2, 3)})
    assert (v == int(late)).all()
    assert ("out" in zero_values(g)) == (not late)


def test_a_shared_input_does_not_make_a_valid_zero_depend_on_an_unsupported_sibling():
    g = Graph()
    d, n = g.dim("d", base_size=3), g.dim("n", base_size=8, width=1)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    h = g.linear(x, n, "W")
    diff = g.add(h, g.scale(h, Mono(), base_factor=-1.), "diff")
    g.loss(g.linear(diff, d, "head"), MSE)
    g.loss(g.spatial_transform(x, "pad", ("pad", (0, 0, 1, 1), 1.), input_shape=x.layout), MSE)
    grad, rule = _head_read(g)
    assert not grad.any() and any("identically zero" in why for why in rule.refused)


@pytest.mark.parametrize("restart", [False, True])
def test_overflow_does_not_silently_discard_a_refusal(restart):
    g = Graph()
    d, n = g.dim("d", base_size=3), g.dim("n", base_size=8, width=1)
    xs = [g.input(f"x{i}", d, encoding="dense") for i in range(33)]

    def total(terms, name):
        h = terms[0]
        for j, t in enumerate(terms[1:]):
            h = g.add(h, t, f"{name}{j}")
        return h

    a = total(xs, "left")
    diff = (g.scale(a, Mono(), base_factor=0.) if restart else
            g.add(a, g.scale(total(xs[::-1], "right"), Mono(), base_factor=-1.), "diff"))
    g.loss(g.linear(diff, n, "head"), MSE)
    grad, rule = _head_read(g, {x.name: torch.full((1, 2, 3), float(i)) for i, x in enumerate(xs)})
    reason = "identically zero" if restart else "budget"
    assert not grad.any() and any(reason in why for why in rule.refused)


@pytest.mark.parametrize("factor", [0, -1, -2])
def test_a_new_affine_region_can_start_at_an_opaque_split(factor):
    from tensor_engine.defn.signed_reads import zero_values

    g = Graph()
    d, n = g.dim("d", base_size=3), g.dim("n", base_size=8, width=1)
    p, q = g.dim("p", base_size=2), g.dim("q", base_size=4, width=1)
    h = g.linear(g.input("x", d, encoding="dense"), n, "W")
    a = g.reshape(h, (p, q), "split")

    def flip(t, name):
        return g.spatial_transform(t, name, ("roll", (None,), (1,)), input_shape=t.physical_layout)

    if factor:
        z = g.add(a, flip(a, "first"))
        u = g.add(z, g.scale(flip(z, "second"), Mono(), base_factor=factor))
    else:
        u = g.scale(a, Mono(), base_factor=0.)
    g.loss(g.linear(u, d, "head"), MSE)
    grad, rule = _head_read(g)
    dead = factor != -2
    assert (not grad.any()) == dead
    assert (u.name in zero_values(g)) == (a in cancelled(g).tensors) == dead
    assert any("identically zero" in why for why in rule.refused) == dead

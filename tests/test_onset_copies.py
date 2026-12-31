"""A copy is constant on the copied axes only: compare first gradients with structural onset."""
import pytest
import torch
from torch import nn

from tensor_engine.errors import DerivationError
from tensor_engine.frontend import trace
from tensor_engine.graph import Count, DENSE, Graph, Reduction
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.onset import changed_alone, onset


class Read(nn.Module):
    def __init__(self, n, move, over, width):
        super().__init__()
        self.n = n
        self.move = move
        self.norm = nn.LayerNorm(over(n), elementwise_affine=False)
        self.head = nn.Linear(width(n) if width else self.norm.normalized_shape[-1], 3, bias=False)

    def forward(self, x):
        return self.head(self.norm(self.move(x, self.n)).flatten(2))


def _example(model):
    return (torch.arange(60.).reshape(5, 3, 4),)


def _backward(model):
    _loss(model(*_example(model))).backward()


def _loss(output):
    logits = output.flatten(0, -2)
    return nn.functional.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long))


def _head_live(x):
    head = nn.Linear(x.shape[-1], 3, bias=False)
    _loss(head(x)).backward()
    return bool(head.weight.grad.count_nonzero())


def _expand(x, n):
    return x[..., :1].expand(-1, -1, n)


@pytest.mark.parametrize("move,over,width,live", [
    pytest.param(_expand, int, None, False, id="expand"),
    pytest.param(lambda x, n: _expand(x, 4) + x * 0., lambda n: 4, None, False, id="literal-zero"),
    pytest.param(lambda x, n: _expand(x, 4) + x * nn.functional.layer_norm(_expand(x, 4), (4,), eps=1 / 16),
                 lambda n: 4, None, False, id="zero-add"),
    pytest.param(lambda x, n: _expand(x, n) + x[..., 1:2], int, None, False, id="broadcast"),
    pytest.param(lambda x, n: x[..., :1].repeat(1, 1, n), int, None, False, id="repeat"),
    pytest.param(lambda x, n: x[..., :1].repeat_interleave(n, dim=-1), int, None, False, id="interleave"),
    pytest.param(lambda x, n: torch.cat([x[..., :1]] * 4, dim=-1), lambda n: 4, None, False, id="cat"),
    pytest.param(lambda x, n: _expand(x, n).unflatten(-1, (2, n // 2)), lambda n: n // 2, int, False, id="split"),
    pytest.param(lambda x, n: _expand(x, n).unflatten(-1, (2, n // 2)), lambda n: (2, n // 2), int, False,
                 id="both"),
    pytest.param(lambda x, n: x.unsqueeze(-1).expand(-1, -1, -1, n), lambda n: (4, n), lambda n: 4 * n, True,
                 id="partial"),
    pytest.param(lambda x, n: torch.sigmoid(_expand(x, n)), int, None, False, id="activation"),
    pytest.param(lambda x, n: torch.cat([x, x], dim=-1), lambda n: 8, None, True, id="varying-parts"),
    pytest.param(lambda x, n: x.unsqueeze(2).expand(-1, -1, n, -1), lambda n: 4, lambda n: 4 * n, True, id="other"),
    pytest.param(lambda x, n: _expand(x, 4) + x, lambda n: 4, None, True, id="varying-add"),
])
def test_first_gradient(move, over, width, live):
    def build(n):
        return Read(n, move, over, width)

    model = build(8)
    _backward(model)
    assert bool(model.head.weight.grad.count_nonzero()) == live
    graph = trace(build, _example, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY).graph
    result = onset(graph, strict=False)
    assert result.update == {"head.weight": 1 if live else None}
    assert result.nonzero["norm"] == (0 if live else None)


@pytest.mark.parametrize("ids,live", [([1, 1, 1], False), ([1, 0, 1], True), (torch.tensor([2, 2, 2]), False)])
def test_gather_along_positions(ids, live):
    graph = Graph()
    d = graph.dim("d", base_size=4)
    x = graph.input("x", d, encoding=DENSE)
    if isinstance(ids, torch.Tensor):
        x.layout = ("batch", 3, d)
    y = graph.slice(x, (d,), "gather", position_index=(1, ids))
    over = Reduction.of(graph, (Count(graph.counts.seq),), "centre", ((1,), 3))
    h = graph.norm(y, "centre", gain=False, kind="layer", over=over)
    graph.loss(graph.linear(h, graph.dim("out"), "head"), CROSS_ENTROPY)
    data, = _example(None)
    centred = nn.LayerNorm(3, elementwise_affine=False)(data[:, ids].transpose(1, 2))
    assert bool(centred.count_nonzero()) == live
    assert _head_live(centred.transpose(1, 2)) == live
    assert onset(graph, strict=False).update == {"head": 1 if live else None}


def test_affine_centre_delays_the_head_but_not_its_bias():
    class Affine(Read):
        def __init__(self, n):
            super().__init__(n, _expand, int, None)
            self.norm = nn.LayerNorm(n, eps=1 / 16)  # exactly representable inverse std on a constant row

    model = Affine(8)
    # Equal outputs do not imply equal VJPs. Check the kernel's shift contract on a contrast.
    rows = torch.tensor([0., 4.]).unsqueeze(-1).expand(2, 8).clone().requires_grad_()
    out = model.norm(rows)
    grad, = torch.autograd.grad((out[:, 0] - out[:, 1]).sum(), rows)
    assert not out.count_nonzero() and grad[0].count_nonzero() and torch.equal(grad[0], grad[1])
    _backward(model)
    assert {k for k, p in model.named_parameters() if p.grad.count_nonzero()} == {"norm.bias"}
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    opt.step()
    opt.zero_grad()
    _backward(model)
    assert model.head.weight.grad.count_nonzero()
    graph = _trace(Affine)
    result = onset(graph, strict=False)
    assert result.update == {"head.weight": 2, "norm.bias": 1, "norm.weight": None}
    _assert_gain_cancellation(graph)


def test_copy_needs_a_defined_divisor():
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", g.dim("one", base_size=1), encoding=DENSE)
    copies = g.expand(x, (d,), "copies", new=())
    g.loss(g.norm(copies, "centre", gain=False, kind="layer", eps=0.0))
    assert torch.nn.functional.layer_norm(torch.ones(4), (4,), eps=0).isnan().all()
    with pytest.raises(DerivationError, match="centre.*whether it is zero"):
        onset(g)


def _pieces(x, n):
    return torch.cat([_expand(x, n), x[..., 1:2].expand(-1, -1, n)], dim=-1)


def _rejoin(y):
    return torch.cat([y[..., :4], y[..., 4:8]], dim=-1)


@pytest.mark.parametrize("move,over,width", [
    pytest.param(lambda x, n: x.repeat_interleave(8, dim=-1).unflatten(-1, (8, 4)),
                 lambda n: 4, lambda n: 32, id="split-repeat"),
    pytest.param(lambda x, n: _pieces(x, 8).unflatten(-1, (2, 8)), lambda n: 8, lambda n: 16, id="split-join"),
    pytest.param(lambda x, n: _pieces(x, 8)[..., :4], lambda n: 4, None, id="crop-join"),
    pytest.param(lambda x, n: _rejoin(_expand(x, 8)), lambda n: 8, None, id="rejoin-exact"),
    pytest.param(lambda x, n: _rejoin(_pieces(x, 8)), lambda n: 8, None, id="rejoin"),
])
def test_exposing_a_constant_piece_needs_a_digit_law(move, over, width):
    def build(n):
        return Read(n, move, over, width)

    model = build(8)
    _backward(model)
    assert not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="mixed radix"):
        trace(build, _example, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)


def test_shift_only_removes_the_covered_origin():
    """Boundary of the row reader: for v + centre(u) a copied u cannot erase v's origin."""
    from dataclasses import replace
    from tensor_engine.defn.term import JetShift
    from tensor_engine.index_maps import IndexMap, Map, _origins

    graph = Graph()
    d = graph.dim("d", base_size=4)
    v, u = (graph.input(name, d, encoding=DENSE) for name in ("v", "u"))
    decl = IndexMap((Map(), Map()), origins=(0, 1), centres=JetShift(1, frozenset({0})))
    assert _origins((v, u), decl, {"u": frozenset({0})}) == (0,)
    unknown = replace(decl, centres=JetShift(1, frozenset()))
    assert _origins((v, u), unknown, {"u": frozenset({0})}) == (0, 1)


@pytest.mark.parametrize("ids,live", [([0, 0, 0], False), ([0, 0, 1], True)])
@pytest.mark.parametrize("rms", [None, "positions", "features"])
def test_gather_on_both_axes_of_a_position_run(ids, live, rms):
    from tensor_engine.primitives import of

    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", 2, 3, d)
    a = g.slice(x, (d,), "a", position_index=(1, [0, 0]))
    b = g.slice(a, (d,), "b", position_index=(2, ids))
    axes = Reduction.of(g, (Count(g.counts.seq, 2), Count(g.counts.seq, 3)), "h", ((1, 2), 4))
    if rms:
        statistic = axes if rms == "positions" else Reduction((d,), rank=4)
        b = g.norm(b, "r", gain=False, over=statistic, kind="rms", eps=1 / 16)
    h = g.norm(b, "h", gain=False, over=axes, kind="layer")
    g.loss(g.linear(h, g.dim("out"), "head"), CROSS_ENTROPY)
    assert of(h.producer).defn(h.producer).origins == (0,)
    data = torch.arange(48.).reshape(2, 2, 3, 4)
    selected = data[:, [0, 0]][:, :, ids]
    if rms == "features":
        selected = nn.functional.rms_norm(selected, (4,), eps=1 / 16)
    u = selected.permute(0, 3, 1, 2)
    if rms == "positions":
        u = nn.functional.rms_norm(u, (2, 3), eps=1 / 16)
    centred = nn.functional.layer_norm(u, (2, 3))
    assert bool(centred.count_nonzero()) == live
    assert _head_live(centred.permute(0, 2, 3, 1)) == live
    result = onset(g, strict=False)
    assert result.nonzero["h"] == (0 if live else None)
    assert result.update == {"head": 1 if live else None}


@pytest.mark.parametrize("repeat", [True, False])
def test_grouping_may_expose_a_repeated_digit(repeat):
    g = Graph()
    d = g.dim("d", base_size=16)
    x = g.input("x", g.dim("src", base_size=2) if repeat else d, encoding=DENSE)
    y = g.expand(x, (d,), "copies", new=()) if repeat else x
    h = g.norm(y, "centre", gain=False, over=Reduction((d,), groups=2), kind="layer")
    g.loss(g.linear(h, g.dim("out"), "head"), CROSS_ENTROPY)
    data = torch.arange(16.).reshape(1, 16)
    grouped = nn.GroupNorm(2, 16, affine=False)(data[:, :2].repeat_interleave(8, dim=-1) if repeat else data)
    assert bool(grouped.count_nonzero()) != repeat
    if repeat:
        with pytest.raises(DerivationError, match="mixed radix"):
            onset(g, strict=False)
    else:
        assert onset(g, strict=False).update == {"head": 1}


@pytest.mark.parametrize("groups,live", [(4, False), (2, True)])
def test_a_group_can_fix_the_only_varying_coordinate(groups, live):
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding=DENSE)
    y = g.slice(x, (d,), "positions", position_index=(1, [0] * 8))
    over = Reduction.of(g, (d, Count(g.counts.seq, 8)), "centre", ((2, 1), 3), groups=groups)
    h = g.norm(y, "centre", gain=False, kind="layer", over=over)
    g.loss(g.linear(h, g.dim("out"), "head"), CROSS_ENTROPY)
    data = torch.arange(8.).reshape(2, 4, 1).expand(2, 4, 8)
    centred = nn.functional.group_norm(data, groups)
    assert bool(centred.count_nonzero()) == live
    assert onset(g, strict=False).update == {"head": 1 if live else None}


@pytest.mark.parametrize("ids,live", [([0, 1, 2], True), ([1, 1, 1], False)])
def test_dropped_singleton_does_not_name_the_retained_position(ids, live):
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", 2, 3, d)
    a = g.slice(x, (d,), "a", position_index=(1, [0]))
    b = g.slice(a, (d,), "b", position_index=(2, ids))
    axes = Reduction.of(g, (Count(g.counts.seq, 3),), "h", ((1,), 3))
    h = g.norm(b, "h", gain=False, over=axes, kind="layer")
    g.loss(g.linear(h, g.dim("out"), "head"), CROSS_ENTROPY)
    data = torch.arange(48.).reshape(2, 2, 3, 4)
    selected = data[:, [0]][:, :, ids].squeeze(1)
    centred = nn.functional.layer_norm(selected.transpose(1, 2), (3,))
    assert _head_live(centred.transpose(1, 2)) == live
    assert onset(g, strict=False).update == {"head": 1 if live else None}


def _trace(build):
    return trace(build, _example, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY).graph


def test_a_defined_floor_preserves_shift_cancellation_but_not_scale():
    class Project(Read):
        def __init__(self, n):
            super().__init__(n, _expand, int, None)
            self.proj = nn.Linear(4, 1, bias=False)
            self.norm = nn.LayerNorm(n, eps=1 / 16, elementwise_affine=False)

        def forward(self, x):
            return self.head(self.norm(self.proj(x).expand(-1, -1, self.n)))

    model = Project(8)
    with torch.no_grad():
        model.head.weight[:, 1::2] = -model.head.weight[:, 0::2]
    _backward(model)
    assert all(not p.grad.count_nonzero() for p in model.parameters())
    result = onset(_trace(Project), strict=False)
    assert result.update == {"head.weight": None, "proj.weight": None}
    assert result.grad["expand"] == 1 and result.grad["proj.weight"] is None
    assert result.eps_dominated == ["norm"]


def _assert_gain_cancellation(graph):
    from tensor_engine.assumptions import GRADIENT_CUT_PARAMETER
    from tensor_engine.onset import gradient_cut, gradient_reach
    from tensor_engine.solve import unstepped_graph

    assert "norm.weight" not in gradient_cut(graph)
    gain, = (op for op in graph.ops if op.param is not None and op.param.name == "norm.weight")
    assert gain.output.name not in gradient_reach(graph)[1]
    assert GRADIENT_CUT_PARAMETER in unstepped_graph(graph, None)[2]["norm.weight"]


def test_copied_gain_is_a_cancellation_not_a_structural_cut():
    class Affine(Read):
        def __init__(self, n):
            super().__init__(n, _expand, int, None)
            self.norm = nn.LayerNorm(n)

    model = Affine(8)
    logits = model(torch.full((5, 3, 4), 0.7))
    assert not logits.count_nonzero()
    _loss(logits).backward()
    # The observed rounding residue can also vanish on kernels with another evaluation order.
    assert torch.isfinite(model.norm.weight.grad).all()
    _assert_gain_cancellation(_trace(Affine))


@pytest.mark.parametrize("ids, live", [([2, -1, 2], False), ([1, 1, 2], True)])
def test_signed_gather_in_a_traced_module(ids, live):
    class Gather(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.register_buffer("idx", torch.tensor(ids))
            self.norm = nn.GroupNorm(4, 4, eps=1 / 16, affine=False)
            self.head = nn.Linear(4, 3, bias=False)

        def forward(self, x):
            y = self.norm(x[:, self.idx, :].transpose(1, 2))
            return self.head(y.transpose(1, 2))

    model = Gather(8)
    _backward(model)
    assert bool(model.head.weight.grad.count_nonzero()) == live
    result = onset(_trace(Gather), strict=False)
    assert result.update == {"head.weight": 1 if live else None}


def test_copies_are_checked_at_each_endpoint_of_a_step():
    class Delta(Read):
        def __init__(self, n):
            super().__init__(n, _expand, int, None)
            self.delta = nn.Linear(4, n, bias=False)
            nn.init.zeros_(self.delta.weight)
            self.norm = nn.LayerNorm(n, eps=1 / 16, elementwise_affine=False)

        def forward(self, x):
            return self.head(self.norm(_expand(x, self.n) + self.delta(x)))

    model = Delta(8)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    _backward(model)
    assert model.delta.weight.grad.count_nonzero() and not model.head.weight.grad.count_nonzero()
    opt.step()
    opt.zero_grad()
    _backward(model)
    assert model.head.weight.grad.count_nonzero()
    graph = _trace(Delta)
    result = onset(graph, zero=["delta.weight"], strict=False)
    assert "norm" in changed_alone(graph, "delta.weight", zero=["delta.weight"])
    assert result.update == {"delta.weight": 1, "head.weight": 2}
    assert result.nonzero["norm"] == result.change["norm"] == 1
    assert result.eps_dominated == ["norm"]
    assert not result.unused
    contrast, = result.copy_release
    assert contrast.at == ("norm",)


def test_explicit_centring_of_copies_cannot_read_live():
    class Difference(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.head = nn.Linear(n, 3, bias=False)
            self.n = n

        def forward(self, x):
            y = _expand(x, self.n)
            return self.head(y - y.mean(-1, keepdim=True))

    model = Difference(8)
    _backward(model)
    assert not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(_trace(Difference), strict=False)


def test_unbound_signed_gather_refuses_shape_dependent_aliases():
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding=DENSE)
    y = g.slice(x, (d,), "gather", position_index=(1, [2, -1, 2]))
    over = Reduction.of(g, (Count(g.counts.seq, 3),), "centre", ((1,), 3))
    g.loss(g.norm(y, "centre", gain=False, kind="layer", over=over))
    for n in (3, 4):
        data = torch.arange(n * 4.).reshape(1, n, 4)
        selected = data[:, [2, -1, 2]].transpose(1, 2)
        assert bool(nn.functional.layer_norm(selected, (3,)).count_nonzero()) == (n == 4)
    with pytest.raises(DerivationError, match="signed index aliases"):
        onset(g)


@pytest.mark.parametrize("explicit,separate", [(False, False), (True, False), (False, True)])
def test_a_step_only_through_a_mean_need_not_break_the_copies(explicit, separate):
    class SharedStep(Read):
        def __init__(self, n):
            super().__init__(n, _expand, int, None)
            self.delta = nn.Linear(4, n, bias=False)
            self.norm = nn.LayerNorm(n, eps=1 / 16, elementwise_affine=False)
            self.aux = nn.Linear(1, 3, bias=False)

        def forward(self, x):
            d = self.delta(x)
            y = _expand(x, self.n)
            if explicit:
                y = y * d
                h = y - y.mean(-1, keepdim=True)
            else:
                h = self.norm(y + d)
            main, aux = self.head(h * h), self.aux(d.mean(-1, keepdim=True))
            return torch.cat([main, aux], dim=-1) if separate else main + aux

    model = SharedStep(2)  # two equal entries average exactly
    nn.init.zeros_(model.delta.weight)  # supply this start explicitly to both readers below
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    _backward(model)
    opt.step()
    opt.zero_grad()
    _backward(model)
    rows = model.delta.weight
    assert rows.count_nonzero() and torch.equal(rows, rows[:1].expand_as(rows))
    assert not model.head.weight.grad.count_nonzero()
    graph = trace(SharedStep, _example, (2, 4), {"x": "BTF"}, objective=CROSS_ENTROPY).graph
    # Both projections read delta. The additive reconvergence is unresolved;
    # separate logits still have to pass the first-contrast guard itself.
    reason = "breaks the copies" if separate else "copied reduction"
    with pytest.raises(DerivationError, match=reason):
        onset(graph, zero=["delta.weight"], strict=False)
    with pytest.raises(DerivationError, match=reason):
        changed_alone(graph, "delta.weight", zero=["delta.weight"])


def test_distributing_a_common_factor_does_not_hide_a_reduction():
    class Distributed(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.head = nn.Linear(n, 3, bias=False)
            self.n = n

        def forward(self, x):
            y = _expand(x, self.n)
            return self.head(y * y - y * y.mean(-1, keepdim=True))

    model = Distributed(8)
    _backward(model)
    assert not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(_trace(Distributed), strict=False)


def test_defined_centring_checks_the_expanded_reduction_paths():
    from tensor_engine.defn import term as t

    g = Graph()
    d = g.dim("d", base_size=4)
    copies = g.expand(g.input("x", g.dim("one", base_size=1), encoding=DENSE), (d,), "copies", new=())
    a = t.feature(d)
    x = t.Input((t.B, t.P, a), 0)
    mean = t.red("mean", (a,), x)
    with pytest.raises(DerivationError, match="matching axes"):
        g.define(t.Defn(t.co("sub", x, mean)), [copies], "implicit")
    broadcast = t.move(x.labels, t.Bc(a, d), mean)
    y = g.define(t.Defn(t.co("sub", x, broadcast)), [copies], "center")
    g.loss(g.linear(y, g.dim("out"), "head"))
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(g, strict=False)


@pytest.mark.parametrize("shift", [
    lambda x, n: _expand(x, n).mean(-1, keepdim=True),
    lambda x, n: -_expand(x, n).mean(-1, keepdim=True),
    lambda x, n: torch.softmax(_expand(x, 4), dim=-1),
    lambda x, n: nn.functional.rms_norm(_expand(x, 4), (4,), eps=1 / 16),
    lambda x, n: x[..., :1],
], ids=["mean", "negative-mean", "softmax", "rms", "slice"])
def test_a_statistic_shift_keeps_varying_data_live(shift):
    def build(n):
        model = Read(n, lambda x, k: x + shift(x, k), lambda k: 4, None)
        model.norm = nn.LayerNorm(4, eps=1 / 16, elementwise_affine=False)
        return model

    model = build(8)
    _backward(model)
    assert model.head.weight.grad.count_nonzero()
    result = onset(_trace(build), strict=False)
    assert result.update == {"head.weight": 1}


def test_copied_mean_cancellation_inside_a_fold():
    from tensor_engine.exponents import ONE
    from tensor_engine.solve import Assumptions, Derivation
    from tensor_engine.torch_model import GraphModel, Shape

    g = Graph()
    d, one = g.dim("d", base_size=4), g.dim("one", base_size=1)
    x = g.input("x", one, encoding=DENSE)
    s = g.stream(g.expand(x, (d,), "copies", new=()), "s", depth=ONE)
    mean = g.feature_reduce(s, d, one, "mean", "mean", (2,), True)
    minus = g.scale(mean, ONE, "minus", base_factor=-1.)
    y = g.residual(s, g.expand(minus, (d,), "broadcast", new=()), "difference", scale=ONE)
    g.loss(y, CROSS_ENTROPY)
    # No learnable parameters or free factors. Supply the empty reading so GraphModel doesn't
    # request the very onset analysis being checked before it can execute the two blocks.
    empty = Derivation(g, Assumptions(), {}, {}, {}, {}, {})
    engine = GraphModel(g, empty, {}, Shape({"d": 4, "one": 1}, {}, {"s": 2}))
    (value,), recorded = engine(None, inputs={"x": torch.arange(15.).reshape(5, 3, 1)}, record=True)
    assert [v.abs().max().item() for v in recorded["mean"]] == [14., 0.]
    assert not _head_live(value)
    g.loss(g.linear(y, g.dim("out"), "head"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(g, strict=False)


def test_sigmoid_preserves_the_projection_cancellation():
    class Project(Read):
        def __init__(self, n):
            super().__init__(n, _expand, int, None)
            self.proj = nn.Linear(4, 1, bias=False)
            self.norm = nn.LayerNorm(n, eps=1 / 16, elementwise_affine=False)

        def forward(self, x):
            y = torch.sigmoid(self.proj(x).expand(-1, -1, self.n))
            return self.head(self.norm(y))

    model = Project(8)
    with torch.no_grad():
        model.head.weight[:, 1::2] = -model.head.weight[:, 0::2]
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    for _ in range(2):
        opt.zero_grad()
        _backward(model)
        assert all(not p.grad.count_nonzero() for p in model.parameters())
        opt.step()
    result = onset(_trace(Project), strict=False)
    assert result.update == {"head.weight": None, "proj.weight": None}
    assert result.grad["sigmoid"] == 1 and result.grad["proj.weight"] is None


def test_a_constant_gain_shares_only_until_its_first_step():
    class Scaled(Read):
        def __init__(self, n):
            super().__init__(n, _expand, int, None)
            self.gain = nn.Parameter(torch.ones(n))
            self.norm = nn.LayerNorm(n, eps=1 / 16, elementwise_affine=False)

        def forward(self, x):
            return self.head(self.norm(_expand(x, self.n) * self.gain))

    model = Scaled(8)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    _backward(model)
    assert model.gain.grad.count_nonzero() and not model.head.weight.grad.count_nonzero()
    opt.step()
    opt.zero_grad()
    _backward(model)
    assert model.head.weight.grad.count_nonzero()
    result = onset(_trace(Scaled), strict=False)
    assert result.update == {"gain": 1, "head.weight": 2}
    assert result.nonzero["norm"] == result.change["norm"] == 1
    assert result.eps_dominated == ["norm"]


def _blocks(a):
    return torch.cat([a, a, a * a, a * a], dim=-1)


def _blocks_product(x, y, m):
    b = _blocks(x[..., :1])
    return b * b - _blocks(m * m)


def _difference(x):
    return x - x.mean(-1, keepdim=True)


@pytest.mark.parametrize("difference", [
    lambda x, y, m: (x + y) - (x + m),
    lambda x, y, m: y - torch.cat([m] * 4, dim=-1),
    lambda x, y, m: ((x + y) - m) - x,
    lambda x, y, m: y - torch.cat([m, torch.cat([m] * 3, dim=-1)], dim=-1),
    lambda x, y, m: y - torch.cat([m, torch.cat([x[..., :1]] * 3, dim=-1)], dim=-1),
    lambda x, y, m: _difference(_expand(x + y, 4)),
    lambda x, y, m: (x + y) * y - (x * y + y * m),
    lambda x, y, m: _blocks(x[..., :1]) - _blocks(m),
    _blocks_product,
    lambda x, y, m: _expand(x - m, 4),
    lambda x, y, m: x - torch.cat([m, x[..., 1:4]], dim=-1),
    lambda x, y, m: (x + nn.functional.layer_norm(y, (4,), eps=1 / 16)) - torch.cat([m, x[..., 1:4]], dim=-1),
], ids=["translated", "joined", "reassociated", "nested-join", "mixed-join", "recopied", "distributed", "blocks",
        "blocks-product", "selected", "partition", "partition-zero"])
def test_copied_difference_keeps_its_value_through_transport(difference):
    class Difference(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.head = nn.Linear(4, 3, bias=False)

        def forward(self, x):
            y = _expand(x, 4)
            return self.head(difference(x, y, y.mean(-1, keepdim=True)))

    model = Difference(8)
    _backward(model)
    assert not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(_trace(Difference), strict=False)


def test_the_uniform_gain_releases_the_projection_tangent_on_movement():
    class Gated(Read):
        def __init__(self, n):
            super().__init__(n, _expand, int, None)
            self.proj = nn.Linear(4, 1, bias=False)
            self.gain = nn.Parameter(torch.ones(n))
            self.norm = nn.LayerNorm(n, eps=1 / 16, elementwise_affine=False)

        def forward(self, x):
            y = self.proj(x).expand(-1, -1, self.n)
            return self.head(self.norm(torch.sigmoid(y * self.gain)))

    model = Gated(8)
    with torch.no_grad():
        model.proj.weight.fill_(1 / 128)
        model.head.weight[:, 1::2] = -model.head.weight[:, 0::2]
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    _backward(model)
    assert model.gain.grad.count_nonzero() and not model.proj.weight.grad.count_nonzero()
    opt.step()
    opt.zero_grad()
    _backward(model)
    assert model.proj.weight.grad.count_nonzero() and model.head.weight.grad.count_nonzero()
    result = onset(_trace(Gated), strict=False)
    assert result.update == {"gain": 1, "proj.weight": 2, "head.weight": 2}


def test_a_shared_factor_preserves_copied_reduction_cancellation():
    class Shared(Read):
        def __init__(self, n):
            super().__init__(n, _expand, int, None)
            self.gain = nn.Parameter(torch.ones(n))

        def forward(self, x):
            y = _expand(x, self.n)
            m = y.mean(-1, keepdim=True).expand(-1, -1, self.n)
            return self.head(y * self.gain - m * self.gain)

    model = Shared(8)
    _backward(model)
    assert not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(_trace(Shared), strict=False)


@pytest.mark.parametrize("second,live", [
    pytest.param(lambda y, a: torch.sigmoid(y), False, id="duplicate"),
    pytest.param(lambda y, a: a, False, id="shared"),
    pytest.param(lambda y, a: torch.sigmoid(-y), True, id="opposite"),
])
def test_copied_scalar_reconvergence(second, live):
    def example(model):
        return (torch.arange(60.).reshape(5, 3, 4) / 16 - 1,)

    class Difference(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.head = nn.Linear(n, 3, bias=False)
            self.n = n

        def forward(self, x):
            y = _expand(x, self.n)
            a = torch.sigmoid(y)
            b = second(y, a)
            return self.head(a - b.mean(-1, keepdim=True))

    def reading():
        g = trace(Difference, example, (2, 4), {"x": "BTF"}, objective=CROSS_ENTROPY).graph
        return onset(g)

    model = Difference(2)
    logits = model(*example(model))
    _loss(logits).backward()
    assert bool(logits.count_nonzero()) == live
    assert bool(model.head.weight.grad.count_nonzero()) == live
    if live:
        assert reading().update == {"head.weight": 1}
    else:
        with pytest.raises(DerivationError, match="copied reduction"):
            reading()


@pytest.mark.parametrize("difference", [
    pytest.param(lambda y, m: torch.sigmoid(y) - torch.sigmoid(m), id="mean-first"),
    pytest.param(lambda y, m: torch.abs(y) - torch.abs(-y).mean(-1, keepdim=True), id="even"),
    pytest.param(lambda y, m: torch.sin(y) + torch.sin(-y).mean(-1, keepdim=True), id="odd"),
])
def test_opaque_calls_keep_their_sources_and_marks(difference):
    class Difference(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.head = nn.Linear(n, 3, bias=False)
            self.n = n

        def forward(self, x):
            y = _expand(x, self.n)
            return self.head(difference(y, y.mean(-1, keepdim=True)))

    model = Difference(2)
    _backward(model)
    assert not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(_trace(Difference))


def test_reversed_product_cannot_certify_variation_for_scalar_separation():
    class Reverse(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.head = nn.Linear(2, 3, bias=False)

        def forward(self, x):
            p = x * torch.roll(x, 1, -1)
            a = torch.sigmoid(p)
            b = torch.sigmoid(p)[..., :1].expand(-1, -1, 2)
            return self.head(a - b.mean(-1, keepdim=True))

    def example(model):
        return (torch.arange(30.).reshape(5, 3, 2) / 16 - 1,)

    model = Reverse(2)
    _loss(model(*example(model))).backward()
    assert not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(trace(Reverse, example, (2, 4), {"x": "BTF"}, objective=CROSS_ENTROPY).graph)


@pytest.mark.parametrize("copied", [True, False])
def test_shared_projection_transports_scalar_obligations(copied):
    class Shared(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n
            self.proj = nn.Linear(n, n, bias=False)
            self.head = nn.Linear(n, 3, bias=False)

        def forward(self, x):
            y = _expand(x, self.n) if copied else x
            m = y.mean(-1, keepdim=True).expand(-1, -1, self.n)
            a = torch.sigmoid(self.proj(y))
            b = torch.sigmoid(self.proj(m))
            return self.head(a - b)

    def example(model):
        return (torch.arange(15. * (2 if copied else model.n)).reshape(5, 3, -1) / 16 - 1,)

    model = Shared(2)
    with torch.no_grad():
        nn.init.eye_(model.proj.weight)
    _loss(model(*example(model))).backward()
    assert bool(model.head.weight.grad.count_nonzero()) != copied

    def reading():
        return onset(trace(Shared, example, (2, 4), {"x": "BTF"}, objective=CROSS_ENTROPY).graph)

    if copied:
        with pytest.raises(DerivationError, match="copied reduction"):
            reading()
    else:
        assert reading().update["head.weight"] == 1


def test_a_positive_normalizer_still_carries_its_copied_reductions():
    from tensor_engine.exponents import ONE
    from tensor_engine.torch_ops import sinkhorn

    x = torch.arange(24.).reshape(2, 3, 2, 2) / 16
    s = sinkhorn(x[..., :1, :1].expand_as(x), iters=2, eps=0.)
    diff = torch.sigmoid(x * s) - torch.sigmoid(x * s.roll(1, -1))
    assert not diff.count_nonzero() and not _head_live(diff)

    g = Graph()
    d, one = g.dim("d", base_size=2), g.dim("one", base_size=1)
    x = g.input("x", (d, d), encoding=DENSE)
    y = g.expand(g.input("y", (one, one), encoding=DENSE), (d, d), "copies", new=())
    s = g.sinkhorn(y, d, d, "weights", iters=2, eps=0.)
    r = g.spatial_transform(s, "roll", ("roll", (1,), (3,)), input_shape=("batch", 3, d, d))
    a = g.act(g.mul(x, s, "left"), "sigmoid", "a")
    b = g.act(g.mul(x, r, "right"), "sigmoid", "b")
    diff = g.add(a, g.scale(b, ONE, "minus", base_factor=-1.), "diff")
    g.loss(g.linear(diff, g.dim("classes"), "head", over=(d,)), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(g)


def test_unit_weighting_keeps_the_cancellation_obligation():
    from tensor_engine.exponents import ONE
    from tensor_engine.torch_ops import sinkhorn

    x = torch.arange(24.).reshape(2, 3, 2, 2) / 16
    y = torch.zeros_like(x)
    y[..., 0, 0] = 1.
    s = sinkhorn(y.unsqueeze(-1).expand(2, 3, 2, 2, 2).mean(-1), iters=2, eps=0.)
    v = torch.ones_like(x[..., :1, :]).expand_as(x)
    z = s.transpose(-1, -2) @ v
    diff = torch.sigmoid(x * z) - torch.sigmoid(x * z.roll(1, -2))
    assert not diff.count_nonzero() and not _head_live(diff)

    g = Graph()
    d, n, k = (g.dim(a, base_size=2) for a in ("d", "n", "k"))
    x = g.input("x", (n, d), encoding=DENSE)
    y = g.expand(g.input("y", (n, n), encoding=DENSE), (n, n, k), "copies", new=(2,))
    y = g.feature_reduce(y, k, (n, n), "mean", "mean", (4,), False)
    s = g.sinkhorn(y, n, n, "weights", iters=2, eps=0.)
    v = g.expand(g.input("v", d, encoding=DENSE), (n, d), "values", new=(0,))
    z = g.mix(s, v, n, "mixed")
    r = g.spatial_transform(z, "roll", ("roll", (1,), (2,)), input_shape=("batch", 3, n, d))
    a = g.act(g.mul(x, z, "left"), "sigmoid", "a")
    b = g.act(g.mul(x, r, "right"), "sigmoid", "b")
    diff = g.add(a, g.scale(b, ONE, "minus", base_factor=-1.), "diff")
    g.loss(g.linear(diff, g.dim("classes"), "head", over=(d,)), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(g)


@pytest.mark.parametrize("scale", [-2., 2.])
def test_cross_block_reduction_needs_one_positive_witness(scale):
    from tensor_engine.exponents import ONE
    from tensor_engine.torch_ops import sinkhorn

    y = torch.arange(24.).reshape(2, 3, 2, 2)
    s = sinkhorn(y.unsqueeze(-1).expand(2, 3, 2, 2, 2).mean(-1), iters=2, eps=0.)
    u = sinkhorn(torch.ones_like(y), iters=2, eps=0.)
    value = torch.cat([s, scale * u], dim=-2).sum(-2) + s.sum(-2)
    assert _head_live(value) == (scale > 0)

    g = Graph()
    d, k, both = g.dim("d", base_size=2), g.dim("k", base_size=2), g.dim("both", base_size=4)
    y = g.expand(g.input("y", (d, d), encoding=DENSE), (d, d, k), "copies", new=(2,))
    y = g.feature_reduce(y, k, (d, d), "mean", "mean", (4,), False)
    s = g.sinkhorn(y, d, d, "s", iters=2, eps=0.)
    u = g.sinkhorn(g.input("u", (d, d), encoding=DENSE), d, d, "weights", iters=2, eps=0.)
    parts = g.concat([s, g.scale(u, ONE, "scaled", base_factor=scale)], (both, d), "blocks")
    left = g.feature_reduce(parts, both, (d,), "left", "sum", (2,), False)
    right = g.feature_reduce(s, d, (d,), "right", "sum", (2,), False)
    g.loss(g.linear(g.add(left, right, "out"), g.dim("classes"), "head"), CROSS_ENTROPY)
    if scale > 0:
        assert onset(g).update["head"] == 1
    else:
        with pytest.raises(DerivationError, match="copied reduction"):
            onset(g)


def test_reduced_blocks_keep_literal_contributions():
    from tensor_engine.exponents import ONE
    from tensor_engine.torch_ops import sinkhorn

    s = sinkhorn(torch.ones(2, 3, 2, 2), iters=2, eps=0.)
    ones = torch.ones_like(s)
    value = torch.cat([s, -ones], dim=-2).sum(-2) + ones.mean(-1)
    assert not value.count_nonzero() and not _head_live(value)

    g = Graph()
    d, both = g.dim("d", base_size=2), g.dim("both", base_size=4)
    y = g.input("y", (d, d), encoding=DENSE)
    s = g.sinkhorn(y, d, d, "s", iters=2, eps=0.)
    ones = g.offset(g.scale(y, ONE, "zero", base_factor=0.), "ones", value=1.)
    parts = g.concat([s, g.scale(ones, ONE, "minus", base_factor=-1.)], (both, d), "blocks")
    left = g.feature_reduce(parts, both, (d,), "left", "sum", (2,), False)
    right = g.feature_reduce(ones, d, (d,), "right", "mean", (3,), False)
    g.loss(g.linear(g.add(left, right, "out"), g.dim("classes"), "head"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(g)


@pytest.mark.parametrize("both", [False, True])
def test_disjoint_block_reductions_can_cancel_internally(both):
    def block(a, b):
        p = torch.cat([a, b], dim=-1)
        q = torch.cat([-a, -b], dim=-1)
        return (p + q).unsqueeze(-1).expand(-1, -1, -1, 2).mean(-1)

    class Difference(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.head = nn.Linear(8, 3, bias=False)

        def forward(self, x, y, u, v):
            left = block(x, y)
            return self.head(left + block(u, v) if both else left)

    def example(model):
        return tuple(torch.arange(60.).reshape(5, 3, 4) + j for j in range(4))

    model = Difference(2)
    _loss(model(*example(model))).backward()
    assert not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(trace(Difference, example, (2, 4), dict.fromkeys("xyuv", "BTF"), objective=CROSS_ENTROPY).graph)


@pytest.mark.parametrize("repeated", [True, False], ids=["repeated-slice", "reversed-product"])
def test_possible_feature_support_is_not_a_variation_witness(repeated):
    def example(model):
        return (torch.arange(30.).reshape(5, 3, 2) / 16 - 1,)

    class Difference(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n
            self.head = nn.Linear(n if repeated else 2, 3, bias=False)

        def forward(self, x):
            if repeated:
                a = x.repeat_interleave(self.n, dim=-1)[..., :self.n]
                b = a
            else:
                a = x * torch.roll(x, 1, -1)
                b = _expand(a, self.n)
            return self.head(a - b.mean(-1, keepdim=True))

    model = Difference(2)
    logits = model(*example(model))
    _loss(logits).backward()
    assert not logits.count_nonzero() and not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(trace(Difference, example, (2, 4), {"x": "BTF"}, objective=CROSS_ENTROPY).graph)


def test_disjoint_sources_do_not_separate_opaque_copied_statistics():
    def example(model):
        x = torch.arange(60.).reshape(5, 3, 4) / 16 - 1
        return x, x.flip(1)

    class Difference(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n
            self.head = nn.Linear(n, 3, bias=False)

        def forward(self, x, z):
            a = torch.softmax(_expand(x, self.n), dim=-1)
            b = torch.softmax(_expand(z, self.n), dim=-1)
            return self.head(a - b)

    model = Difference(2)
    logits = model(*example(model))
    _loss(logits).backward()
    assert not logits.count_nonzero() and not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(trace(Difference, example, (2, 4), {"x": "BTF", "z": "BTF"}, objective=CROSS_ENTROPY).graph)


def test_a_positive_sum_of_marked_paths_is_its_own_witness():
    from tensor_engine.torch_ops import sinkhorn

    y = torch.arange(24.).reshape(2, 3, 2, 2)
    s = sinkhorn(y.unsqueeze(-1).expand(2, 3, 2, 2, 2).mean(-1), iters=2, eps=0.)
    assert _head_live(s + s)

    g = Graph()
    d, k = g.dim("d", base_size=2), g.dim("k", base_size=2)
    y = g.expand(g.input("y", (d, d), encoding=DENSE), (d, d, k), "copies", new=(2,))
    y = g.feature_reduce(y, k, (d, d), "mean", "mean", (4,), False)
    s = g.sinkhorn(y, d, d, "s", iters=2, eps=0.)
    g.loss(g.linear(g.add(s, s, "sum"), g.dim("classes"), "head", over=(d,)), CROSS_ENTROPY)
    assert onset(g).update["head"] == 1


def test_an_execution_resolved_norm_floor_is_a_positive_constant():
    class Norm(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n
            self.norm = nn.RMSNorm(4, eps=None, elementwise_affine=False)
            self.head = nn.Linear(4, 3, bias=False)

        def forward(self, x):
            return self.head(self.norm(x * _expand(x, self.n).mean(-1, keepdim=True)))

    model = Norm(2)
    _backward(model)
    assert model.head.weight.grad.count_nonzero()
    g = trace(Norm, _example, (2, 4), {"x": "BTF"}, objective=CROSS_ENTROPY).graph
    assert onset(g).update["head.weight"] == 1


def test_common_strict_change_certifies_the_square_of_a_free_read():
    class Square(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n
            self.head = nn.Linear(n, 3, bias=False)

        def forward(self, x):
            y = _expand(x, self.n)
            a = y * y
            return self.head(a + a.mean(-1, keepdim=True))

    def example(model):
        return (torch.arange(30.).reshape(5, 3, 2) / 16 - 1,)

    model = Square(2)
    _loss(model(*example(model))).backward()
    assert model.head.weight.grad.count_nonzero()
    g = trace(Square, example, (2, 4), {"x": "BTF"}, objective=CROSS_ENTROPY).graph
    assert onset(g).update["head.weight"] == 1


@pytest.mark.parametrize("joined", [False, True], ids=["direct", "joined"])
@pytest.mark.parametrize("other", [1, 0], ids=["complementary", "same"])
def test_marked_contrasts_need_a_common_product_witness(joined, other):
    def example(model):
        return (torch.arange(30.).reshape(5, 3, 2) / 16 - 1,)

    class Product(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n
            self.head = nn.Linear(2, 3, bias=False)

        def shift(self, x, i):
            t = x[..., i:i + 1]
            u = t.expand(-1, -1, self.n).mean(-1, keepdim=True)
            return torch.cat((u, t), dim=-1).mean(-1, keepdim=True) if joined else u

        def forward(self, x):
            return self.head((x - self.shift(x, 0)) * (x - self.shift(x, other)))

    for n in (2, 4):
        model = Product(n)
        x, = example(model)
        a, b = (x - model.shift(x, i) for i in (0, other))
        logits = model(x)
        _loss(logits).backward()
        assert a.count_nonzero() and b.count_nonzero()
        for value in (a * b, logits, model.head.weight.grad):
            assert bool(value.count_nonzero()) == (other == 0)

    def reading():
        return onset(trace(Product, example, (2, 4), {"x": "BTF"}, objective=CROSS_ENTROPY).graph)

    if other == 0:
        assert reading().update == {"head.weight": 1}
    else:
        with pytest.raises(DerivationError, match="copied reduction"):
            reading()


@pytest.mark.parametrize("other", [1, 0], ids=["complementary", "same"])
def test_marked_contrasts_need_a_common_contraction_witness(other):
    from fractions import Fraction
    from tensor_engine.exponents import ONE
    from tensor_engine.primitives.mix import mix_values

    x = torch.arange(30.).reshape(5, 3, 2, 1) / 16 - 1
    a, b = (x - x[..., i:i + 1, :].expand_as(x).mean(-2, keepdim=True) for i in (0, other))
    out = mix_values(a, b, 1, n_targets=1)
    assert a.count_nonzero() and b.count_nonzero()
    assert _head_live(out) == (other == 0)

    g = Graph()
    d, k, f = g.dim("d", base_size=2), g.dim("k", base_size=1), g.dim("f", base_size=1)
    x = g.input("x", (d, f), encoding=DENSE)

    def contrast(i, name):
        selected = g.slice(x, (k, f), name + "pick", {0: (Fraction(i, 2), Fraction(i + 1, 2))})
        copies = g.expand(selected, (d, f), name + "copies", new=())
        m = g.feature_reduce(copies, d, (k, f), name + "mean", "mean", (2,), True)
        neg = g.scale(m, ONE, name + "minus", base_factor=-1.)
        return g.add(x, g.expand(neg, (d, f), name + "shift", new=()), name)

    mix = g.mix(contrast(0, "a"), contrast(other, "b"), d, "mixed")
    g.loss(g.linear(mix, g.dim("classes"), "head"), CROSS_ENTROPY)
    if other == 0:
        assert onset(g).update["head"] == 1
    else:
        with pytest.raises(DerivationError, match="copied reduction"):
            onset(g)


def test_a_marked_contrast_cannot_be_gated_by_an_unmarked_complement():
    def example(model):
        return (torch.arange(30.).reshape(5, 3, 2) / 16 - 1,)

    class Gate(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n
            self.head = nn.Linear(2, 3, bias=False)

        def forward(self, x):
            m = x[..., :1].expand(-1, -1, self.n).mean(-1, keepdim=True)
            return self.head((x - m) * (x - x[..., 1:]))

    model = Gate(2)
    _loss(model(*example(model))).backward()
    assert not model.head.weight.grad.count_nonzero()
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(trace(Gate, example, (2, 4), {"x": "BTF"}, objective=CROSS_ENTROPY).graph)


def test_disjoint_copied_paths_without_an_addition(monkeypatch):
    from tensor_engine import core
    from tensor_engine.exponents import ONE

    x = torch.arange(15.).reshape(5, 3, 1)
    m = x.expand(-1, -1, 2).mean(-1, keepdim=True)
    t = torch.cat((m, 0. * x), dim=-1)
    assert t.count_nonzero() and not _head_live(t * t.roll(1, -1))
    g = Graph()
    d, k = g.dim("d", base_size=2), g.dim("one", base_size=1)
    x = g.input("x", k, encoding=DENSE)
    m = g.feature_reduce(g.expand(x, (d,), "copies", new=()), d, k, "mean", "mean", (2,), True)
    t = g.concat([m, g.scale(x, ONE, "zero", base_factor=0.)], (d,), "joined")
    r = g.spatial_transform(t, "roll", ("roll", (1,), (2,)), input_shape=("batch", 3, d))
    g.loss(g.linear(g.mul(t, r, "gate"), g.dim("classes"), "head"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="copied reduction"):
        onset(g)
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
        onset(g)

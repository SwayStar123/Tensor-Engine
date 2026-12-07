"""The verified core's mean-zero certificate for residual writes (`write_parity`, `Core/MeanZero.lean`): every
counterexample #619's reviews found is refused, small sound cases are certified, the declared facts it rests on hold
numerically, and without the core the engine states every write the core refuses, as the core's path does."""
from __future__ import annotations

from dataclasses import replace
from functools import partial

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, Mono, core, derive_for, parameterize, roles, rule_memo, write_parity
from tensor_engine import frontend
from tensor_engine.buffers import BufferFamily
from tensor_engine.frontend import trace
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.primitives.act import Act
from tensor_engine.primitives.route import route
from tests.derivation_grid import GRAPHS
from tests.test_measurable import case_tapes

needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")
STATED = "writes mean zero over depth"
CERTIFIED_PREMISES = "certified mean-zero writes"


def _block(g: Graph):
    d = g.dim("d", width=1)
    return d, g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream",
                       depth=Mono.of(depth=1))


def _head(g: Graph, h) -> Graph:
    g.loss(g.linear(g.norm(h, "ln_f"), g.dim("out"), "W_out"))
    return g


def _update(g: Graph, name: str):
    return g.tensors[name].producer


def _read_mean_zero(g: Graph, update) -> bool:
    """Whether `roles` reads a part of ``update``'s summed writes as mean zero (a CLT sum over depth)."""
    means = roles.write_means(g, update)
    return any(means.get(id(update.inputs[i]), roles.WHOLE).rest == roles.MEAN_ZERO
               for i in roles.summed_writes(update))


# ----- the counterexamples of #619's reviews ---------------------------------------------------------------------------
def _norm_of_copies() -> Graph:
    """a = A_l c over a fixed vector c, x = a + B_l relu(a), the write norm(x): each normalised coordinate has
    conditional mean -P(B_l < -1) < 0."""
    g = Graph()
    d, h = _block(g)
    g.init_laws.update(A="normal", B="normal")
    a = g.gain(g.input("c", d, encoding="dense"), "a", dims=(), param_name="A")
    s = g.add(a, g.gain(g.act(a, "relu", name="r"), "b", dims=(), param_name="B"), "s")
    return _head(g, g.residual(h, g.norm(s, "n", gain=False), "res", scale=Mono.of(depth=-1)))


def _draw_twice() -> Graph:
    """gain(gain(h, G_l), G_l): E[G_l^2 h_l] = h_l."""
    g = Graph()
    _, h = _block(g)
    g.init_laws["G"] = "normal"
    write = g.gain(g.gain(h, "g1", dims=(), param_name="G"), "g2", dims=(), param_name="G")
    return _head(g, g.residual(h, write, "res", scale=Mono.of(depth=-1)))


def _buffer_recurrence() -> Graph:
    """u_l = W_l h_l, then a write B_l - h'_l with a per-layer buffer B_l: with B_l = sign(W_{l+1}) the next block
    starts at B_l and its first write |W_{l+1}| has a positive mean."""
    g = Graph()
    d, h = _block(g)
    g.init_laws["W"] = "normal"
    h1 = g.residual(h, g.gain(h, "u", dims=(), param_name="W"), "res_u", scale=Mono.of(depth=-1))
    shift = g.offset(g.norm(g.input("e", d, encoding="dense"), "e_n", gain=False), "b_shift", table="shift")
    shift.producer.attrs.update(buffer="shift", buffer_axis=-1)
    return _head(g, g.residual(h1, g.add(shift, g.gain(h1, "neg", dims=()), "w2"), "res_b", scale=Mono.of(depth=-1)))


def _hyper(correlated: bool) -> Graph:
    """A fresh branch W_l c written through a hyper-residual weighed by a gate: sigmoid(V W_l c) (correlated: the
    written product keeps a positive mean) or sigmoid(V norm(h)) (independent of W_l)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.stream(g.expand(x, (n, d), "copies", new=(0,)), "stream", depth=Mono.of(depth=1))
    branch = g.linear(g.norm(g.input("c", g.dim("cin"), encoding="dense"), "c_n", gain=False), d, "W_b")
    gate = g.act(g.linear(branch if correlated else g.norm(h, "h_n", gain=False), (n,), "V"), "sigmoid", name="C")
    b = g.sinkhorn(g.bias(g.linear(x, (n, n), "W_res"), "S_res", zero_init=True), n, n, "B")
    h = g.hyper_residual(h, b, gate, branch, "res", scale=Mono.of(depth=-1))
    pre = g.act(g.bias(g.linear(g.norm(h, "xf", gain=False), (n,), "W_head_pre"), "S_head_pre", zero_init=True),
                "sigmoid", name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, h, n, "collapse"), "ln_f"), vocab, "head"))
    return g


def _routed() -> Graph:
    """A routed write over values V_l norm(h), scores of a linear router at eps = 0: its normaliser may vanish."""
    g = Graph()
    d, h = _block(g)
    members = g.dim("members", base_size=2)
    hn = g.norm(h, "h_n")
    routed = g.route(g.linear(hn, members, "W_s"), g.linear(hn, (members, d), "W_v"), members, Mono(), "routed",
                     top_base_size=1)
    return _head(g, g.residual(h, routed, "res", scale=Mono.of(depth=-1)))


def _plain(kind: str) -> Graph:
    """W norm(h) ("linear"), W2 relu(W1 norm(h)) ("mlp"), W2 sqrt(sigmoid(tanh(W1 norm(h)))) ("sqrt": on its
    positive floor), relu(W norm(h)) ("relu"), a zero-initialised W norm(h) ("zero"), W_c c + W norm(h) ("projected":
    odd only in the joint flip), W_c c + W2 relu(W1 norm(h)) ("mlp projected": in that of each outermost map) and
    W_c c + relu(W norm(h)) ("relu projected": an even branch beside an odd one, odd in no flip)."""
    g = Graph()
    d, h = _block(g)
    hn = g.norm(h, "h_n")
    write = {"linear": lambda: g.linear(hn, d, "W"),
             "mlp": lambda: g.linear(g.act(g.linear(hn, g.dim("ff", width=1), "W1"), "relu", name="a"), d, "W2"),
             "sqrt": lambda: g.linear(g.act(g.act(g.act(g.linear(hn, g.dim("ff", width=1), "W1"), "tanh", name="t"),
                                                 "sigmoid", name="s"), "sqrt", name="a"), d, "W2"),
             "relu": lambda: g.act(g.linear(hn, d, "W"), "relu", name="a"),
             "zero": lambda: g.linear(hn, d, "W", zero_init=True),
             "projected": lambda: g.add(g.linear(g.input("c", g.dim("cin"), encoding="dense"), d, "W_c"),
                                        g.linear(hn, d, "W"), "w"),
             "mlp projected": lambda: g.add(g.linear(g.input("c", g.dim("cin"), encoding="dense"), d, "W_c"),
                                            g.linear(g.act(g.linear(hn, g.dim("ff", width=1), "W1"), "relu",
                                                           name="a"), d, "W2"), "w"),
             "relu projected": lambda: g.add(g.linear(g.input("c", g.dim("cin"), encoding="dense"), d, "W_c"),
                                             g.act(g.linear(hn, d, "W"), "relu", name="a"), "w")}[kind]()
    return _head(g, g.residual(h, write, "res", scale=Mono.of(depth=-1)))


class _Stack(nn.Module):
    def __init__(self, width, depth, block, blocks=None):
        super().__init__()
        self.blocks = nn.ModuleList(blocks or [block(width) for _ in range(depth)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return torch.relu(x)


class _ReluBlock(nn.Module):
    def __init__(self, width, projected=False):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)
        self.down = nn.Linear(width, width, bias=False) if projected else None

    def forward(self, x):
        y = torch.relu(self.proj(x))
        return x + (y if self.down is None else self.down(y))


class _RoutedBlock(nn.Module):
    """x + route(sigmoid(tanh(values.sum(-1))), values), values W_e x per member, top-1 normalised: the pick keeps a
    positive mean."""
    def __init__(self, width, members=2):
        super().__init__()
        self.proj = nn.Linear(width, members * width, bias=False)
        self.members = members

    def forward(self, x):
        values = self.proj(x).unflatten(-1, (self.members, -1))
        return x + route(torch.sigmoid(torch.tanh(values.sum(-1))), values, 1)


def _traced(block) -> Graph:
    return trace(partial(_Stack, block=block), lambda m: (torch.randn(2, 4, m.blocks[0].proj.in_features),), None,
                 {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)}, objective=CROSS_ENTROPY).graph


def _traced_update(block) -> tuple[Graph, object]:
    g = _traced(block)
    update, = [op for op in g.ops if of(op).stream_role == "update"]
    return g, update


REFUSED = {
    "norm of copies": lambda: (g := _norm_of_copies(), _update(g, "res")),
    "draw applied twice": lambda: (g := _draw_twice(), _update(g, "res")),
    "buffer recurrence": lambda: (g := _buffer_recurrence(), _update(g, "res_u")),
    "correlated hyper-residual gate": lambda: (g := _hyper(True), _update(g, "res")),
    "normaliser that may vanish": lambda: (g := _routed(), _update(g, "res")),
    "bare relu": lambda: (g := _plain("relu"), _update(g, "res")),
    "joint set with an even branch": lambda: (g := _plain("relu projected"), _update(g, "res")),
    "traced bare relu": lambda: _traced_update(_ReluBlock),
    "traced dependent route": lambda: _traced_update(_RoutedBlock),
}


@needs_core
@pytest.mark.parametrize("case", REFUSED)
def test_a_counterexample_is_refused_and_any_mean_zero_reading_of_it_stated(case):
    g, update = REFUSED[case]()
    assert write_parity.request(g, update) is not None
    assert write_parity.certified(g, update) is None
    if _read_mean_zero(g, update):
        assert roles.UNCERTIFIED in roles.unproved_writes(g)[update.output.name]


CERTIFIED = {
    "linear": (lambda: (g := _plain("linear"), _update(g, "res")), {"W"}),
    "mlp": (lambda: (g := _plain("mlp"), _update(g, "res")), {"W2"}),
    "root on its positive floor": (lambda: (g := _plain("sqrt"), _update(g, "res")), {"W2"}),
    "zero init": (lambda: (g := _plain("zero"), _update(g, "res")), set()),
    "independent hyper-residual gate": (lambda: (g := _hyper(False), _update(g, "res")), {"W_b"}),
    "joint flip": (lambda: (g := _plain("projected"), _update(g, "res")), {"W_c", "W"}),
    "joint flip of outermost maps": (lambda: (g := _plain("mlp projected"), _update(g, "res")), {"W_c", "W2"}),
}


@needs_core
@pytest.mark.parametrize("case", CERTIFIED)
def test_a_sound_write_is_certified_and_not_stated(case):
    build, keys = CERTIFIED[case]
    g, update = build()
    assert _read_mean_zero(g, update)
    assert write_parity.certified(g, update) == keys
    assert roles.UNCERTIFIED not in roles.unproved_writes(g).get(update.output.name, "")
    assert CERTIFIED_PREMISES in {s.name for s in derive_for(g, ADAM).stated}


@needs_core
def test_a_traced_write_odd_in_its_own_draw_is_certified():
    """W_down relu(W_up x)."""
    g, update = _traced_update(partial(_ReluBlock, projected=True))
    assert write_parity.certified(g, update) == {"blocks.0.down.weight"}


class _CoupledBlock(_ReluBlock):
    """W_down relu(W_up x), W_down built as a copy of W_up."""
    def __init__(self, width):
        super().__init__(width, projected=True)
        self.down.weight.data.copy_(self.proj.weight.data)


@needs_core
def test_a_coupled_build_is_certified_under_its_stated_premise_of_independent_init_draws():
    """`Traced.init_` redraws both maps independently: the certificate holds there, and says it rests on that."""
    g, update = _traced_update(_CoupledBlock)
    assert write_parity.certified(g, update) == {"blocks.0.down.weight"}
    assert CERTIFIED_PREMISES in {s.name for s in derive_for(g, ADAM).stated}


class _BiasedRouteBlock(nn.Module):
    """x + route(sigmoid(router x) + bias, values), values W_e x per member, top-1 unnormalised, the selection bias a
    module buffer: zeros, a view of the router's storage (``aliased``) or drawn under the build's seed (``seeded``: the
    same in every block, so the stack check passes); ``lazy`` fills it from the router on its first forward."""
    def __init__(self, width, bias="zeros", members=2, lazy=False):
        super().__init__()
        self.lazy = lazy
        self.proj = nn.Linear(width, members * width, bias=False)
        self.router = nn.Linear(width, members, bias=False)
        drawn = {"zeros": lambda: torch.zeros(members), "aliased": lambda: self.router.weight.data[:, 0],
                 "seeded": lambda: torch.randn(members, generator=torch.Generator().manual_seed(torch.initial_seed()))}
        self.register_buffer("bias", drawn[bias]())
        self.members = members

    def forward(self, x):
        if self.lazy:
            self.bias.copy_(self.router.weight[:, 0].detach())
            self.lazy = False
        values = self.proj(x).unflatten(-1, (self.members, -1))
        return x + route(torch.sigmoid(self.router(x)), values, 1, normalize=False, bias=self.bias)


@needs_core
def test_a_traced_selection_bias_buffer_is_fixed_and_the_write_through_it_certified():
    """A module buffer the trace reads is fixed at init (`Graph.fixed_buffers`): the routed write it selects for is
    certified by its values' own draw."""
    g, update = _traced_update(_BiasedRouteBlock)
    buffers = {op.attrs["buffer"] for op in g.ops if "buffer" in op.attrs}
    assert buffers and g.fixed_buffers == buffers
    assert write_parity.certified(g, update) == {"blocks.0.proj.weight"}


def test_a_buffer_sharing_a_parameter_s_storage_is_not_fixed():
    """`Traced.init_` rewrites a parameter in place, so a buffer viewing its storage follows the redraw."""
    shared, own = _BiasedRouteBlock(4, bias="aliased"), _BiasedRouteBlock(4)
    names = {"bias"}
    assert frontend._fixed_buffers([shared], str, names) == frozenset()
    assert frontend._fixed_buffers([own], str, names) == names
    assert frontend._fixed_buffers([own, shared], str, names) == frozenset()


class _Tabled(nn.Module):
    """proj(x) + a table buffer declared a family (`buffers.BufferFamily`): one setup code reads."""
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(4, width)
        self.register_buffer("table", torch.linspace(1.0, 2.0, width))
        self.tensor_engine_buffer_families = {"table": BufferFamily(
            "linspace profile", lambda op, ctx: torch.linspace(1.0, 2.0, ctx.size(op.inputs[0].dims[-1])))}

    def forward(self, x):
        return self.proj(x) + self.table


def test_traced_init_writes_no_family_buffer():
    traced = trace(_Tabled, lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    model = _Tabled(8)
    table = model.table.clone()
    traced.init_(model, parameterize(derive_for(traced.graph, ADAM), ADAM), {"width": 8})
    assert torch.equal(model.table, table)


def test_traced_init_writes_no_buffer():
    """`Graph.fixed_buffers`' premise: `Traced.init_` redraws the parameters and leaves every module buffer as built."""
    traced = trace(partial(_Stack, block=_BiasedRouteBlock),
                   lambda m: (torch.randn(2, 4, m.blocks[0].proj.in_features),), None, {"x": "BTF"},
                   axes={"width": (8, 16), "depth": (1, 2)}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    model = _Stack(8, 2, _BiasedRouteBlock)
    buffers = {name: b.clone() for name, b in model.named_buffers()}
    weights = {name: p.clone() for name, p in model.named_parameters()}
    traced.init_(model, rules, {"width": 8, "depth": 2})
    assert all(torch.equal(b, buffers[name]) for name, b in model.named_buffers())
    assert all(not torch.equal(p, weights[name]) for name, p in model.named_parameters())


@needs_core
def test_a_buffer_drawn_at_build_is_fixed():
    """No forward and no `Traced.init_` writes it: a function of build-time draws, independent of init_'s fresh ones,
    whatever its value."""
    g, update = _traced_update(partial(_BiasedRouteBlock, bias="seeded"))
    assert g.fixed_buffers == {"blocks.0.bias"}
    assert write_parity.certified(g, update) == {"blocks.0.proj.weight"}


def _depth_traced(blocks) -> Graph:
    """``blocks(depth)`` stacked, traced along depth only: every build's first forward is its eager run."""
    return trace(lambda depth: _Stack(8, depth, None, blocks(depth)), lambda m: (torch.randn(2, 4, 8),), None,
                 {"x": "BTF"}, axes={"depth": (1, 2)}, objective=CROSS_ENTROPY).graph


@needs_core
@pytest.mark.parametrize("lazy", ["every layer", "a later layer"], ids=str)
def test_a_buffer_a_first_forward_fills_is_not_fixed(lazy):
    """A placeholder filled from the router on the first forward (the trace's graph omits the write): after
    `Traced.init_` it follows the new draws, so neither it nor the write through it is fixed; a stack's buffer is fixed
    only if every layer's is."""
    g = _depth_traced(lambda depth: [_BiasedRouteBlock(8, lazy=lazy == "every layer" or k > 0) for k in range(depth)])
    update, = [op for op in g.ops if of(op).stream_role == "update"]
    assert _read_mean_zero(g, update)
    assert g.fixed_buffers == frozenset()
    assert write_parity.certified(g, update) is None


def initialised(bias: str):
    """`Traced.init_` of a stack whose route bias is ``bias``, traced with a zero one."""
    traced = trace(partial(_Stack, block=_BiasedRouteBlock),
                   lambda m: (torch.randn(2, 4, m.blocks[0].proj.in_features),), None, {"x": "BTF"},
                   axes={"width": (8, 16), "depth": (1, 2)}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    return traced.init_(_Stack(8, 2, partial(_BiasedRouteBlock, bias=bias)), rules, {"width": 8, "depth": 2})


def test_traced_init_refuses_a_model_whose_fixed_buffer_shares_a_parameter_s_storage():
    with pytest.raises(frontend.FrontendError, match="fixed at init"):
        initialised("aliased")


@pytest.mark.parametrize("answer", ["odd 2 param%09W", "odd 0", "odd x param%09W", "odd 1 W", "odd 1 noise%09W",
                                    "odd 1 param%09", "zero param%09W", "none 1", "odd 1 param%09W param%09V", ""])
def test_a_malformed_answer_raises(answer):
    with pytest.raises(core.CoreError):
        write_parity._read(answer)


@needs_core
def test_a_certified_linear_write_states_nothing_and_the_fallback_states_it(monkeypatch):
    g = _plain("linear")
    with rule_memo.scope(fresh=True):
        assert STATED not in {s.name for s in derive_for(g, ADAM).stated}
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True):
        stated = {s.name: s.statement for s in derive_for(g, ADAM).stated}
    assert "res (" in stated[STATED] and core.UNAVAILABLE.name in stated


@needs_core
def test_the_certificate_rests_on_the_declared_facts(monkeypatch):
    """A relu declared odd (false: `soundness.check_odd_slots` refutes it, `tests/test_soundness.py`) would certify
    the bare relu write: the core reads the primitives' facts, nothing else."""
    g = _plain("relu")
    update = _update(g, "res")
    assert write_parity.certified(g, update) is None
    monkeypatch.setattr(Act, "odd_slots", lambda self, op: (0,))
    assert write_parity.certified(g, update) == {"W"}


@needs_core
def test_the_fallback_states_every_write_the_core_refuses(monkeypatch):
    """The conservative path certifies nothing: on every grid graph, every write the core refuses is stated by both
    alike, and the only writes the fallback alone states are those the core certifies (both seen)."""
    graphs = {name: build() for name, build in GRAPHS.items()}
    answers, verified = {}, {}
    for name, graph in graphs.items():
        answers[name] = {op.output.name: write_parity.certified(graph, op) for op in graph.ops
                         if of(op).stream_role == "update"}
        verified[name] = roles.unproved_writes(graph)
    monkeypatch.setattr(core, "_LIB", None)
    branches = set()
    for name, graph in graphs.items():
        fallback = roles.unproved_writes(graph)
        assert all(write_parity.certified(graph, op) is None for op in graph.ops if of(op).stream_role == "update")
        assert verified[name].keys() <= fallback.keys(), name
        for update, why in fallback.items():
            certified = answers[name][update] is not None
            branches.add(certified)
            if certified:
                assert roles.UNCERTIFIED in why, (name, update)
                assert roles.UNCERTIFIED not in verified[name].get(update, ""), (name, update)
            else:
                assert verified[name].get(update) == why, (name, update)
    assert branches == {True, False}, branches


def test_an_update_adds_a_term_odd_in_its_summed_writes():
    """The fact the term node rests on (`write_parity`): u(.., -w) + u(.., w) = 2 u(.., 0) in the summed writes w,
    executed on every conformance case and grid graph."""
    seen = set()
    for label, model, tape in case_tapes():
        for op, layer, xs, out in tape:
            writes = roles.summed_writes(op)
            if not writes:
                continue
            w = None if op.param is None else model.used_parameter(op, layer)
            ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))

            def run(sign):
                with torch.no_grad():
                    return of(op).run(op, [sign * x if i in writes else x for i, x in enumerate(xs)], w, ctx)
            assert torch.allclose(run(-1) + run(1), 2 * run(0), rtol=1e-12, atol=1e-12), (label, op.output.name)
            seen.add(op.kind)
    assert {"residual", "hyper_residual"} <= seen, seen

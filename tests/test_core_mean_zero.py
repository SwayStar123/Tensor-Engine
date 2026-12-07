"""The verified core's mean-zero certificate for residual writes (`write_parity`, `Core/MeanZero.lean`): every
counterexample #619's reviews found is refused, small sound cases are certified, the declared facts it rests on hold
numerically, and without the core the engine states every write the core refuses, as the core's path does."""
from __future__ import annotations

from dataclasses import replace
from functools import partial

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, Mono, core, derive_for, roles, rule_memo, write_parity
from tensor_engine.frontend import trace
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.primitives.act import Act
from tensor_engine.primitives.route import route
from tests.derivation_grid import GRAPHS
from tests.test_measurable import case_tapes

needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")
STATED = "writes mean zero over depth"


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


def _routed(scores: str) -> Graph:
    """A routed write over values V_l norm(h): scores of a linear router at eps = 0 (its normaliser may vanish: not
    defined everywhere) or a softmax of it (a positive floor: defined)."""
    g = Graph()
    d, h = _block(g)
    members = g.dim("members", base_size=2)
    hn = g.norm(h, "h_n")
    logits = g.linear(hn, members, "W_s")
    weights = logits if scores == "linear" else g.feature_softmax(logits, members, "probs")
    routed = g.route(weights, g.linear(hn, (members, d), "W_v"), members, Mono(), "routed", top_base_size=1)
    return _head(g, g.residual(h, routed, "res", scale=Mono.of(depth=-1)))


def _plain(kind: str) -> Graph:
    """W norm(h) ("linear"), W2 relu(W1 norm(h)) ("mlp"), relu(W norm(h)) ("relu"), a zero-initialised W norm(h)
    ("zero")."""
    g = Graph()
    d, h = _block(g)
    hn = g.norm(h, "h_n")
    write = {"linear": lambda: g.linear(hn, d, "W"),
             "mlp": lambda: g.linear(g.act(g.linear(hn, g.dim("ff", width=1), "W1"), "relu", name="a"), d, "W2"),
             "relu": lambda: g.act(g.linear(hn, d, "W"), "relu", name="a"),
             "zero": lambda: g.linear(hn, d, "W", zero_init=True)}[kind]()
    return _head(g, g.residual(h, write, "res", scale=Mono.of(depth=-1)))


class _Stack(nn.Module):
    def __init__(self, width, depth, block):
        super().__init__()
        self.blocks = nn.ModuleList(block(width) for _ in range(depth))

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
    """x + route(scores, values), values W_e x per member, top-1 normalised; scores a softmax of their own router
    ("independent") or sigmoid(tanh) of each member's value sum ("dependent": the pick keeps a positive mean)."""
    def __init__(self, width, scores, members=2):
        super().__init__()
        self.proj = nn.Linear(width, members * width, bias=False)
        self.router = nn.Linear(width, members, bias=False)
        self.members, self.scores = members, scores

    def forward(self, x):
        values = self.proj(x).unflatten(-1, (self.members, -1))
        scores = (torch.softmax(self.router(x), -1) if self.scores == "independent"
                  else torch.sigmoid(torch.tanh(values.sum(-1))))
        return x + route(scores, values, 1)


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
    "normaliser that may vanish": lambda: (g := _routed("linear"), _update(g, "res")),
    "bare relu": lambda: (g := _plain("relu"), _update(g, "res")),
    "traced bare relu": lambda: _traced_update(_ReluBlock),
    "traced dependent route": lambda: _traced_update(partial(_RoutedBlock, scores="dependent")),
}


@needs_core
@pytest.mark.parametrize("case", REFUSED)
def test_a_counterexample_is_refused_and_any_mean_zero_reading_of_it_stated(case):
    g, update = REFUSED[case]()
    assert write_parity.request(g, update) is not None
    assert write_parity.certified(g, update) is None
    if _read_mean_zero(g, update):
        assert "no certificate from the verified core" in roles.unproved_writes(g)[update.output.name]


CERTIFIED = {
    "linear": (lambda: (g := _plain("linear"), _update(g, "res")), {"W"}),
    "mlp": (lambda: (g := _plain("mlp"), _update(g, "res")), {"W2"}),
    "zero init": (lambda: (g := _plain("zero"), _update(g, "res")), {write_parity.ZERO}),
    "independent hyper-residual gate": (lambda: (g := _hyper(False), _update(g, "res")), {"W_b"}),
    "softmax router": (lambda: (g := _routed("softmax"), _update(g, "res")), {"W_v"}),
}


@needs_core
@pytest.mark.parametrize("case", CERTIFIED)
def test_a_sound_write_is_certified_and_not_stated(case):
    build, keys = CERTIFIED[case]
    g, update = build()
    assert write_parity.certified(g, update) in keys
    assert "no certificate" not in roles.unproved_writes(g).get(update.output.name, "")


@needs_core
@pytest.mark.parametrize("scores", ["independent", "projected"])
def test_a_traced_write_odd_in_its_own_draw_is_certified(scores):
    """W_down relu(W_up x), and a route over values W_e x weighed by a softmax of its own router (executed mean zero,
    #619)."""
    block = partial(_ReluBlock, projected=True) if scores == "projected" else partial(_RoutedBlock, scores=scores)
    g, update = _traced_update(block)
    assert write_parity.certified(g, update) is not None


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
    assert write_parity.certified(g, update) == "W"


@needs_core
@pytest.mark.parametrize("name", GRAPHS)
def test_the_fallback_states_every_write_the_core_refuses(name, monkeypatch):
    """The conservative path certifies nothing: every write the core refuses is stated by both alike, and the only
    writes the fallback alone states are those the core certifies."""
    graph = GRAPHS[name]()
    updates = [op for op in graph.ops if of(op).stream_role == "update"]
    answers = {op.output.name: write_parity.certified(graph, op) for op in updates}
    verified = roles.unproved_writes(graph)
    monkeypatch.setattr(core, "_LIB", None)
    assert all(write_parity.certified(graph, op) is None for op in updates)
    fallback = roles.unproved_writes(graph)
    assert verified.keys() <= fallback.keys()
    for update, why in fallback.items():
        if answers[update] is None:
            assert verified.get(update) == why, update
        else:
            assert "no certificate from the verified core" in why, update
            assert "no certificate" not in verified.get(update, ""), update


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

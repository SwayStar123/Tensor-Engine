"""Frozen (non-trained) parameters, `Param.trainable`: no update, no lr, no optimizer group."""
import pytest
import torch
import torch.nn as nn

from tensor_engine import ADAM, Graph, Mono, derive_for, lint, parameterize, solve, uniqueness
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.codegen import generate
from tensor_engine.exponents import Var
from tensor_engine.frontend import trace
from tensor_engine.solve import DerivationError
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.compare import compare

from tensor_engine.model_zoo.models import hourglass, mlp

n = Mono.of


def two_layer(frozen=()) -> Graph:
    """x (fixed) -> W_in -> relu -> W_out (fixed): an embedding-like and a readout-like matrix."""
    g = Graph()
    d_in, hidden, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), hidden, "W_in"), "relu", name="h")
    g.loss(g.linear(h, d_out, "W_out"))
    g.freeze(*frozen)
    return g


def lora(frozen=("W_in", "W", "W_out")) -> Graph:
    """A frozen base W (hidden x hidden) plus a zero-init adapter B A of fixed rank, between a frozen input
    matrix and a frozen readout."""
    g = Graph()
    d_in, hidden, rank, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("rank"), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), hidden, "W_in"), "relu", name="h")
    adapter = g.linear(g.linear(h, rank, "A"), hidden, "B", zero_init=True)
    y = g.act(g.add(g.linear(h, hidden, "W"), adapter, "sum"), "relu", name="y")
    g.loss(g.linear(y, d_out, "W_out"))
    g.freeze(*frozen)
    return g


def test_frozen_readout_changes_only_through_its_init_part():
    d = derive_for(two_layer(frozen=("W_out",)), ADAM)
    out = d.params["W_out"]
    assert d.issues == [] and out.mu is None and out.sigma == n(width=-1)
    # the logits' change is W_out's random part on the hidden change (spectral gain n): no update of its own
    logits = d.graph.loss_inputs[0].name
    assert d.delta[logits] == out.sigma + n(width=1) + d.delta["h"] == Mono()
    assert out.grad == Mono()                               # its gradient is still reported


def test_a_frozen_input_matrix_frees_the_next_init():
    trained = derive_for(two_layer(), ADAM)
    frozen = derive_for(two_layer(frozen=("W_in",)), ADAM)
    assert trained.params["W_out"].sigma == n(width=-1)    # the hidden layer changes by O(1): muP's 1/n readout
    assert frozen.delta["h"] is None                       # nothing upstream moves
    assert frozen.params["W_out"].sigma == n(width="-1/2")  # so the readout keeps its CLT init
    assert frozen.params["W_out"].mu == trained.params["W_out"].mu == n(width=-1)


@pytest.mark.parametrize("frozen", ["W_h1", "W_out"])
def test_engine_agrees_with_the_tp_limit(frozen):
    """The infinite-width limit never steps a frozen parameter; every forward / change / gradient / update order
    of the engine's derivation matches it."""
    g = mlp(depth=3, act="tanh")
    g.freeze(frozen)
    d = derive_for(g, ADAM)
    rows = compare(g, d, parameterize(d, ADAM), ADAM, {"in": 8, "hidden": 16, "out": 8},
                   torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]]), virtual=64, sample=256)
    assert [str(r) for r in rows if r.verdict != "agree" and r.name != "x"] == []


def test_lora_adapters_get_rules():
    d = derive_for(lora(), ADAM)
    assert d.issues == []
    assert all(d.params[p].mu is None for p in ("W_in", "W", "W_out"))
    assert (d.params["A"].sigma, d.params["A"].mu) == (n(width="-1/2"), n(width=-1))
    assert (d.params["B"].sigma, d.params["B"].mu) == (None, Mono())
    rules = parameterize(d, ADAM)
    assert (rules["A"].lr, rules["B"].lr) == (n(width=-1), Mono())    # LoRA+'s Adam rates


def test_parameterize_gives_frozen_parameters_no_optimizer_hyperparameters():
    rules = parameterize(derive_for(lora(), ADAM), ADAM)
    r = rules["W"]
    assert (r.lr, r.eps, r.weight_decay, r.one_minus_beta1, r.one_minus_beta2) == (None,) * 5
    assert r.init_std == n(width="-1/2") and r.multiplier == Mono()


def _model() -> GraphModel:
    g = lora()
    d = derive_for(g, ADAM)
    return GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 4, "hidden": 8, "rank": 2, "out": 3}, {"width": 1.0}, {}))


def test_graph_model_freezes_and_param_groups_skip_frozen():
    model = _model()
    assert {k for k, p in model.params.items() if p.requires_grad} == {"A__0", "B__0"}
    groups = param_groups(model.params, model.rules, {"width": 1.0}, 1e-3, 1e-8,
                          engine_name=lambda k: k.rsplit("__", 1)[0], base_betas=(0.9, 0.99))
    assert [g["name"] for g in groups] == ["A__0", "B__0"]
    # the engine flag alone (lr None) also excludes a parameter that requires grad
    params = {k: nn.Parameter(p.detach().clone()) for k, p in model.params.items()}
    groups = param_groups(params, model.rules, {"width": 1.0}, 1e-3, 1e-8, engine_name=lambda k: k.rsplit("__", 1)[0],
                          base_betas=(0.9, 0.99))
    assert [g["name"] for g in groups] == ["A__0", "B__0"]


class Frozen(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(8, width), nn.Linear(width, 4)
        nn.init.zeros_(self.fc2.bias)
        self.fc1.requires_grad_(False)          # weight and (random) bias frozen
        self.fc2.bias.requires_grad_(False)     # frozen and zero: adds nothing

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def test_frontend_reads_requires_grad():
    t = trace(Frozen, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    trainable = {name: p.trainable for name, p in t.graph.params.items()}
    assert trainable == {"fc1.weight": False, "fc1.bias": False, "fc2.weight": True}
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    model = Frozen(32)
    t.init_(model, rules, {"width": 32})                                       # the dropped zero bias stays zero
    assert torch.all(model.fc2.bias == 0)
    assert [g["name"] for g in t.param_groups(model, rules, {"width": 32}, 1e-3, 1e-8,
                                              base_betas=(0.9, 0.99))] == ["fc2.weight"]


def test_frozen_zero_init_is_an_error():
    g = lora(frozen=("W_in", "B"))
    with pytest.raises(DerivationError, match="identically zero"):
        derive_for(g, ADAM)


# ----- pretrained frozen parameters: `Graph.freeze(pretrained=...)` ------------------------------------------------

def adapter_stack(pretrained) -> Graph:
    """A residual stack (one representative block) of tanh(W_up + B_up A_up) -> W_down + B_down A_down between a frozen
    embedding and a frozen unembedding; the base frozen as ``pretrained`` (`Graph.freeze`)."""
    g = Graph()
    vocab, d, rank = g.dim("vocab"), g.dim("d_model", width=1), g.dim("rank")

    def adapted(x, name):
        a = g.linear(x, rank, name + "_A")
        return g.add(g.linear(x, d, name), g.linear(a, d, name + "_B", zero_init=True), name + "_sum")

    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    u = g.act(adapted(g.norm(h, "ln", gain=False), "W_up"), "tanh", name="u")
    h = g.residual(h, adapted(u, "W_down"), "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f", gain=False), vocab, "unembed"))
    g.freeze("embed", "W_up", "W_down", "unembed", pretrained=pretrained)
    return g


def test_freeze_records_pretraining():
    g = two_layer()
    g.freeze("W_out", pretrained=True)
    g.freeze("W_in", pretrained=False)            # False: a fresh frozen init, as no argument
    assert (g.params["W_out"].trainable, g.params["W_out"].pretrained) == (False, True)
    assert (g.params["W_in"].trainable, g.params["W_in"].pretrained) == (False, None)


def test_pretrained_parameters_take_their_trained_init_and_grown_part():
    """sigma and grown = mu are read off the graph with the pretrained parameters trained; the rest is re-derived."""
    trained = derive_for(lora(frozen=()), ADAM)
    g = lora(frozen=())
    g.freeze("W_in", "W", "W_out", pretrained=True)
    d = derive_for(g, ADAM)
    assert d.issues == []
    for name in ("W_in", "W", "W_out"):
        assert d.pretraining[name] == (trained.params[name].sigma, trained.params[name].mu)
        assert (d.params[name].sigma, d.params[name].mu) == (trained.params[name].sigma, None)
    assert parameterize(d, ADAM)["W"].lr is None


def test_a_pretrained_zero_init_readout_acts_through_its_grown_part():
    g = two_layer()
    g.params["W_out"].zero_init = True
    g.freeze("W_out", pretrained=True)
    d = derive_for(g, ADAM)
    assert d.issues == [] and d.pretraining["W_out"] == (None, n(width=-1))
    logits = d.graph.loss_inputs[0].name
    assert d.forward[logits] == Mono()            # grown n^-1, aligned over n: O(1) logits
    assert d.delta[logits] == Mono()              # the grown part on the hidden change, aligned
    assert d.grad["h"] == n(width=-1)             # the backward signal passes through the grown part only
    fresh = two_layer()
    fresh.params["W_out"].zero_init = True
    fresh.freeze("W_out")
    with pytest.raises(DerivationError, match="identically zero"):
        derive_for(fresh, ADAM)


def test_pretrained_with_another_optimizer():
    """``pretrained=<optimizer>``: the grown part is the update scale under the optimizer it was trained with."""
    from tensor_engine import MUON
    for how, opt in ((True, MUON), (ADAM, ADAM)):
        g = lora(frozen=())
        g.freeze("W_in", "W", "W_out", pretrained=how)
        d = derive_for(g, MUON)
        assert d.pretraining["W"][1] == derive_for(lora(frozen=()), opt).params["W"].mu
    assert derive_for(lora(frozen=()), MUON).params["W"].mu != derive_for(lora(frozen=()), ADAM).params["W"].mu


def test_stream_change_is_maximised_before_the_block_that_reads_it():
    """docs/findings.md 2026-10-02: in the unrolled order the earlier blocks' updates come before the init scales of
    the ops reading the stream. With a frozen embedding, upstream-first inside the representative block gave A its
    CLT init n^-1/2 (only the first block's input does not move), capping the stream's change at n^-1/2 (a lazy
    stack; logits n^-1/2 with a pretrained head). Maximising the stream's change first gives every A n^-1, B lr 1:
    the logits change by O(1) and nothing is lazy, fresh or pretrained base alike, the same as pinning A's init."""
    pinned = derive_for(adapter_stack(pretrained=True), ADAM, init={"W_up_A": n(width=-1), "W_down_A": n(width=-1)})
    for pretrained in (None, True):
        d = derive_for(adapter_stack(pretrained=pretrained), ADAM)
        assert d.issues == [] and d.lazy() == {}
        assert d.params["unembed"].sigma == n(width=-1)
        assert (d.params["W_up_A"].sigma, d.params["W_up_B"].mu) == (n(width=-1), Mono())
        assert d.delta["unembed"] == Mono() and d.delta["stream"] == Mono()
        assert {k: (r.sigma, r.mu) for k, r in d.params.items()} == {k: (r.sigma, r.mu) for k, r in pinned.params.items()}


def test_the_pretraining_derivation_takes_only_the_pretrained_inits():
    """An init chosen for a trained parameter (here the adapters' A) is not part of the base's pretraining."""
    plain = derive_for(adapter_stack(pretrained=True), ADAM)
    pinned = derive_for(adapter_stack(pretrained=True), ADAM, init={"W_up_A": n(width="-1/2"), "W_down_A": n(width="-1/2")})
    assert pinned.pretraining == plain.pretraining
    assert pinned.delta["unembed"] == pinned.delta["stream"] == n(width="-1/2")     # the old upstream-first stack


def test_a_stream_nothing_moves_keeps_upstream_first():
    """The maximised stream change must be attained by the stream's own updates: with everything up to and inside the
    blocks frozen the stream never changes, and the block's inits keep their upstream-first (CLT) values."""
    g = adapter_stack(pretrained=None)
    for name in ("W_up_A", "W_down_A"):
        g.params[name].trainable = False
    for name in ("W_up_B", "W_down_B"):
        g.params[name].trainable, g.params[name].zero_init = False, False
    g.params["unembed"].trainable = True
    d = derive_for(g, ADAM)
    assert d.issues == [] and d.delta["stream"] is None
    assert d.params["W_up"].sigma == n(width="-1/2") and d.params["unembed"].mu == n(width=-1)


def test_frontend_declares_pretrained_frozen_parameters():
    t = trace(Frozen, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, pretrained=True)
    params = {name: (p.trainable, p.pretrained, p.zero_init) for name, p in t.graph.params.items()}
    # the frozen zero bias is kept: pretrained, it carries what training added
    assert params == {"fc1.weight": (False, True, False), "fc1.bias": (False, True, False),
                      "fc2.weight": (True, None, False), "fc2.bias": (False, True, True)}
    d = derive_for(t.graph, ADAM)
    assert d.issues == [] and set(d.pretraining) == {"fc1.weight", "fc1.bias", "fc2.bias"}


def test_frontend_init_preserves_pretrained_but_initialises_fresh_frozen_parameters():
    pretrained = trace(Frozen, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, pretrained=True)
    rules = parameterize(derive_for(pretrained.graph, ADAM), ADAM)
    model = Frozen(32)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    generated = generate(pretrained, model, rules, {"width": 32}, base_lr=1e-3,
                         base_eps=1e-8, numeric_scales=derive_for(pretrained.graph, ADAM).numeric_scales,
                             base_betas=(0.9, 0.99))
    assert not ({"fc1.weight", "fc1.bias", "fc2.bias"} & {name for name, _, _ in generated.init})
    pretrained.init_(model, rules, {"width": 32})
    assert torch.equal(model.fc1.weight, before["fc1.weight"])
    assert torch.equal(model.fc1.bias, before["fc1.bias"])
    assert torch.equal(model.fc2.bias, before["fc2.bias"])
    assert not torch.equal(model.fc2.weight, before["fc2.weight"])

    fresh = trace(Frozen, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    fresh_rules = parameterize(derive_for(fresh.graph, ADAM), ADAM)
    fresh_model = Frozen(32)
    old = fresh_model.fc1.weight.detach().clone()
    fresh.init_(fresh_model, fresh_rules, {"width": 32})
    assert not torch.equal(fresh_model.fc1.weight, old)


def detached_branch(kind: str, frozen=(), pretrained=None) -> Graph:
    """A residual branch W_a -> relu -> W_b behind a stop_gradient (after a norm for "norm*", into a normalised
    residual for "norm_step"), or ("chain") a stop_gradient on a chain's only path to the loss."""
    g = Graph()
    d, f = g.dim("d_model", width=1), g.dim("d_ff", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    if kind == "chain":
        h = g.act(g.linear(g.linear(x, d, "W_e"), f, "W_a"), "relu", name="act")
        g.loss(g.linear(g.stop_gradient(g.linear(h, d, "W_b"), "sg"), g.dim("out"), "W_out"))
    else:
        h = g.stream(g.norm(g.linear(x, d, "W_e"), "en", gain=False), "stream", depth=Mono.of(depth=1))
        b = g.linear(g.act(g.linear(h, f, "W_a"), "relu", name="act"), d, "W_b")
        if kind != "plain":
            b = g.norm(b, "bn", gain=False, eps=1e-6)
        b = g.stop_gradient(b, "sg")
        r = g.residual(h, b, "res", normalized="step") if kind == "norm_step" else g.residual(h, b, "res")
        g.loss(g.linear(r, g.dim("out"), "W_out"))
    g.freeze(*frozen, pretrained=pretrained)
    return g


@pytest.mark.parametrize("kind", ["norm_step", "norm", "plain", "chain"])
def test_parameters_no_gradient_reaches_are_derived_frozen(kind):
    """A parameter every path of whose gradient a stop_gradient cuts is never updated: its derivation is the graph's
    with it frozen (no fictitious update bounds the rest), it is reported, and its rule is an init only."""
    cut = ("W_e", "W_a", "W_b") if kind == "chain" else ("W_a", "W_b")
    graph = detached_branch(kind)
    derived, frozen = derive_for(graph, ADAM), derive_for(detached_branch(kind, cut), ADAM)
    assert all(graph.params[name].trainable for name in cut)        # the caller's graph is unchanged
    assert derived.issues == frozen.issues == [
        f"parameter {name} gets no gradient from the loss: derived frozen" for name in cut]
    assert {name: (r.sigma, r.mu, r.grad) for name, r in derived.params.items()} == {
        name: (r.sigma, r.mu, r.grad) for name, r in frozen.params.items()}
    assert (derived.factors, derived.forward, derived.delta) == (frozen.factors, frozen.forward, frozen.delta)
    rules = parameterize(derived, ADAM)
    assert rules == parameterize(frozen, ADAM)
    assert {name: (rules[name].init_std, rules[name].lr) for name in cut} == {
        name: (derived.scales[name].sigma, None) for name in cut}
    if kind == "plain":     # an update of the cut branch would bound the residual factor at L^-1
        assert derived.factors == {"res": Mono.of(depth="-1/2")}
    assert lint(graph, derivation=derived) == lint(graph)


def hourglass_with_cut(frozen: bool = False) -> Graph:
    """`hourglass` (coupled crossed-fan inits) plus a linear W_cut nothing reads."""
    g = hourglass()
    g.linear(g.tensors["x"], g.dims["a"], "W_cut")
    if frozen:
        g.freeze("W_cut")
    return g


def test_a_gradientless_parameter_beside_coupled_rules():
    """The coupled rules' evaluation at the returned rules keeps a gradientless parameter's init; the rest are
    hourglass's own."""
    derived = derive_for(hourglass_with_cut(), ADAM)
    assert derived.coupled and (derived.params["W_cut"].mu, derived.params["W_cut"].grad) == (None, None)
    assert derived.issues == ["parameter W_cut gets no gradient from the loss: derived frozen"]
    rules = parameterize(derived, ADAM)
    assert rules == parameterize(derive_for(hourglass_with_cut(frozen=True), ADAM), ADAM)
    assert {k: r for k, r in rules.items() if k != "W_cut"} == parameterize(derive_for(hourglass(), ADAM), ADAM)
    assert (rules["W_cut"].init_std, rules["W_cut"].lr) == (derived.scales["W_cut"].sigma, None)


def test_uniqueness_evaluates_a_gradientless_parameters_init():
    """`uniqueness.effects_at` on a gradientless parameter's init variable: its output alone moves (not a refused
    evaluation)."""
    derived = derive_for(hourglass_with_cut(), ADAM)
    calls = sc.capture(lambda: solve.derive(derived.graph, derived.assumptions, *derived.derived_with))
    cut = Var("sigma", "W_cut")
    assert calls and [uniqueness.effects_at(derived, c, {cut: c.solution[cut] + 1}) for c in calls] == [
        {"forward[W_cut]": 1}] * len(calls)


def test_a_gradientless_parameter_is_initialised_and_not_optimised_on_the_callers_graph():
    graph = detached_branch("plain")
    derived = derive_for(graph, ADAM)
    model = GraphModel(graph, derived, parameterize(derived, ADAM),
                       Shape({"in": 4, "d_model": 4, "d_ff": 8, "out": 3}, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    assert set(model.params) == {"W_e__0", "W_a__0", "W_a__1", "W_b__0", "W_b__1", "W_out__0"}
    groups = param_groups(model.params, model.rules, {"width": 1.0, "depth": 1.0}, 1e-3, 1e-8,
                          engine_name=lambda k: k.rsplit("__", 1)[0], base_betas=(0.9, 0.99))
    assert [g["name"] for g in groups] == ["W_e__0", "W_out__0"]


def test_a_parameter_whose_gradient_reaches_one_use_is_trained():
    g = Graph()
    d = g.dim("d_model", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_e")
    cut = g.stop_gradient(g.linear(h, d, "W_s"), "sg")
    live = g.linear(g.add(h, cut, "sum"), d, "W_s2", shared="W_s")
    g.loss(g.linear(live, g.dim("out"), "W_out"))
    derived = derive_for(g, ADAM)
    assert derived.issues == [] and derived.params["W_s"].mu is not None


def test_a_gradientless_zero_init_parameter_is_identically_zero():
    graph = detached_branch("plain")
    graph.params["W_b"].zero_init = True
    with pytest.raises(DerivationError, match=r"frozen parameters \['W_b'\] are zero-initialised"):
        derive_for(graph, ADAM)


def test_a_pretrained_gradientless_parameter_was_never_trained():
    with pytest.raises(DerivationError, match="pretrained W_a receives no gradient from the loss, so it was never"):
        derive_for(detached_branch("plain", ("W_a", "W_b"), pretrained=True), ADAM)

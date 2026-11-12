"""Parameter geometry (`param_geometry`) and geometry-keyed optimizer assignments (`calculus.Assignment`)."""
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, MUON, Graph, Mono, Sphere, derive_for, parameterize
from tensor_engine.calculus import Assignment, Manifold
from tensor_engine.geometry import HYPERP, NGPT, SYNTHESIS
from tensor_engine.param_geometry import ParamGeometry, both_fans_grow, is_matrix, param_geometry

from tensor_engine.model_zoo import models as M

n = Mono.of(width=1)
ONE = Mono()


def _lora() -> Graph:
    """Embedding, a frozen base d -> d with a rank-r adapter (A: d -> r, B: r -> d, zero init), head."""
    g = Graph()
    vocab, d, r = g.dim("vocab"), g.dim("d", width=1), g.dim("r")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    base = g.linear(h, d, "W")
    adapter = g.linear(g.linear(h, r, "A"), d, "B", zero_init=True)
    g.loss(g.linear(g.norm(g.add(base, adapter, "sum"), "ln"), vocab, "head"))
    g.freeze("embed", "W")
    return g


def _router() -> Graph:
    """A d -> experts gate (fixed number of experts) whose output is mixed back into the stream."""
    g = Graph()
    vocab, d, experts = g.dim("vocab"), g.dim("d", width=1), g.dim("experts")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    gate = g.act(g.linear(h, experts, "router"), "sigmoid", "gate")
    mixed = g.add(h, g.linear(gate, d, "combine"), "mixed")
    g.loss(g.linear(g.norm(mixed, "ln"), vocab, "head"))
    return g


def test_reference_geometry():
    geo = param_geometry(M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False))
    assert str(geo["embed"]) == "ℓ1[1]→RMS[n]" and geo["pos_embed"].input_norm == "ℓ1"
    assert str(geo["W_q"]) == "RMS[n]→RMS[n]" and str(geo["unembed"]) == "RMS[n]→RMS[1]"
    assert geo["b_q"].vector and not geo["b_q"].fan_in_grows


def test_tied_embedding_has_its_stored_geometry():
    """The tied (d, vocab) matrix: its stored fans (vocab -> d) and the lookup its stored-orientation use does."""
    geo = param_geometry(M.deep_transformer(tied=True))["embed"]
    assert (geo.fan_in, geo.fan_out, geo.input_norm) == (ONE, n, "ℓ1")


@pytest.mark.parametrize("detach_lookup", [False, True], ids=["detached-readout", "detached-lookup"])
def test_detached_applications_do_not_enlarge_gradient_support(detach_lookup):
    graph = M.lookup_mlp(vocab_grows=True, tied=True)
    lookup, readout = graph.ops[0], graph.loss_inputs[0].producer
    norm = param_geometry(graph)["embed"].norm
    detached, active = (lookup, readout) if detach_lookup else (readout, lookup)
    detached.attrs["parameter_detached"] = True
    graph.base_uses[active.output.name], graph.base_uses[detached.output.name] = 1, 4096
    geometry = param_geometry(graph)["embed"]
    assert geometry.norm == norm                  # both forward applications still constrain its norm
    assert geometry.base_uses == 1
    assert geometry.uses == active.attrs["uses"]
    assert geometry.gradient_support == ("full" if detach_lookup else "columns")
    assert geometry.lookup_only is not detach_lookup
    assert geometry.read_fan_in == (geometry.fan_in if detach_lookup else ONE)


def _concat_with_zero(head) -> Graph:
    """[tanh(W_a x) (16 entries), zero (n entries)] into ``head``'s parameter, then a readout: the zero part's
    coordinates of that parameter get no gradient (a structural zero)."""
    g = Graph()
    n = g.dim("n", width=1, base_size=64)
    x = g.input("x", n, encoding="dense")
    cat = g.concat([g.act(g.linear(x, g.dim("k", base_size=16), "W_a"), "tanh", "a"), g.zero(x, "z")],
                   (g.dim("cat", width=1, base_size=80),), "cat")
    g.loss(g.linear(head(g, cat), g.dim("out", base_size=8), "W_out"))
    return g


HEADS = {"gain": (lambda g, h: g.gain(h, "G", dims=h.dims), "G"), "norm": (lambda g, h: g.norm(h, "ln"), "ln"),
         "linear": (lambda g, h: g.linear(h, g.dim("m", width=1, base_size=32), "W"), "W")}


@pytest.mark.parametrize("head", ["gain", "norm",
                                  pytest.param("linear", marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
                                      "Linear declares full support without reading structural zeros of its input "
                                      "(docs/todo.md, gradient support)")))])
def test_structural_zeros_leave_no_full_gradient_support(head):
    """Behind a concat with a zero part, the executed backward reaches the parameter's cat coordinates only through the
    16 tanh entries: its support is not full, and no whole-tensor dense law may be read."""
    from tensor_engine.liveness import executed

    build, name = HEADS[head]
    graph = _concat_with_zero(build)
    model, inputs = executed(graph, {dim: d.base_size for dim, d in graph.dims.items()})
    (out,) = model(None, inputs=inputs)[0]
    out.square().sum().backward()
    gradient = model.params[f"{name}__0"].grad
    reached = (gradient != 0).reshape(-1, 80).any(0) if gradient.dim() > 1 else gradient != 0    # per cat coordinate
    assert reached.tolist() == [True] * 16 + [False] * 64
    assert param_geometry(graph)[name].gradient_support is None


def test_adapters_and_routers_by_their_fans():
    """LoRA's A (d -> r) has a fixed fan-out, B (r -> d) a fixed fan-in; a router (d -> experts) a fixed fan-out:
    their geometry is that of a head / a stem, and an assignment treats them so."""
    geo = param_geometry(_lora())
    assert str(geo["A"]) == "RMS[n]→RMS[1]" and str(geo["B"]) == "RMS[1]→RMS[n]"
    assert str(param_geometry(_router())["router"]) == "RMS[n]→RMS[1]"
    a, b = _lora().params["A"], _lora().params["B"]
    assert HYPERP.transform_for(a, geo["A"]) == ADAM.transform and HYPERP.manifold_for(a, geo["A"]) == Manifold()
    assert HYPERP.manifold_for(b, geo["B"]) is None                         # fixed fan-in (and zero init)


def test_dense_growing_input_and_image_stems():
    """HDiT's time_in reads a width-growing dense input: both fans grow (MuonH under HyperP). ViT's patch and
    ResNet's stem projections have a fixed fan-in (3 p^2, 3 k^2): off HyperP's sphere, like a one-hot embedding."""
    from experiments.models import ResNet, ViT
    from tensor_engine.frontend import trace
    geo = param_geometry(M.hdit_graph())
    assert both_fans_grow(None, geo["time_in"]) and geo["time_in"].input_norm == "RMS"
    cifar = lambda m: (torch.randn(2, 3, 32, 32),)        # noqa: E731
    torch.manual_seed(0)
    vit = trace(lambda w: ViT(w, n_layer=1), cifar, (64, 128), {"x": "BCHW"},
                stacks={"blocks": "depth"}).graph
    resnet = trace(lambda w: ResNet(w, n_layer=1), cifar, (16, 32), {"x": "BCHW"},
                   stacks={"blocks": "depth"}).graph
    for graph, stem in ((vit, "patch_embed.weight"), (resnet, "stem.weight")):
        g = param_geometry(graph)[stem]
        assert str(g) == "RMS[1]\u2192RMS[n]"
        assert HYPERP.manifold_for(graph.params[stem], g) is None
        assert HYPERP.transform_for(graph.params[stem], g) == ADAM.transform



def test_assignment_without_a_matching_rule_raises():
    graph = M.mlp(2)
    geo = param_geometry(graph)
    partial = Assignment([(both_fans_grow, MUON, Manifold())], "partial")
    with pytest.raises(ValueError, match="no rule"):
        partial.transform_for(graph.params["W_in"], geo["W_in"])
    assert is_matrix(None, ParamGeometry(n, n)) and not is_matrix(None, ParamGeometry(ONE, n, vector=True))


def test_assignment_predicate_receives_parameter_and_geometry():
    graph = M.mlp(2)
    param = graph.params["W_h1"]
    geometry = param_geometry(graph)[param.name]
    received = []

    def applies(candidate, candidate_geometry):
        received.append((candidate, candidate_geometry))
        return True

    assignment = Assignment([(applies, MUON, None)], "custom")
    assert assignment.transform_for(param, geometry) == MUON.transform
    assert received == [(param, geometry)]


@pytest.mark.parametrize("pretrained", [HYPERP, Sphere(MUON, edge=ADAM, exclude_input=True)], ids=["preset", "sphere"])
def test_a_base_pretrained_under_an_assignment(pretrained):
    """`Graph.freeze(pretrained=<assignment>)`: the pretraining copy is derived under the assignment, by geometry
    (the preset and its `Sphere(...)` agree), and fine-tuning with Adam derives."""
    g = _lora()
    g.freeze("embed", "W", pretrained=pretrained)
    d = derive_for(g, ADAM)
    assert set(d.pretraining) == {"embed", "W"}
    reference = _lora()
    reference.freeze("embed", "W", pretrained=HYPERP)
    assert derive_for(reference, ADAM).pretraining == d.pretraining
    assert parameterize(d, ADAM)["A"].lr is not None


GRAPHS = {
    "mlp": lambda: M.mlp(2),
    "transformer": lambda: M.transformer(),
    "deep": lambda: M.deep_transformer(),
    "deep_tied_pos": lambda: M.deep_transformer(modern=True, tied=True, positions=Mono.of(positions=1)),
    "deep_normalized": lambda: M.deep_transformer(stream="normalized", logit_scale=True),
    "deep_biases_posembed": lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False),
    "attn_norm_unit": lambda: M.attention_block("norm", unit=True),
    "lora": _lora,
    "router": _router,
}
PRESETS = {"ngpt": (NGPT, Sphere(ADAM, per="row", step="raw"))}


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("graph", GRAPHS)
def test_preset_assignments_equal_the_sphere_constructor(preset, graph):
    """The preset data and `Sphere(...)` give every parameter the same update, structure and rules."""
    assignment, sphere = PRESETS[preset]
    g = GRAPHS[graph]()
    geo = param_geometry(g)
    for name, p in g.params.items():
        for method in ("transform_for", "manifold_for", "structure_for", "rank_for", "noise_powers"):
            assert getattr(assignment, method)(p, geo[name]) == getattr(sphere, method)(p, geo[name]), (name, method)
    d, by_preset = (derive_for(g, o, init_independent_of=("depth",)) for o in (sphere, assignment))
    assert by_preset.unstepped == d.unstepped
    # each derivation steps its own copy of a graph it prunes (`Param` compares by identity): compare by name
    assert ({n: replace(r, param=n) for n, r in by_preset.params.items()}
            == {n: replace(r, param=n) for n, r in d.params.items()})
    assert parameterize(d, assignment) == parameterize(d, sphere)

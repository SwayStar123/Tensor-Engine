"""Structural roles (`roles.structural_roles`) and role-keyed optimizer assignments (`calculus.Assignment`)."""
import pytest

from tensor_engine import ADAM, MUON, Graph, Mono, Sphere, derive_for, parameterize
from tensor_engine.calculus import Assignment, Manifold
from tensor_engine.geometry import HYPERP, NGPT, SYNTHESIS
from tensor_engine.roles import Role, structural_roles

from . import models as M

INPUT, HIDDEN, READOUT, VECTOR = Role.INPUT, Role.HIDDEN, Role.READOUT, Role.VECTOR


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


def test_reference_graphs():
    assert structural_roles(M.mlp(2)) == {"W_in": INPUT, "b_in": VECTOR, "W_h1": HIDDEN, "b_h1": VECTOR,
                                          "W_out": READOUT, "b_out": VECTOR}
    roles = structural_roles(M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False))
    assert roles["embed"] == roles["pos_embed"] == INPUT and roles["unembed"] == READOUT
    assert all(roles[w] == HIDDEN for w in ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down"))


def test_tied_embedding_is_input():
    """The tied matrix reads the data in its embedding use and writes the logits in its head use: INPUT first
    (today's treatment: HyperP keeps it off the sphere)."""
    roles = structural_roles(M.deep_transformer(tied=True))
    assert roles["embed"] == INPUT and "unembed" not in roles


def test_lora_adapters_are_hidden_and_frozen_parameters_count():
    """A (width -> rank) and B (rank -> width) have a fixed side, but both sit between hidden activations: HIDDEN
    (the fan proxy called them edges). The frozen base still makes its consumers' inputs non-data."""
    roles = structural_roles(_lora())
    assert roles == {"embed": INPUT, "W": HIDDEN, "A": HIDDEN, "B": HIDDEN, "ln": VECTOR, "head": READOUT}


def test_router_is_hidden():
    roles = structural_roles(_router())
    assert roles["router"] == HIDDEN and roles["combine"] == HIDDEN and roles["head"] == READOUT


def test_dense_input_of_growing_width_is_input():
    """HDiT's time_in reads a width-growing dense input: both fans grow, but it reads the data alone."""
    roles = structural_roles(M.hdit_graph())
    assert roles["time_in"] == INPUT and roles["patch_in"] == INPUT and roles["patch_out"] == READOUT


def test_hyperp_uses_the_roles():
    """LoRA under HyperP: the adapters run the hidden optimizer (Muon); B (zero init) stays off the sphere."""
    graph = _lora()
    roles = structural_roles(graph)
    a, b = graph.params["A"], graph.params["B"]
    assert HYPERP.transform_for(a, roles["A"]) == MUON.transform and HYPERP.manifold_for(a, roles["A"]) == Manifold()
    assert HYPERP.transform_for(b, roles["B"]) == MUON.transform and HYPERP.manifold_for(b, roles["B"]) is None


@pytest.mark.parametrize("pretrained", [HYPERP, Sphere(MUON, edge=ADAM, exclude_input=True)], ids=["preset", "sphere"])
def test_a_base_pretrained_under_an_assignment(pretrained):
    """`Graph.freeze(pretrained=<assignment>)`: the pretraining copy is derived under the assignment, by role (the
    preset and its `Sphere(...)` agree), and fine-tuning with Adam derives."""
    g = _lora()
    g.freeze("embed", "W", pretrained=pretrained)
    d = derive_for(g, ADAM)
    assert set(d.pretraining) == {"embed", "W"}
    reference = _lora()
    reference.freeze("embed", "W", pretrained=HYPERP)
    assert derive_for(reference, ADAM).pretraining == d.pretraining
    assert parameterize(d, ADAM)["A"].lr is not None


def test_assignment_needs_every_role():
    with pytest.raises(ValueError, match="no update for roles"):
        Assignment({HIDDEN: (MUON, Manifold())}, "partial")


GRAPHS = {
    "mlp": lambda: M.mlp(2),
    "transformer": lambda: M.transformer(),
    "deep": lambda: M.deep_transformer(),
    "deep_tied_pos": lambda: M.deep_transformer(modern=True, tied=True, positions=Mono.of(positions=1)),
    "deep_normalized": lambda: M.deep_transformer(stream="normalized", logit_scale=True),
    "deep_biases_posembed": lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False),
    "attn_norm_unit": lambda: M.attention_block("norm", unit=True),
}
PRESETS = {"hyperp": (HYPERP, Sphere(MUON, edge=ADAM, exclude_input=True)),
           "ngpt": (NGPT, Sphere(ADAM, per="row", step="raw")),
           "synthesis": (SYNTHESIS, Sphere(MUON, edge=ADAM))}


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("graph", GRAPHS)
def test_preset_assignments_equal_the_sphere_constructor(preset, graph):
    """The preset data and `Sphere(...)` give every parameter the same update, structure and rules."""
    assignment, sphere = PRESETS[preset]
    g = GRAPHS[graph]()
    roles = structural_roles(g)
    for name, p in g.params.items():
        role = roles[name]
        for method in ("transform_for", "manifold_for", "structure_for", "rank_for", "noise_powers"):
            assert getattr(assignment, method)(p, role) == getattr(sphere, method)(p, role), (name, method)
    d = derive_for(g, sphere, init_independent_of=("depth",))
    assert derive_for(g, assignment, init_independent_of=("depth",)).params == d.params
    assert parameterize(d, assignment) == parameterize(d, sphere)

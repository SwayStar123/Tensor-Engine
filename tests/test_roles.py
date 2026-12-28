"""Structural parameter roles and gates (`tensor_engine.roles.parameter_roles`) on small models: derived from graph
structure, never from names."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as torch_f

from tensor_engine import ADAM, Exposure, Graph, Mono, derive_for
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.torch_models import GPT, Llama
from tensor_engine.parameterization import parameterize
from tensor_engine.roles import parameter_roles

STREAM = "stream:ancestors:-;outputs:1:write:"




class _RoleReplica(nn.Module):
    """A small pre-norm Llama-style SwiGLU path whose labels can all be changed."""

    def __init__(self, width, labels=("tokens", "norm", "gate", "up", "down", "head"), gated=True):
        super().__init__()
        self.labels, self.gated = labels, gated
        self.parts = nn.ModuleDict(dict(zip(labels, (
            nn.Embedding(32, width), nn.RMSNorm(width), nn.Linear(width, width, bias=False),
            nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False),
            nn.Linear(width, 32, bias=False)))))

    def forward(self, idx):
        tokens, norm, gate, up, down, head = (self.parts[label] for label in self.labels)
        x = tokens(idx)
        h = norm(x)
        branch = torch_f.silu(gate(h)) * up(h) if self.gated else torch_f.silu(gate(h)) + up(h)
        return head(x + down(branch))


def _role_replica(labels=("tokens", "norm", "gate", "up", "down", "head"), gated=True):
    traced_model = trace(lambda width: _RoleReplica(width, labels, gated),
                         lambda model: (torch.randint(0, 32, (2, 4)),), None, {"idx": "BT"},
                         axes={"width": (16, 32)})
    return traced_model, parameter_roles(traced_model.graph)


def test_dense_llama_rules_have_unit_data_exposure():
    traced_llama = trace(lambda width: Llama(width, n_layer=1), lambda model: (torch.randint(0, 64, (2, 32)),), (32, 64),
                         {"idx": "BT"})
    rendered = parameterize(derive_for(traced_llama.graph, ADAM), ADAM)
    for name, rule in rendered.items():
        assert rule.exposure == Exposure(), name


def test_gpt_token_and_position_embeddings_and_attention_output_have_different_roles():
    gpt = trace(lambda width: GPT(width, n_layer=1, block_size=8),
                lambda model: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"}, axes={"width": (32, 64)})
    roles = parameter_roles(gpt.graph)
    assert roles["wte.weight"].role_key[6:] == ("input:one_hot", "starts:ancestors:-;outputs:1")
    assert roles["wpe.weight"].role_key[6:] == ("input:position_index", "starts:ancestors:-;outputs:1")
    assert roles["h.0.c_proj.weight"].role_key[6:] == (f"{STREAM}attend[0]:",)
    assert roles["h.0.c_out.weight"].role_key[6:] == (f"{STREAM}act[0]=gelu:",)
    assert roles["h.0.c_proj.weight"].role_key[:6] == roles["h.0.c_out.weight"].role_key[:6]


def test_structural_roles_ignore_module_names_axis_spelling_and_output_order_and_gate_mutation_changes_the_marker():
    original_trace, original = _role_replica()
    renamed_trace, renamed = _role_replica(("a", "b", "c", "d", "e", "f"))
    original_names = tuple(original_trace.graph.params)
    renamed_names = tuple(renamed_trace.graph.params)
    assert all(left != right for left, right in zip(original_names, renamed_names))
    rename = dict(zip(original_names, renamed_names))
    for left, right in zip(original_names, renamed_names):
        assert original[left].role_key == renamed[right].role_key
        assert tuple(rename[name] for name in original[left].gates) == renamed[right].gates

    _, additive = _role_replica(gated=False)
    up = "parts.up.weight"
    assert original[up].gates == ("parts.gate.weight",)
    assert additive[up].gates == ()
    assert original["parts.down.weight"].role_key != additive["parts.down.weight"].role_key

    spelled = trace(lambda size: _RoleReplica(size), lambda model: (torch.randint(0, 32, (2, 4)),), None,
                    {"idx": "BT"}, axes={"size": (16, 32)})
    for name, role in parameter_roles(spelled.graph).items():
        assert role.role_key == original[name].role_key


def _stream_role_graph(*, prefix=False, last_act="relu"):
    graph = Graph()
    width = graph.dim("hidden", width=1)
    if prefix:
        unrelated = graph.input("unrelated_input", width, encoding="dense")
        unrelated = graph.stream(unrelated, "unrelated_stream", Mono.of(depth=1))
        unrelated_branch = graph.linear(unrelated, width, "unrelated_parameter")
        graph.residual(unrelated, unrelated_branch, "unrelated_write")
    x = graph.input("input", width, encoding="dense")
    stream = graph.stream(x, "stream", Mono.of(depth=1))
    branch = graph.linear(stream, width, "target")
    for index, fn in enumerate(("relu", "silu", "relu", last_act)):
        branch = graph.act(branch, fn, name=f"act_{index}")
    output = graph.residual(stream, branch, "write")
    graph.return_inputs = [output]
    return graph


def test_structural_role_paths_have_no_depth_cutoff_and_unrelated_writes_do_not_renumber():
    baseline = parameter_roles(_stream_role_graph())["target"].role_key
    assert baseline == parameter_roles(_stream_role_graph(prefix=True))["target"].role_key
    changed_fourth_step = parameter_roles(_stream_role_graph(last_act="silu"))["target"].role_key
    assert changed_fourth_step != baseline
    assert any(path.endswith("act[0]=relu/act[0]=silu/act[0]=relu/act[0]=relu")
               for path in baseline[6:])


def test_structural_role_cycle_is_an_explicit_error():
    graph = Graph()
    width = graph.dim("hidden", width=1)
    x = graph.input("input", width, encoding="dense")
    value = graph.linear(x, width, "target")
    product = graph.mul(value, value, "product")
    activated = graph.act(product, "relu", "activated")
    product.producer.inputs = (value, activated)
    graph.return_inputs = []
    with pytest.raises(ValueError, match="structural role cycle.*product"):
        parameter_roles(graph)


class _LayerScale(nn.Module):
    """``x + g * b(silu(a(norm(x))))`` with a per-feature trainable (or frozen) scale g."""

    def __init__(self, width, scaled=True, trainable=True):
        super().__init__()
        self.tokens, self.norm = nn.Embedding(32, width), nn.RMSNorm(width)
        self.a, self.b = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 32, bias=False)
        self.scaled = scaled
        self.g = nn.Parameter(torch.ones(width), requires_grad=trainable)

    def forward(self, idx):
        x = self.tokens(idx)
        branch = self.b(torch_f.silu(self.a(self.norm(x))))
        return self.head(x + (branch * self.g if self.scaled else branch))


def _layer_scale_roles(**kwargs):
    model = trace(lambda width: _LayerScale(width, **kwargs), lambda m: (torch.randint(0, 32, (2, 4)),), None,
                  {"idx": "BT"}, axes={"width": (16, 32)})
    return parameter_roles(model.graph)


def test_a_trainable_scale_on_the_branch_is_a_gate_of_the_groups_behind_it():
    scaled = _layer_scale_roles()
    assert scaled["b.weight"].gates == ("g",)
    assert scaled["a.weight"].gates == ("g",)
    assert scaled["g"].gates == ()
    assert _layer_scale_roles(scaled=False)["b.weight"].gates == ()
    assert _layer_scale_roles(trainable=False)["b.weight"].gates == ()


def test_stream_axes_are_told_from_other_axes_but_other_axes_are_not_told_apart():
    def roles(other):
        graph = Graph()
        width = graph.dim("hidden", width=1)
        slots = graph.dim("slots", **{other: 1})
        stream = graph.stream(graph.input("x", width, encoding="dense"), "stream", Mono.of(depth=1))
        extra = graph.linear(graph.input("y", slots, encoding="dense"), width, "from_slots")
        write = graph.residual(stream, graph.add(graph.linear(stream, width, "from_width"), extra, "sum"), "write")
        graph.return_inputs = [write]
        return parameter_roles(graph)

    heads, experts = roles("heads"), roles("experts")
    assert heads["from_width"].role_key[2] == "fan_in:s^1"
    assert heads["from_slots"].role_key[2] == "fan_in:o^1"
    assert heads["from_slots"].role_key == experts["from_slots"].role_key


class _InnerNorm(nn.Module):
    """``x + b(norm(a(x)))``, a q_norm-style norm between two projections, with or without its learned weight."""

    def __init__(self, width, affine=True, trainable=True):
        super().__init__()
        self.tokens, self.norm = nn.Embedding(32, width), nn.RMSNorm(width, elementwise_affine=affine)
        self.a, self.b = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 32, bias=False)
        if affine:
            self.norm.weight.requires_grad = trainable

    def forward(self, idx):
        x = self.tokens(idx)
        return self.head(x + self.b(self.norm(self.a(x))))


def _inner_norm_roles(**kwargs):
    model = trace(lambda width: _InnerNorm(width, **kwargs), lambda m: (torch.randint(0, 32, (2, 4)),), None,
                  {"idx": "BT"}, axes={"width": (16, 32)})
    return parameter_roles(model.graph)


def test_a_norms_learned_weight_is_a_gate_like_a_gain_and_a_bare_or_frozen_norm_is_not():
    assert _inner_norm_roles()["a.weight"].gates == ("norm.weight",)
    assert _inner_norm_roles()["norm.weight"].gates == ()
    assert _inner_norm_roles(affine=False)["a.weight"].gates == ()
    assert _inner_norm_roles(trainable=False)["a.weight"].gates == ()


def test_a_normalised_residuals_step_is_a_gate_and_an_unnormalised_residual_has_none():
    from tests.test_primitives import _stream_graph
    assert parameter_roles(_stream_graph(normalized=True))["W_block"].gates == ("step",)
    assert parameter_roles(_stream_graph(normalized=False))["W_block"].gates == ()



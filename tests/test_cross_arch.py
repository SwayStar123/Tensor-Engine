"""`roles.shares`, `roles.factor_chains` and `cross_arch.architecture_part`: shares and chains on graphs whose answer is
known by construction, role matching between small models, and the exported kappa / exposure against the engine's own
first-step constants and rules."""
from fractions import Fraction

import math

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, architecture_part, derive_for, parameterize
from tensor_engine.calculus import Chain, Sphere
from tensor_engine.cross_arch import NO_FIRST_STEP, _kappa_ratio, _rescale_map
from tensor_engine.assumptions import FACTORISED_RATE_SPLIT, KAPPA_AT_INIT
from tensor_engine.graph import POSITION_INDEX
from tensor_engine.param_geometry import param_geometry
from tensor_engine.parameterization import Status
from tensor_engine.model_zoo.models import (gated_residual, gpt, lookup_mlp, multi_stream, prenorm_attention_block,
                                            prenorm_mlp_stack, topk_moe, tied_roundtrip, two_heads)
from tensor_engine.roles import chain_side, factor_chains, parameter_roles, role_writes, shares, stream_sides
from tensor_engine.rules_data import export_rules, load_rules
from tensor_engine.sde import Exposure, Undetermined
from tensor_engine.step_constants import FirstStepRefused, StepConstants, step_constants
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import Primitive
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import _mean_loss, _ratios_of, backward_pass

GPT_BASE = {"vocab": 64, "ctx": 16, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64, "rank": 16}


def _model(graph, base, depth=None):
    derivation = derive_for(graph, ADAM)
    return GraphModel(graph, derivation, parameterize(derivation, ADAM),
                      Shape(base, _ratios_of({"width": 1.0}), depth or {}))


def _part(source, target, base, batch=2, seq_len=8, depth=None):
    return architecture_part(_model(source, base, depth), _model(target, base, depth), ADAM, betas=DEFAULT_BETAS,
                             batch=batch, seq_len=seq_len)


def _readout(added: bool = False, second: bool = False, factor: float | None = None) -> Graph:
    """x -> W (-> + b if ``added``) -> loss; ``second``: a second readout W2 concatenated beside; ``factor``: a fixed
    multiplier on W's input."""
    g = Graph()
    x, out = g.input("x", g.dim("in")), g.dim("out")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "relu")
    y = g.linear(h if factor is None else g.scale(h, Mono.of(), base_factor=factor), out, "W")
    y = g.bias(y, "b") if added else y
    if second:
        y = g.concat([y, g.linear(x, out, "W2")], (g.dim("both"),), "both")
    g.loss(y)
    return g


def _gpt(n_layers: int = 2, latent: bool = False) -> Graph:
    """`model_zoo.models.gpt` without biases; ``latent``: each query projection factorised through a fixed rank and a
    norm (W_qb(norm(W_qa a)), MLA's query path)."""
    g = Graph()
    vocab, ctx, rank = g.dim("vocab"), g.dim("ctx"), g.dim("rank")
    d, heads, head_dim = g.dim("d_model", width=1), g.dim("heads", width=1), g.dim("head_dim")
    d_ff = g.dim("d_ff", width=1)
    x = g.add(g.linear(g.input("tokens", vocab), d, "wte"),
              g.linear(g.input("positions", ctx, encoding=POSITION_INDEX), d, "wpe"), "embed")
    for i in range(n_layers):
        a = g.norm(x, f"ln1_{i}")
        q = (g.linear(g.norm(g.linear(a, rank, f"W_qa{i}"), f"q_norm{i}"), (heads, head_dim), f"W_qb{i}") if latent
             else g.linear(a, (heads, head_dim), f"W_q{i}"))
        k, v = (g.linear(a, (heads, head_dim), f"W_{c}{i}") for c in "kv")
        scores = g.contract(q, k, over=head_dim, name=f"scores{i}", scale=None, free_axes=("width",))
        o = g.attend(g.softmax(scores, f"probs{i}"), v, f"attn{i}")
        x = g.add(x, g.linear(g.reshape(o, (d,), f"merge{i}"), d, f"W_o{i}"), f"res_attn{i}")
        u = g.act(g.linear(g.norm(x, f"ln2_{i}"), d_ff, f"W_up{i}"), "gelu", name=f"act{i}")
        x = g.add(x, g.linear(u, d, f"W_down{i}"), f"res_mlp{i}")
    g.loss(g.linear(g.norm(x, "ln_f"), vocab, "head"))
    return g


def _dense_twin(stream: bool) -> Graph:
    """A dense, ungated residual ReLU MLP: on a declared stream with `gated_residual`'s dims (``stream``), else a skip
    add with `topk_moe`'s."""
    g = Graph()
    vocab = g.dim("vocab")
    d = g.dim("d" if stream else "d_model", width=1)
    ff = g.dim("d_ff" if stream else "ff", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.stream(h, "stream", depth=Mono.of(depth=1)) if stream else h
    branch = g.linear(g.act(g.linear(g.norm(h, "ln"), ff, "W_up"), "relu", name="act"), d, "W_down")
    h = g.residual(h, branch, "res") if stream else g.add(h, branch, "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    return g


# ----- shares -------------------------------------------------------------------------------------------------------

def test_an_added_group_shares_the_output_mode_it_writes():
    """C1: a bias added to W's output writes W's mode; without it W shares nothing."""
    assert shares(_readout())["W"] == ()
    assert {name: found for name, found in shares(_readout(added=True)).items() if found} == {"W": ("b",), "b": ("W",)}


def test_two_modes_share_only_where_a_group_is_added():
    """C2: two readouts side by side (a concatenation joins, it does not sum) and a bias on one of them."""
    found = shares(_readout(added=True, second=True))
    assert (found["W"], found["b"], found["W2"]) == (("b",), ("W",), ())


def test_a_multiplicative_gate_is_a_gate_not_a_share():
    gated = gated_residual()
    found, roles = shares(gated), parameter_roles(gated)
    assert "W_gate" in roles["W_down"].gates and "W_gate" not in found["W_down"]
    assert found["W_down"] == ("embed",)       # the branch and the embedding write one stream


def test_every_write_into_one_stream_is_one_mode():
    """Two blocks' attention and MLP writes (and the embeddings the skip adds start from) into one residual stream are
    one mode, a declared stream's start and its block's write too; a plain sum of two readouts is its own mode."""
    writers = {"wte", "wpe"} | {f"{p}{i}" for p in ("W_o", "b_o", "W_down", "b_down") for i in (0, 1)}
    found = shares(gpt(2))
    for name in writers:
        assert set(found[name]) == writers - {name}, name
    assert set(found["W_q0"]) == {"b_q0"}          # its own bias' sum, not the stream
    assert shares(prenorm_mlp_stack())["W_b"] == ("W_e",)
    assert shares(two_heads())["W_main"] == ("W_side",)


def test_a_gate_on_the_loss_path_is_a_gate_and_its_bias_a_share():
    """A loss input is an output: W h * sigmoid(G h) + b read by the loss directly, returned or not."""
    for returned in (False, True):
        g = Graph()
        x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
        h = g.act(g.linear(x, n, "W_in"), "relu")
        y = g.bias(g.mul(g.linear(h, out, "W"), g.act(g.linear(h, out, "G"), "sigmoid"), "gated"), "b")
        g.loss(y)
        if returned:
            g.return_inputs.append(y)
        found = shares(g)
        assert (found["W"], found["G"], found["b"]) == (("b",), ("b",), ("G", "W"))
        assert parameter_roles(g)["W"].gates == ("G",)


def test_a_parameter_multiplying_a_stream_write_excludes_what_it_multiplies():
    """A lerp's weight multiplies the write it interpolates towards, a gain the bias and projection it scales; the
    mHC write gate multiplies the branch, which still shares the streams with the embedding."""
    assert shares(prenorm_attention_block())["W_o"] == ("b_o",)
    found = shares(multi_stream(1))
    assert found["W_down0"] == ("embed",)
    assert found["embed"] == ("S_post0", "W_down0", "W_post0")
    assert found["W_post0"] == ("S_post0", "embed")


def test_a_lerp_on_a_later_block_multiplies_every_write_before_it():
    """A stream read by a multiplier is every write accumulated in it: the lerp's weight multiplies the embedding and
    both earlier blocks alike, and shares the stream with the block after it."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d", width=1), g.dim("ff", width=1)

    def block(h, i):
        return g.linear(g.act(g.linear(g.norm(h, f"n{i}"), ff, f"W_up{i}"), "relu"), d, f"W_down{i}")
    h = g.linear(g.input("tok", vocab), d, "embed")
    h = g.add(h, block(h, 0), "r0")
    h = g.lerp(h, g.add(h, block(h, 1), "r1"), "lp", "mix_w", (d,))
    h = g.add(h, block(h, 2), "r2")
    g.loss(g.linear(g.norm(h, "lnf"), vocab, "head"))
    found = shares(g)
    assert found["mix_w"] == ("W_down2",)
    for name in ("embed", "W_down0", "W_down1"):
        assert "mix_w" not in found[name] and "W_down2" in found[name], name


def test_factor_chains_are_maps_composed_through_transparent_ops():
    assert factor_chains(_gpt(2, latent=True)) == [("W_qa0", "W_qb0"), ("W_qa1", "W_qb1")]
    assert factor_chains(_gpt(2)) == []
    assert factor_chains(tied_roundtrip()) == []       # a tied matrix between two maps is no factor
    assert factor_chains(multi_stream(1)) == []        # the embedding also feeds the streams' copies


# ----- role matching ------------------------------------------------------------------------------------------------

def test_identical_models_match_name_blind():
    """Rename every target parameter and tensor (ops are named by their outputs); every group still finds its own (one
    layer: two differ in their first steps, `test_layers_with_different_first_steps_do_not_pair_in_graph_order`)."""
    source, target = _gpt(1), _gpt(1)
    renaming = {name: f"p{index}" for index, name in enumerate(target.params)}
    target.params = {renaming[name]: param for name, param in target.params.items()}
    for name, param in zip(renaming, target.params.values()):
        param.name = renaming[name]
    tensor_names = {name: f"t{index}" for index, name in enumerate(target.tensors)}
    for name, tensor in target.tensors.items():
        tensor.name = tensor_names[name]
    target.tensors = {tensor.name: tensor for tensor in target.tensors.values()}
    target.base_uses = {tensor_names[name]: count for name, count in target.base_uses.items()}
    target.base_depths = {tensor_names[name]: count for name, count in target.base_depths.items()}
    target.position_extents = {(tensor_names[name], axis): extent
                               for (name, axis), extent in target.position_extents.items()}
    assert not set(source.tensors) & set(target.tensors)
    assert not {op.output.name for op in source.ops} & {op.output.name for op in target.ops}
    part = _part(source, target, GPT_BASE)
    assert {(name, renaming[name]) for name in source.params} == {
        (group.matches[0].name, renamed) for renamed, group in part.groups.items()}
    assert {group.agreement for group in part.groups.values()} == {"exact key"}
    assert part.unmatched_sources == {} and part.differences == ()
    assert FACTORISED_RATE_SPLIT not in part.stated


@pytest.mark.parametrize("factorised", ["target", "source"])
def test_a_factorised_query_matches_the_plain_one_with_a_flat_split(factorised):
    plain, latent = _gpt(1), _gpt(1, latent=True)
    part = _part(plain, latent, GPT_BASE) if factorised == "target" else _part(latent, plain, GPT_BASE)
    chain = ("W_qa0", "W_qb0")
    if factorised == "target":
        for member in chain:
            group = part.groups[member]
            assert ([m.name for m in group.matches], group.factors, group.share) == (["W_q0"], chain, 0.5)
        assert part.groups["q_norm0"].unmatched == "no candidate"
    else:
        group = part.groups["W_q0"]
        assert (tuple(m.name for m in group.matches), group.factors, group.share) == (chain, (), 1)
        assert part.unmatched_sources["q_norm0"] == "no candidate"
    assert FACTORISED_RATE_SPLIT in part.stated


def test_a_gated_branch_matches_its_groups_by_embedded_path_and_reports_the_gate():
    part = _part(_dense_twin(stream=True), gated_residual(), {"vocab": 64, "d": 32, "d_ff": 64, "one": 1}, batch=4,
                 seq_len=1, depth={"stream": 2})
    roles = parameter_roles(gated_residual())
    for name in ("W_up", "W_down"):
        group = part.groups[name]
        assert ([m.name for m in group.matches], group.agreement) == ([name], "embedded path")
        assert group.gates == roles[name].gates and "W_gate" in group.gates
    assert part.groups["W_gate"].unmatched == "no candidate"
    assert part.groups["embed"].agreement == "exact key"


def test_routed_experts_match_the_dense_mlp_up_to_their_exposure():
    """The exposure ratio e_h / e_g is the routing's k / N (exact: a rational times a monomial, from the graph's
    routed dims); the member count is a difference, not a criterion."""
    base = {"vocab": 64, "d_model": 32, "ff": 64, "experts": 1, "topk": 1}
    routed_graph = topk_moe(growing_experts=True)
    source, target = _model(_dense_twin(stream=False), base), _model(routed_graph, base)
    experts, top = routed_graph.dims["experts"], routed_graph.dims["topk"]
    routing = Exposure(top.size - experts.size, Fraction(top.base_size, experts.base_size))
    part = architecture_part(source, target, ADAM, betas=DEFAULT_BETAS, batch=4, seq_len=1)
    for routed, dense in (("expert_up", "W_up"), ("expert_down", "W_down")):
        group, (match,) = part.groups[routed], part.groups[routed].matches
        assert match.name == dense and match.exposure == group.exposure == routing != Exposure()
        assert any(d.startswith("group: const (source)") for d in group.differences)
    assert part.groups["gate"].unmatched == "no candidate"


def _attention(order: str = "qkv", qk_act: str | None = None, latent_kv: bool = False) -> Graph:
    """One pre-norm attention block: projections defined in ``order``, ``qk_act`` on the queries and keys,
    ``latent_kv``: keys and values read one fixed-rank latent (W_kb, W_vb after W_kva and a norm)."""
    g = Graph()
    vocab, d, rank = g.dim("vocab"), g.dim("d_model", width=1), g.dim("rank")
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln_attn")
    if latent_kv:
        c = g.norm(g.linear(a, rank, "W_kva"), "kv_norm", gain=False)
        proj = {"q": g.linear(a, (heads, head_dim), "W_q"), "k": g.linear(c, (heads, head_dim), "W_kb"),
                "v": g.linear(c, (heads, head_dim), "W_vb")}
    else:
        proj = {c: g.linear(a, (heads, head_dim), f"W_{c}") for c in order}
    q, k = (g.act(proj[c], qk_act, name=f"{c}a") if qk_act else proj[c] for c in "qk")
    o = g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores", scale=None), "probs"), proj["v"], "attn")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


ATTENTION_BASE = {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "rank": 8}


def test_an_activation_on_the_path_matches_by_embedded_path_not_by_graph_order():
    """Queries and keys behind a tanh, the keys defined first: each still matches its own role."""
    part = _part(_attention(), _attention(order="kqv", qk_act="tanh"), ATTENTION_BASE)
    for name in ("W_q", "W_k"):
        assert ([m.name for m in part.groups[name].matches], part.groups[name].agreement) == ([name], "embedded path")


def test_a_latent_read_by_several_maps_is_no_factorisation():
    """K and V read one latent: W_kva feeds two maps, so it starts no chain, and nothing is split."""
    latent = _attention(latent_kv=True)
    assert factor_chains(latent) == []
    part = _part(_attention(), latent, ATTENTION_BASE)
    assert {name: part.groups[name].unmatched for name in ("W_kva", "W_kb", "W_vb")} == dict.fromkeys(
        ("W_kva", "W_kb", "W_vb"), "no candidate")
    assert {name: part.unmatched_sources[name] for name in ("W_k", "W_v")} == dict.fromkeys(("W_k", "W_v"),
                                                                                           "no candidate")


def _projections(output: bool, tanh_values: bool = False) -> Graph:
    """Embedding, norm and q / k / v read straight off it, attention, an optional output map, a head; no stream."""
    g = Graph()
    vocab, d, heads, head_dim = g.dim("vocab"), g.dim("d_model", width=1), g.dim("heads"), g.dim("head_dim", width=1)
    a = g.norm(g.linear(g.input("tok", vocab), d, "embed"), "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    v = g.act(v, "tanh") if tanh_values else v
    o = g.reshape(g.attend(g.softmax(g.contract(q, k, over=head_dim, name="s", scale=None), "p"), v, "at"), (d,), "m")
    g.loss(g.linear(g.linear(o, d, "W_o") if output else o, vocab, "head"))
    return g


def test_an_embedding_feeding_several_projections_is_no_factor():
    """The embedding reaches q, k and v through a norm: no chain, so no group is matched to it as a factor. The values
    behind a tanh match their own: the dropped output map's empty path would insert the attention both models have,
    which is no embedding (only the tanh is new)."""
    target = _projections(output=False, tanh_values=True)
    assert factor_chains(target) == []
    assert factor_chains(_projections(output=True)) == [("W_o", "head")]
    part = _part(_projections(output=True), target, {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16})
    values = part.groups["W_v"]
    assert ([m.name for m in values.matches], values.factors, values.agreement) == (["W_v"], (), "embedded path")
    assert [m.name for m in part.groups["head"].matches] == ["W_o", "head"]      # the dropped map composes in


def _delta_block(low_rank: bool, gated_mlp: bool) -> Graph:
    """A gated delta-rule mixer (its output gated by a sigmoid, its decay one map W_a, or ``low_rank`` W_fu W_fd through
    a fixed rank) and a ReLU MLP (``gated_mlp``: its hidden layer multiplied by W_gate), both writing one stream."""
    g = Graph()
    vocab, d, rank = g.dim("vocab"), g.dim("d", width=1), g.dim("rank")
    heads, dk, ff = g.dim("heads"), g.dim("dk", width=1), g.dim("ff", width=1)
    h = g.stream(g.linear(g.input("tok", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    a = g.norm(h, "ln_mix")
    q, k = (g.norm(g.linear(a, (heads, dk), f"W_{c}"), f"{c}_norm", gain=False, over=(dk,), kind="l2") for c in "qk")
    raw = g.linear(g.linear(a, rank, "W_fd"), d, "W_fu") if low_rank else g.linear(a, d, "W_a")
    decay = g.act(g.reshape(raw, (heads, dk), "decay_heads"), "bounded_decay", "decay")
    o = g.delta_rule(q, k, g.linear(a, (heads, dk), "W_v"), decay, None, "scan")
    gate = g.act(g.linear(a, (heads, dk), "W_g"), "sigmoid", "out_gate")
    h = g.residual(h, g.linear(g.reshape(g.mul(gate, o, "gated"), (d,), "merge"), d, "W_o"), "res_mix")
    m = g.norm(h, "ln_mlp")
    up = g.act(g.linear(m, ff, "W_up"), "relu", name="act")
    hidden = g.mul(up, g.linear(m, ff, "W_gate"), "glu") if gated_mlp else up
    h = g.residual(h, g.linear(hidden, d, "W_down"), "res_mlp")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    return g


DELTA_BASE = {"vocab": 32, "d": 32, "rank": 8, "heads": 2, "dk": 16, "ff": 64}


def test_writes_into_one_stream_are_told_apart_however_they_are_gated():
    """Both writes of the gated pair end in a product: the mixer's output map and the MLP's share a key but reach
    writes of different structure, and no MLP group is matched to a mixer group (W_gate's one label used to embed in
    the decay map's path) when the MLPs differ; the mixers match group for group, the low-rank decay as W_a's factors."""
    source, target = _delta_block(low_rank=False, gated_mlp=False), _delta_block(low_rank=True, gated_mlp=True)
    roles, reached = role_writes(target)
    assert roles["W_o"].role_key == roles["W_down"].role_key
    assert reached["W_o"].keys() == reached["W_down"].keys() and reached["W_o"] != reached["W_down"]
    part = _part(source, target, DELTA_BASE, depth={"stream": 1})
    for name in ("W_q", "W_k", "W_v", "W_g", "W_o"):
        assert ([m.name for m in part.groups[name].matches], part.groups[name].agreement) == ([name], "exact key")
    for name in ("ln_mlp", "W_up", "W_gate", "W_down"):
        assert (part.groups[name].matches, part.groups[name].unmatched) == ((), "no candidate"), name
    assert set(part.unmatched_sources) == {"ln_mlp", "W_up", "W_down"}


def _gated_blocks(order: list[str], layers: int) -> Graph:
    """Skip-add blocks in ``order``: a gated mixer mx_o((mx_a x) * sigmoid(mx_g x)), a SwiGLU w2(silu(w1 x) * w3 x)
    (both end in a product before one map of one geometry), and "extra", a ReLU MLP in layer 0 only."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d", width=1), g.dim("ff", width=1)
    h = g.linear(g.input("tok", vocab), d, "embed")
    for layer in range(layers):
        for kind in order if layer == 0 else [k for k in order if k != "extra"]:
            x = g.norm(h, f"n_{kind}{layer}")
            if kind == "mixer":
                o = g.mul(g.linear(x, d, f"mx_a{layer}"), g.act(g.linear(x, d, f"mx_g{layer}"), "sigmoid"),
                          f"mxm{layer}")
                write = g.linear(o, d, f"mx_o{layer}")
            elif kind == "glu":
                u = g.mul(g.act(g.linear(x, ff, f"w1_{layer}"), "silu"), g.linear(x, ff, f"w3_{layer}"), f"glm{layer}")
                write = g.linear(u, d, f"w2_{layer}")
            else:
                write = g.linear(g.act(g.linear(x, ff, f"x_up{layer}"), "relu"), d, f"x_down{layer}")
            h = g.add(h, write, f"r_{kind}{layer}")
    g.loss(g.linear(g.norm(h, "lnf"), vocab, "head"))
    return g


@pytest.mark.parametrize("target_order, layers", [(["extra", "mixer", "glu"], 2), (["glu", "mixer"], 1)],
                         ids=["extra-write-in-front", "reordered"])
def test_writes_align_by_structure_not_by_place(target_order, layers):
    """A write added in front, or the blocks reordered: each mixer and SwiGLU group's candidates are its own role's
    groups (by place, the mixer took the preceding SwiGLU's groups at exact key); the added MLP has no counterpart and
    is reported. One layer: matched; two: its candidates are its own role in both layers (the pairing,
    `test_layers_with_different_first_steps_do_not_pair_in_graph_order`)."""
    part = _part(_gated_blocks(["mixer", "glu"], layers), _gated_blocks(target_order, layers),
                 {"vocab": 64, "d": 32, "ff": 32}, seq_len=4)
    for layer in range(layers):
        for stem in ("mx_a", "mx_g", "mx_o", "w1_", "w3_", "w2_"):
            group = part.groups[f"{stem}{layer}"]
            if layers == 1:
                assert ([m.name for m in group.matches], group.agreement) == ([f"{stem}0"], "exact key")
            else:
                pair = [f"{stem}0", f"{stem}1"]
                assert group.unmatched.endswith(f"sources {pair} <-> targets {pair}")
    extra = {name for name in ("n_extra0", "x_up0", "x_down0") if name in part.groups}
    assert all(part.groups[name].unmatched == "no candidate" for name in extra)
    assert ("target write without a structural counterpart: stream:ancestors:-;outputs:1:write{act[0]=relu}"
            in part.differences) == bool(extra)


@pytest.mark.parametrize("target_order", [["mixer", "glu"], ["extra", "mixer", "glu"]], ids=["identical", "extra"])
def test_layers_with_different_first_steps_do_not_pair_in_graph_order(target_order):
    """Two layers interchangeable by structure differ in their first steps (depth moves them), so a graph-order
    pairing would be a choice: ambiguous with the reason, even between identical models. Deep models with
    non-identical layers lose per-layer matching."""
    source = _gated_blocks(["mixer", "glu"], 2)
    part = _part(source, _gated_blocks(target_order, 2), {"vocab": 64, "d": 32, "ff": 32}, seq_len=4)
    for stem in ("mx_a", "mx_g", "mx_o", "w1_", "w3_", "w2_"):
        pair = [f"{stem}0", f"{stem}1"]
        assert part.groups[pair[0]].kappa != part.groups[pair[1]].kappa
        assert part.groups[pair[0]].unmatched == (
            "ambiguous at its exact key (the sources are not shown equivalent in first_step; the targets are not "
            "shown equivalent in first_step): "
            f"sources {pair} <-> targets {pair}")


def _mixer_and_mlp(mixer_gate: str, gated_mlp: bool) -> Graph:
    """A gated mixer mx_o((mx_a x) * ``mixer_gate``(mx_g x)), then a ReLU MLP, or (``gated_mlp``) a GELU MLP multiplied
    by a sigmoid of its own projection W_gate, on one skip-add stream."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d", width=1), g.dim("ff", width=1)
    h = g.linear(g.input("tok", vocab), d, "embed")
    x = g.norm(h, "n_mix")
    h = g.add(h, g.linear(g.mul(g.linear(x, d, "mx_a"), g.act(g.linear(x, d, "mx_g"), mixer_gate), "mxm"), d, "mx_o"),
              "r_mix")
    x = g.norm(h, "n_mlp")
    if gated_mlp:
        u = g.mul(g.act(g.linear(x, ff, "W_up"), "gelu"), g.act(g.linear(x, ff, "W_gate"), "sigmoid"), "glm")
    else:
        u = g.act(g.linear(x, ff, "W_up"), "relu")
    h = g.add(h, g.linear(u, d, "W_down"), "r_mlp")
    g.loss(g.linear(g.norm(h, "lnf"), vocab, "head"))
    return g


def test_writes_left_two_a_side_are_ambiguous_not_aligned_by_a_lone_nesting():
    """Both writes change: the source mixer {sigmoid, mul} nests only in the target's gated MLP {gelu, sigmoid, mul},
    which once aligned the mixer with the MLP. Two writes left on each side are ambiguous: no group of either block
    is matched, and the ambiguity is reported."""
    part = _part(_mixer_and_mlp("sigmoid", gated_mlp=False), _mixer_and_mlp("silu", gated_mlp=True),
                 {"vocab": 64, "d": 32, "ff": 32}, seq_len=4)
    for name in ("n_mix", "mx_a", "mx_g", "mx_o", "n_mlp", "W_up", "W_gate", "W_down"):
        assert (part.groups[name].matches, part.groups[name].unmatched) == ((), "no candidate"), name
    assert [d for d in part.differences if d.startswith("ambiguous by structure")] == [
        "ambiguous by structure: source writes ['stream:ancestors:-;outputs:1:write{act[0]=relu}', "
        "'stream:ancestors:-;outputs:1:write{act[0]=sigmoid,mul[0],mul[1]}'] <-> target writes "
        "['stream:ancestors:-;outputs:1:write{act[0]=gelu,act[0]=sigmoid,mul[0],mul[1]}', "
        "'stream:ancestors:-;outputs:1:write{act[0]=silu,mul[0],mul[1]}']"]


def test_a_low_rank_map_takes_its_side_from_its_own_stream_contact():
    """W_fu touches no stream, so its own side is the dim fallback's "out"; the chain W_fu W_fd reads the stream as
    W_a does, so it is an in-side map like W_a and matches it, split flat over its factors."""
    single, low_rank = _delta_block(low_rank=False, gated_mlp=False), _delta_block(low_rank=True, gated_mlp=False)
    assert (stream_sides(low_rank)["W_fu"], stream_sides(single)["W_a"]) == ("out", "in")
    assert chain_side(low_rank, ("W_fd", "W_fu")) == "in"
    part = _part(single, low_rank, DELTA_BASE, depth={"stream": 1})
    for member in ("W_fd", "W_fu"):
        group = part.groups[member]
        assert ([m.name for m in group.matches], group.factors, group.share, group.agreement) == (
            ["W_a"], ("W_fd", "W_fu"), Fraction(1, 2), "exact key")


def test_a_chain_without_candidates_leaves_its_factors_unmatched():
    part = _part(_readout(), _gpt(1, latent=True), {"in": 8, "out": 8, "hidden": 32, **GPT_BASE}, batch=2,
                 seq_len=8)
    assert {part.groups[name].unmatched for name in ("W_qa0", "W_qb0")} == {"no candidate"}
    assert all(group.share is None for group in part.groups.values() if not group.matches)


def test_an_activation_before_the_loss_is_a_difference():
    def readout(act):
        g = Graph()
        y = g.linear(g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "relu"),
                     g.dim("out"), "W")
        g.loss(g.act(y, act) if act else y)
        return g
    part = _part(readout(None), readout("tanh"), {"in": 8, "hidden": 32, "out": 8}, batch=4, seq_len=1)
    assert part.groups["W"].agreement == "embedded path"
    assert part.groups["W"].differences == ("source only: output:", "target only: output:act[0]=tanh")



def test_a_product_inserted_on_an_embedded_path_is_a_difference():
    """A symmetric product cannot tell value from gate: the readout's role can go to a gate behind P x * sigmoid(G h);
    the match says the target passes a product the source does not."""
    def readout(gated):
        g = Graph()
        x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
        h = g.act(g.linear(x, n, "W_in"), "relu")
        y = g.linear(h, out, "G" if gated else "W")
        g.loss(g.mul(g.linear(x, out, "P"), g.act(y, "sigmoid"), "gated") if gated else y)
        return g
    part = _part(readout(False), readout(True), {"in": 8, "hidden": 32, "out": 8}, batch=4, seq_len=1)
    gate = part.groups["G"]
    assert ([m.name for m in gate.matches], gate.agreement, gate.gates) == (["W"], "embedded path", ("P",))
    assert "target passes a product the other side does not: ['mul[1]']" in gate.differences

# ----- kappa --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["source", "target"])
def test_an_optimizer_mismatch_is_refused_on_either_model(side):
    graph = _readout()
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    other_derivation = derive_for(graph, SGD)
    other_rules = parameterize(other_derivation, SGD)
    shape = Shape({"in": 8, "hidden": 32, "out": 8}, _ratios_of({"width": 1.0}), {})
    adam, sgd = GraphModel(graph, derivation, rules, shape), GraphModel(graph, other_derivation, other_rules, shape)
    source, target = (sgd, adam) if side == "source" else (adam, sgd)
    with pytest.raises(ValueError, match="optimizer does not match the one recorded by parameterize"):
        architecture_part(source, target, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=1)


@pytest.mark.parametrize("optimizer, equivalent", [(ADAM, Chain(ADAM.transform)),
                                                   (Sphere(ADAM), Sphere(Chain(ADAM.transform)))],
                         ids=["chain", "sphere"])
def test_an_equivalent_optimizer_descriptor_is_accepted(optimizer, equivalent):
    graph = _readout()
    derivation = derive_for(graph, optimizer)
    shape = Shape({"in": 8, "hidden": 32, "out": 8}, _ratios_of({"width": 1.0}), {})
    model = GraphModel(graph, derivation, parameterize(derivation, optimizer), shape)
    part = architecture_part(model, model, equivalent, betas=DEFAULT_BETAS, batch=2, seq_len=1)
    assert all([match.name for match in group.matches] == [name] for name, group in part.groups.items())


@pytest.mark.parametrize("side", ["source", "target"])
def test_loaded_rules_compare_equal_but_are_refused_without_a_recorded_optimizer(side):
    graph = _readout()
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    loaded = load_rules(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})).rules
    assert loaded == rules
    assert all(rule.update is None for rule in loaded.values())
    shape = Shape({"in": 8, "hidden": 32, "out": 8}, _ratios_of({"width": 1.0}), {})
    rendered = GraphModel(graph, derivation, rules, shape)
    restored = GraphModel(graph, derivation, loaded, shape)
    source, target = (restored, rendered) if side == "source" else (rendered, restored)
    with pytest.raises(ValueError, match="no recorded optimizer.*loaded rules"):
        architecture_part(source, target, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=1)


def test_a_function_space_refusal_only_marks_its_group_undetermined(monkeypatch):
    """The refused group's kappa and cosine are undetermined with the refusal, its neighbour's are not; its ratio, a
    closed form under the certificate (here c = 1), does not read them."""
    model = _model(_readout(), {"in": 8, "hidden": 32, "out": 8})
    original = StepConstants.function_space
    reason = "templates need the loss's positions"

    def refusing(self, names=None):
        if names == {"W_in"}:
            raise FirstStepRefused(reason)
        return original(self, names)

    monkeypatch.setattr(StepConstants, "function_space", refusing)
    part = architecture_part(model, model, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=1)
    refused = Undetermined(f"first-step constants refused: {reason}")
    assert (part.groups["W_in"].kappa, part.groups["W_in"].cosine) == (refused, refused)
    assert part.groups["W_in"].matches[0].ratio == 1.0
    assert isinstance(part.groups["W"].kappa, float)
    assert part.groups["W"].matches[0].kappa == part.groups["W"].kappa and part.groups["W"].matches[0].ratio == 1


def test_a_topk_keymask_reports_matching_and_exposure_with_kappa_refused():
    def graph():
        g = Graph()
        features, width = g.dim("features", width=1), g.dim("width", width=1)
        head, classes = g.dim("head"), g.dim("classes")
        h = g.linear(g.input("x", features, encoding="dense"), width, "W_in")
        q, k, v = (g.linear(h, head, f"W_{c}") for c in "qkv")
        scores = g.contract(q, k, over=head, name="scores")
        selector = g.contract(h, g.linear(h, width, "W_s"), over=width, name="selector")
        g.freeze("W_s")
        masked = g.keymask(scores, "masked", "topk", count=2, selector=selector)
        out = g.attend(g.softmax(masked, "probs", mask="none"), v, "attended")
        g.loss(g.linear(out, classes, "W_out"))
        return g

    base = {"features": 8, "width": 8, "head": 4, "classes": 3}
    source, target = _model(graph(), base), _model(graph(), base)
    reason = "top-k needs the selector-covariance law"
    with pytest.raises(FirstStepRefused, match="top-k needs the selector-covariance law") as refused:
        step_constants(target, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=4)
    assert reason in str(refused.value)
    part = architecture_part(source, target, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=4)
    for name, rule in target.rules.items():
        group = part.groups[name]
        assert isinstance(group.kappa, Undetermined) and reason in group.kappa.reason
        assert group.exposure == rule.exposure
        if rule.status is Status.STEPPED:
            assert [match.name for match in group.matches] == [name]
            assert group.agreement == "exact key" and group.share == 1
            assert group.matches[0].exposure == Exposure()
            assert isinstance(group.matches[0].kappa, Undetermined) and reason in group.matches[0].kappa.reason
            assert group.matches[0].ratio == Undetermined(
                f"whether {name} has a first step at init is unknown: {group.matches[0].kappa.reason}")
        else:
            assert group.matches == () and group.share is None and group.unmatched


def test_kappa_is_curvature_over_gain_the_aligned_step_over_its_cosine_squared():
    """kappa = b / a of the first step's quadratic model (`function_space` curvature / gain) = (1 - E|p|^2) aligned /
    (K V ||dL/df|| cosine^2), one loss factor for every group (conversion doc section 2); the same model on both
    sides: a certified rescale by 1, ratio 1."""
    base = {key: GPT_BASE[key] for key in ("vocab", "ctx", "d_model", "heads", "head_dim", "d_ff")}
    source, target = _model(gpt(1), base), _model(gpt(1), base)
    part = architecture_part(source, target, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=8)
    constants = step_constants(target, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=8)
    stepped = sorted({name for name, _ in constants.params})
    k, v = constants.uses, constants.classes
    p_sq = v * constants.loss_gradient_ms * k ** 2 - 1 + 2 / v         # E|p|^2, `cross_entropy_gradient_ms`
    loss_factor = (1 - p_sq) / (k * v * math.sqrt(k * v * constants.loss_gradient_ms))
    # the norm's bias and the up-projection's read alike by structure but differ in their first steps
    assert {name for name in stepped if part.groups[name].unmatched} == {"ln2_b0", "b_up0"}
    for name in stepped:
        group, step = part.groups[name], constants.function_space({name})
        assert group.kappa == step["curvature"] / step["gain"]
        assert group.cosine == step["aligned"] / (step["rms"] * math.sqrt(k * v))
        assert group.kappa == pytest.approx(loss_factor * step["aligned"] / group.cosine ** 2, rel=1e-12)
        if not group.unmatched:
            (match,) = group.matches
            assert (match.kappa, match.cosine, match.ratio) == (group.kappa, group.cosine, 1.0)
    unstepped = set(target.graph.params) - set(stepped)
    assert unstepped == {"b_k0"}
    assert KAPPA_AT_INIT in part.stated
    assert part.groups["b_k0"].unmatched == "not stepped (unstepped)"
    assert isinstance(part.groups["b_k0"].kappa, Undetermined)


def _zero_branch(factor: float | None) -> Graph:
    """`_readout` with a zero-initialised readout Z beside W, its output times a fixed ``factor``."""
    g = Graph()
    x, out = g.input("x", g.dim("in")), g.dim("out")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "relu")
    z = g.linear(h, out, "Z", zero_init=True)
    g.loss(g.add(g.linear(h, out, "W"), z if factor is None else g.scale(z, Mono.of(), base_factor=factor), "sum"))
    return g


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_kappa_ratio_is_given_under_a_jacobian_only_rescale_and_refused_elsewhere(optimizer):
    """A fixed factor s on a tensor zero at init changes no value at init and scales Z's Jacobian by s: Theorem S's
    premise, so kappa_Z scales by s^(1+d) (d the update's gradient degree, `noise_powers`) and the other groups by 1.
    The same factor on W's input moves the logits: no certificate, every ratio refused, whatever the cosines."""
    base, s = {"in": 8, "hidden": 32, "out": 8}, 2.0
    target = _zero_branch(s)

    def model(graph):
        derivation = derive_for(graph, optimizer)
        return GraphModel(graph, derivation, parameterize(derivation, optimizer),
                          Shape(base, _ratios_of({"width": 1.0}), {}))
    part = architecture_part(model(_zero_branch(None)), model(target), optimizer, betas=DEFAULT_BETAS, batch=2,
                             seq_len=1)
    d = optimizer.noise_powers(target.params["Z"], param_geometry(target)["Z"])[0]
    for name, scale in (("Z", s), ("W", 1.0), ("W_in", 1.0)):
        (match,) = part.groups[name].matches
        assert match.ratio == pytest.approx(abs(scale) ** -(1 + d), rel=1e-12)
    part = architecture_part(model(_readout()), model(_readout(factor=s)), optimizer, betas=DEFAULT_BETAS, batch=2,
                             seq_len=1)
    for name in ("W_in", "W"):
        (match,) = part.groups[name].matches
        assert match.ratio.reason.startswith(
            "alignment not derived equal (3 source ops, 4 target ops beside inert multipliers): kappa = aligned")


def _two_paths(form: str, factor: float) -> Graph:
    """`_zero_branch`'s Z reaching the loss twice: ``split`` W h + s z + Wb z (s on one path), ``uniform`` W h + z' +
    Wb z' with z' = s z (s on both), ``double`` W h + (s z + z) (one add's two slots)."""
    g = Graph()
    x, out = g.input("x", g.dim("in")), g.dim("out")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "relu")
    z = g.linear(h, out, "Z", zero_init=True)
    sz = g.scale(z, Mono.of(), base_factor=factor)
    w = g.linear(h, out, "W")
    if form == "double":
        g.loss(g.add(w, g.add(sz, z)))
    else:
        g.loss(g.add(g.add(w, sz), g.linear(z if form == "split" else sz, out, "Wb")))
    return g


def _executed_kappa(graph, optimizer, seed: int) -> float:
    """Z's b / a on the shipped model (`validate.backward_pass`) along its first `EngineOptimizer` step at unit base lr
    and eps 1e-300, so only the eps-not-binding regime is tested: a = -g.u; f is linear in Z, so Delta f is exact and
    b, d^2 L / dt^2 along it, is its Gauss-Newton term."""
    model, inputs, logits, _, _ = backward_pass(graph, optimizer, {"in": 8, "hidden": 32, "out": 8}, {"width": 1.0},
                                                batch=4, seq=1, seed=seed, base_depth=None, data=None,
                                                derivation=None, init_independent_of=("depth",))
    (key,) = [key for key in model.params if key.startswith("Z__")]
    z = model.params[key]
    grad, before = z.grad.detach().clone(), z.detach().clone()
    groups = param_groups(model, 1.0, 1e-300, optimizer=optimizer, base_betas=DEFAULT_BETAS)
    for group in groups:
        group["lr"] = group["lr"] if group["name"] == key else 0.0
    EngineOptimizer(groups).step()
    a = -float((grad * (z.detach() - before)).sum())
    with torch.no_grad():
        (after,), _ = model(None, inputs=inputs)
    t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    targets = torch.zeros(logits.shape[:-1], dtype=torch.long)       # the Gauss-Newton term does not read them
    (slope,) = torch.autograd.grad(_mean_loss(graph, [logits.detach() + t * (after - logits.detach())], targets, 4),
                                   t, create_graph=True)
    (b,) = torch.autograd.grad(slope, t)
    return float(b) / a


def _two_paths_model(graph, optimizer):
    derivation = derive_for(graph, optimizer)
    return GraphModel(graph, derivation, parameterize(derivation, optimizer),
                      Shape({"in": 8, "hidden": 32, "out": 8}, _ratios_of({"width": 1.0}), {}))


def _two_paths_part(source, target, optimizer):
    return architecture_part(_two_paths_model(source, optimizer), _two_paths_model(target, optimizer), optimizer,
                             betas=DEFAULT_BETAS, batch=2, seq_len=1)


def _closed_form_against_executed(source, target, optimizer, scale: float) -> None:
    """Z's certified ratio is |c|^-(1+d) and the executed kappa ratio, exact per seed; W_in and W keep 1."""
    part = _two_paths_part(source, target, optimizer)
    d = optimizer.noise_powers(target.params["Z"], param_geometry(target)["Z"])[0]
    (match,) = part.groups["Z"].matches
    assert match.ratio == pytest.approx(abs(scale) ** -(1 + d), rel=1e-12)
    for seed in range(3):
        executed = _executed_kappa(source, optimizer, seed) / _executed_kappa(target, optimizer, seed)
        assert executed == pytest.approx(match.ratio, rel=1e-9)
    assert [part.groups[name].matches[0].ratio for name in ("W_in", "W")] == [1.0, 1.0]


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_factor_on_one_of_a_groups_paths_is_no_rescale_and_on_all_of_them_is(optimizer):
    """s z + Wb z has Jacobian s I + Wb, no multiple of the source's I + Wb: refused naming the paths. s on z before
    both paths is a rescale by s: certified, |s|^-(1+d), the executed ratio, negative s included."""
    s = 2.0
    (match,) = _two_paths_part(_two_paths("split", 1.0), _two_paths("split", s), optimizer).groups["Z"].matches
    assert isinstance(match.ratio, Undetermined)
    assert ("Z's paths to the loss are not one rescale: " in match.ratio.reason
            and "slots (0, 1) at layer 0: 2 (target), 1 (source)" in match.ratio.reason
            and "into Wb slots (0,) at layer 0: 1 (target), 1 (source)" in match.ratio.reason)
    for scale in (s, -s):
        _closed_form_against_executed(_two_paths("uniform", 1.0), _two_paths("uniform", scale), optimizer, scale)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize("factor", [2.0, -2.0, 0.0])
def test_a_group_without_a_first_step_gets_no_ratio(optimizer, factor):
    """Wb reads s z, zero at init: a = b = 0, kappa 0 / 0, so no ratio although the certificate holds (c = 1 for Wb).
    At s = 0 Z's Jacobian is zero too (c = 0): no ratio, the guard holding even without the gain's."""
    source, target = _two_paths("uniform", 1.0), _two_paths("uniform", factor)
    part = _two_paths_part(source, target, optimizer)
    assert part.groups["Wb"].matches[0].ratio == Undetermined(NO_FIRST_STEP)
    assert _rescale_map(_two_paths_model(source, optimizer), _two_paths_model(target, optimizer))["Wb"] == ("Wb", 1.0)
    if factor == 0:
        assert part.groups["Z"].matches[0].ratio == Undetermined(NO_FIRST_STEP)
        assert isinstance(_kappa_ratio(0.0, None, 0), Undetermined)


def _stream_reading_z() -> Graph:
    """A zero-initialised Z computed once before a stream, read in every block through an inert multiplier."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    e = g.linear(g.input("tok", vocab), d, "embed")
    z = g.linear(e, d, "Z", zero_init=True)
    h = g.stream(e, "stream", depth=Mono.of(depth=1))
    branch = g.add(g.linear(g.norm(h, "ln"), d, "W"), g.scale(z, Mono.of(), "scaled_z", base_factor=1.0), "branch")
    h = g.residual(h, branch, "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    return g


def test_an_edge_run_in_every_block_is_checked_at_every_layer():
    """Z (outside the blocks) reaches the loss through the multiplier at each of 2 layers: an executed output scale on
    layer 1 alone is no rescale (refused); the same scale on both layers is one, c = 3 (its ratio stays undetermined:
    the step constants refuse this model, so whether Z moves at init is unknown)."""
    def models(scales: dict[int, float]):
        source, target = (_model(_stream_reading_z(), {"vocab": 16, "d": 16}, depth={"stream": 2}) for _ in range(2))
        op = target.graph.tensors["scaled_z"].producer
        target.op_scale.update({(op, layer): value for layer, value in scales.items()})
        return source, target
    refused = _rescale_map(*models({1: 3.0}))
    assert refused.startswith("Z's paths to the loss are not one rescale: ")
    assert "branch slots (0, 1) at layer 1: 3 (target), 1 (source)" in refused
    assert _rescale_map(*models({0: 3.0, 1: 3.0}))["Z"] == ("Z", pytest.approx(3.0, rel=1e-12))


def test_an_inert_edge_into_another_streams_block_is_not_certified():
    """Z in stream s1's block, read through a multiplier in stream s2's block: which s1 layer each s2 layer reads is
    not followed, refused."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tok", vocab), d, "embed"), "s1", depth=Mono.of(depth=1))
    z = g.linear(g.norm(h, "n_z"), d, "Z", zero_init=True)
    h = g.residual(h, g.add(g.linear(g.norm(h, "n_1"), d, "W1"), z, "b1"), "r1")
    h2 = g.stream(h, "s2", depth=Mono.of(depth=1))
    h2 = g.residual(h2, g.add(g.linear(g.norm(h2, "n_2"), d, "W2"), g.scale(z, Mono.of(), "zs", base_factor=2.0),
                              "b2"), "r2")
    g.loss(g.linear(g.norm(h2, "n_f"), vocab, "head"))
    model = _model(g, {"vocab": 16, "d": 16}, depth={"s1": 2, "s2": 2})
    assert _rescale_map(model, model) == "zs in stream s2 reads stream s1's block"


def test_a_table_multiplier_on_a_zero_tensor_is_not_certified():
    """An inert multiplier by a fixed table scales each entry by its own factor: no scalar c, refused."""
    graphs = [_two_paths("uniform", 1.0), _two_paths("uniform", 1.0)]
    models = [_two_paths_model(graph, SGD) for graph in graphs]
    scale = next(op for op in graphs[1].ops if op.kind == "scale")
    scale.attrs["table_value"] = [0.5] * 8
    (match,) = architecture_part(*models, SGD, betas=DEFAULT_BETAS, batch=2, seq_len=1).groups["Z"].matches
    assert match.ratio.reason.startswith(
        f"alignment not derived equal (the inert multiplier {scale.output.name} is not a scalar)")


@pytest.mark.parametrize("s", [2.0, 8.0])
@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_two_paths_into_one_add_rescale_by_their_sum(optimizer, s):
    """s z + z against z + z: one add, its two slots alike at init, so Jacobian (1 + s) J against 2 J: c = (1 + s) / 2
    for both paths together, which per-path kappas read as independent paths miss."""
    _closed_form_against_executed(_two_paths("double", 1.0), _two_paths("double", s), optimizer, (1 + s) / 2)


def test_symmetric_inputs_leave_the_executed_output_unchanged():
    """`Primitive.symmetric_inputs`, which the rescale certificate sums over, is a symmetry of `run`; every declaring
    primitive is checked."""
    g = Graph()
    d = g.dim("d")
    a, b = g.input("a", d), g.input("b", d)
    ops = [g.add(a, b).producer, g.mul(a, b).producer]
    declaring = {kind for kind, p in PRIMITIVES.items()
                 if type(p).symmetric_inputs is not Primitive.symmetric_inputs}
    assert declaring == {op.kind for op in ops}
    x, y = torch.randn(3, 4, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64)
    for op in ops:
        assert of(op).symmetric_inputs(op) == (0, 1)
        assert torch.equal(of(op).run(op, [x, y], None, None), of(op).run(op, [y, x], None, None))


@pytest.mark.parametrize("change", [{"base_std": {"W_in": 3.0}}, {"init_law": "orthogonal"}, {"unit": True}],
                         ids=["base_std", "init_law", "unit"])
def test_a_different_init_certifies_no_rescale(change):
    """Same graph and rules but another init function or init values is not a Jacobian-only rescale: refused."""
    base = {"in": 8, "hidden": 32, "out": 8}
    graph = _readout()
    derivation = derive_for(graph, SGD)
    rules = parameterize(derivation, SGD)

    def model(**extra):
        return GraphModel(graph, derivation, rules, Shape(base, _ratios_of({"width": 1.0}), {}), **extra)
    certified = architecture_part(model(), model(), SGD, betas=DEFAULT_BETAS, batch=2, seq_len=1)
    refused = architecture_part(model(), model(**change), SGD, betas=DEFAULT_BETAS, batch=2, seq_len=1)
    field = next(iter(change))
    for name in ("W_in", "W"):
        assert certified.groups[name].matches[0].ratio == 1.0
        assert refused.groups[name].matches[0].ratio.reason.startswith(
            f"alignment not derived equal (the models' init differs: {field})")


def _two_inputs(order: str) -> Graph:
    """Dense inputs a and b of one type, declared in ``order``, each read by its own map into one sum."""
    g = Graph()
    d, out = g.dim("d"), g.dim("out")
    xs = {name: g.input(name, d, encoding="dense") for name in order}
    g.loss(g.add(g.linear(xs["a"], out, "W_a"), g.linear(xs["b"], out, "W_b"), "sum"))
    return g


def test_inputs_declared_in_swapped_order_certify_no_rescale():
    """Inputs pair by name, not position: a and b swapped in declaration order is another function of the data."""
    base = {"d": 8, "out": 8}
    same = architecture_part(_model(_two_inputs("ab"), base), _model(_two_inputs("ab"), base), ADAM,
                             betas=DEFAULT_BETAS, batch=2, seq_len=1)
    swapped = architecture_part(_model(_two_inputs("ab"), base), _model(_two_inputs("ba"), base), ADAM,
                                betas=DEFAULT_BETAS, batch=2, seq_len=1)
    for name in ("W_a", "W_b"):
        assert [m.ratio for m in same.groups[name].matches] == [1.0]
        for match in swapped.groups[name].matches:
            assert match.ratio.reason.startswith("alignment not derived equal (the inputs differ)")


def test_a_refusing_model_reports_kappa_undetermined_with_the_refusal_and_everything_else():
    base = {"vocab": 32, "hidden": 32, "out": 8}
    source, target = _model(lookup_mlp(), base), _model(lookup_mlp(tied=True), base)
    with pytest.raises(FirstStepRefused) as refused:
        step_constants(target, ADAM, betas=DEFAULT_BETAS, batch=4)
    part = architecture_part(source, target, ADAM, betas=DEFAULT_BETAS, batch=4, seq_len=1)
    expected = Undetermined(f"first-step constants refused: {refused.value}")
    assert all(group.kappa == expected for group in part.groups.values())
    assert part.groups["W_h"].matches[0].name == "W_h" and isinstance(part.groups["W_h"].matches[0].kappa, float)
    assert part.groups["W_h"].matches[0].ratio.reason.startswith("alignment not derived equal (")
    assert part.groups["embed"].unmatched == "no candidate"     # tied to the readout: another role


def test_units_without_determined_first_steps_do_not_pair_in_graph_order(monkeypatch):
    """A refusing model's layers are alike by structure, but undetermined first steps show no equivalence: ambiguous."""
    def refusing(*args, **kwargs):
        raise FirstStepRefused("refused for the test")
    monkeypatch.setattr("tensor_engine.cross_arch.step_constants", refusing)
    source = _model(_gated_blocks(["mixer", "glu"], 2), {"vocab": 64, "d": 32, "ff": 32})
    part = architecture_part(source, source, ADAM, betas=DEFAULT_BETAS, batch=2, seq_len=4)
    for stem in ("mx_a", "mx_g", "mx_o", "w1_", "w3_", "w2_"):
        pair = [f"{stem}0", f"{stem}1"]
        assert isinstance(part.groups[pair[0]].kappa, Undetermined)
        assert part.groups[pair[0]].unmatched == (
            "ambiguous at its exact key (the sources are not shown equivalent in first_step; the targets are not "
            "shown equivalent in first_step): "
            f"sources {pair} <-> targets {pair}")

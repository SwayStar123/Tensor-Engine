from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, Mono, derive, parameterize
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import models
from tests import references as ref
from tests.cached import copied


COMPLETEP_TABLE_KEYS = {
    ("embed", "init_std"), ("embed", "lr"), ("embed", "eps"),
    ("ln_attn", "init_std"), ("ln_attn", "lr"),
    ("b_ln_attn", "init_std"), ("b_ln_attn", "lr"),
    ("ln_mlp", "init_std"), ("ln_mlp", "lr"),
    ("b_ln_mlp", "init_std"), ("b_ln_mlp", "lr"),
    ("W_q", "init_std"), ("W_q", "lr"), ("W_q", "eps"), ("W_q", "weight_decay"),
    ("W_k", "init_std"), ("W_k", "lr"), ("W_k", "eps"), ("W_k", "weight_decay"),
    ("W_v", "init_std"), ("W_v", "lr"), ("W_v", "eps"), ("W_v", "weight_decay"),
    ("W_o", "init_std"), ("W_o", "lr"), ("W_o", "eps"), ("W_o", "weight_decay"),
    ("W_up", "init_std"), ("W_up", "lr"), ("W_up", "eps"), ("W_up", "weight_decay"),
    ("W_down", "init_std"), ("W_down", "lr"), ("W_down", "eps"), ("W_down", "weight_decay"),
    ("b_q", "lr"), ("b_k", "lr"), ("b_v", "lr"),
    ("b_o", "lr"), ("b_up", "lr"), ("b_down", "lr"),
    ("ln_f", "init_std"), ("ln_f", "lr"),
    ("b_ln_f", "init_std"), ("b_ln_f", "lr"),
    ("unembed", "init_std"), ("unembed", "multiplier"),
    ("unembed", "lr"), ("unembed", "eps"),
}


class ConcreteCompletePBlock(nn.Module):
    def __init__(self, width, branch_scale):
        super().__init__()
        self.width = width
        self.heads = width // 64
        self.branch_scale = branch_scale
        self.ln_attn = nn.LayerNorm(width)
        self.W_q = nn.Linear(width, width)
        self.W_k = nn.Linear(width, width)
        self.W_v = nn.Linear(width, width)
        self.W_o = nn.Linear(width, width)
        self.ln_mlp = nn.LayerNorm(width)
        self.W_up = nn.Linear(width, 4 * width)
        self.W_down = nn.Linear(4 * width, width)
        nn.init.normal_(self.ln_attn.bias)
        nn.init.normal_(self.ln_mlp.bias)

    def forward(self, h):
        batch, length, _ = h.shape
        a = self.ln_attn(h)

        def heads(projection):
            return projection(a).reshape(batch, length, self.heads, 64).transpose(1, 2)

        q, k, v = (heads(projection) for projection in (self.W_q, self.W_k, self.W_v))
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1 / self.width)
        attention = attention.transpose(1, 2).reshape(batch, length, self.width)
        h = h + self.W_o(attention) * self.branch_scale
        m = self.ln_mlp(h)
        activation = F.relu(self.W_up(m))
        return h + self.W_down(activation * activation) * self.branch_scale


class ConcreteCompleteP(nn.Module):
    """Executable fixture in the engine's multiplier-free unembedding gauge; ALiBi remains abstract."""

    def __init__(self, width, depth, alpha):
        super().__init__()
        if width % 64:
            raise ValueError(f"model width {width} is not divisible by d_head=64")
        self.embed = nn.Embedding(32, width)
        branch_scale = depth ** -float(alpha)
        self.blocks = nn.ModuleList([ConcreteCompletePBlock(width, branch_scale)])
        self.ln_f = nn.LayerNorm(width)
        self.unembed = nn.Linear(width, 32, bias=False)
        nn.init.normal_(self.ln_f.bias)

    def forward(self, tokens):
        h = self.embed(tokens)
        for block in self.blocks:
            h = block(h)
        return self.unembed(self.ln_f(h))


@copied
def concrete_completep_trace(alpha):
    example = lambda _: (torch.randint(0, 32, (2, 4)),)  # noqa: E731
    build = lambda width, depth: ConcreteCompleteP(width, depth, alpha)  # noqa: E731
    return trace(build, example, None, {"tokens": "BT"},
                 axes={"width": (64, 128), "depth": (4, 16)},
                 stacks={"blocks": "depth"}, check=True)


CONCRETE_NAMES = {
    "embed": "embed.weight",
    "ln_attn": "blocks.0.ln_attn.weight", "b_ln_attn": "blocks.0.ln_attn.bias",
    "ln_mlp": "blocks.0.ln_mlp.weight", "b_ln_mlp": "blocks.0.ln_mlp.bias",
    "ln_f": "ln_f.weight", "b_ln_f": "ln_f.bias", "unembed": "unembed.weight",
}
for _name in ("q", "k", "v", "o", "up", "down"):
    CONCRETE_NAMES[f"W_{_name}"] = f"blocks.0.W_{_name}.weight"
    CONCRETE_NAMES[f"b_{_name}"] = f"blocks.0.W_{_name}.bias"


def concrete_completep_rules(alpha):
    traced = concrete_completep_trace(alpha)
    derivation = derive(traced.graph, init_independent_of=("depth",))
    return traced, derivation, parameterize(derivation, ADAM)


def check_claim(reference_name, name, quantity, rules, claims):
    """The engine's cell is the paper's (an unembedding cell in the multiplier gauge), or a recorded disagreement
    with its reason that pins the engine's value: lr * wd constant for a decay, else `DISAGREEMENT_ENGINE_VALUES`."""
    key = (reference_name, name, quantity)
    rule, claimed = rules[name], claims[(name, quantity)]
    got = getattr(rule, quantity)
    if quantity in ref.GAUGE_SIGN and (name, "multiplier") in claims:
        assert ref.in_claim_gauge(rule, claims, name, quantity) == claimed, key
        if key in ref.KNOWN_DISAGREEMENTS:      # a gauge disagreement: the raw cells differ
            assert got != claimed, f"{key}: the raw cells agree; remove its gauge disagreement"
    elif key in ref.KNOWN_DISAGREEMENTS:
        assert got != claimed, f"{key} now agrees; remove its disagreement"
        assert ref.KNOWN_DISAGREEMENTS[key].strip(), f"{key}: no stated reason"
        assert got == (-rule.lr if quantity == "weight_decay" else ref.DISAGREEMENT_ENGINE_VALUES[key]), key
    else:
        assert got == claimed, f"{key}: engine {got}, paper {claimed}"


@pytest.mark.parametrize(
    ("alpha", "branch_scale", "reference_name"),
    [
        (Fraction(1, 2), Mono.of(depth="-1/2"), "COMPLETEP_ALPHA_HALF"),
        (Fraction(1), None, "COMPLETEP_ALPHA_ONE"),
    ],
)
def test_completep_adam_columns(alpha, branch_scale, reference_name):
    graph = models.completep_transformer(branch_scale)
    derivation = derive(graph, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    claims = getattr(ref, reference_name)
    assert set(claims) == COMPLETEP_TABLE_KEYS

    residual_scales = {
        op.output.name: op.attrs["factor"] or derivation.factors[op.output.name]
        for op in graph.ops if op.kind == "residual"
    }
    assert residual_scales["res_attn"] == ref.COMPLETEP_BRANCH_SCALE[alpha]
    assert residual_scales["res_mlp"] == ref.COMPLETEP_BRANCH_SCALE[alpha]
    for name, quantity in claims:
        check_claim(reference_name, name, quantity, rules, claims)

    # CompleteP has no QK-norm cells and makes no norm/bias epsilon or non-hidden decay claim.
    for name in ("q_norm", "k_norm"):
        assert all(op.param is None or op.param.name != name for op in graph.ops)
    assert ("ln_attn", "eps") not in claims
    assert ("embed", "weight_decay") not in claims


def test_concrete_completep_shapes_preserve_fixed_and_proportional_dimensions():
    traced = concrete_completep_trace(Fraction(1, 2))
    graph = traced.graph
    up = graph.params[CONCRETE_NAMES["W_up"]]
    model = graph.params[CONCRETE_NAMES["W_o"]].out_dims[0]
    scores = next(op for op in graph.ops if op.kind == "contract")
    heads, head_dim = scores.inputs[0].dims
    (d_ff,) = up.out_dims

    assert head_dim.size == Mono()
    assert traced.base_sizes[head_dim.name] == 64
    assert heads.size == model.size == d_ff.size == Mono.of(width=1)
    assert traced.base_sizes[heads.name] * traced.base_sizes[head_dim.name] == traced.base_sizes[model.name]
    assert traced.base_sizes[d_ff.name] == 4 * traced.base_sizes[model.name]
    for width in (64, 128):
        module = ConcreteCompleteP(width, depth=1, alpha=Fraction(1, 2))
        assert module.blocks[0].heads * 64 == width
        assert module.blocks[0].W_up.out_features == 4 * width


@pytest.mark.parametrize(
    ("alpha", "reference_name"),
    [
        (Fraction(1, 2), "COMPLETEP_ALPHA_HALF"),
        (Fraction(1), "COMPLETEP_ALPHA_ONE"),
    ],
)
def test_traced_concrete_completep_matches_table_one_with_recorded_disagreements(alpha, reference_name):
    traced, derivation, rules = concrete_completep_rules(alpha)
    claims = getattr(ref, reference_name)
    assert any("softmax" in issue and "n^-1" in issue for issue in derivation.issues)

    residuals = [op for op in traced.graph.ops if op.kind == "residual"]
    assert [op.output.name for op in residuals] == ["add", "add_1"]
    for residual in residuals:
        scale = residual.inputs[1].producer
        assert scale is not None and scale.kind == "scale"
        assert scale.attrs["factor"] == ref.COMPLETEP_BRANCH_SCALE[alpha]

    concrete = {name: rules[concrete_name] for name, concrete_name in CONCRETE_NAMES.items()}
    for name, quantity in claims:
        check_claim(reference_name, name, quantity, concrete, claims)


def test_completep_appendix_branch_biases():
    """The appendix's alpha = 1 bias model: the derived branch multiplier, and every in-block bias with a gradient,
    the block's LayerNorm biases included (b_k has none)."""
    graph = models.completep_transformer(None)      # no imposed branch factor: the engine derives it
    derivation = derive(graph, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    claims = ref.COMPLETEP_BRANCH_BIAS
    for op in graph.ops:
        if op.kind == "residual":
            assert derivation.factors[op.output.name] == claims[("branch", "multiplier")], op.output.name
    for name in ("b_ln_attn", "b_q", "b_v", "b_o", "b_ln_mlp", "b_up", "b_down"):
        rule = rules[name]       # Adam's step is its lr
        assert (rule.init_std, rule.lr) == (claims[("bias", "init_std")], claims[("bias", "update")]), name


def completep_graph():
    return models.completep_transformer(Mono.of(depth=-1))


def test_completep_uses_pre_layer_norm_with_gain_and_bias():
    graph = completep_graph()
    norms = {op.output.name: op for op in graph.ops if op.kind == "norm"}
    assert set(norms) == {"ln_attn", "ln_mlp", "ln_f"}
    assert all(op.attrs["norm_kind"] == "layer" for op in norms.values())
    for name, norm in norms.items():
        bias = next(op for op in graph.ops if op.output.name == f"b_{name}")
        assert norm.param.name == name
        assert bias.kind == "bias"
        assert bias.inputs == (norm.output,)
        assert bias.param.name == f"b_{name}"


def test_completep_is_causal_and_pre_norm():
    graph = completep_graph()
    producers = {op.output.name: op for op in graph.ops}
    assert producers["probs"].attrs["mask"] == "causal"
    assert producers["W_q"].inputs[0].name == "b_ln_attn"
    assert producers["W_up"].inputs[0].name == "b_ln_mlp"
    assert producers["ln_f"].inputs[0].name == "res_mlp"


def test_completep_biases_have_random_initialization():
    graph = completep_graph()
    names = {"b_q", "b_k", "b_v", "b_o", "b_up", "b_down",
             "b_ln_attn", "b_ln_mlp", "b_ln_f"}
    params = {op.param.name: op.param for op in graph.ops if op.param is not None}
    for name in names:
        assert params[name].zero_init is False


def test_completep_activation_is_relu_squared():
    graph = completep_graph()
    act = next(op for op in graph.ops if op.output.name == "act")
    squared = next(op for op in graph.ops if op.output.name == "act_squared")
    assert act.attrs["fn"] == "relu"
    assert squared.kind == "mul"
    assert squared.inputs == (act.output, act.output)


def test_completep_attention_scores_use_model_width():
    graph = completep_graph()
    scores = next(op for op in graph.ops if op.output.name == "scores")
    assert scores.attrs["over"] == (graph.dims["head_dim"],)
    assert scores.attrs["factor"] == Mono.of(width=-1)


def test_completep_attention_has_alibi():
    graph = completep_graph()
    alibi = next(op for op in graph.ops if op.output.name == "scores_alibi")
    probs = next(op for op in graph.ops if op.output.name == "probs")
    assert alibi.kind == "offset"
    assert alibi.attrs["table"] == "alibi"
    assert probs.inputs == (alibi.output,)


def test_completep_head_dimension_is_fixed_and_heads_scale():
    graph = completep_graph()
    assert graph.dims["heads"].size == Mono.of(width=1)
    assert graph.dims["head_dim"].size == Mono()


def test_completep_feedforward_width_scales_with_model_width():
    graph = completep_graph()
    assert graph.dims["d_ff"].size == graph.dims["d_model"].size == Mono.of(width=1)


def test_completep_embeddings_are_untied():
    graph = completep_graph()
    embed = next(op for op in graph.ops if op.param is not None and op.param.name == "embed")
    unembed = next(op for op in graph.ops if op.param is not None and op.param.name == "unembed")
    assert embed.param is not unembed.param
    assert embed.inputs[0].encoding == "one_hot"
    assert unembed.inputs[0].producer.output.name == "b_ln_f"


@pytest.mark.parametrize(
    ("branch_scale", "reference_name"),
    [
        (Mono.of(depth="-1/2"), "COMPLETEP_ALPHA_HALF"),
        (None, "COMPLETEP_ALPHA_ONE"),
    ],
)
def test_completep_unembedding_gauges_are_functionally_equivalent(branch_scale, reference_name):
    claims = getattr(ref, reference_name)
    graph = models.completep_transformer(branch_scale)
    rules = parameterize(derive(graph, init_independent_of=("depth",)), ADAM)
    engine = rules["unembed"]
    paper_multiplier = claims[("unembed", "multiplier")]

    assert claims[("unembed", "init_std")] + paper_multiplier == engine.init_std + engine.multiplier
    assert claims[("unembed", "lr")] + paper_multiplier == engine.lr + engine.multiplier
    assert claims[("unembed", "eps")] - paper_multiplier == engine.eps - engine.multiplier == Mono()

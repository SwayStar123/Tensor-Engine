"""DeepSeek-V3's router and shared-plus-routed experts on the real `transformers` module (GLM-4-MoE's, a copy of
DeepSeek-V3's, whose own attention is a separate rule): sigmoid scores, the selection on the scores plus a buffer's
bias, a group stage keeping every group, weights gathered from the unbiased scores, renormalised with a guard or raw,
times the routed scale, plus the shared MLP. Each traces with the graph-equals-model check as one `route`, and derives
the coefficients of the same block written with `route`."""
import pytest
import torch
import torch.nn.functional as F
import transformers
from torch import nn
from transformers.models.glm4_moe import modeling_glm4_moe as glm4_moe

from experiments.lint_demo import BATCHED, DECODER, DEPTH, GLM4_MOE, LM, WIDTHS, causal_lm, token_batch
from tensor_engine import ADAM, ConstantBias, derive_for, lint, parameterize, torch_ops
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import _check_graph, _Recorder, _symbolic_trace, trace
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.route import NORMALIZER_GUARD, SELECTION_BIAS, route
from tests.test_community_model_corpus import require_pinned

pytestmark = [pytest.mark.slow, pytest.mark.corpus, pytest.mark.usefixtures("one_thread")]

EXPERTS, TOP, HIDDEN = 4, 2, GLM4_MOE["moe_intermediate_size"]
MLP = "model.model.layers.0.mlp."
# the block's parameters: the written block's name -> the real module's
PARAMETERS = {"gate.weight": MLP + "gate.weight", "gate_up_proj": MLP + "experts.gate_up_proj",
              "down_proj": MLP + "experts.down_proj", "shared_gate.weight": MLP + "shared_experts.gate_proj.weight",
              "shared_up.weight": MLP + "shared_experts.up_proj.weight",
              "shared_down.weight": MLP + "shared_experts.down_proj.weight"}
# the scores lie in (0, 1): members 0 and 2 are selected at every token, whatever the router
BIAS = (3.0, 0.0, 2.0, 0.0)
VARIANTS = {
    "default": {},
    "biased_raw_scaled": {"bias": BIAS, "norm_topk_prob": False, "routed_scaling_factor": 2.5},
    "biased_scaled_every_group": {"bias": BIAS, "routed_scaling_factor": 2.5, "n_group": 2, "topk_group": 2},
}


class _Written(nn.Module):
    """A pre-norm residual block of GLM-4-MoE's routed and shared SwiGLU experts, written with `route`."""

    def __init__(self, width, normalize, scale, bias):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.norm, self.norm_f = nn.RMSNorm(width), nn.RMSNorm(width)
        self.gate = nn.Linear(width, EXPERTS, bias=False)
        self.gate_up_proj = nn.Parameter(torch.randn(EXPERTS, 2 * HIDDEN, width) / width ** 0.5)
        self.down_proj = nn.Parameter(torch.randn(EXPERTS, width, HIDDEN) / HIDDEN ** 0.5)
        self.register_buffer("bias", torch.tensor(bias))
        self.shared_gate, self.shared_up = (nn.Linear(width, HIDDEN, bias=False) for _ in range(2))
        self.shared_down = nn.Linear(HIDDEN, width, bias=False)
        self.head = nn.Linear(width, 32, bias=False)
        self.normalize, self.scale = normalize, scale

    def forward(self, tokens):
        h = self.embed(tokens)
        x = self.norm(h)
        hidden, up = grouped_linear(x, self.gate_up_proj).chunk(2, dim=-1)
        values = grouped_linear(F.silu(hidden) * up, self.down_proj, batched=True)
        routed = route(torch.sigmoid(self.gate(x)), values, TOP, normalize=self.normalize, scale=self.scale,
                       bias=self.bias, eps=1e-20 if self.normalize else 0.0)
        shared = self.shared_down(F.silu(self.shared_gate(x)) * self.shared_up(x))
        return self.head(self.norm_f(h + routed + shared))


def _traced(bias=None, **options):
    build = causal_lm("Glm4MoeConfig", BATCHED, n_routed_experts=EXPERTS, num_experts_per_tok=TOP,
                      **{**GLM4_MOE, **options})

    def model(width):
        built = build(width)
        if bias is not None:
            built.model.model.layers[0].mlp.gate.e_score_correction_bias.copy_(torch.tensor(bias))
        return built
    return trace(model, token_batch, WIDTHS, layouts=LM)


def _coefficients(rule):
    return rule.init_std, rule.multiplier, rule.lr, rule.eps, rule.weight_decay, rule.exposure


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_router_traces_as_one_route_deriving_the_coefficients_of_the_block_written_with_route(variant):
    require_pinned("transformers")
    options = VARIANTS[variant]
    normalize, scale = options.get("norm_topk_prob", True), options.get("routed_scaling_factor", 1.0)
    bias = options.get("bias", (0.0,) * EXPERTS)
    traced = _traced(**options)
    written = trace(lambda width: _Written(width, normalize, scale, bias), token_batch, WIDTHS, layouts=LM)
    (op,), (reference,) = ([op for op in t.graph.ops if op.kind == "route"] for t in (traced, written))
    assert op.attrs["normalize"] is normalize and op.attrs["base_scale"] == scale and op.attrs["selection_bias"]
    # the buffer is carried whatever it holds (zeros at the module's init)
    assert op.attrs["bias_buffer"] == MLP + "gate.e_score_correction_bias"
    assert op.attrs.get("normalizer_eps") == (1e-20 if normalize else None)
    assert {**op.attrs, "bias_buffer": "bias"} == reference.attrs
    assert op.inputs[0].producer.kind == "act" and op.inputs[0].producer.attrs["fn"] == "sigmoid"
    assert [o.param.name for o in traced.graph.ops if o.kind == "grouped"] == \
        [PARAMETERS["gate_up_proj"], PARAMETERS["down_proj"]]
    d, expected = derive_for(traced.graph, ADAM), derive_for(written.graph, ADAM)
    assert SELECTION_BIAS in d.stated and (NORMALIZER_GUARD in d.stated) is normalize
    rules, reference_rules = parameterize(d, ADAM), parameterize(expected, ADAM)
    # the block's parameters only: the reference has no attention, so the other rules and the `assumes` differ
    assert {name: _coefficients(rules[real]) for name, real in PARAMETERS.items()} == \
        {name: _coefficients(reference_rules[name]) for name in PARAMETERS}


def test_graph_check_rejects_the_real_router_executed_without_its_bias(monkeypatch):
    require_pinned("transformers")
    executed = torch_ops.route
    monkeypatch.setattr(torch_ops, "route", lambda *args, **options: executed(*args, **{**options, "bias": None}))
    with pytest.raises(FrontendError, match="graph check output differs"):
        _traced(bias=BIAS)


LAYER_BIASES = ((3.0, 0.0, 2.0, 0.0), (0.0, 1.5, 0.0, 2.5))     # each layer selects its own two members


def _two_layer_check(traced, build):
    """The graph check of ``traced`` (one block per stack) on ``build``'s 2-layer module."""
    model, inputs = build(WIDTHS[0], 2), token_batch(None)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": WIDTHS[0], "depth": 2}))


def _without_bias(monkeypatch):
    executed = torch_ops.route
    monkeypatch.setattr(torch_ops, "route", lambda *args, **options: executed(*args, **{**options, "bias": None}))


def test_the_graph_executes_each_layers_own_bias_on_the_real_two_layer_model(monkeypatch):
    """The real model's layers do not trace alone, so its stack is declared (one block per build): the graph check at
    depth 2 loads each layer's bias, and differs once the bias is dropped."""
    require_pinned("transformers")
    build = causal_lm("Glm4MoeConfig", BATCHED, n_routed_experts=EXPERTS, num_experts_per_tok=TOP, **GLM4_MOE)

    def biased(width, depth=1):
        built = build(width, depth)
        for layer, bias in zip(built.model.model.layers, LAYER_BIASES):
            layer.mlp.gate.e_score_correction_bias.copy_(torch.tensor(bias))
        return built
    traced = trace(biased, token_batch, layouts=LM, **DECODER)
    _two_layer_check(traced, biased)
    _without_bias(monkeypatch)
    with pytest.raises(FrontendError, match="graph check output differs"):
        _two_layer_check(traced, biased)


class _Block(nn.Module):
    """A pre-norm residual block of the real GLM-4-MoE router, routed experts and shared expert (the real decoder
    layer does not trace alone, which a stack found by building needs)."""

    def __init__(self, config, bias, family):
        super().__init__()
        self.norm = nn.RMSNorm(config.hidden_size)
        self.gate, self.experts = glm4_moe.Glm4MoeTopkRouter(config), glm4_moe.Glm4MoeExperts(config)
        self.shared_experts = glm4_moe.Glm4MoeMLP(config, config.moe_intermediate_size)
        for parameter in (self.gate.weight, self.experts.gate_up_proj, self.experts.down_proj):
            nn.init.normal_(parameter, std=parameter.shape[-1] ** -0.5)
        self.gate.e_score_correction_bias.copy_(torch.tensor(bias))
        if family is not None:
            self.gate.tensor_engine_buffer_families = {"e_score_correction_bias": family}

    def forward(self, h):
        x = self.norm(h)
        flat = x.reshape(-1, x.shape[-1])
        _, weights, members = self.gate(flat)
        return h + self.experts(flat, members, weights).reshape(h.shape) + self.shared_experts(x)


class _Stack(nn.Module):
    def __init__(self, width, depth, biases, family=None):
        super().__init__()
        config = transformers.Glm4MoeConfig(hidden_size=width, n_routed_experts=EXPERTS, num_experts_per_tok=TOP,
                                            **GLM4_MOE)
        config._experts_implementation = "batched_mm"
        self.embed = nn.Embedding(32, width)
        self.blocks = nn.ModuleList([_Block(config, biases[layer], family) for layer in range(depth)])
        self.head = nn.Linear(width, 32, bias=False)

    def forward(self, tokens):
        h = self.embed(tokens)
        for block in self.blocks:
            h = block(h)
        return self.head(h)


def _stack(biases, family=None):
    return lambda width, depth=1: _Stack(width, depth, biases, family)


def test_a_stack_found_by_building_traces_whatever_bias_each_layer_holds(monkeypatch):
    """A selection bias does not change a block's operations: layers holding different biases pair with the base
    block, and the stack is the zero-bias one's (same route, same lint); each layer's own bias executes."""
    require_pinned("transformers")
    build = _stack(LAYER_BIASES)
    traced, zeros = (trace(model, token_batch, layouts=LM, **DEPTH) for model in (build, _stack(((0.0,) * 4,) * 2)))
    assert traced.stacks == {"blocks": "depth"}
    (op,), (reference,) = ([op for op in t.graph.ops if op.kind == "route"] for t in (traced, zeros))
    assert op.attrs == reference.attrs and op.attrs["bias_buffer"] == "blocks.0.gate.e_score_correction_bias"
    assert [(f.kind, f.params) for f in lint(traced)] == [(f.kind, f.params) for f in lint(zeros)]
    _two_layer_check(traced, build)
    _without_bias(monkeypatch)
    with pytest.raises(FrontendError, match="graph check output differs"):
        _two_layer_check(traced, build)


def test_a_declared_constant_bias_contradicted_in_an_added_layer_rejects():
    require_pinned("transformers")
    with pytest.raises(FrontendError) as error:
        trace(_stack(((0.0,) * 4, LAYER_BIASES[1]), ConstantBias()), token_batch, layouts=LM, **DEPTH)
    assert str(error.value) == ("buffer 'blocks.0.gate.e_score_correction_bias': it differs from its declared family "
                                "in an added block of stack 'blocks'")


def test_a_group_limit_keeping_some_groups_rejects():
    require_pinned("transformers")
    with pytest.raises(FrontendError) as error:
        _traced(n_group=2, topk_group=1)
    assert str(error.value) == (
        "topk_2: top-k dispatch selects among the members the mask invert leaves, set from topk_1's 1 of 2 (e.g. "
        "DeepSeek-V3's group-limited routing with topk_group < n_group): a hierarchical selection, which route does "
        "not model (docs/todo.md)")

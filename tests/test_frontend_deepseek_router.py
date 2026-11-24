"""DeepSeek-V3's router and shared-plus-routed experts on the real `transformers` module (GLM-4-MoE's, a copy of
DeepSeek-V3's, whose own attention is a separate rule): sigmoid scores, the selection on the scores plus a buffer's
bias, a group stage keeping every group, weights gathered from the unbiased scores, renormalised with a guard or raw,
times the routed scale, plus the shared MLP. Each traces with the graph-equals-model check as one `route`, and derives
the coefficients of the same block written with `route`."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from experiments.lint_demo import BATCHED, GLM4_MOE, LM, WIDTHS, causal_lm, token_batch
from tensor_engine import ADAM, derive_for, parameterize, torch_ops
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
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
    # zeros (the module's init) select as no bias does; another bias is loaded from the buffer
    assert op.attrs.get("buffer") == (MLP + "gate.e_score_correction_bias" if "bias" in options else None)
    assert op.attrs.get("normalizer_eps") == (1e-20 if normalize else None)
    assert {**op.attrs, "buffer": reference.attrs.get("buffer")} == {"buffer": None, **reference.attrs}
    assert op.inputs[0].producer.kind == "act" and op.inputs[0].producer.attrs["fn"] == "sigmoid"
    assert [o.param.name for o in traced.graph.ops if o.kind == "grouped"] == \
        [PARAMETERS["gate_up_proj"], PARAMETERS["down_proj"]]
    d, expected = derive_for(traced.graph, ADAM), derive_for(written.graph, ADAM)
    assert SELECTION_BIAS in d.stated and (NORMALIZER_GUARD in d.stated) is normalize
    rules, reference_rules = parameterize(d, ADAM), parameterize(expected, ADAM)
    assert set(rules) == set(traced.graph.params)
    assert {name: _coefficients(rules[real]) for name, real in PARAMETERS.items()} == \
        {name: _coefficients(reference_rules[name]) for name in PARAMETERS}


def test_graph_check_rejects_the_real_router_executed_without_its_bias(monkeypatch):
    require_pinned("transformers")
    executed = torch_ops.route
    monkeypatch.setattr(torch_ops, "route", lambda *args, **options: executed(*args, **{**options, "bias": None}))
    with pytest.raises(FrontendError, match="graph check output differs"):
        _traced(bias=BIAS)


def test_a_group_limit_keeping_some_groups_rejects():
    require_pinned("transformers")
    with pytest.raises(FrontendError) as error:
        _traced(n_group=2, topk_group=1)
    assert str(error.value) == (
        "topk_2: top-k dispatch selects among the members the mask invert leaves, set from topk_1's 1 of 2 (e.g. "
        "DeepSeek-V3's group-limited routing with topk_group < n_group): a hierarchical selection, which route does "
        "not model (docs/todo.md)")

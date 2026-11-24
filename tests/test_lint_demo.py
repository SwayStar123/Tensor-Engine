"""The architecture-lint demo (`experiments/lint_demo.py`) on real Hugging Face / timm / diffusers models: the README's
claims, pinned at the versions of `requirements-corpus.txt`. Each model's lint findings (kind, parameters), or the exact
`FrontendError` the frontend rejects it with; a dead finding's reason, and a pinned part of some others'."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

from experiments.lint_demo import CASES, WIDTHS, causal_lm, traced
from tensor_engine import ADAM, derive_for, lint
from tensor_engine.frontend import FrontendError, trace
from tensor_engine.rescaling import STREAM, gauges
from tests.cached import cache
from tests.test_community_model_corpus import require_pinned
from tests.test_lint import dead_whole, rounding_bounds

pytestmark = pytest.mark.usefixtures("one_thread")

K_BIAS = "model.vit.layers.0.attention.k_proj.bias"
QKV_BIAS = "model.blocks.0.attn.qkv.bias"


def cancelled(where: str, softmax: str) -> str:
    """A dead finding's reason: a key bias (or slice) cancelled in each layer's softmax over keys."""
    return f"cancels in the loss ({where}): " + "; ".join(
        f"softmax '{softmax}'@{layer} is invariant to its changes" for layer in (0, 1))


VIT_DEAD = ("dead", (K_BIAS,), cancelled("layer 0: all of it, layer 1: all of it", "attn_output_probs"))
# the key third of n24 (queries, keys, values of width 8), which the real-model test below perturbs
TIMM_DEAD = ("dead", (QKV_BIAS,), cancelled("layer 0: n24 [8-15], layer 1: n24 [8-15]",
                                            "scaled_dot_product_attention_probs"))

LLAMA, LLAMA_LAYER = "model.model.", "model.model.layers.0."
LLAMA_GAUGES = [
    ("gauge", ("model.lm_head.weight", "model.model.norm.weight")),         # final RMSNorm gain against the head
    ("gauge", (LLAMA + "embed_tokens.weight", *(LLAMA_LAYER + p + ".weight" for p in (
        "input_layernorm", "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj", "post_attention_layernorm",
        "self_attn.k_proj", "self_attn.o_proj", "self_attn.q_proj", "self_attn.v_proj"))))]
VIT, VIT_LAYER = "model.vit.", "model.vit.layers.0."
VIT_GAUGES = [
    ("gauge", ("model.classifier.weight", VIT + "layernorm.bias", VIT + "layernorm.weight")),
    ("gauge", tuple(sorted((VIT + "embeddings.cls_token", VIT + "embeddings.position_embeddings",
                            *(VIT + "embeddings.patch_embeddings.projection." + s for s in ("bias", "weight")),
                            VIT_LAYER + "attention.k_proj.weight",
                            *(VIT_LAYER + p + s for s in ("bias", "weight") for p in (
                                "attention.o_proj.", "attention.q_proj.", "attention.v_proj.", "layernorm_before.",
                                "mlp.fc2.")))))),
    ("gauge", (VIT_LAYER + "layernorm_after.bias", VIT_LAYER + "layernorm_after.weight", VIT_LAYER + "mlp.fc1.weight"))]
TIMM_GAUGES = [
    ("gauge", ("model.blocks.0.attn.proj.bias", "model.blocks.0.attn.proj.weight", "model.blocks.0.mlp.fc2.bias",
               "model.blocks.0.mlp.fc2.weight", "model.cls_token", "model.patch_embed.proj.bias",
               "model.patch_embed.proj.weight", "model.pos_embed")),
    ("gauge", ("model.blocks.0.attn.qkv.weight", "model.blocks.0.norm1.bias", "model.blocks.0.norm1.weight")),
    ("gauge", ("model.blocks.0.mlp.fc1.weight", "model.blocks.0.norm2.bias", "model.blocks.0.norm2.weight")),
    ("gauge", ("model.head.weight", "model.norm.bias", "model.norm.weight"))]
MOE, MOE_LAYER = "model.model.", "model.model.layers.0."
MOE_GAUGES = [
    ("gauge", ("model.lm_head.weight", MOE + "norm.weight")),
    ("gauge", (MOE + "embed_tokens.weight", *(MOE_LAYER + p for p in (
        "input_layernorm.weight", "mlp.experts.down_proj", "self_attn.o_proj.weight", "self_attn.v_proj.weight")))),
    ("gauge", tuple(MOE_LAYER + p for p in ("mlp.experts.gate_up_proj", "mlp.gate.weight",
                                            "post_attention_layernorm.weight")))]
QK_NORM_GAUGES = [       # Qwen3-MoE and OLMoE normalise q and k: each projection's scale cancels in its norm
    ("gauge", tuple(MOE_LAYER + f"self_attn.{p}_norm.weight" for p in "kq")),
    *(("gauge", (MOE_LAYER + f"self_attn.{p}_proj.weight",)) for p in "kq")]
# OLMoE's padding row (pad_token_id 1) gets no gradient: nn.Embedding's padding_idx
OLMOE_PADDING = ("dead", (MOE + "embed_tokens.weight",),
                 f"never reaches the loss (n8 [1]): linear '{MOE}embed_tokens.weight'@0 reads only part of its "
                 "parameter")
EXPERTS = tuple(MOE_LAYER + f"mlp.experts.{p}" for p in ("down_proj", "gate_up_proj"))
ROUTER = MOE_LAYER + "mlp.gate.weight"
# the router's init n^-1 (its largest stable one at fixed experts) puts its scores, and so the top-k margin, at n^-1/2
# of their trained Theta(1) scale: the first steps re-rank the selection (`base.margin_reads`, a diagnostic)
MARGIN = ("vanishing", (ROUTER,), f"selection margin {ROUTER!r} below its trained scale; the read is n^(-1/2), "
                                  "vanishing on the ray width=1")
# with experts growing too, the coupled joint-ray derivation fails its evaluation (the stream sweep stops unconverged),
# so the per-axis product n^-1 is held below its joint stable bound (`assumptions.CROSSED_FAN_INITS`)
HELD_ROUTER = ("not_maximal", (ROUTER,), "held at n^-1, the product of its per-axis rules")
# unnormalised weights over a softmax of all N: the router's gradient is dense (only the experts starve) and the routed
# write, ~ k / N of an expert's, fades as experts^-1; normalised ones keep the router's selection, so it starves too
RAW_EXPERTS = [MARGIN, ("fading", (*EXPERTS, ROUTER, MOE_LAYER + "post_attention_layernorm.weight")),
               ("starved", EXPERTS), HELD_ROUTER, *MOE_GAUGES, *QK_NORM_GAUGES]
# the routed write's fixed multiplier 1 where the derived one is L^-1 (the depth budget), carried by down_proj
# (`rescaling.placements`); freeing the raw experts' fading write (k / N of an expert's) moves its init and change
# apart: no rescaling, no placement
ROUTE_PLACEMENT = ("gauge", (MOE_LAYER + "mlp.experts.down_proj",))
ROUTED_GAUGES = [*MOE_GAUGES[:2], ROUTE_PLACEMENT, MOE_GAUGES[2]]
NORMALIZED_EXPERTS = [MARGIN, ("starved", (*EXPERTS, ROUTER)), HELD_ROUTER, *ROUTED_GAUGES, *QK_NORM_GAUGES]
# GLM-4-MoE (DeepSeek-V3's router): the shared expert's up_proj reads the norm the router reads and its down_proj
# writes the stream, joining the attention's, the stream's and the routed experts' rescalings into one finding. Its
# selection on scores + a balancing buffer reads the margin at the scores (`route.SELECTION_BIAS`): no margin finding
GLM_GAUGES = [MOE_GAUGES[0], ("gauge", (MOE + "embed_tokens.weight", *(MOE_LAYER + p for p in (
    "input_layernorm.weight", "mlp.experts.down_proj", "mlp.experts.gate_up_proj", "mlp.gate.weight",
    *(f"mlp.shared_experts.{p}_proj.weight" for p in ("down", "gate", "up")), "post_attention_layernorm.weight",
    *(f"self_attn.{p}_proj.weight" for p in "koqv"))))), ROUTE_PLACEMENT]
# DeepSeek-V3: GLM-4-MoE's MLP under latent attention, whose key and value rescale together (the fused read and
# its expansion against o_proj and q_proj), the latent norm's gain against the expansion
DEEPSEEK_GAUGES = [MOE_GAUGES[0], ("gauge", (MOE + "embed_tokens.weight", *(MOE_LAYER + p for p in (
    "input_layernorm.weight", "mlp.experts.down_proj", "mlp.experts.gate_up_proj", "mlp.gate.weight",
    *(f"mlp.shared_experts.{p}_proj.weight" for p in ("down", "gate", "up")), "post_attention_layernorm.weight",
    "self_attn.kv_a_layernorm.weight", "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_b_proj.weight",
    "self_attn.o_proj.weight", "self_attn.q_proj.weight")))), ROUTE_PLACEMENT]
# sigmoid weights are Theta(1) each whatever N, renormalised (~ 1 / k) or raw: the routed write does not fade; their
# gradient reaches the selected members' logits only, so the router starves with the experts either way
GLM_EXPERTS = [("starved", (*EXPERTS, ROUTER)), HELD_ROUTER, *GLM_GAUGES]
MMDIT, MMDIT_TEXT = "model.transformer_blocks.", "model.context_embedder."


def joint_scores(block: int, *streams: str) -> tuple:
    """The query and key projections tied by the one softmax over the joined keys (``streams``: the live queries')."""
    return tuple(f"{MMDIT}{block}.attn.{p}.{s}" for p in ("add_k_proj", *streams, "to_k", "to_q")
                 for s in ("bias", "weight"))


def joint_values(block: int, *text_out: str) -> tuple:
    return tuple(f"{MMDIT}{block}.attn.{p}" for p in ("add_v_proj.bias", "add_v_proj.weight", *text_out,
                                                       "to_out.0.weight", "to_v.bias", "to_v.weight"))


# A joint block, then the last one (`context_pre_only`): its text queries are dead, their rows of the joint attention
# dropped by the image-only slice. The text stream is read only through norms, so its writers rescale together; the
# image stream's do not (a fixed table is added to it). The growing heads' fixed 1/sqrt(head dim) is carried by each
# block's live q / k projections
SD3_DEAD = tuple(f"{MMDIT}1.attn.add_q_proj.{s}" for s in ("bias", "weight"))
SD3_UNREAD = ("never reaches the loss (all of it): spatial_transform 'hidden_states_24'@0 reads only axis 1 [0-15] of "
              "19 of input 0")
SD3 = [*(("dead", (name,), SD3_UNREAD) for name in SD3_DEAD),
       ("gauge", (MMDIT_TEXT + "bias", MMDIT_TEXT + "weight", *joint_values(0, "to_add_out.bias", "to_add_out.weight"),
                  *(f"{MMDIT}0.ff_context.net.2.{s}" for s in ("bias", "weight"))), "2 independent rescalings"),
       *(finding for scores in (joint_scores(0, "add_q_proj"), joint_scores(1))
         for finding in (("gauge", scores, "fixed multipliers"), ("gauge", scores, "the loss is invariant to"))),
       ("gauge", joint_values(1))]
EXPECTED = {
    "hf_llama": LLAMA_GAUGES,
    "hf_vit": [VIT_DEAD, *VIT_GAUGES],
    # the fixed 1/sqrt(head dim) of a growing head carried by q_proj and k_proj, n^(-1/4) each as by the fused qkv
    # below (`rescaling.placements`; derived: 1/head dim; their exchange split equally)
    "hf_vit_fixed_heads": [VIT_DEAD, ("vanishing", tuple(VIT_LAYER + f"attention.{p}_proj.weight" for p in "kq")),
                           *VIT_GAUGES[:2], ("gauge", tuple(VIT_LAYER + f"attention.{p}" for p in (
                               "k_proj.weight", "q_proj.bias", "q_proj.weight"))), VIT_GAUGES[2]],
    "timm_vit": [TIMM_DEAD, *TIMM_GAUGES],
    # the same carried by the fused qkv (q and k by n^(-1/4) each) and, for v, by proj
    "timm_vit_fixed_heads": [TIMM_DEAD, ("vanishing", ("model.blocks.0.attn.qkv.weight",)), TIMM_GAUGES[0],
                             ("gauge", tuple(f"model.blocks.0.attn.{p}" for p in ("proj.weight", "qkv.bias",
                                                                                  "qkv.weight"))), *TIMM_GAUGES[1:]],
    "hf_mixtral": [MARGIN, MOE_GAUGES[0], ("gauge", (MOE + "embed_tokens.weight", *(MOE_LAYER + p for p in (
        "input_layernorm.weight", "mlp.experts.down_proj",
        *(f"self_attn.{p}_proj.weight" for p in "koqv"))))), ROUTE_PLACEMENT, MOE_GAUGES[2]],
    "hf_qwen3_moe": [MARGIN, *ROUTED_GAUGES, *QK_NORM_GAUGES],
    "hf_olmoe": [OLMOE_PADDING, MARGIN, *ROUTED_GAUGES, *QK_NORM_GAUGES],
    "hf_qwen3_moe_experts": RAW_EXPERTS,
    "hf_qwen3_moe_normalized_experts": NORMALIZED_EXPERTS,
    "hf_olmoe_experts": [OLMOE_PADDING, *RAW_EXPERTS],
    "hf_olmoe_normalized_experts": [OLMOE_PADDING, *NORMALIZED_EXPERTS],
    "hf_deepseek_v3": DEEPSEEK_GAUGES,
    "hf_glm4_moe": GLM_GAUGES,
    "hf_glm4_moe_experts": GLM_EXPERTS,
    "hf_glm4_moe_raw_experts": GLM_EXPERTS,
    "sd3_cropped_table": SD3,
    "sd3_sincos_table": SD3,
}
PACKAGES = {"hf": "transformers", "timm": "timm", "sd3": "diffusers"}


@cache
def _llama_case():
    model = traced("hf_llama")
    return model, derive_for(model.graph, ADAM)


@pytest.mark.slow
@pytest.mark.parametrize("name", EXPECTED)
def test_lint_demo(name):
    require_pinned(PACKAGES[name.split("_")[0]])
    expected = EXPECTED[name]
    if isinstance(expected, str):
        with pytest.raises(FrontendError) as error:
            traced(name)
        assert str(error.value) == expected
        return
    if name == "hf_llama":
        model, derivation = _llama_case()
        found = lint(model, derivation=derivation)
    else:
        found = lint(traced(name))
    assert [(f.kind, f.params) for f in found] == [e[:2] for e in expected]
    for f, e in zip(found, expected):       # a dead finding's whole reason; another's pinned part of reason and scaling
        assert (f.reason == e[2]) if f.kind == "dead" else (len(e) == 2 or e[2] in f"{f.reason}; {f.scaling}"), (f, e)


@pytest.mark.slow
def test_llama_gauge_directions_leave_the_real_logits_invariant():
    """Every direction lint reports for hf_llama, applied with c = 2 to the real 2-layer model in float64 (generic norm
    gains, tiny rms_norm_eps): a per-layer one to layer 0's copy, any other to every layer's copy, leaves the logits
    exactly unchanged (a power of two rescales exactly, HF's float32 RMSNorm included); a stream-moving one on layer 0
    alone, or any one parameter of a direction alone, does not."""
    require_pinned("transformers")
    model, derivation = _llama_case()
    whole = dead_whole(model, derivation)
    directions = [(vector, scope) for g in gauges(model.graph, ADAM, ignored=whole)
                  for vector, scope in zip(g.basis, g.scopes)]
    assert len(directions) == 7 and {scope for _, scope in directions} == {None, "layer", STREAM}
    torch.manual_seed(0)
    real = causal_lm("LlamaConfig", rms_norm_eps=1e-30)(WIDTHS[-1], 2).double().eval()
    copies: dict[str, list[torch.nn.Parameter]] = {}        # engine name -> the parameter in each layer
    for name, parameter in real.named_parameters():
        copies.setdefault(model.engine_name(name), []).append(parameter)
        if name.endswith("norm.weight"):
            with torch.no_grad():
                parameter.mul_(1 + 0.3 * torch.randn_like(parameter))
    assert all(len(copies[p]) == 2 for p in copies if ".layers." in p)
    tokens = torch.randint(0, 32, (3, 8))

    def logits():
        with torch.no_grad():
            return real(tokens)

    reference = logits()

    def deviation(vector, first_layer_only, only=None):
        """The logits' largest change, relative to their largest, with c = 2 applied by exponent."""
        touched = [(q, q.detach().clone(), 2.0 ** k) for p, k in vector.items() if only in (None, p)
                   for q in (copies[p][:1] if first_layer_only else copies[p])]
        with torch.no_grad():
            for q, _, factor in touched:
                q.mul_(factor)
        change = ((logits() - reference).abs().max() / reference.abs().max()).item()
        with torch.no_grad():
            for q, original, _ in touched:
                q.copy_(original)
        return change

    control = 1e-5         # 100x float32's eps (HF's RMSNorm): a broken direction is not rounding
    for vector, scope in directions:
        per_layer = scope == "layer"
        assert deviation(vector, per_layer) == 0, vector
        if scope == STREAM:
            assert deviation(vector, True) > control, vector
        for p in vector:
            assert deviation(vector, per_layer, only=p) > control, (vector, p)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["hf_qwen3_moe_experts", "hf_qwen3_moe_normalized_experts", "hf_olmoe_experts",
                                  "hf_olmoe_normalized_experts", "hf_glm4_moe_experts", "hf_glm4_moe_raw_experts"])
def test_unselected_router_logits_get_gradient_exactly_where_lint_reads_the_router_dense(name):
    """On the real model (float64, 8 experts): the router's logits of the unselected experts get a gradient at every
    position, relative to the selected ones', exactly where `test_lint_demo` finds the router not starved
    (unnormalised softmax weights); under normalised weights only the float32 rounding of the model's softmax is
    left, and under sigmoid weights (GLM-4-MoE), raw or normalised, nothing."""
    require_pinned("transformers")
    starved = any(finding[0] == "starved" and ROUTER in finding[1] for finding in EXPECTED[name])
    torch.manual_seed(0)
    model = CASES[name].build(WIDTHS[-1], 8).double()
    captured = []

    def keep(module, args, output):
        output[0].retain_grad()
        captured.append(output)

    model.model.model.layers[0].mlp.gate.register_forward_hook(keep)
    logits = model(torch.randint(0, 32, (3, 8)))
    (logits * torch.randn_like(logits)).sum().backward()
    ((router, _, indices),) = captured
    chosen = torch.zeros_like(router, dtype=torch.bool).scatter(-1, indices, True)
    grad = router.grad.abs()
    leak = grad.where(~chosen, 0).amax(-1) / grad.where(chosen, 0).amax(-1)
    assert (leak.max() < 1e-5) if starved else (leak.min() > 1e-3)


def biases(name: str, parameter) -> tuple:
    """(key bias, query bias) views of an attention parameter: HF's separate ones, timm's fused q, k, v thirds."""
    if name.endswith("qkv.bias"):
        query, key, _ = parameter.chunk(3)
        return key, query
    return (parameter if name.endswith("k_proj.bias") else None, parameter if name.endswith("q_proj.bias") else None)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["hf_vit", "timm_vit"])
def test_vit_key_bias_leaves_the_logits_unchanged_up_to_rounding(name):
    """A random perturbation of every layer's key bias moves the logits by rounding only: softmax over keys is
    shift-invariant, but the shift q . b_k is added inside each score's dot product, so it cancels only up to that
    sum's rounding (`rounding_bounds`); the query bias (the control) moves them far above it."""
    require_pinned(PACKAGES[name.split("_")[0]])
    torch.manual_seed(0)
    model = CASES[name].build(WIDTHS[-1], 2).double().eval()
    image = torch.randn(3, 3, 8, 8, dtype=torch.float64)

    def change(slot: int) -> float:
        state = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            before = model(image)
            views = [biases(n, p)[slot] for n, p in model.named_parameters()]
            assert sum(v is not None for v in views) == 2      # one per layer
            for view in (v for v in views if v is not None):
                view.add_(torch.randn_like(view))
            after = model(image)
        model.load_state_dict(state)
        return ((after - before).abs().max() / before.abs().max()).item()

    dead, live = rounding_bounds(model, (image,))
    assert change(0) < dead
    assert change(1) > live


@pytest.mark.slow
def test_sd3_dead_text_queries_and_gauge_directions_hold_on_the_real_model():
    """On the real MMDiT in float64 (tiny LayerNorm eps): the parameters with an exactly zero gradient are the ones lint
    finds dead, the last block's text queries (diffusers drops their attention rows: ``context_pre_only``); every gauge
    direction lint reports, applied with c = 2, leaves the output exactly unchanged, and one of its parameters alone
    does not."""
    require_pinned("diffusers")
    name = "sd3_cropped_table"
    model = traced(name)
    whole = dead_whole(model, derive_for(model.graph, ADAM))
    assert whole == set(SD3_DEAD)
    found = gauges(model.graph, ADAM, ignored=whole)
    # lint's gauge findings, a component once (its fixed-multiplier placement is a second finding on the same support)
    assert [g.params for g in found] == list(dict.fromkeys(e[1] for e in EXPECTED[name] if e[0] == "gauge"))
    directions = [vector for g in found for vector in g.basis]
    torch.manual_seed(0)
    real = CASES[name].build(WIDTHS[-1]).double().eval()
    for module in real.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.eps = 1e-30
    parameters = {model.engine_name(n): p for n, p in real.named_parameters()}
    inputs = tuple(x.double() for x in (torch.randn(3, 4, 8, 8), torch.randn(3, 5, 8), torch.randn(3, 8),
                                        torch.tensor([1.0, 2.0, 3.0])))
    output = real(*inputs)
    (output * torch.randn_like(output)).sum().backward()
    assert {n for n, q in parameters.items() if not torch.count_nonzero(q.grad)} == whole
    reference = output.detach()

    def deviation(vector, only=None):
        touched = [(parameters[p], parameters[p].detach().clone(), 2.0 ** k) for p, k in vector.items()
                   if only in (None, p)]
        with torch.no_grad():
            for q, _, factor in touched:
                q.mul_(factor)
            change = ((real(*inputs) - reference).abs().max() / reference.abs().max()).item()
            for q, original, _ in touched:
                q.copy_(original)
        return change

    control = 1e-5          # as for hf_llama: a broken direction is not rounding
    for vector in directions:
        assert deviation(vector) == 0, vector
        assert all(deviation(vector, only=p) > control for p in vector), vector


@pytest.mark.slow
def test_sd3_depth_axis_rejects():
    """diffusers builds only the last block ``context_pre_only``: a deeper build changes the block before it."""
    require_pinned("diffusers")
    case = CASES["sd3_cropped_table"]
    with pytest.raises(FrontendError) as error:
        trace(case.build, case.example, None, case.layouts, axes={"width": WIDTHS, "depth": (2, 3)})
    assert str(error.value) == (
        "stack 'model.transformer_blocks': the deeper build adds blocks ['2'] and gives 'model.transformer_blocks.1', "
        "inside a block the base build has, new parameters ['ff_context']: blocks built differently by depth (e.g. a "
        "last block of its own) are not one repeated block")

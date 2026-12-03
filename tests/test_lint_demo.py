"""The architecture-lint demo (`experiments/lint_demo.py`) on real Hugging Face / timm / diffusers models: the README's
claims, pinned at the versions of `requirements-corpus.txt`. Each model's lint findings (kind, parameters), or the exact
`FrontendError` the frontend rejects it with, and a pinned part of some reasons. A case listed in `FOCUS` pins only
the kinds it demonstrates."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

from experiments.lint_demo import CASES, WIDTHS, causal_lm, traced
from tensor_engine import ADAM, derive_for, lint, solve
from tensor_engine.frontend import FrontendError
from tensor_engine.rescaling import STREAM, gauges
from tests.cached import cache
from tests.test_community_model_corpus import require_pinned
from tests.test_lint import assert_directions_hold, dead_whole, rounding_bounds

pytestmark = pytest.mark.usefixtures("one_thread")

K_BIAS = "model.vit.layers.0.attention.k_proj.bias"
QKV_BIAS = "model.blocks.0.attn.qkv.bias"


KEY_THIRD = "(layer 0: n24 [8-15], layer 1: n24 [8-15])"    # the key third of n24 (queries, keys, values of width 8)
VIT_REDUNDANT = ("redundant", (K_BIAS,), "(layer 0: all of it, layer 1: all of it)")
TIMM_REDUNDANT = ("redundant", (QKV_BIAS,), KEY_THIRD)      # which the real-model test below perturbs
SD3_ATTN = "model.transformer_blocks.0.attn."
SD3_QK = tuple(SD3_ATTN + f"{p}.{s}" for p in ("add_k_proj", "to_k", "to_q") for s in ("bias", "weight"))
# the one block is the last: its attention keeps the image tokens only, which the text queries never reach
SD3_READOUT = ("never reaches the loss (all of it): spatial_transform 'hidden_states_8'@0 reads only axis 1 [0-15] of "
               "19 of input 0")


def own_changes(*tensors: str) -> list:
    """The own changes no witnessed term reaches, met by the order's point only at their bound (`Build.opened`): the
    rows conditional on no coefficient."""
    return [("conditional", (), f"{t}'s own change is not below its init scale") for t in tensors]


SD3 = [
    *(("dead", (SD3_ATTN + f"add_q_proj.{s}",), SD3_READOUT) for s in ("bias", "weight")),
    # the feed-forward's first projection: only an upper bound reaches its gradient (#484), its eps read from it
    ("one_sided", tuple(f"model.transformer_blocks.0.ff.net.0.proj.{s}" for s in ("bias", "weight"))),
    *own_changes("model.transformer_blocks.0.ff.net.0.proj.bias"),
    # the text stream is read through parameter-free norms only
    ("gauge", ("model.context_embedder.bias", "model.context_embedder.weight")),
    # the fixed 1/sqrt(head dim) of a growing head carried by the live q and k of both streams, n^(-1/4) each
    ("gauge", SD3_QK, "fixed multipliers 'hidden_states_5_scores' = n^(-1/2) (derived n^-1)"),
    ("gauge", SD3_QK),                                                      # q against k, both streams together
    ("gauge", tuple(SD3_ATTN + p for p in ("add_v_proj.bias", "add_v_proj.weight", "to_out.0.weight", "to_v.bias",
                                           "to_v.weight")))]                # v against to_out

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
# Qwen3's per-head q / k norm gains are shared across the heads: their gradient sums the heads' terms, whose coherent
# part (`gain_param_gradient`'s first term) is an upper bound only, n^1/2 above the witnessed noise term (OLMoE's norms
# span the whole width: no copies)
QK_NORM_ONE_SIDED = ("one_sided", tuple(MOE_LAYER + f"self_attn.{p}_norm.weight" for p in "kq"))
QWEN3_NORMED = own_changes("mul_6", "mul_8")        # the per-head q / k norm gains' products
# the parameter-free normalisations' own changes: partly witnessed (their input's change has an unattained part), met
# by the order's point only at their bound
LLAMA_NORMS = own_changes("rms_norm", "rms_norm_1", "rms_norm_2")
QK_NORMED_NORMS = own_changes("rms_norm", "rms_norm_3", "rms_norm_4")
# OLMoE's padding row (pad_token_id 1) is read but gets no gradient: nn.Embedding's padding_idx
OLMOE_PADDING = ("dead", (MOE + "embed_tokens.weight",), "reads n8 [1] of its parameter and passes them no gradient")
# the key third of GPT-2's fused c_attn.bias (n24: queries, keys, values of width 8), in each of the two layers
GPT2 = "model.transformer."
GPT2_REDUNDANT = ("redundant", (GPT2 + "h.0.attn.c_attn.bias",), KEY_THIRD)
EXPERTS = tuple(MOE_LAYER + f"mlp.experts.{p}" for p in ("down_proj", "gate_up_proj"))
ROUTER = MOE_LAYER + "mlp.gate.weight"
# the router's init n^-1 (its largest stable one at fixed experts) puts its scores, and so the top-k margin, at n^-1/2
# of their trained Theta(1) scale: the first steps re-rank the selection (`base.margin_reads`, a diagnostic)
MARGIN = ("vanishing", (ROUTER,), f"selection margin {ROUTER!r} below its trained scale; the read is n^(-1/2), "
                                  "vanishing on the ray width=1")
# with experts growing too, the coupled joint-ray derivation fails its evaluation (the stream sweep stops unconverged),
# so the per-axis product n^-1 is held below its joint stable bound (`assumptions.CROSSED_FAN_INITS`)
HELD_ROUTER = ("not_maximal", (ROUTER,), "held at n^-1, the product of its per-axis rules")
# on the width rays kept at the order's point (`unresolved`), the router's read it still meets at its upper bound
ROUTER_READ = ("conditional", (), f"{ROUTER} is Theta(1) in training (read by router_probs)")
# unnormalised weights over a softmax of all N: the router's gradient is dense (only the experts starve) and the routed
# write, ~ k / N of an expert's, fades as experts^-1; normalised ones keep the router's selection, so it starves too
# with `training=` (gamma_D unasserted) the duration factors of lr and weight decay are undetermined, so the members'
# rules do not follow their exposure: starved
DENSE = tuple(sorted(("model.lm_head.weight", MOE + "embed_tokens.weight", MOE + "norm.weight", *(
    MOE_LAYER + p for p in ("input_layernorm.weight", "post_attention_layernorm.weight", *(
        f"self_attn.{q}" for q in ("k_norm.weight", "k_proj.weight", "o_proj.weight", "q_norm.weight", "q_proj.weight",
                                   "v_proj.weight")))))))


def undetermined(dense, members):
    return [("undetermined", params, f"{field}: duration exponent not asserted") for params in (dense, members)
            for field in ("lr", "weight_decay")]


STARVED = "falls as experts^-1, and these rules do not follow it: `training=` leaves their lr, weight_decay undetermined"


def raw_experts(*one_sided, conditional=()):
    return [MARGIN, ("fading", (*EXPERTS, ROUTER, MOE_LAYER + "post_attention_layernorm.weight")),
            ("starved", EXPERTS, STARVED), *one_sided, *conditional, HELD_ROUTER, *MOE_GAUGES, *QK_NORM_GAUGES,
            *undetermined(tuple(sorted((*DENSE, ROUTER))), EXPERTS)]
# the routed write's fixed multiplier 1 where the derived one is L^-1 (the depth budget), carried by down_proj
# (`rescaling.placements`); freeing the raw experts' fading write (k / N of an expert's) moves its init and change
# apart: no rescaling, no placement
ROUTE_PLACEMENT = ("gauge", (MOE_LAYER + "mlp.experts.down_proj",))
ROUTED_GAUGES = [*MOE_GAUGES[:2], ROUTE_PLACEMENT, MOE_GAUGES[2]]


def normalized_experts(*one_sided, conditional=()):
    return [MARGIN, ("starved", (*EXPERTS, ROUTER), STARVED), *one_sided, *conditional, HELD_ROUTER, *ROUTED_GAUGES,
            *QK_NORM_GAUGES, *undetermined(DENSE, (*EXPERTS, ROUTER))]
# the linears whose fan-in grows with width (the embedding's is the fixed vocabulary); the gauges are hf_llama's
LLAMA_WIDE = ["model.lm_head.weight", *(LLAMA_LAYER + p + ".weight" for p in (
    "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj", "self_attn.k_proj", "self_attn.o_proj", "self_attn.q_proj",
    "self_attn.v_proj"))]
CNX, CNX_STAGE = "model.stages.", "blocks.0."
CONVNEXT_WIDE = [f"{CNX}{i}.{p}.weight" for i, p in ((0, CNX_STAGE + "mlp.fc1"), (0, CNX_STAGE + "mlp.fc2"),
                                                    (1, CNX_STAGE + "mlp.fc1"), (1, CNX_STAGE + "mlp.fc2"),
                                                    (1, "downsample.1"), (2, CNX_STAGE + "mlp.fc1"),
                                                    (2, CNX_STAGE + "mlp.fc2"), (2, "downsample.1"),
                                                    (3, CNX_STAGE + "mlp.fc1"))]


BIAS_UNCHECKED = ("unchecked", (), "liveness: the graph loads module buffers "
                  f"[{MOE_LAYER + 'mlp.gate.e_score_correction_bias'!r}], whose values it does not hold")


def sigmoid_routed(attention: tuple, conditional: list) -> list:
    """DeepSeek-V3's and GLM-4-MoE's findings (sigmoid scores selected with a bias, a shared expert): liveness
    unchecked (the bias is a buffer of the block, whose value per layer the trace does not hold), the router's margin,
    read at its logits as for a softmax router (a sigmoid's 1/2 cancels in a difference), the ``conditional`` rows,
    then the gauges, one group per layer with the ``attention`` projections (no q / k norms)."""
    return [BIAS_UNCHECKED, MARGIN, *conditional, *sigmoid_gauges(attention)]


def sigmoid_gauges(attention: tuple) -> list:
    return [MOE_GAUGES[0], ("gauge", tuple(sorted((
        MOE + "embed_tokens.weight", *EXPERTS, ROUTER, *(MOE_LAYER + p for p in (
            "input_layernorm.weight", "post_attention_layernorm.weight",
            *(f"mlp.shared_experts.{p}_proj.weight" for p in ("down", "gate", "up")),
            *(f"self_attn.{p}.weight" for p in attention))))))), ROUTE_PLACEMENT]


GLM_ATTENTION = tuple(f"{p}_proj" for p in "koqv")
GLM_NORM = LLAMA_NORMS      # its pre-attention, pre-MLP and q / k norms' own changes
GLM_FINDINGS = sigmoid_routed(GLM_ATTENTION, GLM_NORM)
# GLM-4-MoE's dense parameters: the shared expert's, no q / k norms
GLM_DENSE = tuple(sorted(("model.lm_head.weight", MOE + "embed_tokens.weight", MOE + "norm.weight", *(
    MOE_LAYER + p for p in ("input_layernorm.weight", "post_attention_layernorm.weight", *(
        f"mlp.shared_experts.{q}_proj.weight" for q in ("down", "gate", "up")), *(
        f"self_attn.{q}.weight" for q in GLM_ATTENTION))))))
# sigmoid scores are entrywise: an unselected expert's logit gets no gradient whether the weights are normalised or
# raw, so the router starves like the experts; raw sigmoid weights stay Theta(1) each, so the routed write does not fade
SIGMOID_EXPERTS = [BIAS_UNCHECKED, MARGIN, ("starved", (*EXPERTS, ROUTER), STARVED), *GLM_NORM, HELD_ROUTER,
                   *sigmoid_gauges(GLM_ATTENTION),
                   *undetermined(GLM_DENSE, (*EXPERTS, ROUTER))]
# the enforced solve still violates nondegenerate on these rays, so the order's point is kept (`coupled_unmet`): its
# coefficients fail a desideratum, and with no rule the enforced point moved, every one is named
EVERY = "every coefficient"
WIDTH_RAYS, EXPERT_RAYS = ("depth=1, width=1", "width=1"), ("depth=1, width=1", "experts=1, width=1", "width=1")


QWEN3_CONDITIONAL = [ROUTER_READ, *QWEN3_NORMED, *QK_NORMED_NORMS]
OLMOE_CONDITIONAL = [ROUTER_READ, *QK_NORMED_NORMS]


def unresolved(rays: tuple[str, ...]) -> list:
    return [("unresolved", EVERY, f"the order's point kept on the ray {ray}") for ray in rays]


EXPECTED = {
    "hf_llama": [*LLAMA_NORMS, *LLAMA_GAUGES],
    "hf_llama_target": [("finite_width", (p,)) for p in LLAMA_WIDE],
    "timm_convnext_target": [("finite_width", (p,)) for p in CONVNEXT_WIDE],
    "hf_vit": [*VIT_GAUGES, VIT_REDUNDANT],
    # the fixed 1/sqrt(head dim) of a growing head carried by q_proj and k_proj, n^(-1/4) each as by the fused qkv
    # below (`rescaling.placements`; derived: 1/head dim; their exchange split equally)
    "hf_vit_fixed_heads": [*unresolved(WIDTH_RAYS),
                           ("vanishing", tuple(VIT_LAYER + f"attention.{p}_proj.weight" for p in "kq")),
                           ("conditional", (), "attn_output_scores is Theta(1) in training (read by "
                                               "attn_output_probs)"),
                           *VIT_GAUGES[:2], ("gauge", tuple(VIT_LAYER + f"attention.{p}" for p in (
                               "k_proj.weight", "q_proj.bias", "q_proj.weight"))), VIT_GAUGES[2], VIT_REDUNDANT],
    "timm_vit": [*TIMM_GAUGES, TIMM_REDUNDANT],
    # timm's LayerNorm modules (feature_norm_module) read eps off the base build only: eps ~ 1/width goes unscaled
    "timm_vit_scaled_eps": [*(("size_scalar", (f"model.{n}.weight",), f"model.{n}.eps = 1e-06, 5e-07, "
                               "2.5e-07 over the probe builds, a power law width^-1")
                              for n in ("blocks.0.norm1", "blocks.0.norm2", "norm")), *TIMM_GAUGES, TIMM_REDUNDANT],
    # the same carried by the fused qkv (q and k by n^(-1/4) each) and, for v, by proj
    "timm_vit_fixed_heads": [*unresolved(WIDTH_RAYS), ("vanishing", ("model.blocks.0.attn.qkv.weight",)),
                             ("conditional", (), "scaled_dot_product_attention_scores is Theta(1) in training"),
                             TIMM_GAUGES[0],
                             ("gauge", tuple(f"model.blocks.0.attn.{p}" for p in ("proj.weight", "qkv.bias",
                                                                                  "qkv.weight"))), *TIMM_GAUGES[1:],
                             TIMM_REDUNDANT],
    "hf_gpt2": [GPT2_REDUNDANT],
    "hf_mixtral": [*unresolved(WIDTH_RAYS), MARGIN, ROUTER_READ, *LLAMA_NORMS, MOE_GAUGES[0], ("gauge", (
        MOE + "embed_tokens.weight", *(MOE_LAYER + p for p in (
            "input_layernorm.weight", "mlp.experts.down_proj",
            *(f"self_attn.{p}_proj.weight" for p in "koqv"))))), ROUTE_PLACEMENT, MOE_GAUGES[2]],
    "hf_qwen3_moe": [*unresolved(WIDTH_RAYS), MARGIN, QK_NORM_ONE_SIDED, ROUTER_READ, *QWEN3_NORMED,
                     *QK_NORMED_NORMS, *ROUTED_GAUGES,
                     *QK_NORM_GAUGES],
    "hf_olmoe": [OLMOE_PADDING, *unresolved(WIDTH_RAYS), MARGIN, ROUTER_READ, *QK_NORMED_NORMS, *ROUTED_GAUGES,
                 *QK_NORM_GAUGES],
    "hf_qwen3_moe_experts": [*unresolved(EXPERT_RAYS), *raw_experts(QK_NORM_ONE_SIDED, conditional=QWEN3_CONDITIONAL)],
    "hf_qwen3_moe_normalized_experts": [*unresolved(EXPERT_RAYS), *normalized_experts(
        QK_NORM_ONE_SIDED, conditional=QWEN3_CONDITIONAL)],
    "hf_olmoe_experts": [OLMOE_PADDING, *unresolved(EXPERT_RAYS), *raw_experts(conditional=OLMOE_CONDITIONAL)],
    "hf_olmoe_normalized_experts": [OLMOE_PADDING, *unresolved(EXPERT_RAYS),
                                    *normalized_experts(conditional=OLMOE_CONDITIONAL)],
    # MLA: the latent's norm gain against kv_b_proj, the shared rotary key part with kv_b_proj against q_proj
    "hf_deepseek_v3": sigmoid_routed(("kv_a_layernorm", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "q_proj"),
                                     own_changes("rms_norm", "rms_norm_2", "rms_norm_3")),
    "hf_glm4_moe": GLM_FINDINGS,
    "hf_glm4_moe_experts": SIGMOID_EXPERTS,
    "hf_glm4_moe_raw_experts": SIGMOID_EXPERTS,
    "sd3_cropped_table": SD3,
    "sd3_sincos_table": SD3,
}
FOCUS = {"hf_llama_target": {"finite_width"}, "timm_convnext_target": {"finite_width"}, "hf_gpt2": {"redundant"}}
PACKAGES = {"hf": "transformers", "timm": "timm", "sd3": "diffusers"}


@cache
def _llama_case():
    model = traced("hf_llama")
    return model, derive_for(model.graph, ADAM)


@pytest.mark.slow
def test_a_zero_init_head_makes_every_gradient_upstream_of_it_one_sided():
    """timm's JAX init zeroes the head: the parameters upstream of its input (structure of the traced graph) have
    one-sided gradients, cut at the head."""
    require_pinned("timm")
    model = traced("timm_vit_zero_head")
    graph = model.graph
    (head,) = [op for op in graph.ops if op.param is not None and op.param.zero_init and op.kind == "linear"]
    upstream = sorted(solve.upstream_params([head.inputs[0]]))
    found = lint(model)
    (one_sided,) = [f for f in found if f.kind == "one_sided"]
    assert one_sided.params == tuple(upstream)
    assert f"(cut at linear {head.output.name!r}): the gradient is an upper bound and their eps are read from it" in (
        one_sided.reason)


@pytest.mark.slow
@pytest.mark.parametrize("name", EXPECTED)
def test_lint_demo(name, monkeypatch):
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
        model, derived = traced(name), []
        derive = solve.derive_for
        monkeypatch.setattr(solve, "derive_for", lambda *args, **kwargs: derived.append(derive(*args, **kwargs))
                            or derived[-1])
        found = lint(model, **CASES[name].lint)
        (derivation,) = derived
    found = [f for f in found if name not in FOCUS or f.kind in FOCUS[name]]
    # `EVERY`: the rays kept at the order's point with no rule moved, whose findings name every parameter and factor
    every = tuple(sorted(solve._moved_owners(derivation, None)))
    unmoved = {ray for ray, unresolved in derivation.coupled_unmet.items() if unresolved.moved is None}
    assert [(f.kind, EVERY if f.kind == "unresolved" and f.params == every
             and f.scaling.removeprefix("the order's point kept on the ray ") in unmoved else f.params)
            for f in found] == [e[:2] for e in expected]
    if name == "hf_llama_target":
        assert any("3.14x the base width" in f.reason and f.reason.endswith("may lie before it") for f in found)
    for f, e in zip(found, expected):       # a pinned part of its reason or scaling
        assert len(e) == 2 or e[2] in f"{f.reason}; {f.scaling}", (f, e)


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
    (unnormalised softmax weights); under normalised softmax weights only the float32 rounding of the model's softmax is
    left, and sigmoid scores, normalised or not, give them none."""
    require_pinned("transformers")
    exposed = any(finding[0] == "starved" and ROUTER in finding[1] for finding in EXPECTED[name])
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
    assert (leak.max() < 1e-5) if exposed else (leak.min() > 1e-3)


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
def test_sd3_last_block_text_queries_get_no_gradient_on_the_real_model():
    """sd3's dead finding on the real model in float64: with 2 blocks exactly the last block's text queries (add_q_proj)
    get no gradient, the first block's and the last block's text keys (the controls) do; the demo's 1-block build has
    only that last block, so its add_q_proj is the dead one."""
    require_pinned("diffusers")
    attention = "model.transformer_blocks.{}.attn.{}.{}"
    for depth in (1, 2):
        torch.manual_seed(0)
        model = CASES["sd3_cropped_table"].build(WIDTHS[-1], depth).double()
        output = model(torch.randn(3, 4, 8, 8, dtype=torch.float64), torch.randn(3, 3, 8, dtype=torch.float64),
                       torch.randn(3, 8, dtype=torch.float64), torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
        (output * torch.randn_like(output)).sum().backward()
        largest = {name: 0.0 if p.grad is None else p.grad.abs().max().item() for name, p in model.named_parameters()}
        assert [name for name, value in largest.items() if value == 0] == [
            attention.format(depth - 1, "add_q_proj", part) for part in ("weight", "bias")]
        assert all(largest[attention.format(layer, "add_k_proj", part)] > 1e-6
                   for layer in range(depth) for part in ("weight", "bias"))
    assert largest[attention.format(0, "add_q_proj", "weight")] > 1e-6


@pytest.mark.slow
def test_sd3_gauge_directions_leave_the_real_output_invariant():
    """Every direction lint reports for sd3 (the text stream against its norm, q against k, v against to_out), applied
    with c = 2 to the real model in float64 with its LayerNorms' eps at 0 (the context gauge rests on eps dominance),
    leaves the output exactly unchanged; one parameter of a direction alone does not."""
    require_pinned("diffusers")
    torch.manual_seed(0)
    case = CASES["sd3_cropped_table"]
    model = case.build(WIDTHS[-1])
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.eps = 0.0
    assert_directions_hold(traced("sd3_cropped_table"), model, tuple(x.double() for x in case.example(model)))

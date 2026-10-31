"""The architecture-lint demo (`experiments/lint_demo.py`) on real Hugging Face / timm / diffusers models: the README's
claims, pinned at the versions of `requirements-corpus.txt`. Each model's lint findings (kind, parameters), or the exact
`FrontendError` the frontend rejects it with."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

from experiments.lint_demo import CASES, WIDTHS, causal_lm, traced
from tensor_engine import ADAM, lint, linting
from tensor_engine.frontend import FrontendError
from tensor_engine.rescaling import STREAM, gauges
from tests.test_community_model_corpus import require_pinned

pytestmark = pytest.mark.usefixtures("one_thread")

K_BIAS = "model.vit.layers.0.attention.k_proj.bias"
QKV_BIAS = "model.blocks.0.attn.qkv.bias"
ROUTER = ("router_probs: softmax over a feature axis (e.g. router scores over experts) is not supported; top-k routing "
          "traces through the route primitive")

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
EXPECTED = {
    "hf_llama": LLAMA_GAUGES,
    "hf_vit": [("dead", (K_BIAS,)), *VIT_GAUGES],
    "hf_vit_fixed_heads": [("dead", (K_BIAS,)),
                           ("vanishing", tuple(VIT_LAYER + f"attention.{p}_proj.weight" for p in "kq")), *VIT_GAUGES],
    "timm_vit": [("dead", (QKV_BIAS,)), *TIMM_GAUGES],
    "timm_vit_fixed_heads": [("dead", (QKV_BIAS,)), *TIMM_GAUGES],
    "hf_mixtral": ROUTER,
    "hf_qwen3_moe": ROUTER,
    "hf_olmoe": ROUTER,
    "hf_deepseek_v3": ("k_rot_2: copies along axis 1 are ambiguous (positions or features?); copy along a size-1 axis "
                       "placed after the position axes, among the features"),
    "hf_glm4_moe": "unsupported op 'type' at type_1",
    "sd3_cropped_table": ("spatial_pos_embed_1: selecting from a fixed table with a selector computed from a runtime "
                          "extent needs executable selector expressions"),
    "sd3_sincos_table": "add: fixed table shape differs between builds [(1, 16, 8), (1, 16, 16)]; scalable tables are "
                        "not supported",
}
PACKAGES = {"hf": "transformers", "timm": "timm", "sd3": "diffusers"}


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
    assert [(f.kind, f.params) for f in lint(traced(name))] == expected


@pytest.mark.slow
@pytest.mark.parametrize("name", ["timm_vit", "timm_vit_fixed_heads"])
def test_timm_fused_bias_dead_slice_is_its_key_third(name):
    """timm's fused ``qkv.bias`` is dead in its key third only (n24: queries, keys, values of width 8), the part
    `test_vit_key_bias_leaves_the_logits_unchanged_up_to_rounding` perturbs on the real model."""
    require_pinned("timm")
    (dead,) = [f for f in lint(traced(name)) if f.kind == "dead"]
    assert dead.reason == ("never reaches the loss (layer 0: n24 [8-15], layer 1: n24 [8-15]): the loss is invariant "
                           "to its changes")


@pytest.mark.slow
def test_llama_gauge_directions_leave_the_real_logits_invariant():
    """Every direction lint reports for hf_llama, applied with c = 2 to the real 2-layer model in float64 (generic norm
    gains, tiny rms_norm_eps): a per-layer one to layer 0's copy, any other to every layer's copy, leaves the logits
    exactly unchanged (a power of two rescales exactly, HF's float32 RMSNorm included); a stream-moving one on layer 0
    alone, or any one parameter of a direction alone, does not."""
    require_pinned("transformers")
    model = traced("hf_llama")
    _, whole = linting.dead(model)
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
    sum's rounding. Rounding errors scale with the unit roundoff u (first-order error analysis), so float64's rounding
    scale is (u64/u32) E32, E32 the float32 forward error of the same logits (against float64): the float64 change
    must be within 2^10 of that scale, while the query bias (the control) moves them 2^10 above float32's own."""
    require_pinned(PACKAGES[name.split("_")[0]])
    torch.manual_seed(0)
    models = {dtype: CASES[name].build(WIDTHS[-1], 2).to(dtype).eval() for dtype in (torch.float64, torch.float32)}
    models[torch.float32].load_state_dict(models[torch.float64].state_dict())
    image = torch.randn(3, 3, 8, 8, dtype=torch.float64)

    def change(slot: int) -> float:
        model = models[torch.float64]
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

    with torch.no_grad():
        exact = models[torch.float64](image)
        rounding = ((models[torch.float32](image.float()).double() - exact).abs().max() / exact.abs().max()).item()
    scale = torch.finfo(torch.float64).eps / torch.finfo(torch.float32).eps * rounding
    assert change(0) < 2 ** 10 * scale
    assert change(1) > 2 ** 10 * rounding

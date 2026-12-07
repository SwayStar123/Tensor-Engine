"""The architecture-lint demo's real Hugging Face / timm / diffusers models (`experiments/lint_demo.py`), pinned at the
versions of `requirements-corpus.txt`: lint's findings checked against the executed models in float64."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

from experiments.lint_demo import CASES, WIDTHS, causal_lm, traced
from tensor_engine import ADAM, derive_for, lint, solve
from tensor_engine.rescaling import STREAM, gauges
from tests.cached import cache
from tests.test_community_model_corpus import require_pinned
from tests.test_lint import assert_directions_hold, dead_whole, rounding_bounds

pytestmark = pytest.mark.usefixtures("one_thread")

MOE_LAYER = "model.model.layers.0."
ROUTER = MOE_LAYER + "mlp.gate.weight"
PACKAGES = {"hf": "transformers", "timm": "timm", "sd3": "diffusers"}


@cache
def _llama_case():
    model = traced("hf_llama")
    return model, derive_for(model.graph, ADAM)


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


@pytest.mark.parametrize("name", ["hf_qwen3_moe_experts", "hf_qwen3_moe_normalized_experts", "hf_olmoe_experts",
                                  "hf_olmoe_normalized_experts", "hf_glm4_moe_experts", "hf_glm4_moe_raw_experts"])
def test_unselected_router_logits_get_gradient_exactly_where_lint_reads_the_router_dense(name):
    """On the real model (float64, 8 experts): the router's logits of the unselected experts get a gradient at every
    position, relative to the selected ones', exactly where lint finds the router not starved
    (unnormalised softmax weights); under normalised softmax weights only the float32 rounding of the model's softmax is
    left, and sigmoid scores, normalised or not, give them none."""
    require_pinned("transformers")
    exposed = any(f.kind == "starved" and ROUTER in f.params for f in lint(traced(name), **CASES[name].lint))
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

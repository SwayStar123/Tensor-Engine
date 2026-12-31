"""Conformance of rules on ordinary frontend modules, rather than GraphModel."""
import gc
import math
import operator
import weakref
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from functools import partial
from threading import Lock
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from tensor_engine.parameterization import factor_branches
from tests import bands
from tests.cached import copied
from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine import validate
from tensor_engine.assumptions import GradientScale
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.markers import _tables, marker_scope
from tensor_engine.setup_runtime import Scale, applied
from tensor_engine.errors import FrontendError, UnsupportedMeasurementError
from tensor_engine.exponents import ONE
from tensor_engine.frontend import (Traced, _Builder, _Recorder, _symbolic_trace, canonical_graph, multiplier, stack_stream,
                                    trace)
from tensor_engine.fused_reference import (KEY_SHARED, MASKED, OPERAND_SHARED, PROBS, REFERENCES, SCORES, SUBTRAHEND,
                                           UNBIASED, VALUE_SHARED, linear, matmul, reverse_subtract, sdpa, subtract,
                                           usable_roles)
from tensor_engine.fx_ops import node_argument
from tensor_engine.graph import Graph
from tensor_engine.onset import init_reading
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import (BASE_EPS, Finding, HeldSelection, ModuleConformance, UserModule, _HeldObjective,
                                    _auxiliary, _change, _checks, _corresponds, _cotangent, _ModuleRecorder,
                                    _module_measure, _node_layout, _node_positions, _rms, _structural_zeros,
                                    _visible_rows, executed_extents, expected_quantities, fired, measured,
                                    module_conformance, off, powered_seeds)
from tensor_engine.model_zoo.torch_models import GPT
from tensor_engine.primitives.keymask import keymask
from tensor_engine.frontend import objective



# Finite-size allowance (`validate.off`) of these tiny modules: widths 16-128, a few channels or two blocks, where
# subleading 1/sqrt(n) terms bend the fitted slope.
MODULE_SIZES = 0.4
# The ReluStack's depth sweep (`validate.STACK_RATIOS`, 8-128 blocks), calibrated on held-out seeds (first_seed=1000):
# the derived rules' largest |error| is 0.09; an L^-1/2 init's stream slope is 0.35 +- 0.02 (0.05 at 2-8 blocks)
DEPTH_SIZES = 0.12
# Seeds giving every check of these runs k se within MODULE_SIZES (`validate.off`'s power rule; DEPTH_SIZES: the sweep).
MODULE_SEEDS = powered_seeds(9)     # the subtracting MLP's damped mid.weight at 8
DEPTH_SEEDS = powered_seeds(20)     # the ReluStack's damped proj.weight at 8-128 blocks
# Growing features read out linearly: the outputs' sum, a unit loss gradient per entry (a cross-entropy over them is
# classes^-1/2 per entry, `assumptions.UNIT_LOSS_GRADIENT`)
READOUT = Objective("value", "sum", "mean", "mean")


class BiaslessMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class DropoutMLP(BiaslessMLP):
    def __init__(self, width):
        super().__init__(width)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        return self.down(self.dropout(torch.relu(self.up(x))))


EXAMPLE = lambda model: (torch.randn(8, 16),)  # noqa: E731


@pytest.fixture(scope="module")
def mlp_case():
    traced = trace(BiaslessMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


GPT_EXAMPLE = lambda model: (torch.randint(0, 64, (2, 8)),)  # noqa: E731


@pytest.fixture(scope="module")
def gpt_case():
    def build(width, depth):
        model = GPT(width, n_layer=depth, block_size=8)
        for module in model.modules():
            if getattr(module, "bias", None) is not None:
                module.register_parameter("bias", None)
        return model

    traced = trace(build, GPT_EXAMPLE, None, {"idx": "BT"}, axes={"width": (16, 32), "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    return build, traced, derivation, parameterize(derivation, ADAM)


def _recording_betas(monkeypatch) -> list:
    """The betas of every group the measurement's optimizers execute."""
    import tensor_engine.validate as validate
    seen = []

    class Recording(EngineOptimizer):
        def __init__(self, groups, **options):
            groups = list(groups)
            seen.extend(tuple(group["betas"]) for group in groups)
            super().__init__(groups, **options)
    monkeypatch.setattr(validate, "EngineOptimizer", Recording)
    return seen


def test_module_conformance_steps_at_the_given_betas(monkeypatch, mlp_case):
    """The executed steps take the caller's betas (two steps: an Adam step after the first reads them)."""
    seen = _recording_betas(monkeypatch)
    traced, derivation, rules = mlp_case
    module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM, seeds=1, steps=2, base_betas=(0.5, 0.75))
    assert seen and set(seen) == {(0.5, 0.75)}


def test_graph_measurement_steps_at_the_given_betas(monkeypatch):
    """`measure` steps the graph at the caller's betas."""
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.validate import measure
    seen = _recording_betas(monkeypatch)
    measure(mlp(depth=1), ADAM, "width", (1, 2), {"in": 8, "hidden": 16, "out": 4}, {}, seq=2, batch=2, seeds=1,
            step=2, base_betas=(0.5, 0.75))
    assert seen and set(seen) == {(0.5, 0.75)}


def test_user_module_conformance_measures_the_attention_intermediates_of_a_fused_sdpa(gpt_case):
    build, traced, derivation, rules = gpt_case
    result = module_conformance(build, GPT_EXAMPLE, traced, derivation, rules, ADAM, ratios=(4, 8, 16), seeds=1,
                                axes=["width"])
    prefix = "scaled_dot_product_attention_"
    assert {(q, prefix + part) for q in ("forward", "grad", "delta") for part in ("scores", "probs")
            } <= measured(result["width"])
    assert result.unobservable == []


class AuxiliaryObjective(nn.Module):
    """A readout `aux` trained only by an `objective`-marked output, as a top-k indexer is."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.aux = nn.Linear(width, 8, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        h = torch.relu(self.up(x))
        objective(self.aux(h.detach()))
        return self.down(h)


def test_module_conformance_trains_objective_marked_outputs():
    traced = trace(AuxiliaryObjective, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    checks = module_conformance(AuxiliaryObjective, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=1)["width"]
    assert expected_quantities(traced.graph) <= measured(checks)
    assert {c.name for c in checks if c.quantity == "param"} >= {"aux.weight"}


class SharedHeadsAttention(nn.Module):
    """SDPA with one key / value head shared by every query head: layout steps and a broadcast around the kernel."""

    def __init__(self, width):
        super().__init__()
        self.heads = width // 8
        self.q = nn.Linear(16, width, bias=False)
        self.k = nn.Linear(16, 8, bias=False)
        self.v = nn.Linear(16, 8, bias=False)
        self.out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, self.k(x)[:, None], self.v(x)[:, None], is_causal=True, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


SDPA_EXAMPLE = lambda model: (torch.randn(2, 6, 16),)  # noqa: E731
SDPA = "scaled_dot_product_attention_"


def _sdpa_inputs(heads=4, kv_heads=4, queries=5, keys=5):
    torch.manual_seed(0)
    return (torch.randn(2, heads, queries, 8), torch.randn(2, kv_heads, keys, 8), torch.randn(2, kv_heads, keys, 8))


def _visible(queries, keys):            # every row sees a key
    return (torch.arange(queries)[:, None] - torch.arange(keys)[None, :]) % 3 != 1


def _with_hidden_row(visible):          # row 1 sees no key
    return visible & (torch.arange(visible.size(0)) != 1)[:, None]


def _additive(visible):
    return torch.zeros(visible.shape).masked_fill(~visible, -torch.inf)


@pytest.mark.parametrize("kwargs, heads, lengths", [
    ({"is_causal": True}, (4, 4), (5, 5)),
    ({}, (4, 4), (5, 5)),
    ({"scale": 0.3, "is_causal": True}, (4, 4), (5, 5)),
    ({"attn_mask": _visible(5, 5)}, (4, 4), (5, 5)),
    ({"attn_mask": _additive(_visible(5, 5))}, (4, 4), (5, 5)),
    ({"is_causal": True, "enable_gqa": True}, (4, 2), (5, 5)),
    ({"attn_mask": _visible(5, 5), "scale": 0.5, "enable_gqa": True}, (4, 1), (5, 5)),
    ({"is_causal": True}, (4, 4), (3, 5)),
    ({"is_causal": True}, (4, 4), (5, 3)),
    ({"attn_mask": _visible(3, 5)}, (4, 4), (3, 5)),
    ({"attn_mask": _additive(_visible(5, 3))}, (4, 4), (5, 3)),
    ({"attn_mask": _visible(3, 5), "enable_gqa": True}, (4, 2), (3, 5)),
    ({"attn_mask": _with_hidden_row(_visible(5, 5))}, (4, 4), (5, 5)),
    ({"attn_mask": _additive(_with_hidden_row(_visible(5, 5))), "enable_gqa": True}, (4, 2), (5, 5)),
], ids=["causal", "no mask", "custom scale", "boolean mask", "float mask", "gqa", "mqa with mask and scale",
        "causal L<S", "causal L>S", "boolean mask L<S", "float mask L>S", "gqa mask L<S", "boolean mask, hidden row",
        "float mask, hidden row, gqa"])
def test_the_sdpa_reference_equals_the_fused_op(kwargs, heads, lengths):
    q, k, v = _sdpa_inputs(*heads, *lengths)
    out, roles = sdpa(q, k, v, **kwargs)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, **kwargs))
    assert (MASKED in roles) == bool(kwargs.get("is_causal") or "attn_mask" in kwargs)
    assert (KEY_SHARED in roles) == kwargs.get("enable_gqa", False)
    if KEY_SHARED in roles:
        assert roles[KEY_SHARED].shape == roles[VALUE_SHARED].shape == (2, 4, lengths[1], 8)
    if MASKED in roles:
        assert torch.equal(roles[PROBS] == 0, torch.isneginf(roles[MASKED]))
    assert roles[SCORES].shape == roles[PROBS].shape == (2, 4, *lengths)
    assert not torch.isneginf(roles[SCORES]).any()


@pytest.mark.parametrize("additive", [False, True], ids=["boolean mask", "float mask"])
def test_the_sdpa_reference_of_a_fully_masked_row_equals_the_fused_op_in_value_and_vjp(additive):
    """Torch's fused op returns 0 (and no NaN gradient) for a row that sees no key; softmax over all -inf is NaN."""
    mask = _with_hidden_row(_visible(5, 5))
    leaves = [x.double().requires_grad_() for x in _sdpa_inputs()]
    kwargs = {"attn_mask": _additive(mask) if additive else mask}
    out, roles = sdpa(*leaves, **kwargs)
    fused = F.scaled_dot_product_attention(*leaves, **kwargs)
    assert torch.equal(fused[:, :, 1], torch.zeros_like(fused[:, :, 1]))        # the contract being matched
    assert torch.equal(roles[PROBS][:, :, 1], torch.zeros_like(roles[PROBS][:, :, 1]))
    torch.testing.assert_close(out, fused)
    cotangent = torch.randn(fused.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    got = torch.autograd.grad(out, leaves, cotangent)
    want = torch.autograd.grad(fused, leaves, cotangent)
    assert not any(torch.isnan(g).any() for g in got)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w)


@pytest.mark.parametrize("fill", [-torch.inf, torch.finfo(torch.float32).min], ids=["-inf", "lowest"])
def test_the_sdpa_reference_masks_a_float_score_bias_before_adding_it(fill):
    """A learned score bias passed as ``attn_mask`` (the frontend's keymask then `score_bias`): the masked role is the
    scores with the fills hidden and without the bias; the output is the fused op's."""
    q, k, v = _sdpa_inputs()
    visible = _visible(5, 5)
    bias = torch.randn(5, 5, generator=torch.Generator().manual_seed(2)).masked_fill(~visible, fill)
    out, roles = sdpa(q, k, v, attn_mask=bias)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, attn_mask=bias))
    assert torch.equal(roles[MASKED], roles[SCORES].masked_fill(~visible, -torch.inf))


def test_the_reference_registry_declares_when_a_reference_cannot_reproduce_its_op():
    sdpa_node = SimpleNamespace(op="call_function", target=F.scaled_dot_product_attention)
    roles, obstacle = usable_roles(sdpa_node, dropout_p=(0.0, 0.0))
    assert roles == {SCORES, MASKED, PROBS, KEY_SHARED, VALUE_SHARED} and obstacle is None
    roles, obstacle = usable_roles(sdpa_node, dropout_p=(0.0, 0.1))
    assert roles == frozenset() and "dropout mask" in obstacle
    assert usable_roles(SimpleNamespace(op="call_method", target="matmul")) == ({OPERAND_SHARED}, None)
    owner = nn.ModuleDict({"matmul": nn.MultiheadAttention(8, 2),
                           "proj": nn.modules.linear.NonDynamicallyQuantizableLinear(8, 8)})
    module = partial(SimpleNamespace, op="call_module", graph=SimpleNamespace(owning_module=owner))
    assert usable_roles(module(target="matmul")) == (frozenset(), None)        # by class, not by name
    assert usable_roles(module(target="proj")) == ({UNBIASED}, None)           # a subclass: its nearest base's


def test_the_matmul_reference_equals_the_fused_op_and_broadcasts_its_second_operand():
    torch.manual_seed(0)
    a, b = torch.randn(2, 4, 5, 8), torch.randn(2, 1, 8, 5)
    out, roles = matmul(a, b)
    torch.testing.assert_close(out, a @ b)
    assert roles[OPERAND_SHARED].shape == (2, 4, 8, 5)
    assert torch.equal(roles[OPERAND_SHARED][:, 3], b[:, 0])


def _conformance(cls, example, axes, **options):
    traced = trace(cls, example, (16, 32), axes)
    derivation = derive_for(traced.graph, ADAM)
    return traced, module_conformance(cls, example, traced, derivation, parameterize(derivation, ADAM), ADAM, **options)


def _assert_internals_measured_and_conform(traced, result, names):
    assert result.unobservable == []
    assert not [name for name in names if name in traced.unobservable]
    checks = measured(result["width"])
    assert {(q, name) for q in ("forward", "grad", "delta") for name in names} <= checks
    assert off([c for c in result["width"] if c.name in names], MODULE_SIZES) == []


def test_the_internals_of_a_fused_gqa_attention_are_measured_by_a_reference_path_and_conform():
    traced, result = _conformance(SharedHeadsAttention, SDPA_EXAMPLE, {"x": "BTF"}, seeds=MODULE_SEEDS)
    names = [SDPA + part for part in ("scores", "probs", "key_shared", "value_shared")]
    assert {name: traced.internal_nodes[name][1] for name in names} == {
        SDPA + "scores": SCORES, SDPA + "probs": PROBS, SDPA + "key_shared": KEY_SHARED,
        SDPA + "value_shared": VALUE_SHARED}
    _assert_internals_measured_and_conform(traced, result, names)
    checks = measured(result["width"])
    for name in ("key", "value"):
        for step in ("singletons", "canonical"):
            assert {(q, f"{SDPA}{name}_{step}") for q in ("forward", "grad", "delta")} <= checks


class SharedHeadsMatmulAttention(SharedHeadsAttention):
    """Attention as two broadcasting matmuls: one key / value head shared by every query head."""

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        probs = torch.softmax(q @ self.k(x)[:, None].transpose(-1, -2) * 8 ** -0.5, dim=-1)
        return self.out((probs @ self.v(x)[:, None]).transpose(1, 2).reshape(B, T, -1))


def test_the_broadcast_operands_of_a_matmul_attention_are_measured_by_a_reference_path_and_conform():
    traced, result = _conformance(SharedHeadsMatmulAttention, SDPA_EXAMPLE, {"x": "BTF"}, seeds=MODULE_SEEDS)
    names = ["matmul_key_shared", "matmul_1_value_shared"]
    assert {name: traced.internal_nodes[name][1] for name in names} == dict.fromkeys(names, OPERAND_SHARED)
    _assert_internals_measured_and_conform(traced, result, names)


class SubtractingMLP(BiaslessMLP):
    def __init__(self, width):
        super().__init__(width)
        self.mid = nn.Linear(width, width, bias=False)

    def forward(self, x):
        h = torch.relu(self.up(x))
        return self.down(torch.sub(h, self.mid(h), alpha=0.5))


def test_the_subtraction_reference_adds_the_negated_subtrahend():
    torch.manual_seed(0)
    a, b = torch.randn(3, 4), torch.randn(3, 4)
    for run, out, subtrahend in ((subtract, a - 2 * b, b), (reverse_subtract, b - 2 * a, a)):
        value, roles = run(a, b, alpha=2)
        torch.testing.assert_close(value, out)
        assert roles == {SUBTRAHEND: roles[SUBTRAHEND]} and torch.equal(roles[SUBTRAHEND], -2 * subtrahend)


def test_a_float_subtraction_is_measured_through_its_node_and_its_negated_subtrahend_and_conforms():
    """GA2-F-3: the module's FX nodes are the trace's (no inserted nodes), the negated subtrahend is measured on the
    subtraction's reference path, and every quantity conforms."""
    traced, result = _conformance(SubtractingMLP, EXAMPLE, {"x": "BF"}, seeds=MODULE_SEEDS)
    assert traced.internal_nodes == {"sub_scaled": ("sub", SUBTRAHEND)}
    _assert_internals_measured_and_conform(traced, result, ["sub_scaled"])
    assert expected_quantities(traced.graph) <= measured(result["width"])
    assert off(result["width"], MODULE_SIZES) == []


class HandRMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up, self.down = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        h = self.up(x)
        return self.down(h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight)


def test_a_hand_written_rms_norm_is_measured_on_the_canonical_graph_the_trace_recorded():
    """The trace renames the hand-written norm to one `rms_norm` node; the module measurement executes that graph."""
    traced, result = _conformance(HandRMSNorm, EXAMPLE, {"x": "BF"}, seeds=MODULE_SEEDS)
    norm = next(name for name, node in traced.tensor_nodes.items() if node == "rms_norm")
    assert {(q, norm) for q in ("forward", "grad", "delta")} <= measured(result["width"])
    assert off([c for c in result["width"] if c.name == norm], MODULE_SIZES) == []


class OffsetGain(nn.Module):
    """Gemma's RMS norm gain ``1 + w``, w zero at init."""

    def __init__(self, width):
        super().__init__()
        self.up, self.down = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return self.down(F.rms_norm(self.up(x), (self.up.out_features,)) * (1.0 + self.weight))


def test_a_class_zero_at_init_has_its_decay_listed_unchecked_and_the_others_measured():
    """A weight zero at init decays nothing in the first step, whatever its init rule (here the gain's offset is 1)."""
    traced, result = _conformance(OffsetGain, EXAMPLE, {"x": "BF"}, seeds=MODULE_SEEDS)
    assert result.unchecked["width"][("decay", "weight")] == "zero at init: the first step has no weight to decay"
    assert {c.name for c in result["width"] if c.quantity == "decay"} == {"up.weight", "down.weight"}


class ZeroBiasResidualMLP(nn.Module):
    """A residual ReLU MLP of fixed hidden width whose biases are zero at init (as `torch_bridge` initialises them)."""

    def __init__(self, width):
        super().__init__()
        self.stem, self.head = nn.Linear(16, width, bias=False), nn.Linear(width, 2, bias=False)
        self.up, self.down = nn.Linear(width, 16), nn.Linear(16, width)
        for bias in (self.up.bias, self.down.bias):
            nn.init.zeros_(bias)

    def forward(self, x):
        h = self.stem(x)
        return self.head(h + self.down(torch.relu(self.up(h))))


def test_rows_downstream_of_a_zero_init_bias_are_compared_at_their_first_pass_size():
    """The derivation reads a zero-init bias at its grown size (O(1) under Adam), above up's n^-1/2 output; the first
    pass, which the forward and gradient rows measure, has the bias zero: relu and down's output at n^-1/2, down's
    gradient (relu times its output gradient) at n^-3/2 (`onset.init_reading`)."""
    traced = trace(ZeroBiasResidualMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    first = init_reading(derivation)
    assert derivation.forward["relu"] == ONE
    assert first.forward["relu"] == first.forward["down.weight"] == Mono.of(width="-1/2")
    assert first.params["down.weight"].grad == Mono.of(width="-3/2")
    result = module_conformance(ZeroBiasResidualMLP, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=MODULE_SEEDS)
    rows = {("forward", "relu"): -0.5, ("forward", "down.weight"): -0.5, ("param", "down.weight"): -1.5}
    checks = [c for c in result["width"] if (c.quantity, c.name) in rows]
    assert {(c.quantity, c.name): c.engine for c in checks} == pytest.approx(rows)
    assert off(checks, MODULE_SIZES) == []


class FlooredLM(nn.Module):
    """Token embedding, a hidden width the builder floors (Llama's ``int(8 * width / 3)``), a head."""

    def __init__(self, width):
        super().__init__()
        self.emb, self.head = nn.Embedding(32, width), nn.Linear(width, 32, bias=False)
        self.up = nn.Linear(width, int(8 * width / 3), bias=False)
        self.down = nn.Linear(int(8 * width / 3), width, bias=False)

    def forward(self, idx):
        return self.head(self.down(torch.relu(self.up(self.emb(idx)))))


def test_use_counts_read_an_embeddings_ids_and_a_floored_dim_at_their_built_sizes(monkeypatch):
    """SOAP's counted uses are checked on the executed inputs: the embedding's ids as their one-hot encoding and the
    down projection's floored input at its built size (341 at width 128, not 4 * 85); one count off fires."""
    from tensor_engine import SOAP
    from tensor_engine import validate
    example = lambda model: (torch.randint(0, 32, (2, 8)),)  # noqa: E731
    traced = trace(FlooredLM, example, (32, 64), {"idx": "BT"})
    derivation = derive_for(traced.graph, SOAP)
    rules = parameterize(derivation, SOAP)
    assert {"emb.weight", "down.weight"} <= set(validate.counted_uses(derivation, SOAP, {}, first=False)[0])
    module_conformance(FlooredLM, example, traced, derivation, rules, SOAP, seeds=1)
    expected = validate._expected_uses
    monkeypatch.setattr(validate, "_expected_uses", lambda counted, ratios: {
        name: count + (name == "emb.weight") for name, count in expected(counted, ratios).items()})
    with pytest.raises(ValueError, match="emb.weight: use-count"):
        module_conformance(FlooredLM, example, traced, derivation, rules, SOAP, seeds=1)


class TrainingDropout(nn.Module):
    """``F.dropout(h, p, self.training)``: symbolic tracing bakes the mode in."""

    def __init__(self, width):
        super().__init__()
        self.up, self.down = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(F.dropout(torch.relu(self.up(x)), 0.5, self.training))


def test_the_steps_execute_the_forward_traced_in_training_mode(monkeypatch):
    """The probes run the eval-mode graph, the steps the training-mode one (its dropout active)."""
    from tensor_engine import validate
    modes = []
    recorder = validate._ModuleRecorder

    def spy(graph, *args, **kwargs):
        dropout = next(n for n in graph.graph.nodes if n.target is F.dropout)
        modes.append(node_argument(dropout, "training", 2))
        return recorder(graph, *args, **kwargs)
    monkeypatch.setattr(validate, "_ModuleRecorder", spy)
    _conformance(TrainingDropout, EXAMPLE, {"x": "BF"}, seeds=MODULE_SEEDS)
    assert True in modes and False in modes


class NormedMLP(BiaslessMLP):
    """A BatchNorm between the layers: running statistics a step moves, which a carrier loads as buffers."""

    def __init__(self, width):
        super().__init__(width)
        self.norm = nn.BatchNorm1d(width)

    def forward(self, x):
        return self.down(torch.relu(self.norm(self.up(x))))


class ShiftedMLP(BiaslessMLP):
    """A plain tensor attribute the forward adds: torch.export stores it on the traced model as a constant buffer."""

    def __init__(self, width):
        super().__init__(width)
        self.shift = torch.tensor(0.5)

    def forward(self, x):
        return self.down(torch.relu(self.up(x))) + self.shift


def _carrier(build, example=EXAMPLE, layouts=(("x", "BF"),), width=16, **options):
    """A `validate._Carrier` over ``build`` traced at ``width`` and twice it, with what `_fresh` sets a seed up from."""
    from tensor_engine import validate
    traced = trace(build, example, (width, 2 * width), dict(layouts), **options)
    d = derive_for(traced.graph, ADAM)
    base = build(width)
    layout = _node_layout(canonical_graph(base, example(base), use_export=traced.use_export)[0], traced.stack_outside)
    return SimpleNamespace(carrier=validate._Carrier(traced, layout[1]), build=build, example=example,
                           setup=(d, parameterize(d, ADAM)), width=2 * width)


def _fresh(case, seed) -> tuple:
    """Seed ``seed``'s build at the case's larger width and its inputs, set up as `_module_measured` sets it up."""
    from tensor_engine import validate
    torch.manual_seed(seed)
    return validate._initialised(case.build(case.width), case.example, case.carrier.traced, *case.setup,
                                 {"width": case.width}, "cpu", "gaussian")


def _carried(case, seed, edit=lambda model, inputs: inputs) -> tuple:
    """(the fresh build, the build measured, its eval graph, the inputs) of seed ``seed`` through the case's carrier,
    the build and its inputs first given to ``edit``."""
    fresh, inputs = _fresh(case, seed)
    inputs = edit(fresh, inputs)
    return (fresh, *case.carrier.graphs(fresh, inputs, f"seed {seed}")[:2], inputs)


def _run(graph, traced, inputs) -> list:
    """Every node's value and gradient and every parameter's gradient under a fixed cotangent on the output."""
    recorder = _ModuleRecorder(graph, traced)
    recorder.run(*inputs)
    (out,) = [recorder.values[node] for node in recorder.returned]
    (out * torch.linspace(-1, 1, out.numel()).reshape(out.shape)).sum().backward()
    return [*((name, x.detach(), x.grad) for name, x in recorder.values.items()),
            *((name, p.grad) for name, p in graph.named_parameters())]


def _as_fresh(case, seed, graph, inputs, edit=lambda model, inputs: inputs) -> bool:
    """Whether ``graph`` on ``inputs`` runs to the bit as seed ``seed``'s fresh build's own trace (``edit`` given),
    through a fresh carrier (`validate._Carrier.graphs`), on equal inputs."""
    from tensor_engine import validate
    alone, own_inputs = _fresh(case, seed)
    own_inputs = edit(alone, own_inputs)
    own_graph = validate._Carrier(case.carrier.traced, case.carrier.base_structure).graphs(alone, own_inputs, "")[1]
    if not all(torch.equal(x, y) for x, y in zip(inputs, own_inputs)):
        return False
    case.carrier.traced.hold_modes(alone.eval())
    found = _run(graph, case.carrier.traced, inputs)
    expected = _run(own_graph, case.carrier.traced, own_inputs)
    return [entry[0] for entry in found] == [entry[0] for entry in expected] and all(
        (x is None and y is None) or torch.equal(x, y) for a, b in zip(found, expected) for x, y in zip(a[1:], b[1:]))


@pytest.mark.parametrize("build, use_export", [(NormedMLP, False), (ShiftedMLP, True)], ids=["batch_norm", "export"])
def test_a_carried_seed_runs_as_its_fresh_trace(build, use_export):
    """`validate._Carrier`: a later seed runs on the first seed's build and graphs with its own parameters and buffers
    loaded over a step and a training pass (moved weights and running statistics, gradients left), as its fresh build's
    own trace to the bit; under torch.export the carrier also holds the constant buffer its trace stored."""
    case = _carrier(build, use_export=use_export)
    for seed in (0, 1):
        fresh, model, graph, inputs = _carried(case, seed)
        assert (model is fresh) == (seed == 0)
        assert _as_fresh(case, seed, graph, inputs)
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        model.train()(*inputs)
        case.carrier.traced.hold_modes(model.eval())     # as a measured seed leaves it


class GainedMLP(BiaslessMLP):
    """A forward reading a Python gain (FX bakes it into the trace as a literal) and a normalisation between the
    layers (a called module: its settings and running statistics are read when the graph runs)."""

    def __init__(self, width):
        super().__init__(width)
        self.norm, self.gain = nn.BatchNorm1d(width), 1.0

    def forward(self, x):
        return self.down(torch.relu(self.norm(self.up(x)))) * self.gain


def _gain(model, inputs):
    model.gain = 2.0
    return inputs


def _statistics(model, inputs):
    model.norm.running_var.fill_(2.0)
    return inputs


EDITS = {"literal": _gain, "buffer": _statistics,
         "module setting": lambda model, inputs: setattr(model.norm, "eps", 1e-3) or inputs,
         "none": lambda model, inputs: inputs}


@pytest.mark.parametrize("edit", [*EDITS, "carrier"])
def test_a_seed_is_carried_only_where_its_traces_and_what_they_read_are_the_carriers(edit):
    """Planted: seed 1 edited after seed 0 set the carrier up (a literal its trace bakes in, a buffer or a setting of a
    module its graph calls), or the carrier's module setting changed since its trace, traces and runs its own graphs;
    clean: an unedited seed is carried. Either way each seed runs as its fresh trace to the bit."""
    case = _carrier(GainedMLP)
    _carried(case, 0)
    if edit == "carrier":
        case.carrier.held.model.norm.eps = 1e-3
    fresh, model, graph, inputs = _carried(case, 1, EDITS.get(edit, EDITS["none"]))
    assert (model is fresh) == (edit != "none")
    assert _as_fresh(case, 1, graph, inputs, EDITS.get(edit, EDITS["none"]))
    if edit == "literal":       # the edited build carries the next edited seed; an unedited one traces its own
        assert [fresh is not model for fresh, model, *_ in (_carried(case, 2, _gain), _carried(case, 3),
                                                            _carried(case, 4))] == [True, False, True]


def test_a_carrier_whose_rewrites_draw_is_not_held_and_draws_as_two_fresh_traces():
    """Planted: rewriting the training graph runs its dropout, drawing random numbers (no carrier is held); each seed
    leaves the generators as its two fresh canonical traces do."""
    case = _carrier(TrainingDropout)
    for seed in (0, 1):
        fresh, inputs = _fresh(case, seed)
        alone = deepcopy(fresh)
        before = torch.get_rng_state()
        model = case.carrier.graphs(fresh, inputs, f"seed {seed}")[0]
        after = torch.get_rng_state()
        torch.set_rng_state(before)
        for mode in (False, True):
            case.carrier.traced.hold_modes(alone.train(mode))
            canonical_graph(alone, inputs)
        assert model is fresh and case.carrier.held is None and torch.equal(after, torch.get_rng_state())


class ParameterLiteral(nn.Module):
    """A forward reaching its weight's entries as a Python number: FX bakes each build's own into its trace."""

    def __init__(self, read):
        super().__init__()
        self.lin, self.read = nn.Linear(16, 16, bias=False), read

    def forward(self, x):
        return self.read(self.lin(x), list(self.parameters())[0])


LITERALS = {"float": lambda h, w: h * float(w.abs().sum()), "item": lambda h, w: h * w.abs().sum().item(),
            "argmax slice": lambda h, w: h[..., :int(w.abs().argmax()) % 16 + 1],
            "signed zero": lambda h, w: (h.abs() + 1) / float(w.detach().sum() * 0)}     # -0.0 at seed 0, 0.0 at 1


class Stateful(nn.Module):
    """Attributes `_deep_copy` refuses (a non-leaf tensor, a lock), the first read by the forward."""

    def __init__(self):
        super().__init__()
        self.lin, self.t, self.lock = nn.Linear(16, 16, bias=False), torch.ones(16, requires_grad=True) * 2, Lock()

    def forward(self, x):
        return self.lin(x) * self.t.detach().sum()


@pytest.mark.parametrize("name", [*LITERALS, "stateful"])
def test_a_trace_baking_in_a_parameter_value_is_not_carried(name):
    """Planted: a forward whose trace holds a value its weight computes (`LITERALS`) traces each seed's own; clean: a
    build holding uncopyable state is carried. Each seed runs as its fresh trace."""
    build = (lambda: ParameterLiteral(LITERALS[name])) if name in LITERALS else Stateful
    carrier = _stub(build, (torch.randn(3, 16),))
    for seed in (0, 1):
        torch.manual_seed(seed)
        fresh, inputs = build(), (torch.randn(3, 16),)
        model, graph, _ = carrier.graphs(fresh, inputs, f"seed {seed}")
        torch.manual_seed(seed)
        assert torch.equal(graph(*inputs), canonical_graph(build().eval(), inputs)[0](*inputs))
    assert (model is fresh) == (name in LITERALS)


class Direct(nn.Module):
    """Two maps, a weight fetched directly (`F.linear`), a gain read in training mode only and an unused parameter."""

    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False)
        self.w, self.unused, self.boost = nn.Parameter(torch.randn(16, 16)), nn.Parameter(torch.zeros(4)), 1.0

    def forward(self, x):
        h = F.linear(self.b(self.a(x)), self.w)
        return h * (self.boost if self.training else 1.0)


def _tie(model):
    model.b.weight = model.a.weight


def _restride(model):
    model.w = nn.Parameter(model.w.detach().t().contiguous().t())


def _hook(model):
    parametrize.register_parametrization(model.a, "weight", Scale(2.0, 0))


DIRECT_EDITS = {"tie": _tie, "requires_grad": lambda model: model.w.requires_grad_(False), "stride": _restride,
                "training trace": lambda model: setattr(model, "boost", 2.0), "setup multiplier": _hook,
                "none": lambda model: None}


@pytest.mark.parametrize("edit", [*DIRECT_EDITS, "carrier layout"])
def test_a_build_shared_laid_out_set_up_or_trained_otherwise_is_not_carried(edit):
    """Planted: seed 1 edited after seed 0 set the carrier up (two modules' weights tied, a directly fetched weight's
    grad flag or strides, a literal of the training trace, a setup multiplier of a called module), or the carrier's
    unused parameter reshaped since, traces and runs its own graphs; clean: an unedited seed is carried. Either way
    each seed's graphs run as its fresh traces."""
    carrier = _stub(Direct, (torch.randn(3, 16),))
    for seed in (0, 1):
        torch.manual_seed(seed)
        fresh, alone, inputs = Direct(), Direct(), (torch.randn(3, 16),)
        alone.load_state_dict(fresh.state_dict())
        if seed == 1:
            for build in (fresh, alone):
                DIRECT_EDITS.get(edit, DIRECT_EDITS["none"])(build)
            if edit == "carrier layout":
                carrier.held.model.unused = nn.Parameter(torch.zeros(5))
        model, *graphs = carrier.graphs(fresh, inputs, f"seed {seed}")
        for graph, training in zip(graphs, (False, True)):
            alone.train(training)
            assert torch.equal(graph(*inputs), canonical_graph(alone, inputs)[0](*inputs))
    assert (model is fresh) == (edit != "none")


def test_a_non_tensor_input_holds_no_carrier():
    """Planted: inputs without a signature (`frontend.input_signature`: a number, which a trace may bake in) hold no
    carrier; each seed traces its own."""
    carrier = _stub(Scaled, (torch.randn(3, 16), 2.0))
    for seed in (0, 1):
        fresh = Scaled()
        assert carrier.graphs(fresh, (torch.randn(3, 16), 2.0), f"seed {seed}")[0] is fresh
        assert carrier.held is None


class Scaled(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 16, bias=False)

    def forward(self, x, scale):
        return self.lin(x) * scale


class _Relu(nn.Module):
    def forward(self, x):
        return torch.relu(x)


class Placed(nn.Module):
    """A stack's one block, its output's activation made by a parameterless module inside the block or outside it: the
    same operations, at another layout position."""

    def __init__(self, inner):
        super().__init__()
        self.inp, self.layers, self.act, self.inner = nn.Linear(16, 16, bias=False), nn.ModuleList(
            [nn.Linear(16, 16, bias=False)]), _Relu(), inner
        self.layers[0].act = _Relu()

    def forward(self, x):
        h = self.layers[0](self.inp(x))
        return (self.layers[0].act if self.inner else self.act)(h)


def _stub(build, inputs, stacks=None):
    """A `validate._Carrier` over ``build()``'s layout without a trace (the stacks' members all inside)."""
    from tensor_engine import validate
    outside = {prefix: frozenset() for prefix in stacks or ()}
    return validate._Carrier(SimpleNamespace(use_export=False, stack_outside=outside, hold_modes=lambda model: None),
                             _node_layout(canonical_graph(build(), inputs)[0], outside)[1])


class Selected(nn.Module):
    """A map's rows selected by its input's sign, then normalised over them: an extent the input's values set."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 16, bias=False)

    def forward(self, x):
        h = self.lin(x)[x[:, 0] > 0]
        return h * torch.rsqrt((h ** 2).mean(dim=0, keepdim=True) + 1e-5)


def test_a_seed_whose_extents_its_input_values_set_differently_is_not_carried():
    """The norm's shape is the selected row count (`frontend._canonical_norms`). Planted: a seed selecting another
    count traces its own; clean: one selecting the carrier's count is carried. Each runs as its fresh trace."""
    carrier = _stub(Selected, (torch.ones(4, 16),))
    for seed, rows in ((0, 2), (1, 3), (2, 3)):
        torch.manual_seed(seed)
        fresh, inputs = Selected(), (torch.randn(4, 16),)
        inputs[0][:, 0] = torch.tensor([1.0] * rows + [-1.0] * (4 - rows))
        model, graph, _ = carrier.graphs(fresh, inputs, f"seed {seed}")
        torch.manual_seed(seed)
        assert torch.equal(graph(*inputs), canonical_graph(Selected().eval(), inputs)[0](*inputs))
        assert (model is fresh) == (seed < 2)


class Viewed(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 16, bias=False)

    def forward(self, x):
        return self.lin(x)


class Writing(nn.Module):
    """A forward writing into its input before reading it (`frontend.trace` refuses it; a carrier may still run it)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 16, bias=False)

    def forward(self, x):
        x.add_(1.0)
        return self.lin(x)


def test_a_forward_writing_its_input_leaves_the_given_inputs_as_they_were():
    """A trace, record or rewrite runs on its own copy of the inputs (`frontend.owned_inputs`): fresh and carried seeds
    leave them as given, and the carried graph runs as a fresh carrier's."""
    from tensor_engine import validate
    carrier = _stub(Writing, (torch.randn(3, 16),))
    for seed in (0, 1):
        torch.manual_seed(seed)
        fresh, given = Writing(), (torch.randn(3, 16),)
        kept = given[0].clone()
        model, graph, _ = carrier.graphs(fresh, given, f"seed {seed}")
        assert (model is fresh) == (seed == 0) and torch.equal(given[0], kept)
        torch.manual_seed(seed)
        alone = validate._Carrier(carrier.traced, carrier.base_structure).graphs(Writing(), (kept.clone(),), "")[1]
        assert torch.equal(graph(kept.clone()), alone(kept.clone()))


def test_a_record_form_tells_storages_apart_by_their_first_appearance():
    """`frontend.record_form` numbers storages as they first appear: planted, a pair of two storages each read again
    differs from a pair of one read twice; clean, renaming the storages leaves the form as it was."""
    from tensor_engine.frontend import record_form
    graph = torch.fx.Graph()
    for name in ("a", "b", "c"):
        graph.placeholder(name)
    graph.output(None)
    gm = torch.fx.GraphModule(nn.Module(), graph)
    one, two, three = torch.zeros(2), torch.zeros(2), torch.zeros(2)
    forms = [record_form(gm, {"a": (a, b), "b": a, "c": b}) for a, b in ((one, two), (one, one), (three, two))]
    assert forms[0] != forms[1] and forms[0] == forms[2]


class Convolved(nn.Module):
    """A convolution's module weight convolved functionally at a stride: refolded into the module where its stride is
    the module's."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, 4, 3, bias=False)

    def forward(self, x):
        return F.conv1d(x, self.conv.weight, None, 2)


def test_a_seed_whose_consulted_module_differs_is_not_carried():
    """`frontend._refold_convolutions` reads the convolution module a functional call's weight belongs to, which the
    graph does not call (`frontend.CONSULTED`). Planted: a seed whose module's stride makes the call its own is traced
    afresh (and refolded: another layout); clean: an unedited seed is carried."""
    carrier = _stub(Convolved, (torch.randn(2, 4, 9),))
    for seed, stride in ((0, (1,)), (1, (1,)), (2, (2,))):
        torch.manual_seed(seed)
        fresh, inputs = Convolved(), (torch.randn(2, 4, 9),)
        fresh.conv.stride = stride
        if seed < 2:
            assert (carrier.graphs(fresh, inputs, f"seed {seed}")[0] is fresh) == (seed == 0)
        else:
            with pytest.raises(UnsupportedMeasurementError, match="do not correspond"):
                carrier.graphs(fresh, inputs, f"seed {seed}")


class Sized(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 16, bias=False)

    def forward(self, x, size):
        return self.lin(x) * size.numel()


def test_a_size_input_reaches_the_forward_as_a_size():
    """`frontend.owned_inputs` copies tensors only: a ``torch.Size`` input stays one through the trace and records (no
    carrier is held: it has no input signature), and the graph runs as the forward."""
    inputs = (torch.randn(3, 16), torch.Size([2, 4]))
    carrier = _stub(Sized, inputs)
    fresh = Sized()
    model, graph, _ = carrier.graphs(fresh, inputs, "seed 0")
    assert model is fresh and carrier.held is None and torch.equal(graph(*inputs), fresh(*inputs))


def test_owned_inputs_keep_the_module_s_tensors_and_copy_the_others_alike():
    """`frontend.owned_inputs`: the module's own parameter stays itself; another parameter is copied as a parameter
    with its grad flag (under no_grad too), and two views of one storage stay views of one copy."""
    from tensor_engine.frontend import owned_inputs
    module, other, base = nn.Linear(2, 2), nn.Parameter(torch.ones(2)), torch.arange(4.0)
    with torch.no_grad():
        own, copied, first, second = owned_inputs((module.weight, other, base[:2], base[1:]), module)
    assert own is module.weight and type(copied) is nn.Parameter and copied.requires_grad
    assert copied.data_ptr() != other.data_ptr() and torch.equal(copied, other)
    first.add_(1.0)
    assert second[0] == 2.0 and torch.equal(base, torch.arange(4.0))


class Clamped(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(4, 2)

    def forward(self, ids):
        return self.table(ids.clamp_(max=1))


def test_a_float64_record_leaves_an_integer_input_it_writes_as_given():
    """`frontend._exact_record` runs on owned inputs (copied before its float64 mode, in their own dtype)."""
    from tensor_engine.frontend import _exact_record
    ids = torch.tensor([0, 3])
    gm = torch.fx.symbolic_trace(Clamped())
    values = _exact_record(gm, (ids,))
    assert ids.tolist() == [0, 3] and values["clamp_"].tolist() == [0, 1]


def _forms_of_a_dropped_model():
    """(a weak reference to a model, the `trace_form` of a graph whose call takes the model, with the model and graph
    dropped, and two of the same graph built on a live model)."""
    import gc

    model = Viewed()
    dropped, held = weakref.ref(model), _call_form(model)
    del model
    gc.collect()
    live = Viewed()
    return dropped, held, (_call_form(live), _call_form(live))


def _call_form(argument):
    """The `trace_form` of a graph calling a function on ``argument``."""
    from tensor_engine.frontend import trace_form

    graph = torch.fx.Graph()
    graph.output(graph.call_function(callable, (argument,)))
    return trace_form(SimpleNamespace(graph=graph))


def test_a_trace_form_holds_no_model_alive():
    """`frontend.trace_form` compares an argument object by identity without holding it (`frontend._Same`): a carried
    or passed form keeps no seed's model alive, a form of it then equals no other nor itself (`same_form`), and one of
    a live object equals itself."""
    from tensor_engine.frontend import same_form

    dropped, held, (first, again) = _forms_of_a_dropped_model()
    assert dropped() is None and held != first and not same_form(held, held) and same_form(first, again)


def test_two_collected_objects_of_one_id_compare_unequal():
    """A form's collected argument equals nothing, not even one of another collected object that had its id."""
    import gc

    from tensor_engine.frontend import _Same

    objects = [Viewed(), Viewed()]
    one, other = map(_Same, objects)
    del objects
    gc.collect()
    other.id = one.id
    assert one != other


def test_an_argument_that_cannot_be_weakly_referenced_is_compared_by_identity():
    """A descriptor or a range (no weak reference) is held, so forms of it equal each other; distinct ones differ."""
    from tensor_engine.frontend import same_form

    shape, steps = torch.Tensor.shape, range(3)
    assert same_form(_call_form(shape), _call_form(shape)) and same_form(_call_form(steps), _call_form(steps))
    assert _call_form(steps) != _call_form(range(3))


def test_tensors_of_distinct_classes_sharing_a_name_differ_in_signature():
    """`frontend.input_signature` reads a tensor's class itself, not its name."""
    from tensor_engine.frontend import input_signature

    def subclass():
        class Tensor(torch.Tensor):
            pass
        return Tensor
    x = torch.zeros(2)
    assert input_signature((x.as_subclass(subclass()),)) != input_signature((x.as_subclass(subclass()),))


def test_an_input_sharing_a_parameter_storage_holds_no_carrier():
    """Planted: an input viewing the model's weight (a load into the carrier would part them) holds no carrier; clean:
    a copy of it is carried."""
    carrier = _stub(Viewed, (torch.randn(3, 16),))
    for shared in (True, False):
        carrier.held = None
        for seed in (0, 1):
            torch.manual_seed(seed)
            fresh = Viewed()
            x = fresh.lin.weight.detach()[:3]
            model = carrier.graphs(fresh, (x if shared else x.clone(),), f"seed {seed}")[0]
        assert (model is fresh) == shared


def test_a_seed_whose_operations_run_in_another_module_is_not_carried():
    """Planted: seed 1 makes the same operations in a module outside the stack (another `nn_module_stack`), so it is
    traced itself and its layout refused, not carried onto the carrier's; clean: seed 2, as the carrier, is carried."""
    inputs = (torch.randn(3, 16),)
    carrier = _stub(lambda: Placed(True), inputs, ["layers"])
    carrier.graphs(Placed(True), inputs, "seed 0")
    with pytest.raises(UnsupportedMeasurementError, match="node positions differ"):
        carrier.graphs(Placed(False), inputs, "seed 1")
    fresh = Placed(True)
    assert carrier.graphs(fresh, inputs, "seed 2")[0] is not fresh


OPAQUE = {"gain": 1.0}


def _opaque(h):
    return h * OPAQUE["gain"]


torch.fx.wrap("_opaque")


class Opaque(nn.Module):
    """A forward calling a wrapped function of the user's, which the trace calls without reading what it reads."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 16, bias=False)

    def forward(self, x):
        return _opaque(self.lin(x))


def test_a_seed_whose_opaque_function_reads_other_state_is_not_carried(monkeypatch):
    """Planted: a global the wrapped function reads changes before seed 1, which traces and runs its own graphs; clean:
    seed 2, as seed 1, is carried. Each runs as its fresh trace."""
    inputs = (torch.randn(3, 16),)
    carrier = _stub(Opaque, inputs)
    for seed in (0, 1, 2):
        if seed == 1:
            monkeypatch.setitem(OPAQUE, "gain", 2.0)
        torch.manual_seed(seed)
        fresh, alone = Opaque(), Opaque()
        alone.load_state_dict(fresh.state_dict())
        model, graph, _ = carrier.graphs(fresh, inputs, f"seed {seed}")
        assert (model is fresh) == (seed < 2)
        assert torch.equal(graph(*inputs), canonical_graph(alone.eval(), inputs)[0](*inputs))


class CastMLP(BiaslessMLP):
    """Two inputs, cast to the weights' dtype: builds that trace alike for each input's dtype, grad flag and aliasing."""

    def forward(self, x, y):
        return self.down(torch.relu(self.up(x.float()) + self.up(y.float())))


@pytest.mark.parametrize("variant", ["same", "dtype", "requires_grad", "aliased", "strided"])
def test_a_carrier_is_reused_only_for_inputs_of_its_signature(variant):
    """Seed 1's inputs changed after seed 0 set the carrier up: carried only unchanged (clean), traced for itself at
    another dtype, grad flag, aliasing or layout (planted: a trace may read each), and as its fresh trace either way."""
    edit = {"same": lambda x, y: (x, y), "dtype": lambda x, y: (x.double(), y),
            "requires_grad": lambda x, y: (x.requires_grad_(), y), "aliased": lambda x, y: (x, x),
            "strided": lambda x, y: (x.t().contiguous().t(), y)}[variant]
    pair = lambda model: (torch.randn(8, 16), torch.randn(8, 16))  # noqa: E731
    case = _carrier(CastMLP, pair, (("x", "BF"), ("y", "BF")))
    _carried(case, 0)
    fresh, model, graph, inputs = _carried(case, 1, lambda model, inputs: edit(*inputs))
    assert (model is fresh) == (variant != "same")
    assert _as_fresh(case, 1, graph, inputs, lambda model, inputs: edit(*inputs))


def test_a_top_k_dispatch_decided_on_its_scores_is_not_carried():
    """DeepSeek-V3's grouped selection: the dispatch rewrite drops the group mask on its recorded value, which the
    router computes, so the graph is noted (`fx_ops.decided_on`) and each seed traces its own."""
    from tensor_engine.fx_ops import VARYING_READS
    from tests.test_frontend_moe import TOKENS, _MoE
    case = _carrier(partial(_MoE, variant="grouped"), TOKENS, (("tokens", "BT"),), width=8)
    fresh, model, graph, _ = _carried(case, 0)
    assert graph.meta[VARYING_READS] and case.carrier.held is None
    fresh, model = _carried(case, 1)[:2]
    assert model is fresh


class _Decided(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.register_buffer("table", torch.ones(4))

    def forward(self, x):
        return self.lin(x) + x.sum() + x.size(0) + self.table


def test_a_rewrite_deciding_on_an_input_or_parameter_value_is_noted():
    """`fx_ops.decided_on` notes a value an input or a module's parameters compute (planted: what a carried graph may
    not rest on), not a shape read or a buffer the graph loads (clean: a carrier's state holds its entries)."""
    from tensor_engine.fx_ops import VARYING_READS, Recorded, decided_on
    gm = torch.fx.symbolic_trace(_Decided())
    nodes = {node.name: node for node in gm.graph.nodes}
    assert nodes["table"].op == "get_attr" and nodes["table"].target in dict(gm.named_buffers())
    record = Recorded(dict.fromkeys(nodes))
    for name in ("lin", "sum_1", "size", "table"):
        decided_on(nodes[name], record)
    assert gm.meta[VARYING_READS] == {"lin", "sum_1"}


class _ValueRead(nn.Module):
    """A top-k whose axis or count, or an arange whose length, its input's entries compute (``site``)."""

    def __init__(self, site):
        super().__init__()
        self.w, self.site = nn.Parameter(torch.ones(4, 4)), site

    def forward(self, x):
        n = x.sum().mul(0).long().item()        # zero, from the input's entries
        if self.site == "slot arange":
            return torch.where(x > 0, x, torch.arange(n + 4))
        h = F.linear(x, self.w)
        return torch.topk(h, 1, dim=n + 1) if self.site == "selection axis" else torch.topk(h, n + 1)


def _selection_axis(gm, record, node):
    from tensor_engine.topk_dispatch import off_members
    off_members(node, record)


def _top_k_count(gm, record, node):
    from tensor_engine.topk_dispatch import _Region
    _Region.number(SimpleNamespace(record=record), node, 1, "k")


def _slot_arange(gm, record, node):
    from tensor_engine.topk_dispatch import SLOT, Slots, _Region
    region = SimpleNamespace(record=record, values={}, slots=4, index=lambda node, index: Slots(SLOT),
                             reject=lambda node, reason: FrontendError(reason))
    with pytest.raises(FrontendError, match="fresh one"):
        _Region.scatter(region, node)


@pytest.mark.parametrize("site, read, noted", [("selection axis", _selection_axis, "add"),
                                               ("top-k count", _top_k_count, "add"),
                                               ("slot arange", _slot_arange, "arange")],
                         ids=["selection axis", "top-k count", "slot arange"])
def test_a_top_k_dispatch_reading_a_value_its_input_computes_notes_it(site, read, noted):
    """`topk_dispatch` reads each value it decides on through `fx_ops.decided_on`: one the input computes is noted,
    so no carrier holds the graph rewritten on it."""
    from tensor_engine.frontend import _record
    from tensor_engine.fx_ops import VARYING_READS, Recorded
    gm = torch.fx.symbolic_trace(_ValueRead(site))
    record = Recorded(_record(gm, (torch.ones(2, 4) if site != "slot arange" else torch.ones(4),)))
    (node,) = [n for n in gm.graph.nodes if n.target in (torch.topk, torch.where)]
    read(gm, record, node)
    assert gm.meta[VARYING_READS] == {noted}


def _evasions(record):
    """Reads of a recorded value past `fx_ops.decided_on`: aliased, by iteration, under another name, by a callee."""
    alias = record
    yield lambda: alias["k"][0, 0].item()
    yield lambda: next(iter(record.values())).sum().item()
    yield lambda: [bool(value.any()) for _, value in record.items()]
    yield lambda: (lambda values: float(values.get("k")[0, 0]))(record)


def test_a_rewrite_reads_a_recorded_value_only_through_decided_on():
    """A rewrite's record (`fx_ops.Recorded`) gives each tensor's metadata and storages, and its entries only through
    `decided_on`, which notes what a carrier may not rest on. Planted: each evasion reads no entry; clean: the
    metadata, storages and `decided_on`'s value are the recorded tensor's."""
    from tensor_engine.fx_ops import Recorded, decided_on, storages
    gm = torch.fx.symbolic_trace(_Relu())
    value = torch.arange(6.0).reshape(2, 3).t()
    record = Recorded({"k": value, "x": value})
    for read in _evasions(record):
        with pytest.raises(RuntimeError, match="cannot be called on meta tensors"):
            read()
    held = record["k"]
    assert (held.shape, held.stride(), held.dtype, held.is_meta) == (value.shape, value.stride(), value.dtype, True)
    assert record.held("k") == storages(value)
    (x, *_) = gm.graph.nodes
    assert decided_on(x, record) is value


class UnitBiased(nn.Module):
    """Biased linear layers over tokens: under the unit gauge each weight's multiplier is a parametrization."""

    def __init__(self, width):
        super().__init__()
        self.up, self.down = nn.Linear(16, width), nn.Linear(width, 8)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


def test_a_unit_gauge_biased_linear_is_measured_through_its_parametrized_weight():
    """The unit gauge stores unit entries and puts each use's multiplier on its weight as a parametrization: the fused
    bias's reference reads the weight as the forward does (scaled, float64 in its check), and every pass conforms."""
    from tensor_engine.geometry import PRESETS
    unit = PRESETS["unit"]
    example = lambda model: (torch.randn(2, 4, 16),)  # noqa: E731
    traced = trace(UnitBiased, example, (16, 32), {"x": "BTF"})
    derivation = derive_for(traced.graph, unit.optimizer)
    rules = parameterize(derivation, unit.optimizer, unit.gauge)
    assert any(rule.unit and rule.multiplier != Mono() for rule in rules.values())
    result = module_conformance(UnitBiased, example, traced, derivation, rules, unit.optimizer, seeds=MODULE_SEEDS,
                                seq_len=4)
    assert traced.internal_nodes["up.weight"] == ("up", UNBIASED)
    assert ("forward", "up.weight") in measured(result["width"])
    assert off([c for c in result["width"] if c.quantity in ("forward", "delta")], MODULE_SIZES) == []


class ModeSwapped(nn.Module):
    """Two same-shaped projections summed in another order per mode: the sum is the same, the node order is not."""

    def __init__(self, width):
        super().__init__()
        self.inp, self.p, self.r = nn.Linear(16, width), nn.Linear(width, width), nn.Linear(width, width)
        self.out = nn.Linear(width, 8)

    def forward(self, x):
        h = self.inp(x)
        return self.out(h + self.p(h) + self.r(h) if self.training else h + self.r(h) + self.p(h))


def test_a_graph_whose_nodes_swap_between_modes_is_refused():
    """Positions are ordinal: the eval graph reading r where the trace read p would put p's checks on r's tensor."""
    with pytest.raises(UnsupportedMeasurementError, match="do not correspond to the traced build"):
        _conformance(ModeSwapped, EXAMPLE, {"x": "BF"}, seeds=2)


def test_the_canonical_graph_leaves_running_statistics_as_they_were():
    model = nn.Sequential(nn.Linear(16, 8), nn.BatchNorm1d(8)).train()
    before = [b.clone() for b in model.buffers()]
    canonical_graph(model, (torch.randn(4, 16),))
    assert all(torch.equal(b, saved) for b, saved in zip(model.buffers(), before))


def test_a_class_probe_that_moves_nothing_reads_exactly_zero(monkeypatch):
    """Every class probe reads both sides on one path (a fused SDPA through its float32 reference, which differs from
    the kernel in the last bits): a step that moves nothing changes nothing, to the last bit."""
    from tensor_engine import validate
    found, probed = [], validate._class_changes
    monkeypatch.setattr(EngineOptimizer, "step", lambda self: None)
    monkeypatch.setattr(validate, "_class_changes", lambda *a: found.append(probed(*a)) or found[-1])
    with pytest.raises(ValueError, match=r"damped statistics measured for \[\]"):     # a step that adds no eps
        _conformance(SharedHeadsAttention, SDPA_EXAMPLE, {"x": "BTF"}, seeds=2)
    assert found and all(value == 0 for changes, *_ in found for value in changes.values())


class BiasedMLP(nn.Module):
    """Biased nn.Linear, nn.LayerNorm and F.linear: each lowers to its op then a bias, in one FX node."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width)
        self.norm = nn.LayerNorm(width)
        self.mid = nn.Parameter(torch.randn(width, width) / width ** 0.5)
        self.mid_bias = nn.Parameter(torch.zeros(width))
        self.down = nn.Linear(width, 8)

    def forward(self, x):
        h = self.norm(torch.relu(self.up(x)))
        return self.down(torch.relu(F.linear(h, self.mid, self.mid_bias)))


BIASED_INTERNALS = {"up.weight": ("up", UNBIASED), "norm.weight": ("norm", UNBIASED), "mid": ("linear", UNBIASED),
                    "down.weight": ("down", UNBIASED)}


def test_the_pre_bias_tensors_of_biased_ops_are_measured_by_a_reference_path_and_conform():
    traced, result = _conformance(BiasedMLP, EXAMPLE, {"x": "BF"}, seeds=powered_seeds(17))  # norm.weight's damped row
    assert traced.internal_nodes == BIASED_INTERNALS
    _assert_internals_measured_and_conform(traced, result, list(BIASED_INTERNALS))
    assert expected_quantities(traced.graph) <= measured(result["width"])


def test_the_recorded_pre_bias_tensor_of_a_biased_linear_is_its_matrix_product():
    traced = trace(BiasedMLP, EXAMPLE, (16, 32), {"x": "BF"})
    model = BiasedMLP(16)
    inputs = EXAMPLE(model)
    graph = canonical_graph(model, inputs)[0]
    positions = _node_positions(graph, traced.stack_outside)
    recorder = _ModuleRecorder(graph, traced,
                               frozenset(positions[node] for node, _ in traced.internal_nodes.values()))
    recorder.run(*inputs)
    unbiased = inputs[0] @ model.up.weight.T
    torch.testing.assert_close(recorder.values["up", UNBIASED], unbiased)
    torch.testing.assert_close(recorder.values["up"], unbiased + model.up.bias)


class NormalisedConvolution(nn.Module):
    """Biased convolutions (one grouped), a GroupNorm and a BatchNorm, in training (batch statistics) or eval mode."""

    def __init__(self, width, training=True):
        super().__init__()
        self.a = nn.Conv2d(3, width, 3, padding=1)
        self.gn = nn.GroupNorm(4, width)
        self.b = nn.Conv2d(width, width, 3, padding=1, groups=4)
        self.bn = nn.BatchNorm2d(width)
        self.head = nn.Conv2d(width, 4, 1)
        self.bn.train(training)

    def forward(self, x):
        return self.head(torch.relu(self.bn(self.b(torch.relu(self.gn(self.a(x)))))))


@pytest.mark.parametrize("training, bn_unbiased", [(True, "bn.weight"), (False, "bn_gain")], ids=["batch", "running"])
def test_the_pre_bias_tensors_of_biased_convolutions_and_channel_norms_are_measured_by_a_reference_path(
        training, bn_unbiased):
    """A grouped convolution's grouped and merged tensors are both its convolution before the bias. Running statistics'
    shift and scale before the gain have no reference path (allowed unobservable)."""
    build = partial(NormalisedConvolution, training=training)
    traced, result = _conformance(build, lambda model: (torch.randn(4, 3, 6, 6),), {"x": "BCHW"}, seeds=1,
                                  allow_unobservable=True)
    internal = {name: (name.split(".")[0].split("_")[0], UNBIASED)
                for name in ("a.weight", "gn.weight", "b.weight", "b_merge_groups", bn_unbiased, "head.weight")}
    assert traced.internal_nodes == internal
    assert not {u.name for u in result.unobservable} & internal.keys()
    assert {(q, name) for q in ("forward", "grad", "delta") for name in internal} <= measured(result["width"])


class UnfoldedConvolution(nn.Module):
    """A convolution's 2 x 2 windows gathered by nn.Unfold (channels and taps packed into one axis), then a linear map."""

    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.unfold = nn.Unfold(2, stride=2)
        self.head = nn.Linear(4 * width, 4, bias=False)

    def forward(self, x):
        return self.head(self.unfold(self.conv(x)).transpose(1, 2))


def test_a_packed_feature_axis_is_no_position_axis_of_the_executed_extents():
    """The unfold gather's packed (channel, tap) axis is a feature axis: its extents are compared over its windows and
    the module measured, not refused."""
    traced, result = _conformance(UnfoldedConvolution, lambda model: (torch.randn(4, 3, 4, 4),), {"x": "BCHW"},
                                  seeds=1, ratios=(1, 2, 4))
    assert {(q, name) for q in ("forward", "grad", "delta") for name in ("conv.weight", "head.weight")} <= measured(
        result["width"])
    refuted, compared, unexecuted = executed_extents(traced)
    gather = next(op.output.name for op in traced.graph.ops if op.kind == "unfold")
    assert (refuted, gather in compared, unexecuted) == ([], True, None)


def test_executed_extents_say_why_they_compared_nothing():
    class Perceptron(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.hidden, self.out = nn.Linear(3, width), nn.Linear(width, 4)

        def forward(self, x):
            return self.out(self.hidden(x))

    traced = trace(Perceptron, lambda _: (torch.randn(2, 3),), (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert executed_extents(traced) == ([], frozenset(), "no tensor's extent is derived at the executed sizes")


def test_a_batch_norm_reference_path_updates_the_running_statistics_once():
    """As the module's own call does; the float64 check runs on copies."""
    traced = trace(NormalisedConvolution, lambda model: (torch.randn(4, 3, 6, 6),), (16, 32), {"x": "BCHW"})
    model = NormalisedConvolution(16)
    inputs = (torch.randn(4, 3, 6, 6),)
    graph = canonical_graph(model, inputs)[0]       # its record pass updates them too, before the copy
    expected = deepcopy(model.bn)
    expected(model.b(torch.relu(model.gn(model.a(inputs[0])))))
    positions = _node_positions(graph, traced.stack_outside)
    _ModuleRecorder(graph, traced,
                    frozenset(positions[node] for node, _ in traced.internal_nodes.values())).run(*inputs)
    for name, buffer in expected.named_buffers():
        torch.testing.assert_close(model.bn.get_buffer(name), buffer, msg=lambda m, name=name: f"{name}: {m}")


def test_a_module_reference_path_that_differs_from_the_module_fails(monkeypatch):
    key = ("call_module", nn.Linear)

    def perturbed(module, input, weight, bias=None):
        out, internals = linear(input, weight, bias)
        return out * (1 + 1e-5), internals              # far below training noise, far above float64 rounding

    monkeypatch.setitem(REFERENCES, key, replace(REFERENCES[key], run=perturbed))
    with pytest.raises(AssertionError, match="up: the reference path's value differs from the fused op's"):
        _conformance(BiasedMLP, EXAMPLE, {"x": "BF"}, seeds=1)


class DroppedAttention(SharedHeadsAttention):
    """SDPA with attention dropout: its random mask has no reference path."""

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, self.k(x)[:, None], self.v(x)[:, None], dropout_p=0.1, is_causal=True,
                                           enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


def test_a_fused_sdpa_with_dropout_keeps_its_internals_unobservable():
    # check=False disables the whole graph-equals-model check for this model (there is no narrower opt-out): that check
    # compares the engine's graph with the module's outputs, and cannot replay the fused op's random draws
    traced = trace(DroppedAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"}, check=False)
    assert traced.internal_nodes == {}
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    with pytest.raises(UnsupportedMeasurementError, match="scaled_dot_product_attention_(scores|probs)"):
        module_conformance(DroppedAttention, SDPA_EXAMPLE, traced, derivation, rules, ADAM, seeds=1)
    result = module_conformance(DroppedAttention, SDPA_EXAMPLE, traced, derivation, rules, ADAM, seeds=1,
                                allow_unobservable=True)
    listed = {(u.quantity, u.name) for u in result.unobservable}
    assert listed == {(q, SDPA + part) for q in ("forward", "grad", "delta") for part in ("scores", "probs", "probs_drop")
                      } | {("grad", SDPA + "key_shared"), ("grad", SDPA + "value_shared")}
    assert {u.op for u in result.unobservable} == {"contract", "softmax", "dropout", "expand"}
    assert all("dropout mask" in u.reason for u in result.unobservable if u.op != "expand")
    assert not measured(result["width"]) & listed


SDPA_KEY = ("call_function", F.scaled_dot_product_attention)


def _wrong_reference_on_check(monkeypatch, wrong, index):
    """Run ``wrong`` instead of the SDPA reference in its ``index``-th float64 equality check (every measured pass runs
    one: probe, step, after-step); the list of checks run so far is returned."""
    checks = []

    def reference(query, *args, **kwargs):
        if query.dtype != torch.float64:
            return sdpa(query, *args, **kwargs)
        checks.append(None)
        return (wrong if len(checks) - 1 == index else sdpa)(query, *args, **kwargs)

    monkeypatch.setitem(REFERENCES, SDPA_KEY, replace(REFERENCES[SDPA_KEY], run=reference))
    return checks


@pytest.fixture(scope="module")
def sdpa_case():
    traced = trace(SharedHeadsAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


def _sdpa_conformance(case, *, seeds):
    return module_conformance(SharedHeadsAttention, SDPA_EXAMPLE, *case, ADAM, seeds=seeds)


@pytest.mark.parametrize("index", [0, 1, 2], ids=["probe", "step", "after-step"])
def test_a_reference_path_that_differs_from_the_fused_op_fails_every_measured_pass(monkeypatch, sdpa_case, index):
    def perturbed(*args, **kwargs):
        out, internals = sdpa(*args, **kwargs)
        return out * (1 + 1e-5), internals              # far below training noise, far above float64 rounding

    checks = _wrong_reference_on_check(monkeypatch, perturbed, index)
    with pytest.raises(AssertionError, match="reference path's value differs from the fused op's"):
        _sdpa_conformance(sdpa_case, seeds=1)
    assert len(checks) == index + 1                     # the earlier passes' checks ran and passed


def test_a_reference_path_with_the_fused_ops_value_but_another_gradient_fails(monkeypatch, sdpa_case):
    def key_without_gradient(query, key, *args, **kwargs):
        return sdpa(query, key.detach(), *args, **kwargs)

    _wrong_reference_on_check(monkeypatch, key_without_gradient, 0)
    with pytest.raises(AssertionError, match="vector-Jacobian product differs"):
        _sdpa_conformance(sdpa_case, seeds=1)


def test_every_measured_pass_runs_one_reference_check_per_attention_node(monkeypatch, sdpa_case):
    """Per ratio and seed: probe, step and after, and the class probes on the same path (`_class_changes`: a baseline,
    each stepped class's step and its decay)."""
    checks = _wrong_reference_on_check(monkeypatch, sdpa, 0)
    _sdpa_conformance(sdpa_case, seeds=2)
    stepped = [rule for rule in sdpa_case[2].values() if rule.lr is not None]
    probes = 1 + len(stepped) + sum(rule.weight_decay is not None and rule.init_std is not None for rule in stepped)
    assert len(checks) == 3 * 2 * (3 + probes)          # ratios x seeds x passes


class WindowAttention(SharedHeadsAttention):
    """SDPA with a fixed sliding-window mask (3 keys), a custom scale and one shared key / value head."""

    def __init__(self, width):
        super().__init__(width)
        offset = torch.arange(6)[:, None] - torch.arange(6)[None, :]
        self.register_buffer("window", (offset >= 0) & (offset < 3))

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, self.k(x)[:, None], self.v(x)[:, None], attn_mask=self.window,
                                           scale=0.3, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


def _recorded_sdpa(cls):
    """The traced module, and its recorder after one run on the reference path with the node reading the operands."""
    traced = trace(cls, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    model = cls(16)
    inputs = SDPA_EXAMPLE(model)
    graph = canonical_graph(model, inputs)[0]
    positions = _node_positions(graph, traced.stack_outside)
    recorder = _ModuleRecorder(graph, traced,
                               frozenset(positions[node] for node, _ in traced.internal_nodes.values()))
    recorder.run(*inputs)
    node = next(n for n in recorder.module.graph.nodes if n.target is F.scaled_dot_product_attention)
    return traced, recorder, node


@pytest.mark.parametrize("cls, scale, visible", [
    (SharedHeadsAttention, 8 ** -0.5, torch.ones(6, 6, dtype=torch.bool).tril()),
    (WindowAttention, 0.3, (torch.arange(6)[:, None] - torch.arange(6)[None, :]).lt(3).logical_and(
        torch.ones(6, 6, dtype=torch.bool).tril())),
], ids=["causal", "window"])
def test_the_recorded_roles_are_the_attention_tensors_of_the_engine_graph(cls, scale, visible):
    """Scores are scaled and unmasked, masked has -inf where hidden, probs their softmax, the copies are repeated heads."""
    _, recorder, node = _recorded_sdpa(cls)
    q, k, v = (recorder.values[arg.name] for arg in node.args[:3])
    heads = q.shape[1]
    k, v = k.expand(-1, heads, -1, -1), v.expand(-1, heads, -1, -1)
    scores = torch.einsum("bhtd,bhsd->bhts", q, k) * scale
    masked = scores.masked_fill(~visible, -torch.inf)
    probs = torch.softmax(masked, dim=-1)
    expected = {SCORES: scores, MASKED: masked, PROBS: probs, KEY_SHARED: k, VALUE_SHARED: v}
    for role, want in expected.items():
        torch.testing.assert_close(recorder.values[node.name, role], want, msg=lambda m, role=role: f"{role}: {m}")
    torch.testing.assert_close(recorder.values[node.name], torch.einsum("bhts,bhsd->bhtd", probs, v))


def test_a_fixed_window_mask_of_a_fused_sdpa_is_measured_and_conforms():
    # 12: the key_shared gradient's seed SE (0.11 at 10, the loss's random cotangent) needs ~12 for MODULE_SIZES
    traced, result = _conformance(WindowAttention, SDPA_EXAMPLE, {"x": "BTF"}, seeds=12)
    names = [SDPA + part for part in ("scores", "mask", "probs", "key_shared", "value_shared")]
    assert [traced.internal_nodes[name][1] for name in names] == [SCORES, MASKED, PROBS, KEY_SHARED, VALUE_SHARED]
    _assert_internals_measured_and_conform(traced, result, names)


class MatmulNamedAttention(nn.Module):
    """An nn.MultiheadAttention whose attribute name is the registered method name ``matmul``."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.matmul = nn.MultiheadAttention(width, width // 8, bias=False, batch_first=True)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        h = self.up(x)
        return self.down(self.matmul(h, h, h, need_weights=False)[0])


def test_a_module_attribute_named_like_a_reference_op_has_no_reference_path():
    traced = trace(MatmulNamedAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    assert traced.internal_nodes == {}
    assert {traced.unobservable["forward", "matmul_scores"], traced.unobservable["forward", "matmul_probs"]} == {
        "internal to the fused attention matmul"}
    derivation = derive_for(traced.graph, ADAM)     # its sliced projection's row-block step is the optimizer's
    with pytest.raises(UnsupportedMeasurementError, match="module measurement missing"):    # not a TypeError
        module_conformance(MatmulNamedAttention, SDPA_EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                           seeds=1)


class SharedKeyTwice(SharedHeadsAttention):
    """The shared key is read by two attention calls: its node's gradient sums two consumers."""

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        k = self.k(x)[:, None]
        y = F.scaled_dot_product_attention(q, k, self.v(x)[:, None], is_causal=True, enable_gqa=True)
        y = y + F.scaled_dot_product_attention(q, k, k, is_causal=True, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class SharedKeyAlsoOutput(SharedHeadsAttention):
    """The shared key is also a loss input: an engine-invisible second use of its node."""

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        k = self.k(x)[:, None]
        y = F.scaled_dot_product_attention(q, k, self.v(x)[:, None], is_causal=True, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1)), k


def _projection_values(cls, name):
    """The measured values at three widths, and the output of projection ``name`` at each width's three passes."""
    captured, live = [], weakref.WeakSet()
    kind = type(getattr(cls(16), name))

    class Kept(kind):
        """Keeps its output when it is a measured model's own (not a hook: setup refuses those)."""

        def forward(self, *inputs):
            output = super().forward(*inputs)
            if self in live and not (torch.compiler.is_compiling() or torch.fx._symbolic_trace.is_fx_tracing()):
                if output.requires_grad:
                    output.retain_grad()
                captured.append((self, torch.is_grad_enabled(), self.training, output))
            return output

    def made(width, measured):
        model = cls(width)
        getattr(model, name).__class__ = Kept
        if measured:
            live.add(getattr(model, name))
        return model

    traced = trace(lambda width: made(width, False), SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    derivation = derive_for(traced.graph, ADAM)
    values, *_ = _module_measure(lambda width: made(width, True), SDPA_EXAMPLE, traced, derivation,
                                 parameterize(derivation, ADAM), ADAM, "width", (1, 2, 4), base_lr=1e-3,
                                 base_eps=BASE_EPS, base_betas=(0.9, 0.99), seeds=1, steps=1, device="cpu",
                                 stack_sizes={})
    passes = {}     # per measured instance (one per width; the base build's records have no gradient): its passes
    for module, grad, training, output in captured:
        passes.setdefault(module, []).append((grad, training, output))
    # the instances that step (not the probe-only ones): probe, step, after
    return traced, values, [(next(x for grad, training, x in run if grad and not training),
                             next(x for grad, training, x in run if grad and training), run[-1][2])
                            for run in passes.values() if any(grad and training for grad, training, _ in run)]


def test_aliased_layout_steps_measure_the_values_of_the_tensor_they_hold():
    traced, values, passes = _projection_values(SharedHeadsAttention, "k")
    uses = SDPA_EXAMPLE(None)[0][..., 0].numel()   # the probe steps the mean loss; its gradient is reported x B T
    for (probe, _, after), measured_values in zip(passes, values.values()):
        expected = {"forward": _rms([probe]), "grad": uses * _rms([probe.grad], [probe]),
                    "delta": _rms([after - probe.detach()])}
        assert {key for key in measured_values if "_key_" in key[1]} == {
            (quantity, f"{SDPA}key_{step}") for step in ("singletons", "canonical", "shared")
            for quantity in ("forward", "grad", "delta")}
        for (quantity, name), value in measured_values.items():
            if "_key_" in name and not (quantity == "grad" and name.endswith("_shared")):    # a copy's gradient is its own
                assert value == pytest.approx((expected[quantity],), rel=1e-5)     # one seed


class ShiftedActivation(nn.Module):
    """The cosine is computed as a shifted copy of its input: `up + pi/2` is a layout step with an offset."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.cos(self.up(x)))


def test_an_offset_step_is_measured_through_its_node_by_change_and_gradient_but_not_by_value():
    traced = trace(ShiftedActivation, EXAMPLE, (16, 32), {"x": "BF"})
    shifted = "cos_shift"
    assert traced.layout_nodes == {shifted: "up"}
    assert {key for key in traced.unobservable if key[1] == shifted} == {("forward", shifted)}
    derivation = derive_for(traced.graph, ADAM)
    values, *_ = _module_measure(ShiftedActivation, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                "width", (1, 2, 4), base_lr=1e-3, base_eps=BASE_EPS, base_betas=(0.9, 0.99), seeds=1,
                                steps=1, device="cpu", stack_sizes={})
    held = next(name for name, node in traced.tensor_nodes.items() if node == "up")
    for measured_values in values.values():
        assert ("forward", shifted) not in measured_values
        for quantity in ("grad", "delta"):
            assert measured_values[quantity, shifted] == pytest.approx(measured_values[quantity, held], rel=1e-5)


class SharedKeyWithShapeReads(SharedHeadsAttention):
    """Reads of the key's shape and a detached copy are not consumers of its gradient."""

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        k = self.k(x)[:, None]
        k.size(-1)
        k.detach()
        y = F.scaled_dot_product_attention(q, k, self.v(x)[:, None], is_causal=True, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


def test_only_gradient_carrying_users_make_a_node_gradient_shared():
    traced, values, _ = _projection_values(SharedKeyWithShapeReads, "k")
    assert ("grad", SDPA + "key_canonical") not in traced.unobservable
    assert all(("grad", SDPA + "key_canonical") in measured_values for measured_values in values.values())


@pytest.mark.parametrize("cls", [SharedKeyTwice, SharedKeyAlsoOutput])
def test_a_layout_tensor_of_a_node_with_two_consumers_has_no_measured_gradient(cls):
    traced, values, passes = _projection_values(cls, "k")
    assert ("grad", SDPA + "key_shared") not in traced.unobservable         # each copy's gradient is its own
    for name in (SDPA + "key_singletons", SDPA + "key_canonical", SDPA + "key_shared"):
        hidden = name != SDPA + "key_shared"
        assert (("grad", name) in traced.unobservable) == hidden
        for (probe, _, _), measured_values in zip(passes, values.values()):
            assert (("grad", name) in measured_values) != hidden
            assert measured_values["forward", name] == pytest.approx((_rms([probe]),), rel=1e-5)     # one seed
    assert ("grad", SDPA + "value_canonical") not in traced.unobservable


def test_a_layout_step_aliases_its_node_only_for_the_quantities_it_keeps_exactly():
    g = Graph()
    f, half, copies = g.dim("f"), g.dim("half"), g.dim("copies")
    x = g.input("x", (f,))
    reshaped = g.reshape(x, (f,), "reshaped")
    cut = g.slice(x, (half,), "cut", select={0: (0, 0.5)})
    scaled = g.scale(x, Mono.of(width="-1/2"), "scaled")
    shifted = g.offset(x, "shifted", value=0.7)
    repeated = g.expand(x, (copies, f), "repeated", new=(0,))
    builder = SimpleNamespace(traced=SimpleNamespace(tensor_nodes={"x": "node_x"}, layout_nodes={}, unobservable={}))
    builder.hide = partial(_Builder.hide, builder)
    for op in g.ops:
        _Builder.alias_layout(builder, op)
    hidden = {name: {q for q in ("forward", "grad", "delta") if (q, name) in builder.traced.unobservable}
              for name in builder.traced.layout_nodes}
    assert hidden == {reshaped.name: set(), shifted.name: {"forward"}, repeated.name: {"grad"}}
    assert all(node == "node_x" for node in builder.traced.layout_nodes.values())
    assert cut.name not in builder.traced.layout_nodes and scaled.name not in builder.traced.layout_nodes


def test_an_unmapped_measurable_quantity_still_raises_when_unobservable_is_allowed(mlp_case):
    traced, derivation, rules = mlp_case
    hidden = next(op.output.name for op in traced.graph.ops if op.kind == "linear" and op.param.name == "up.weight")
    unmapped = replace(traced, tensor_nodes={k: v for k, v in traced.tensor_nodes.items() if k != hidden})
    assert hidden not in unmapped.unobservable
    with pytest.raises(UnsupportedMeasurementError, match=hidden):
        module_conformance(BiaslessMLP, EXAMPLE, unmapped, derivation, rules, ADAM, seeds=1, allow_unobservable=True)


def test_module_conformance_result_starts_without_unobservable_quantities():
    assert ModuleConformance().unobservable == []


class TopKAttention(nn.Module):
    """Attention over the top-2 keys of a selector that its own objective trains (the selection moves on a step)."""

    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(16, width, bias=False)
        self.k = nn.Linear(16, width, bias=False)
        self.v = nn.Linear(16, width, bias=False)
        self.index_q = nn.Linear(16, 8, bias=False)
        self.index_k = nn.Linear(16, 8, bias=False)
        self.out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        scores = self.q(x) @ self.k(x).transpose(-1, -2) * 0.1
        index = objective(self.index_q(x.detach()) @ self.index_k(x.detach()).transpose(-1, -2))
        scores = keymask(scores, "topk", count=2, selector=index)
        return self.out(F.softmax(scores, dim=-1) @ self.v(x))


def held_passes(draws, rules, ratios=3) -> list:
    """``draws`` (one per held pass of a one-seed `module_conformance`) split per ratio: probe, step, after, the class
    probes' baseline and each stepped class's own step and decay (`_class_changes`), and the gradient signal's float32
    and float64 passes (`_gradient_signal`)."""
    stepped = [rule for rule in rules.values() if rule.lr is not None]
    passes = 6 + len(stepped) + sum(rule.weight_decay is not None and rule.init_std is not None for rule in stepped)
    assert len(draws) == ratios * passes
    return [draws[passes * k:passes * (k + 1)] for k in range(ratios)]


def test_module_conformance_holds_each_top_k_selection_fixed_through_the_measured_step(monkeypatch):
    example = lambda model: (torch.randn(2, 6, 16),)  # noqa: E731
    traced = trace(TopKAttention, example, (16, 32), {"x": "BTF"})
    derivation = derive_for(traced.graph, ADAM)
    draws = []
    mask = HeldSelection.mask

    def spy(self, draw):
        used = mask(self, draw)
        draws.append((used, draw()))                                # (the selection used, the one drawn afresh)
        return used

    monkeypatch.setattr(HeldSelection, "mask", spy)
    rules = parameterize(derivation, ADAM)
    module_conformance(TopKAttention, example, traced, derivation, rules, ADAM, seeds=1)
    moved = False
    for probe, *held in held_passes(draws, rules):
        assert all((later[0] == probe[0]).all() for later in held)
        moved |= any(bool((later[1] != probe[0]).any()) for later in held)
    assert moved, "no selection moved: the test would not tell holding from redrawing"


def test_the_module_loss_is_the_mean_over_batch_and_positions_with_pairwise_scores_counting_queries():
    """Over the 2 x 6 rows: the selector's declared cross-entropy over its visible keys, held targets, which a uniform
    shift of a row moves by nothing; the returned logits (no objective law) read against a class-centred cotangent
    over 12, the loss linear in them."""
    traced = trace(TopKAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    model = TopKAttention(16)
    inputs = SDPA_EXAMPLE(model)
    recorder = _ModuleRecorder(canonical_graph(model, inputs)[0], traced)
    out = recorder.run(*inputs)
    roles_at = {recorder.positions[node]: roles for node, roles in traced.loss_roles.items()}
    (index,) = recorder.objectives
    assert traced.loss_roles[index] == ("batch", "pos", "key")
    assert recorder.rows(roles_at) == (2, 6)
    scores = recorder.values[index]
    probe = _HeldObjective(traced.graph, traced.graph.return_inputs[0], 1.0, 0)      # no law declared: the probe
    auxiliary = _auxiliary(traced.graph, traced, recorder.positions, None, 0)
    loss = recorder.loss(roles_at, probe, auxiliary)
    (held,) = auxiliary.values()            # the selector's declared cross-entropy over its visible keys, held targets
    cotangent = _cotangent(out.shape, ("batch", "pos", "feat"), 0).to(out)
    total = (out * cotangent).sum() + F.cross_entropy(_visible_rows(scores)[0], held.targets, reduction="sum")
    assert loss.item() == pytest.approx(total.item() / 12, rel=1e-6)
    logits, grad = torch.autograd.grad(loss, [out, scores])
    assert torch.allclose(12 * logits.sum(-1), torch.zeros_like(logits[..., 0]), atol=1e-5)
    # a uniform shift of an auxiliary row's visible logits moves its cross-entropy by nothing (a sum would by 1 / 12)
    rows = grad.where(torch.isfinite(scores), 0).sum(-1)
    assert rows.abs().max() < 1e-6 * grad.abs().max(), rows


@pytest.mark.parametrize("roles, shape", [(("batch", "feat"), (4096, 8)), (("batch", "pos", "feat"), (64, 64, 8))])
def test_the_module_loss_cotangent_is_the_derivation_seed(roles, shape):
    """`_cotangent`: centred over the classes (the shift the cross-entropy ignores) with the centred variance of unit
    entries, (C - 1) / C; the same at both passes of a seed, different at another seed and for another returned
    value."""
    torch.manual_seed(3)
    first, again, other = _cotangent(shape, roles, 0), _cotangent(shape, roles, 0), _cotangent(shape, roles, 1)
    torch.manual_seed(4)
    reseeded = _cotangent(shape, roles, 0)
    assert torch.allclose(first.sum(-1), torch.zeros_like(first[..., 0]), atol=1e-12)
    free = first.numel() // 8 * 7      # a centred row of C = 8 unit Gaussians: its sum of squares is chi^2 with C - 1 df
    lo, hi = bands.variance_ratio(free + 1)
    assert lo <= first.pow(2).sum().item() / free <= hi
    assert torch.equal(first, again)
    assert not torch.equal(first, other) and not torch.equal(first, reseeded)


@pytest.mark.parametrize("seed", [4, 5])
def test_two_returned_values_read_unrelated_cotangents(seed):
    """Values 0 and 1 of a seed (keys one bit apart at an even seed) share no entries, not even with the first index's
    low bit flipped: each correlation is an independent pair's (once, a permuted copy at correlation 1)."""
    torch.manual_seed(seed)
    first, second = (_cotangent((4096, 8), ("batch", "pos"), index) for index in (0, 1))
    lo, hi = bands.correlation(first.numel(), tests=2)
    for other in (first, first[torch.arange(4096) ^ 1]):
        assert lo <= torch.corrcoef(torch.stack((other.flatten(), second.flatten())))[0, 1].item() <= hi


def test_the_module_loss_cotangent_reads_one_value_per_entry_at_every_size():
    """Common random numbers across the ratios: before centring (no single feature axis), a smaller size's cotangent is
    the leading block of a larger one's along every axis, and its entries are standard Gaussians."""
    torch.manual_seed(5)
    roles = ("batch", "pos", "feat", "feat")
    large = _cotangent((64, 48, 32, 5), roles, 2)
    for axis in range(4):
        shape = [64, 48, 32, 5]
        shape[axis] //= 2 if axis < 3 else 5
        assert torch.equal(_cotangent(tuple(shape), roles, 2), large[tuple(slice(0, n) for n in shape)])
    n, draws = large.numel(), large.flatten().numpy()
    lo, hi = bands.variance_ratio(n, tests=3)
    assert abs(draws.mean()) <= bands.mean(draws, tests=3) and lo <= large.var().item() <= hi
    assert abs((large ** 4).mean().item() / 3 - 1) <= bands.moment_rel(n, 4, tests=3)


class ChannelShift(nn.Module):
    """Logits plus one per-example scalar added to every class (a width-wide readout expanded over the classes);
    ``split``: the classes laid out over two feature dims."""

    def __init__(self, width, classes=8, split=False):
        super().__init__()
        self.classes, self.split = classes, split
        self.up, self.head = nn.Linear(16, width, bias=False), nn.Linear(width, classes, bias=False)
        self.shift = nn.Linear(width, 1, bias=False)

    def forward(self, x):
        h = torch.relu(self.up(x))
        logits = self.head(h) + self.shift(h).expand(-1, self.classes)
        return logits.view(x.shape[0], 2, -1) if self.split else logits


def _shift_conformance(build):
    example = lambda model: (torch.randn(4, 16),)  # noqa: E731
    traced = trace(build, example, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    result = module_conformance(build, example, traced, derivation, parameterize(derivation, ADAM), ADAM, seeds=3)
    return derivation, result, [c for c in result["width"] if not isinstance(c, Finding)]


def test_a_scalar_added_to_every_class_is_not_read_as_a_silent_zero():
    """The probe's centring cancels a shift the same at every class, as the cross-entropy does, so the shift's readout
    has a zero gradient there but a live one under an uncentred cotangent (an MSE's). The derivation leaves it
    unstepped (`LOSS_INVARIANT_PARAMETER`); conformance leaves its gradient unmeasured, and states the probe it read
    (`ModuleConformance.loss`: no objective law declared)."""
    model = ChannelShift(16).double()
    logits = model(torch.randn(4, 16, dtype=torch.float64))
    centred = _cotangent(logits.shape, ("batch", "feat"), 0)
    row_mean = torch.randn(4, 1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for c, zero in ((centred, True), (centred + row_mean, False)):
        (grad,) = torch.autograd.grad((logits * c).sum(), model.shift.weight, retain_graph=True)
        assert (grad.norm().item() < 1e-12) is zero, grad.norm()
    derivation, result, checks = _shift_conformance(ChannelShift)
    assert "shift.weight" in derivation.unstepped
    assert ("grad", "shift.weight") in result.unchecked["width"] and checks
    assert "class-centred Gaussian cotangent" in result.loss


class FlatScores(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(16, width, bias=False)
        self.k = nn.Linear(16, width, bias=False)

    def forward(self, x):
        return (self.q(x) @ self.k(x).transpose(-1, -2)).flatten(1)


def test_scores_with_keys_flattened_into_the_queries_have_no_loss_roles():
    """The merged axis is (query, key) pairs: neither the queries a pairwise loss averages over nor plain positions."""
    traced = trace(FlatScores, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    assert traced.loss_roles == {}
    inputs = SDPA_EXAMPLE(None)
    recorder = _ModuleRecorder(canonical_graph(FlatScores(16), inputs)[0], traced)
    recorder.run(*inputs)
    with pytest.raises(UnsupportedMeasurementError, match="no traced axis roles"):
        recorder.rows({})


def _topk(selector):
    return keymask(torch.zeros(1, 3), "topk", count=1, selector=selector)


UP, DOWN = torch.tensor([[0.0, 1.0, 2.0]]), torch.tensor([[2.0, 1.0, 0.0]])


def test_held_selection_replays_the_first_draw_and_checks_every_pass_count():
    with HeldSelection() as held:
        drawn = _topk(UP)
        held.rewind()
        assert torch.equal(_topk(DOWN), drawn)
        held.rewind()
        with pytest.raises(RuntimeError, match="more top-k selections"):
            _topk(DOWN)
            _topk(DOWN)
        held.rewind()
        assert torch.equal(_topk(DOWN), drawn)                      # the last pass is closed by leaving the block
    assert not torch.equal(_topk(DOWN), drawn)


def test_held_selection_rejects_a_final_pass_with_a_different_call_count():
    with pytest.raises(RuntimeError, match="made 0 top-k selections"):
        with HeldSelection() as held:
            _topk(UP)
            held.rewind()
    with pytest.raises(RuntimeError, match="more top-k selections"):
        with HeldSelection() as held:
            _topk(UP)
            held.rewind()
            _topk(UP)
            _topk(DOWN)


def test_nested_held_selections_restore_the_outer_hold():
    with HeldSelection() as outer:
        drawn = _topk(UP)
        outer.rewind()
        with HeldSelection():
            assert not torch.equal(_topk(DOWN), drawn)              # the inner hold draws for itself
        assert torch.equal(_topk(DOWN), drawn)                      # the outer hold is back
    assert not torch.equal(_topk(DOWN), drawn)


def test_masked_scores_do_not_move_and_do_not_make_the_change_nan():
    before = torch.tensor([[1.0, -torch.inf, 2.0], [-torch.inf, -torch.inf, 3.0]])
    after = before + torch.tensor([[0.5, 0.0, -0.5], [0.0, 0.0, 1.0]])
    assert _rms([_change(after, before)]) == pytest.approx(((0.25 + 0.25 + 1.0) / 3) ** 0.5)


def test_user_module_conformance_never_hides_missing_checks_behind_wrong_rules(gpt_case):
    build, traced, derivation, wrong = gpt_case
    wrong = {name: replace(rule, multiplier=rule.multiplier + Mono.of(depth=-0.5))
             if name.endswith("proj.weight") else rule for name, rule in wrong.items()}
    unmapped = replace(traced, internal_nodes={})           # the attention internals have no FX node nor a hidden reason
    with pytest.raises(UnsupportedMeasurementError, match="module measurement missing"):
        module_conformance(build, GPT_EXAMPLE, unmapped, derivation, wrong, ADAM,
                           ratios=(4, 8, 16), seeds=1)


@pytest.mark.parametrize("seeds", [0, -1, 1.5, True])
def test_user_module_conformance_requires_positive_integer_seeds(mlp_case, seeds):
    traced, derivation, rules = mlp_case
    with pytest.raises(ValueError, match="positive integer seed"):
        module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM, seeds=seeds)


def test_user_module_conformance_rejects_fractional_dimensions(mlp_case):
    traced, derivation, rules = mlp_case
    with pytest.raises(ValueError, match="fractional dimensions"):
        module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM,
                           ratios=(1, 1.1, 2))


def test_coord_check_cli_smoke(monkeypatch, capsys):
    import experiments.coord_check_frontend as cli

    monkeypatch.setitem(cli.PROBES, "mlp", type("Spec", (), {
        "build": staticmethod(BiaslessMLP), "example": staticmethod(EXAMPLE), "layouts": {"x": "BF"}})())
    monkeypatch.setattr("sys.argv", ["coord_check_frontend", "--arch", "mlp",
                                    "--widths", "7,29,56", "--seeds", str(MODULE_SEEDS), "--device", "cpu"])
    cli.main()
    output = capsys.readouterr().out
    assert "PASS: all 0 checks" not in output
    assert "PASS: all " in output


def test_user_module_conformance_executes_marker_factors_and_leaves_none_in_scope():
    """A marker's factor runs in each measured build's own forward (a wrong one fires); none stays in scope after."""
    class MarkedMLP(BiaslessMLP):
        def forward(self, x):
            return multiplier(super().forward(x), "branch")

    traced = trace(MarkedMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    changed = replace(derivation, factors={"branch": Mono.of(width=1)})
    checks = module_conformance(MarkedMLP, EXAMPLE, traced, changed,
                                parameterize(derivation, ADAM), ADAM, seeds=MODULE_SEEDS)
    assert fired(checks["width"], MODULE_SIZES)
    assert not _tables()


def test_user_module_conformance_detects_wrong_width_update_exponent(mlp_case):
    traced, derivation, wrong = mlp_case
    wrong = {name: replace(rule, lr=rule.lr + Mono.of(width=1))
             if name == "up.weight" else rule for name, rule in wrong.items()}
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, wrong, ADAM,
                                ratios=(4, 8, 16), seeds=MODULE_SEEDS)
    assert any(f.startswith("delta ") for f in fired(checks["width"], MODULE_SIZES))


def test_user_module_conformance_multiple_steps_and_explicit_cpu(mlp_case):
    traced, derivation, rules = mlp_case
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM,
                                seeds=MODULE_SEEDS, steps=2, device="cpu")
    assert checks["width"] and off(checks["width"], MODULE_SIZES) == []


def test_keyword_width_build_convention_is_preserved():
    def build(*, width):
        return BiaslessMLP(width)

    traced = trace(build, EXAMPLE, None, {"x": "BF"}, axes={"width": (16, 32)})
    derivation = derive_for(traced.graph, ADAM)
    checks = module_conformance(build, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=1, device="cpu")
    assert checks["width"]


def test_keyword_module_conformance_keeps_non_build_scale_axes_fixed():
    built = []

    def build(*, width):
        built.append(width)
        return BiaslessMLP(width)

    traced = trace(build, EXAMPLE, None, {"x": "BF"}, axes={"width": (16, 32)},
                   scale_bases={"batch": 8, "tokens": 1024})
    seen_scales = []
    original_ratios = traced.ratios

    def record_ratios(self, scale, required=None):
        seen_scales.append(dict(scale))
        return original_ratios(scale, required)

    traced.ratios = MethodType(record_ratios, traced)
    derivation = derive_for(traced.graph, ADAM)
    checks = module_conformance(build, EXAMPLE, traced, derivation,
                                parameterize(derivation, ADAM), ADAM, seeds=1)

    assert checks["width"]
    assert set(built) == {16, 32, 64}
    assert seen_scales
    assert all(scale["batch"] == 8 and scale["tokens"] == 1024 for scale in seen_scales)
    assert {scale["width"] for scale in seen_scales} == {16, 32, 64}


def test_user_module_conformance_handles_dropout_with_eval_probes():
    traced = trace(DropoutMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    checks = module_conformance(DropoutMLP, EXAMPLE, traced, derivation,
                                parameterize(derivation, ADAM), ADAM, seeds=MODULE_SEEDS, steps=2)
    assert checks["width"] and off(checks["width"], MODULE_SIZES) == []


@pytest.mark.parametrize("groups", [2, "depthwise"])
def test_user_module_conformance_covers_grouped_convolution(groups):
    class GroupedConv(nn.Module):
        def __init__(self, width):
            super().__init__()
            count = width if groups == "depthwise" else groups
            self.conv = nn.Conv2d(width, width, 3, padding=1, groups=count, bias=False)

        def forward(self, x):
            return self.conv(x)

    example = lambda model: (torch.randn(2, model.conv.in_channels, 4, 4),)  # noqa: E731
    traced = trace(GroupedConv, example, (8, 16), {"x": "BCHW"}, objective=READOUT)
    derivation = derive_for(traced.graph, ADAM)
    checks = module_conformance(GroupedConv, example, traced, derivation,
                                parameterize(derivation, ADAM), ADAM, seeds=powered_seeds(17))   # 17 needed at 12
    assert expected_quantities(traced.graph) <= measured(checks["width"])     # (the depthwise kernel's damped row)
    assert off(checks["width"], MODULE_SIZES) == []


class ReluBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + torch.relu(self.proj(x))


class MarkedReluBlock(ReluBlock):
    def forward(self, x):
        return x + multiplier(torch.relu(self.proj(x)), "branch")


class ReluStack(nn.Module):
    def __init__(self, width, depth, block=ReluBlock):
        super().__init__()
        self.blocks = nn.ModuleList(block(width) for _ in range(depth))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return torch.relu(x)


class ExtraReluBlock(ReluBlock):
    def forward(self, x):
        return torch.relu(super().forward(x))


class UnequalReluStack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.blocks = nn.ModuleList([ExtraReluBlock(width)] + [ReluBlock(width) for _ in range(depth - 1)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def test_user_module_conformance_rejects_unequal_stack_blocks():
    example = lambda model: (torch.randn(2, 4, model.blocks[0].proj.in_features),)  # noqa: E731
    with pytest.raises(FrontendError, match="added blocks do not execute the same operations as the base block"):
        trace(UnequalReluStack, example, None, {"x": "BTF"},
              axes={"width": (8, 16), "depth": (1, 2)})


def test_user_module_conformance_measures_depth_stream_and_detects_wrong_multiplier():
    example = lambda model: (torch.randn(2, 4, model.blocks[0].proj.in_features),)  # noqa: E731
    traced = trace(ReluStack, example, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)},
                   objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    run = partial(module_conformance, ReluStack, example, traced, derivation, ratios={"depth": validate.STACK_RATIOS},
                  seeds=DEPTH_SEEDS)
    checks = run(rules, ADAM)
    assert expected_quantities(traced.graph) <= measured(checks["depth"])
    assert off(checks["depth"], DEPTH_SIZES) == []
    # every gated row fails 1/2 in its exponent at POWER with the bias DEPTH_SIZES admits opposing it
    gated = [c for c in checks["depth"] if isinstance(c, validate.Check) and c.undetermined is None]
    assert {str(c) for c in gated if c.power_against(validate.SHIFT, DEPTH_SIZES, checks.level) < validate.POWER} == set()
    # an extra L^-1 per branch moves the stream's delta exponent by 1
    wrong = {name: replace(rule, multiplier=rule.multiplier + Mono.of(depth=-1))
             if name.endswith("proj.weight") else rule for name, rule in rules.items()}
    assert any(f.startswith("delta ") for f in fired(run(wrong, ADAM)["depth"], DEPTH_SIZES))
    # an L^-1/2 init lets each relu write's positive mean add coherently: the stream itself grows (seen past 8 blocks)
    sqrt_init = {name: replace(rule, init_std=rule.init_std + Mono.of(depth=Fraction(1, 2)))
                 if name.endswith("proj.weight") else rule for name, rule in rules.items()}
    assert any(f.startswith("forward blocks.stream") for f in fired(run(sqrt_init, ADAM)["depth"], DEPTH_SIZES))


def test_a_marker_in_a_depth_stack_derives_and_executes_its_depth_exponent():
    """A `multiplier` marker repeated in every block may depend on depth: with inits held along depth it carries the
    depth scaling the unmarked stack puts on the branch weight (abc symmetry), and the module executes it."""
    example = lambda model: (torch.randn(2, 4, model.blocks[0].proj.in_features),)  # noqa: E731
    marked = partial(ReluStack, block=MarkedReluBlock)
    axes = {"width": (8, 16), "depth": (1, 2)}
    traced = trace(marked, example, None, {"x": "BTF"}, axes=axes, objective=CROSS_ENTROPY)
    plain = parameterize(derive_for(trace(ReluStack, example, None, {"x": "BTF"}, axes=axes,
                                          objective=CROSS_ENTROPY).graph, ADAM), ADAM)
    derivation = derive_for(traced.graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    factor, proj = derivation.factors["branch"], rules["blocks.0.proj.weight"]
    assert "depth" in factor.axes
    assert (factor + proj.init_std, factor + proj.lr) == (plain["blocks.0.proj.weight"].init_std,
                                                          plain["blocks.0.proj.weight"].lr)
    with pytest.raises(ValueError, match="missing scaling axis 'depth'"):
        traced.apply_multipliers(marked(width=8, depth=1), rules, {"width": 8}, derivation.factors,
                                 branches=factor_branches(derivation))
    checks = module_conformance(marked, example, traced, derivation, rules, ADAM, ratios=(4, 8, 16),
                                seeds=MODULE_SEEDS)
    assert expected_quantities(traced.graph) <= measured(checks["depth"])
    assert off(checks["depth"], MODULE_SIZES) == []
    unscaled = replace(derivation, factors={"branch": Mono.of(**{a: factor.get(a) for a in factor.axes - {"depth"}})})
    wrong = module_conformance(marked, example, traced, unscaled, rules, ADAM, ratios=(4, 8, 16), seeds=MODULE_SEEDS)
    assert fired(wrong["depth"], MODULE_SIZES)

class EncodingStack(ReluStack):
    def encode(stack, x):
        """A marker outside every module call, in a method whose receiver is not named ``self``."""
        return multiplier(stack.blocks[0](x), "branch")


class Teaching(nn.Module):
    """Runs ``other`` (outside its module tree) in its forward, in ``other``'s own scope."""

    def __init__(self, inner, other):
        super().__init__()
        self.inner, self.other = inner, [other]

    def forward(self, x):
        with marker_scope(self.other[0]):
            return self.inner(x), self.other[0].encode(x), self.other[0](x)


@pytest.fixture(scope="module")
def marked_stacks():
    """``setup(depth)``: a set-up width-16 marked `ReluStack` (`EncodingStack`), with the traced and derived."""
    example = lambda model: (torch.randn(2, 4, model.blocks[0].proj.in_features),)  # noqa: E731
    marked = partial(EncodingStack, block=MarkedReluBlock)
    traced = trace(marked, example, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)},
                   objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM, init_independent_of=("depth",))
    rules, branches = parameterize(d, ADAM), factor_branches(d)

    def setup(depth):
        scale = {"width": 16, "depth": depth}
        model = marked(width=16, depth=depth)
        traced.apply_multipliers(model, rules, scale, factors=d.factors, branches=branches)
        traced.init_(model, rules, scale)
        return model, example(model)
    return setup, lambda depth: d.factors["branch"].value(traced.ratios({"width": 16, "depth": depth}))


def test_a_marker_reads_the_values_of_the_model_running_it(marked_stacks):
    """Audit 2026-12-30 #1: marker values lived in one process-global table, so setting a depth-8 model up moved a
    set-up depth-2 model's forward to the depth-8 factor. A marker reads the innermost scope's table: a set-up
    model's call or direct `forward` call, or `marker_scope` (also inside another set-up model's forward; a model no
    setup moved: identity). Outside every scope a marker a live set-up model declares is refused (review 2026-12-30):
    another method, a closure."""
    setup, factor = marked_stacks
    shallow, x = setup(2)
    before = shallow(*x)
    deep, _ = setup(8)
    assert torch.equal(shallow(*x), before) and torch.equal(shallow.forward(*x), before)
    assert factor(2) != factor(8) and applied(shallow).markers == {"branch": factor(2)}
    for bypass in (lambda: shallow.encode(*x), lambda: multiplier(shallow.blocks[0](*x), "branch")):
        with pytest.raises(RuntimeError, match="call it through the model, or wrap it in `marker_scope"):
            bypass()
    encoded = shallow.blocks[0](*x) * factor(2)
    with marker_scope(shallow):
        assert torch.equal(shallow.encode(*x), encoded)
    plain = EncodingStack(16, 2, block=MarkedReluBlock)
    plain.load_state_dict(shallow.state_dict(), strict=False)
    with marker_scope(plain):
        unscaled = plain.blocks[0](*x), plain(*x)
    for other, expected in ((shallow, (encoded, before)), (plain, unscaled)):
        teaching = Teaching(deep, other)
        assert all(torch.equal(a, b) for a, b in zip(teaching(*x)[1:], expected))
    assert torch.equal(multiplier(x[0], "unmarked"), x[0])        # no set-up model declares it: identity


def test_marker_scope_reads_the_set_up_model_a_part_or_a_wrapper_belongs_to(marked_stacks):
    """`marker_scope` of a submodule or a wrapper of a set-up model ran its markers at identity: it reads that model's
    values; modules of set-up models whose values differ, or a set-up model beside a plain one, are refused."""
    setup, factor = marked_stacks
    shallow, x = setup(2)
    deep, _ = setup(8)
    hidden = shallow.blocks[0](*x)
    for part in (shallow.blocks[0], nn.Sequential(shallow), nn.ModuleList([shallow, deepcopy(shallow)])):
        with marker_scope(part):
            assert torch.equal(multiplier(hidden, "branch"), hidden * factor(2))
    with pytest.raises(ValueError, match="set-up models with different marker values"):
        with marker_scope(nn.ModuleList([shallow, deep])):
            pass
    user = type("Head", (nn.Linear,), {"__module__": __name__})
    for plain in (user(16, 16), nn.utils.parametrizations.weight_norm(user(16, 16))):
        with pytest.raises(ValueError, match="of no set-up model"):
            with marker_scope(nn.ModuleList([shallow, plain])):
                pass


def test_a_set_up_copy_and_a_graph_traced_from_a_set_up_model_keep_its_markers(marked_stacks):
    """Review 2026-12-30: a copy of a set-up model (an EMA) still refuses a bypassing marker once its original is
    collected, and the engine's runs of a graph traced from a set-up model (`canonical_graph`) read its values."""
    setup, factor = marked_stacks
    original, x = setup(2)
    ema = deepcopy(original)
    graph, values = canonical_graph(original, x)
    marked = graph.graph.find_nodes(op="call_function", target=multiplier)
    assert marked and all(torch.equal(values[n.name], values[n.args[0].name] * factor(2)) for n in marked)
    del original
    gc.collect()
    with pytest.raises(RuntimeError, match="call it through the model"):
        ema.encode(*x)




def test_an_engine_run_outside_every_scope_reads_markers_as_the_forward_does(marked_stacks):
    """An engine interpreter run with no scope held pushed the identity: a marker a live set-up model declares ran
    unscaled instead of being refused."""
    setup, _ = marked_stacks
    model, x = setup(2)
    graph = canonical_graph(model, x)[0]
    with pytest.raises(RuntimeError, match="call it through the model"):
        _Recorder(graph).run(*x)


def test_an_interrupted_forward_leaves_no_marker_scope(marked_stacks):
    """Review 2026-12-30: torch's always-called hooks skip a KeyboardInterrupt, so a scope it left stayed in force (the
    scoped forwards' tables are what every marker reads)."""
    setup, _ = marked_stacks
    model, x = setup(2)
    handle = model.blocks[0].register_forward_hook(lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        model(*x)
    handle.remove()
    assert not _tables()


def test_a_backward_recompute_reads_markers_only_in_the_module_calls_it_re_enters(marked_stacks):
    """Review 2026-12-30: a checkpointed module call's recompute reads its model's values (the uncheckpointed
    gradients); a plain function's is refused, also where the backward runs inside another set-up model's call."""
    setup, _ = marked_stacks
    model, x = setup(2)
    other, _ = setup(8)
    grads = []
    for run in (model, partial(checkpoint, model, use_reentrant=False)):
        model.zero_grad()
        run(*x).sum().backward()
        grads.append([p.grad.clone() for p in model.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*grads))
    with marker_scope(model):
        out = checkpoint(lambda h: multiplier(h, "branch").sin(), model.blocks[0](*x), use_reentrant=False)
    with marker_scope(other), pytest.raises(RuntimeError, match="recomputed in a backward pass"):
        out.sum().backward()


def test_compiled_models_execute_their_own_marker_values(marked_stacks):
    """Review 2026-12-30: compiled whole, two differently scaled set-up models run their own markers (none baked
    across models), also after the engine's Dynamo export registered `multiplier` as a graph node (`_marker_node`)."""
    setup, _ = marked_stacks
    (shallow, x), deep = setup(2), setup(8)[0]
    exported = _symbolic_trace(shallow, x, use_export=True)
    assert exported.graph.find_nodes(op="call_function", target=multiplier)
    expected = shallow(*x), deep(*x)
    compiled = [torch.compile(model, backend="aot_eager", fullgraph=True) for model in (shallow, deep)]
    assert all(torch.equal(model(*x), out) for model, out in zip(compiled * 2, expected * 2))


def test_engine_optimizer_matches_torch_adam_on_frontend_groups(mlp_case):
    traced, derivation, rules = mlp_case
    models = [BiaslessMLP(32), BiaslessMLP(32)]
    torch.manual_seed(0)
    for model in models:
        traced.apply_multipliers(model, rules, {"width": 32}, factors=derivation.factors,
                                 branches=factor_branches(derivation), derivation=derivation)
    traced.init_(models[0], rules, {"width": 32})
    models[1].load_state_dict(models[0].state_dict())
    x = torch.randn(8, 16)
    for model in models:
        model(x).sum().backward()
    groups = [traced.param_groups(model, rules, {"width": 32}, 1e-3, 1e-4, optimizer=ADAM,
                                  base_betas=(0.9, 0.99), reference=traced.bases) for model in models]
    EngineOptimizer(groups[0]).step()
    torch.optim.Adam(groups[1]).step()
    for left, right in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(left, right)


def test_user_module_conformance_executes_rounded_integer_widths():
    traced = trace(BiaslessMLP, EXAMPLE, (7, 14), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    built = []

    def build(width):
        built.append(width)
        return BiaslessMLP(width)

    module_conformance(build, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                       ratios=(1, 61 / 7, 16), seeds=1)
    assert sorted(set(built)) == [7, 61, 112]


class PreNormBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.up = nn.Linear(width, width, bias=False)
        self.down = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + self.down(torch.relu(self.up(self.norm(x))))


class PreNormStack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.blocks = nn.ModuleList(PreNormBlock(width) for _ in range(depth))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


PRENORM_EXAMPLE = lambda model: (torch.randn(2, 4, model.blocks[0].up.in_features),)  # noqa: E731


@copied
def _prenorm_case():
    traced = trace(PreNormStack, PRENORM_EXAMPLE, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)},
                   objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


def test_module_conformance_measures_a_pre_norm_stack_along_depth_from_two_blocks():
    traced, derivation, rules = _prenorm_case()
    checks = module_conformance(PreNormStack, PRENORM_EXAMPLE, traced, derivation, rules, ADAM,
                                ratios={"depth": (2, 4, 8)}, seeds=powered_seeds(15))
    # the gain's damped row: run at 13 seeds, the power rule asked for 15 on seed sets 0 and 1000, 14 on 2000
    assert expected_quantities(traced.graph) <= measured(checks["depth"])
    assert off(checks["depth"], MODULE_SIZES) == []


class RootPreNormStack(nn.Module):
    """PreNormStack's blocks registered on the model root, after an input layer and before a final norm."""

    def __init__(self, width, depth):
        super().__init__()
        self.inp = nn.Linear(width, width, bias=False)
        self.layers = [f"layer{i}" for i in range(depth)]
        for name in self.layers:
            self.add_module(name, PreNormBlock(width))
        self.norm = nn.RMSNorm(width)

    def forward(self, x):
        x = self.inp(x)
        for name in self.layers:
            x = getattr(self, name)(x)
        return self.norm(x)


def test_module_conformance_measures_a_stack_at_the_model_root_along_depth():
    example = lambda model: (torch.randn(2, 4, model.inp.in_features),)  # noqa: E731
    traced = trace(RootPreNormStack, example, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)},
                   objective=READOUT)
    assert traced.stacks == {"": "depth"} and stack_stream("") in traced.graph.tensors
    derivation = derive_for(traced.graph, ADAM)
    # the power rule's need at 17 seeds: layer 0's damped gain and up rows (eps sized on the smallest layer's), 19 / 18
    # on seed set 0, 33 / 23 and 31 / 25 on held-out sets 1000 and 2000: the largest
    checks = module_conformance(RootPreNormStack, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                ratios={"depth": (2, 4, 8)}, seeds=powered_seeds(33))
    assert expected_quantities(traced.graph) <= measured(checks["depth"])
    assert off(checks["depth"], MODULE_SIZES) == []


def test_module_conformance_refuses_a_one_block_stack_base():
    traced, derivation, rules = _prenorm_case()
    with pytest.raises(ValueError, match="one-block stack has no in-stack update upstream"):
        module_conformance(PreNormStack, PRENORM_EXAMPLE, traced, derivation, rules, ADAM, seeds=1)


def _counting_prenorm_build(built):
    def build(width, depth):
        built.append((width, depth))
        return PreNormStack(width, depth)

    return build


def test_module_conformance_measures_every_axis_with_each_stack_at_its_smallest_measured_size():
    traced, derivation, rules = _prenorm_case()
    built = []
    module_conformance(_counting_prenorm_build(built), PRENORM_EXAMPLE, traced, derivation, rules, ADAM,
                       ratios={"depth": (4, 2, 8)}, seeds=1)
    # (8, 1) is the trace base each measurement builds for its node positions; width runs at two blocks
    assert set(built) == {(8, 1), (8, 2), (16, 2), (32, 2), (8, 4), (8, 8)}


def test_module_conformance_validates_every_stack_axis_before_measuring_any_axis():
    traced, derivation, rules = _prenorm_case()
    built = []
    with pytest.raises(ValueError, match="one-block stack has no in-stack update upstream"):
        module_conformance(_counting_prenorm_build(built), PRENORM_EXAMPLE, traced, derivation, rules, ADAM,
                           ratios={"depth": (1, 2, 4)}, seeds=1)
    assert built == []


def test_module_conformance_refuses_ratios_for_an_unknown_axis(mlp_case):
    traced, derivation, rules = mlp_case
    with pytest.raises(ValueError, match="unknown axes"):
        module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM, ratios={"depth": (2, 4, 8)})


class WindowAndTopKAttention(nn.Module):
    """A causal-window head and a top-2 head (its selector trained by an `objective`): both mask scores to -inf."""

    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(16, width, bias=False)
        self.k = nn.Linear(16, width, bias=False)
        self.v = nn.Linear(16, width, bias=False)
        self.index_q = nn.Linear(16, 8, bias=False)
        self.index_k = nn.Linear(16, 8, bias=False)
        self.out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        scores = self.q(x) @ self.k(x).transpose(-1, -2) * 0.1
        index = objective(self.index_q(x.detach()) @ self.index_k(x.detach()).transpose(-1, -2))
        near = keymask(scores, "window", count=3)
        far = keymask(scores, "topk", count=2, selector=index)
        v = self.v(x)
        return self.out(F.softmax(near, dim=-1) @ v + F.softmax(far, dim=-1) @ v)


def test_module_conformance_measures_the_change_of_window_and_top_k_masked_scores():
    example = lambda model: (torch.randn(2, 6, 16),)  # noqa: E731
    traced = trace(WindowAndTopKAttention, example, (16, 32), {"x": "BTF"})
    derivation = derive_for(traced.graph, ADAM)
    checks = module_conformance(WindowAndTopKAttention, example, traced, derivation, parameterize(derivation, ADAM),
                                ADAM, seeds=MODULE_SEEDS)
    masked = {op.output.name for op in traced.graph.ops if op.kind == "keymask"}
    assert len(masked) == 2
    deltas = [check for check in checks["width"] if check.quantity == "delta" and check.name in masked]
    assert len(deltas) == 2
    # the slope of the RMS change over the visible entries is the engine's exponent (0), within the gate's allowance;
    # a change that is zero (or NaN) has no finite slope
    assert all(math.isfinite(check.measured) for check in deltas), [str(c) for c in deltas]
    assert off(deltas, MODULE_SIZES) == []


class _Chained(nn.Module):
    """Two linears whose weights are read in one order; ``swap`` exchanges which one each linear takes."""

    def __init__(self, swap):
        super().__init__()
        self.a, self.b, self.swap = nn.Parameter(torch.randn(4, 4)), nn.Parameter(torch.randn(4, 4)), swap

    def forward(self, x):
        a, b = self.a, self.b
        return F.linear(F.linear(x, b if self.swap else a), a if self.swap else b)


def test_swapped_weight_operands_do_not_correspond():
    """Same ops and targets in the same order, the weight edges exchanged: one tensor's reading would sit on another."""
    plain, swapped = (torch.fx.symbolic_trace(_Chained(swap)) for swap in (False, True))
    base = _node_layout(plain, {})[1]
    _corresponds(_node_layout(plain, {})[1], base, "plain")
    with pytest.raises(UnsupportedMeasurementError, match="do not correspond"):
        _corresponds(_node_layout(swapped, {})[1], base, "swapped")


class _Heads(nn.Module):
    """``lin(x)`` with two axes swapped and back (``axes``: the transposes' literal arguments) before ``out``."""

    def __init__(self, width, axes=(1, 2)):
        super().__init__()
        self.lin, self.out, self.width, self.axes = nn.Linear(width, width), nn.Linear(width, width), width, axes

    def forward(self, x):
        return self.out(self.lin(x).transpose(*self.axes).relu().transpose(*self.axes))


def test_a_build_transposing_other_axes_is_refused_before_any_node_is_read_there():
    """A counterexample: node signatures hold no literal argument, so a build transposing other axes would correspond.
    Every build compared is set up by `Traced.init_`, whose forward check holds each literal to the probes' law: the
    other axes are refused there, even where the function is the same."""
    traced = trace(_Heads, lambda m: (torch.randn(2, 3, m.width),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    traced.check_forward(_Heads(32), {"width": 32})
    with pytest.raises(FrontendError, match="not the traced graph"):
        traced.check_forward(_Heads(32, (0, 1)), {"width": 32})


class _Residual(nn.Module):
    """``x + lin(x)``; ``doubled``: ``h + h`` (the same ops, the stream edge replaced)."""

    def __init__(self, doubled=False):
        super().__init__()
        self.lin, self.doubled = nn.Linear(4, 4), doubled

    def forward(self, x):
        h = self.lin(x)
        return h + (h if self.doubled else x)


class _Stack(nn.Module):
    def __init__(self, depth, first_doubled=False):
        super().__init__()
        self.blocks = nn.ModuleList(_Residual(first_doubled and i == 0) for i in range(depth))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return torch.tanh(x)


def test_stacks_correspond_across_depths_and_a_rewired_first_block_refuses():
    """A depth-1 base and a depth-3 build correspond (the first block reads the input where the others read the block
    before); a first block wired differently from the rest refuses."""
    stacks = {"blocks": frozenset()}
    base = _node_layout(torch.fx.symbolic_trace(_Stack(1)), stacks)[1]
    _corresponds(_node_layout(torch.fx.symbolic_trace(_Stack(3)), stacks)[1], base, "depth 3")
    with pytest.raises(UnsupportedMeasurementError, match="operand edges"):
        _node_layout(torch.fx.symbolic_trace(_Stack(3, first_doubled=True)), stacks)


class DroppedMLP(nn.Module):
    """A dropout of probability ``p`` drawn in every mode."""

    def __init__(self, width, p=0.0):
        super().__init__()
        self.up, self.down, self.p = nn.Linear(16, width), nn.Linear(width, 4, bias=False), p

    def forward(self, x):
        return self.down(F.dropout(torch.relu(self.up(x)), self.p, training=True))


def test_every_pass_replays_random_draws_and_the_signal_is_unmeasured_where_they_occur(monkeypatch):
    """With every step frozen, a probe or the after-step pass differs from its baseline only through its draws:
    replayed, every change is exactly zero. The gradient signal's two precisions cannot share draws: unmeasured, with
    why. Each seed's eval and training graphs are checked against the base build. (Traced with the dropout setup
    checks the measured builds against, without the trace's graph check, which refuses a forward that draws.)"""
    import tensor_engine.validate as validate
    checked, corresponds = [], validate._corresponds

    class Frozen(EngineOptimizer):
        def step(self, closure=None):
            return None

    def spy(found, base, what):
        checked.append(what)
        return corresponds(found, base, what)

    monkeypatch.setattr(validate, "EngineOptimizer", Frozen)
    monkeypatch.setattr(validate, "_corresponds", spy)
    traced = trace(partial(DroppedMLP, p=0.5), SDPA_EXAMPLE, (16, 32), {"x": "BTF"}, check=False)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    data, _, unchecked, signal, _ = _module_measure(partial(DroppedMLP, p=0.5), SDPA_EXAMPLE, traced, derivation, rules,
                                                 ADAM, "width", (1, 2, 4), base_lr=1e-3, base_eps=BASE_EPS,
                                                 base_betas=(0.9, 0.99), seeds=2, steps=1, device="cpu",
                                                 stack_sizes={})
    changes = {key: v for by_key in data.values() for key, v in by_key.items()
               if key[0] in ("delta", "step", "own", "decay")}
    assert {q for q, _ in changes} == {"delta", "step", "own", "decay"}, changes
    assert all(x == 0 for v in changes.values() for x in v), changes
    stepped = {name for name, rule in rules.items() if rule.lr is not None}
    assert signal == {} and all("random numbers" in unchecked["signal", name] for name in stepped), unchecked
    assert len(checked) == 2 * 2 * 3 and {w.split(", ")[-1] for w in checked} == {"eval mode", "training mode"}


class LayerScaleDropoutBlock(nn.Module):
    """``x + gain * dropout(x)``: the measured steps run it in eval mode, where it returns its input tensor itself."""
    def __init__(self, width):
        super().__init__()
        self.gain = nn.Parameter(torch.full((width,), 0.1))
        self.branch = nn.Sequential(nn.Dropout(0.1))

    def forward(self, x):
        return x + self.gain * self.branch(x)


class LayerScaleDropoutStack(ReluStack):
    def __init__(self, width, depth):
        super().__init__(width, depth, LayerScaleDropoutBlock)
        self.head = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def test_an_op_returning_its_input_has_its_own_gradient_measured_not_its_inputs():
    """Archfuzz's dropout bucket: the retained gradient of eval dropout's output was x's (the skip path included),
    measured L^0 against the branch's derived L^-1."""
    example = lambda model: (torch.randn(2, 4, model.head.in_features),)  # noqa: E731
    traced = trace(LayerScaleDropoutStack, example, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    checks = module_conformance(LayerScaleDropoutStack, example, traced, derivation, parameterize(derivation, ADAM),
                                ADAM, ratios={"depth": (2, 4, 8)}, seeds=MODULE_SEEDS)
    dropped = {op.output.name for op in traced.graph.ops if op.kind == "dropout"}
    drops = [c for c in checks["depth"] if c.quantity == "grad" and c.name in dropped]
    assert drops and off(drops, MODULE_SIZES) == []


def _returned(x):       # an opaque call returning its input tensor
    return x


def _packed(x):         # an opaque call returning its input tensor in a container
    return (x,)


torch.fx.wrap("_returned")
torch.fx.wrap("_packed")


def _direct(x):
    return 2 * x + 3 * _returned(x)


def _contained(x):
    return 2 * x + 3 * _packed(x)[0]


def _chained(x):
    y = _returned(x)
    return 2 * x + 3 * y + 5 * _returned(y)


def _siblings(x):
    return 2 * x + 3 * _returned(x) + 5 * _returned(x)


@pytest.mark.parametrize("forward,cotangents", [(_direct, [5, 3]), (_contained, [5, 3]), (_chained, [10, 8, 5]),
                                                (_siblings, [10, 3, 5])], ids=["direct", "container", "chained",
                                                                                "siblings"])
def test_every_recorded_pass_through_has_the_gradient_of_its_own_uses(forward, cotangents):
    """Under loss sum(out), the input's and each pass-through's (in graph order) recorded gradient is the sum of the
    coefficients of its own uses and of the pass-throughs of it."""
    module = torch.fx.symbolic_trace(forward)
    x = torch.randn(3, 4, requires_grad=True)
    recorder = _ModuleRecorder(module, Traced(Graph(), {}))
    recorder.run(x).sum().backward()
    passed = [node.name for node in module.graph.nodes if node.target in (_returned, operator.getitem)]
    grads = [recorder.values[name].grad for name in ["x", *passed]]
    for grad, cotangent in zip(grads, cotangents, strict=True):
        assert torch.equal(grad, torch.full_like(x, cotangent))


def pre_norm_stack(bias, pooled, gain=False, second=False, head_bias=False):
    """Archfuzz seed 430's grid: ``x + Linear(LN(x))`` blocks (a branch bias, a LayerNorm gain, a second gained RMSNorm
    sublayer); its head reads every token, or the last one (a parameter-free read of the stream's last update)."""
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.norm, self.proj = nn.LayerNorm(width, elementwise_affine=gain), nn.Linear(width, width, bias=bias)
            if second:
                self.norm2, self.proj2 = nn.RMSNorm(width), nn.Linear(width, width, bias=False)

        def forward(self, x):
            x = x + self.proj(self.norm(x))
            return x + self.proj2(self.norm2(x)) if second else x

    class Stack(nn.Module):
        def __init__(self, width=16, depth=1):
            super().__init__()
            self.embed = nn.Embedding(32, width)
            self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
            self.head = nn.Linear(width, 8, bias=head_bias)

        def forward(self, ids):
            x = self.embed(ids)
            for block in self.blocks:
                x = block(x)
            return self.head(x[:, -1] if pooled else x)
    return Stack


POOLED_SEEDS = powered_seeds(12)    # the biased pooled stack's step and decay rows' `Check.seeds_needed` (11, 12)


@pytest.mark.parametrize("bias, pooled, seeds", [(False, False, MODULE_SEEDS), (True, True, POOLED_SEEDS)])
def test_a_gainless_pre_norm_stack_conforms_along_depth(bias, pooled, seeds):
    """Archfuzz seed 430: the stream start's change reaches every view of the stream (a gainless norm, a pooled
    read), so the embedding's init has no depth factor (it was L^-1/2: the norms' changes grew like L^1/2)."""
    model = pre_norm_stack(bias, pooled)
    example = lambda model: (torch.randint(0, 32, (4, 6)),)  # noqa: E731
    traced = trace(model, example, None, {"ids": "BT"}, axes={"width": (16, 32), "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    assert derivation.params["embed.weight"].sigma.get("depth") == 0
    checks = module_conformance(model, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                ratios={"depth": (2, 4, 8)}, seeds=seeds)
    norms = {op.output.name for op in traced.graph.ops if op.kind == "norm"}
    assert [c for c in checks["depth"] if c.quantity == "delta" and c.name in norms]
    assert off(checks["depth"], MODULE_SIZES) == []


class FrozenEmbeddingPreNormStack(PreNormStack):
    def __init__(self, width, depth):
        super().__init__(width, depth)
        self.embed = nn.Embedding(32, width).requires_grad_(False)
        self.head = nn.Linear(width, 8, bias=False)

    def forward(self, ids):
        return self.head(super().forward(self.embed(ids)))


ONE_BLOCK_EXAMPLE = lambda model: (torch.randint(0, 32, (4, 6)),)  # noqa: E731
STREAM = stack_stream("blocks")


@copied
def _stream_start_case(cls):
    traced = trace(cls, ONE_BLOCK_EXAMPLE, None, {"ids": "BT"}, axes={"width": (16, 32), "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    assert _structural_zeros(derivation.graph)("delta", STREAM)
    return traced, derivation, parameterize(derivation, ADAM)


def _stream_start_run(cls, ratios, steps):
    """(derivation, rules, `_module_measure`'s result) of ``cls`` along depth from one block, at one seed."""
    traced, derivation, rules = _stream_start_case(cls)
    return derivation, rules, _module_measure(cls, ONE_BLOCK_EXAMPLE, traced, derivation, rules, ADAM, "depth", ratios,
                                              base_lr=1e-3, base_eps=BASE_EPS, base_betas=DEFAULT_BETAS, seeds=1,
                                              steps=steps, device="cpu", stack_sizes={"depth": 1})


@pytest.mark.parametrize("steps", [1, 2])
def test_a_frozen_stream_start_is_its_one_block_rows_exact_zero_at_every_step(steps):
    """`test_conformance`'s frozen stream input, on a module: the stream row pools every block's input, so at one block
    it is the literal start alone, which no stepped parameter computes: exactly zero at every step, its delta row left
    unchecked with why and out of the fit, every expected row measured."""
    derivation, rules, (data, executed, unchecked, *_) = _stream_start_run(FrozenEmbeddingPreNormStack, (1, 2, 4),
                                                                           steps)
    assert all(("delta", STREAM) not in by_key for by_key in data.values())
    assert "no stepped parameter computes it" in unchecked["delta", STREAM]
    checks = _checks(derivation.graph, derivation, rules, "depth", (1, 2, 4), data, GradientScale.INIT, executed,
                     step=steps)
    assert ("delta", STREAM) not in measured(checks)
    assert expected_quantities(derivation.graph) <= measured(checks)
    assert {("forward", STREAM), ("grad", STREAM)} <= measured(checks) & executed.varying     # pooled


def test_deeper_builds_pool_the_moved_inputs_of_the_blocks_after_a_frozen_stream_start():
    data = _stream_start_run(FrozenEmbeddingPreNormStack, (2, 4, 8), 1)[2][0]
    assert all(by_key["delta", STREAM][0] > 0 for by_key in data.values())


class ZeroHeadPreNormStack(FrozenEmbeddingPreNormStack):
    """A zero-init head leaves the trained embedding (the stream start) still at the first step only."""
    def __init__(self, width, depth):
        super().__init__(width, depth)
        self.embed.requires_grad_(True)
        nn.init.zeros_(self.head.weight)


def test_a_stream_start_still_at_the_first_step_is_its_one_block_rows_exact_zero_at_one_step():
    data, _, unchecked, _, _ = _stream_start_run(ZeroHeadPreNormStack, (1, 2, 4), 1)[2]
    assert all(("delta", STREAM) not in by_key for by_key in data.values())
    assert "onset predicts it at the first step" in unchecked["delta", STREAM]


def test_a_stream_start_still_at_the_first_step_only_is_measured_moved_after_two():
    data, _, unchecked, _, _ = _stream_start_run(ZeroHeadPreNormStack, (1, 2, 4), 2)[2]
    assert ("delta", STREAM) not in unchecked
    assert all(by_key["delta", STREAM][0] > 0 for by_key in data.values())


class PassThrough(nn.Module):
    """A branch through nn.Identity and an eval-mode Dropout, beside the tensor they return."""

    def __init__(self, width):
        super().__init__()
        self.up, self.same, self.drop = nn.Linear(16, width, bias=False), nn.Identity(), nn.Dropout(0.5)

    def forward(self, x):
        h = self.up(x)
        return h + 2 * self.same(h) + 4 * self.drop(h)


def test_a_pass_through_node_records_its_own_gradient_not_the_tensor_it_returns():
    """nn.Identity and eval-mode dropout return their input: each node's gradient is its own uses', the input's all."""
    traced = trace(PassThrough, EXAMPLE, (16, 32), {"x": "BF"})
    model = PassThrough(16).eval()
    inputs = EXAMPLE(model)
    recorder = _ModuleRecorder(canonical_graph(model, inputs)[0], traced)
    recorder.run(*inputs).sum().backward()
    grads = {name: recorder.values[name].grad.unique().tolist() for name in ("up", "same", "drop")}
    assert grads == {"up": [7.0], "same": [2.0], "drop": [4.0]}


class InPlaceReluMLP(BiaslessMLP):
    """``up``'s output passes through an in-place ReLU."""

    def __init__(self, width):
        super().__init__(width)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.down(self.act(self.up(x) * 10))


def _as_built(build, example, layout, **options):
    """`UserModule` of ``build`` on ``example``."""
    traced = trace(build, example, (16, 32), layout, **options)
    d = derive_for(traced.graph, ADAM)
    return UserModule(build, example, traced, d, parameterize(d, ADAM))


def test_an_in_place_activation_keeps_the_recorded_pre_activation():
    """Module conformance reads an activation's input as the module computed it, not as an in-place activation left it
    (its forward and gradient rows could not fail); a rerun leaves it too."""
    module = _as_built(InPlaceReluMLP, EXAMPLE, {"x": "BF"})
    d = module.derivation
    (op,) = [op for op in d.graph.ops if op.kind == "act"]
    ((x,), _, _), = module.executions([op], 0)[op]
    assert x.min() < 0
    down, = [o for o in d.graph.ops if o.param is not None and o.param.name == "down.weight"]
    found = module.gradients([op, down], ["down.weight"], 0)
    (use,), (read,) = found.uses[op], found.uses[down]
    before = use.inputs[0].clone(), read.inputs[0].clone()
    torch.testing.assert_close(use.run(list(use.inputs)), read.inputs[0])
    assert torch.equal(use.inputs[0], before[0]) and torch.equal(read.inputs[0], before[1])
    assert (before[0] < 0).any()


class UntiedLM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb, self.head = nn.Embedding(32, width), nn.Linear(width, 32, bias=False)

    def forward(self, idx):
        return self.head(self.emb(idx))


def test_an_untied_embeddings_use_contributes_its_gradient():
    """`GradientPass.contribution` of a lookup, whose only input is ids, is its weight's gradient."""
    example = lambda model: (torch.randint(0, 32, (2, 8)),)  # noqa: E731
    module = _as_built(UntiedLM, example, {"idx": "BT"}, objective=CROSS_ENTROPY)
    (op,) = [op for op in module.derivation.graph.ops if op.param is not None and op.param.name == "emb.weight"]
    found = module.gradients([op], ["emb.weight"], 0)
    (use,) = found.uses[op]
    (contributed,) = found.contribution("emb.weight", use)
    torch.testing.assert_close(contributed, found.stored["emb.weight"][0][1].grad)

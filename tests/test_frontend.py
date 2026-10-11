"""PyTorch frontend: ordinary nn.Modules traced at two widths and turned into engine graphs."""
import math
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MUON, Mono, Sphere, UnitInit, derive, derive_for, parameterize
from experiments.models.vit import ViT as MeanViT
from tensor_engine.frontend import (FrontendError, _Recorder, _build_check_graph, _check_graph, _parameter_operation,
                                    _run_check_graph, _symbolic_trace, trace)

from .hdit import HDiT
from .torch_models import CNN, GPT, MLP


class ViT(MeanViT):
    """Token predictions keep layout tests independent of unsupported mean pooling."""

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embed(torch.arange(0, x.shape[1], device=x.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


n = lambda p: Mono.of(width=p)  # noqa: E731
TOKENS = lambda m: (torch.randint(0, 64, (2, 16)),)  # noqa: E731


def test_generated_position_comparison_is_an_exact_fixed_table():
    """Transformers builds causal masks by comparing position indices (modeling_attn_mask_utils.py:362)."""
    class CausalTable(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def forward(self, x):
            positions = torch.arange(x.shape[1], device=x.device)
            causal = positions[:, None] <= positions[None, :]
            scores = self.proj(x) @ self.proj(x).transpose(-1, -2)
            return x, scores * causal

    trace(CausalTable, lambda m: (torch.randn(2, 4, m.proj.in_features),), (8, 16), {"x": "BTF"})


def test_unbind_fixed_feature_axis_executes_exactly():
    """timm's ViT separates packed QKV with unbind (vision_transformer.py:251)."""
    class Packed(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.num_heads = 2
            self.qkv = nn.Linear(width, 3 * width, bias=False)

        def forward(self, x):
            batch, tokens, width = x.shape
            packed = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, width // self.num_heads)
            q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
            return (q + k + v).transpose(1, 2).reshape(batch, tokens, width)

    trace(Packed, lambda m: (torch.randn(2, 4, m.qkv.in_features),), (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("dim", [2, -1])
def test_unbind_last_feature_axis_executes_exactly(dim):
    class LastAxis(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x, x.unbind(dim)[0]

    trace(LastAxis, lambda _: (torch.randn(2, 4, 3),), (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("operation", ["unbind", "split", "chunk", "tensor_split", "feature", "position"])
def test_selection_first_step_rejects_sparse_executor_gradients(operation):
    from types import SimpleNamespace
    from tensor_engine.primitives.reshape import Reshape
    from tensor_engine.step_constants import Stat

    class Selection(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            if operation == "unbind":
                return x, x.unbind(-1)[0]
            if operation == "split":
                return x.split(1, -1)[0]
            if operation == "chunk":
                return x.chunk(3, -1)[0]
            if operation == "tensor_split":
                return x.tensor_split(3, -1)[0]
            if operation == "feature":
                return x[..., :1]
            return x[:, :1, :]

    traced = trace(Selection, lambda _: (torch.ones(2, 3, 3),), (8, 16), {"x": "BTF"})
    op = next(op for op in traced.graph.ops if op.attrs.get("slice"))
    x = torch.ones(2, 3, 3, dtype=torch.float64, requires_grad=True)
    output = Reshape().run(op, [x], None, SimpleNamespace(size=lambda d: traced.base_sizes[d.name]))
    gradient, = torch.autograd.grad(output.sum(), x)
    assert gradient.square().mean().sqrt().item() == pytest.approx(3 ** -0.5)
    with pytest.raises(NotImplementedError, match=rf"{op.output.name}.*selection.*first-step"):
        Reshape().first_step(op, [Stat(1.0)], (1.0, 0.0), None)


@pytest.mark.parametrize("operation", ["unbind", "split", "chunk", "tensor_split"])
def test_tuple_slice_keyword_input_executes_exactly(operation):
    class Selection(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            if operation == "unbind":
                pieces = torch.unbind(input=x, dim=-1)
            elif operation == "split":
                pieces = torch.split(tensor=x, split_size_or_sections=1, dim=-1)
            elif operation == "chunk":
                pieces = torch.chunk(input=x, chunks=3, dim=-1)
            else:
                pieces = torch.tensor_split(input=x, sections=3, dim=-1)
            return (x, pieces[0]) if operation == "unbind" else pieces[0]

    trace(Selection, lambda _: (torch.randn(2, 4, 3),), (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("selector", ["middle", "last", "dimension", "default_dimension"])
def test_unbind_varying_selection_is_rejected(selector):
    class Selection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            if selector == "default_dimension":
                return x.unbind(2)[0] if self.width == 8 else x.unbind()[0]
            dim = (2 if self.width == 8 else 3) if selector == "dimension" else -1
            index = self.width // 2 if selector == "middle" else -1
            return x.unbind(dim)[index]

    example = lambda m: (torch.arange(m.width ** 2, dtype=torch.float64).reshape(1, 1, m.width, m.width),)
    with pytest.raises(FrontendError, match=r"getitem.*unbind (selector|dimension) varies across builds"):
        trace(Selection, example, (8, 16), {"x": "BTFF"})


@pytest.mark.parametrize("operation", ["split", "chunk", "tensor_split"])
@pytest.mark.parametrize("vary", ["selector", "dimension"])
def test_tuple_slice_varying_arguments_are_rejected(operation, vary):
    class Selection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            dim = (2 if self.width == 8 else 3) if vary == "dimension" else -1
            index = self.width // 8 - 1 if vary == "selector" else 0
            if operation == "split":
                pieces = x.split(self.width // 2, dim)
            elif operation == "chunk":
                pieces = x.chunk(2, dim)
            else:
                pieces = x.tensor_split(2, dim)
            return pieces[index]

    example = lambda m: (torch.arange(m.width ** 2, dtype=torch.float64).reshape(1, 1, m.width, m.width),)
    with pytest.raises(FrontendError, match=rf"getitem.*{operation} {vary} varies across builds"):
        trace(Selection, example, (8, 16), {"x": "BTFF"}, check=False)


@pytest.mark.parametrize("dim", [2, -1])
@pytest.mark.parametrize("check", [False, True])
def test_unbind_growing_axis_gradient_scaling_is_rejected(dim, check):
    class Selection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return x.unbind(dim)[4]

    gradients = []
    for width in (8, 16):
        x = torch.ones(2, 4, width, dtype=torch.float64, requires_grad=True)
        Selection(width)(x).sum().backward()
        gradients.append(x.grad.square().mean().sqrt())
    torch.testing.assert_close(torch.stack(gradients), torch.tensor(
        [8 ** -0.5, 16 ** -0.5], dtype=torch.float64))
    example = lambda m: (torch.ones(2, 4, m.width, dtype=torch.float64),)
    with pytest.raises(FrontendError, match="getitem.*unbind selection from a growing axis"):
        trace(Selection, example, (8, 16), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("selection", [0, [0], slice(0, 1), slice(-3, 2), slice(2, -3)])
@pytest.mark.parametrize("check", [False, True])
def test_growing_position_selection_is_rejected(selection, check):
    class Selection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return x[:, selection, :]

    with pytest.raises(FrontendError, match="getitem.*indexing selection from a growing position axis"):
        trace(Selection, lambda m: (torch.ones(2, m.width, 3),),
              (8, 16), {"x": "BTF"}, check=check)


def test_runtime_id_comparison_is_rejected():
    class RuntimeMask(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(64, width)

        def forward(self, ids):
            return self.embed(ids) * (ids <= 2).unsqueeze(-1)

    examples = iter((torch.zeros(2, 4, dtype=torch.long), torch.full((2, 4), 3, dtype=torch.long)))
    with pytest.raises(FrontendError, match=r"unsupported op.*le"):
        trace(RuntimeMask, lambda _: (next(examples),), (8, 16), {"ids": "BT"})


@pytest.mark.parametrize("operation", ["le", "eq"])
@pytest.mark.parametrize("operand", ["positions", "buffer"])
@pytest.mark.parametrize("all_keywords", [False, True])
def test_keyword_runtime_id_comparison_is_rejected(operation, operand, all_keywords):
    class RuntimeMask(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(64, width)
            self.register_buffer("positions", torch.arange(4))

        def forward(self, ids):
            positions = torch.arange(ids.shape[1], device=ids.device) if operand == "positions" else self.positions
            compare = getattr(torch, operation)
            mask = compare(input=positions, other=ids) if all_keywords else compare(positions, other=ids)
            return self.embed(ids) * mask.unsqueeze(-1)

    with pytest.raises(FrontendError, match=rf"unsupported op.*{operation}"):
        trace(RuntimeMask, lambda _: (torch.zeros(2, 4, dtype=torch.long),), (8, 16), {"ids": "BT"})


def test_sym_size_on_physical_layout_is_metadata_only():
    """Diffusers reads spatial dimensions with sym_size.int (unet_2d_blocks.py:2527)."""
    class SpatialSize(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            height = torch.ops.aten.sym_size.int(x, 2)
            return (x * height).flatten(2).transpose(1, 2)

    trace(SpatialSize, lambda _: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})


def test_batch_norm_training_statistics_execute_exactly():
    """BatchNorm2d uses per-channel batch and spatial statistics (torch/nn/modules/batchnorm.py:378)."""
    class BatchNorm(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.norm = nn.BatchNorm2d(width, track_running_stats=False)

        def forward(self, x):
            return self.norm(x).flatten(2).transpose(1, 2)

    trace(BatchNorm, lambda m: (torch.randn(2, m.norm.num_features, 4, 4),), (8, 16), {"x": "BCHW"})


def test_probe_reports_effective_positions_without_fitting_an_exponent():
    class RepeatedPositions(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def forward(self, x):
            return self.proj(x)

    def example(model):
        width = model.proj.in_features
        row = torch.arange(1, width + 1, dtype=torch.float32)
        return (row.repeat(1, 8, 1),)

    def loss(output):
        return (output * torch.eye(output.shape[1], output.shape[2])[None]).sum()

    traced = trace(RepeatedPositions, example, (4, 8), {"x": "BTF"}, probe_loss=loss)
    op = next(op for op in traced.graph.ops if op.kind == "linear")
    assert op.attrs["probed_effective_positions"][0] == pytest.approx((1.0, 1.0))
    assert op.attrs["probed_effective_positions"][1] == pytest.approx((8.0, 8.0))
    assert op.attrs["positions"] == Mono()
    assert "action_positions" not in op.attrs
    assert "backward_action_positions" not in op.attrs
    assert op.attrs["probed_effective_positions"][0][0] != example(RepeatedPositions(4))[0].shape[1]
    before = parameterize(derive_for(traced.graph, ADAM), ADAM)["proj.weight"]
    op.attrs["probed_effective_positions"] = ((1000.0, 0.01), (7.0, 19.0))
    after = parameterize(derive_for(traced.graph, ADAM), ADAM)["proj.weight"]
    assert before == after
    assert any("Finite-size P_eff diagnostics" in stated.statement for stated in derive_for(traced.graph, ADAM).stated)

    assert before.lr == Mono.of(width=-1)


def test_probe_handles_a_biased_linear_executed_output():
    class Biased(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width)

        def forward(self, x):
            return self.proj(x)

    traced = trace(Biased, lambda m: (torch.ones(2, 3, m.proj.in_features),), (4, 8), {"x": "BTF"},
                   probe_loss=lambda y: y.sum())
    op = next(op for op in traced.graph.ops if op.kind == "linear")
    assert op.attrs["probed_effective_positions"][0] == pytest.approx((1.0, 1.0))


def test_probe_accepts_finite_non_power_law_diagnostics():
    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def forward(self, x):
            return self.proj(x)

    torch.manual_seed(7)
    traced = trace(Projection, lambda m: (torch.randn(2, 5, m.proj.in_features),), (8, 16), {"x": "BTF"},
                   probe_loss=lambda y: y.square().sum())
    measured = next(op for op in traced.graph.ops if op.kind == "linear").attrs["probed_effective_positions"]
    assert all(math.isfinite(value) for action in measured for value in action)


@pytest.mark.parametrize("sign", [-1, 1])
def test_probe_rejects_shared_parameters_until_it_uses_the_joint_gradient(sign):
    class Shared(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def forward(self, x):
            return self.proj(x) + sign * self.proj(x)

    with pytest.raises(FrontendError, match=r"shared parameters without joint gradients: proj\.weight \(2 uses\)"):
        trace(Shared, lambda m: (torch.ones(2, 3, m.proj.in_features),), (4, 8), {"x": "BTF"},
              probe_loss=lambda y: y.sum())


def test_backward_action_positions_changes_the_transposed_derivation():
    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.first = nn.Linear(width, width, bias=False)
            self.second = nn.Linear(width, width, bias=False)
            nn.init.zeros_(self.second.weight)

        def forward(self, x):
            return self.second(self.first(x))

    traced = trace(Projection, lambda m: (torch.ones(1, 8, m.first.in_features),),
                   (4, 8), {"x": "BTF"})
    op = next(op for op in traced.graph.ops if op.kind == "linear" and op.param.name == "second.weight")
    baseline = derive_for(traced.graph, ADAM)
    op.attrs["backward_action_positions"] = Mono.of(width=1)
    changed = derive_for(traced.graph, ADAM)
    assert baseline.grad["first.weight"] == Mono.of(width=-0.5)
    assert changed.grad["first.weight"] == Mono.of(width=-1)


@pytest.mark.parametrize("selection", [-1, [-1], slice(1, None)])
def test_functional_layer_norm_and_position_selection_execute_exactly(selection):
    class NormLast(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)
            self.weight = nn.Parameter(torch.ones(width))
            self.bias = nn.Parameter(torch.zeros(width))

        def forward(self, x):
            x = F.layer_norm(self.proj(x), (self.weight.shape[0],), self.weight, self.bias, 2e-5)
            return x[:, selection, :]

    traced = trace(NormLast, lambda m: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"})
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    assert norm.attrs["norm_kind"] == "layer"
    assert norm.attrs["eps"] == 2e-5
    assert not derive(traced.graph).issues


@pytest.mark.parametrize("batch_first", [False, True])
def test_multihead_attention_need_weights_false(batch_first):
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, batch_first=batch_first)
            self.read = nn.Linear(width, 3)

        def forward(self, x):
            return self.read(self.attn(x, x, x, need_weights=False)[0])

    def example(model):
        shape = (2, 3, model.attn.embed_dim) if batch_first else (3, 2, model.attn.embed_dim)
        return (torch.randn(shape),)

    layout = "BTF" if batch_first else "TBF"
    traced = trace(Attention, example, (8, 16), {"x": layout})
    assert not derive(traced.graph).issues


def test_shape_assert_uses_export_fallback_and_matches_fx_graph():
    class AssertLength(nn.Module):
        def __init__(self, width, assertion=True):
            super().__init__()
            self.proj = nn.Linear(4, width)
            self.assertion = assertion

        def forward(self, x):
            if self.assertion:
                assert x.shape[1] <= 8
            return self.proj(x)

    example = lambda m: (torch.randn(2, 3, 4),)  # noqa: E731
    torch.manual_seed(3)
    exported = trace(AssertLength, example, (8, 16), {"x": "BTF"})
    torch.manual_seed(3)
    symbolic = trace(lambda width: AssertLength(width, False), example, (8, 16), {"x": "BTF"})
    def structure(traced):
        return [(op.kind, tuple(x.name for x in op.inputs), op.output.name,
                 tuple(dim.name for dim in op.output.dims), None if op.param is None else op.param.name,
                 {key: value for key, value in op.attrs.items() if key != "parameter_map"})
                for op in traced.graph.ops]

    assert structure(exported) == structure(symbolic)
    assert exported.aliases == symbolic.aliases
    assert exported.parameter_layouts == symbolic.parameter_layouts
    assert parameterize(derive(exported.graph), ADAM) == parameterize(derive(symbolic.graph), ADAM)


def test_repeated_blocks_accepts_structurally_indexed_module_names():
    from collections import OrderedDict
    from tensor_engine.frontend import repeated_blocks

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)

        def forward(self, x):
            return x + self.linear(x)

    class Stack(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.layers = nn.Sequential(OrderedDict(
                (f"encoder_layer_{i}", Block()) for i in range(depth)))

    assert repeated_blocks(Stack(1), Stack(2)) == {"layers"}


class FunctionalNorms(nn.Module):
    def __init__(self, width, p=2, weighted=False):
        super().__init__()
        self.fc = nn.Linear(8, width)
        self.weight = nn.Parameter(torch.ones(width)) if weighted else None
        self.p = p

    def forward(self, x):
        x = self.fc(x)
        return F.rms_norm(F.normalize(x, p=self.p, dim=-1), (x.shape[-1],), self.weight, eps=1e-5)


class ParameterMath(nn.Module):
    def __init__(self, width, operation):
        super().__init__()
        self.fc = nn.Linear(8, width)
        self.a = nn.Parameter(torch.ones(width))
        self.b = nn.Parameter(torch.ones(width))
        self.operation = operation

    def forward(self, x):
        gain = {"sqrt": lambda: self.a.sqrt(), "square": lambda: self.a.square(),
                "sum": lambda: self.a + self.b}[self.operation]()
        return self.fc(x) * gain


def rules_for(build, example, layouts, free=None, check=True):
    t = trace(build, example, (32, 64), layouts, free, check=check)
    d = derive(t.graph)
    return t, d, parameterize(d, ADAM)


def test_graph_check_detects_a_wrong_executor_output(monkeypatch):
    from tensor_engine.torch_model import GraphModel

    original = GraphModel.forward

    def wrong(self, *args, **kwargs):
        outputs, recorded = original(self, *args, **kwargs)
        return [outputs[0] * 2], recorded

    monkeypatch.setattr(GraphModel, "forward", wrong)
    with pytest.raises(FrontendError, match="graph check output differs"):
        trace(MLP, lambda m: (torch.randn(2, 32),), (16, 32), {"x": "BF"})


@pytest.mark.parametrize("module", [False, True], ids=["functional", "module"])
def test_cross_entropy_traces_as_loss_primitive(module):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.readout = nn.Linear(width, 7)
            self.loss = nn.CrossEntropyLoss()

        def forward(self, x, target):
            logits = self.readout(x)
            return self.loss(logits, target) if module else F.cross_entropy(logits, target)

    traced = trace(Model, lambda m: (torch.randn(6, m.readout.in_features), torch.randint(0, 7, (6,))),
                   (8, 16), {"x": "BF", "target": "B"})
    loss = traced.graph.losses[traced.graph.loss_inputs[0]]
    assert loss.kind == "loss" and loss.attrs["loss"] == "cross_entropy"


def test_cross_entropy_rejects_label_smoothing():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, logits, target):
            return F.cross_entropy(logits, target, label_smoothing=0.5)

    with pytest.raises(FrontendError, match="label_smoothing"):
        trace(Model, lambda _: (torch.randn(2, 3), torch.zeros(2, dtype=torch.long)),
              (8, 16), {"logits": "BF", "target": "B"}, check=False)


def test_mse_traces_as_loss_primitive():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, 5)

        def forward(self, x, target):
            return F.mse_loss(self.proj(x), target)

    traced = trace(Model, lambda m: (torch.randn(2, 3, m.proj.in_features), torch.randn(2, 3, 5)),
                   (8, 16), {"x": "BTF", "target": "BTF"})
    assert traced.graph.losses[traced.graph.loss_inputs[0]].attrs["loss"] == "mse"


@pytest.mark.parametrize("input_scale", [1e-8, 1e-10])
def test_graph_check_detects_forward_corruption_in_small_output_entries(monkeypatch, input_scale):
    from tensor_engine.torch_model import GraphModel

    original = GraphModel.forward

    def wrong_small_entries(self, *args, **kwargs):
        outputs, recorded = original(self, *args, **kwargs)
        name = self.graph.return_inputs[0].name
        value = recorded[name][-1]
        corruption = torch.zeros_like(value)
        corruption[..., 1:] = 0.2 * value[..., 1:].detach()
        recorded[name][-1] = value + corruption
        from tensor_engine.torch_model import ForwardPredictions
        operands = [(outputs[0] + corruption, *outputs.operands[0][1:]), *outputs.operands[1:]]
        outputs = ForwardPredictions(self, operands)
        return outputs, recorded

    monkeypatch.setattr(GraphModel, "forward", wrong_small_entries)

    class ScalarGain(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(()))

        def forward(self, x):
            return x * self.gain

    example = lambda _model: (torch.tensor([[1.0, 1e-6, 1e-6]]) * input_scale,)  # noqa: E731
    with pytest.raises(FrontendError, match="graph check output differs"):
        trace(ScalarGain, example, (1, 2), {"x": "BF"})


def test_graph_check_compares_every_returned_tensor_and_gradient():
    class MultipleOutputs(nn.Module):
        def __init__(self, width, returns="multiple"):
            super().__init__()
            self.fc = nn.Linear(8, width, bias=False)
            self.o = nn.Linear(width, 4, bias=False)
            self.returns = returns

        def forward(self, x):
            h = torch.sigmoid(self.fc(x))
            o = self.o(h)
            if self.returns == "single":
                return o
            return (h, o) if self.returns == "reversed" else (o, h)

    example = lambda m: (torch.randn(2, 8),)
    traced = trace(MultipleOutputs, example, (16, 32), {"x": "BF"})
    assert len(traced.graph.return_inputs) == 2
    assert len(traced.graph.loss_inputs) == 1
    rules = parameterize(derive(traced.graph), ADAM)
    single = trace(lambda width: MultipleOutputs(width, "single"), example, (16, 32), {"x": "BF"})
    assert rules == parameterize(derive(single.graph), ADAM)
    assert rules["o.weight"].init_std == n(-1)
    assert rules["fc.weight"].eps == n(-1)
    reversed_trace = trace(lambda width: MultipleOutputs(width, "reversed"), example, (16, 32), {"x": "BF"})
    assert derive(reversed_trace.graph).issues == ["parameter o.weight does not affect the loss"]


@pytest.mark.parametrize("corruption", ["value", "gradient"])
def test_graph_check_detects_corruption_confined_to_second_output(monkeypatch, corruption):
    from tensor_engine.torch_model import GraphModel

    original = GraphModel.forward

    def wrong_second(self, *args, **kwargs):
        outputs, recorded = original(self, *args, **kwargs)
        name = self.graph.return_inputs[1].name
        value = recorded[name][-1]
        recorded[name][-1] = value * 2 if corruption == "value" else 2 * value - value.detach()
        return outputs, recorded

    monkeypatch.setattr(GraphModel, "forward", wrong_second)

    class SeparateOutputs(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.first = nn.Linear(3, width, bias=False)
            self.second = nn.Linear(3, width, bias=False)

        def forward(self, x):
            return self.first(x), self.second(x)

    message = "output differs" if corruption == "value" else "parameter gradient differs for 'second.weight'"
    with pytest.raises(FrontendError, match=message):
        trace(SeparateOutputs, lambda m: (torch.randn(2, 3),), (4, 8), {"x": "BF"})


def test_graph_check_preserves_rng_training_flags_and_gradients():
    built = []

    class State(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width)
            self.dropout = nn.Dropout()
            self.dropout.eval()
            self.fc.weight.grad = torch.ones_like(self.fc.weight)
            built.append(self)

        def forward(self, x):
            return self.dropout(self.fc(x))

    torch.manual_seed(41)
    trace(State, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, check=False)
    unchecked_state = torch.random.get_rng_state().clone()
    built.clear()
    torch.manual_seed(41)
    trace(State, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    assert torch.equal(torch.random.get_rng_state(), unchecked_state)
    assert built[0].training and not built[0].dropout.training
    assert torch.equal(built[0].fc.weight.grad, torch.ones_like(built[0].fc.weight))


def test_graph_check_replays_functional_dropout_in_training_mode():
    class FunctionalDropout(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width)

        def forward(self, x):
            return F.dropout(self.fc(x), p=0.25, training=True)

    trace(FunctionalDropout, lambda m: (torch.randn(3, 8),), (16, 32), {"x": "BF"})


def test_graph_check_enables_autograd_and_checks_constant_and_random_projections(monkeypatch):
    from tensor_engine.torch_model import GraphModel

    original = GraphModel.forward

    def wrong_jacobian(self, *args, **kwargs):
        outputs, recorded = original(self, *args, **kwargs)
        return [2 * output - output.detach() for output in outputs], recorded

    monkeypatch.setattr(GraphModel, "forward", wrong_jacobian)
    class OneOutput(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear = nn.Linear(3, 1)

        def forward(self, x):
            return self.linear(x)

    with torch.no_grad(), pytest.raises(FrontendError, match="parameter gradient differs"):
        trace(OneOutput, lambda m: (torch.randn(2, 3),), (1, 1), {"x": "BF"})


@pytest.mark.slow
@pytest.mark.parametrize("input_scale", [1e-4, 1e-8, 1e-10])
@pytest.mark.parametrize("corruption", ["all", "small"])
def test_graph_check_detects_gradient_corruption_for_large_outputs(monkeypatch, input_scale, corruption):
    from tensor_engine.torch_model import GraphModel

    original = GraphModel.forward

    def wrong_jacobian(self, *args, **kwargs):
        outputs, recorded = original(self, *args, **kwargs)
        for parameter in self.params.values():
            if parameter.ndim == 2:
                def corrupt(gradient):
                    if corruption == "all":
                        return 1.2 * gradient
                    cutoff = gradient.abs().median()
                    return torch.where(gradient.abs() <= cutoff, 1.2 * gradient, gradient)
                parameter.register_hook(corrupt)
        return outputs, recorded

    monkeypatch.setattr(GraphModel, "forward", wrong_jacobian)

    class WideLinear(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear = nn.Linear(3, width, bias=True)

        def forward(self, x):
            return self.linear(x)

    torch.manual_seed(42)
    with pytest.raises(FrontendError, match="parameter gradient differs"):
        trace(WideLinear, lambda m: (torch.randn(1024, 3) * input_scale,), (8192, 8192), {"x": "BF"})


@pytest.mark.parametrize("input_scale", [1e-4, 1e-8, 1e-10])
def test_graph_check_detects_corruption_in_small_gradient_columns(monkeypatch, input_scale):
    from tensor_engine.torch_model import GraphModel

    original = GraphModel.forward

    def wrong_columns(self, *args, **kwargs):
        outputs, recorded = original(self, *args, **kwargs)
        for parameter in self.params.values():
            if parameter.ndim == 2:
                parameter.register_hook(
                    lambda gradient: torch.cat((gradient[:, :1], 1.2 * gradient[:, 1:]), dim=1))
        return outputs, recorded

    monkeypatch.setattr(GraphModel, "forward", wrong_columns)

    class Linear(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear = nn.Linear(3, width, bias=False)

        def forward(self, x):
            return self.linear(x)

    def example(_model):
        x = torch.randn(32, 3) * input_scale
        x[:, 1:] *= 1e-6
        return (x,)

    with pytest.raises(FrontendError, match="parameter gradient differs"):
        trace(Linear, example, (16, 32), {"x": "BF"})


@pytest.mark.parametrize("input_scale", [1e-4, 1e-8, 1e-10])
def test_graph_check_detects_scalar_gain_gradient_corruption(monkeypatch, input_scale):
    from tensor_engine.torch_model import GraphModel

    original = GraphModel.forward

    def wrong_gain(self, *args, **kwargs):
        outputs, recorded = original(self, *args, **kwargs)
        for parameter in self.params.values():
            if parameter.numel() == 1:
                parameter.register_hook(lambda gradient: 1.2 * gradient)
        return outputs, recorded

    monkeypatch.setattr(GraphModel, "forward", wrong_gain)

    class ScalarGain(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(()))

        def forward(self, x):
            return x * self.gain

    example = lambda _model: (torch.ones(32, 128) * input_scale,)  # noqa: E731
    with pytest.raises(FrontendError, match="parameter gradient differs"):
        trace(ScalarGain, example, (1, 2), {"x": "BF"})


def test_parameter_maps_on_unsupported_parameter_kinds_are_rejected():
    class SquaredBias(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.bias = nn.Parameter(torch.ones(width))

        def forward(self, x):
            return x + self.bias.square()

    with pytest.raises(FrontendError, match="parameter map.*unsupported for bias"):
        trace(SquaredBias, lambda m: (torch.randn(2, m.bias.numel()),), (4, 8), {"x": "BF"})


@pytest.mark.parametrize("linear", [False, True])
def test_graph_check_accepts_fully_frozen_models(linear):
    class FrozenModel(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.layer = nn.Linear(3, width) if linear else nn.Identity()

        def forward(self, x):
            return self.layer(x)

    def frozen(width):
        model = FrozenModel(width)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model

    trace(frozen, lambda m: (torch.randn(2, 3),), (3, 3), {"x": "BF"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_graph_check_loads_parameters_on_cuda():
    class CudaLinear(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear = nn.Linear(8, width)

        def forward(self, x):
            return self.linear(x)

    trace(lambda width: CudaLinear(width).cuda(), lambda m: (torch.randn(2, 8, device="cuda"),),
          (16, 32), {"x": "BF"})


def test_graph_check_maps_multiple_integer_placeholders():
    class TwoIds(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a = nn.Embedding(11, width)
            self.b = nn.Embedding(13, width)

        def forward(self, left, right):
            return self.a(left) + self.b(right)

    trace(TwoIds, lambda m: (torch.randint(0, 11, (2, 3)), torch.randint(0, 13, (2, 3))),
          (16, 32), {"left": "BT", "right": "BT"})


def test_graph_check_can_be_explicitly_disabled(monkeypatch):
    from tensor_engine.torch_model import GraphModel

    monkeypatch.setattr(GraphModel, "forward", lambda self, *args, **kwargs: (_ for _ in ()).throw(RuntimeError()))
    trace(MLP, lambda m: (torch.randn(2, 32),), (16, 32), {"x": "BF"}, check=False)


def test_parameter_only_math_is_explicit():
    example = lambda m: (torch.randn(2, 8),)  # noqa: E731
    traced = trace(lambda width: ParameterMath(width, "sqrt"), example, (16, 32), {"x": "BF"})
    assert "a" in traced.graph.params
    squared = trace(lambda width: ParameterMath(width, "square"), example, (16, 32), {"x": "BF"})
    assert "a" in squared.constant_parameter_maps
    with pytest.raises(FrontendError, match=r"parameters \['a', 'b'\]"):
        trace(lambda width: ParameterMath(width, "sum"), example, (16, 32), {"x": "BF"})


@pytest.mark.parametrize("caller_mode", [torch.enable_grad, torch.no_grad, torch.inference_mode])
def test_parameter_map_changes_predicted_gain_value_and_gradient_law(caller_mode):
    from types import SimpleNamespace
    from tensor_engine.primitives.gain import Gain
    from tensor_engine.step_constants import Stat

    class SquaredGain(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.full((width,), 2.0))

        def forward(self, x):
            return x * self.gain.square()

    traced = trace(SquaredGain, lambda m: (torch.randn(2, m.gain.numel()),), (4, 8), {"x": "BF"})
    op = next(op for op in traced.graph.ops if op.kind == "gain")
    ctx = SimpleNamespace(init_scale=lambda operation: 1.0, numel=lambda dims: 4,
                          multiplier=lambda operation: 3.0)
    effective = torch.tensor(3.0, requires_grad=True)
    reference = effective.square()
    with caller_mode():
        assert Gain().predict(op, [(1.0, 0.0)], ctx)[0] == reference.item()
    sc = SimpleNamespace(ctx=ctx, uses=lambda operation: 1.0, pair_correlation=lambda x: 0.0,
                         coherence=lambda x, g: None)
    with caller_mode():
        law = Gain().first_step(op, [Stat(1.0)], (reference.item(), 0.0), sc).gradient(Stat(1.0))
    # The map sees the effective value 1 * 3, while its stored parameter still contributes through the multiplier.
    assert law.multiplier == pytest.approx(3 * torch.autograd.grad(reference, effective)[0].item())


def test_tensor_parameter_map_prediction_and_gradient_match_model():
    from types import SimpleNamespace
    from tensor_engine.primitives.gain import Gain
    from tensor_engine.step_constants import Stat

    class OffsetGain(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(4))
            self.register_buffer("offset", torch.ones(4))

        def forward(self, x):
            return x * (self.gain + self.offset)

    traced = trace(OffsetGain, lambda m: (torch.randn(2, m.gain.numel()),), (4, 8), {"x": "BF"})
    op = next(op for op in traced.graph.ops if op.kind == "gain")
    ctx = SimpleNamespace(init_scale=lambda operation: 1.0, numel=lambda dims: 4,
                          multiplier=lambda operation: 3.0)
    model = OffsetGain(4).double()
    model.gain = nn.Parameter(torch.full((4,), 3.0, dtype=torch.float64))
    x = torch.tensor([[1., -1., 1., -1.]], dtype=torch.float64, requires_grad=True)
    output = model(x)
    predicted = Gain().predict(op, [(1.0, 0.0)], ctx)
    assert predicted[0] == pytest.approx(output.square().mean().sqrt().item())
    sc = SimpleNamespace(ctx=ctx, uses=lambda operation: 1.0, pair_correlation=lambda x: 0.0,
                         coherence=lambda x, g: None)
    rule = Gain().first_step(op, [Stat(1.0)], predicted, sc)
    law = rule.gradient(Stat(1.0))
    effective_grad, input_grad = torch.autograd.grad(output.sum(), (model.gain, x))
    assert torch.allclose(torch.full_like(effective_grad, law.multiplier), 3 * effective_grad / x.detach()[0])
    assert law.grad_f2() == pytest.approx((3 * effective_grad).square().sum().item())
    assert rule.backward(Stat(1.0))[0].rms == pytest.approx(input_grad.square().mean().sqrt().item())


@pytest.mark.parametrize("caller_mode", [torch.enable_grad, torch.no_grad, torch.inference_mode])
def test_mapped_norm_and_default_epsilon_use_execution_initialization_and_dtype(caller_mode):
    from types import SimpleNamespace
    from tensor_engine.primitives.norm import Norm
    from tensor_engine.step_constants import Stat

    class SquaredNormGain(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.full((width,), 2.0))

        def forward(self, x):
            return F.rms_norm(x, (x.shape[-1],), self.gain.square(), eps=None)

    traced = trace(SquaredNormGain, lambda m: (torch.randn(2, m.gain.numel()),),
                   (4, 8), {"x": "BF"})
    op = next(op for op in traced.graph.ops if op.kind == "norm")
    ctx = SimpleNamespace(init_scale=lambda operation: 1.0, numel=lambda dims: 4,
                          multiplier=lambda operation: 3.0, dtype=torch.float64)
    expected = 1e-5 / (1e-10 + torch.finfo(torch.float64).eps) ** 0.5
    with caller_mode():
        assert Norm().predict(op, [(1e-5, 0.0)], ctx)[0] == pytest.approx(9 * expected)
    sc = SimpleNamespace(ctx=ctx, uses=lambda operation: 1.0, pair_correlation=lambda x: 0.0,
                         coherence=lambda x, g: None)
    with caller_mode():
        law = Norm().first_step(op, [Stat(1e-5)], (9 * expected, 0.0), sc).gradient(Stat(1.0))
    effective = torch.tensor(3.0, requires_grad=True)
    derivative = torch.autograd.grad(effective.square(), effective)[0].item()
    assert law.multiplier == pytest.approx(3 * derivative)


def test_parameter_detachment_and_value_maps_are_per_use():
    class PerUse(nn.Module):
        def __init__(self, width, mapped=False):
            super().__init__()
            self.fc = nn.Linear(8, width, bias=False)
            self.gain = nn.Parameter(torch.ones(width))
            self.mapped = mapped

        def forward(self, x):
            h = self.fc(x)
            if self.mapped:
                return h * self.gain.sqrt() + h * self.gain.square()
            return h * self.gain + h * self.gain.detach()

    example = lambda m: (torch.randn(2, 8),)
    detached = trace(lambda width: PerUse(width), example, (16, 32), {"x": "BF"})
    assert detached.graph.params["gain"].trainable
    trace(lambda width: PerUse(width, mapped=True), example, (16, 32), {"x": "BF"})


def test_detached_parameter_use_does_not_reach_the_designated_loss():
    class DetachedFirst(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width, bias=False)
            self.gain = nn.Parameter(torch.ones(width))

        def forward(self, x):
            h = self.fc(x)
            return h * self.gain.detach(), h * self.gain

    traced = trace(DetachedFirst, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    assert "parameter gain does not affect the loss" in derivation.issues
    assert "gain" not in derivation.params


def test_graph_model_executes_parameter_map_chains_after_perturbation():
    class MappedBranches(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width, bias=False)
            self.gain = nn.Parameter(torch.ones(width))

        def forward(self, x):
            h = self.fc(x)
            return h * self.gain.sqrt() + h * self.gain.square()

    example = lambda m: (torch.randn(2, 8),)  # noqa: E731
    traced = trace(lambda width: ParameterMath(width, "square"), example, (16, 32), {"x": "BF"})
    model = ParameterMath(16, "square")
    engine, _ = _build_check_graph(traced, model)
    with torch.no_grad():
        model.a.fill_(4)
        engine.params[engine.key("a", 0)].fill_(4)
    x = torch.randn(2, 8)
    output = model(x)
    graph_output, _ = engine(None, inputs={"x": x})
    assert torch.allclose(output, graph_output[0])

    traced = trace(MappedBranches, example, (16, 32), {"x": "BF"})
    model = MappedBranches(16)
    engine, _ = _build_check_graph(traced, model)
    with torch.no_grad():
        model.gain.fill_(4)
        engine.params[engine.key("gain", 0)].fill_(4)
    output = model(x)
    graph_output, _ = engine(None, inputs={"x": x})
    assert torch.allclose(output, graph_output[0])


class ParameterOperation(nn.Module):
    def __init__(self, width, operation, dtype=torch.float32, noncontiguous=False):
        super().__init__()
        weight = torch.ones(width, width * 2, dtype=dtype)[:, ::2] if noncontiguous else torch.ones(width, width,
                                                                                                     dtype=dtype)
        self.weight = nn.Parameter(weight)
        self.operation = operation
        self.register_buffer("ones", torch.ones_like(weight, dtype=torch.float32))

    def forward(self, x):
        w = self.weight
        if self.operation == "t": w = w.t()
        elif self.operation == "t_exp": w = w.t().exp()
        elif self.operation == "T_exp": w = w.T.exp()
        elif self.operation == "t_mul": w = w.t() * 2
        elif self.operation == "T": w = w.T
        elif self.operation == "transpose": w = w.transpose(0, 1)
        elif self.operation == "squeeze": w = w.unsqueeze(0).squeeze(0)
        elif self.operation == "flatten": w = w.flatten().reshape(w.shape)
        elif self.operation == "reshape": w = torch.reshape(w, w.shape)
        elif self.operation == "detach": w = w.detach()
        elif self.operation == "shape": w = w.reshape(w.shape[0], w.shape[1])
        elif self.operation == "size": w = w.reshape(w.size(0), w.size(1))
        elif self.operation == "neg": w = -w
        elif self.operation == "mul": w = w * 2.0
        elif self.operation == "abs": w = w.abs()
        elif self.operation == "sqrt": w = w.sqrt()
        elif self.operation == "exp": w = w.exp()
        elif self.operation == "float": w = w.float()
        elif self.operation == "to_float": w = w.to(torch.float32)
        elif self.operation == "bf16_float": w = w.to(torch.bfloat16).float()
        elif self.operation == "to_double": w = w.to(torch.float64)
        elif self.operation == "ones_like": w = torch.ones_like(w, dtype=torch.float32)
        elif self.operation == "softmax_dtype": w = torch.softmax(w.view(-1, 1), 1, dtype=torch.float32).view(w.shape)
        elif self.operation == "ones_buffer": w = w * self.ones
        elif self.operation == "to_int": w = w.to(torch.int32)
        elif self.operation == "overflow": w = (w * 30).exp()
        elif self.operation == "sigmoid": w = torch.sigmoid(w)
        elif self.operation == "softplus": w = F.softplus(w)
        elif self.operation == "dropout": w = F.dropout(w, 0.5, training=True)
        elif self.operation == "sum": w = w.sum()
        elif self.operation == "mean": w = w.mean()
        elif self.operation == "norm": w = w.norm()
        elif self.operation == "cumsum": w = w.cumsum(0)
        elif self.operation == "max": w = w.max()
        elif self.operation == "floor": w = w.floor()
        elif self.operation == "sign": w = w.sign()
        elif self.operation == "round": w = w.round()
        elif self.operation == "clamp": w = w.clamp(max=0.5)
        elif self.operation == "bool": w = w > 0
        return x * w if self.operation in {"sum", "mean", "norm", "max"} else x * w[0]


@pytest.mark.parametrize("operation", ["t", "T", "transpose", "squeeze", "flatten", "reshape", "detach",
                                       "shape", "size", "neg", "mul", "abs", "exp", "sigmoid", "softplus"])
def test_parameter_operations_are_classified_structurally(operation):
    traced = trace(lambda width: ParameterOperation(width, operation),
                   lambda m: (torch.randn(2, m.weight.shape[1]),),
                   (16, 32), {"x": "BF"}, check=False)  # direct indexing is not retained for GraphModel loading
    if operation in {"neg", "mul", "abs", "exp", "sigmoid", "softplus"}:
        assert traced.constant_parameter_maps == {"weight"}
        rules = parameterize(derive(traced.graph), ADAM, gauge=UnitInit())
        rules["weight"] = replace(rules["weight"], multiplier=Mono.of(width=-1))
        with pytest.raises(ValueError, match="value-changing map.*unit multiplier"):
            traced.apply_multipliers(ParameterOperation(64, operation), rules, 64)
    else:
        assert not traced.constant_parameter_maps


@pytest.mark.parametrize("operation", ["t_exp", "T_exp", "t_mul"])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_value_maps_after_noncontiguous_parameter_views(operation, noncontiguous):
    traced = trace(lambda width: ParameterOperation(width, operation, noncontiguous=noncontiguous),
                   lambda m: (torch.randn(2, m.weight.shape[1]),), (16, 32), {"x": "BF"}, check=False)
    assert traced.constant_parameter_maps == {"weight"}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("operation", ["sigmoid", "sqrt", "softplus"])
def test_low_precision_regular_parameter_maps_are_probed_robustly(dtype, operation):
    traced = trace(lambda width: ParameterOperation(width, operation, dtype=dtype),
                   lambda m: (torch.ones(2, m.weight.shape[1], dtype=dtype),), (16, 32), {"x": "BF"}, check=False)
    assert traced.constant_parameter_maps == {"weight"}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("operation", ["float", "to_float", "bf16_float", "to_double"])
def test_random_low_precision_parameter_casts_pass_through(dtype, operation):
    def build(width):
        model = ParameterOperation(width, operation, dtype=dtype)
        with torch.no_grad():
            model.weight.normal_()
        return model

    traced = trace(build, lambda m: (torch.ones(2, m.weight.shape[1]),), (16, 32), {"x": "BF"}, check=False)
    assert not traced.constant_parameter_maps
    assert set(traced.graph.params) == {"weight"}


@pytest.mark.parametrize("operation, dtype, reason", [
    ("ones_like", torch.bfloat16, "not an elementwise map"),
    ("ones_like", torch.float64, "not an elementwise map"),
    ("softmax_dtype", torch.bfloat16, "not an elementwise map"),
        ("ones_buffer", torch.bfloat16, "requires a fixed O\\(1\\) initial constant"),
    ("to_int", torch.float32, "not an elementwise map"),
])
def test_dtype_changing_noncasts_are_rejected(operation, dtype, reason):
    def build(width):
        model = ParameterOperation(width, operation, dtype=dtype)
        if operation == "ones_buffer":
            with torch.no_grad():
                model.weight.normal_()
        return model

    with pytest.raises(FrontendError, match=reason):
        trace(build, lambda m: (torch.ones(2, m.weight.shape[1]),), (16, 32), {"x": "BF"})


@pytest.mark.parametrize("operation", ["sum", "mean", "norm", "cumsum", "max", "floor", "sign", "round",
                                       "clamp", "bool"])
def test_non_elementwise_or_singular_parameter_operations_are_rejected(operation):
    expected = "must return a tensor" if operation == "bool" else "not an elementwise map"
    with pytest.raises(FrontendError, match=rf"{expected}.*'weight'|'weight'.*{expected}"):
        trace(lambda width: ParameterOperation(width, operation),
              lambda m: (torch.randn(2, m.weight.shape[1]),), (16, 32), {"x": "BF"})


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_cast_probing_preserves_buffers_and_recorded_values(dtype, monkeypatch):
    from tensor_engine.frontend import _Recorder

    class CopyParameter(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.arange(1, width + 1, dtype=dtype))
            self.register_buffer("buf", self.weight.detach().float().clone())

        def forward(self, x):
            w = self.buf.copy_(self.weight)
            return x * w.to(torch.float64)

    records = []
    models = []
    original_run = _Recorder.run

    def record_run(recorder, *args, **kwargs):
        result = original_run(recorder, *args, **kwargs)
        snapshots = {name: value.detach().clone() for name, value in recorder.values.items()
                     if isinstance(value, torch.Tensor)}
        records.append((recorder.values, snapshots))
        return result

    def build(width):
        model = CopyParameter(width)
        models.append((model, model.buf.clone()))
        return model

    monkeypatch.setattr(_Recorder, "run", record_run)
    # The buffer copy is a trace-probing fixture; the IR intentionally models the parameter use, not mutation.
    traced = trace(build, lambda m: (torch.ones(2, m.weight.numel()),), (16, 32), {"x": "BF"}, check=False)
    assert not traced.constant_parameter_maps
    assert len(records) == 2
    for model, before in models:
        assert torch.equal(model.buf, before)
    for values, snapshots in records:
        for name, before in snapshots.items():
            assert torch.equal(values[name], before), name


def test_parameter_probing_preserves_global_rng_state():
    graph = torch.fx.Graph()
    source_node = graph.placeholder("weight")
    node = graph.call_function(F.dropout, (source_node,), {"p": 0.5, "training": True})
    source = torch.ones(8, 8)
    output = F.dropout(source, p=0.5, training=True)
    torch.manual_seed(123)
    before = torch.random.get_rng_state().clone()
    with pytest.raises(FrontendError, match="not an elementwise map"):
        _parameter_operation(node, {source_node.name: source}, source_node, source, output, {}, "weight")
    assert torch.equal(torch.random.get_rng_state(), before)


def test_functional_norm_arguments_are_not_silently_changed():
    example = lambda m: (torch.randn(2, 8),)  # noqa: E731
    with pytest.raises(FrontendError, match="only p=2"):
        trace(lambda width: FunctionalNorms(width, p=1), example, (16, 32), {"x": "BF"})
    traced = trace(lambda width: FunctionalNorms(width, weighted=True), example, (16, 32), {"x": "BF"})
    norm = next(op for op in traced.graph.ops if op.kind == "norm" and op.param is not None)
    assert norm.param.name == "weight"


def test_functional_rms_norm_accepts_a_constant_gain():
    class ConstantGain(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width)
            self.register_buffer("gain", torch.full((width,), 2.0))

        def forward(self, x):
            x = self.fc(x)
            return F.rms_norm(x, (x.shape[-1],), self.gain)

    traced = trace(ConstantGain, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    assert "gain" not in traced.graph.params


def test_mlp_is_mup():
    _, d, r = rules_for(MLP, lambda m: (torch.randn(4, 32),), {"x": "BF"})
    assert d.issues == [] and d.lazy() == {}
    assert (r["fc1.weight"].init_std, r["fc1.weight"].lr) == (Mono(), Mono())
    assert (r["fc2.weight"].init_std, r["fc2.weight"].lr) == (n("-1/2"), n(-1))
    assert (r["head.weight"].init_std, r["head.weight"].lr) == (n(-1), n(-1))


def test_gpt_heads_scaling_is_mup():
    _, d, r = rules_for(GPT, TOKENS, {"idx": "BT"})
    assert d.issues == [] and d.lazy() == {}
    for name in ("h.0.c_attn.weight", "h.0.c_proj.weight", "h.1.c_fc.weight", "h.1.c_out.weight"):
        assert (r[name].init_std, r[name].lr, r[name].eps) == (n("-1/2"), n(-1), n(-1)), name
    for name in ("wte.weight", "wpe.weight"):
        assert (r[name].init_std, r[name].lr) == (Mono(), Mono())
    assert (r["lm_head.weight"].init_std, r["lm_head.weight"].lr) == (n(-1), n(-1))


@pytest.mark.parametrize("check", [False, True])
def test_cnn_channel_normalization_executes_pooling(check):
    traced = trace(CNN, lambda _: (torch.randn(2, 3, 8, 8),), (32, 64), {"x": "BCHW"}, check=check)
    assert traced.graph.loss_inputs[0].position_axes == 0


class DepthwiseSeparableCNN(nn.Module):
    """The MobileNet pattern, kept local so the test does not depend on torchvision."""

    def __init__(self, width):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 1)
        self.depthwise = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.pointwise = nn.Conv2d(width, 2 * width, 1)
        self.head = nn.Linear(2 * width, 10)

    def forward(self, x):
        x = F.relu6(self.stem(x))
        x = F.relu6(self.depthwise(x))
        x = F.relu6(self.pointwise(x))
        x = F.avg_pool2d(x, x.shape[-2:])
        return self.head(x.flatten(1))


@pytest.mark.parametrize("check", [False, True])
def test_depthwise_separable_cnn_pooling_executes(check):
    traced = trace(DepthwiseSeparableCNN, lambda _: (torch.randn(2, 3, 8, 8),), (8, 16),
                   {"x": "BCHW"}, check=check)
    assert traced.graph.loss_inputs[0].position_axes == 0


class GroupedCNN(nn.Module):
    def __init__(self, width, groups, multiplier):
        super().__init__()
        groups = width if groups == "depthwise" else groups
        self.conv = nn.Conv2d(width, multiplier * width, 3, groups=groups, bias=False)

    def forward(self, x):
        return self.conv(x).flatten(2).transpose(1, 2)


@pytest.mark.parametrize(("groups", "multiplier", "member_shape", "dimensions", "fan", "group_scale", "exponents", "concrete_fans"), [
    (2, 2, (2, 8), (2, 32, 16, 9), n(1), Mono(), (n("-1/2"), n(-1)), (36, 8)),
    ("depthwise", 1, (8, 1), (32, 1, 1, 9), Mono(), n(1), (Mono(), Mono()), (9, 1)),
    ("depthwise", 2, (8, 2), (32, 2, 1, 9), Mono(), n(1), (Mono(), Mono()), (9, 2)),
])
def test_grouped_convolution_dimensions_fans_and_adam_rules(groups, multiplier, member_shape, dimensions, fan,
                                                             group_scale, exponents, concrete_fans):
    build = lambda width: GroupedCNN(width, groups, multiplier)  # noqa: E731
    images = lambda m: (torch.randn(1, m.conv.in_channels, 8, 8),)  # noqa: E731
    traced, derivation, rules = rules_for(build, images, {"x": "BCHW"}, check=False)
    param = traced.graph.params["conv.weight"]
    assert derivation.issues == [] and derivation.lazy() == {}
    assert (param.fan_in, param.fan_out) == (fan, fan)
    # Give every dimension its own axis to retain fixed factors in the fan properties.
    concrete = replace(param,
                       in_dims=tuple(replace(d, size=Mono.of(**{d.name: 1})) for d in param.in_dims),
                       out_dims=tuple(replace(d, size=Mono.of(**{d.name: 1})) for d in param.out_dims))
    sizes_at_eight = {d.name: traced.base_sizes[d.name] * d.size.value({"width": 8 / 32})
                      for d in param.shape}
    assert (concrete.fan_in.value(sizes_at_eight), concrete.fan_out.value(sizes_at_eight)) == concrete_fans
    assert tuple(dim.size for dim in param.group_dims) == (group_scale,)
    assert tuple(traced.base_sizes[dim.name] for dim in param.shape) == dimensions
    assert (rules["conv.weight"].init_std, rules["conv.weight"].lr) == exponents
    group = traced.param_groups(build(8), rules, 8, 0.01, optimizer=ADAM)[0]
    assert group["member_shape"] == member_shape


@pytest.mark.parametrize(("groups", "multiplier", "member_shape"), [
    (2, 2, (2, 8, 36)),
    ("depthwise", 1, (8, 1, 9)),
    ("depthwise", 2, (8, 2, 9)),
])
@pytest.mark.parametrize("descriptor", [MUON, Sphere(MUON)])
def test_grouped_convolution_optimizer_matches_independent_member_updates(groups, multiplier, member_shape,
                                                                         descriptor):
    from tensor_engine.torch_optim import EngineOptimizer

    build = lambda width: GroupedCNN(width, groups, multiplier)  # noqa: E731
    images = lambda m: (torch.randn(1, m.conv.in_channels, 8, 8),)  # noqa: E731
    traced = trace(build, images, (8, 16), {"x": "BCHW"}, check=False)
    rules = parameterize(derive(traced.graph), descriptor)
    model = build(8)
    group = traced.param_groups(model, rules, 8, 0.1, optimizer=descriptor)[0]
    assert group["member_shape"] == member_shape[:2]
    expected = torch.linspace(-0.4, 0.7, model.conv.weight.numel()).reshape(member_shape)
    with torch.no_grad():
        model.conv.weight.copy_(expected.view_as(model.conv.weight))
    radius = expected.norm(dim=(1, 2), keepdim=True)
    momentum = torch.zeros_like(expected)
    optimizer = EngineOptimizer([group], momentum=0.8, eps=1e-7)
    coordinates = torch.arange(expected.numel()).reshape(member_shape)
    for step in range(3):
        gradient = torch.sin(coordinates * (0.13 + 0.07 * step) + step) + 0.2 * step
        model.conv.weight.grad = gradient.reshape_as(model.conv.weight).clone()
        momentum = 0.8 * momentum + gradient
        directions = []
        for filtered in gradient + 0.8 * momentum:
            direction = filtered / (filtered.norm() + 1e-7)
            for _ in range(5):
                gram = direction @ direction.T
                direction = 3.4445 * direction + (-4.7750 * gram + 2.0315 * gram @ gram) @ direction
            directions.append(direction)
        direction = torch.stack(directions)
        if isinstance(descriptor, Sphere):
            direction = direction * radius / direction.norm(dim=(1, 2), keepdim=True)
        expected = expected - group["lr"] * direction
        if isinstance(descriptor, Sphere):
            expected = expected * radius / expected.norm(dim=(1, 2), keepdim=True)
        optimizer.step()
        torch.testing.assert_close(model.conv.weight, expected.reshape_as(model.conv.weight))


def test_hand_built_grouped_convolution_requires_spatial_attributes():
    from tensor_engine.graph import Graph
    from tensor_engine.primitives.grouped import Grouped
    g = Graph()
    groups, out, inp, kernel = (g.dim(name) for name in ("groups", "out", "inp", "kernel"))
    x = g.input("x", (groups, inp), encoding="dense")
    x.position_axes = 2
    x.position_sizes = (Mono(), Mono())
    y = g.grouped_conv(x, groups, out, inp, kernel, "weight", out)
    with pytest.raises(NotImplementedError, match="grouped convolution weight: spatial attributes were not recorded"):
        Grouped().run(y.producer, [torch.randn(1)], torch.randn(1), None)


@pytest.mark.parametrize(("module", "functional", "argument"), [
    (nn.AvgPool2d, F.avg_pool2d, 8),
    (nn.MaxPool2d, F.max_pool2d, 8),
    (nn.AdaptiveAvgPool2d, F.adaptive_avg_pool2d, (1, 1)),
    (nn.AdaptiveMaxPool2d, F.adaptive_max_pool2d, (1, 1)),
])
def test_spatial_pooling_executes(module, functional, argument):
    class Pool(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1)
            self.head = nn.Linear(width, 2)
            self.pool = module(argument)

        def forward(self, x):
            return self.head(self.pool(self.conv(x)).flatten(1))

    class FunctionalPool(Pool):
        def forward(self, x):
            return self.head(functional(self.conv(x), argument).flatten(1))

    example = lambda m: (torch.randn(2, 3, 8, 8),)  # noqa: E731
    for build in (Pool, FunctionalPool):
        for check in (False, True):
            traced = trace(build, example, (8, 16), {"x": "BCHW"}, check=check)
            assert traced.graph.loss_inputs[0].position_axes == 0


@pytest.mark.parametrize("functional", [False, True])
def test_spatial_pooling_rejects_invalid_layout_and_growing_axes(functional):
    class Pool(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.width = width

        def forward(self, x):
            return F.adaptive_avg_pool2d(x, (1, 1)) if functional else self.pool(x)

    with pytest.raises(FrontendError, match="pooling an input|pools over positions"):
        trace(Pool, lambda m: (torch.randn(2, 8, 3, 8),), (8, 16), {"x": "BHWC"})
    with pytest.raises(FrontendError, match="pooling an input|pools over positions"):
        trace(Pool, lambda m: (torch.randn(2, 3, m.width, 8),), (8, 16), {"x": "BCHW"})


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize(("module", "pool"), [
    (nn.AdaptiveAvgPool2d, F.adaptive_avg_pool2d),
    (nn.AdaptiveMaxPool2d, F.adaptive_max_pool2d),
])
def test_adaptive_pooling_rejects_growing_output_with_fixed_input(functional, module, pool):
    class Pool(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.size = (width, 1)
            self.pool = module(self.size)

        def forward(self, x):
            return pool(x, self.size) if functional else self.pool(x)

    with pytest.raises(FrontendError, match="pooling an input|pools over positions"):
        trace(Pool, lambda m: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"})


def test_batchnorm_channel_layout_check_modes():
    for check in (False, True):
        with pytest.raises(FrontendError, match="BatchNorm in eval"):
            trace(lambda width: CNN(width).eval(), lambda _: (torch.randn(2, 3, 8, 8),),
                  (8, 16), {"x": "BCHW"}, check=check)
        traced = trace(lambda width: CNN(width).train(), lambda _: (torch.randn(2, 3, 8, 8),),
                       (8, 16), {"x": "BCHW"}, check=check)
        assert any(op.kind == "spatial_pool" for op in traced.graph.ops)


class MeanPooled(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc, self.head = nn.Linear(3, width), nn.Linear(width, 10)

    def forward(self, x):                      # x: (B, T, 3)
        return self.head(self.fc(x).mean(dim=1))


def test_pooling_needs_a_fixed_number_of_pooled_positions():
    """Average / max pooling and means over positions are the identity on exponents only for a fixed pooled
    count; images (or sequences) whose size changes between builds are refused."""
    with pytest.raises(FrontendError, match="pools over positions"):
        trace(CNN, lambda m: (torch.randn(2, 3, m.conv1.out_channels // 4, m.conv1.out_channels // 4),), (32, 64),
              {"x": "BCHW"})
    with pytest.raises(FrontendError, match="mean.*no physical execution"):
        trace(MeanPooled, lambda m: (torch.randn(2, 8, 3),), (32, 64), {"x": "BTF"}, check=False)
    with pytest.raises(FrontendError, match="differs between builds"):
        trace(MeanPooled, lambda m: (torch.randn(2, m.fc.out_features, 3),), (32, 64), {"x": "BTF"})


IMAGES = lambda m: (torch.randn(2, 3, 32, 32),)  # noqa: E731


def vit_rules(build):
    # Patch embedding uses a spatial convolution, which GraphModel does not execute.
    t = trace(lambda w: build(w, n_layer=1), IMAGES, (64, 128), {"x": "BCHW"}, stacks={"blocks": "depth"},
              check=False)
    d = derive(t.graph)
    assert d.issues == []
    return t, parameterize(d, ADAM)


def same_rules(r, reference, names=None):
    for k in names or reference:
        assert (r[k].init_std, r[k].lr, r[k].eps) == (reference[k].init_std, reference[k].lr, reference[k].eps), k


class FlattenViT(ViT):
    """The usual patch embedding code: flatten(2) of the (H, W) position grid, then transpose."""

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embed(torch.arange(0, x.shape[1], device=x.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def test_flattening_position_axes_gives_one_position_axis():
    _, reference = vit_rules(ViT)
    _, r = vit_rules(FlattenViT)
    same_rules(r, reference)


class TableViT(FlattenViT):
    """A learned position table added as a raw (1, N, D) parameter, and a learned (D,) offset."""

    def __init__(self, width: int, **kwargs):
        super().__init__(width, **kwargs)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, width) * 0.02)
        self.shift = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos + self.shift
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def test_a_parameter_added_is_a_position_table_or_a_bias():
    """x + P: varying along positions, P is an embedding of the position ids (the rules of the nn.Embedding
    table it replaces); constant along them, a bias."""
    _, reference = vit_rules(FlattenViT)
    t, r = vit_rules(TableViT)
    same_rules(r, reference, [k for k in reference if k != "pos_embed.weight"])
    table = reference["pos_embed.weight"]
    assert (r["pos"].init_std, r["pos"].lr) == (table.init_std, table.lr)
    assert sorted(x.encoding for x in t.graph.tensors.values() if x.producer is None) == ["dense", "position_index"]
    assert t.generated_inputs == {"add_pos_ids": ("transpose", (0, 1))}
    assert "pos" in t.transposed
    (shift,) = [op for op in t.graph.ops if op.param is not None and op.param.name == "shift"]
    assert shift.kind == "bias" and shift.param.zero_init


class ClsViT(TableViT):
    """A CLS token concatenated before the patches; the head reads it."""

    def __init__(self, width: int, **kwargs):
        super().__init__(width, **kwargs)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.pos = nn.Parameter(torch.randn(1, self.n_patches + 1, width) * 0.02)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x)[:, 0])


def test_a_cls_token_is_an_embedding_of_one_constant_id():
    _, reference = vit_rules(TableViT)
    t, r = vit_rules(ClsViT)
    same_rules(r, reference, [k for k in reference if k != "shift"])
    (cat,) = [op for op in t.graph.ops if op.kind == "concat"]
    assert cat.attrs["along"] == "positions"
    (cls,) = [op for op in t.graph.ops if op.param is not None and op.param.name == "cls"]
    assert cls.kind == "linear" and cls.inputs[0].encoding == "one_hot" and cls.param.zero_init
    assert [d.size for d in cls.param.in_dims] == [Mono()]          # one id
    assert r["cls"].lr == reference["pos"].lr                        # a fixed-fan-in embedding, like the table


class TokenMixer(nn.Module):
    def __init__(self, width: int, raw: bool = False):
        super().__init__()
        self.raw = raw
        self.emb, self.head = nn.Embedding(64, width), nn.Linear(width, 64)
        self.mix = nn.Linear(16, 16)
        self.mix_matrix = nn.Parameter(torch.randn(16, 16) / 4)

    def forward(self, idx):
        x = self.emb(idx)
        x = self.mix_matrix @ x if self.raw else self.mix(x.transpose(1, 2)).transpose(1, 2)
        return self.head(x)


def test_token_mixing_is_refused_with_a_clear_error():
    for raw in (False, True):
        with pytest.raises(FrontendError, match="token mixing"):
            trace(lambda w: TokenMixer(w, raw), TOKENS, (32, 64), {"idx": "BT"})


def test_tied_head_gets_derived_multiplier():
    _, d, r = rules_for(lambda w: GPT(w, tied=True), TOKENS, {"idx": "BT"}, free={"lm_head": ("width",)})
    assert d.issues == [] and d.factors["lm_head"] == n(-1)
    assert r["wte.weight"].lr == Mono() and r["wte.weight"].eps == n(-1)


def test_tied_head_without_multiplier_uses_final_norm_instead():
    """No head multiplier in the code: the final LayerNorm's gain takes the 1/width role."""
    _, d, r = rules_for(lambda w: GPT(w, tied=True), TOKENS, {"idx": "BT"})
    assert d.issues == [] and d.lazy() == {}
    assert r["ln_f.weight"].init_std == n(-1)


def test_sqrt_d_attention_with_growing_head_dim_shrinks_q_and_k():
    """SDPA's 1/sqrt(head_dim) with head_dim ~ width: the engine scales the qkv projection by
    head_dim^-1/4 (init and lr), equivalent to muP's 1/head_dim attention, and compensates in c_proj."""
    _, d, r = rules_for(lambda w: GPT(w, head_dim=w // 2), TOKENS, {"idx": "BT"})
    assert d.issues == [] and d.lazy() == {}
    assert r["h.0.c_attn.weight"].init_std == n("-3/4") and r["h.0.c_attn.weight"].lr == n("-5/4")
    assert d.delta["scaled_dot_product_attention_scores"] == Mono()


def test_param_groups_and_init_apply_to_a_real_model():
    t, d, r = rules_for(GPT, TOKENS, {"idx": "BT"})
    model = GPT(128)
    t.init_(model, r, 128)
    groups = {g["name"]: g for g in t.param_groups(model, r, 128, base_lr=1e-2)}
    assert abs(groups["h.0.c_fc.weight"]["lr"] - 1e-2 / 4) < 1e-12     # width 128 = 4x base 32
    assert groups["wte.weight"]["lr"] == 1e-2
    base_std = t.base_init["h.0.c_fc.weight"][1]
    assert abs(model.h[0].c_fc.weight.std().item() - base_std / 2) < 0.1 * base_std


LLAMA_TOKENS = lambda m: (torch.randint(0, 64, (2, 32)),)  # noqa: E731


def test_llama_with_fixed_gqa_ratio_is_mup():
    """RMSNorm, RoPE (buffers, feature slicing, concatenation), SwiGLU, GQA with a fixed
    repetition factor: every projection gets the hidden rules. (GQA-muP's (1+sqrt r)/2 lr factor
    for K/V is a constant, below the engine's exponent resolution.)"""
    from .torch_models import Llama
    _, d, r = rules_for(lambda w: Llama(w, kv_heads=max(1, w // 32)), LLAMA_TOKENS, {"idx": "BT"})
    assert d.issues == [] and d.lazy() == {}
    for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
        rule = r[f"blocks.0.{name}.weight"]
        assert (rule.init_std, rule.lr) == (n("-1/2"), n(-1)), name


def test_llama_with_fixed_kv_heads_treats_k_and_v_like_readouts():
    """Fixed kv heads while query heads grow (repetition factor ~ width): K/V projections map width
    to a fixed size, so they get readout rules (init and lr 1/width). GQA-muP's formula with r ~ n
    would give n^-1/2 for both; see KNOWN_DISAGREEMENTS."""
    from .torch_models import Llama
    _, d, r = rules_for(Llama, LLAMA_TOKENS, {"idx": "BT"})
    assert d.issues == [] and d.lazy() == {}
    for name in ("wk", "wv"):
        rule = r[f"blocks.0.{name}.weight"]
        assert (rule.init_std, rule.lr) == (n(-1), n(-1)), name


def test_gpt_depth_from_plain_residual_code():
    """Plain x + f(x) residuals, stacks declared: the engine puts CompleteP's depth scaling on the
    branch output projections (init and lr x 1/L) instead of a branch multiplier the code lacks."""
    t = trace(lambda w: GPT(w, n_layer=1), TOKENS, (32, 64), {"idx": "BT"}, stacks={"h": "depth"})
    d = derive(t.graph)
    r = parameterize(d, ADAM)
    assert d.issues == []
    L = lambda p: Mono.of(depth=p)  # noqa: E731
    for name in ("h.0.c_proj.weight", "h.0.c_out.weight"):
        assert (r[name].init_std, r[name].lr) == (n("-1/2") + L(-1), n(-1) + L(-1)), name
    for name in ("h.0.c_attn.weight", "h.0.c_fc.weight"):
        assert (r[name].lr, r[name].eps) == (n(-1), n(-1) + L(-1)), name
    assert t.engine_name("h.7.c_fc.weight") == "h.0.c_fc.weight"


def test_depth_stacks_found_by_building_two_depths():
    """A depth axis traced at depths 1 and 2: the parameters the deeper build adds (h.1.*) are copies of the
    block h.0, so h is the stack; the same graph and rules as declaring stacks={"h": "depth"}."""
    declared = trace(lambda w: GPT(w, n_layer=1), TOKENS, (32, 64), {"idx": "BT"}, stacks={"h": "depth"})
    found = trace(lambda width, depth: GPT(width, n_layer=depth), TOKENS, None, {"idx": "BT"},
                  axes={"width": (32, 64), "depth": (1, 2)})
    assert found.stacks == {"h": "depth"} and found.bases == {"width": 32}
    assert found.engine_name("h.7.c_fc.weight") == "h.0.c_fc.weight"
    rules = [parameterize(derive(t.graph), ADAM) for t in (declared, found)]
    assert rules[0].keys() == rules[1].keys()
    same_rules(rules[1], rules[0])
    with pytest.raises(FrontendError, match="one block per stack"):
        trace(lambda width, depth: GPT(width, n_layer=depth), TOKENS, None, {"idx": "BT"},
              axes={"width": (32, 64), "depth": (2, 3)})


def test_param_groups_cover_every_block_of_a_deeper_model():
    t = trace(lambda w: GPT(w, n_layer=1), TOKENS, (32, 64), {"idx": "BT"}, stacks={"h": "depth"})
    r = parameterize(derive(t.graph), ADAM)
    model = GPT(32, n_layer=4)
    groups = {g["name"]: g for g in t.param_groups(model, r, 32, base_lr=1e-2, depths={"depth": 4})}
    assert abs(groups["h.3.c_proj.weight"]["lr"] - 1e-2 / 4) < 1e-12
    assert groups["h.3.c_fc.weight"]["lr"] == 1e-2


def test_inputs_carry_their_encoding():
    t = trace(GPT, TOKENS, (32, 64), {"idx": "BT"})
    inputs = sorted(x.encoding for x in t.graph.tensors.values() if x.producer is None)
    assert inputs == ["one_hot", "position_index"]                     # wte(idx), wpe(torch.arange)
    # GraphModel has no spatial convolution executor; this test checks only the input encoding metadata.
    images = trace(lambda width: GroupedCNN(width, 2, 2),
                   lambda model: (torch.randn(2, model.conv.in_channels, 8, 8),),
                   (8, 16), {"x": "BCHW"})
    assert [x.encoding for x in images.graph.tensors.values() if x.producer is None] == ["dense"]


class PositionIds(nn.Module):
    def __init__(self, width: int, form: str):
        super().__init__()
        self.form = form
        self.wte, self.wpe, self.head = nn.Embedding(64, width), nn.Embedding(16, width), nn.Linear(width, 64)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        if self.form == "index":
            pos = pos[None, :]
        elif self.form == "unsqueeze":
            pos = pos.unsqueeze(0)
        elif self.form == "expand":
            pos = pos.unsqueeze(0).expand(B, -1)
        return self.head(self.wte(idx) + self.wpe(pos))


@pytest.mark.parametrize("form", ["plain", "index", "unsqueeze", "expand"])
def test_position_ids_keep_their_encoding_through_indexing(form, monkeypatch):
    from tensor_engine.torch_model import GraphModel

    original = GraphModel.forward

    def check_metadata(self, *args, **kwargs):
        outputs, records = original(self, *args, **kwargs)
        for name, values in records.items():
            tensor = self.graph.tensors[name]
            for value in values:
                assert value.ndim == 1 + tensor.position_axes + len(tensor.dims), name
        return outputs, records

    monkeypatch.setattr(GraphModel, "forward", check_metadata)
    t = trace(lambda w: PositionIds(w, form), TOKENS, (32, 64), {"idx": "BT"})
    assert sorted(x.encoding for x in t.graph.tensors.values() if x.producer is None) == ["one_hot", "position_index"]


class MaskedAttention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.emb, self.qkv, self.head = nn.Embedding(64, width), nn.Linear(width, 3 * width), nn.Linear(width, 64)
        self.register_buffer("mask", torch.ones(16, 16, dtype=torch.bool).tril())

    def forward(self, idx):
        q, k, v = self.qkv(self.emb(idx)).chunk(3, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask))


def test_sdpa_softmax_mask_follows_is_causal():
    masks = lambda t: {op.attrs["mask"] for op in t.graph.ops if op.kind == "softmax"}   # noqa: E731
    assert masks(trace(GPT, TOKENS, (32, 64), {"idx": "BT"})) == {"causal"}               # is_causal=True
    images = lambda m: (torch.randn(2, 3, 32, 32), torch.randn(2, 1))                      # noqa: E731
    class UnmaskedAttention(nn.Module):
        def forward(self, x):
            return F.scaled_dot_product_attention(x, x, x)

    assert masks(trace(lambda _: UnmaskedAttention(), lambda _: (torch.randn(2, 4, 3),),
                       (4, 8), {"x": "BTF"})) == {"none"}
    assert masks(trace(HDiT, images, (32, 64), {"x": "BCHW", "c_noise": "BF"}, check=False)) == {"none"}
    with pytest.raises(FrontendError, match="attn_mask"):
        trace(MaskedAttention, TOKENS, (32, 64), {"idx": "BT"})


class ManualAttention(nn.Module):
    """softmax(q k^T / sqrt(d)) v written out, optionally with a fixed mask added to the scores."""

    def __init__(self, width: int, mask: str | None = None):
        super().__init__()
        self.mask = mask
        self.emb, self.qkv, self.head = nn.Embedding(64, width), nn.Linear(width, 3 * width), nn.Linear(width, 64)
        causal = torch.ones(16, 16).tril()
        self.register_buffer("additive", torch.zeros(16, 16).masked_fill(causal == 0, -1e4))
        self.register_buffer("infinite", torch.zeros(16, 16).masked_fill(causal == 0, float("-inf")))

    def forward(self, idx):
        q, k, v = self.qkv(self.emb(idx)).chunk(3, dim=-1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        if self.mask is not None:
            scores = scores + getattr(self, self.mask)
        return self.head(F.softmax(scores, dim=-1) @ v)


def test_traced_softmax_is_unmasked_and_added_masks_are_refused():
    t = trace(ManualAttention, TOKENS, (32, 64), {"idx": "BT"})
    assert [op.attrs["mask"] for op in t.graph.ops if op.kind == "softmax"] == ["none"]
    with pytest.raises(FrontendError, match="softmax of scores with a fixed table"):
        trace(lambda w: ManualAttention(w, "additive"), TOKENS, (32, 64), {"idx": "BT"})
    with pytest.raises(FrontendError, match="non-finite"):
        trace(lambda w: ManualAttention(w, "infinite"), TOKENS, (32, 64), {"idx": "BT"})


class ScaledOutput(nn.Module):
    """A width-dependent literal: 1 / self.width is a python float in each build's trace."""

    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.fc, self.head = nn.Linear(32, width), nn.Linear(width, 10)

    def forward(self, x):
        return self.head(F.relu(self.fc(x))) * (1 / self.width)


class ExplicitScaleAttention(nn.Module):
    """sdpa with scale=1/head_dim (muP's attention) and head_dim ~ width."""

    def __init__(self, width: int):
        super().__init__()
        self.head_dim = width // 2
        self.emb, self.qkv, self.head = nn.Embedding(64, width), nn.Linear(width, 3 * width), nn.Linear(width, 64)

    def forward(self, idx):
        B, T = idx.shape
        q, k, v = self.qkv(self.emb(idx)).chunk(3, dim=-1)
        q = q.view(B, T, 2, self.head_dim).transpose(1, 2)
        k = k.view(B, T, 2, self.head_dim).transpose(1, 2)
        v = v.view(B, T, 2, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1 / self.head_dim)
        return self.head(y.transpose(1, 2).reshape(B, T, -1))


def test_literal_scalars_are_read_from_every_build():
    t = trace(ScaledOutput, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    (scale,) = [op for op in t.graph.ops if op.kind == "scale"]
    assert scale.attrs["factor"] == n(-1)                    # 1 / width, not a constant
    t = trace(ExplicitScaleAttention, TOKENS, (32, 64), {"idx": "BT"})
    (scores,) = [op for op in t.graph.ops if op.kind == "contract"]
    assert scores.attrs["factor"] == n(-1)                   # scale=1/head_dim, head_dim ~ width


class Reciprocal(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc = nn.Linear(32, width)

    def forward(self, x):
        return 2 / self.fc(x)


def test_a_constant_divided_by_a_tensor_is_not_a_scale():
    with pytest.raises(FrontendError, match="reciprocal"):
        trace(Reciprocal, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


class Elementwise(nn.Module):
    def __init__(self, width: int, fn):
        super().__init__()
        self.fn, self.fc, self.head = fn, nn.Linear(32, width), nn.Linear(width, 10)

    def forward(self, x):
        return self.head(self.fn(self.fc(x)))


def test_detach_traces_to_stop_gradient_and_clone_is_the_identity():
    """`x.detach()` and `torch.detach(x)` trace to a stop_gradient op (no gradient through it); `clone` stays the
    identity and adds no op."""
    example = lambda m: (torch.randn(4, 32),)  # noqa: E731
    for fn in (lambda x: x.detach(), torch.detach):
        t = trace(lambda w: Elementwise(w, fn), example, (32, 64), {"x": "BF"})
        assert [op.kind for op in t.graph.ops].count("stop_gradient") == 1, fn
    t = trace(lambda w: Elementwise(w, lambda x: x.clone()), example, (32, 64), {"x": "BF"})
    assert "stop_gradient" not in [op.kind for op in t.graph.ops]


def test_sin_is_a_bounded_activation_and_cos_a_shifted_sin():
    """sin traces to its own bounded-input activation; cos(x) = sin(x + pi/2) exactly (an offset, then sin); both
    get the MLP's muP rules. log has no scale rule and is refused (it used to pass through as the identity)."""
    example = lambda m: (torch.randn(4, 32),)  # noqa: E731
    reference = parameterize(derive(trace(lambda w: Elementwise(w, torch.tanh), example, (32, 64), {"x": "BF"}).graph),
                             ADAM)
    for fn, kinds in ((torch.sin, ["act"]), (lambda x: x.sin(), ["act"]), (torch.cos, ["offset", "act"]),
                      (lambda x: x.cos(), ["offset", "act"])):
        t = trace(lambda w: Elementwise(w, fn), example, (32, 64), {"x": "BF"})
        ops = [op for op in t.graph.ops if op.kind in ("act", "offset")]
        assert [op.kind for op in ops] == kinds and ops[-1].attrs["fn"] == "sin"
        d = derive(t.graph)
        assert d.issues == [] and d.lazy() == {}
        r = parameterize(d, ADAM)
        assert all((r[k].init_std, r[k].lr) == (reference[k].init_std, reference[k].lr) for k in reference), fn
    with pytest.raises(FrontendError, match="log"):
        trace(lambda w: Elementwise(w, torch.log), example, (32, 64), {"x": "BF"})


class AddsConstants(nn.Module):
    def __init__(self, width: int, constant=1e-6):
        super().__init__()
        self.width, self.constant = width, constant
        self.fc, self.head = nn.Linear(32, width), nn.Linear(width, 10)
        self.register_buffer("table", torch.tensor([0.25]))

    def forward(self, x):
        h = self.fc(x) + 0                                  # an exact no-op
        h = self.constant(self.width) + h if callable(self.constant) else h + self.constant
        return self.head(h + self.table)


def test_constants_added_are_offsets_whatever_their_magnitude():
    """No magnitude threshold: a fixed nonzero constant (an eps too) is an offset, recording its value; zero is
    a no-op; a fixed table (buffer) is an offset recording its node; a build-dependent constant is refused."""
    t = trace(AddsConstants, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    offsets = [op for op in t.graph.ops if op.kind == "offset"]
    assert offsets[0].attrs == {"value": 1e-6}
    assert offsets[1].attrs["table"] == "table"
    assert torch.isfinite(torch.tensor(offsets[1].attrs["table_value"])).all()
    assert derive(t.graph).issues == []
    with pytest.raises(FrontendError, match="differs between builds"):
        trace(lambda w: AddsConstants(w, constant=lambda width: 1 / width), lambda m: (torch.randn(4, 32),),
              (32, 64), {"x": "BF"})


class LiteralScale(nn.Module):
    def __init__(self, width: int, literal):
        super().__init__()
        self.w, self.literal = width, literal
        self.fc, self.head = nn.Linear(32, width), nn.Linear(width, 10)

    def forward(self, x):
        return self.head(self.fc(x) * self.literal(self.w))


def test_literal_scalars_must_be_power_laws_of_the_size_and_keep_their_sign():
    t = trace(lambda w: LiteralScale(w, lambda n: -1.0 / n), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    (scale,) = [op for op in t.graph.ops if op.kind == "scale"]
    assert scale.attrs["factor"] == n(-1)                    # -1/width: a constant times n^-1
    with pytest.raises(FrontendError, match="not a power law"):
        trace(lambda w: LiteralScale(w, math.log), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


class PairBias(nn.Module):
    """Scores plus a learned (T, T) table (relative-position / attention bias)."""

    def __init__(self, width: int, T: int = 8):
        super().__init__()
        self.qk, self.v = nn.Linear(16, width), nn.Linear(16, width)
        self.bias = nn.Parameter(torch.zeros(T, T))
        self.head = nn.Linear(width, 10)

    def forward(self, x):
        q = self.qk(x)
        scores = q @ q.transpose(-2, -1) + self.bias
        return self.head(F.softmax(scores, dim=-1) @ self.v(x))


def test_a_learned_table_over_position_pairs_is_refused():
    with pytest.raises(FrontendError, match="pairs of positions"):
        trace(PairBias, lambda m: (torch.randn(2, 8, 16),), (32, 64), {"x": "BTF"})


def test_a_constant_times_the_residual_stream_is_refused():
    """``(x + f(x)) * c`` rescales the stream at every block. It used to be fused into the residual op's factor,
    which scales only the branch; it is now refused (`Primitive.output_factor` marks the ops whose factor scales
    the whole output)."""
    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.fc = nn.Linear(w, w)

        def forward(self, x):
            return (x + self.fc(torch.relu(x))) * 0.5

    class Net(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.inp, self.blocks, self.out = nn.Linear(8, w), nn.ModuleList([Block(w)]), nn.Linear(w, 4)

        def forward(self, x):
            h = self.inp(x)
            for block in self.blocks:
                h = block(h)
            return self.out(h)

    with pytest.raises(FrontendError, match="residual stream"):
        trace(Net, lambda m: (torch.randn(2, 8),), (32, 64), {"x": "BF"}, stacks={"blocks": "depth"})


@pytest.mark.parametrize("through_views", [False, True])
def test_a_scaled_use_does_not_mutate_another_use_of_the_same_output(through_views):
    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width, bias=False)

        def forward(self, x):
            h = self.fc(x)
            a, b = (h.view(2, -1), h.view(2, -1)) if through_views else (h, h)
            return a * (32 / self.fc.out_features) + torch.sigmoid(b)

    traced, derivation, rules = rules_for(Net, lambda m: (torch.randn(2, 8),), {"x": "BF"})
    rule = rules["fc.weight"]
    assert derivation.issues == []
    assert (rule.init_std, rule.lr, rule.eps, rule.weight_decay) == (Mono(), Mono(), Mono.of(width=-0.5), Mono())


def test_a_single_scaled_use_is_fused_into_its_producer():
    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width, bias=False)

        def forward(self, x):
            return self.fc(x) * (32 / self.fc.out_features)

    traced, derivation, rules = rules_for(Net, lambda m: (torch.randn(2, 8),), {"x": "BF"})
    assert not any(op.kind == "scale" for op in traced.graph.ops)
    rule = rules["fc.weight"]
    assert derivation.issues == []
    assert (rule.init_std, rule.lr, rule.eps, rule.weight_decay) == (n(1), n(1), n(-1.5), n(-1))


@pytest.mark.parametrize("form", ["view", "chain"])
def test_scalar_fusion_uses_the_complete_alias_closure(form):
    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width, bias=False)

        def forward(self, x):
            h = self.fc(x)
            if form == "view":
                return h.view(2, -1) * (32 / self.fc.out_features)
            return (h * (32 / self.fc.out_features)) * (32 / self.fc.out_features)

    _, derivation, rules = rules_for(Net, lambda m: (torch.randn(2, 8),), {"x": "BF"})
    assert derivation.issues == []
    expected = (n(1), n(1), n(-1.5), n(-1)) if form == "view" else (n(2), n(2), n(-2.5), n(-2))
    rule = rules["fc.weight"]
    assert (rule.init_std, rule.lr, rule.eps, rule.weight_decay) == expected


def test_real_fp16_map_overflow_is_rejected():
    with pytest.raises(FrontendError, match="non-finite output"):
        trace(lambda width: ParameterOperation(width, "overflow", dtype=torch.float16),
              lambda m: (torch.ones(2, m.weight.shape[1], dtype=torch.float16),), (16, 32), {"x": "BF"})


def test_parameter_map_callable_must_not_depend_on_a_scaling_axis_after_update():
    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(width))
            self.width = width

        def forward(self, x):
            return x * self.gain.clamp(max=100 * self.width)

    with pytest.raises(FrontendError, match="parameter map clamp.*scaling-axis-dependent structure"):
        trace(Net, lambda m: (torch.ones(2, m.gain.numel()),), (4, 8), {"x": "BF"})


def test_fixed_rms_norm_gain_must_not_depend_on_a_scaling_axis():
    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.register_buffer("gain", torch.full((width,), float(width)))

        def forward(self, x):
            return F.rms_norm(x, (self.gain.numel(),), self.gain)

    with pytest.raises(FrontendError, match="fixed rms_norm gain varies with a scaling axis"):
        trace(Net, lambda m: (torch.ones(2, m.gain.numel()),), (4, 8), {"x": "BF"})


def test_parameter_map_must_not_depend_on_a_scaling_axis():
    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(width))

        def forward(self, x):
            return x * (self.gain.square() * self.gain.numel())

    with pytest.raises(FrontendError, match="parameter map mul of parameter 'gain'.*scaling-axis-dependent structure"):
        trace(Net, lambda m: (torch.ones(2, m.gain.numel()),), (4, 8), {"x": "BF"})


@pytest.mark.parametrize("operation,message", [(lambda w, b: w * b, "non-uniform elementwise map"),
                                                (lambda w, b: w + w.mean(), "not an elementwise map"),
                                                (lambda w, b: w @ b, "not an elementwise map")])
def test_parameter_probe_rejects_buffer_maps_and_coupling(operation, message):
    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width, width))
            buffer = torch.ones(width, width)
            # Single-position probes see slope 1; only the dense probe reaches this entry.
            buffer[1, 2] = 2
            self.register_buffer("buffer", buffer)

        def forward(self, x):
            return x * operation(self.weight, self.buffer)[0]

    with pytest.raises(FrontendError, match=message):
        trace(Net, lambda m: (torch.ones(2, m.weight.shape[1]),), (16, 32), {"x": "BF"})


def test_probe_evaluation_exception_names_operation_and_parameter():
    graph = torch.fx.Graph()
    source_node = graph.placeholder("weight")
    node = graph.call_method("view", (source_node, 3, 3))
    with pytest.raises(FrontendError, match="operation view on parameter 'weight' is not an elementwise map: shape"):
        _parameter_operation(node, {source_node.name: torch.ones(4, 4)}, source_node,
                             torch.ones(4, 4), torch.ones(4, 4), {}, "weight")


def test_export_fallback_rejects_width_dependent_buffers():
    class BufferedAssert(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)
            self.register_buffer("offset", torch.randn(width))

        def forward(self, x):
            assert x.shape[1] < 8
            return self.proj(x) + self.offset

    with pytest.raises(FrontendError, match="fixed table shape differs between builds"):
        trace(BufferedAssert, lambda _m: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, check=False)


def test_unsupported_tensor_tuple_producer_is_explicit():
    class Maximum(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)

        def forward(self, x):
            return torch.max(self.proj(x), dim=-1)[0]

    with pytest.raises(FrontendError, match="tuple output from max is not supported"):
        trace(Maximum, lambda _m: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("selector", [-1, [-1], slice(1, 3)])
def test_combined_position_and_feature_selection_checks(selector):
    class Selected(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)
            self.h = width // 2

        def forward(self, x):
            return self.proj(x)[:, selector, :self.h]

    traced = trace(Selected, lambda _m: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"})
    assert not derive(traced.graph).issues


@pytest.mark.parametrize("padding_idx,scale_grad_by_freq", [(None, False), (0, False), (None, True)])
def test_functional_embedding_execution_options_check(padding_idx, scale_grad_by_freq):
    class Lookup(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))

        def forward(self, tokens):
            return F.embedding(tokens, self.weight, padding_idx=padding_idx,
                               scale_grad_by_freq=scale_grad_by_freq)

    tokens = torch.tensor([[0, 1, 1, 2], [1, 3, 0, 1]])
    traced = trace(Lookup, lambda _m: (tokens,), (4, 8), {"tokens": "BT"})
    assert not derive(traced.graph).issues


@pytest.mark.parametrize("kind", ["linear_weight", "linear_bias", "embedding_weight", "layer_norm_bias"])
def test_functional_parameter_uses_preserve_detachment(kind):
    class UsesParameter(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))
            self.bias = nn.Parameter(torch.randn(7))
            self.norm_bias = nn.Parameter(torch.randn(width))

        def forward(self, x, tokens):
            if kind == "layer_norm_bias":
                return F.layer_norm(x, (x.shape[-1],), None, self.norm_bias.detach())
            if kind == "embedding_weight":
                return F.embedding(tokens, self.weight.detach())
            weight = self.weight.detach() if kind == "linear_weight" else self.weight
            bias = self.bias.detach() if kind == "linear_bias" else self.bias
            return F.linear(x, weight, bias)

    example = lambda m: (torch.randn(2, 3, m.weight.shape[1]), torch.tensor([[0, 1, 2], [3, 4, 5]]))  # noqa: E731
    traced = trace(UsesParameter, example, (4, 8), {"x": "BTF", "tokens": "BT"})
    detached = [op for op in traced.graph.ops if op.attrs.get("parameter_detached")]
    assert len(detached) == 1


@pytest.mark.parametrize("kind", ["linear_weight", "linear_bias", "embedding_weight", "layer_norm_bias"])
def test_functional_parameter_uses_reject_value_maps(kind):
    class UsesParameter(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(7, width))
            self.bias = nn.Parameter(torch.ones(7))
            self.norm_bias = nn.Parameter(torch.ones(width))

        def forward(self, x, tokens):
            if kind == "layer_norm_bias":
                return F.layer_norm(x, (x.shape[-1],), None, self.norm_bias * 2)
            if kind == "embedding_weight":
                return F.embedding(tokens, self.weight * 2)
            weight = self.weight * 2 if kind == "linear_weight" else self.weight
            bias = self.bias * 2 if kind == "linear_bias" else self.bias
            return F.linear(x, weight, bias)

    example = lambda m: (torch.randn(2, 3, m.weight.shape[1]), torch.tensor([[0, 1, 2], [3, 4, 5]]))  # noqa: E731
    with pytest.raises(FrontendError, match="parameter map.*unsupported"):
        trace(UsesParameter, example, (4, 8), {"x": "BTF", "tokens": "BT"}, check=False)


def test_frozen_zero_functional_linear_bias_does_not_detach_weight():
    class Linear(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(width, 4))
            self.bias = nn.Parameter(torch.zeros(width), requires_grad=False)

        def forward(self, x):
            return F.linear(x, self.weight, self.bias.detach())

    trace(Linear, lambda _m: (torch.randn(2, 3, 4),), (4, 8), {"x": "BTF"})


@pytest.mark.parametrize("embedding_first", [False, True])
def test_functional_linear_and_embedding_tied_weight_execute_in_both_orders(embedding_first):
    class Tied(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))

        def forward(self, x, tokens):
            if embedding_first:
                embedded = F.embedding(tokens, self.weight, padding_idx=0, scale_grad_by_freq=True)
                logits = F.linear(x, self.weight)
            else:
                logits = F.linear(x, self.weight)
                embedded = F.embedding(tokens, self.weight, padding_idx=0, scale_grad_by_freq=True)
            return logits, embedded

    example = lambda m: (torch.randn(2, 3, m.weight.shape[1]), torch.tensor([[0, 1, 1], [2, 0, 2]]))  # noqa: E731
    trace(Tied, example, (4, 8), {"x": "BTF", "tokens": "BT"})


@pytest.mark.parametrize("groups", [1, 2])
def test_conv2d_executes_with_recorded_spatial_attributes(groups):
    class Convolution(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(4, width, kernel_size=(2, 3), stride=(2, 1), padding=(1, 0),
                                  dilation=(1, 2), groups=groups)

        def forward(self, x):
            y = self.conv(x)
            return y.flatten(2).transpose(1, 2), y

    traced = trace(Convolution, lambda _m: (torch.randn(2, 4, 9, 10),), (4, 8), {"x": "BCHW"})
    convolution = next(op for op in traced.graph.ops if "kernel" in op.attrs)
    expected = {"kernel_size": (2, 3), "stride": (2, 1), "padding": (1, 0), "dilation": (1, 2)}
    if groups != 1:
        expected["groups"] = convolution.param.group_dims[0]
    assert convolution.attrs["spatial"] == expected


@pytest.mark.parametrize("option,value,message", [
    ("padding_mode", "reflect", "padding_mode='reflect' is not supported"),
])
def test_conv2d_rejects_unsupported_options_before_check(option, value, message):
    class Convolution(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 3, padding=1, **{option: value})

        def forward(self, x):
            y = self.conv(x)
            return y.flatten(2).transpose(1, 2), y

    with pytest.raises(FrontendError, match=message):
        trace(Convolution, lambda _m: (torch.randn(2, 3, 8, 8),), (4, 8), {"x": "BCHW"}, check=False)


def test_conv2d_string_padding_executes():
    class Convolution(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 3, padding="same")

        def forward(self, x):
            y = self.conv(x)
            return y.flatten(2).transpose(1, 2), y

    trace(Convolution, lambda _m: (torch.randn(2, 3, 8, 8),), (4, 8), {"x": "BCHW"})


@pytest.mark.parametrize("activation", [False, True])
def test_conv2d_position_flatten_transpose_executes(activation):
    class Tokens(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 2, stride=2)
            self.activation = nn.ReLU() if activation else None

        def forward(self, x):
            x = self.conv(x)
            if self.activation is not None:
                x = self.activation(x)
            return x.flatten(2).transpose(1, 2)

    trace(Tokens, lambda _m: (torch.randn(2, 3, 8, 8),), (4, 8), {"x": "BCHW"})


def test_depthwise_convolution_executes_at_second_width():
    class Depthwise(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(width, width, 3, padding=1, groups=width)

        def forward(self, x):
            y = self.conv(x)
            return y.flatten(2).transpose(1, 2), y

    traced = trace(Depthwise, lambda m: (torch.randn(2, m.conv.in_channels, 5, 5),),
                   (4, 8), {"x": "BCHW"})
    model = Depthwise(8)
    inputs = (torch.randn(2, 8, 5, 5),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, {"width": 2.0})


def test_width_dependent_fixed_table_is_rejected_without_check():
    class Table(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.register_buffer("table", torch.ones(width))

        def forward(self, x):
            return self.proj(x) + self.table

    with pytest.raises(FrontendError, match="fixed table shape differs between builds"):
        trace(Table, lambda _m: (torch.randn(2, 3),), (4, 8), {"x": "BF"}, check=False)


def test_semantically_unequal_repeated_blocks_are_rejected_without_check():
    class Block(nn.Module):
        def __init__(self, width, multiplier):
            super().__init__()
            self.proj = nn.Linear(width, width)
            self.multiplier = multiplier

        def forward(self, x):
            return x + self.multiplier * self.proj(x)

    class Stack(nn.Module):
        def __init__(self, width, depth):
            super().__init__()
            self.blocks = nn.ModuleList(Block(width, index + 1) for index in range(depth))

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    with pytest.raises(FrontendError, match="do not execute the same operations"):
        trace(Stack, lambda _m: (torch.randn(2, 3, 4),), None, {"x": "BTF"},
              axes={"width": (4, 8), "depth": (1, 2)}, check=False)


@pytest.mark.parametrize("option,value,message", [
    ("max_norm", 1.0, "max_norm is not supported"),
    ("sparse", True, "sparse gradients are not supported"),
])
def test_functional_embedding_rejects_unimplemented_options(option, value, message):
    class Lookup(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))

        def forward(self, tokens):
            return F.embedding(tokens, self.weight, **{option: value})

    with pytest.raises(FrontendError, match=message):
        trace(Lookup, lambda _m: (torch.tensor([[1, 2]]),), (4, 8), {"tokens": "BT"})


@pytest.mark.parametrize("option,value,message", [
    ("max_norm", 1.0, "max_norm is not supported"),
    ("sparse", True, "sparse gradients are not supported"),
])
def test_module_embedding_rejects_unimplemented_options(option, value, message):
    with pytest.raises(FrontendError, match=message):
        trace(lambda width: nn.Embedding(7, width, **{option: value}),
              lambda _m: (torch.tensor([[1, 2]]),), (4, 8), {"input_1": "BT"}, check=False)


@pytest.mark.parametrize("option", [
    lambda width: {"padding_idx": 0 if width == 4 else 1},
    lambda width: {"scale_grad_by_freq": width == 8},
])
@pytest.mark.parametrize("check", [True, False])
def test_module_embedding_rejects_options_varying_with_width(option, check):
    with pytest.raises(FrontendError, match="options must not vary"):
        trace(lambda width: nn.Embedding(7, width, **option(width)),
              lambda _m: (torch.tensor([[1, 2]]),), (4, 8), {"input_1": "BT"}, check=check)


@pytest.mark.parametrize("labels,reverse", [((5, 6, 8), False), ((5, 7, 9), True)])
def test_repeated_block_names_with_nonzero_indices_check_and_execute_depth(labels, reverse):
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width)

        def forward(self, x):
            return x + self.proj(x)

    class Stack(nn.Module):
        def __init__(self, width, depth):
            super().__init__()
            self.layers = nn.ModuleDict({f"layer_{i}": Block(width) for i in labels[:depth]})

        def forward(self, x):
            layers = list(self.layers.values())
            for layer in reversed(layers) if reverse else layers:
                x = layer(x)
            return x

    traced = trace(Stack, lambda m: (torch.randn(2, 3, next(m.parameters()).shape[0]),), None, {"x": "BTF"},
                   axes={"width": (4, 8), "depth": (1, 2)})
    assert traced.stack_members == {"layers": tuple(f"layer_{i}" for i in labels[:2])}
    assert traced.engine_name(f"layers.layer_{labels[1]}.proj.weight") == "layers.layer_5.proj.weight"
    deeper = Stack(4, 3)
    inputs = (torch.randn(2, 3, 4),)
    gm = _symbolic_trace(deeper, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, deeper, inputs, gm, recorder.values, {"width": 1.0, "depth": 3.0})


@pytest.mark.parametrize("positional", [False, True])
def test_multihead_attention_dropout_and_positional_options_check(positional):
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, dropout=0.3, batch_first=True)

        def forward(self, x):
            if positional:
                return self.attn(x, x, x, None, False)[0]
            return self.attn(x, x, x, need_weights=False)[0]

    traced = trace(Attention, lambda m: (torch.randn(2, 3, m.attn.embed_dim),),
                   (8, 16), {"x": "BTF"})
    assert any(op.kind == "dropout" for op in traced.graph.ops)


@pytest.mark.slow
def test_combined_nanogpt_equivalent_corpus_matches_fx_and_export():
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.norm1 = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width)
            self.out = nn.Linear(width, width)
            self.norm2 = nn.LayerNorm(width)
            self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

        def forward(self, x):
            q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
            q = q.reshape(x.shape[0], x.shape[1], 2, x.shape[-1] // 2)
            k = k.reshape(x.shape[0], x.shape[1], 2, x.shape[-1] // 2)
            v = v.reshape(x.shape[0], x.shape[1], 2, x.shape[-1] // 2)
            attended = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            merged = attended.transpose(1, 2).reshape(x.shape[0], x.shape[1], x.shape[2])
            x = x + self.out(merged)
            return x + self.mlp(self.norm2(x))

    class TinyGPT(nn.Module):
        def __init__(self, width, depth):
            super().__init__()
            self.embed = nn.Embedding(32, width)
            self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
            self.register_buffer("position", torch.zeros(1, 4, width))
            self.norm_weight = nn.Parameter(torch.ones(width))
            self.head = nn.Linear(width, 32, bias=False)
            self.head.weight = self.embed.weight

        def forward(self, tokens):
            x = self.embed(tokens) + self.position[:, :4]
            for block in self.blocks:
                x = block(x)
            x = F.layer_norm(x, (self.norm_weight.shape[0],), self.norm_weight, eps=2e-5)
            return self.head(x[:, [-1], :])

    def run(use_export):
        torch.manual_seed(7)
        return trace(TinyGPT, lambda _m: (torch.randint(0, 32, (2, 4)),),
                     None, {"tokens": "BT"}, {"head": ("width",)},
                     axes={"width": (8, 16), "depth": (1, 2)}, use_export=use_export)

    symbolic, exported = run(False), run(True)

    def structure(traced):
        inputs = [tensor for tensor in traced.graph.tensors.values() if tensor.producer is None]
        ids = {tensor: -(index + 1) for index, tensor in enumerate(inputs)}
        normalized = []
        for index, op in enumerate(traced.graph.ops):
            ids[op.output] = index
            normalized.append((op.kind, tuple(ids[x] for x in op.inputs), tuple(dim.size for dim in op.output.dims),
                               None if op.param is None else op.param.name,
                               {key: value for key, value in op.attrs.items()
                                if key not in ("parameter_map", "table")}))
        return normalized

    assert structure(exported) == structure(symbolic)
    assert exported.aliases == symbolic.aliases
    assert exported.parameter_layouts == symbolic.parameter_layouts
    assert exported.stack_members == symbolic.stack_members
    assert exported.aliases
    assert exported.stacks == {"blocks": "depth"}
    assert not derive(exported.graph).issues
    for use_export, traced in ((False, symbolic), (True, exported)):
        for depth in (2, 3):
            model = TinyGPT(8, depth)
            inputs = (torch.randint(0, 32, (2, 4)),)
            gm = _symbolic_trace(model, inputs, use_export=use_export)
            recorder = _Recorder(gm)
            with torch.no_grad():
                recorder.run(*inputs)
            _check_graph(traced, model, inputs, gm, recorder.values, {"width": 1.0, "depth": float(depth)})


@pytest.mark.slow
def test_torchvision_vision_transformer_width_depth_corpus():
    torchvision = pytest.importorskip("torchvision.models.vision_transformer")
    VisionTransformer = torchvision.VisionTransformer

    def build(width, depth):
        return VisionTransformer(image_size=8, patch_size=4, num_layers=depth, num_heads=2,
                                 hidden_dim=width, mlp_dim=2 * width, num_classes=3,
                                 dropout=0.0, attention_dropout=0.0)

    traced = trace(build, lambda _m: (torch.randn(2, 3, 8, 8),), None, {"x": "BCHW"},
                   axes={"width": (8, 16), "depth": (1, 2)})
    assert traced.stacks
    assert traced.parameter_layouts["conv_proj.weight"] == "conv"
    assert not derive(traced.graph).issues
    for width, depth in ((8, 1), (16, 1), (8, 3), (16, 3)):
        model = build(width, depth)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(std=0.1)
        inputs = (torch.randn(2, 3, 8, 8),)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        with torch.no_grad():
            recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values,
                     {"width": width / 8, "depth": float(depth)})


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("operation", ["dropout", "add"])
def test_non_token_layout_operations_reject_before_return(check, operation):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1)

        def forward(self, x):
            x = self.conv(x)
            if operation == "dropout":
                x = torch.nn.functional.dropout(x, p=0.2)
            elif operation == "add":
                x = x + 1
            x = x.flatten(2)
            return x.transpose(1, 2)

    with pytest.raises(FrontendError, match="non-token physical layout"):
        trace(Model, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"}, check=check)


def test_non_token_layout_scalar_multiplication_executes_exactly():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1)

        def forward(self, x):
            return (self.conv(x) * 2).flatten(2).transpose(1, 2)

    trace(Model, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"})


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("operation", ["add", "multiply"])
def test_equal_shape_width_dependent_table_rejects(check, operation):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.register_buffer("table", torch.full((1,), float(width)))

        def forward(self, x):
            y = self.proj(x)
            return y + self.table if operation == "add" else y * self.table

    with pytest.raises(FrontendError, match="fixed table values differ"):
        trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("check", [False, True])
def test_repeated_blocks_compare_executed_list_constants(check):
    class Block(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.proj = nn.Linear(3, 3)
            self.options = [index + 1]

        def forward(self, x):
            return x + self.options[0] * self.proj(x)

    class Model(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = nn.ModuleList(Block(index) for index in range(depth))

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    with pytest.raises(FrontendError, match="do not execute the same operations"):
        trace(Model, lambda _: (torch.randn(2, 2, 3),), None, {"x": "BTF"},
              axes={"depth": (1, 2)}, check=check)


@pytest.mark.parametrize("check", [False, True])
def test_module_name_cannot_bypass_physical_layout_guard(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1)
            self.flatten = nn.Dropout(0.2)

        def forward(self, x):
            return self.flatten(self.conv(x)).flatten(2).transpose(1, 2)

    with pytest.raises(FrontendError, match="flatten:.*non-token physical layout"):
        trace(Model, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"}, check=check)


def test_sequence_first_attention_transpose_executes():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2)

        def forward(self, x):
            return self.attn(x, x, x, need_weights=False)[0].transpose(0, 1)

    trace(Model, lambda model: (torch.randn(3, 2, model.attn.embed_dim),), (4, 8), {"x": "TBF"})


def test_parameterless_unequal_stack_member_is_rejected():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 3)

        def forward(self, x):
            return x + self.proj(x)

    class Shift(nn.Module):
        def forward(self, x):
            return x + 1

    class Model(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = nn.Sequential(*[Block() for _ in range(depth)], *([Shift()] if depth > 1 else []))

        def forward(self, x):
            return self.blocks(x)

    with pytest.raises(FrontendError, match="do not execute the same operations"):
        trace(Model, lambda _: (torch.randn(2, 2, 3),), None, {"x": "BTF"}, axes={"depth": (1, 2)})


@pytest.mark.parametrize("check", [False, True])
def test_repeated_blocks_compare_nested_private_buffers(check):
    class Block(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.proj = nn.Linear(3, 3)
            self.options = nn.Module()
            self.options.register_buffer("_factor", torch.tensor(float(index + 1)))

        def forward(self, x):
            return x + self.proj(x) * self.options._factor

    class Model(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = nn.Sequential(*[Block(index) for index in range(depth)])

        def forward(self, x):
            return self.blocks(x)

    with pytest.raises(FrontendError, match="do not execute the same operations"):
        trace(Model, lambda _: (torch.randn(2, 2, 3),), None, {"x": "BTF"},
              axes={"depth": (1, 2)}, check=check)


@pytest.mark.parametrize("check", [False, True])
def test_spatial_positions_flatten_executes_and_canonicalizes(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return x.flatten(1, 2) + 1

    traced = trace(Model, lambda model: (torch.randn(2, 3, 4, model.width),), (4, 8),
                   {"x": "BHWC"}, check=check)
    assert any(op.attrs.get("physical_shape") for op in traced.graph.ops)


@pytest.mark.parametrize("difference", ["bias", "trainable", "sharing", "storage", "transpose"])
def test_repeated_blocks_compare_leaf_parameter_semantics(difference):
    class Block(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.proj = nn.Linear(3, 3, bias=difference != "bias" or index == 0)
            self.proj.weight.requires_grad_(difference != "trainable" or index == 0)
            self.extra = nn.Linear(3, 3)
            if difference == "sharing" and index > 0:
                self.extra.weight = self.proj.weight
            elif difference == "storage" and index > 0:
                self.extra.weight = nn.Parameter(self.proj.weight.detach())
            elif difference == "transpose":
                weight = self.proj.weight.detach()
                self.extra.weight = nn.Parameter(weight.T if index > 0 else weight)

        def forward(self, x):
            return x + self.extra(self.proj(x))

    class Model(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = nn.Sequential(*[Block(index) for index in range(depth)])

        def forward(self, x):
            return self.blocks(x)

    with pytest.raises(FrontendError, match="do not execute the same operations"):
        trace(Model, lambda _: (torch.randn(2, 2, 3),), None, {"x": "BTF"},
              axes={"depth": (1, 2)}, check=False)


def test_repeated_blocks_reject_swapped_parameter_uses():
    class Block(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.first = nn.Linear(3, 3)
            self.second = nn.Linear(3, 3)
            self.index = index

        def forward(self, x):
            if self.index == 0:
                return x + self.second(torch.relu(self.first(x)))
            return x + self.first(torch.relu(self.second(x)))

    class Model(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = nn.Sequential(*[Block(index) for index in range(depth)])

        def forward(self, x):
            return self.blocks(x)

    with pytest.raises(FrontendError, match="do not execute the same operations"):
        trace(Model, lambda _: (torch.randn(2, 2, 3),), None, {"x": "BTF"},
              axes={"depth": (1, 2)}, check=False)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("sharing", ["weight", "all", "external", "base_external"])
def test_repeated_blocks_reject_cross_block_parameter_sharing(check, sharing):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 3)

        def forward(self, x):
            return x + self.proj(x)

    class Model(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = nn.ModuleList(Block() for _ in range(depth))
            self.anchor = nn.Linear(3, 3)
            if depth == 1 and sharing == "base_external":
                self.blocks[0].proj.weight = self.anchor.weight
            if depth > 1 and sharing != "base_external":
                source = self.anchor if sharing == "external" else self.blocks[0].proj
                self.blocks[1].proj.weight = source.weight
                if sharing == "all":
                    self.blocks[1].proj.bias = source.bias

        def forward(self, x):
            x = x + self.anchor(x)
            for block in self.blocks:
                x = block(x)
            return x

    diagnostic = "shared outside the repeated stack" if sharing in ("external", "base_external") else "shared between repeated blocks"
    with pytest.raises(FrontendError, match="parameter .*" + diagnostic):
        trace(Model, lambda _: (torch.randn(2, 2, 3),), None, {"x": "BTF"},
              axes={"depth": (1, 2)}, check=check)


@pytest.mark.parametrize("check", [False, True])
def test_parallel_repeated_blocks_reject(check):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 3)

        def forward(self, x):
            return x + self.proj(x)

    class Model(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = nn.ModuleList(Block() for _ in range(depth))

        def forward(self, x):
            outputs = [block(x) for block in self.blocks]
            return sum(outputs)

    with pytest.raises(FrontendError, match="connections.*sequential"):
        trace(Model, lambda _: (torch.randn(2, 3, 3),), None, {"x": "BTF"},
              axes={"depth": (1, 2)}, check=check)


@pytest.mark.parametrize("operation", ["mul", "reverse_mul", "div", "reverse_div"])
@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("value", [2., 3.])
def test_fixed_table_products_execute_or_reject_reciprocal(operation, check, value):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.register_buffer("table", torch.tensor([value]))

        def forward(self, x):
            y = self.proj(x)
            if operation == "mul":
                return y * self.table
            if operation == "reverse_mul":
                return self.table * y
            if operation == "div":
                return y / self.table
            return self.table / y

    if operation == "reverse_div":
        with pytest.raises(FrontendError, match="fixed-table division by a tensor"):
            trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check)
    else:
        traced = trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check)
        assert any("table_value" in op.attrs for op in traced.graph.ops)
        model = Model(4)
        inputs = (torch.randn(2, 3, 3),)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        with torch.no_grad():
            recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("features", [False, True])
def test_physical_permutation_rejects_unrepresented_order(check, features):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.width = width

        def forward(self, x):
            y = self.proj(x)
            return y.reshape(2, 3, 2, self.width // 2).transpose(2, 3) if features else y.transpose(0, 1)

    with pytest.raises(FrontendError, match="permutation.*physical execution"):
        trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("option, first, second", [
    ("kernel_size", (1, 3), (3, 1)),
    ("stride", (1, 2), (2, 1)),
    ("padding", (0, 1), (1, 0)),
    ("dilation", (1, 2), (2, 1)),
])
def test_convolution_spatial_variation_reject(check, option, first, second):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            options = {"kernel_size": (3, 3), "padding": (1, 1)}
            options[option] = first if width == 4 else second
            if option == "kernel_size":
                options["padding"] = tuple(k // 2 for k in options[option])
            self.conv = nn.Conv2d(3, width, **options)

        def forward(self, x):
            y = self.conv(x)
            return y.flatten(2).transpose(1, 2), y

    with pytest.raises(FrontendError, match=f"conv: Conv2d {option} differs"):
        trace(Model, lambda _: (torch.randn(2, 3, 5, 5),), (4, 8), {"x": "BCHW"}, check=check)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("kind", ["int", "list", "tuple", "slice"])
def test_position_selector_variation_reject(check, kind):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            index = 0 if width == 4 else 1
            self.index = {"int": index, "list": [index], "tuple": (index,),
                          "slice": slice(index, index + 1)}[kind]

        def forward(self, x):
            return self.proj(x)[:, self.index]

    with pytest.raises(FrontendError, match="position selector differs"):
        trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("check", [False, True])
def test_functional_layer_norm_position_axes_reject(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.width = width

        def forward(self, x):
            return F.layer_norm(self.proj(x), (5, self.width))

    with pytest.raises(FrontendError, match="normalized trailing axes.*feature"):
        trace(Model, lambda _: (torch.randn(2, 5, 3),), (4, 8), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("check", [False, True])
def test_channel_movedim_to_token_layout_executes(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1)

        def forward(self, x):
            return self.conv(x).flatten(2).movedim(1, 2)

    traced = trace(Model, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"}, check=check)
    assert traced.graph.return_inputs[0].producer.attrs["order"] == (0, 2, 1)


@pytest.mark.parametrize("check", [False, True])
def test_repeated_stack_return_changes_reject(check):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 3)

        def forward(self, x):
            return x + self.proj(x)

    class Model(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = nn.Sequential(*(Block() for _ in range(depth)))
            self.depth = depth

        def forward(self, x):
            return self.blocks(x) * self.depth

    with pytest.raises(FrontendError, match="returns differ from sequential"):
        trace(Model, lambda _: (torch.randn(2, 3, 3),), None, {"x": "BTF"},
              axes={"depth": (1, 2)}, check=check)


def test_fixed_table_position_multiplier_executes():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.register_buffer("table", torch.tensor([[2.], [-3.], [0.5]]))

        def forward(self, x):
            return self.proj(x) * self.table

    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"})


def test_singleton_axis_is_inserted_before_fixed_table_multiplication():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.register_buffer("table", torch.tensor([[[1.]], [[2.]], [[3.]]]))

        def forward(self, x):
            y = self.proj(x).unsqueeze(2) * self.table
            return F.mse_loss(x, x), y

    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"})


@pytest.mark.parametrize("transpose", [False, True])
def test_metadata_layout_materialization_uses_executor_batch_axis(transpose):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.proj = nn.Linear(3, width)
            self.register_buffer("scalar", torch.tensor(2.0))

        def forward(self, x):
            x = self.proj(x)
            if transpose:
                x = x.transpose(0, 1)
            x = x.unsqueeze(0) * self.scalar
            return x.reshape(3, 2, self.width) if transpose else x.reshape(2, 3, self.width)

    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"})


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("expanded", [False, True])
def test_generated_embedding_position_inputs_execute(functional, expanded):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.embedding = nn.Embedding(7, width)

        def forward(self, x):
            ids = torch.arange(x.shape[1], device=x.device) + 1
            if expanded:
                ids = ids.unsqueeze(0).expand(x.shape[0], -1)
            positions = F.embedding(ids, self.embedding.weight) if functional else self.embedding(ids)
            return self.proj(x) + positions

    traced = trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"})
    assert len(traced.integer_inputs) == 1


@pytest.mark.slow
def test_mean_pooled_vit_rejects_before_graph_check():
    build = lambda width: MeanViT(width, n_layer=1)
    for check in (False, True):
        with pytest.raises(FrontendError, match="mean.*no physical execution"):
            trace(build, IMAGES, (64, 128), {"x": "BCHW"}, stacks={"blocks": "depth"}, check=check)


@pytest.mark.parametrize("check", [False, True])
def test_spatial_position_permutation_executes(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return x.reshape(x.shape[0], -1, x.shape[-1]), x.transpose(1, 2)

    traced = trace(Model, lambda model: (torch.randn(2, 3, 5, model.width),),
                   (4, 8), {"x": "BHWF"}, check=check)
    assert traced.graph.return_inputs[-1].producer.attrs["order"] == (0, 2, 1, 3)


@pytest.mark.parametrize("check", [False, True])
def test_functional_layer_norm_trailing_axis_variation_reject(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.shape = (width,) if width == 4 else (5, width)

        def forward(self, x):
            return F.layer_norm(self.proj(x), self.shape)

    with pytest.raises(FrontendError, match="normalized trailing axis count differs"):
        trace(Model, lambda _: (torch.randn(2, 5, 3),), (4, 8), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("check", [False, True])
def test_attention_score_views_keep_canonical_pairwise_layout(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.q = nn.Linear(3, width)
            self.k = nn.Linear(3, width)
            self.v = nn.Linear(3, width)

        def forward(self, x):
            q = self.q(x).reshape(2, 3, 2, self.width // 2).transpose(1, 2)
            k = self.k(x).reshape(2, 3, 2, self.width // 2).transpose(1, 2)
            v = self.v(x).reshape(2, 3, 2, self.width // 2).transpose(1, 2)
            scores = (q @ k.transpose(-1, -2))[..., None].reshape(2, 2, 3, 3)
            probs = scores.softmax(-1)
            return (probs @ v).transpose(1, 2).reshape(2, 3, self.width)

    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("check", [False, True])
def test_spatial_feature_position_interleave_executes(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            y = x.reshape(2, 3, 5, 2, self.width // 2).permute(0, 1, 3, 2, 4).reshape(2, 6, 5, self.width // 2)
            return y.reshape(2, 30, self.width // 2), y

    traced = trace(Model, lambda model: (torch.randn(2, 3, 5, model.width),),
                   (4, 8), {"x": "BHWF"}, check=check)
    assert any(op.attrs.get("order") == (0, 1, 3, 2, 4) for op in traced.graph.ops)


@pytest.mark.parametrize("check", [False, True])
def test_physical_reshape_uses_permuted_batch_axis(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            y = x.transpose(0, 1).reshape(3, 2, 5, self.width)
            return y.permute(1, 0, 2, 3).reshape(2, 15, self.width), y

    traced = trace(Model, lambda model: (torch.randn(2, 3, 5, model.width),), (4, 8),
                   {"x": "BHWF"}, check=check)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    assert reshape.attrs["source_batch_axis"] == 1
    model = Model(4)
    inputs = (torch.randn(2, 3, 5, 4),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("form", ["operator", "torch", "method"])
def test_rotary_negation_preserves_outputs_and_gradients(form):
    class Rotary(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.half = width // 2
            self.proj = nn.Linear(4, width, bias=False)
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            y = self.proj(x)
            first, second = y[..., :self.half], y[..., self.half:]
            if form == "operator":
                negative = -second
            elif form == "torch":
                negative = torch.neg(second)
            else:
                negative = second.neg()
            rotated = torch.cat((negative, first), dim=-1)
            return self.out(y * 0.6 + rotated * 0.8)

    traced = trace(Rotary, lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"})
    assert any(op.kind == "scale" and op.attrs.get("base_factor", 0) < 0 for op in traced.graph.ops)


def test_feature_slice_resolves_fx_bounds_in_each_build():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)

        def forward(self, x):
            y = self.proj(x)
            return y[..., :y.shape[-1] // 2]

    traced = trace(Model, lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"})
    selected = next(op for op in traced.graph.ops if op.attrs.get("select"))
    assert selected.attrs["select"] == {0: (0, 0.5)}


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("layout,shape,table_shape", [("BFTF", (2, 3, 5, 4), (1, 3, 1, 1)),
                                                     ("BF", (2, 3), (3,))])
def test_fixed_multiplier_preserves_physical_broadcast(check, layout, shape, table_shape):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(()))
            self.register_buffer("table", torch.tensor([1., 2., 3.]).reshape(table_shape))

        def forward(self, x):
            return x * self.table * self.gain

    traced = trace(Model, lambda _: (torch.randn(shape),), (4, 8), {"x": layout}, check=check)
    model = Model(4)
    inputs = (torch.randn(shape),)
    gm = _symbolic_trace(model)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("check", [False, True])
def test_functional_normalization_epsilon_variation_rejects(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.read = nn.Linear(width, 2)
            self.width = width

        def forward(self, x):
            return self.read(F.layer_norm(self.proj(x), (self.width,), eps=0.1 * self.width))

    with pytest.raises(FrontendError, match="layer_norm.*epsilon varies"):
        trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_affine_free_layer_norm_cancellation_check(seed):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.width = width

        def forward(self, x):
            return F.layer_norm(self.proj(x), (self.width,))

    torch.manual_seed(seed)
    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"})


def _assert_traced_input_gradient(traced, model, inputs):
    model = model.double()
    engine, _ = _build_check_graph(traced, model)
    expected_input = inputs[0].double().clone().requires_grad_()
    actual_input = expected_input.detach().clone().requires_grad_()
    expected = model(expected_input)
    gm = _symbolic_trace(model, (actual_input,))
    recorder = _Recorder(gm)
    recorder.run(actual_input)
    _, outputs = _run_check_graph(traced, model, engine, (actual_input,), gm, recorder.values)
    actual = outputs[0]
    projection = torch.randn_like(expected)
    expected_gradient, = torch.autograd.grad((expected * projection).sum(), expected_input)
    actual_gradient, = torch.autograd.grad((actual * projection).sum(), actual_input)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("check", [False, True])
def test_scalar_buffer_matrix_product_then_cat(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.register_buffer("scalar_buffer", torch.tensor(2.5))

        def forward(self, x):
            y = self.proj(x) * self.scalar_buffer
            return torch.cat((y, y), dim=-1)

    inputs = (torch.randn(2, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BF"}, check=check)
    model = Model(4)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    _assert_traced_input_gradient(traced, model, inputs)
    assert not any("physical_shape" in op.attrs for op in traced.graph.ops)


@pytest.mark.parametrize("scalar_shape", [(), (1,), (1, 1, 1, 1)])
def test_scalar_buffer_unsqueeze_cat_reshape_outputs_and_gradients(scalar_shape):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.proj = nn.Linear(3, width)
            self.register_buffer("scalar_buffer", torch.full(scalar_shape, 2.5))

        def forward(self, x):
            y = self.proj(x).unsqueeze(2) * self.scalar_buffer
            return torch.cat((y, y), dim=-1).reshape(2, 3, 2 * self.width)

    inputs = (torch.randn(2, 3, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
    _assert_traced_input_gradient(traced, Model(4), inputs)
    assert not any("physical_shape" in op.attrs for op in traced.graph.ops)


_SCALAR_LAYOUT_CONSTRUCTS = {
    "module_linear": lambda m, y: m.inner(y),
    "functional_linear": lambda m, y: F.linear(y, m.inner.weight, m.inner.bias),
    "layer_norm": lambda m, y: m.layer_norm(y),
    "rms_norm": lambda m, y: m.rms_norm(y),
    "functional_layer_norm": lambda m, y: F.layer_norm(y, (m.width,)),
    "functional_rms_norm": lambda m, y: F.rms_norm(y, (m.width,)),
    "normalize": lambda m, y: F.normalize(y, dim=-1),
    "relu": lambda m, y: F.relu(y),
    "gelu": lambda m, y: F.gelu(y),
    "silu": lambda m, y: F.silu(y),
    "module_activation": lambda m, y: m.activation(y),
    "tanh": lambda m, y: y.tanh(),
    "sigmoid": lambda m, y: y.sigmoid(),
    "sin": lambda m, y: torch.sin(y),
    "cos": lambda m, y: torch.cos(y),
    "neg": lambda m, y: -y,
    "clone": lambda m, y: y.clone(),
    "detach": lambda m, y: y + y.detach(),
    "add": lambda m, y: y + y,
    "offset": lambda m, y: y + 0.5,
    "table_offset": lambda m, y: y + m.scalar_buffer,
    "multiply": lambda m, y: y * y,
    "literal_scale": lambda m, y: y * 0.5,
    "divide": lambda m, y: y / m.scalar_buffer,
    "gain": lambda m, y: y * m.gain,
    "mapped_gain": lambda m, y: y * m.gain.sigmoid(),
    "detached_gain": lambda m, y: y * m.gain.detach(),
    "bias": lambda m, y: y + m.bias,
    "lerp": lambda m, y: torch.lerp(y, y * 0.5, m.gain),
    "cat": lambda m, y: torch.cat((y, y), dim=-1),
    "slice": lambda m, y: y[..., :m.width // 2],
    "chunk": lambda m, y: y.chunk(2, dim=-1)[0],
    "split": lambda m, y: y.split(m.width // 2, dim=-1)[0],
    "tensor_split": lambda m, y: torch.tensor_split(y, 2, dim=-1)[0],
    "repeat_interleave": lambda m, y: y.repeat_interleave(2, dim=-1),
    "transpose": lambda m, y: y.transpose(0, 1),
    "expand": lambda m, y: y.unsqueeze(-1).expand(*y.shape, 2).flatten(-2),
    "repeat": lambda m, y: y.unsqueeze(-2).repeat(*([1] * (y.ndim - 1)), 2, 1).flatten(-2),
    "sdpa": lambda m, y: m.attend(y, fused=True),
    "attention_matmul": lambda m, y: m.attend(y, fused=False),
    "embedding": lambda m, y: y + m.embedding(torch.arange(5)).reshape(1, 5, *([1] * (y.ndim - 3)), m.width),
    "functional_embedding": lambda m, y: y + F.embedding(torch.arange(5), m.embedding.weight).reshape(
        1, 5, *([1] * (y.ndim - 3)), m.width),
    "position_slice": lambda m, y: y[:, 1:4],
    "position_list": lambda m, y: y[:, [0, 3]],
}


@pytest.mark.parametrize("construct", _SCALAR_LAYOUT_CONSTRUCTS)
@pytest.mark.parametrize("order", ["before", "after"])
@pytest.mark.parametrize("unsqueeze", [False, True])
def test_frontend_constructs_scalar_buffer_layout_composition(construct, order, unsqueeze):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.proj = nn.Linear(3, width)
            self.inner = nn.Linear(width, width)
            self.head_proj = nn.Linear(width, 3 * width)
            self.layer_norm = nn.LayerNorm(width)
            self.rms_norm = nn.RMSNorm(width)
            self.activation = nn.GELU()
            self.embedding = nn.Embedding(5, width)
            self.gain = nn.Parameter(torch.tensor(0.7))
            self.bias = nn.Parameter(torch.randn(width))
            self.register_buffer("scalar_buffer", torch.tensor([2.5]))
            factor = (3 if construct in {"sdpa", "attention_matmul"} else
                      2 if construct in {"cat", "repeat_interleave", "expand", "repeat"} else 1)
            divisor = 2 if construct in {"slice", "chunk", "split", "tensor_split"} else 1
            self.out = nn.Linear(factor * width // divisor, 2)

        def attend(self, y, fused):
            heads = self.head_proj(y).reshape(2, 5, 3, self.width).transpose(1, 2)
            if fused:
                attended = F.scaled_dot_product_attention(heads, heads, heads)
            else:
                scores = (heads @ heads.transpose(-1, -2)) / self.width ** 0.5
                attended = scores.softmax(dim=-1) @ heads
            return attended.transpose(1, 2).reshape(2, 5, 3 * self.width)

        def forward(self, x):
            y = self.proj(x)
            if order == "before":
                y = _SCALAR_LAYOUT_CONSTRUCTS[construct](self, y)
            if unsqueeze:
                y = y.unsqueeze(-2)
            y = y * self.scalar_buffer
            if order == "after":
                y = _SCALAR_LAYOUT_CONSTRUCTS[construct](self, y)
            y = self.out(y)
            if construct == "transpose":
                y = y.transpose(0, 1)
            return y.reshape(2, -1, 2)

    inputs = (torch.randn(2, 5, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
    model = Model(4)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    _assert_traced_input_gradient(traced, model, inputs)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("parameter", [False, True])
def test_physical_feature_broadcast_expansion_outputs_and_gradients(check, parameter):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(()))
            table = torch.arange(1., 4.).reshape(1, 3, 1, 1)
            if parameter:
                self.table = nn.Parameter(table)
            else:
                self.register_buffer("table", table)

        def forward(self, x):
            return x * self.table * self.gain

    inputs = (torch.randn(2, 1, 5, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BFTF"}, check=check)
    model = Model(4)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    _assert_traced_input_gradient(traced, model, inputs)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("tokens", [3, 5])
@pytest.mark.parametrize("operation", ["mul", "add", "div"])
def test_table_after_metadata_transpose(check, tokens, operation):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, 12)
            self.register_buffer("table", torch.arange(1., tokens + 1).reshape(tokens, 1))

        def forward(self, x):
            y = self.proj(x).reshape(2, tokens, 3, 4).transpose(1, 2)
            if operation == "mul":
                y = y * self.table
            elif operation == "add":
                y = y + self.table
            else:
                y = y / self.table
            return y.transpose(1, 2).reshape(2, tokens, 12)

    inputs = (torch.randn(2, tokens, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=check)
    model = Model(4)
    gm = _symbolic_trace(model)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    _assert_traced_input_gradient(traced, model, inputs)
    assert traced.graph.return_inputs[0].dims == traced.graph.params["proj.weight"].out_dims


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("parameter", [False, True])
def test_broadcast_expansion_dimensions_fans_outputs_and_gradients(check, parameter):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(()))
            if parameter:
                self.table = nn.Parameter(torch.arange(1., 4.))
            else:
                self.register_buffer("table", torch.arange(1., 4.))

        def forward(self, x):
            return x * self.table * self.gain

    traced = trace(Model, lambda _: (torch.randn(2, 1),), (4, 8), {"x": "BF"}, check=check)
    expand = next(op for op in traced.graph.ops if op.kind == "expand")
    assert [traced.base_sizes[d.name] for d in expand.inputs[0].dims] == [1]
    assert [traced.base_sizes[d.name] for d in expand.output.dims] == [3]
    gain = next(op for op in traced.graph.ops if op.param is traced.graph.params["gain"])
    assert traced.graph.fans(gain) == (Mono(), Mono())
    model = Model(4)
    inputs = (torch.randn(2, 1),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    _assert_traced_input_gradient(traced, model, inputs)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_functional_linear_maps_only_last_feature_axis(check, bias):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(width, 4))
            self.read = nn.Parameter(torch.randn(2, width))
            self.bias = nn.Parameter(torch.randn(width)) if bias else None

        def forward(self, x):
            return F.linear(F.linear(x, self.weight, self.bias), self.read)

    inputs = (torch.randn(2, 3, 5, 4),)
    traced = trace(Model, lambda _: inputs, (6, 12), {"x": "BTFF"}, check=check)
    p = traced.graph.params["weight"]
    assert [traced.base_sizes[d.name] for d in p.in_dims] == [4]
    assert [traced.base_sizes[d.name] for d in p.out_dims] == [6]
    linear = next(op for op in traced.graph.ops if op.param is p)
    assert traced.graph.fans(linear) == (Mono(), n(1))
    assert [traced.base_sizes[d.name] for d in linear.output.dims] == [5, 6]
    downstream = next(op for op in traced.graph.ops if op.param is traced.graph.params["read"])
    assert traced.graph.fans(downstream) == (n(1), Mono())
    assert [traced.base_sizes[d.name] for d in downstream.output.dims] == [5, 2]
    model = Model(6)
    gm = _symbolic_trace(model)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    _assert_traced_input_gradient(traced, model, inputs)


@pytest.mark.parametrize("length", [3, 5])
@pytest.mark.parametrize("form", ["movedim", "permute"])
def test_permutation_after_metadata_transpose_outputs_and_gradients(length, form):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)
            self.width = width

        def forward(self, x):
            y = self.proj(x).reshape(2, length, 3, self.width // 3).transpose(1, 2)
            y = y.movedim(1, 2) if form == "movedim" else y.permute(0, 2, 1, 3)
            return y.reshape(2, length, self.width)

    trace(Model, lambda _: (torch.randn(2, length, 4),), (12, 24), {"x": "BTF"})


@pytest.mark.parametrize("length", [2, 3])
@pytest.mark.parametrize("check", [False, True])
def test_batch_position_transpose_linear_outputs_and_gradients(length, check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(4, width)

        def forward(self, x):
            return self.fc(x.transpose(0, 1)).transpose(0, 1)

    traced = trace(Model, lambda _: (torch.randn(2, length, 4),), (8, 16), {"x": "BTF"}, check=check)
    model = Model(8)
    inputs = (torch.randn(2, length, 4),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("module", [False, True])
def test_cross_entropy_rejects_probability_targets(module):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.loss = nn.CrossEntropyLoss()

        def forward(self, logits, target):
            return self.loss(logits, target) if module else F.cross_entropy(logits, target)

    with pytest.raises(FrontendError, match=".*: cross_entropy requires integer class targets"):
        trace(Model, lambda _: (torch.randn(2, 3), torch.full((2, 3), 1 / 3)),
              (4, 8), {"logits": "BF", "target": "BF"}, check=False)


def test_graph_check_mse_checks_both_parameter_branches():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.p = nn.Linear(width, 3, bias=False).double()
            self.t = nn.Linear(width, 3, bias=False).double()

        def forward(self, x):
            return F.mse_loss(self.p(x), self.t(x))

    traced = trace(Model, lambda m: (torch.randn(2, m.p.in_features, dtype=torch.float64),),
                   (4, 8), {"x": "BF"})
    assert set(traced.graph.params) == {"p.weight", "t.weight"}


@pytest.mark.parametrize("selector", [slice(None, 3, -1), slice(3, None, -1), slice(None, None, -1),
                                      slice(None, -3, -1), slice(3, 0, -1), slice(0, 3, -2)])
def test_negative_step_position_slice_names_frontend_op(selector):
    class Selected(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)

        def forward(self, x):
            return self.proj(x)[:, selector, :]

    with pytest.raises(FrontendError, match="getitem.*slice.*negative step"):
        trace(Selected, lambda _m: (torch.randn(2, 8, 4),), (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("equal_residuals", [False, True])
@pytest.mark.parametrize("check", [False, True])
def test_weighted_mse_rejects_at_construction(positional, equal_residuals, check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x, target, weight):
            if positional:
                return F.mse_loss(x, target, None, None, "mean", weight)
            return F.mse_loss(x, target, weight=weight)

    prediction = torch.tensor([[[1., 1. if equal_residuals else 3.]]])
    example = lambda _: (prediction, torch.zeros_like(prediction), torch.tensor([[[1., 2.]]]))
    with pytest.raises(FrontendError, match="mse_loss.*weight"):
        trace(Model, example, (8, 16), {"x": "BTF", "target": "BTF", "weight": "BTF"}, check=check)


@pytest.mark.parametrize("module", [False, True])
@pytest.mark.parametrize("classes,positions", [(3, 3), (4, 3)])
def test_cross_entropy_physical_axis_rejects_value_and_gradient_mismatch(module, classes, positions):
    from tensor_engine import torch_ops

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.loss = nn.CrossEntropyLoss()

        def forward(self, prediction, target):
            return self.loss(prediction, target) if module else F.cross_entropy(prediction, target)

    prediction = torch.arange(classes * positions, dtype=torch.float64).reshape(1, classes, positions)
    prediction = (prediction.sin() * 3).requires_grad_()
    target = torch.tensor([[0, 1, 2]])
    expected = F.cross_entropy(prediction, target)
    canonical = torch_ops.cross_entropy(prediction.transpose(1, 2), target)
    torch.testing.assert_close(canonical, expected)
    torch.testing.assert_close(torch.autograd.grad(canonical, prediction, retain_graph=True)[0],
                               torch.autograd.grad(expected, prediction, retain_graph=True)[0])
    if classes == positions:
        wrong = torch_ops.cross_entropy(prediction, target)
        assert not torch.allclose(wrong, expected)
        assert not torch.allclose(torch.autograd.grad(wrong, prediction)[0],
                                  torch.autograd.grad(expected, prediction)[0])
    with pytest.raises(FrontendError, match=".*: cross_entropy requires the physical class axis"):
        trace(Model, lambda _: (prediction.detach(), target), (8, 16),
              {"prediction": "BTF", "target": "BT"}, check=False)


@pytest.mark.parametrize("transform", ["insert", "remove", "split", "permute"])
def test_physical_position_metadata_matches_execution(transform):
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import position_lengths
    from tensor_engine.torch_model import GraphModel, Shape

    class Layout(nn.Module):
        def forward(self, x, target):
            if transform == "insert":
                return x.reshape(x.shape[0], 1, x.shape[-1])
            if transform == "remove":
                return x.reshape(x.shape[0], x.shape[-1])
            if transform == "split":
                return torch.nn.functional.mse_loss(target, target), x.reshape(x.shape[0], 2, 3, x.shape[-1])
            return torch.nn.functional.mse_loss(target, target), x.permute(0, 2, 1, 3)

    shape = {"insert": (2, 4), "remove": (2, 1, 4), "split": (2, 6, 4), "permute": (2, 2, 3, 4)}[transform]
    layout = {"insert": "BF", "remove": "BTF", "split": "BTF", "permute": "BTSF"}[transform]
    example = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape)
    traced = trace(lambda _: Layout(), lambda _: (example, torch.ones(2, 4)), (4, 8), {"x": layout, "target": "BF"}, check=False)
    graph = traced.graph
    prediction = graph.return_inputs[-1]
    model = GraphModel(graph, None, {}, Shape(traced.base_sizes, {}, {}))
    outputs, records = model(None, record=True, inputs={"x": example, "target": torch.ones(2, 4)})
    actual = records[prediction.name][0]
    expected = Layout()(example, torch.ones(2, 4))
    expected = expected[-1] if isinstance(expected, tuple) else expected
    torch.testing.assert_close(actual, expected)
    lengths = position_lengths(prediction, model.ctx, {graph.tensors["x"]: shape[1:-1]})
    assert prediction.position_axes == len(lengths) == len(prediction.position_sizes)
    assert actual.shape == (2, *lengths, *(model.ctx.size(d) for d in prediction.dims))


@pytest.mark.parametrize("layout", ["BF", "BTF", "BT"])
def test_placeholder_position_metadata(layout):
    class Input(nn.Module):
        def forward(self, x):
            return torch.nn.functional.mse_loss(x, x)

    shape = {"BF": (2, 3), "BTF": (2, 4, 3), "BT": (2, 4)}[layout]
    traced = trace(lambda _: Input(), lambda _: (torch.ones(shape),), (4, 8), {"x": layout})
    tensor = traced.graph.tensors["x"]
    assert tensor.position_axes == layout.count("T")
    assert tensor.position_sizes == (traced.graph.seq,) * layout.count("T")


@pytest.mark.parametrize("functional", [False, True])
def test_position_free_embedding_metadata(functional):
    class Embedding(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embedding = nn.Embedding(5, width)
            self.head = nn.Linear(width, 3)

        def forward(self, ids):
            x = F.embedding(ids, self.embedding.weight) if functional else self.embedding(ids)
            return self.head(x)

    traced = trace(Embedding, lambda _: (torch.tensor([1, 2]),), (4, 8), {"ids": "B"})
    for tensor in traced.graph.tensors.values():
        assert tensor.position_axes == 0
        assert tensor.position_sizes == ()


def test_fixed_projection_keeps_bf_input_metadata():
    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.register_buffer("projection", torch.ones(4, 3))

        def forward(self, x):
            return x @ self.projection

    traced = trace(Projection, lambda _: (torch.ones(2, 4),), (4, 8), {"x": "BF"}, check=False)
    prediction = traced.graph.loss_inputs[0]
    assert prediction.position_axes == 0
    assert prediction.position_sizes == ()


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("padding", [(1, 2), "same", "valid"])
def test_convolution_position_lengths_match_physical_execution(groups, padding):
    from tensor_engine.primitives.base import position_lengths

    class Convolution(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(4, width, (3, 2), stride=1 if padding == "same" else (2, 1),
                                  padding=padding, dilation=(1, 2), groups=groups, bias=False)

        def forward(self, x):
            return self.conv(x).flatten(2).transpose(1, 2)

    traced = trace(Convolution, lambda _: (torch.ones(2, 4, 7, 8),), (4, 8), {"x": "BCHW"})
    tensor = next(op.output for op in traced.graph.ops if op.param is not None)
    from tensor_engine.frontend import _build_check_graph
    model, _ = _build_check_graph(traced, Convolution(4))
    lengths = position_lengths(tensor, model.ctx, {traced.graph.tensors["x"]: (7, 8)})
    expected = Convolution(4).conv(torch.ones(2, 4, 7, 8)).shape
    assert lengths == expected[2:]
    assert tensor.position_axes == 2
    assert len(tensor.dims) == 1


@pytest.mark.parametrize("grouped", [False, True])
def test_position_free_convolution_rejects_by_name(grouped):
    from tensor_engine import Graph

    graph = Graph()
    d = graph.dim("d")
    x = graph.slice(graph.input("x", d, encoding="dense"), (d,), "selected", position_index=(1, 0))
    with pytest.raises(ValueError, match="convolution_op.*position"):
        if grouped:
            graph.grouped_conv(x, d, d, d, d, "convolution_op", d)
        else:
            graph.conv(x, d, d, "convolution_op")


@pytest.mark.parametrize("check", [False, True])
def test_query_concat_rejects_before_execution(check):
    class Concat(nn.Module):
        def forward(self, x):
            scores = x @ x.transpose(-1, -2)
            return F.mse_loss(x, x), torch.cat([scores, scores], dim=1)

    with pytest.raises(FrontendError, match="cat.*last position axis"):
        trace(lambda _: Concat(), lambda _: (torch.ones(2, 4, 3),), (4, 8), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("layout,shape", [("FF", (2, 3)), ("BBF", (2, 2, 3)),
                                         ("BF", (2, 4, 3)), ("BTF", (2, 3))])
def test_invalid_placeholder_layout_rejects_by_input_name(layout, shape):
    class Objective(nn.Module):
        def forward(self, x):
            return F.mse_loss(x, x)

    with pytest.raises(FrontendError, match="x.*batch axis.*recorded rank"):
        trace(lambda _: Objective(), lambda _: (torch.ones(shape),), (4, 8), {"x": layout}, check=False)


def test_bf_virtual_position_axis_does_not_survive_physical_reshape():
    class Layout(nn.Module):
        def forward(self, x):
            return x[:, None, :].reshape(2, 3)

    traced = trace(lambda _: Layout(), lambda _: (torch.zeros(2, 3),), (4, 8), {"x": "BF"})
    prediction = traced.graph.loss_inputs[0]
    assert prediction.position_axes == 0
    assert prediction.position_sizes == ()


@pytest.mark.parametrize("kind", ["add", "mul", "lerp"])
def test_virtual_position_broadcast_is_rejected_by_name(kind):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.5))

        def forward(self, x, value):
            value = value[:, None, None, :]
            if kind == "add":
                y = x + value
            elif kind == "mul":
                y = x * value
            else:
                y = torch.lerp(x, value, self.weight)
            return y.reshape(2, 12, 3)

    with pytest.raises(FrontendError, match=f"{kind}.*positional broadcasting is not supported"):
        trace(Model, lambda _: (torch.randn(2, 3, 4, 3), torch.randn(2, 3)),
              (4, 8), {"x": "BHWF", "value": "BF"}, check=False)


@pytest.mark.parametrize("functional", [False, True])
def test_embedding_rejects_feature_axes_in_indices_by_name(functional):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embedding = nn.Embedding(5, width)

        def forward(self, x):
            y = F.embedding(x, self.embedding.weight) if functional else self.embedding(x)
            return F.mse_loss(y, y)

    with pytest.raises(FrontendError, match="embedding.*batch/position axes"):
        trace(Model, lambda _: (torch.zeros(2, 3, dtype=torch.long),), (4, 8), {"x": "BF"}, check=False)


@pytest.mark.parametrize("objective", [False, True])
def test_growing_position_layout_rejects_by_input_name(objective):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return F.mse_loss(x, x) if objective else x

    with pytest.raises(FrontendError, match="input x.*growing position layouts"):
        trace(Model, lambda model: (torch.ones(2, model.width, 3),), (4, 8), {"x": "BTF"}, check=False)


def test_fixed_projection_preserves_multiple_feature_axes():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.register_buffer("projection", torch.ones(3, 2))

        def forward(self, x):
            y = x @ self.projection
            return F.mse_loss(y, y)

    traced = trace(Model, lambda _: (torch.ones(2, 4, 3),), (4, 8), {"x": "BFF"})
    tensor = traced.graph.loss_inputs[0]
    assert tensor.position_axes == 0
    assert tuple(traced.base_sizes[d.name] for d in tensor.dims) == (4, 2)


@pytest.mark.parametrize("case", ["parameter", "changing_buffer", "position"])
def test_fixed_projection_rejects_unmodeled_dependencies_or_layouts(case):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.linear = nn.Linear(3, 3)
            self.register_buffer("projection", torch.ones(width if case == "changing_buffer" else 3, 2))

        def forward(self, x):
            x = self.linear(x) if case == "parameter" else x.transpose(1, 2) if case == "position" else x
            y = x @ self.projection
            return F.mse_loss(y, y)

    example = lambda model: (torch.ones(2, 3, 4) if case == "position" else
                             torch.ones(2, model.width if case == "changing_buffer" else 3),)
    with pytest.raises(FrontendError, match="matmul.*fixed projection"):
        trace(Model, example, (4, 8), {"x": "BTF" if case == "position" else "BF"}, check=False)

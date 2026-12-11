"""PyTorch frontend: ordinary nn.Modules traced at three widths and turned into engine graphs."""
import copy
import gc
import importlib
import math
import re
import weakref
from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn
import torch.nn.utils.parametrize as parametrize

from tensor_engine.parameterization import coefficient_premises
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine import ADAM, MUON, SGD, format_table, Mono, Sphere, derive, derive_for, lint, parameterize
from tensor_engine import roles, rule_memo, solve
from tensor_engine.exponents import ONE, mono_min
from tensor_engine import init_law
from tensor_engine.activations import ACTIVATIONS, bounded_decay, resolve, sqrt_softplus
from tensor_engine.assumptions import (DENSE_GRADIENT_SUPPORT, DENSE_GRADIENT_SUPPORT_BEYOND_SAMPLE, UNREACHED_PARAMETER,
                                       Assumptions, ExactRank, GradientScale, bounded_data, bounded_input_range,
                                       nonpositive_input, positive_input_floor, subgaussian_input)
from tensor_engine.parameterization import Status
from tensor_engine.solve import position_reads
from tensor_engine.index_maps import extents
from tensor_engine.calculus import Chain, Kronecker, Orthogonal
from tensor_engine.codegen import generate
from experiments.models.vit import ViT
from tensor_engine.errors import DerivationError, FrontendError, UnsupportedMeasurementError
from tensor_engine.frontend import (_Recorder, _build_check_graph, _check_graph, _is_interpolate_target, _is_pad_target,
                                    _parameter_operation, _symbolic_trace, _validate_gqa_heads, multiplier,
                                    runtime_mask_reason, trace)
from tensor_engine.primitives.keymask import keymask
from tensor_engine.primitives.rope import rotary
from tensor_engine.primitives.concat import _joined_axis
from tensor_engine.primitives.sink_softmax import sink_softmax

from tensor_engine.model_zoo.hdit import HDiT
from tensor_engine.model_zoo.torch_models import CNN, GPT, MLP
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives import of
from tensor_engine.primitives.act import (SUBGAUSSIAN_LAW, capped, input_regime, nonpositive_claims, nonpositive_read,
                                         range_claims)
from tensor_engine.graph import Count, Graph, total_size
from tensor_engine.primitives.base import (BOUNDED, NONNEGATIVE, NONPOSITIVE, POSITIVE, SUBGAUSSIAN, Tail,
                                          data_premises, entry_ceiling, entry_floor, entry_tail)
from tensor_engine.torch_ops import Context
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import module_conformance
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.linear import read_fans
from tests import bands
from tests.cached import cache, copied

n = lambda p: Mono.of(width=p)  # noqa: E731
TOKENS = lambda m: (torch.randint(0, 64, (2, 16)),)  # noqa: E731


def _context(seq_len, extents=None, ratios=None, **fields) -> Context:
    """A real execution context for count and first-step rules: the sequence length, the graph's recorded input extents
    and the ratios."""
    return Context(size=lambda d: 1, base_size=None, factor=lambda op: 1.0, init_scale=None, multiplier=None,
                   base_residuals=None, base_std={}, seq_len=seq_len, ratios=ratios or {}, position_extents=extents or {},
                   **fields)


def test_equal_feature_dimensions_count_unmatched_gain_occurrence_as_a_use():
    class Gain(nn.Module):
        def __init__(self, width, batch, seq):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(width))
            self.batch = batch
            self.seq = seq

        def forward(self, x):
            return x * self.gain

    example = lambda m: (torch.randn(m.batch, m.seq, m.gain.numel(), m.gain.numel()),)  # noqa: E731
    traced = trace(Gain, example, widths=None,
                   axes={"width": (2, 4), "batch": (2, 6), "seq": (3, 12)}, layouts={"x": "BTFF"},
                   objective=CROSS_ENTROPY)
    op = next(op for op in traced.graph.ops if op.param is traced.graph.params["gain"])
    assert op.attrs["uses"] == Mono.of(batch=1, seq=1, width=1)
    assert param_geometry(traced.graph)["gain"].uses == Mono.of(batch=1, seq=1, width=1)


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
            return scores * causal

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

    trace(Packed, lambda m: (torch.randn(2, 4, m.qkv.in_features),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("dim", [2, -1])
def test_unbind_last_feature_axis_executes_exactly(dim):
    class LastAxis(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x.unbind(dim)[0]

    trace(LastAxis, lambda _: (torch.randn(2, 4, 3),), (8, 16), {"x": "BTF"})


class _SplitHeads(nn.Module):
    def __init__(self, width, pieces=2, operation="chunk"):
        super().__init__()
        self.pieces, self.operation = pieces, operation
        self.fused = nn.Linear(width, pieces * width)
        self.heads = nn.ModuleList(nn.Linear(width, width) for _ in range(pieces))

    def forward(self, x):
        y = self.fused(x)
        if self.operation == "chunk":
            parts = y.chunk(self.pieces, -1)
        elif self.operation == "split":
            parts = y.split(y.shape[-1] // self.pieces, -1)
        else:
            parts = y.view(y.shape[0], self.pieces, -1).unbind(1)
        return sum(head(part) for head, part in zip(self.heads, parts))


def _split_rules(pieces, operation, batch):
    traced = trace(lambda width: _SplitHeads(width, pieces, operation),
                   lambda m: (torch.randn(batch, m.fused.in_features),), (8, 16), {"x": "BF"}, objective=CROSS_ENTROPY)
    return format_table(parameterize(derive_for(traced.graph, ADAM), ADAM))


@pytest.mark.parametrize("operation", ["chunk", "split", "unbind"])
@pytest.mark.parametrize("pieces", [2, 3, 4])
def test_split_of_a_batch_feature_input_traces_at_coincident_batch_sizes(operation, pieces):
    """The slice reads the layout's feature axes, never a size match: the batch equals the base width, the piece
    count or the piece size without changing the graph check or the derived rules."""
    expected = _split_rules(pieces, operation, 13)
    for batch in dict.fromkeys((pieces, 8, 16, 8 * pieces, 8 // pieces if 8 % pieces == 0 else 5)):    # 8 * 2 == 16
        assert _split_rules(pieces, operation, batch) == expected


@pytest.mark.parametrize("operation", ["unbind", "split", "chunk", "tensor_split", "feature"])
def test_feature_selection_first_step_pads_the_kept_feature(operation):
    import math
    from types import SimpleNamespace
    from tensor_engine.primitives.reshape import Reshape
    from tensor_engine.step_constants import Stat

    class Selection(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            if operation == "unbind":
                return x.unbind(-1)[0]
            if operation == "split":
                return x.split(1, -1)[0]
            if operation == "chunk":
                return x.chunk(3, -1)[0]
            if operation == "tensor_split":
                return x.tensor_split(3, -1)[0]
            if operation == "feature":
                return x[..., :1]
            raise AssertionError(operation)

    traced = trace(Selection, lambda _: (torch.ones(2, 3, 3),), (8, 16), {"x": "BTF"})
    op = next(op for op in traced.graph.ops if op.attrs.get("slice"))
    x = torch.ones(2, 3, 3, dtype=torch.float64, requires_grad=True)
    output = Reshape().run(op, [x], None, SimpleNamespace(size=lambda d: traced.base_sizes[d.name]))
    gradient, = torch.autograd.grad(output.sum(), x)
    assert gradient.square().mean().sqrt().item() == pytest.approx(3 ** -0.5)
    sizes = traced.base_sizes
    step = SimpleNamespace(ctx=SimpleNamespace(size=lambda d: sizes[d.name],
                                               numel=lambda dims: math.prod(sizes[d.name] for d in dims)))
    g = Reshape().first_step(op, [Stat(1.0)], None, step).backward(Stat(1.0))[0]
    np.testing.assert_array_equal(g.profile, [3.0, 0.0, 0.0])       # the executed gradient's zeros, as `run` selects


@pytest.mark.parametrize("positions", [[0, 2], [0, 0, 2]])
def test_position_index_first_step_matches_the_executed_step(positions):
    """A traced position selection read out directly (repeated indices accumulate): the loss reads the selected
    positions, and both maps' first-step gains match the executed step within 15% + 3 SE (the same model without the
    selection is 13% off on the readout at this width)."""
    from tests.step_constants_cases import check, measure, predict

    class Selection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.inp, self.output = nn.Linear(6, width, bias=False), nn.Linear(width, 3, bias=False)

        def forward(self, x):
            return self.output(torch.tanh(self.inp(x))[:, positions, :])

    traced = trace(Selection, lambda m: (torch.ones(2, 4, 6),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    sc = predict(traced.graph, ADAM, base, {}, 4, 4)
    check(sc, measure(traced.graph, ADAM, base, {}, 4, 4, 200), {"inp.weight", "output.weight"}, 0.15)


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
            return pieces[0]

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
            index = int(self.width > 8) if vary == "selector" else 0
            if operation == "split":
                pieces = x.split(self.width // 2, dim)
            elif operation == "chunk":
                pieces = x.chunk(2, dim)
            else:
                pieces = x.tensor_split(2, dim)
            return pieces[index]

    example = lambda m: (torch.arange(m.width ** 2, dtype=torch.float64).reshape(1, 1, m.width, m.width),)
    with pytest.raises(FrontendError, match=rf"getitem.*{operation} {vary} varies across builds"):
        trace(Selection, example, (8, 16), {"x": "BTFF"})


class _GrowingUnbind(nn.Module):
    def __init__(self, width, dim=-1):
        super().__init__()
        self.dim = dim
        self.up = nn.Linear(4, width, bias=False)

    def forward(self, x):
        return self.up(x).unbind(self.dim)[4]


@pytest.mark.parametrize("dim", [2, -1])
@pytest.mark.parametrize("check", [False, True])
def test_unbind_of_a_growing_axis_is_refused(dim, check):
    """One of n width-scaling coordinates: its map's gradient lives in one row of n, which no rule reads."""
    with pytest.raises(FrontendError, match="selecting 1 of n width-scaling coordinates has no rule"):
        trace(lambda width: _GrowingUnbind(width, dim), lambda m: (torch.randn(2, 4, 4),), (8, 16), {"x": "BTF"},
              check=check)


@pytest.mark.parametrize("selection", [0, [0], slice(0, 1)])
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

    examples = iter((torch.zeros(2, 4, dtype=torch.long), *(torch.full((2, 4), 3, dtype=torch.long),) * 2))
    with pytest.raises(FrontendError, match=r"unsupported op.*le"):
        trace(RuntimeMask, lambda _: (next(examples),), (8, 16), {"ids": "BT"})


def test_normalised_integer_ids_are_rejected():
    class NormalisedIds(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, ids):
            return F.normalize(ids.float(), dim=-1)

    with pytest.raises(FrontendError, match=r"normalize: integer ids have no tensor to lay out; they enter the "
                                            r"network only through an embedding"):
        trace(NormalisedIds, lambda _: (torch.zeros(2, 4, dtype=torch.long),), (8, 16), {"ids": "BT"})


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

    # against a buffer the comparison is a feature map of the ids (`frontend.FEATURE_MAP_USE`)
    reason = rf"unsupported op.*{operation}" if operand == "positions" else "only through a linear map"
    with pytest.raises(FrontendError, match=reason):
        trace(RuntimeMask, lambda _: (torch.zeros(2, 4, dtype=torch.long),), (8, 16), {"ids": "BT"})


def test_sym_size_on_physical_layout_is_metadata_only():
    """Diffusers reads spatial dimensions with sym_size.int (unet_2d_blocks.py:2527)."""
    class SpatialSize(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            height = torch.ops.aten.sym_size.int(x, 2)
            return x.reshape(x.shape[0], x.shape[1], height, -1)

    trace(SpatialSize, lambda _: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})


BATCH_NORMS = {"1d_features": (nn.BatchNorm1d, (), "BF"), "1d_positions": (nn.BatchNorm1d, (5,), "BCT"),
               "1d_transposed": (nn.BatchNorm1d, (5,), "BTF"), "2d": (nn.BatchNorm2d, (3, 3), "BCHW"),
               "3d": (nn.BatchNorm3d, (2, 3, 3), "BCDHW")}     # norm, position sizes, input layout


@pytest.mark.parametrize("case", BATCH_NORMS)
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("statistics", ["tracked", "untracked", "removed"])
def test_batch_norm_modes_match_module_or_reject(case, training, statistics):
    """Torch normalises with batch statistics in training mode or without running statistics, and applies the
    running statistics otherwise (torch/nn/modules/batchnorm.py, `bn_training`): the first executes exactly, the
    second executes from the module's running-statistic buffers."""
    norm, positions, layout = BATCH_NORMS[case]

    class BatchNorm(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.norm = norm(width, track_running_stats=statistics != "untracked")
            nn.init.normal_(self.norm.weight)
            nn.init.normal_(self.norm.bias)
            if statistics == "tracked":
                self.norm.running_mean.normal_()
                self.norm.running_var.uniform_(0.5, 2.0)
            if statistics == "removed":
                self.norm.running_mean = self.norm.running_var = None
            self.train(training)

        def forward(self, x):
            return self.norm(x.transpose(1, 2)).transpose(1, 2) if layout == "BTF" else self.norm(x)

    def example(model):
        width = model.norm.num_features
        return (torch.randn(4, *positions, width) if layout == "BTF" else torch.randn(4, width, *positions),)

    traced = trace(BatchNorm, example, (8, 16), {"x": layout}, objective=CROSS_ENTROPY)
    model = BatchNorm(8)
    _assert_traced_input_gradient(traced, model, example(model))


def test_batch_norm_statistics_must_agree_between_builds():
    build = lambda width: nn.Sequential(nn.BatchNorm1d(width)).train(width == 8)  # noqa: E731
    with pytest.raises(FrontendError, match="uses batch statistics in some builds only"):
        trace(build, lambda m: (torch.randn(4, m[0].num_features),), (8, 16), {"input_1": "BF"})


def test_eval_batch_norm_fixed_channels_across_two_position_axes():
    class Model(nn.Module):
        def __init__(self, height, width):
            super().__init__()
            self.height = height
            self.width = width
            self.norm = nn.BatchNorm2d(3).eval()

        def forward(self, x):
            return self.norm(x)

    def build(height, width):
        return Model(height, width)

    def example(model):
        return (torch.randn(2, 3, model.height, model.width, requires_grad=True),)

    traced = trace(build, example, None, {"x": "BCHW"}, axes={"height": (4, 6), "width": (5, 7)})
    for height, width in ((4, 7), (6, 5)):
        model = build(height, width)
        model.norm.running_mean.copy_(torch.tensor([-2.0, 0.5, 1.0]))
        model.norm.running_var.copy_(torch.tensor([0.25, 1.5, 3.0]))
        inputs = example(model)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        with torch.no_grad():
            recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values,
                     traced.ratios({"height": height, "width": width}))


def test_eval_batch_norm_uses_each_repeated_stack_members_buffers():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.BatchNorm1d(3).eval()

        def forward(self, x):
            return x + self.norm(x)

    class Model(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.blocks = nn.ModuleList(Block() for _ in range(depth))

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    def example(_):
        return (torch.randn(2, 3, 4, requires_grad=True),)

    traced = trace(Model, example, None, {"x": "BCT"}, axes={"depth": (1, 2)})
    model = Model(2)
    model.blocks[0].norm.running_mean.copy_(torch.tensor([-2.0, 0.5, 1.0]))
    model.blocks[0].norm.running_var.copy_(torch.tensor([0.25, 1.5, 3.0]))
    model.blocks[1].norm.running_mean.copy_(torch.tensor([1.5, -1.0, 0.25]))
    model.blocks[1].norm.running_var.copy_(torch.tensor([2.5, 0.5, 4.0]))
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, {"depth": 2.0})


def test_eval_batch_norm_rejects_eps_that_differs_between_builds():
    def build(width):
        return nn.Sequential(nn.BatchNorm1d(width, eps=1e-5 if width == 3 else 1e-4)).eval()

    with pytest.raises(FrontendError, match="BatchNorm1d eps differs between builds"):
        trace(build, lambda model: (torch.randn(2, model[0].num_features),), (3, 5),
              {"input_1": "BF"})


def test_batch_norm_native_reduction_matches_through_residual_stack():
    """The executable uses BatchNorm's native reduction, including its gradients through deep cancellation."""
    class ResidualNorms(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.input = nn.Conv2d(3, width, 3, padding=1, bias=False)
            self.convs = nn.ModuleList(nn.Conv2d(width, width, 3, padding=1, bias=False) for _ in range(3))
            self.norms = nn.ModuleList(nn.BatchNorm2d(width) for _ in range(3))

        def forward(self, x):
            x = self.input(x)
            for conv, norm in zip(self.convs, self.norms):
                x = x + torch.relu(norm(conv(x)))
            return x

    trace(ResidualNorms, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)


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
        return (row.repeat(1, width, 1),)

    def loss(output):
        return (output * torch.eye(output.shape[1], output.shape[2])[None]).sum()

    traced = trace(RepeatedPositions, example, (4, 8), {"x": "BTF"}, probe_loss=loss, objective=CROSS_ENTROPY)
    op = next(op for op in traced.graph.ops if op.kind == "linear")
    assert op.attrs["probed_effective_positions"].joint[0] == pytest.approx((1.0, 1.0, 1.0))
    assert op.attrs["probed_effective_positions"].joint[1] == pytest.approx((4.0, 8.0, 16.0))
    assert op.attrs["positions"] == Mono()
    assert "action_positions" not in op.attrs
    assert "backward_action_positions" not in op.attrs
    assert op.attrs["probed_effective_positions"].joint[0][0] != example(RepeatedPositions(4))[0].shape[1]
    before = parameterize(derive_for(traced.graph, ADAM), ADAM)["proj.weight"]
    op.attrs["probed_effective_positions"] = ((1000.0, 0.01), (7.0, 19.0))
    after = parameterize(derive_for(traced.graph, ADAM), ADAM)["proj.weight"]
    assert before == after
    assert any("Finite-size joint-gradient covariance P_eff diagnostics" in stated.statement for stated in derive_for(traced.graph, ADAM).stated)

    assert before.lr == Mono.of(width=-1)


# rank "auto" (`calculus.read_rank`) of a traced parameter whose uses grow along batch and seq and its fans along
# width: min(B T, n) on every ray, the fixed use count along width alone, the fans along batch or seq alone
TRACED_RANK = ExactRank(mono_min((Mono.of(batch=1, seq=1), Mono.of(width=1))))


# batch x seq = 2 x 3 uses at the base, at a base width above (8) or below (4) them: the same limit
@pytest.mark.parametrize("widths", [(8, 16), (4, 8)])
def test_frontend_sets_hard_parameter_uses_from_batch_and_positions(widths):
    class Projection(nn.Module):
        def __init__(self, width, batch, seq):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)
            self.batch = batch
            self.seq = seq

        def forward(self, x):
            return self.proj(x)

    traced = trace(Projection, lambda m: (torch.ones(m.batch, m.seq, m.proj.in_features),), widths=None,
                   axes={"width": widths, "batch": (2, 4), "seq": (3, 12)}, layouts={"x": "BTF"},
                   objective=CROSS_ENTROPY)
    op = next(op for op in traced.graph.ops if op.kind == "linear")
    assert op.attrs["uses"] == Mono.of(batch=1, seq=1)
    assert op.attrs["positions"] == Mono()
    geometry = param_geometry(traced.graph)["proj.weight"]
    assert geometry.base_uses == 2 * 3 and Orthogonal(rank="auto").resolved(geometry).rank == TRACED_RANK


def test_partial_feature_parameters_count_each_broadcast_feature_axis():
    class Model(nn.Module):
        def __init__(self, width, head_a, head_b):
            super().__init__()
            self.norm = nn.LayerNorm(width)
            self.gain = nn.Parameter(torch.ones(width))
            self.bias = nn.Parameter(torch.zeros(width))
            self.head_a = head_a
            self.head_b = head_b

        def forward(self, x):
            return self.norm(x) * self.gain + self.bias

    example = lambda m: (torch.randn(2, 3, m.head_a, m.head_b, m.norm.normalized_shape[0]),)  # noqa: E731
    traced = trace(Model, example, widths=None,
                   axes={"width": (4, 8), "head_a": (2, 4), "head_b": (3, 9)},
                   layouts={"x": "BTFFF"}, objective=CROSS_ENTROPY)
    expected = Mono.of(head_a=1, head_b=1)
    for name in ("norm.weight", "norm.bias", "gain", "bias"):
        op = next(op for op in traced.graph.ops if op.param is traced.graph.params[name])
        assert op.attrs["uses"] == expected
        assert param_geometry(traced.graph)[name].uses == expected


class _GroupedConv(nn.Module):
    def __init__(self, width, batch, seq):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 3, padding=1, groups=2)
        self.batch, self.seq = batch, seq

    def forward(self, x):
        return self.conv(x)


class _GroupNorm(nn.Module):
    def __init__(self, width, batch, seq):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(width))
        self.batch, self.seq = batch, seq

    def forward(self, x):
        return F.group_norm(x, 2, None, self.bias)


class _Attention(nn.Module):
    def __init__(self, width, batch, seq):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, 2, batch_first=True)
        self.batch, self.seq = batch, seq

    def forward(self, x):
        return self.attn(x, x, x, need_weights=False)[0]


@pytest.mark.parametrize("model, layout, bias", [(_GroupedConv, "BFT", "conv.bias"), (_GroupNorm, "BFT", "bias"),
                                                 (_Attention, "BTF", "attn.in_proj_bias")])
def test_a_bias_counts_its_own_uses_after_any_op(model, layout, bias):
    """A bias after a grouped convolution's reshape, a gainless group norm or inside attention's input projection is
    used once per batch x position entry, as its weight would be (it read the op before it, which carries none)."""
    def example(m):
        width = (m.conv.in_channels if hasattr(m, "conv") else m.bias.shape[0] if hasattr(m, "bias")
                 else m.attn.embed_dim)
        return (torch.randn(m.batch, width, m.seq) if layout == "BFT" else torch.randn(m.batch, m.seq, width),)

    traced = trace(model, example, widths=None, axes={"width": (4, 8), "batch": (2, 4), "seq": (3, 12)},
                   layouts={"x": layout})
    ops = [op for op in traced.graph.ops if op.param is traced.graph.params[bias]]
    assert ops and all(op.attrs["uses"] == Mono.of(batch=1, seq=1) for op in ops)


@pytest.mark.parametrize("gain", [False, True])
def test_a_functional_norm_bias_counts_its_own_uses_with_or_without_a_gain(gain):
    """The bias's uses are its own entry count (batch x seq), not copied from the norm before it, which has none
    without a gain."""
    class Model(nn.Module):
        def __init__(self, width, batch, seq):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width)) if gain else None
            self.bias = nn.Parameter(torch.zeros(width))
            self.batch, self.seq = batch, seq

        def forward(self, x):
            return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias)

    traced = trace(Model, lambda m: (torch.randn(m.batch, m.seq, m.bias.shape[0]),), widths=None,
                   axes={"width": (4, 8), "batch": (2, 4), "seq": (3, 12)}, layouts={"x": "BTF"})
    bias = next(op for op in traced.graph.ops if op.param is traced.graph.params["bias"])
    assert bias.attrs["uses"] == Mono.of(batch=1, seq=1) == param_geometry(traced.graph)["bias"].uses


# 2 x 3 uses at the base, at a base width below (4) or above (8) them: the same limit (`TRACED_RANK`)
@pytest.mark.parametrize("widths", [(4, 8), (8, 16)])
@pytest.mark.parametrize("batched", [False, True])
def test_grouped_linear_hard_uses_follow_batch_and_positions(batched, widths):
    class Projection(nn.Module):
        def __init__(self, width, groups, batch, seq):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(groups, width, width))
            self.batch = batch
            self.seq = seq

        def forward(self, x):
            return grouped_linear(x, self.weight, batched=batched)

    def example(model):
        features = (model.weight.shape[0], model.weight.shape[-1]) if batched else (model.weight.shape[-1],)
        return (torch.randn(model.batch, model.seq, *features),)

    layout = "BTFF" if batched else "BTF"
    traced = trace(Projection, example, widths=None,
                   axes={"width": widths, "groups": (2, 6), "batch": (2, 4), "seq": (3, 12)},
                   layouts={"x": layout}, objective=CROSS_ENTROPY)
    op = next(op for op in traced.graph.ops if op.kind == "grouped")
    expected = Mono.of(batch=1, seq=1)
    assert op.attrs["uses"] == expected
    geometry = param_geometry(traced.graph)["weight"]
    assert geometry.uses == expected
    assert geometry.base_uses == 2 * 3 and Orthogonal(rank="auto").resolved(geometry).rank == TRACED_RANK


def test_traced_elementwise_parameter_owners_record_hard_uses():
    class Owners(nn.Module):
        def __init__(self, width, batch, seq):
            super().__init__()
            self.proj = nn.Linear(width, width)
            self.norm = nn.LayerNorm(width)
            self.gain = nn.Parameter(torch.ones(width))
            self.shift = nn.Parameter(torch.zeros(width))
            self.blend = nn.Parameter(torch.tensor(0.5))
            self.batch = batch
            self.seq = seq

        def forward(self, x):
            y = self.norm(self.proj(x))
            y = y * self.gain + self.shift
            return torch.lerp(y, x, self.blend)

    traced = trace(Owners, lambda m: (torch.randn(m.batch, m.seq, m.gain.numel()),), widths=None,
                   axes={"width": (4, 8), "batch": (2, 4), "seq": (3, 12)}, layouts={"x": "BTF"},
                   objective=CROSS_ENTROPY)
    expected = {
        "proj.weight": "linear",
        "proj.bias": "bias",
        "norm.weight": "norm",
        "norm.bias": "bias",
        "gain": "gain",
        "shift": "bias",
        "blend": "lerp",
    }
    uses = Mono.of(batch=1, seq=1)
    for name, kind in expected.items():
        op = next(op for op in traced.graph.ops if op.param is not None and op.param.name == name)
        assert op.kind == kind
        parameter_uses = uses + (Mono.of(width=1) if name == "blend" else Mono())
        assert op.attrs.get("uses") == parameter_uses, (name, op.attrs)
        assert param_geometry(traced.graph)[name].uses == parameter_uses


def test_probe_handles_a_biased_linear_executed_output():
    class Biased(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width)

        def forward(self, x):
            return self.proj(x)

    traced = trace(Biased, lambda m: (torch.ones(2, 3, m.proj.in_features),), (4, 8), {"x": "BTF"},
                   probe_loss=lambda y: y.sum(), objective=CROSS_ENTROPY)
    op = next(op for op in traced.graph.ops if op.kind == "linear")
    assert op.attrs["probed_effective_positions"].joint[0] == pytest.approx((1.0, 1.0, 1.0))


def test_probe_accepts_finite_non_power_law_diagnostics():
    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def forward(self, x):
            return self.proj(x)

    torch.manual_seed(7)
    traced = trace(Projection, lambda m: (torch.randn(2, 5, m.proj.in_features),), (8, 16), {"x": "BTF"},
                   probe_loss=lambda y: y.square().sum(), objective=CROSS_ENTROPY)
    measured = next(op for op in traced.graph.ops if op.kind == "linear").attrs["probed_effective_positions"]
    assert all(math.isfinite(value) for action in measured.joint for value in action)


@pytest.mark.parametrize("sign", [-1, 1])
def test_probe_sums_shared_parameter_uses_before_measuring(sign):
    class Shared(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def forward(self, x):
            return self.proj(x) + sign * self.proj(x)

    traced = trace(Shared, lambda m: (torch.ones(2, 3, m.proj.in_features),), (4, 8), {"x": "BTF"},
                   probe_loss=lambda y: y.sum(), objective=CROSS_ENTROPY)
    report = next(op for op in traced.graph.ops if op.kind == "linear").attrs["probed_effective_positions"]
    for first, second in zip(report.uses[0], report.uses[1]):
        assert first == pytest.approx(second)
    if sign < 0:
        assert all(math.isinf(value) for action in report.joint for value in action)
        assert all(value < 0 for value in report.cross_use_gradient_energy)
        assert report.gradient_coherence == pytest.approx((0.0, 0.0, 0.0))
    else:
        assert all(math.isfinite(value) for action in report.joint for value in action)
        assert all(value > 0 for value in report.cross_use_gradient_energy)
        assert report.gradient_coherence == pytest.approx((12.0, 12.0, 12.0))
    assert report.diagonal_gradient_energy == pytest.approx((192.0, 768.0, 3072.0))


@pytest.mark.parametrize("case, expected", [("orthogonal", 1.0), ("coherent", 2.0), ("cancelling", 0.0)])
def test_probe_reports_hand_computed_shared_gradient_coherence(case, expected):
    class Shared(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def forward(self, first, second):
            sign = -1 if case == "cancelling" else 1
            return self.proj(first) + sign * self.proj(second)

    def example(model):
        first = torch.zeros(1, 1, model.proj.in_features)
        first[..., 0] = 1
        second = first.clone()
        if case == "orthogonal":
            second.zero_()
            second[..., 1] = 1
        return first, second

    traced = trace(Shared, example, (4, 8), {"first": "BTF", "second": "BTF"},
                   probe_loss=lambda output: output.sum(), objective=CROSS_ENTROPY)
    report = next(op for op in traced.graph.ops if op.kind == "linear").attrs["probed_effective_positions"]
    assert report.gradient_coherence == pytest.approx((expected, expected, expected))
    expected_energy = tuple(expected * value for value in report.diagonal_gradient_energy)
    assert report.joint_gradient_energy == pytest.approx(expected_energy)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("options, expected", [({}, 5 / 3), ({"padding_idx": 0}, 1.0),
                                                 ({"scale_grad_by_freq": True}, 4 / 3)])
def test_probe_lookup_options_match_autograd(dtype, options, expected):
    class Lookup(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embedding = nn.Embedding(4, width, **options)

        def forward(self, ids):
            return self.embedding(ids)

    ids = torch.tensor([[0, 1, 0]], dtype=dtype)
    traced = trace(Lookup, lambda _model: (ids,), (4, 8), {"ids": "BT"},
                   probe_loss=lambda output: output.sum(), objective=CROSS_ENTROPY)
    report = next(op for op in traced.graph.ops if op.kind == "linear").attrs["probed_effective_positions"]
    assert report.gradient_coherence == pytest.approx((expected, expected, expected))


def test_probe_combines_tied_embedding_and_linear_head():
    class Tied(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embedding = nn.Embedding(7, width)

        def forward(self, tokens):
            hidden = self.embedding(tokens)
            return F.linear(hidden, self.embedding.weight)

    traced = trace(Tied, lambda _m: (torch.tensor([[0, 1, 0], [2, 1, 3]]),), (4, 8), {"tokens": "BT"},
                   probe_loss=lambda logits: logits.square().sum())
    uses = [op for op in traced.graph.ops if op.kind == "linear"]
    report = uses[0].attrs["probed_effective_positions"]
    assert uses[1].attrs["probed_effective_positions"] == report
    assert all(math.isfinite(value) for action in report.joint for value in action)
    assert report.cross_use_gradient_energy[0] != pytest.approx(0.0)


def test_probe_preserves_exact_tied_lookup_read_cancellation():
    vocab = 7

    class Tied(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embedding = nn.Embedding(vocab, width)
            nn.init.ones_(self.embedding.weight)

        def forward(self, tokens):
            hidden = self.embedding(tokens)
            return hidden, F.linear(hidden, self.embedding.weight)

    tokens = torch.arange(vocab)[None]
    traced = trace(Tied, lambda _m: (tokens,), (4, 8), {"tokens": "BT"},
                   probe_loss=lambda output: output[1].sum() - 2 * vocab * output[0].sum(), objective=CROSS_ENTROPY)
    report = next(op for op in traced.graph.ops if op.kind == "linear").attrs["probed_effective_positions"]
    measured_uses = [value for use in report.uses for state in use for value in state]
    assert measured_uses == pytest.approx([vocab, 1.0, vocab, 1.0, vocab, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert all(math.isinf(value) for action in report.joint for value in action)
    assert report.joint_gradient_energy == pytest.approx((0.0, 0.0, 0.0))
    measured_energies = [value for state in report.use_gradient_energies for value in state]
    assert measured_energies == pytest.approx(
        [vocab ** 3 * 4, vocab ** 3 * 4, vocab ** 3 * 8, vocab ** 3 * 8, vocab ** 3 * 16, vocab ** 3 * 16]
    )
    assert report.cross_use_gradient_energy == pytest.approx(
        (-2 * vocab ** 3 * 4, -2 * vocab ** 3 * 8, -2 * vocab ** 3 * 16)
    )


def test_probe_combines_a_reused_block_parameter():
    class SharedBlock(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.block = nn.Linear(width, width, bias=False)
            with torch.no_grad():
                values = torch.arange(1, width**2 + 1, dtype=self.block.weight.dtype).reshape(width, width)
                self.block.weight.copy_(values / width**2)

        def forward(self, x):
            return self.block(self.block(x))

    def example(model):
        width = model.block.in_features
        return (torch.arange(1, 2 * 2 * width + 1, dtype=torch.float32).reshape(2, 2, width) / width,)

    expected = []
    for width in (2, 3, 4):     # the traced pair and its third build (`frontend._third_value`)
        model = SharedBlock(width)
        x = example(model)[0]
        first = model.block(x)
        first.retain_grad()
        output = model.block(first)
        output.square().sum().backward()
        uses = ((x, first.grad), (first.detach(), 2 * output.detach()))
        contributions = tuple(signal.reshape(-1, width).T @ value.reshape(-1, width) for value, signal in uses)
        joint = contributions[0] + contributions[1]
        torch.testing.assert_close(joint, model.block.weight.grad, rtol=0, atol=0)

        coherences = []
        per_use = []
        for values, signals in uses:
            flat_values = values.detach().double().reshape(-1, width)
            flat_signals = signals.detach().double().reshape(-1, width)
            forward = (flat_values @ joint.double().T / width).square()
            forward /= flat_values.square().mean(1)[:, None] * joint.double().square().mean(1)[None, :]
            backward = (flat_signals @ joint.double() / width).square()
            backward /= flat_signals.square().mean(1)[:, None] * joint.double().T.square().mean(1)[None, :]
            coherences.append((forward, backward))

            own = flat_signals.T @ flat_values
            own_forward = (flat_values @ own.T / width).square()
            own_forward /= flat_values.square().mean(1)[:, None] * own.square().mean(1)[None, :]
            own_backward = (flat_signals @ own / width).square()
            own_backward /= flat_signals.square().mean(1)[:, None] * own.T.square().mean(1)[None, :]
            per_use.append((1 / own_forward.mean().item(), 1 / own_backward.mean().item()))

        expected.append({
            "joint": (
                1 / torch.cat([value[0].reshape(-1) for value in coherences]).mean().item(),
                1 / torch.cat([value[1].reshape(-1) for value in coherences]).mean().item(),
            ),
            "uses": tuple(per_use),
            "joint_gradient_energy": joint.double().square().sum().item(),
            "use_gradient_energies": tuple(value.double().square().sum().item() for value in contributions),
            "cross_use_gradient_energy": (
                joint.double().square().sum() - sum(value.double().square().sum() for value in contributions)
            ).item(),
        })

    traced = trace(SharedBlock, example, (2, 3), {"x": "BTF"},
                   probe_loss=lambda y: y.square().sum(), objective=CROSS_ENTROPY)
    report = next(op for op in traced.graph.ops if op.kind == "linear").attrs["probed_effective_positions"]
    assert report.joint[0] == pytest.approx(tuple(value["joint"][0] for value in expected))
    assert report.joint[1] == pytest.approx(tuple(value["joint"][1] for value in expected))
    for use_index in range(2):
        for orientation in range(2):
            assert tuple(state[orientation] for state in report.uses[use_index]) == pytest.approx(
                tuple(value["uses"][use_index][orientation] for value in expected)
            )
    assert report.joint_gradient_energy == pytest.approx(
        tuple(value["joint_gradient_energy"] for value in expected)
    )
    for use_index in range(2):
        assert tuple(state[use_index] for state in report.use_gradient_energies) == pytest.approx(
            tuple(value["use_gradient_energies"][use_index] for value in expected)
        )
    assert report.cross_use_gradient_energy == pytest.approx(
        tuple(value["cross_use_gradient_energy"] for value in expected)
    )


def test_probe_checks_joint_gradient_against_autograd(monkeypatch):
    import tensor_engine.probes as probes

    original = probes.linear_effective_positions

    def corrupt(states):
        first, second = states[0]
        values, signals = first
        return original([[(values, 2 * signals), second]])

    monkeypatch.setattr(probes, "linear_effective_positions", corrupt)

    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def forward(self, x):
            return self.proj(x) + self.proj(x)

    with pytest.raises(FrontendError, match=r"proj\.weight.*joint use gradient differs from autograd"):
        trace(Projection, lambda m: (torch.ones(2, 3, m.proj.in_features),), (4, 8), {"x": "BTF"},
              probe_loss=lambda y: 1e-7 * y.sum(), objective=CROSS_ENTROPY)


def test_probe_rejects_nonfinite_derived_diagnostic(monkeypatch):
    import tensor_engine.probes as probes

    original = probes.linear_effective_positions

    def corrupt(states):
        return replace(original(states), cross_use=torch.tensor(torch.inf))

    monkeypatch.setattr(probes, "linear_effective_positions", corrupt)

    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def forward(self, x):
            return self.proj(x)

    with pytest.raises(FrontendError, match=r"proj\.weight.*derived gradient diagnostic is non-finite"):
        trace(Projection, lambda m: (torch.ones(2, 3, m.proj.in_features),), (4, 8), {"x": "BTF"},
              probe_loss=lambda y: y.sum(), objective=CROSS_ENTROPY)


def test_probe_rejects_large_finite_values_that_overflow_a_reduction():
    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False, dtype=torch.float64)
            nn.init.zeros_(self.proj.weight)

        def forward(self, x):
            return self.proj(x)

    with pytest.raises(FrontendError, match=r"proj\.weight.*diagonal gradient energy is non-finite"):
        trace(Projection, lambda m: (torch.full((1, 1, m.proj.in_features), 1e308, dtype=torch.float64),),
              (1, 2), {"x": "BTF"}, probe_loss=lambda y: y.sum(), objective=CROSS_ENTROPY)


def test_probe_rejects_a_nondense_layout_with_the_missing_rule():
    class Convolution(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(width, width, 3)

        def forward(self, x):
            return self.conv(x)

    with pytest.raises(FrontendError, match=r"conv.*weight.*missing joint-gradient rule.*non-dense"):
        trace(Convolution, lambda m: (torch.ones(2, m.conv.in_channels, 5, 5),), (4, 8), {"x": "BCSS"},
              probe_loss=lambda y: y.sum(), objective=CROSS_ENTROPY)


def test_backward_action_positions_changes_the_transposed_derivation():
    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.first = nn.Linear(width, width, bias=False)
            self.second = nn.Linear(width, width, bias=False)
            nn.init.zeros_(self.second.weight)

        def forward(self, x):
            return self.second(self.first(x))

    traced = trace(Projection, lambda m: (torch.ones(1, m.first.in_features, m.first.in_features),),
                   (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)
    op = next(op for op in traced.graph.ops if op.kind == "linear" and op.param.name == "second.weight")
    baseline = derive_for(traced.graph, ADAM)
    op.attrs["backward_action_positions"] = Mono.of(width=1)
    changed = derive_for(traced.graph, ADAM)
    assert baseline.grad["first.weight"] == Mono()
    assert changed.grad["first.weight"] == Mono.of(width="-1/2")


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

    traced = trace(NormLast, lambda m: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    assert norm.attrs["norm_kind"] == "layer"
    assert norm.attrs["eps"] == 2e-5
    assert not derive(traced.graph).unresolved


# the packed q, k, v projection's three uses of 2 x 3 at the base and the output projection's one, at a base width
# below (8) or above (32) the packed count: the same limit (`TRACED_RANK`)
@pytest.mark.parametrize("widths", [(8, 16), (32, 64)])
@pytest.mark.parametrize("batch_first", [False, True])
def test_multihead_attention_need_weights_false(batch_first, widths):
    class Attention(nn.Module):
        """``fused``: the same attention as one fused Linear (with bias), the output projection and SDPA."""

        def __init__(self, width, batch, seq, fused=False):
            super().__init__()
            self.fused = fused
            if fused:
                self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
            else:
                self.attn = nn.MultiheadAttention(width, 2, batch_first=batch_first)
            self.read = nn.Linear(width, 3)
            self.batch = batch
            self.seq = seq

        def forward(self, x):
            if not self.fused:
                return self.read(self.attn(x, x, x, need_weights=False)[0])
            h = x if batch_first else x.transpose(0, 1)
            b, t, c = h.shape
            q, k, v = (z.view(b, t, 2, -1).transpose(1, 2) for z in self.qkv(h).chunk(3, -1))
            a = self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, c))
            return self.read(a if batch_first else a.transpose(0, 1))

    def example(model):
        width = model.read.in_features
        return (torch.randn((model.batch, model.seq, width) if batch_first else (model.seq, model.batch, width)),)

    def traced_as(fused):
        return trace(partial(Attention, fused=fused), example, widths=None,
                     axes={"width": widths, "batch": (2, 4), "seq": (3, 12)},
                     layouts={"x": "BTF" if batch_first else "TBF"}, objective=CROSS_ENTROPY)

    def issues(graph, names):
        return sorted((type(i).__name__, tuple(names.get(p, p) for p in getattr(i, "params", ())))
                      for i in derive(graph).issues)

    traced = traced_as(False)
    # x's features grow: q, k and v of it meet across the keys through a Gram the data law sets (an upper bound); the
    # packed projection is split by its slices, whose value slice its one rule starves: as the fused writing reports
    names = {"attn.in_proj_weight": "qkv.weight", "attn.in_proj_bias": "qkv.bias"}
    found = issues(traced.graph, names)
    assert found == issues(traced_as(True).graph, {}) and len(found) == 3
    assert "attn_attended: attend reads attn_probs and attn_v_heads" in [
        str(issue).split(" across ")[0] for issue in derive(traced.graph).issues]
    attention_ops = [op for op in traced.graph.ops if op.kind in ("contract", "softmax", "attend")]
    assert [op.kind for op in attention_ops] == ["contract", "softmax", "attend"]
    assert all("position_count" not in op.attrs for op in attention_ops)
    for name, uses in (("attn.in_proj_weight", 3 * 2 * 3), ("attn.out_proj.weight", 2 * 3)):
        op = next(op for op in traced.graph.ops if op.param is not None and op.param.name == name)
        assert op.attrs["uses"] == Mono.of(batch=1, seq=1)
        assert op.attrs["positions"] == Mono()
        geometry = param_geometry(traced.graph)[name]
        assert geometry.base_uses == uses and Orthogonal(rank="auto").resolved(geometry).rank == TRACED_RANK


@pytest.mark.parametrize("batch_first", [False, True])
def test_multihead_cross_attention_returns_per_head_weights(batch_first):
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, batch_first=batch_first)

        def forward(self, query, source):
            return self.attn(query, source, source, need_weights=True, average_attn_weights=False)

    def example(model, query_length=3, source_length=5):
        width = model.attn.embed_dim
        if batch_first:
            return torch.randn(2, query_length, width), torch.randn(2, source_length, width)
        return torch.randn(query_length, 2, width), torch.randn(source_length, 2, width)

    layouts = {"query": "BTF", "source": "BTF"} if batch_first else {"query": "TBF", "source": "TBF"}
    traced = trace(Attention, example, (8, 16), layouts, objective=CROSS_ENTROPY)
    for width in (8, 16):
        model = Attention(width)
        for query_length, source_length in ((3, 5), (4, 7)):
            inputs = example(model, query_length, source_length)
            gm = _symbolic_trace(model, inputs)
            recorder = _Recorder(gm)
            recorder.run(*inputs)
            _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": width}))

            check_model = copy.deepcopy(model).double()
            engine, _ = _build_check_graph(traced, check_model, traced.ratios({"width": width}), gm)
            expected_inputs = tuple(value.double().requires_grad_() for value in inputs)
            actual_inputs = tuple(value.detach().clone().requires_grad_() for value in expected_inputs)
            expected = check_model(*expected_inputs)
            losses, values = engine(None, inputs=dict(zip(("query", "source"), actual_inputs)),
                                    record=True, retain_grad=True)
            actual = tuple(losses[traced.graph.loss_inputs.index(tensor)] if tensor in traced.graph.loss_inputs
                           else values[tensor.name][-1] for tensor in traced.graph.return_inputs)
            assert expected[1].shape == actual[1].shape == (2, 2, query_length, source_length)
            for expected_value, actual_value in zip(expected, actual):
                torch.testing.assert_close(actual_value, expected_value)
            for output_index in range(2):
                projections = tuple(torch.randn_like(value) if index == output_index else torch.zeros_like(value)
                                    for index, value in enumerate(expected))
                expected_gradients = torch.autograd.grad(
                    sum((value * projection).sum() for value, projection in zip(expected, projections)),
                    expected_inputs, retain_graph=True)
                actual_gradients = torch.autograd.grad(
                    sum((value * projection).sum() for value, projection in zip(actual, projections)),
                    actual_inputs, retain_graph=True)
                for expected_gradient, actual_gradient in zip(expected_gradients, actual_gradients):
                    torch.testing.assert_close(actual_gradient, expected_gradient,
                                               msg=lambda message: f"returned tensor {output_index}: {message}")


def test_multihead_attention_rejects_averaged_returned_weights_precisely():
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, batch_first=True)

        def forward(self, x):
            return self.attn(x, x, x, need_weights=True)

    with pytest.raises(FrontendError, match="averaged.*weights require a feature-reduction output rule"):
        trace(Attention, lambda model: (torch.randn(2, 3, model.attn.embed_dim),),
              (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("option, appended", [("bias", 1), ("zero", 1), ("both", 2)])
@pytest.mark.parametrize("batch_first", [True, False])
def test_multihead_attention_appended_key_value_positions_execute(option, appended, batch_first):
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(
                width, 2, batch_first=batch_first, add_bias_kv=option in ("bias", "both"),
                add_zero_attn=option in ("zero", "both"))

        def forward(self, q, source):
            return self.attn(q, source, source, need_weights=True, average_attn_weights=False)

    def example(model, query_len=3, source_len=5):
        shape = lambda length: ((2, length, model.attn.embed_dim) if batch_first else
                                (length, 2, model.attn.embed_dim))
        return torch.randn(shape(query_len)), torch.randn(shape(source_len))

    layout = "BTF" if batch_first else "TBF"
    traced = trace(Attention, example, (8, 16), {"q": layout, "source": layout}, objective=CROSS_ENTROPY)
    for width in (8, 16):
        model = Attention(width)
        inputs = example(model, 4, 6)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": width}))
    attention_ops = [op for op in traced.graph.ops if op.kind in ("contract", "softmax", "attend")]
    extents = {("q", 1 if batch_first else 0): (3, Mono()), ("source", 1 if batch_first else 0): (5, Mono())}
    keys = 5 + appended
    with pytest.raises(ValueError, match="concrete extent for input 'source' axis"):
        _context(3).position_count(attention_ops[0].attrs["position_count"])
    assert [(op.kind, _context(3, extents).position_count(op.attrs["position_count"]))
            for op in attention_ops] == [("contract", keys), ("softmax", keys), ("attend", keys)]
    import numpy as np

    from tensor_engine.primitives.keymask import Visibility
    from tensor_engine.step_constants import Stat, StepContext
    from tensor_engine.use_kernels import Uses

    softmax_op = next(op for op in attention_ops if op.kind == "softmax")
    contract_op = next(op for op in attention_ops if op.kind == "contract")
    attend_op = next(op for op in attention_ops if op.kind == "attend")
    # the ops' source-axis handling, on operands of equal per-position variance (the full pipeline with appended zero keys:
    # `test_multihead_attention_appended_zero_keys_have_first_step_constants`)
    sc = StepContext(_context(3, extents, notes={softmax_op.output: (0.0, Visibility("none"))}), 2, 3, tracked=frozenset())
    queries, source = Stat(1.0, positions=3), Stat(1.0, positions=keys)
    rows = of(softmax_op).first_step(softmax_op, [queries], None, sc).backward(
        Stat(1.0, positions=3, key_uses=np.eye(keys)))[0].score_rows
    assert rows.visible.shape == (3, keys)
    _, key_grad = of(contract_op).first_step(contract_op, [queries, source], None, sc).backward(
        Stat(1.0, score_rows=rows))
    source_cov = rows.source(np.eye(3))                     # on the source axis, not the queries
    np.testing.assert_allclose(key_grad.uses.within, source_cov / np.diag(source_cov).mean(), rtol=1e-12, atol=0.0)
    kernel = Uses(np.eye(3), 0.0)
    _, value_grad = of(attend_op).first_step(attend_op, [Stat(1 / keys, positions=3), source], None, sc).backward(
        Stat(1.0, positions=3, loss_kernel=kernel))
    assert value_grad.positions == keys and value_grad.uses.within.shape == (keys, keys)
    with pytest.raises(DerivationError, match=rf"key-side operand has 3 positions but the op counts {keys} keys"):
        of(attend_op).first_step(attend_op, [Stat(1 / keys, positions=3), Stat(1.0, positions=3)], None, sc)
    if option in ("bias", "both"):
        token_biases = [op for op in traced.graph.ops
                        if op.kind == "bias" and op.param.name in ("attn.bias_k", "attn.bias_v")]
        assert [op.param.name for op in token_biases] == ["attn.bias_k", "attn.bias_v"]
        assert all(op.param.out_dims == op.output.dims for op in token_biases)


@pytest.mark.parametrize("option", ["bias", "zero"])
def test_multihead_attention_rejects_mask_with_appended_positions(option):
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, batch_first=True, add_bias_kv=option == "bias",
                                              add_zero_attn=option == "zero")
            self.register_buffer("mask", torch.zeros(3, 3, dtype=torch.bool))   # all visible: the classifier accepts it

        def forward(self, x):
            return self.attn(x, x, x, need_weights=False, attn_mask=self.mask)[0]

    with pytest.raises(FrontendError, match=re.escape("nn.MultiheadAttention attn_mask or is_causal with appended "
                                                      "key/value positions requires rectangular mask semantics")):
        trace(Attention, lambda model: (torch.randn(2, 3, model.attn.embed_dim),), (8, 16), {"x": "BTF"})


def test_multihead_attention_returned_weights_preserve_appended_key_axis_when_sliced():
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, batch_first=True, add_bias_kv=True, add_zero_attn=True)

        def forward(self, x):
            _, weights = self.attn(x, x, x, need_weights=True, average_attn_weights=False)
            return weights.flatten(2, 3)

    traced = trace(Attention, lambda model: (torch.randn(2, 3, model.attn.embed_dim),),
                   (8, 16), {"x": "BTF"})
    model = Attention(8)
    inputs = (torch.randn(2, 5, 8),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 8}))


@pytest.mark.parametrize("batch_first", [True, False])
def test_multihead_attention_separate_projections_execute_with_packed_bias(batch_first):
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(
                width, 2, kdim=width // 2, vdim=width // 4, batch_first=batch_first)
            with torch.no_grad():
                self.attn.in_proj_bias.copy_(torch.linspace(-0.7, 0.9, 3 * width))

        def forward(self, query, key, value):
            return self.attn(query, key, value, need_weights=False)[0]

    def example(model, query_length=3, source_length=5):
        shapes = ((2, query_length), (2, source_length), (2, source_length))
        if not batch_first:
            shapes = tuple(reversed(shape) for shape in shapes)
        return (torch.randn(*shapes[0], model.attn.embed_dim),
                torch.randn(*shapes[1], model.attn.kdim),
                torch.randn(*shapes[2], model.attn.vdim))

    layout = "BTF" if batch_first else "TBF"
    traced = trace(Attention, example, (8, 16), {name: layout for name in ("query", "key", "value")},
                   objective=CROSS_ENTROPY)
    projection_inputs = {
        op.param.name: op.param.in_dims[0]
        for op in traced.graph.ops if op.param is not None and op.param.name.endswith("_proj_weight")
    }
    assert projection_inputs["attn.q_proj_weight"] != projection_inputs["attn.k_proj_weight"]
    assert projection_inputs["attn.k_proj_weight"] != projection_inputs["attn.v_proj_weight"]
    slices = [op.attrs["param_slice"] for op in traced.graph.ops
              if op.kind == "bias" and op.param.name == "attn.in_proj_bias"]
    assert slices == [(Fraction(0), Fraction(1, 3)),
                      (Fraction(1, 3), Fraction(2, 3)),
                      (Fraction(2, 3), Fraction(1))]

    for width in (8, 16):
        model = Attention(width)
        inputs = example(model, query_length=4, source_length=7)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": width}))


def test_multihead_attention_rejects_key_padding_mask_precisely():
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, batch_first=True)
            self.register_buffer("mask", torch.tensor([[False] * 5, [False] * 3 + [True] * 2]))

        def forward(self, x):
            return self.attn(x, x, x, key_padding_mask=self.mask, need_weights=False)[0]

    with pytest.raises(FrontendError) as error:
        trace(Attention, lambda m: (torch.randn(2, 5, m.attn.embed_dim),), (8, 16), {"x": "BTF"})
    assert str(error.value) == ("attn: nn.MultiheadAttention key_padding_mask sets each sequence's own visible keys; "
                                "their scaling law is not represented")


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
    exported = trace(AssertLength, example, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    torch.manual_seed(3)
    symbolic = trace(lambda width: AssertLength(width, False), example, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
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
    from tensor_engine.frontend import _symbolic_trace, repeated_blocks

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

        def forward(self, x):
            return self.layers(x)

    def concrete(model):
        return _symbolic_trace(model, (torch.randn(2, 4),))

    assert repeated_blocks(Stack(1), Stack(2), concrete) == {"layers": frozenset()}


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


def rules_for(build, example, layouts, free=None, check=True, objective=None):
    t = trace(build, example, (32, 64), layouts, free, check=check, objective=objective)
    d = derive_for(t.graph, ADAM)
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
        outputs[0] = outputs[0] + corruption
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
    traced = trace(MultipleOutputs, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert len(traced.graph.return_inputs) == 2
    assert len(traced.graph.loss_inputs) == 1
    rules = parameterize(derive(traced.graph), ADAM)
    single = trace(lambda width: MultipleOutputs(width, "single"), example, (16, 32), {"x": "BF"},
                   objective=CROSS_ENTROPY)
    single_rules = parameterize(derive(single.graph), ADAM)
    assert rules == single_rules
    assert rules["o.weight"].init_std == n(-1)
    assert rules["fc.weight"].eps == n(-1)
    reversed_trace = trace(lambda width: MultipleOutputs(width, "reversed"), example, (16, 32), {"x": "BF"},
                           objective=CROSS_ENTROPY)
    assert derive(reversed_trace.graph).issues == ["parameter o.weight does not reach the loss"]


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
        trace(SeparateOutputs, lambda m: (torch.randn(2, 3),), (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY)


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
    trace(State, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, check=False, objective=CROSS_ENTROPY)
    unchecked_state = torch.random.get_rng_state().clone()
    built.clear()
    torch.manual_seed(41)
    trace(State, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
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

    trace(FunctionalDropout, lambda m: (torch.randn(3, 8),), (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)


class _PatchPostNormDropout(nn.Module):
    """Patch tokens (a transposed view), h = RMSNorm(h + proj(h)) and h + dropout(h): torch's fused norm returns a
    contiguous tensor where the graph's keeps the transposed strides, so torch would draw the two masks in different
    memory orders."""

    def __init__(self, width, conv):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 2, stride=2, bias=False)
        self.conv = conv
        self.proj = nn.Conv1d(width, width, 1, bias=False) if conv else nn.Linear(width, width, bias=False)
        self.norm = nn.RMSNorm(width, elementwise_affine=False)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.stem(x).flatten(2).transpose(1, 2)
        h = self.norm(h + (self.proj(h.transpose(1, 2)).transpose(1, 2) if self.conv else self.proj(h)))
        return self.head(h + self.drop(h))


def test_graph_check_draws_dropout_masks_independently_of_the_input_strides():
    """The module's and the graph's dropout inputs hold equal values in different strides: the check replays the
    same mask on both, and the Linear and its kernel-1 Conv1d writing get equal coefficients."""
    coefficients = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
    tables = [{name: tuple(getattr(rule, field) for field in coefficients) for name, rule in parameterize(derive_for(
        trace(lambda width, conv=conv: _PatchPostNormDropout(width, conv), lambda m: (torch.randn(4, 3, 8, 8),),
              (8, 16), {"x": "BCHW"}).graph, ADAM), ADAM).items()} for conv in (False, True)]
    assert tables[0] == tables[1]


@pytest.mark.parametrize("drop", [
    lambda x: F.dropout(x, 0.5), lambda x: F.dropout(x, 0.5, inplace=True), lambda x: F.dropout1d(x, 0.5),
    lambda x: F.alpha_dropout(x, 0.5, True), lambda x: torch.dropout(input=x, p=0.5, train=True),
    lambda x: torch.alpha_dropout_(x, 0.5, True)])
def test_row_major_dropout_draws_a_strided_inputs_mask_as_its_contiguous_copys(drop):
    """The dropout family draws over the input's row-major copy, its input given by keyword or written in place."""
    from tensor_engine.frontend import _RowMajorDropout

    x = torch.randn(2, 6, 5).transpose(1, 2)
    torch.manual_seed(0)
    expected = drop(x.contiguous())
    torch.manual_seed(0)
    with _RowMajorDropout():
        found = drop(x)
    assert torch.equal(found, expected)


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
        trace(OneOutput, lambda m: (torch.randn(2, 3),), (1, 2), {"x": "BF"})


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
    # Whole-gradient scaling exceeds the roundoff budget at either shape.
    rows, width = (1024, 8192) if corruption == "small" else (256, 4096)
    with pytest.raises(FrontendError, match="parameter gradient differs"):
        trace(WideLinear, lambda m: (torch.randn(rows, 3) * input_scale,), (width, 2 * width), {"x": "BF"})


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
        trace(Linear, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)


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


@pytest.mark.parametrize("stored_shape", [(), (1,)])
def test_learned_scalar_skip_uses_gain_and_preserves_parameter_storage(stored_shape):
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)
            self.alpha = nn.Parameter(torch.full(stored_shape, 0.1))     # a zero start is refused (test_norm_zero_gain)

        def forward(self, x):
            return x + self.alpha * self.proj(x)

    example = lambda m: (torch.randn(2, 3, m.proj.in_features),)  # noqa: E731
    traced = trace(Block, example, (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)
    gain = next(op for op in traced.graph.ops if op.kind == "gain")
    assert gain.param is traced.graph.params["alpha"]
    assert any(op.kind == "add" and gain.output in op.inputs for op in traced.graph.ops)

    model = Block(4)
    engine, _ = _build_check_graph(traced, model)
    engine_alpha = engine.params[engine.key("alpha", 0)]
    assert tuple(engine_alpha.shape) == stored_shape
    output = engine(None, inputs={"x": torch.randn(2, 3, 4)})[0][0]
    gradient = torch.autograd.grad(output.sum(), engine_alpha)[0]
    assert tuple(gradient.shape) == stored_shape

    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    group = next(group for group in traced.param_groups(model, rules, {"width": 4}, 1e-3, 1e-8, base_betas=(0.9, 0.99),
                                                        reference=traced.bases, stock=True)
                 if group["name"] == "alpha")
    assert group["params"][0] is model.alpha
    assert tuple(group["params"][0].shape) == stored_shape


@pytest.mark.parametrize("stored_shape", [(), (1,)])
def test_scalar_lerp_executes_with_outputs_gradients_and_generated_group(stored_shape):
    from tensor_engine.codegen import generate

    class Blend(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.full(stored_shape, 0.25))

        def forward(self, a, b):
            return torch.lerp(a, b, self.weight)

    inputs = (torch.randn(2, 4), torch.randn(2, 4))
    traced = trace(Blend, lambda _m: inputs, (4, 8), {"a": "BF", "b": "BF"})
    model = Blend(4).double()
    engine, _ = _build_check_graph(traced, model)
    actual_inputs = tuple(value.double().requires_grad_() for value in inputs)
    expected_inputs = tuple(value.double().requires_grad_() for value in inputs)
    actual = engine(None, inputs=dict(zip(("a", "b"), actual_inputs)))[0][0]
    expected = model(*expected_inputs)
    engine_weight = engine.params[engine.key("weight", 0)]
    assert tuple(engine_weight.shape) == stored_shape
    torch.testing.assert_close(actual, expected)
    cotangent = torch.randn_like(expected)
    actual_gradients = torch.autograd.grad(actual, (*actual_inputs, engine_weight), cotangent)
    expected_gradients = torch.autograd.grad(expected, (*expected_inputs, model.weight), cotangent)
    assert tuple(actual_gradients[-1].shape) == stored_shape
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        assert actual_gradient.shape == expected_gradient.shape
        torch.testing.assert_close(actual_gradient, expected_gradient)

    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    runtime = generate(traced, model, rules, {"width": 4}, 1e-3, 1e-8,
                       premises=coefficient_premises(d), base_betas=(0.9, 0.99),
                       reference=traced.bases).load()
    group = next(group for group in runtime["param_groups"](model) if group["name"] == "weight")
    assert group["params"][0] is model.weight
    assert tuple(group["params"][0].shape) == stored_shape


def test_scalar_lerp_trace_check_detects_corrupt_parameter_gradient(monkeypatch):
    from tensor_engine.primitives.lerp import Lerp

    class WrongWeightVjp(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b, weight):
            ctx.save_for_backward(a, b, weight)
            return torch.lerp(a, b, weight)

        @staticmethod
        def backward(ctx, gradient):
            a, b, weight = ctx.saved_tensors
            return gradient * (1 - weight), gradient * weight, 1.2 * (gradient * (b - a)).sum()

    monkeypatch.setattr(Lerp, "run", lambda self, op, xs, weight, ctx: WrongWeightVjp.apply(*xs, weight))

    class Blend(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.25))

        def forward(self, a, b):
            return torch.lerp(a, b, self.weight)

    with pytest.raises(FrontendError, match="parameter gradient differs.*weight"):
        trace(Blend, lambda _m: (torch.zeros(2, 4), torch.ones(2, 4)), (4, 8), {"a": "BF", "b": "BF"})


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

    trace(frozen, lambda m: (torch.randn(2, 3),), (3, 6), {"x": "BF"})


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
          (16, 32), {"left": "BT", "right": "BT"}, objective=CROSS_ENTROPY)


def test_graph_check_can_be_explicitly_disabled(monkeypatch):
    from tensor_engine.torch_model import GraphModel

    monkeypatch.setattr(GraphModel, "forward", lambda self, *args, **kwargs: (_ for _ in ()).throw(RuntimeError()))
    trace(MLP, lambda m: (torch.randn(2, 32),), (16, 32), {"x": "BF"}, check=False)


def test_parameter_only_math_is_explicit():
    example = lambda m: (torch.randn(2, 8),)  # noqa: E731
    traced = trace(lambda width: ParameterMath(width, "sqrt"), example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert "a" in traced.graph.params
    squared = trace(lambda width: ParameterMath(width, "square"), example, (16, 32), {"x": "BF"},
                    objective=CROSS_ENTROPY)
    assert "a" in squared.graph.fixed_inits
    with pytest.raises(FrontendError, match=r"parameters \['a', 'b'\]"):
        trace(lambda width: ParameterMath(width, "sum"), example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)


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

    traced = trace(SquaredGain, lambda m: (torch.randn(2, m.gain.numel()),), (4, 8), {"x": "BF"},
                   objective=CROSS_ENTROPY)
    op = next(op for op in traced.graph.ops if op.kind == "gain")
    ctx = SimpleNamespace(init_scale=lambda operation: 1.0, numel=lambda dims: 4,
                          multiplier=lambda operation: 3.0)
    effective = torch.tensor(3.0, requires_grad=True)
    reference = effective.square()
    with caller_mode():
        assert Gain().predict(op, [(1.0, 0.0)], ctx)[0] == reference.item()
    sc = SimpleNamespace(ctx=ctx, uses=lambda operation, x=None: 1.0, pair_correlation=lambda x: 0.0,
                         coherence=lambda op, x, g: None)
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
    sc = SimpleNamespace(ctx=ctx, uses=lambda operation, x=None: 1.0, pair_correlation=lambda x: 0.0,
                         coherence=lambda op, x, g: None)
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
                   (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY)
    op = next(op for op in traced.graph.ops if op.kind == "norm")
    ctx = SimpleNamespace(init_scale=lambda operation: 1.0, numel=lambda dims: 4,
                          multiplier=lambda operation: 3.0, dtype=torch.float64)
    expected = 1e-5 / (1e-10 + torch.finfo(torch.float64).eps) ** 0.5
    with caller_mode():
        assert Norm().predict(op, [(1e-5, 0.0)], ctx)[0] == pytest.approx(9 * expected)
    sc = SimpleNamespace(ctx=ctx, uses=lambda operation, x=None: 1.0, pair_correlation=lambda x: 0.0,
                         coherence=lambda op, x, g: None)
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
    detached = trace(lambda width: PerUse(width), example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert detached.graph.params["gain"].trainable
    trace(lambda width: PerUse(width, mapped=True), example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)


def test_a_parameter_read_only_detached_by_the_loss_is_not_stepped():
    class DetachedFirst(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width, bias=False)
            self.gain = nn.Parameter(torch.ones(width))

        def forward(self, x):
            h = self.fc(x)
            return h * self.gain.detach(), h * self.gain

    traced = trace(DetachedFirst, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    derivation = derive(traced.graph)
    assert derivation.unstepped == {"gain": ()}         # cut by structure alone: zero in any arithmetic
    assert derivation.params["gain"].mu is None and derivation.params["gain"].grad is None
    assert derivation.params["gain"].sigma is not None


OPTIMIZERS = [None, SGD, ADAM, MUON]


def _derived(graph, optimizer):
    return derive(graph) if optimizer is None else derive_for(graph, optimizer)


def _assert_live_derivation_unchanged_by_dead_branch(live, reference, dead):
    assert {f"parameter {name} does not reach the loss" for name in dead} <= set(live.issues)
    assert not dead & set(live.params) and not dead & set(live.param_stated)
    assert {name: (r.sigma, r.mu, r.grad) for name, r in live.params.items()} == {
        name: (r.sigma, r.mu, r.grad) for name, r in reference.params.items()}
    for field in ("scales", "forward", "delta", "attained_delta", "param_stated", "rises", "stated"):
        assert getattr(live, field) == getattr(reference, field), field


def _dead_branch_graph(dead, trunk):
    g = Graph()
    d_in, d = g.dim("in"), g.dim("d", width=1)
    h = g.linear(g.input("x", d_in, encoding="dense"), d, "embed")
    if trunk:
        t = g.add(g.linear(h, d, "a"), g.act(g.linear(h, d, "b"), "gelu", name="g"), "trunk")
    else:
        t = g.linear(h, d, "a")
    if dead:
        n = g.norm(h, "ln")
        branch = g.act(g.linear(n, d, "d"), "gelu", name="dg")
        g.norm(g.mul(branch, h, "prod") if trunk else branch, "ln2")
    g.loss(g.linear(t, g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("optimizer", OPTIMIZERS, ids=lambda o: "derive" if o is None else o.name)
@pytest.mark.parametrize("trunk", [False, True], ids=["chain", "trunk"])
def test_dead_graph_branch_ending_in_a_norm_leaves_the_live_derivation_unchanged(optimizer, trunk):
    _assert_live_derivation_unchanged_by_dead_branch(
        _derived(_dead_branch_graph(True, trunk), optimizer), _derived(_dead_branch_graph(False, trunk), optimizer),
        {"d", "ln", "ln2"})


class _Head(nn.Module):
    def __init__(self, width, dead):
        super().__init__()
        self.fc = nn.Linear(8, width, bias=False)
        self.out = nn.Linear(width, 3, bias=False)
        self.aux = nn.Linear(8, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.dead = dead

    def forward(self, x):
        if self.dead:
            self.norm(self.aux(x))
        return self.out(self.fc(x))


@copied
def _trace_head(dead):
    return trace(lambda width: _Head(width, dead), lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})


@pytest.mark.parametrize("optimizer", [None, SGD, ADAM], ids=lambda o: "derive" if o is None else o.name)
def test_dead_traced_head_ending_in_a_norm_leaves_the_live_derivation_unchanged(optimizer):
    _assert_live_derivation_unchanged_by_dead_branch(
        _derived(_trace_head(True).graph, optimizer), _derived(_trace_head(False).graph, optimizer),
        {"aux.weight", "norm.weight"})


def test_module_conformance_compares_the_live_graph_of_a_module_with_an_unused_head():
    traced = _trace_head(True)
    derivation = derive_for(traced.graph, ADAM)
    result = module_conformance(lambda width: _Head(width, True), lambda m: (torch.randn(2, 8),), traced, derivation,
                                parameterize(derivation, ADAM), ADAM, ratios=(2, 4, 8), seeds=2,
                                gradient_scale="init")
    dead = {"aux.weight", "norm.weight", "norm.bias"}
    assert dead == set(result.unstepped) and result["width"]
    assert not dead & {c.name for c in result["width"]}


def test_traced_module_with_an_unused_head_keeps_the_head_out_of_the_optimizer_and_the_multipliers():
    traced, model, scale = _trace_head(True), _Head(16, True), {"width": 16}
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    dead = {"aux.weight", "norm.weight", "norm.bias"}
    assert all(rules[name].status is Status.UNREACHED and UNREACHED_PARAMETER in rules[name].assumes
               and rules[name].lr is None for name in dead)
    before = {name: p.detach().clone() for name, p in model.named_parameters() if name.split(".")[0] in ("aux", "norm")}
    groups = traced.param_groups(model, rules, scale, 1e-3, 1e-8, base_betas=(0.9, 0.99), reference=traced.bases,
                                 stock=True)
    assert {g["name"] for g in groups} == {"fc.weight", "out.weight"}
    kept = traced.init_(model, rules, scale)
    assert UNREACHED_PARAMETER in kept
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters() if name in before)
    traced.apply_multipliers(model, rules, scale)
    assert not any(parametrize.is_parametrized(m) for m in (model.aux, model.norm))
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters() if name in before)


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
    traced = trace(lambda width: ParameterMath(width, "square"), example, (16, 32), {"x": "BF"},
                   objective=CROSS_ENTROPY)
    model = ParameterMath(16, "square")
    engine, _ = _build_check_graph(traced, model)
    with torch.no_grad():
        model.a.fill_(4)
        engine.params[engine.key("a", 0)].fill_(4)
    x = torch.randn(2, 8)
    output = model(x)
    graph_output, _ = engine(None, inputs={"x": x})
    assert torch.allclose(output, graph_output[0])

    traced = trace(MappedBranches, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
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
        elif self.operation == "clamp": w = w.clamp(max=0.0)
        elif self.operation == "bool": w = w > 0
        return x * w if self.operation in {"sum", "mean", "norm", "max"} else x * w[0]


@pytest.mark.parametrize("operation", ["t", "T", "transpose", "squeeze", "flatten", "reshape", "detach",
                                       "shape", "size", "neg", "mul", "abs", "exp", "sigmoid", "softplus"])
def test_parameter_operations_are_classified_structurally(operation):
    if operation == "flatten":
        with pytest.raises(FrontendError, match="parameter view of 'weight'.*executable"):
            trace(lambda width: ParameterOperation(width, operation),
                  lambda m: (torch.randn(2, m.weight.shape[1]),),
                  (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
        return
    traced = trace(lambda width: ParameterOperation(width, operation),
                   lambda m: (torch.randn(2, m.weight.shape[1]),),
                   (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    if operation in {"neg", "mul", "abs", "exp", "sigmoid", "softplus"}:
        assert traced.graph.fixed_inits == {"weight"}
        scales = derive_for(traced.graph, ADAM).params["weight"]
        assert scales.sigma == Mono() and scales.mu.le(Mono())      # init pinned, step capped
        rules = parameterize(derive(traced.graph), ADAM)
        rules["weight"] = replace(rules["weight"], multiplier=Mono.of(width=-1))
        with pytest.raises(FrontendError, match="value-changing map.*unit multiplier"):
            traced.apply_multipliers(ParameterOperation(64, operation), rules, {"width": 64})
    else:
        assert not traced.graph.fixed_inits


def test_indexed_parameter_row_executes_exactly():
    class Row(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.table = nn.Parameter(torch.randn(3, width))

        def forward(self, x):
            return x * self.table[1]

    trace(Row, lambda m: (torch.randn(2, m.table.shape[1]),), (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("index", [-1, -3])
def test_negative_indexed_parameter_row_executes_exactly_at_scaled_width(index):
    class Row(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.table = nn.Parameter(torch.randn(width, width))

        def forward(self, x):
            return x * self.table[index]

    example = lambda m: (torch.randn(2, m.table.shape[1], requires_grad=True),)  # noqa: E731
    traced = trace(Row, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    model = Row(32)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 32}))


def test_floor_divided_parameter_slice_executes_exactly_at_third_width():
    class SlicedLinear(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(width, width))

        def forward(self, x):
            return F.linear(x, self.weight[:, :self.weight.shape[1] // 3])

    example = lambda m: (torch.randn(2, m.weight.shape[1] // 3, requires_grad=True),)  # noqa: E731
    traced = trace(SlicedLinear, example, (10, 20), {"x": "BF"}, objective=CROSS_ENTROPY)
    model = SlicedLinear(30)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 30}))


def test_parameter_slice_rejects_build_dependent_literal_bound():
    class SlicedLinear(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.weight = nn.Parameter(torch.randn(width, width))

        def forward(self, x):
            return F.linear(x, self.weight[:, :self.width // 3])

    example = lambda m: (torch.randn(2, m.width // 3),)  # noqa: E731
    with pytest.raises(FrontendError, match="scaling-axis-dependent selector"):
        trace(SlicedLinear, example, (10, 20), {"x": "BF"})


def test_tensor_indexed_parameter_table_executes_exactly_at_scaled_width():
    class Table(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.table = nn.Parameter(torch.randn(5, width))

        def forward(self, indices):
            return self.table[indices]

    example = lambda _m: (torch.tensor([[0, 2, 2], [4, 1, 0]]),)  # noqa: E731
    traced = trace(Table, example, (16, 32), {"indices": "BT"}, objective=CROSS_ENTROPY)
    model = Table(32)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 32}))


def test_single_row_parameter_table_executes_output_and_gradient_at_third_width():
    class Table(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.table = nn.Parameter(torch.randn(1, width))

        def forward(self, indices):
            return self.table[indices]

    example = lambda _m: (torch.zeros((2, 3), dtype=torch.long),)  # noqa: E731
    traced = trace(Table, example, (5, 11), {"indices": "BT"}, objective=CROSS_ENTROPY)
    model = Table(17)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 17}))


@pytest.mark.parametrize("functional", [False, True])
def test_tensor_lookup_after_sliced_permuted_parameter_executes_exactly_at_scaled_width(functional):
    class Table(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.table = nn.Parameter(torch.randn(width, width))

        def forward(self, indices):
            half = self.table[:, :self.table.shape[1] // 2]
            table = half.permute(1, 0)
            return F.embedding(indices, table) if functional else table[indices]

    def example(model):
        half = model.table.shape[1] // 2
        return (torch.tensor([[0, half // 2, half - 1], [1, 2, 3]]),)

    traced = trace(Table, example, (16, 32), {"indices": "BT"}, objective=CROSS_ENTROPY)
    model = Table(32)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 32}))


@pytest.mark.parametrize("view_first", [False, True])
def test_parameter_shared_between_direct_and_scaled_view_executes(view_first):
    class Shared(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(width, width))

        def forward(self, full, half):
            if view_first:
                viewed = F.linear(half, self.weight[:, :self.weight.shape[1] // 2])
                direct = F.linear(full, self.weight)
            else:
                direct = F.linear(full, self.weight)
                viewed = F.linear(half, self.weight[:, :self.weight.shape[1] // 2])
            return direct + viewed

    example = lambda m: (torch.randn(2, m.weight.shape[1], requires_grad=True),  # noqa: E731
                         torch.randn(2, m.weight.shape[1] // 2, requires_grad=True))
    traced = trace(Shared, example, (16, 32), {"full": "BF", "half": "BF"}, objective=CROSS_ENTROPY)
    model = Shared(32)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 32}))


@pytest.mark.parametrize("view_first", [False, True])
@pytest.mark.parametrize("composition", ["transpose", "singleton_reshape_transpose"])
def test_rectangular_transposed_parameter_view_preserves_semantic_fans_and_optimizer_side(
        view_first, composition):
    class Shared(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(a, b))

        def forward(self, x_a, x_b):
            weight = self.weight[:, :]
            if composition == "singleton_reshape_transpose":
                weight = weight.reshape(self.weight.shape[0], 1, self.weight.shape[1]).squeeze(1)
            viewed = lambda: F.linear(x_a, weight.t())
            direct = lambda: F.linear(x_b, self.weight)
            return (viewed(), direct()) if view_first else (direct(), viewed())

    def example(model):
        return (torch.randn(2, model.weight.shape[0], requires_grad=True),
                torch.randn(2, model.weight.shape[1], requires_grad=True))

    traced = trace(Shared, example, None, {"x_a": "BF", "x_b": "BF"},
                   axes={"a": (4, 8), "b": (6, 18)}, objective=CROSS_ENTROPY)
    uses = [op for op in traced.graph.ops if op.param is traced.graph.params["weight"]]
    by_input_transpose = {op.inputs[0].dims[-1].size: op.attrs["transpose"] for op in uses}
    assert by_input_transpose == {Mono.of(a=1): view_first is False, Mono.of(b=1): view_first is True}
    by_input_fan = {op.inputs[0].dims[-1].size: read_fans(op) for op in uses}
    assert by_input_fan == {
        Mono.of(a=1): (Mono.of(a=1), Mono.of(b=1)),
        Mono.of(b=1): (Mono.of(b=1), Mono.of(a=1)),
    }
    result = derive(traced.graph).params["weight"]
    assert result.sigma == Mono.of(a=-1, b=-1)
    assert result.mu == Mono.min(Mono.of(a=-1), Mono.of(b=-1))

    optimizer = Chain(Kronecker("1/8", "3/8"), "asymmetric")      # its rank is read off the trace's counts
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer)
    model = Shared(8, 12)      # a and b doubled together: weight's lr envelope moves in every branch alike
    group = traced.param_groups(model, rules, {"a": 8, "b": 12}, 0.1, 1e-8, optimizer=optimizer,
                                base_betas=(0.9, 0.99), reference=traced.bases)[0]
    if view_first:
        assert traced.transposed == {"weight"}
        assert group["side"] == "out"
        assert (group["transform"].e_left, group["transform"].e_right) == (0.375, 0.125)
    else:
        assert traced.transposed == set()
        assert group["side"] == "in"
        assert (group["transform"].e_left, group["transform"].e_right) == (0.125, 0.375)

    for a, b in ((8, 18), (12, 30)):
        execution_model = Shared(a, b)
        inputs = example(execution_model)
        gm = _symbolic_trace(execution_model, inputs)
        recorder = _Recorder(gm)
        with torch.no_grad():
            recorder.run(*inputs)
        _check_graph(traced, execution_model, inputs, gm, recorder.values,
                     traced.ratios({"a": a, "b": b}))


@pytest.mark.parametrize("operation", ["transpose", "permute", "movedim"])
def test_rectangular_keyword_permutation_parameter_view_preserves_fans_and_executes(operation):
    class Shared(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(a, b))

        def forward(self, x_a, x_b):
            if operation == "transpose":
                viewed = self.weight.transpose(dim0=0, dim1=1)
            elif operation == "permute":
                viewed = self.weight.permute(dims=(1, 0))
            else:
                viewed = self.weight.movedim(source=0, destination=1)
            return F.linear(x_b, self.weight), F.linear(x_a, viewed)

    def example(model):
        return (torch.randn(2, model.weight.shape[0], requires_grad=True),
                torch.randn(2, model.weight.shape[1], requires_grad=True))

    traced = trace(Shared, example, None, {"x_a": "BF", "x_b": "BF"},
                   axes={"a": (4, 8), "b": (6, 18)}, objective=CROSS_ENTROPY)
    uses = [op for op in traced.graph.ops if op.param is traced.graph.params["weight"]]
    by_input_fan = {op.inputs[0].dims[-1].size: read_fans(op) for op in uses}
    assert by_input_fan == {
        Mono.of(a=1): (Mono.of(a=1), Mono.of(b=1)),
        Mono.of(b=1): (Mono.of(b=1), Mono.of(a=1)),
    }
    by_input_transpose = {op.inputs[0].dims[-1].size: op.attrs["transpose"] for op in uses}
    assert by_input_transpose == {Mono.of(a=1): True, Mono.of(b=1): False}

    model = Shared(8, 18)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"a": 8, "b": 18}))


LAYOUT_VIEWS = {"t": lambda w: w.t(), "T": lambda w: w.T, "transpose": lambda w: w.transpose(0, 1),
                "torch_t": lambda w: torch.t(w), "permute": lambda w: w.permute(1, 0)}


class LayoutViewNet(nn.Module):
    """Hidden map w -> 3w, stored (in, out) and read through a layout view, or stored (out, in) and read directly."""

    def __init__(self, width, view=None):
        super().__init__()
        self.view = view
        self.weight = nn.Parameter(torch.randn(width, 3 * width) if view else torch.randn(3 * width, width))
        self.head = nn.Linear(3 * width, 5)

    def forward(self, x):
        weight = LAYOUT_VIEWS[self.view](self.weight) if self.view else self.weight
        return self.head(torch.relu(F.linear(x, weight)))


def _layout_example(model):
    return (torch.randn(2, model.weight.shape[0] if model.view else model.weight.shape[1]),)


@cache
def _direct_layout_view(check):
    return trace(LayoutViewNet, _layout_example, (8, 16), {"x": "BF"}, check=check)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("view", LAYOUT_VIEWS)
def test_linear_through_a_layout_view_traces_as_the_stored_transposed_weight(view, check):
    traced = trace(lambda w: LayoutViewNet(w, view), _layout_example, (8, 16), {"x": "BF"}, check=check)
    direct = _direct_layout_view(check)
    assert traced.transposed == {"weight"}
    assert direct.transposed == set()
    uses = [op for op in traced.graph.ops if op.param is traced.graph.params["weight"]]
    direct_uses = [op for op in direct.graph.ops if op.param is direct.graph.params["weight"]]
    assert [read_fans(op) for op in uses] == [read_fans(op) for op in direct_uses] == [(Mono.of(width=1),) * 2]
    assert [(dim.size, dim.base_size) for dim in traced.graph.params["weight"].shape] == \
        [(dim.size, dim.base_size) for dim in direct.graph.params["weight"].shape]

    # the traced derivations agree; under Adam's reads only the direct one states dense gradient support (open,
    # findings 2026-11-28): the executed rules agree but for those two statements
    assert parameterize(derive(traced.graph), ADAM)["weight"] == parameterize(derive(direct.graph), ADAM)["weight"]
    rules, direct_rules = (parameterize(derive_for(t.graph, ADAM), ADAM) for t in (traced, direct))
    assert replace(rules["weight"], assumes=()) == replace(direct_rules["weight"], assumes=())
    assert {s.name for s in set(direct_rules["weight"].assumes) - set(rules["weight"].assumes)} == {
        DENSE_GRADIENT_SUPPORT.name, DENSE_GRADIENT_SUPPORT_BEYOND_SAMPLE.name}
    assert set(rules["weight"].assumes) <= set(direct_rules["weight"].assumes)
    scale = {"width": 16}
    group = traced.param_groups(LayoutViewNet(16, view), rules, scale, 0.1, 1e-8, optimizer=ADAM,
                                base_betas=(0.9, 0.99), reference=traced.bases)[0]
    direct_group = direct.param_groups(LayoutViewNet(16), direct_rules, scale, 0.1, 1e-8, optimizer=ADAM,
                                       base_betas=(0.9, 0.99), reference=direct.bases)[0]
    assert group["lr"] == direct_group["lr"]
    assert (group["side"], direct_group["side"]) == ("out", "in")
    plan = {name: value for name, _, value in traced.init_plan(LayoutViewNet(16, view), rules, scale)}
    direct_plan = {name: value for name, _, value in direct.init_plan(LayoutViewNet(16), direct_rules, scale)}
    assert plan["weight"] / traced.base_init["weight"][1] == pytest.approx(
        direct_plan["weight"] / direct.base_init["weight"][1], rel=1e-12)


class MatrixStackNet(nn.Module):
    """A residual stack of two matrices per block, stored (in, out) and read through layout views or stored
    (out, in) and read directly."""

    class Block(nn.Module):
        def __init__(self, width, stored_in_out):
            super().__init__()
            self.stored_in_out = stored_in_out
            shapes = ((width, 3 * width), (3 * width, width)) if stored_in_out else \
                ((3 * width, width), (width, 3 * width))
            self.up = nn.Parameter(torch.randn(shapes[0]))
            self.down = nn.Parameter(torch.randn(shapes[1]))

        def forward(self, h):
            up, down = (self.up.t(), self.down.t()) if self.stored_in_out else (self.up, self.down)
            return h + F.linear(torch.relu(F.linear(h, up)), down)

    def __init__(self, width, depth, stored_in_out=True):
        super().__init__()
        self.inp = nn.Linear(4, width)
        self.blocks = nn.ModuleList(self.Block(width, stored_in_out) for _ in range(depth))

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return h


def test_a_transposed_stack_loads_and_groups_every_block_through_its_engine_name():
    build = lambda width, depth: MatrixStackNet(width, depth)  # noqa: E731
    traced = trace(build, lambda m: (torch.randn(2, 4),), None, {"x": "BF"}, axes={"width": (4, 8), "depth": (1, 2)},
                   objective=CROSS_ENTROPY)
    direct = trace(lambda width, depth: MatrixStackNet(width, depth, False), lambda m: (torch.randn(2, 4),), None,
                   {"x": "BF"}, axes={"width": (4, 8), "depth": (1, 2)}, objective=CROSS_ENTROPY)
    assert traced.transposed == {"blocks.0.up", "blocks.0.down"}
    assert direct.transposed == set()
    model = MatrixStackNet(8, 3)
    ratios = traced.ratios({"width": 8, "depth": 3})
    inputs = (torch.randn(2, 4),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, ratios)
    engine, _ = _build_check_graph(traced, copy.deepcopy(model), ratios, gm)
    for layer, block in enumerate(model.blocks):
        assert torch.equal(engine.params[engine.key("blocks.0.up", layer)], block.up)
        assert torch.equal(engine.params[engine.key("blocks.0.down", layer)], block.down)

    scale = {"width": 8, "depth": 3}

    def sides(traced, model):
        rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
        groups = traced.param_groups(model, rules, scale, 0.1, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99),
                                     reference=traced.bases)
        return {group["name"]: group["side"] for group in groups if group["name"].endswith((".up", ".down"))}

    swapped = {"in": "out", "out": "in"}
    assert sides(traced, model) == {name: swapped[side] for name, side in
                                    sides(direct, MatrixStackNet(8, 3, False)).items()}


class InputReadingStackNet(nn.Module):
    """A residual stack whose block first adds its own parameterized use of a raw graph input to the stream."""

    class Block(nn.Module):
        def __init__(self, width, use):
            super().__init__()
            self.use = use
            self.embed = nn.Embedding(64, width) if use == "embedding" else None
            self.proj = nn.Linear(8, width) if use != "embedding" else None
            self.gain = nn.Parameter(torch.randn(8)) if use == "gain" else None
            self.fc = nn.Linear(width, width)

        def forward(self, h, idx, x):
            if self.use == "embedding":
                h = h + self.embed(idx)
            elif self.use == "linear":
                h = h + F.linear(x, self.proj.weight, self.proj.bias)
            else:
                h = h + self.proj(x * self.gain)
            return h + self.fc(torch.relu(h))

    def __init__(self, width, use, depth=1):
        super().__init__()
        self.inp = nn.Embedding(64, width)
        self.blocks = nn.ModuleList(self.Block(width, use) for _ in range(depth))
        self.out = nn.Linear(width, 4)

    def forward(self, idx, x):
        h = self.inp(idx)
        for block in self.blocks:
            h = block(h, idx, x)
        return self.out(h)


@pytest.mark.parametrize("use", ["embedding", "linear", "gain"])
def test_a_block_use_of_a_raw_input_is_repeated_with_its_own_parameters(use):
    """A parameter a block applies to a graph input, not to the stream, is the block's own at every layer: one shared
    copy would make a deeper module differ from the graph."""
    def example(model):
        return torch.randint(0, 64, (2, 16)), torch.randn(2, 16, 8)

    traced = trace(lambda w: InputReadingStackNet(w, use), example, (32, 64), {"idx": "BT", "x": "BTF"},
                   stacks={"blocks": "depth"}, check=False)
    model = InputReadingStackNet(64, use, depth=3)
    ratios = traced.ratios({"width": 64, "depth": 3})
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, ratios)
    engine, _ = _build_check_graph(traced, copy.deepcopy(model), ratios, gm)
    for layer, block in enumerate(model.blocks):
        for name, parameter in block.named_parameters():
            assert torch.equal(engine.params[engine.key(f"blocks.0.{name}", layer)], parameter), (name, layer)


def test_a_stack_node_before_its_stream_input_is_refused():
    """A block's own use run before the stream it updates exists cannot be placed in the repeated block."""
    class Net(InputReadingStackNet):
        def forward(self, idx, x):
            early = self.blocks[0].embed(idx)
            h = self.inp(idx) + early
            for block in self.blocks:
                h = block(h, idx, x)
            return self.out(h)

    with pytest.raises(FrontendError, match="stack 'blocks': .* runs before the stack's stream input"):
        trace(lambda w: Net(w, "embedding"), lambda m: (torch.randint(0, 64, (2, 16)), torch.randn(2, 16, 8)),
              (32, 64), {"idx": "BT", "x": "BTF"}, stacks={"blocks": "depth"}, check=False)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("call", ["positional", "keyword", "module attribute", "module attribute keyword"])
def test_a_multiplier_marker_is_one_derived_factor_however_it_is_called(call, use_export):
    """Whether or not the caller registered it with ``torch.fx.wrap``, by keyword, and under Dynamo export."""
    import tensor_engine.frontend as frontend

    calls = {"positional": lambda h: multiplier(h, "branch"),
             "keyword": lambda h: multiplier(h, name="branch"),
             "module attribute": lambda h: frontend.multiplier(h, "branch"),
             "module attribute keyword": lambda h: frontend.multiplier(h, name="branch")}

    class Marked(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc, self.out = nn.Linear(8, width), nn.Linear(width, 4)

        def forward(self, x):
            return self.out(calls[call](self.fc(x)))

    traced = trace(Marked, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, use_export=use_export)
    assert traced.multiplier_names == ["branch"]
    assert [op.output.name for op in traced.graph.free_scales] == ["branch"]
    assert set(derive(traced.graph).factors) == {"branch"}


@pytest.mark.parametrize("view_first", [False, True])
def test_rectangular_reshape_parameter_view_rejects_lost_matrix_lineage(view_first):
    class Shared(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(a, b))

        def forward(self, x_a, x_b):
            viewed = lambda: F.linear(x_a, self.weight.reshape(self.weight.shape[1], self.weight.shape[0]))
            direct = lambda: F.linear(x_b, self.weight)
            return (viewed(), direct()) if view_first else (direct(), viewed())

    def example(model):
        return (torch.randn(2, model.weight.shape[0]), torch.randn(2, model.weight.shape[1]))

    with pytest.raises(FrontendError, match="parameter view.*does not preserve its matrix axes"):
        trace(Shared, example, None, {"x_a": "BF", "x_b": "BF"},
              axes={"a": (4, 8), "b": (6, 18)})


@pytest.mark.parametrize("embedding_first", [False, True])
def test_parameter_shared_between_bare_embedding_and_sliced_linear_executes_exactly_at_scaled_width(
        embedding_first):
    class Shared(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(width // 2, width))

        def forward(self, ids, x):
            if embedding_first:
                embedded = F.embedding(ids, self.weight)
                projected = F.linear(x, self.weight[:, :self.weight.shape[1] // 2])
            else:
                projected = F.linear(x, self.weight[:, :self.weight.shape[1] // 2])
                embedded = F.embedding(ids, self.weight)
            return embedded, projected

    def example(model):
        return (torch.tensor([[0, 1, model.weight.shape[0] - 1], [2, 3, 4]]),
                torch.randn(2, model.weight.shape[1] // 2, requires_grad=True))

    traced = trace(Shared, example, (16, 32), {"ids": "BT", "x": "BF"}, objective=CROSS_ENTROPY)
    model = Shared(32)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 32}))


@pytest.mark.parametrize("embedding_first", [False, True])
def test_shared_embedding_and_linear_preserve_owner_storage_orientation(embedding_first):
    class Shared(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(a, b))

        def forward(self, ids, x):
            embedded = lambda: F.embedding(ids, self.weight)
            projected = lambda: F.linear(x, self.weight)
            return (embedded(), projected()) if embedding_first else (projected(), embedded())

    def example(model):
        return (torch.tensor([[0, 1, model.weight.shape[0] - 1], [2, 3, 4]]),
                torch.randn(2, model.weight.shape[1], requires_grad=True))

    traced = trace(Shared, example, None, {"ids": "BT", "x": "BF"},
                   axes={"a": (6, 12), "b": (8, 24)}, objective=CROSS_ENTROPY)
    model = Shared(12, 24)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"a": 12, "b": 24}))

    optimizer = Chain(Kronecker("1/8", "3/8"), "asymmetric")      # its rank is read off the trace's counts
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer)
    group = traced.param_groups(model, rules, {"a": 12, "b": 24}, 0.1, 1e-8, optimizer=optimizer,
                                base_betas=(0.9, 0.99), reference=traced.bases)[0]
    assert group["out_ndim"] == 1
    if embedding_first:
        assert traced.transposed == {"weight"}
        assert group["side"] == "out"
        assert (group["transform"].e_left, group["transform"].e_right) == (0.375, 0.125)
    else:
        assert traced.transposed == set()
        assert group["side"] == "in"
        assert (group["transform"].e_left, group["transform"].e_right) == (0.125, 0.375)


def test_parameter_selector_must_scale_structurally():
    class Inconsistent(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(width, width))
            self.stop = 8        # a fixed slice of a growing parameter

        def forward(self, x):
            return F.linear(x, self.weight[:, :self.stop])

    with pytest.raises(FrontendError, match="parameter view.*scaling-axis-dependent selector"):
        trace(Inconsistent, lambda m: (torch.randn(2, m.stop),), (16, 32), {"x": "BF"})


@pytest.mark.parametrize("operation", ["t_exp", "T_exp", "t_mul"])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_value_maps_after_noncontiguous_parameter_views(operation, noncontiguous):
    traced = trace(lambda width: ParameterOperation(width, operation, noncontiguous=noncontiguous),
                   lambda m: (torch.randn(2, m.weight.shape[1]),), (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert traced.graph.fixed_inits == {"weight"}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("operation", ["sigmoid", "sqrt", "softplus"])
def test_low_precision_regular_parameter_maps_are_probed_robustly(dtype, operation):
    traced = trace(lambda width: ParameterOperation(width, operation, dtype=dtype),
                   lambda m: (torch.ones(2, m.weight.shape[1], dtype=dtype),), (16, 32), {"x": "BF"},
                   objective=CROSS_ENTROPY)
    assert traced.graph.fixed_inits == {"weight"}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("operation", ["float", "to_float", "bf16_float", "to_double"])
def test_random_low_precision_parameter_casts_pass_through(dtype, operation):
    def build(width):
        model = ParameterOperation(width, operation, dtype=dtype)
        with torch.no_grad():
            model.weight.normal_()
        return model

    traced = trace(build, lambda m: (torch.ones(2, m.weight.shape[1]),), (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert not traced.graph.fixed_inits
    assert set(traced.graph.params) == {"weight"}


@pytest.mark.parametrize("operation, dtype, reason", [
    # ones_like reads only the parameter's shape: a fixed table, growing with width
    ("ones_like", torch.bfloat16, "table that grows with a scaling axis"),
    ("ones_like", torch.float64, "table that grows with a scaling axis"),
    ("softmax_dtype", torch.bfloat16, "parameter view of 'weight'.*executable"),
    # a ones buffer of the build's shape: the map differs between builds
    ("ones_buffer", torch.bfloat16, "'weight' has scaling-axis-dependent structure"),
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
    traced = trace(build, lambda m: (torch.ones(2, m.weight.numel()),), (16, 32), {"x": "BF"},
                   check=False, objective=CROSS_ENTROPY)  # GraphModel does not execute stateful buffer mutation.
    assert not traced.graph.fixed_inits
    assert len(records) == 6          # three builds, each recorded at its dtype and in float64 (`_exact_record`)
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
        trace(lambda width: FunctionalNorms(width, p=1), example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    traced = trace(lambda width: FunctionalNorms(width, weighted=True), example, (16, 32), {"x": "BF"},
                   objective=CROSS_ENTROPY)
    norm = next(op for op in traced.graph.ops if op.kind == "norm" and op.param is not None)
    assert norm.param.name == "weight"


@pytest.mark.parametrize("layout", ["BF", "BTF"])
@pytest.mark.parametrize("kind", ["layer", "rms", "l2"])
def test_trailing_norm_executes_over_features_with_implicit_ir_positions(layout, kind):
    class Norm(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            if kind == "layer":
                return F.layer_norm(x, (self.width,))
            if kind == "rms":
                return F.rms_norm(x, (self.width,))
            return F.normalize(x, dim=-1)

    def example(model):
        shape = (3, model.width) if layout == "BF" else (3, 4, model.width)
        return (torch.randn(*shape),)

    trace(Norm, example, (5, 9), {"x": layout}, check=True, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("dim", [1, 2])
def test_l2_over_one_of_several_stored_position_axes_reduces_that_axis(dim):
    """The natural layout is unambiguous: each position axis is reduced at its own stored axis and extent."""
    class SpatialL2(nn.Module):
        def __init__(self, height, width):
            super().__init__()
            self.height = height
            self.width = width

        def forward(self, x):
            return F.normalize(x, dim=dim)

    def example(model):
        return (torch.randn(2, model.height, model.width, 3),)

    traced = trace(SpatialL2, example, None, {"x": "BHHF"}, axes={"height": (3, 5), "width": (4, 7)}, check=True)
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    assert norm.attrs["over"].axes == (dim,)
    assert norm.attrs["over"].extents[0].expr == ("input", "x", dim)


@pytest.mark.parametrize("dim", [0, 1])
def test_traced_l2_prediction_matches_execution_at_a_scaled_position_count(dim):
    """Traced at 4 positions and run at 8: F.normalize over the batch (6) or the positions (8) gives every entry the mean
    square 1/count, and the init prediction reads that count at the run's shape, not the trace's."""
    class Projected(nn.Module):
        def __init__(self, position=4):
            super().__init__()
            self.position = position
            self.projection = nn.Linear(3, 5, bias=False)

        def forward(self, x):
            return F.normalize(self.projection(x), dim=dim)

    traced = trace(Projected, lambda m: (torch.randn(2, m.position, 3),), None, {"x": "BTF"},
                   axes={"position": (4, 8)}, check=True, objective=CROSS_ENTROPY)
    from tensor_engine.torch_model import GraphModel, Shape
    derivation = derive_for(traced.graph, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, traced.ratios({"position": 8}), {}))
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    _, values = model(None, inputs={"x": torch.randn(6, 8, 3)}, record=True)
    executed = values[norm.output.name][0].pow(2).mean().sqrt().item()
    assert executed == pytest.approx((6, 8)[dim] ** -0.5)
    assert model.predicted_rms(8, batch=6)[norm.output.name][0] == pytest.approx(executed)


def test_l2_over_views_of_one_tensor_reduces_each_views_axis():
    class AliasedL2(nn.Module):
        def __init__(self, batch=3, position=5):
            super().__init__()
            self.batch = batch
            self.position = position

        def forward(self, x):
            return F.normalize(x, dim=0), F.normalize(x.transpose(0, 1), dim=0)

    def example(model):
        return (torch.randn(model.batch, model.position, 7),)

    traced = trace(AliasedL2, example, None, {"x": "BTF"},
                   axes={"batch": (3, 6), "position": (5, 10)}, check=True)
    norms = [op for op in traced.graph.ops if op.kind == "norm"]
    assert norms[0].attrs["over"].size == Mono.of(batch=1)
    assert norms[1].attrs["over"].size == Mono.of(position=1)


def test_normalize_epsilon_is_the_executed_clamp():
    """F.normalize(eps) clamps the norm at eps; the traced graph executes that clamp. The claim rests on check=True:
    it compares the graph with the module on inputs whose norm is below eps, where an added eps would differ."""
    class Clamped(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return F.normalize(x, dim=-1, eps=50.0)

    traced = trace(Clamped, lambda m: (torch.ones(2, 3, m.width),), (4, 8), {"x": "BTF"}, check=True,
                   objective=CROSS_ENTROPY)
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    assert norm.attrs["clamp"] and norm.attrs["eps"] == 50.0


def test_normalize_rejects_what_it_cannot_state():
    """An eps that differs between builds and a position axis whose count has no runtime lineage (ids from arange
    expanded over the batch); unexpanded, the arange is a fixed index table, whose lookup only a score bias reads."""
    class Eps(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return F.normalize(x, dim=-1, eps=1e-3 * self.width)

    class Arange(nn.Module):
        def __init__(self, position=4, expand=True):
            super().__init__()
            self.position = position
            self.expand = expand
            self.embedding = nn.Embedding(16, 3)

        def forward(self, x):
            ids = torch.arange(self.position)
            if self.expand:
                return F.normalize(self.embedding(ids.unsqueeze(0).expand(x.shape[0], -1)), dim=1)
            return F.normalize(self.embedding(ids), dim=0)

    with pytest.raises(FrontendError, match="normalize: F.normalize epsilon differs between builds"):
        trace(Eps, lambda m: (torch.randn(2, 3, m.width),), (8, 16), {"x": "BTF"})
    for expand, message in ((True, "normalize: a reduction over a position axis of unknown count"),
                            (False, "normalize: an op on a parameter table read at a fixed index table")):
        with pytest.raises(FrontendError, match=message):
            trace(lambda position=4: Arange(position, expand), lambda m: (torch.randn(2, m.position, 3),), None,
                  {"x": "BTF"}, axes={"position": (4, 8)})


def test_traced_counts_are_the_engine_batch_axis_and_executed_conv_pool_extents():
    """A batch count scales like the engine's batch axis whatever the traced batch sizes; a position count after a
    strided conv and a pool evaluates, at a non-base ratio, to the extent the GraphModel executes."""
    class Projected(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(3, width)

        def forward(self, x):
            return F.normalize(self.fc(x), dim=0)

    traced = trace(Projected, lambda m: (torch.randn(2, 4, 3),), (4, 8), {"x": "BTF"}, check=True,
                   objective=CROSS_ENTROPY)
    assert next(op for op in traced.graph.ops if op.kind == "norm").attrs["over"].size == Mono.of(batch=1)

    class ConvPoolNorm(nn.Module):       # a pool needs a fixed position count, so it runs at a width ratio
        def __init__(self, width=4, spatial=8, pool=False):
            super().__init__()
            self.spatial = spatial
            self.conv = nn.Conv2d(3, width, 3, stride=2, padding=1)
            self.pool = nn.MaxPool2d(2) if pool else nn.Identity()
            self.norm = nn.BatchNorm2d(width)

        def forward(self, x):
            return self.norm(self.pool(self.conv(x)))

    from tensor_engine.torch_model import GraphModel, Shape
    for pool, axes, scale, height, counts in ((False, {"spatial": (8, 16)}, {"spatial": 32}, 32, [16, 6]),
                                              (True, {"width": (4, 8)}, {"width": 16}, 8, [2, 3])):
        traced = trace(lambda width=4, spatial=8: ConvPoolNorm(width, spatial, pool),
                       lambda m: (torch.randn(2, 3, m.spatial, 12),), None, {"x": "BCHW"}, axes=axes, check=True,
                       objective=CROSS_ENTROPY)
        derivation = derive_for(traced.graph, ADAM)
        model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                           Shape(traced.base_sizes, traced.ratios(scale), {}))
        norm = next(op for op in traced.graph.ops if op.kind == "norm")
        assert norm.attrs["over"].extents[1].expr[0] == ("pool" if pool else "conv")
        _, values = model(None, inputs={"x": torch.randn(2, 3, height, 12)}, record=True)
        assert [model.ctx.position_count(extent.expr) for extent in norm.attrs["over"].extents[1:]] == counts
        assert list(values[norm.inputs[0].name][0].shape[2:]) == counts


@pytest.mark.parametrize("width", [4, 6])
def test_step_constants_refuse_an_input_with_several_position_axes(width):
    """Equal extents (4 x 4) as well as different ones: the uses are their product, not one axis's extent."""
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape

    class Projection(nn.Module):
        def __init__(self, features):
            super().__init__()
            self.linear = nn.Linear(3, features)

        def forward(self, x):
            return self.linear(x)

    traced = trace(Projection, lambda m: (torch.randn(2, 4, width, 3),), (8, 16), {"x": "BHWF"},
                   objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(traced.base_sizes, traced.ratios({"width": 8}), {}))
    with pytest.raises(DerivationError,
                   match=rf"x: an input with several position axes \(extents \[4, {width}\]\)"):
        step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)


def test_step_constant_input_positions_follow_the_ratios():
    from tensor_engine.graph import Graph
    from tensor_engine.step_constants import StepContext, _input_positions

    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    graph.position_extents[("x", 1)] = (4, Mono.of(position=1))
    assert _input_positions(x, StepContext(_context(3, graph.position_extents, {"position": 2}), 2, 3, tracked=frozenset())) == 8


def test_an_input_extent_that_is_not_a_power_law_is_known_at_the_base_shape_only():
    class Convolution(nn.Module):
        def __init__(self, spatial=2):
            super().__init__()
            self.spatial = spatial
            self.conv = nn.Conv2d(3, 4, 3, stride=2)

        def forward(self, x):
            return self.conv(x)

    traced = trace(Convolution, lambda m: (torch.randn(2, 3, 2 * m.spatial + 1, 5),), None, {"x": "BCHW"},
                   axes={"spatial": (2, 4)})
    assert traced.graph.position_extents == {("x", 2): (5, None), ("x", 3): (5, Mono())}
    assert _context(1, traced.graph.position_extents, {"spatial": 1}).position_count(("input", "x", 2)) == 5
    with pytest.raises(UnsupportedMeasurementError, match="'x' axis 2: its traced extents are not a power law"):
        _context(1, traced.graph.position_extents, {"spatial": 2}).position_count(("input", "x", 2))


@pytest.mark.parametrize("layout", ["BTF", "TBF"])
def test_an_input_layout_reads_its_positions_at_their_recorded_extent(layout):
    """A dense input's layout names its position axis by its recorded extent (`Graph.position_extents`), in the
    executor's layout too: its position count, and a per-position loss's, grow as seq (not the graph's default seq)."""
    from tensor_engine.counts import Positions, position_counts

    class PerPosition(nn.Module):
        def __init__(self, seq):
            super().__init__()
            self.seq, self.up = seq, nn.Linear(4, 3, bias=False)

        def forward(self, x):
            return self.up(x).sum(-1)

    def example(m):
        x = torch.randn(2, m.seq, 4)
        return ((x.transpose(0, 1) if layout == "TBF" else x).contiguous(),)
    traced = trace(PerPosition, example, None, {"x": layout}, axes={"seq": (8, 16)})
    x = traced.graph.tensors["x"]
    assert x.layout[layout.index("T")] == ("input", "x", layout.index("T"))
    counts = position_counts(traced.graph)
    assert counts["x"] == counts[traced.graph.loss_inputs[0].name] == Positions(None, Mono.of(seq=1))


def test_embedded_inputs_read_their_positions_at_their_recorded_extent():
    """Token, segment and arange position ids name their position axes by their recorded extent, one entry for one
    extent: the token and segment lookups' sum keeps their layout, and every use's count is the loss's."""
    from tensor_engine.counts import Positions, position_counts
    from tensor_engine.solve import mean_shares

    class Embedded(nn.Module):
        def __init__(self, seq):
            super().__init__()
            self.seq, self.tok, self.seg, self.pos = seq, nn.Embedding(32, 4), nn.Embedding(2, 4), nn.Embedding(64, 4)
            self.out = nn.Linear(4, 3)

        def forward(self, idx, segment):
            return self.out(self.tok(idx) + self.seg(segment) + self.pos(torch.arange(idx.shape[1]))).sum(-1)

    traced = trace(Embedded, lambda m: (torch.randint(0, 32, (2, m.seq)), torch.randint(0, 2, (2, m.seq))), None,
                   {"idx": "BT", "segment": "BT"}, axes={"seq": (8, 16)})
    g = traced.graph
    assert g.tensors["tok_ids"].layout[1] == g.tensors["seg_ids"].layout[1] == g.tensors["pos_ids"].layout[0]
    assert g.tensors["add"].layout == ("batch", g.tensors["tok_ids"].layout[1], *g.tensors["add"].dims)
    counts = position_counts(g)
    assert {counts[name] for name in ("tok_ids", "seg_ids", "pos_ids", g.loss_inputs[0].name)} == {
        Positions(None, Mono.of(seq=1))}
    assert set(mean_shares(g).values()) == {Mono()}


@pytest.mark.parametrize(("dim", "size"), [(1, Mono.of()), (2, Mono.of(position=1))])
def test_l2_materializes_a_position_axis_among_several(dim, size):
    """An inserted size-1 axis and the real position axis are both position axes: each is reduced where it is stored."""
    class InsertedPositionL2(nn.Module):
        def __init__(self, position=3):
            super().__init__()
            self.position = position

        def forward(self, x):
            return F.normalize(x.unsqueeze(1), dim=dim)

    traced = trace(InsertedPositionL2, lambda m: (torch.randn(2, m.position, 4),), None, {"x": "BTF"},
                   axes={"position": (3, 6)}, check=True)
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    assert norm.attrs["over"].axes == (dim,)
    assert norm.attrs["over"].size == size


def test_batch_norms_reduce_every_executed_axis_but_the_channel():
    """BatchNorm reduces the batch and the positions where they are executed (the spatial positions after a stride-2
    conv, a 1d length stored before its channel); prediction, which needs feature statistics, rejects it."""
    class Conv2dBN(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 3, stride=2, padding=1)
            self.bn = nn.BatchNorm2d(width)

        def forward(self, x):
            return self.bn(self.conv(x))

    class Conv1dBN(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.bn = nn.BatchNorm1d(width)
            self.fc = nn.Linear(5, width)

        def forward(self, x):
            return self.bn(self.fc(x.transpose(1, 2)).transpose(1, 2))

    from tensor_engine.torch_model import GraphModel, Shape
    for build, layout, shape, axes in ((Conv2dBN, "BCHW", (2, 3, 8, 8), (0, 2, 3)), (Conv1dBN, "BCT", (2, 5, 7), (0, 1))):
        traced = trace(build, lambda _: (torch.randn(*shape),), (8, 16), {"x": layout}, check=True,
                       objective=CROSS_ENTROPY)
        norm = next(op for op in traced.graph.ops if op.kind == "norm")
        assert norm.attrs["over"].axes == axes
        assert norm.attrs["over"].extents[0] == Count(Mono.of(batch=1), "batch")
        derivation = derive_for(traced.graph, ADAM)
        model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                           Shape(traced.base_sizes, traced.ratios({"width": 8}), {}))
        with pytest.raises(DerivationError, match="reduces executed axes"):
            model.predicted_rms(4, batch=2)


def test_functional_rms_norm_accepts_a_constant_gain():
    class ConstantGain(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width)
            self.register_buffer("gain", torch.full((width,), 2.0))

        def forward(self, x):
            x = self.fc(x)
            return F.rms_norm(x, (x.shape[-1],), self.gain)

    traced = trace(ConstantGain, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert "gain" not in traced.graph.params


def test_mlp_is_mup():
    _, d, r = rules_for(MLP, lambda m: (torch.randn(4, 32),), {"x": "BF"})
    assert d.unresolved == [] and d.lazy() == {}
    assert (r["fc1.weight"].init_std, r["fc1.weight"].lr) == (Mono(), Mono())
    assert (r["fc2.weight"].init_std, r["fc2.weight"].lr) == (n("-1/2"), n(-1))
    assert (r["head.weight"].init_std, r["head.weight"].lr) == (n(-1), n(-1))


@copied
def gpt_rules():
    """The traced GPT's graph rules, built once."""
    return rules_for(GPT, TOKENS, {"idx": "BT"})


def test_gpt_heads_scaling_is_mup():
    _, d, r = gpt_rules()
    assert d.unresolved == [] and d.lazy() == {}
    for name in ("h.0.c_attn.weight", "h.0.c_proj.weight", "h.1.c_fc.weight", "h.1.c_out.weight"):
        assert (r[name].init_std, r[name].lr, r[name].eps) == (n("-1/2"), n(-1), n(-1)), name
    for name in ("wte.weight", "wpe.weight"):
        assert (r[name].init_std, r[name].lr) == (Mono(), Mono())
    assert (r["lm_head.weight"].init_std, r["lm_head.weight"].lr) == (n(-1), n(-1))


@pytest.mark.parametrize("check", [False, True])
def test_cnn_channel_normalization_and_pooling_execute(check):
    trace(CNN, lambda _: (torch.randn(2, 3, 8, 8),), (32, 64), {"x": "BCHW"}, check=check)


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
        x = F.adaptive_avg_pool2d(x, 1)
        return self.head(x.flatten(1))


@pytest.mark.parametrize("check", [False, True])
def test_depthwise_separable_cnn_pooling_executes(check):
    inputs = (torch.randn(2, 3, 8, 8),)
    traced = trace(DepthwiseSeparableCNN, lambda _: inputs, (8, 16), {"x": "BCHW"}, check=check)
    _assert_traced_input_gradient(traced, DepthwiseSeparableCNN(16), inputs, width=16)


class GroupedCNN(nn.Module):
    def __init__(self, width, groups, multiplier):
        super().__init__()
        groups = width if groups == "depthwise" else groups
        self.conv = nn.Conv2d(width, multiplier * width, 3, groups=groups, bias=False)

    def forward(self, x):
        return self.conv(x)


@pytest.mark.parametrize(("groups", "multiplier", "member_shape", "dimensions", "fan", "group_scale", "exponents", "concrete_fans"), [
    (2, 2, (2, 8), (2, 32, 16, 9), n(1), Mono(), (n("-1/2"), n(-1)), (36, 8)),
    ("depthwise", 1, (8, 1), (32, 1, 1, 9), Mono(), n(1), (Mono(), Mono()), (9, 1)),
    ("depthwise", 2, (8, 2), (32, 2, 1, 9), Mono(), n(1), (Mono(), Mono()), (9, 2)),
])
def test_grouped_convolution_dimensions_fans_and_adam_rules(groups, multiplier, member_shape, dimensions, fan,
                                                             group_scale, exponents, concrete_fans):
    build = lambda width: GroupedCNN(width, groups, multiplier)  # noqa: E731
    images = lambda m: (torch.randn(1, m.conv.in_channels, 8, 8),)  # noqa: E731
    traced, derivation, rules = rules_for(build, images, {"x": "BCHW"}, objective=CROSS_ENTROPY)
    param = traced.graph.params["conv.weight"]
    assert derivation.unresolved == [] and derivation.lazy() == {}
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
    group = traced.param_groups(build(8), rules, {"width": 8}, 0.01, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99),
                                reference=traced.bases)[0]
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

    descriptor = descriptor.with_settings(momentum=0.8)
    build = lambda width: GroupedCNN(width, groups, multiplier)  # noqa: E731
    images = lambda m: (torch.randn(1, m.conv.in_channels, 8, 8),)  # noqa: E731
    traced = trace(build, images, (8, 16), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(traced.graph, descriptor), descriptor)
    model = build(8)
    group = traced.param_groups(model, rules, {"width": 8}, 0.1, 1e-7, optimizer=descriptor, base_betas=(0.9, 0.99),
                                reference=traced.bases)[0]
    assert group["member_shape"] == member_shape[:2]
    expected = torch.linspace(-0.4, 0.7, model.conv.weight.numel()).reshape(member_shape)
    with torch.no_grad():
        model.conv.weight.copy_(expected.view_as(model.conv.weight))
    radius = expected.norm(dim=(1, 2), keepdim=True)
    momentum = torch.zeros_like(expected)
    optimizer = EngineOptimizer([group])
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
    y = g.grouped_conv(x, groups, out, inp, kernel, "weight")
    with pytest.raises(UnsupportedMeasurementError, match="grouped convolution weight: spatial attributes were not recorded"):
        Grouped().run(y.producer, [torch.randn(1)], torch.randn(1), None)


@pytest.mark.parametrize(("module", "functional", "argument"), [
    (nn.AvgPool2d, F.avg_pool2d, 8),
    (nn.MaxPool2d, F.max_pool2d, 8),
    (nn.AdaptiveAvgPool2d, F.adaptive_avg_pool2d, (1, 1)),
    (nn.AdaptiveMaxPool2d, F.adaptive_max_pool2d, (1, 1)),
])
def test_spatial_pooling_graph_model_matches_values_and_gradients(module, functional, argument):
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
    module_trace = trace(Pool, example, (8, 16), {"x": "BCHW"})
    functional_trace = trace(FunctionalPool, example, (8, 16), {"x": "BCHW"})
    def structure(traced):
        return [(op.kind, tuple(x.dims for x in op.inputs), op.output.dims,
                 None if op.param is None else (op.param.name, op.param.out_dims, op.param.in_dims),
                 {key: value for key, value in op.attrs.items() if key != "parameter_map"})
                for op in traced.graph.ops]

    assert structure(module_trace) == structure(functional_trace)
    # the statements name tensors, sorted ('attained change not cancelled' opens with the pool, its change resting on
    # the conv bias's upper-only own update): read each under its op's position, its opening list in any order
    def blind(traced):
        positions = {op.output.name: f"<{i}>" for i, op in enumerate(traced.graph.ops)}
        pattern = re.compile("|".join(rf"\b{re.escape(name)}\b" for name in positions))

        def statement(s):
            listed, colon, rest = pattern.sub(lambda m: positions[m[0]], s.statement).partition(": ")
            return replace(s, statement="; ".join(sorted(listed.split("; "))) + colon + rest)
        return {name: replace(rule, assumes=tuple(map(statement, rule.assumes)))
                for name, rule in parameterize(derive(traced.graph), ADAM).items()}
    assert blind(module_trace) == blind(functional_trace)


@pytest.mark.parametrize("head", ["flatten", "view_inferred", "view_product", "flatten_view", "unfold"])
def test_pooled_grid_heads_trace(head):
    """AlexNet / VGG heads: a fixed pooled grid folded into features, however the reshape spells it (unfold: its 9
    windows of 4 taps, a literal extent expression)."""
    grid = 1 if head == "flatten_view" else 6

    class Head(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.conv = nn.Conv2d(3, width, 3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(grid)
            self.unfold = nn.Unfold(2, stride=2)
            self.fc = nn.Linear(width * grid * grid, 10)

        def forward(self, x):
            y = self.pool(self.conv(x))
            return self.fc({"flatten": lambda: y.flatten(1), "view_inferred": lambda: y.view(y.size(0), -1),
                            "view_product": lambda: y.view(y.size(0), self.width * 36),
                            "flatten_view": lambda: y.flatten(2).view(y.size(0), self.width),
                            "unfold": lambda: self.unfold(y).flatten(1)}[head]())

    # widths below the 36 pooled positions: a merged axis takes the role of its growing part, not its largest
    traced = trace(Head, lambda m: (torch.randn(2, 3, 12, 12),), (4, 8), {"x": "BCHW"})
    fc = next(op.param for op in traced.graph.ops if op.param is not None and op.param.name.startswith("fc"))
    assert [d.size for d in fc.in_dims] == [Mono.of(width=1)]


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


class MeanPooled(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc, self.head = nn.Linear(3, width), nn.Linear(width, 10)

    def forward(self, x):                      # x: (B, T, 3)
        return self.head(self.fc(x).mean(dim=1))


def test_spatial_pooling_rejects_growing_windows_and_position_reduce_records_inferred_count():
    """Spatial pools require fixed windows; position reductions record their inferred power-law count."""
    with pytest.raises(FrontendError, match="pools over positions"):
        trace(CNN, lambda m: (torch.randn(2, 3, m.conv1.out_channels // 4, m.conv1.out_channels // 4),), (32, 64),
              {"x": "BCHW"})
    # A fixed position mean is represented and checked in GraphModel, including parameter gradients.
    trace(MeanPooled, lambda m: (torch.randn(2, 8, 3),), (32, 64), {"x": "BTF"})
    with pytest.raises(
        FrontendError,
        match="mean: growing position reduction has reachable upstream trainable parameters fc.bias, fc.weight",
    ):
        trace(MeanPooled, lambda m: (torch.randn(2, m.fc.out_features, 3),), (32, 64), {"x": "BTF"})


IMAGES = lambda m: (torch.randn(2, 3, 32, 32),)  # noqa: E731


@copied
def vit_rules(build):
    """The traced ViT variant and its rules, built once per class."""
    t = trace(lambda w: build(w, n_layer=1), IMAGES, (64, 128), {"x": "BCHW"}, stacks={"blocks": "depth"})
    d = derive(t.graph)
    assert d.unresolved == []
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
        return self.head(self.ln_f(x).mean(dim=1))


def test_flattening_position_axes_gives_one_position_axis():
    _, reference = vit_rules(ViT)
    _, r = vit_rules(FlattenViT)
    same_rules(r, reference)


def test_flattened_vit_executes_at_a_second_image_size():
    build = lambda width: FlattenViT(width, n_layer=1)
    traced = trace(build, IMAGES, (64, 128), {"x": "BCHW"}, stacks={"blocks": "depth"})
    model = build(64)
    inputs = (torch.randn(2, 3, 24, 24),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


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
        return self.head(self.ln_f(x).mean(dim=1))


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


def unread_params(graph) -> set[str]:
    """The parameters the loss reads at no position through no stream branch (`solve.position_reads`)."""
    edges = position_reads(graph)[1]
    return {op.param.name for op in graph.ops if op.param is not None
            and any(edges[(id(op), i)].unread for i in range(len(op.inputs)))}


def test_a_cls_token_is_an_embedding_of_one_constant_id():
    """The CLS model has the mean-read table model's rules, except the patch embedding's eps: the head reads the CLS
    position only, so the patches' init gradient is what the blocks' branches send (blind wave 7, N3)."""
    reference_trace, reference = vit_rules(TableViT)
    t, r = vit_rules(ClsViT)
    unread = unread_params(t.graph)
    assert unread == {"patch_embed.weight", "patch_embed.bias"} and not unread_params(reference_trace.graph)
    same_rules(r, reference, [k for k in reference if k != "shift" and k not in unread])
    # the head reads no patch position through the stream (findings 2026-11-25, N3): there the gradient is the L
    # blocks' branch reads (each the write's gain on the stream), summed at the depth sums' coherence per gradient
    # scale; eps is sized on the smaller reading (`solve.eps_readings`), the mean read's on the identity path
    d = derive(t.graph)
    patch = next(op for op in d.graph.ops if op.param is not None and op.param.name == "patch_embed.weight")
    assert solve.position_reads(d.graph)[0][patch.output].must == frozenset()
    (block,) = roles.blocks(d.graph).values()
    stream, write = block.updates[0].inputs
    gain = d.forward[write.name] - d.forward[stream.name]
    sums = [term for scale in GradientScale for terms in solve._depth_sums(
        d.graph, replace(d.assumptions, gradient_scale=scale), solve._branch_reads(d.graph)).values() for term in terms]
    shift = mono_min([term + gain for term in sums])
    assert shift.get("depth") < 0
    for k in unread:
        assert (r[k].init_std, r[k].lr) == (reference[k].init_std, reference[k].lr)
        assert r[k].eps == reference[k].eps + shift, k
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
    assert d.unresolved == [] and d.factors["lm_head"] == n(-1)
    assert r["wte.weight"].lr == Mono() and r["wte.weight"].eps == n(-1)


def test_tied_head_without_multiplier_uses_final_norm_instead():
    """No head multiplier in the code: the final LayerNorm's gain takes the 1/width role."""
    _, d, r = rules_for(lambda w: GPT(w, tied=True), TOKENS, {"idx": "BT"})
    assert d.unresolved == [] and d.lazy() == {}
    assert r["ln_f.weight"].init_std == n(-1)


def _score_projections(graph) -> tuple[set[str], set[str]]:
    """The parameters from each score contraction's operands back to their nearest linear map (inclusive), and the
    nearest parameter consuming each attention output: from the graph's structure."""
    consumers = {}
    for op in graph.ops:
        for x in op.inputs:
            consumers.setdefault(id(x), []).append(op)
    feeding, pending = set(), [x for op in graph.ops if op.kind == "contract" for x in op.inputs]
    while pending:
        op = pending.pop().producer
        if op is not None:
            feeding |= {op.param.name} if op.param is not None else set()
            pending += [] if op.kind == "linear" else list(op.inputs)
    consuming, pending = set(), [op.output for op in graph.ops if op.kind == "attend"]
    while pending:
        for op in consumers.get(id(pending.pop()), ()):
            if op.param is not None:
                consuming.add(op.param.name)
            else:
                pending.append(op.output)
    return feeding, consuming


def test_sqrt_d_attention_with_growing_head_dim_shrinks_q_and_k():
    """SDPA's 1/sqrt(head_dim) with head_dim ~ width is muP's 1/head_dim attention reparameterized: the projection
    feeding the scores times s, the square root of the two traced score factors' ratio (shared by q and k; fused, v
    too), and the weight consuming the attention output times 1/s (v's share undone), both read off the graph
    (`_score_projections`). The engine's rules are the 1/head_dim model's pushed through it (init and lr times s, eps
    over s), every other parameter's the same."""
    def traced(scale):
        t, d, r = rules_for(lambda w: GPT(w, head_dim=w // 2, attention_scale=scale(w)), TOKENS, {"idx": "BT"})
        assert d.unresolved == [] and d.lazy() == {}
        (factor,) = {op.attrs["factor"] for op in t.graph.ops if op.kind == "contract"}
        return factor, t.graph, d, r
    sdpa, graph, d, r = traced(lambda w: None)
    mup, _, _, reference = traced(lambda w: 1 / (w // 2))
    s = (mup - sdpa) / 2
    feeding, consuming = _score_projections(graph)
    assert feeding and consuming and not feeding & consuming
    for name, rule in reference.items():
        k = s if name in feeding else -s if name in consuming else Mono()
        init = None if rule.init_std is None else rule.init_std + k
        assert (r[name].init_std, r[name].lr, r[name].eps) == (init, rule.lr + k, rule.eps - k), name
    assert s != Mono() and d.delta["scaled_dot_product_attention_scores"] == Mono()


def test_param_groups_and_init_apply_to_a_real_model():
    t, d, r = gpt_rules()
    model = GPT(128)
    t.init_(model, r, {"width": 128})
    groups = {g["name"]: g for g in t.param_groups(model, r, {"width": 128}, base_lr=1e-2, base_eps=1e-8,
                                                   base_betas=(0.9, 0.99), reference=t.bases, stock=True)}
    assert abs(groups["h.0.c_fc.weight"]["lr"] - 1e-2 / 4) < 1e-12     # width 128 = 4x base 32
    assert groups["wte.weight"]["lr"] == 1e-2
    base_std = t.base_init["h.0.c_fc.weight"][1]
    weight = model.h[0].c_fc.weight
    low, high = bands.std_ratio(weight.numel())     # the sample std of iid Gaussian entries
    assert low < weight.std().item() / (base_std / 2) < high


def test_init_is_reproducible_across_independent_traces():
    """Two traces from different caller RNG states (as in two processes) give bit-identical inits and rendered init
    values, and leave the caller's RNG where it was."""
    inits, plans, rng_kept = [], [], []
    for state in (1, 2):
        torch.manual_seed(state)
        t = trace(MLP, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
        rng_kept.append(torch.equal(torch.rand(8), torch.rand(8, generator=torch.Generator().manual_seed(state))))
        d = derive_for(t.graph, ADAM)
        r = parameterize(d, ADAM)
        model = MLP(256)
        torch.manual_seed(0)
        t.init_(model, r, {"width": 256})
        inits.append(model.state_dict())
        plans.append(generate(t, model, r, {"width": 256}, 1e-3, 1e-8,
                              premises=coefficient_premises(d), base_betas=(0.9, 0.99), reference=t.bases).init)
    assert inits[0].keys() == inits[1].keys()
    for name in inits[0]:
        assert torch.equal(inits[0][name], inits[1][name]), name
    assert plans[0] == plans[1]
    assert rng_kept == [True, True]


LLAMA_TOKENS = lambda m: (torch.randint(0, 64, (2, 32)),)  # noqa: E731


@pytest.mark.parametrize(("query_heads", "kv_heads"), [(4, 1), (8, 2)])
def test_sdpa_enable_gqa_executes_and_matches_explicit_repeat_interleave(query_heads, kv_heads):
    class Block(nn.Module):
        def __init__(self, width, explicit):
            super().__init__()
            self.query_heads = query_heads
            self.kv_heads = kv_heads
            self.head_dim = width // query_heads
            self.explicit = explicit
            self.q = nn.Linear(width, width, bias=False)
            self.k = nn.Linear(width, kv_heads * self.head_dim, bias=False)
            self.v = nn.Linear(width, kv_heads * self.head_dim, bias=False)
            self.out = nn.Linear(width, width, bias=False)

        def forward(self, x):
            batch, positions, _ = x.shape
            q = self.q(x).view(batch, positions, self.query_heads, self.head_dim).transpose(1, 2)
            k = self.k(x).view(batch, positions, self.kv_heads, self.head_dim)
            v = self.v(x).view(batch, positions, self.kv_heads, self.head_dim)
            if self.explicit:
                copies = self.query_heads // self.kv_heads
                k = k.repeat_interleave(copies, dim=2)
                v = v.repeat_interleave(copies, dim=2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, enable_gqa=not self.explicit)
            return x + self.out(y.transpose(1, 2).reshape(batch, positions, -1))

    class Model(nn.Module):
        def __init__(self, width, depth, explicit):
            super().__init__()
            self.blocks = nn.ModuleList(Block(width, explicit) for _ in range(depth))

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    example = lambda model: (torch.randn(2, 5, model.blocks[0].q.in_features),)  # noqa: E731
    kwargs = {"widths": None, "layouts": {"x": "BTF"},
              "axes": {"width": (256, 512), "depth": (1, 2)}}
    fused = trace(lambda width, depth: Model(width, depth, False), example, **kwargs, objective=CROSS_ENTROPY)
    explicit = trace(lambda width, depth: Model(width, depth, True), example, **kwargs, objective=CROSS_ENTROPY)
    fused_rules = parameterize(derive(fused.graph), ADAM)
    explicit_rules = parameterize(derive(explicit.graph), ADAM)
    same_rules(fused_rules, explicit_rules)


def test_sdpa_enable_gqa_broadcasts_unequal_key_value_ranks():
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.gain = nn.Parameter(torch.ones(()))

        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True) * self.gain

    example = lambda model: (torch.randn(2, 4, 5, model.width),  # noqa: E731
                             torch.randn(2, 1, 5, model.width),
                             torch.randn(1, 5, model.width))
    kwargs = {"widths": (8, 16), "layouts": {"q": "BFTF", "k": "BFTF", "v": "FTF"}}
    trace(Attention, example, **kwargs, objective=CROSS_ENTROPY)

    q, k, v = example(Attention(8))
    actual = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    expected = F.scaled_dot_product_attention(q, k.repeat_interleave(4, dim=-3),
                                              v.repeat_interleave(4, dim=-3))
    torch.testing.assert_close(actual, expected)


def test_sdpa_enable_gqa_rejects_nondivisible_heads_with_named_error():
    class Invalid(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

    example = lambda model: (torch.randn(2, 6, 5, 8), torch.randn(2, 4, 5, 8),  # noqa: E731
                             torch.randn(2, 4, 5, 8))
    with pytest.raises(FrontendError, match=(r"^scaled_dot_product_attention: scaled_dot_product_attention "
                                             r"enable_gqa requires query heads divisible by key/value heads, "
                                             r"got 6 and 4")):
        trace(Invalid, example, (8, 16), {name: "BFTF" for name in ("q", "k", "v")})


def test_gqa_head_validation_rejects_nondivisible_counts():
    with pytest.raises(FrontendError) as error:
        _validate_gqa_heads("fused_attention_1", 6, 4, 4)
    assert str(error.value) == ("fused_attention_1: scaled_dot_product_attention enable_gqa requires query heads "
                                "divisible by key/value heads, got 6 and 4")


def test_graph_dimension_errors_name_the_traced_node():
    class Mismatch(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.weight = nn.Parameter(torch.full((width,), 0.5))

        def forward(self, a, b, singleton):
            return torch.lerp(a * b, singleton, self.weight)

    example = lambda model: (torch.randn(2, model.width), torch.randn(2, model.width),  # noqa: E731
                             torch.randn(2, 1))
    with pytest.raises(FrontendError, match=r"^lerp: dims differ:"):
        trace(Mismatch, example, (8, 16), {name: "BF" for name in ("a", "b", "singleton")})


def test_llama_with_fixed_gqa_ratio_is_mup():
    """RMSNorm, RoPE (buffers, feature slicing, concatenation), SwiGLU, GQA with a fixed
    repetition factor: every projection gets the hidden rules. (GQA-muP's (1+sqrt r)/2 lr factor
    for K/V is a constant, below the engine's exponent resolution.)"""
    from tensor_engine.model_zoo.torch_models import Llama
    _, d, r = rules_for(lambda w: Llama(w, kv_heads=max(1, w // 32)), LLAMA_TOKENS, {"idx": "BT"})
    assert d.unresolved == [] and d.lazy() == {}
    for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
        rule = r[f"blocks.0.{name}.weight"]
        assert (rule.init_std, rule.lr) == (n("-1/2"), n(-1)), name


def test_llama_with_fixed_kv_heads_treats_k_and_v_like_readouts():
    """Fixed kv heads while query heads grow (repetition factor ~ width): K/V projections map width
    to a fixed size, so they get readout rules (init and lr 1/width). GQA-muP's formula with r ~ n
    would give n^-1/2 for both; see KNOWN_DISAGREEMENTS."""
    from tensor_engine.model_zoo.torch_models import Llama
    _, d, r = rules_for(Llama, LLAMA_TOKENS, {"idx": "BT"})
    assert d.unresolved == []
    assert all(read.what != "head-specific score part" for read in d.regimes())
    assert "aligned head change" not in {assumption.name for assumption in d.stated}
    for name in ("wk", "wv"):
        rule = r[f"blocks.0.{name}.weight"]
        assert (rule.init_std, rule.lr) == (n(-1), n(-1)), name


@copied
def gpt_stacks():
    """The traced GPT with its stacks declared, its derivation and rules, built once."""
    t = trace(lambda w: GPT(w, n_layer=1), TOKENS, (32, 64), {"idx": "BT"}, stacks={"h": "depth"})
    d = derive_for(t.graph, ADAM)
    return t, d, parameterize(d, ADAM)


def test_gpt_depth_from_plain_residual_code():
    """Plain x + f(x) residuals, stacks declared: the engine puts CompleteP's depth scaling on the
    branch output projections (init and lr x 1/L) instead of a branch multiplier the code lacks."""
    t, d, r = gpt_stacks()
    assert d.unresolved == []
    L = lambda p: Mono.of(depth=p)  # noqa: E731
    for name in ("h.0.c_proj.weight", "h.0.c_out.weight"):
        assert (r[name].init_std, r[name].lr) == (n("-1/2") + L(-1), n(-1) + L(-1)), name
    for name in ("h.0.c_attn.weight", "h.0.c_fc.weight"):
        assert (r[name].lr, r[name].eps) == (n(-1), n(-1) + L(-1)), name
    assert t.engine_name("h.7.c_fc.weight") == "h.0.c_fc.weight"


def test_depth_stacks_found_by_building_two_depths():
    """A depth axis traced at depths 1 and 2: the parameters the deeper build adds (h.1.*) are copies of the
    block h.0, so h is the stack; the same graph and rules as declaring stacks={"h": "depth"}."""
    declared, _, declared_rules = gpt_stacks()
    found = trace(lambda width, depth: GPT(width, n_layer=depth), TOKENS, None, {"idx": "BT"},
                  axes={"width": (32, 64), "depth": (1, 2)})
    assert found.stacks == {"h": "depth"} and found.bases == {"width": 32, "depth": 1}
    assert found.engine_name("h.7.c_fc.weight") == "h.0.c_fc.weight"
    rules = [declared_rules, parameterize(derive(found.graph), ADAM)]
    assert rules[0].keys() == rules[1].keys()
    same_rules(rules[1], rules[0])
    with pytest.raises(FrontendError, match="one block per stack"):
        trace(lambda width, depth: GPT(width, n_layer=depth), TOKENS, None, {"idx": "BT"},
              axes={"width": (32, 64), "depth": (2, 3)})


def test_param_groups_cover_every_block_of_a_deeper_model():
    t, _, r = gpt_stacks()
    model = GPT(32, n_layer=4)
    groups = {g["name"]: g for g in t.param_groups(model, r, {"width": 32, "depth": 4}, base_lr=1e-2, base_eps=1e-8,
                                                   base_betas=(0.9, 0.99), reference=t.bases, stock=True)}
    assert abs(groups["h.3.c_proj.weight"]["lr"] - 1e-2 / 4) < 1e-12
    assert groups["h.3.c_fc.weight"]["lr"] == 1e-2


class MaybeUnused(nn.Module):
    def __init__(self, width, extra=False, head_bias=True):
        super().__init__()
        self.fc = nn.Linear(16, width)
        self.head = nn.Linear(width, 4, bias=head_bias)
        if extra:
            self.extra = nn.Parameter(torch.randn(width))

    def forward(self, x):
        return self.head(torch.relu(self.fc(x)))


SETUPS = {
    "init_": lambda t, model, rules, scale: t.init_(model, rules, scale),
    "param_groups": lambda t, model, rules, scale: t.param_groups(model, rules, scale, 1e-2, 1e-8,
                                                                  base_betas=(0.9, 0.99), reference=t.bases,
                                                                  stock=True),
    "apply_multipliers": lambda t, model, rules, scale: t.apply_multipliers(model, rules, scale),
}


class FrozenUnread(MaybeUnused):
    def __init__(self, width, value):
        super().__init__(width)
        self.extra = nn.Parameter(torch.full((width,), value), requires_grad=False)


class TwoDims(nn.Module):
    def __init__(self, width, fan=32):
        super().__init__()
        self.fc = nn.Linear(fan, width, bias=False)

    def forward(self, x):
        return self.fc(x)


class SwappedLinear(nn.Module):
    """TwoDims' weight stored the other way round: (32, width) where the trace has (width, 32)."""
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, 32, bias=False)


class FloorHidden(nn.Module):
    """A hidden width the builder floors, as llama's int(8 * width / 3) does."""
    def __init__(self, width):
        super().__init__()
        hidden = int(8 * width / 3)
        self.up, self.down = nn.Linear(16, hidden), nn.Linear(hidden, 4)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


SCENARIOS = {
    "wrong_size": (lambda: MaybeUnused(1024), re.escape("fc.weight: (1024, 16) is not its shape at scale {'width': 128}"),
                   ValueError),
    "missing_parameter": (lambda: MaybeUnused(128, head_bias=False),
                          re.escape("the model has no parameter for engine parameters ['head.bias']"), ValueError),
    "unread_trainable": (lambda: MaybeUnused(128, extra=True), "extra: the traced forward never reads it",
                         FrontendError),
    "unread_frozen_nonzero": (lambda: FrozenUnread(128, 0.5), "extra: the traced forward never reads it",
                              FrontendError),
}


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("setup", SETUPS)
def test_setup_refuses_a_model_not_built_at_its_scale(setup, scenario):
    t = trace(MaybeUnused, lambda m: (torch.randn(4, 16),), (32, 64), {"x": "BF"})
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    build, message, error = SCENARIOS[scenario]
    with pytest.raises(error, match=message):
        SETUPS[setup](t, build(), rules, {"width": 128})


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_checks_a_mapped_parameter_at_its_stored_shape(setup):
    traced = trace(lambda width: ParameterOperation(width, "neg"), lambda m: (torch.randn(2, m.weight.shape[1]),),
                   (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    assert len(traced.graph.params["weight"].shape) == 1        # the graph reads one row of the (n, n) storage
    SETUPS[setup](traced, ParameterOperation(64, "neg"), rules, {"width": 64})
    with pytest.raises(ValueError, match=re.escape("weight: (32, 32) is not its shape at scale {'width': 64}")):
        SETUPS[setup](traced, ParameterOperation(32, "neg"), rules, {"width": 64})


class FrozenZeroBias(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(16, width)
        nn.init.zeros_(self.fc.bias)
        self.fc.bias.requires_grad_(False)

    def forward(self, x):
        return self.fc(x)


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_accepts_the_frozen_zero_the_trace_leaves_out(setup):
    t = trace(FrozenZeroBias, lambda m: (torch.randn(4, 16),), (32, 64), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert "fc.bias" not in t.graph.params
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    SETUPS[setup](t, FrozenZeroBias(128), rules, {"width": 128})


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_compares_each_dim_not_the_entries(setup):
    """Linear(64, 64) holds as many entries as the traced (128, 32) weight needs at width 128, in other dims."""
    t = trace(TwoDims, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    SETUPS[setup](t, TwoDims(128), rules, {"width": 128})
    with pytest.raises(ValueError, match=re.escape("fc.weight: (64, 64) is not its shape at scale {'width': 128}")):
        SETUPS[setup](t, TwoDims(64, fan=64), rules, {"width": 128})


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_refuses_a_weight_stored_the_other_way_round(setup):
    """Orientation drives the optimizer's side and rows and the init's matrix view: the same dims swapped are another
    model."""
    t = trace(TwoDims, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    with pytest.raises(ValueError, match=re.escape("fc.weight: (32, 128) is not its shape at scale {'width': 128}")):
        SETUPS[setup](t, SwappedLinear(128), rules, {"width": 128})


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_accepts_a_hidden_width_the_builder_floors(setup):
    """int(8 * width / 3) is 266 at width 100 where round(800 / 3) is 267: either rounding of the exact size is the
    model, a size further away is not."""
    t = trace(FloorHidden, lambda m: (torch.randn(4, 16),), (48, 96), {"x": "BF"})
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    for width in (64, 100, 130):
        SETUPS[setup](t, FloorHidden(width), rules, {"width": width})
    with pytest.raises(ValueError, match="is not its shape at scale"):
        SETUPS[setup](t, FloorHidden(104), rules, {"width": 100})


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_accepts_a_hidden_width_floored_at_the_base_too(setup):
    """int(8 * width / 3) is 85, 170, 341 at the traced widths 32, 64, 128: no multiple of 85 at 4x. Those sizes put
    the unrounded base in (85, 85.5), so 4x of it in (340, 342) and 8x in (680, 684); 344 (built at 129) is not."""
    t = trace(FloorHidden, lambda m: (torch.randn(4, 16),), (32, 64), {"x": "BF"})
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    for width in (128, 256):
        SETUPS[setup](t, FloorHidden(width), rules, {"width": width})
    with pytest.raises(ValueError, match="is not its shape at scale"):
        SETUPS[setup](t, FloorHidden(129), rules, {"width": 128})
    assert t.base_bounds[next(n for n, size in t.base_sizes.items() if size == 85)] == (85, 85.5)


class ConvHidden(nn.Module):
    """A convolution whose output channels the builder floors; ``swapped``: its in / out channels the other way round."""
    def __init__(self, width, swapped=False):
        super().__init__()
        hidden = int(8 * width / 3)
        self.conv = nn.Conv2d(*((hidden, 3) if swapped else (3, hidden)), 3)
        self.head = nn.Linear(hidden, 4)

    def forward(self, x):
        return self.head(self.conv(x).mean((2, 3)))


def _conv_trace():
    t = trace(ConvHidden, lambda m: (torch.randn(2, 3, 6, 6),), (48, 96), {"x": "BCHW"})
    return t, parameterize(derive_for(t.graph, ADAM), ADAM)


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_checks_convolution_storage_per_dim(setup):
    """The conv weight (out, in, kh, kw) is read as the graph's (out, in, kernel): its channels get the floor / ceil
    check of a plain weight, and the kernel dims must be the traced ones."""
    t, rules = _conv_trace()
    for width in (64, 100, 130):
        SETUPS[setup](t, ConvHidden(width), rules, {"width": width})
    with pytest.raises(ValueError, match="is not its shape at scale"):
        SETUPS[setup](t, ConvHidden(104), rules, {"width": 100})
    with pytest.raises(ValueError, match=re.escape("conv.weight: (3, 170, 3, 3) is not its shape at scale")):
        SETUPS[setup](t, ConvHidden(64, swapped=True), rules, {"width": 64})


@pytest.mark.parametrize("width", [64, 100, 130])
def test_orthogonal_init_follows_the_convolution_size_the_model_was_built_with(width):
    t, rules = _conv_trace()
    model = ConvHidden(width)
    t.init_(model, rules, {"width": width}, init_law="orthogonal")
    w = model.conv.weight.flatten(1)
    assert w.shape[0] == int(8 * width / 3)
    gram = w.T @ w            # tall: the orthogonal draw has orthogonal columns of one common norm
    assert torch.allclose(gram, gram.diag().mean() * torch.eye(w.shape[1]), atol=1e-5)


class GroupedConv(nn.Module):
    def __init__(self, width, groups=None):
        super().__init__()
        self.conv = nn.Conv2d(width, 2 * width, 3, groups=groups or width)
        self.head = nn.Linear(2 * width, 4)

    def forward(self, x):
        return self.head(self.conv(x).mean((2, 3)))


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_checks_grouped_convolution_channels_through_the_merged_storage(setup):
    """The stored out-channel dim is (groups x out per group): it is compared as that product, and the group count
    that splits it is the scaling one. Storage of the right entry count split differently across the dims, (64, 2)
    where (128, 1) is built, is refused (a total-entry comparison accepted it)."""
    t = trace(GroupedConv, lambda m: (torch.randn(2, m.conv.in_channels, 6, 6),), (16, 32), {"x": "BCHW"})
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    SETUPS[setup](t, GroupedConv(64), rules, {"width": 64})
    with pytest.raises(ValueError, match=re.escape("conv.weight: (128, 2, 3, 3) is not its shape at scale")):
        SETUPS[setup](t, GroupedConv(64, groups=32), rules, {"width": 64})
    resplit = GroupedConv(64)
    resplit.conv.weight = nn.Parameter(resplit.conv.weight.detach().reshape(64, 2, 3, 3))
    with pytest.raises(ValueError, match=re.escape("conv.weight: (64, 2, 3, 3) is not its shape at scale")):
        SETUPS[setup](t, resplit, rules, {"width": 64})


class PerBlockReadout(nn.Module):
    """A readout of width / 16 block means: its input dim has base size 1 at width 16 and scales."""
    def __init__(self, width, blocks=None):
        super().__init__()
        self.inp = nn.Linear(8, width)
        self.out = nn.Linear(blocks or width // 16, 4)

    def forward(self, x):
        h = self.inp(x)
        return self.out(h.view(h.shape[0], -1, 16).mean(-1))


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_checks_a_scaling_dim_whose_base_size_is_one(setup):
    """The readout's stored (4, 1) at base: the 1 is the scaling block count, so (4, 4) at width 64 is its shape and
    (4, 8) is not."""
    t = trace(PerBlockReadout, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    SETUPS[setup](t, PerBlockReadout(64), rules, {"width": 64})
    with pytest.raises(ValueError, match=re.escape("out.weight: (4, 8) is not its shape at scale")):
        SETUPS[setup](t, PerBlockReadout(64, blocks=8), rules, {"width": 64})


def test_codegen_accepts_a_hidden_width_the_builder_floors():
    from tensor_engine.codegen import generate

    t = trace(FloorHidden, lambda m: (torch.randn(4, 16),), (48, 96), {"x": "BF"})
    d = derive_for(t.graph, ADAM)
    rules = parameterize(d, ADAM)
    assert generate(t, FloorHidden(100), rules, {"width": 100}, 1e-3, 1e-8,
                    premises=coefficient_premises(d), base_betas=(0.9, 0.99), reference=t.bases).groups
    with pytest.raises(ValueError, match="is not its shape at scale"):
        generate(t, FloorHidden(104), rules, {"width": 100}, 1e-3, 1e-8,
                 premises=coefficient_premises(d), base_betas=(0.9, 0.99), reference=t.bases)


@pytest.mark.parametrize("width", [64, 100, 130])
def test_orthogonal_init_follows_the_size_the_model_was_built_with(width):
    """The matrix view of an orthogonal draw is the stored tensor's, not a rounded ``base * ratio``: at width 100 the
    floored hidden width is 266 where rounding gives 267."""
    from tensor_engine.codegen import generate

    t = trace(FloorHidden, lambda m: (torch.randn(4, 16),), (48, 96), {"x": "BF"})
    d = derive_for(t.graph, ADAM)
    rules = parameterize(d, ADAM)
    generated = generate(t, FloorHidden(width), rules, {"width": width}, 1e-3, 1e-8,
                         premises=coefficient_premises(d), init_law="orthogonal", base_betas=(0.9, 0.99),
                         reference=t.bases).load()
    for init in (lambda m: t.init_(m, rules, {"width": width}, init_law="orthogonal"), generated["init_"]):
        model = FloorHidden(width)
        init(model)
        for weight in (model.up.weight, model.down.weight):
            singular = torch.linalg.svdvals(weight)
            assert torch.allclose(singular, singular[0].expand_as(singular), rtol=1e-4)


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_refuses_a_stack_depth_other_than_its_scale(setup):
    t = trace(lambda w: GPT(w, n_layer=1), TOKENS, (32, 64), {"idx": "BT"}, stacks={"h": "depth"})
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    with pytest.raises(ValueError, match="stack 'h' has 4 blocks, not depth = 2"):
        SETUPS[setup](t, GPT(32, n_layer=4), rules, {"width": 32, "depth": 2})


def test_inputs_carry_their_encoding():
    t = trace(GPT, TOKENS, (32, 64), {"idx": "BT"}, objective=CROSS_ENTROPY)
    inputs = sorted(x.encoding for x in t.graph.tensors.values() if x.producer is None)
    assert inputs == ["one_hot", "position_index"]                     # wte(idx), wpe(torch.arange)
    # GraphModel has no spatial convolution executor; this test checks only the input encoding metadata.
    images = trace(lambda width: GroupedCNN(width, 2, 2),
                   lambda model: (torch.randn(2, model.conv.in_channels, 8, 8),),
                   (8, 16), {"x": "BCHW"}, objective=CROSS_ENTROPY)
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
def test_position_ids_keep_their_encoding_through_indexing(form):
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


def test_sdpa_softmax_mask_follows_is_causal_and_fixed_mask():
    masks = lambda t: {op.attrs["mask"] for op in t.graph.ops if op.kind == "softmax"}   # noqa: E731
    assert masks(trace(GPT, TOKENS, (32, 64), {"idx": "BT"})) == {"causal"}               # is_causal=True
    images = lambda m: (torch.randn(2, 3, 32, 32), torch.randn(2, 1))                      # noqa: E731
    # GraphModel does not execute HDiT's sliced-feature physical reshape.
    assert masks(trace(HDiT, images, (32, 64), {"x": "BCHW", "c_noise": "BF"},
                       check=False)) == {"none"}
    masked = trace(MaskedAttention, TOKENS, (32, 64), {"idx": "BT"})
    assert masks(masked) == {"causal"}

    class NearCausal(MaskedAttention):
        def __init__(self, width):
            super().__init__(width)
            self.mask[0, 1] = True

    with pytest.raises(FrontendError, match="fixed attention mask has no derivable visible-key scaling law"):
        trace(NearCausal, TOKENS, (32, 64), {"idx": "BT"})


@pytest.mark.parametrize("frontend", ["sdpa", "mha"])
@pytest.mark.parametrize("growing_window", [False, True])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float32])
@pytest.mark.parametrize("visibility", ["full", "causal", "sliding"])
def test_fixed_attention_masks_execute_at_changed_extents(frontend, growing_window, mask_dtype, visibility):
    if visibility != "sliding" and growing_window:
        pytest.skip("only sliding visibility has a window")

    def mask_value(allowed, true_means_visible):
        if mask_dtype == torch.bool:
            return allowed if true_means_visible else ~allowed
        return torch.zeros_like(allowed, dtype=mask_dtype).masked_fill(~allowed, float("-inf"))

    class SDPA(nn.Module):
        def __init__(self, width, query, key, window):
            super().__init__()
            self.q_proj = nn.Linear(width, width)
            self.k_proj = nn.Linear(width, width)
            self.v_proj = nn.Linear(width, width)
            self.query, self.key = query, key
            q = torch.arange(query)[:, None]
            k = torch.arange(key)[None, :]
            allowed = {"full": torch.ones(query, key, dtype=torch.bool),
                       "causal": k <= q,
                       "sliding": (k <= q) & (q - k < window)}[visibility]
            self.register_buffer("mask", mask_value(allowed, True)[None])

        def forward(self, query, memory):
            q = self.q_proj(query)
            k = self.k_proj(memory)
            v = self.v_proj(memory)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)

    class MHA(nn.Module):
        def __init__(self, width, query, key, window):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, batch_first=True)
            self.query, self.key = query, key
            q = torch.arange(query)[:, None]
            k = torch.arange(key)[None, :]
            allowed = {"full": torch.ones(query, key, dtype=torch.bool),
                       "causal": k <= q,
                       "sliding": (k <= q) & (q - k < window)}[visibility]
            self.register_buffer("mask", mask_value(allowed, False))

        def forward(self, query, memory):
            return self.attn(query, memory, memory, attn_mask=self.mask, need_weights=False)[0]

    model_type = SDPA if frontend == "sdpa" else MHA
    width = lambda model: model.q_proj.in_features if frontend == "sdpa" else model.attn.embed_dim  # noqa: E731
    example = lambda model: (torch.randn(2, model.query, width(model)),  # noqa: E731
                             torch.randn(2, model.key, width(model)))
    # every build (third builds too) has queries <= keys and a window below the queries
    axes = {"width": (8, 16), "query": (12, 24), "key": (48, 96)}
    if visibility == "causal":                      # causal rows need queries <= keys under one scaling law
        axes = {"width": (8, 16), "length": (3, 6)}
        build = lambda width, length: model_type(width, length, 2 * length, 2)  # noqa: E731
    elif growing_window:
        axes["window"] = (2, 4)
        build = model_type
    else:
        build = lambda width, query, key: model_type(width, query, key, 2)
    traced = trace(build, example, widths=None, axes=axes,
                   layouts={"query": "BTF", "memory": "BTF"}, objective=CROSS_ENTROPY)

    expected_keys = (Mono.of(window=1) if growing_window else
                     Mono.of(length=1) if visibility == "causal" else
                     Mono.of(key=1) if visibility == "full" else Mono())
    ops = {kind: next(op for op in traced.graph.ops if op.kind == kind)
           for kind in ("contract", "softmax", "attend")}
    if visibility == "sliding":
        ops["keymask"] = next(op for op in traced.graph.ops if op.kind == "keymask")
    for kind in ops:
        assert ops[kind].attrs["keys"] == expected_keys
    assert ops["softmax"].attrs["mask"] == ("causal" if visibility == "causal" else "none")
    if visibility == "sliding":
        count = ops["keymask"].attrs["count"]
        assert count.size == expected_keys if growing_window else count == 2
    if frontend == "sdpa":
        coefficients = derive(traced.graph)
        assert coefficients.forward[ops["softmax"].output.name] == -expected_keys
        assert coefficients.grad[ops["contract"].output.name].get("window") == -expected_keys.get("window")
        values = ops["attend"].inputs[1].name      # keys and values of one memory meet across the window
        assert coefficients.forward[ops["attend"].output.name] == coefficients.forward[values]

    configs = [{"width": 8, "query": 6, "key": 16},
               {"width": 16, "query": 12, "key": 32}]
    if visibility == "causal":
        configs = [{"width": 8, "length": 3}, {"width": 16, "length": 6}]
    if growing_window:
        configs[0]["window"], configs[1]["window"] = 2, 4
    for config in configs:
        model = build(**config)
        inputs = example(model)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios(config))


ATTENDING_ROUTES = ["sdpa_none", "sdpa_causal", "sdpa_window", "mha_none", "mha_causal", "mha_window"]


class AttendingRoute(nn.Module):
    """Cross-attention of ``query`` positions over ``key`` memory positions through SDPA or nn.MultiheadAttention,
    keeping the executed visibility (query, key) as a plain attribute for the test."""

    def __init__(self, route, width, query, key, window=2):
        super().__init__()
        self.route, self.width = route, width
        self.attn = nn.MultiheadAttention(width, 2, batch_first=True)
        q, k = torch.arange(query)[:, None], torch.arange(key)[None, :]
        self.visible = {"none": torch.ones(query, key, dtype=torch.bool), "causal": k <= q,
                        "window": (k <= q) & (q - k < window)}[route.split("_")[1]]
        self.register_buffer("mask", self.visible if route.startswith("sdpa") else ~self.visible)

    def forward(self, query, memory):
        if self.route == "sdpa_causal":
            return F.scaled_dot_product_attention(query, memory, memory, is_causal=True)
        if self.route == "sdpa_none":
            return F.scaled_dot_product_attention(query, memory, memory)
        if self.route == "sdpa_window":
            return F.scaled_dot_product_attention(query, memory, memory, attn_mask=self.mask)
        mask = None if self.route == "mha_none" else self.mask
        return self.attn(query, memory, memory, attn_mask=mask, need_weights=False)[0]


@pytest.mark.parametrize("route, growing_window", [(route, False) for route in ATTENDING_ROUTES]
                         + [(route, True) for route in ATTENDING_ROUTES if route.endswith("window")])
def test_traced_attention_records_the_queries_that_see_each_key(route, growing_window):
    """contract / softmax / attend (and a window's keymask) record the queries that see a key: the scaling of the
    executed visibility's largest column count, read here independently from each build's mask; it differs from the
    keys a query sees (cross-attention over a longer memory; a window shows a key to at most w queries)."""
    axes = {"width": (8, 16), "query": (12, 24), "key": (48, 96), **({"window": (2, 4)} if growing_window else {})}
    base = {axis: sizes[0] for axis, sizes in axes.items()}

    def largest_column(axis=None):
        config = base if axis is None else {**base, axis: axes[axis][1]}
        return int(AttendingRoute(route, **config).visible.sum(dim=0).max())

    expected = Mono.from_dict({axis: Fraction(math.log(largest_column(axis) / largest_column())
                                              / math.log(sizes[1] / sizes[0])).limit_denominator(16)
                               for axis, sizes in axes.items()})
    assert expected == {"none": Mono.of(query=1), "causal": Mono.of(query=1),
                        "window": Mono.of(window=1) if growing_window else Mono()}[route.split("_")[1]]
    example = lambda m: tuple(torch.randn(2, extent, m.width) for extent in m.visible.shape)  # noqa: E731
    traced = trace(lambda **config: AttendingRoute(route, **config), example, widths=None, axes=axes,
                   layouts={"query": "BTF", "memory": "BTF"}, objective=CROSS_ENTROPY)
    kinds = ("contract", "softmax", "attend") + (("keymask",) if route.endswith("window") else ())
    for kind in kinds:
        assert next(op for op in traced.graph.ops if op.kind == kind).attrs["queries"] == expected, kind


class WrittenCrossAttention(nn.Module):
    """softmax(q k^T) with dropout on the probabilities, times v, written out over ``query`` positions attending a
    ``key``-position memory."""

    def __init__(self, width, query=6, key=16):
        super().__init__()
        self.width, self.query, self.key = width, query, key
        self.q, self.k, self.v = (nn.Linear(width, width) for _ in range(3))
        self.drop = nn.Dropout(0.1)

    def forward(self, query, memory):
        probs = self.drop(F.softmax(self.q(query) @ self.k(memory).transpose(-2, -1) / math.sqrt(self.width), dim=-1))
        return probs @ self.v(memory)


def test_a_scale_between_a_key_mask_and_its_softmax_keeps_the_masks_counts():
    """q @ k^T -> a window of 2 -> * 0.5 -> F.softmax -> @ v over a growing sequence: the scale keeps the masked scores
    masked, so the softmax and attend read the window's fixed counts, not the sequence's."""

    class Scaled(nn.Module):
        def __init__(self, width, length):
            super().__init__()
            self.length = length
            self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))

        def forward(self, x):
            scores = keymask(self.q(x) @ self.k(x).transpose(-1, -2), "window", count=2) * 0.5
            return F.softmax(scores, dim=-1) @ self.v(x)

    traced = trace(Scaled, lambda m: (torch.randn(2, m.length, m.q.in_features),), widths=None,
                   axes={"width": (8, 16), "length": (4, 8)}, layouts={"x": "BTF"}, objective=CROSS_ENTROPY)
    for kind in ("softmax", "attend"):
        op = next(op for op in traced.graph.ops if op.kind == kind)
        assert (op.attrs["keys"], op.attrs["queries"]) == (Mono(), Mono()), kind


@pytest.mark.parametrize("grown", ["query", "key"])
def test_written_cross_attention_records_the_traced_pair_counts(grown):
    """Every query sees every key (the traced key extent), and the largest number of queries seeing a key is the
    query extent; each is recorded on the contract, softmax and attend from the traced extents alone."""
    axes = {"width": (8, 16), grown: (6, 12) if grown == "query" else (16, 32)}
    example = lambda m: tuple(torch.randn(2, extent, m.width) for extent in (m.query, m.key))  # noqa: E731
    traced = trace(lambda **config: WrittenCrossAttention(**config).train(), example, widths=None, axes=axes,
                   layouts={"query": "BTF", "memory": "BTF"}, objective=CROSS_ENTROPY)
    for kind in ("contract", "softmax", "attend"):
        op = next(op for op in traced.graph.ops if op.kind == kind and "keys" in op.attrs)
        assert (op.attrs["keys"], op.attrs["queries"]) == (Mono.of(key=1) if grown == "key" else Mono(),
                                                           Mono.of(query=1) if grown == "query" else Mono()), kind


def test_keys_regrouped_through_an_inferred_extent_keep_their_runtime_count():
    """A pair split off the positions and merged back (the inferred extent's lineage), not the traced length."""
    class Regrouped(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width, self.q = width, nn.Linear(8, width)

        def forward(self, x):
            h = self.q(x)
            keys = h.reshape(x.shape[0], x.shape[1] // 2, 2, self.width).reshape(x.shape[0], -1, self.width)
            return F.scaled_dot_product_attention(h, keys, keys)

    traced = trace(Regrouped, lambda _: (torch.randn(2, 8, 8),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    softmax = next(op for op in traced.graph.ops if op.kind == "softmax")
    assert softmax.attrs["position_count"] == ("mul", ("floordiv", ("input", "x", 1), 2), 2)


@pytest.mark.parametrize("spelling", ["flatten", "view"])
def test_fixed_grid_queries_attend_fixed_gathered_keys(spelling):
    """A pooled 7 x 7 grid's queries over 16 keys gathered by a fixed table: both counts fixed."""
    class Grid(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv, self.pool = nn.Conv2d(3, width, 3, padding=1), nn.AdaptiveAvgPool2d(7)
            self.q, self.k = nn.Linear(width, width), nn.Linear(width, width)
            self.register_buffer("index", torch.arange(0, 48, 3))

        def forward(self, x):
            grid = self.pool(self.conv(x))
            grid = (grid.flatten(2) if spelling == "flatten" else grid.view(*grid.shape[:2], -1)).transpose(1, 2)
            keys = self.k(grid[:, self.index])
            return F.scaled_dot_product_attention(self.q(grid), keys, keys)

    traced = trace(Grid, lambda _: (torch.randn(2, 3, 14, 14),), (8, 16), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    softmax = next(op for op in traced.graph.ops if op.kind == "softmax")
    assert (softmax.attrs["keys"], softmax.attrs["position_count"]) == (Mono(), 16)


def test_attention_masks_reject_missing_rules_precisely():
    class Mask(nn.Module):
        def __init__(self, width, kind):
            super().__init__()
            self.proj = nn.Linear(width, 3 * width)
            if kind == "irregular":
                value = torch.eye(5, dtype=torch.bool)
                value[0, 1] = True
            elif kind == "bias":
                value = torch.arange(25, dtype=torch.float32).reshape(5, 5) / 25
            else:
                value = None
            if value is not None:
                self.register_buffer("mask", value)
            self.kind = kind

        def forward(self, x):
            q, k, v = self.proj(x).chunk(3, dim=-1)
            mask = torch.tanh(q @ k.transpose(-1, -2)) if self.kind == "activations" else self.mask
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    example = lambda m: (torch.randn(2, 5, m.proj.in_features),)  # noqa: E731
    with pytest.raises(FrontendError, match="fixed attention mask has no derivable visible-key scaling law"):
        trace(lambda width: Mask(width, "irregular"), example, (8, 16), {"x": "BTF"})
    with pytest.raises(FrontendError, match="finite additive attention bias needs a fixed-table score rule"):
        trace(lambda width: Mask(width, "bias"), example, (8, 16), {"x": "BTF"})
    with pytest.raises(FrontendError) as error:
        trace(lambda width: Mask(width, "activations"), example, (8, 16), {"x": "BTF"})
    assert str(error.value) == ("scaled_dot_product_attention: an attention mask computed from activations is "
                                "data-dependent: it needs a visible-count law or a score-bias rule, and an exact "
                                "broadcast-gradient rule")


_SCORE_BIASES = ("learned_scale", "relu", "sigmoid", "real", "learned_baddbmm")


class _MaskedAttention(nn.Module):
    """Token attention whose scores are masked or biased by the runtime input ``mask`` in the style ``how``."""

    def __init__(self, width, how):
        super().__init__()
        self.how = how
        self.embed = nn.Embedding(16, width)
        self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.mha = nn.MultiheadAttention(width, 2, bias=False, batch_first=True)
        self.scale = nn.Parameter(torch.ones(()))
        self.rel = nn.Linear(4, 4)
        self.out = nn.Linear(width, 16, bias=False)

    def forward(self, tokens, mask):
        x = self.embed(tokens)
        if self.how == "mha":
            return self.out(self.mha(x, x, x, key_padding_mask=mask == 0, need_weights=False)[0])
        if self.how in _SCORE_BIASES:          # one head, scores biased by a runtime (batch, T, T) input
            q, k = self.q(x), self.k(x)
            if self.how == "learned_baddbmm":   # a learned map of the bias, added by the contraction
                scores = torch.baddbmm(self.rel(mask), q, k.transpose(1, 2))
            elif self.how == "learned_scale":   # a learned scale (an ALiBi-like slope)
                scores = q @ k.transpose(-1, -2) + mask * self.scale
            elif self.how == "relu":
                scores = F.relu(q @ k.transpose(-1, -2) + mask)
            elif self.how == "real":            # an attribute read that carries the values
                scores = q @ k.transpose(-1, -2) + mask.real
            else:
                scores = torch.sigmoid(q @ k.transpose(-1, -2) + mask)
            return self.out(scores.softmax(-1) @ self.v(x))
        batch, length, width = x.shape
        q, k, v = (p(x).view(batch, length, 2, width // 2).transpose(1, 2) for p in (self.q, self.k, self.v))
        scores = q @ k.transpose(-1, -2)
        visible = (tokens != 0 if self.how == "token_ids" else mask)[:, None, None, :].bool()
        bias = (1.0 - visible.float()) * -1e9
        if self.how in ("sdpa", "token_ids"):
            return self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=visible).transpose(1, 2).reshape(
                batch, length, width))
        if self.how == "square":
            return self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(
                batch, length, width))
        if self.how == "baddbmm":
            scores = torch.baddbmm(bias.expand(batch, 2, length, length).reshape(2 * batch, length, length),
                                   q.reshape(2 * batch, length, -1), k.reshape(2 * batch, length, -1).transpose(1, 2))
            y = scores.softmax(-1).bmm(v.reshape(2 * batch, length, -1)).view(batch, 2, length, -1)
            return self.out(y.transpose(1, 2).reshape(batch, length, width))
        if self.how == "masked_fill":
            scores = scores.masked_fill(~visible, float("-inf"))
        elif self.how == "positions":           # causal over runtime position ids
            scores = scores.masked_fill(mask[:, None, :, None] < mask[:, None, None, :], float("-inf"))
        elif self.how == "expand_as":
            scores = scores.masked_fill(~visible.expand_as(scores), float("-inf"))
        elif self.how == "where":
            scores = torch.where(visible, scores, float("-inf"))
        elif self.how == "type_as":             # only the mask's values reach the bias, not the scores'
            scores = scores + (1.0 - visible.type_as(scores)) * -1e9
        elif self.how == "sub":
            scores = scores - (1.0 - visible.float()) * 1e9
        elif self.how == "minimum":
            scores = torch.minimum(scores, bias)
        elif self.how == "scaled_after":
            scores = (scores + bias) * 0.5
        else:
            scores = (scores + bias).reshape(scores.shape)
        y = scores.softmax(-1) @ v
        return self.out(y.transpose(1, 2).reshape(batch, length, width))


@pytest.mark.parametrize("how, node, inputs", [
    ("sdpa", "scaled_dot_product_attention", ["mask"]),
    ("square", "scaled_dot_product_attention", ["mask"]),
    ("token_ids", "scaled_dot_product_attention", ["tokens"]),
    ("mha", "mha", ["mask"]),
    ("baddbmm", "baddbmm", ["mask"]),
    ("masked_fill", "masked_fill", ["mask"]),
    ("positions", "masked_fill", ["mask"]),
    ("expand_as", "masked_fill", ["mask"]),
    ("where", "where", ["mask"]),
    ("type_as", "add", ["mask"]),
    ("sub", "sub_2", ["mask"]),
    ("minimum", "minimum", ["mask"]),
    ("scaled_after", "add", ["mask"]),
    ("reshaped_after", "add", ["mask"]),
    ("learned_scale", "add", ["mask"]),
    ("relu", "add", ["mask"]),
    ("sigmoid", "add", ["mask"]),
    ("real", "add", ["mask"]),
    ("learned_baddbmm", "baddbmm", ["mask"]),
])
def test_runtime_attention_masks_reject_naming_their_input(how, node, inputs):
    """A mask or score bias computed from runtime inputs (a padding mask, runtime positions, a runtime bias scaled
    by a parameter) rejects before its construction is visited."""
    def example(_model):
        tokens = torch.randint(1, 16, (2, 4))
        tokens[1, 3] = 0
        if how == "square":
            return tokens, torch.ones(4, 4, dtype=torch.bool).tril()
        if how == "positions":
            return tokens, torch.arange(4).repeat(2, 1)
        if how in _SCORE_BIASES:
            return tokens, torch.randn(2, 4, 4)
        return tokens, (tokens != 0).long()

    layouts = {"tokens": "BT", "mask": "TT" if how == "square" else "BTT" if how in _SCORE_BIASES else "BT"}
    with pytest.raises(FrontendError) as error:
        trace(lambda width: _MaskedAttention(width, how), example, (8, 16), layouts)
    assert str(error.value) == f"{node}: {runtime_mask_reason(inputs)}"


def test_masks_not_computed_from_runtime_input_values_pass_the_check():
    """Masks from a runtime input's shape or a fixed buffer, runtime inputs that reach the scores only through the
    queries and keys or as a raw key, Q-K norms and softcapping are not runtime masks; a learned score bias gets its own
    rule's rejection."""
    class Attention(nn.Module):
        def __init__(self, width, how):
            super().__init__()
            self.how = how
            self.embed = nn.Embedding(16, width)
            self.proj = nn.Linear(width, 3 * width)
            self.register_buffer("causal", torch.ones(4, 4, dtype=torch.bool).tril())
            self.table = nn.Parameter(torch.zeros(4, 4))

        def forward(self, tokens, extra):
            q, k, v = self.proj(self.embed(tokens) + extra).chunk(3, dim=-1)
            if self.how == "shape":
                positions = torch.arange(tokens.shape[1])
                return F.scaled_dot_product_attention(q, k, v, attn_mask=positions[:, None] >= positions[None, :])
            if self.how == "buffer":
                return F.scaled_dot_product_attention(q, k, v, attn_mask=self.causal)
            if self.how == "qk_norm":
                q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            if self.how == "cross":             # the runtime input is the raw key; a key-dependent score term
                scores = q @ extra.transpose(-1, -2) + extra.sum(-1)[:, None, :]
            else:
                scores = q @ k.transpose(-1, -2)
            if self.how == "softcap":
                scores = torch.tanh(scores / 5.0) * 5.0
            return (scores + self.table if self.how == "table" else scores).softmax(-1) @ v

    example = lambda m: (torch.randint(0, 16, (2, 4)), torch.randn(2, 4, m.proj.in_features))  # noqa: E731
    layouts = {"tokens": "BT", "extra": "BTF"}
    for how, mask in (("shape", "causal"), ("buffer", "causal"), ("stream", "none"), ("qk_norm", "none"),
                      ("cross", "none"), ("softcap", "none")):
        traced = trace(lambda width: Attention(width, how), example, (8, 16), layouts, objective=CROSS_ENTROPY)
        assert next(op for op in traced.graph.ops if op.kind == "softmax").attrs["mask"] == mask
    traced = trace(lambda width: Attention(width, "table"), example, (8, 16), layouts,
                   objective=CROSS_ENTROPY)     # a learned score bias
    assert [op.kind for op in traced.graph.ops if op.kind in ("score_bias", "softmax")] == ["score_bias", "softmax"]


@pytest.mark.parametrize("how", ["raw", "mul", "add", "masked_fill"])
def test_runtime_inputs_mixed_into_a_raw_key_reject(how):
    """A runtime key the scores multiply as it is passes; another runtime input folded into it is a mask."""
    class RawKey(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(16, width)
            self.proj = nn.Linear(width, width)

        def forward(self, tokens, memory, gate):
            key = {"raw": lambda: memory, "mul": lambda: memory * gate, "add": lambda: memory + gate,
                   "masked_fill": lambda: memory.masked_fill(gate == 0, 0.0)}[how]()
            return (self.proj(self.embed(tokens)) @ key.transpose(-1, -2)).softmax(-1) @ memory

    example = lambda m: (torch.randint(0, 16, (2, 4)), torch.randn(2, 4, m.proj.in_features),  # noqa: E731
                         torch.ones(2, 4, m.proj.in_features))
    layouts = {"tokens": "BT", "memory": "BTF", "gate": "BTF"}
    if how == "raw":
        traced = trace(RawKey, example, (8, 16), layouts, objective=CROSS_ENTROPY)
        assert next(op for op in traced.graph.ops if op.kind == "softmax").attrs["mask"] == "none"
        return
    with pytest.raises(FrontendError) as error:
        trace(RawKey, example, (8, 16), layouts, objective=CROSS_ENTROPY)
    assert str(error.value) == (
        "matmul: an attention mask or score bias whose values depend on the runtime inputs 'gate', 'memory' cannot be "
        "shown the same for every sequence: it needs a stated law of its per-sequence visible keys or bias (their "
        "distribution sets the init-time attention moments and the unit-scaling, first-step and limit constants) and "
        "a runtime mask mode to execute it")


def test_exported_two_layer_attention_walks_across_layers():
    """Exported, linear layers are functions: plain attention traces, and a layer-2 score term computed from layer 1's
    output walks back through it to the raw input."""
    class TwoLayers(nn.Module):
        def __init__(self, width, biased):
            super().__init__()
            self.biased = biased
            self.qkv = nn.ModuleList(nn.Linear(width, 3 * width, bias=False) for _ in range(2))

        def forward(self, x):
            for layer, qkv in enumerate(self.qkv):
                q, k, v = qkv(x).chunk(3, dim=-1)
                scores = q @ k.transpose(-1, -2)
                if self.biased and layer == 1:
                    scores = scores + x.mean(-1)[:, None, :]
                x = x + scores.softmax(-1) @ v
            return x

    example = lambda m: (torch.randn(2, 4, m.qkv[0].in_features),)  # noqa: E731
    traced = trace(lambda width: TwoLayers(width, False), example, (8, 16), {"x": "BTF"}, use_export=True,
                   objective=CROSS_ENTROPY)
    assert [op.attrs["mask"] for op in traced.graph.ops if op.kind == "softmax"] == ["none", "none"]
    with pytest.raises(FrontendError) as error:
        trace(lambda width: TwoLayers(width, True), example, (8, 16), {"x": "BTF"}, use_export=True,
              objective=CROSS_ENTROPY)
    assert str(error.value) == f"x_value: {runtime_mask_reason(['x'])}"


class LastToken(nn.Module):
    """A projection of token embeddings read at an integer input's values (each sequence's last token)."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(10, width)
        self.proj = nn.Linear(width, width)

    def forward(self, tokens, lengths):
        h = self.proj(self.embed(tokens))
        return h[torch.arange(h.shape[0]), lengths]


def test_gather_with_index_tensors_rejects_precisely():
    example = lambda _m: (torch.randint(0, 10, (2, 5)), torch.tensor([4, 2]))  # noqa: E731
    with pytest.raises(FrontendError) as error:
        trace(LastToken, example, (8, 16), {"tokens": "BT", "lengths": "B"})
    assert str(error.value) == ("getitem_1: getitem at an integer input's values is a data-dependent gather or scatter "
                                "(e.g. message passing over an edge-list input), which no primitive models")


CAUSAL_ROWS = "causal attention needs queries <= keys under one shared scaling law"
CAUSAL_ROUTES = ["sdpa_flag", "sdpa_mask", "mha_flag", "mha_mask"]


class CausalRoute(nn.Module):
    def __init__(self, route, width, query, key):
        super().__init__()
        self.route = route
        self.width = width
        self.attn = nn.MultiheadAttention(width, 2, batch_first=True)
        allowed = torch.arange(key)[None, :] <= torch.arange(query)[:, None]
        # MHA needs a mask alongside its flag; an all-visible one leaves the flag as the only causal source
        self.register_buffer("mask", allowed if route == "sdpa_mask" else ~allowed & (route == "mha_mask"))

    def forward(self, query, memory):
        if self.route.startswith("mha"):
            flag = self.route == "mha_flag"
            return self.attn(query, memory, memory, attn_mask=self.mask, is_causal=flag, need_weights=False)[0]
        if self.route == "sdpa_flag":
            return F.scaled_dot_product_attention(query, memory, memory, is_causal=True)
        return F.scaled_dot_product_attention(query, memory, memory, attn_mask=self.mask)


def _causal_example(m):
    return torch.randn(2, m.mask.shape[0], m.width), torch.randn(2, m.mask.shape[1], m.width)


@pytest.mark.parametrize("route", CAUSAL_ROUTES)
def test_rectangular_causal_attention_executes_with_shared_scaling_law(route):
    build = lambda width, length: CausalRoute(route, width, 3 * length, 5 * length)  # noqa: E731
    traced = trace(build, _causal_example, widths=None, axes={"width": (8, 16), "length": (1, 2)},
                   layouts={"query": "BTF", "memory": "BTF"}, objective=CROSS_ENTROPY)
    softmax = next(op for op in traced.graph.ops if op.kind == "softmax")
    assert softmax.attrs["mask"] == "causal"
    assert softmax.attrs["keys"] == Mono.of(length=1)
    for config in ({"width": 8, "length": 1}, {"width": 16, "length": 2}):
        model = build(**config)
        inputs = _causal_example(model)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios(config))


@pytest.mark.parametrize("route", CAUSAL_ROUTES)
@pytest.mark.parametrize("case", ["more_queries_shared_law", "queries_le_keys_independent_laws"])
def test_causal_attention_traces_saturated_and_independently_scaled_rows(route, case):
    if case == "more_queries_shared_law":
        build, axes = lambda width, length: CausalRoute(route, width, 5 * length, 3 * length), {"length": (1, 2)}  # noqa: E731
    else:
        build, axes = lambda width, query, key: CausalRoute(route, width, query, key), {"query": (3, 6), "key": (10, 20)}  # noqa: E731
    traced = trace(build, _causal_example, widths=None, axes={"width": (8, 16), **axes},
                   layouts={"query": "BTF", "memory": "BTF"}, objective=CROSS_ENTROPY)
    softmax = next(op for op in traced.graph.ops if op.kind == "softmax")
    assert softmax.attrs["mask"] == "causal"


class ProjectedCausal(nn.Module):
    """Causal attention over projected inputs, its values of no bias (a random value bias is a mean every position
    shares: a coherent average, whose first-step constant refuses)."""
    value_bias = False

    def __init__(self, width, length):
        super().__init__()
        self.width, self.length = width, length
        self.q, self.k = (nn.Linear(width, width) for _ in range(2))
        self.v = nn.Linear(width, width, bias=self.value_bias)
        self.head = nn.Linear(width, 5)

    def forward(self, query, memory, values):
        attended = F.scaled_dot_product_attention(self.q(query), self.k(memory), self.v(values), is_causal=True)
        return self.head(attended)


class BiasedValuesCausal(ProjectedCausal):
    value_bias = True


class SharedProjectedCausal(ProjectedCausal):
    def forward(self, query, memory):
        return super().forward(query, memory, memory)


def _projected_causal_model(query, key, own_values=True, build=None):
    """`ProjectedCausal` traced with ``query * length`` queries over ``key * length`` keys (``own_values``: values of an
    input of their own; keys and values of one input meet across the keys, which the init moment carries through the
    values' position correlation and the first-step constant does not read)."""
    from tensor_engine.torch_model import GraphModel, Shape

    def example(m):
        inputs = (torch.randn(2, query * m.length, m.width), torch.randn(2, key * m.length, m.width))
        return inputs + ((torch.randn(2, key * m.length, m.width),) if own_values else ())
    layouts = {"query": "BTF", "memory": "BTF"} | ({"values": "BTF"} if own_values else {})
    traced = trace(build or (ProjectedCausal if own_values else SharedProjectedCausal), example, widths=None,
                   axes={"width": (8, 16), "length": (1, 2)}, layouts=layouts, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    shape = Shape(base, traced.ratios({"width": 8, "length": 1}), {})
    return GraphModel(traced.graph, derivation, parameterize(derivation, ADAM), shape)


@pytest.mark.parametrize("queries,keys", [(3, 5), (5, 3)])
def test_rectangular_causal_attention_has_first_step_constants(queries, keys):
    """Top-left aligned causal visibility over unequal extents: finite constants, the key and value gradients on the
    source axis and the query gradient on the queries'; keys no query sees (more keys than queries) get exactly none. The
    executed checks are in `tests/test_attention_mask_signals.py`."""
    import numpy as np

    from tensor_engine.primitives.softmax import SCORE_ROWS
    from tensor_engine.step_constants import step_constants

    result = step_constants(_projected_causal_model(queries, keys), ADAM, batch=2, seq_len=queries, betas=DEFAULT_BETAS)
    assert SCORE_ROWS in result.stated
    unseen = np.arange(keys) >= queries
    for name, extent in (("q.weight", queries), ("k.weight", keys), ("v.weight", keys)):
        delta = result.params[(name, 0)].law.delta
        assert delta.positions == extent and np.isfinite(delta.uses.within).all(), name
        if extent == keys:
            assert (delta.uses.within[unseen] == 0).all() and (delta.uses.within[:, unseen] == 0).all(), name
            assert not (np.diag(delta.uses.within)[~unseen] == 0).any(), name


def test_projected_causal_constants_refuse_values_of_the_keys_input():
    """The switch above: values of the keys' memory meet them across the keys. attend's init moment carries that through
    the values' position correlation (`Dependence.across_moment`), so it predicts as for values of their own; the
    first-step constant does not read it, so it refuses; values of an input of their own proceed."""
    from tensor_engine.step_constants import step_constants

    meeting = ("scaled_dot_product_attention: attend reads scaled_dot_product_attention_probs and v.weight as "
               "uncorrelated across positions at init, but both read 'memory': the products of their covariances "
               "across positions do not cancel, averaged over a count growing along length: read as a coherent (LLN) "
               "sum whose size, the operands' cross moment, is a statistic of the data and init laws: its first-step "
               "constant has no rule for correlated operands")
    shared, own = _projected_causal_model(3, 5, own_values=False), _projected_causal_model(3, 5)
    attend = next(op.output.name for op in shared.graph.ops if op.kind == "attend")
    assert shared.predicted_rms(3)[attend] == pytest.approx(own.predicted_rms(3)[attend])
    with pytest.raises(DerivationError, match=f"^{re.escape(meeting)}$"):
        step_constants(shared, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS)
    assert step_constants(own, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS).params
    biased = _projected_causal_model(3, 5, build=BiasedValuesCausal)
    with pytest.raises(DerivationError, match="v.bias.*share a mean.*first-step constant has no rule"):
        step_constants(biased, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS)


def test_causal_cross_attention_prediction_ignores_keys_beyond_the_queries():
    def attend_rms(keys):
        model = _projected_causal_model(3, keys)
        attend = next(op for op in model.graph.ops if op.kind == "attend")
        return model.predicted_rms(3, with_rho=True)[attend.output.name]
    assert attend_rms(5)[0] == pytest.approx(attend_rms(3)[0])


class WindowRoute(nn.Module):
    """sdpa with a sliding-window mask of ``window`` over ``query`` x ``key`` positions."""

    def __init__(self, width, query, key, window=2):
        super().__init__()
        self.width = width
        self.proj, self.value = nn.Linear(width, width), nn.Linear(width, width)
        rows, cols = torch.arange(query)[:, None], torch.arange(key)[None, :]
        self.register_buffer("mask", (cols <= rows) & (rows - cols < window))

    def forward(self, query, memory):
        # values projected apart from the keys: the predictions read attention weights independent of the values
        return F.scaled_dot_product_attention(self.proj(query), memory, self.value(memory), attn_mask=self.mask)


def _window_example(m):
    return torch.randn(2, m.mask.shape[0], m.width), torch.randn(2, m.mask.shape[1], m.width)


def _window_trace(build, axes):
    return trace(build, _window_example, widths=None, axes={"width": (8, 16), **axes},
                 layouts={"query": "BTF", "memory": "BTF"}, objective=CROSS_ENTROPY)


def test_window_attention_rejects_an_empty_row_in_a_later_build():
    with pytest.raises(FrontendError, match="query row 9 with no visible source key"):
        _window_trace(lambda width, length: WindowRoute(width, 5 * length, 4 * length), {"length": (1, 2)})


def test_window_attention_rejects_an_empty_late_query_row():
    with pytest.raises(FrontendError, match="query row 5 with no visible source key"):
        _window_trace(lambda width, length: WindowRoute(width, 6 * length, 4 * length), {"length": (1, 2)})


def test_window_attention_rejects_a_fixed_key_extent_under_growing_queries():
    with pytest.raises(FrontendError, match="sliding-window mask over a fixed key extent"):
        _window_trace(lambda width, length: WindowRoute(width, 3 * length, 12), {"length": (1, 2)})


def test_window_cross_attention_prediction_is_driven_by_the_keymask_count():
    from tensor_engine.torch_model import GraphModel, Shape

    def predicted(keys, window=2):
        traced = _window_trace(lambda width, length: WindowRoute(width, 3 * length, keys * length, window),
                               {"length": (1, 2)})
        derivation = derive_for(traced.graph, ADAM)
        base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
        model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                           Shape(base, traced.ratios({"width": 8, "length": 1}), {}))
        attend = next(op for op in traced.graph.ops if op.kind == "attend")
        return {"attend": model.predicted_rms(3, with_rho=True)[attend.output.name]}
    cross, square, narrower = predicted(5), predicted(3), predicted(5, window=1)
    assert cross["attend"][0] == pytest.approx(square["attend"][0])
    assert narrower["attend"][0][0] != pytest.approx(cross["attend"][0][0])


def test_window_attention_has_first_step_constants():
    """The executed checks are in `tests/test_attention_mask_signals.py`."""
    from tensor_engine.primitives.softmax import SCORE_ROWS
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape

    traced = _window_trace(lambda width, length: WindowRoute(width, 3 * length, 3 * length), {"length": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, traced.ratios({"width": 8, "length": 1}), {}))
    result = step_constants(model, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS)
    assert SCORE_ROWS in result.stated
    delta = result.params[("proj.weight", 0)].law.delta
    within = delta.uses.within
    assert delta.positions == 3 and np.isfinite(within).all()
    # query 0 sees one key: its softmax row is constant, so no gradient reaches it (without the mask it would)
    assert not within[0].any()
    assert (np.diag(within)[1:] > 0).all()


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


class ModuleSoftmaxAttention(ManualAttention):
    """ManualAttention with its softmax an nn.Softmax module (timm's Swin, many vision attentions)."""

    def __init__(self, width: int):
        super().__init__(width)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, idx):
        q, k, v = self.qkv(self.emb(idx)).chunk(3, dim=-1)
        return self.head(self.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])) @ v)


@pytest.mark.parametrize(("functional", "module", "example", "layout"), (
    (ManualAttention, ModuleSoftmaxAttention, TOKENS, {"idx": "BT"}),
    (lambda w: Elementwise(w, lambda h: F.softmax(h, dim=-1)), lambda w: Elementwise(w, nn.Softmax(dim=-1)),
     lambda m: (torch.randn(4, 32),), {"x": "BF"})))
def test_an_nn_softmax_module_traces_as_the_softmax_at_its_dim(functional, module, example, layout):
    """nn.Softmax(dim) is F.softmax at that dim: over keys (attention) or over features, the same ops and rules."""
    traced = [trace(build, example, (32, 64), layout) for build in (functional, module)]
    assert [(op.kind, op.attrs) for op in traced[0].graph.ops] == [(op.kind, op.attrs) for op in traced[1].graph.ops]
    assert format_table(parameterize(derive(traced[0].graph), ADAM)) == \
        format_table(parameterize(derive(traced[1].graph), ADAM))


def test_an_nn_softmax_module_without_a_dim_is_refused():
    with pytest.raises(FrontendError, match="softmax without an explicit dim"):
        trace(lambda w: Elementwise(w, nn.Softmax()), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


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
        assert d.unresolved == [] and d.lazy() == {}
        r = parameterize(d, ADAM)
        assert all((r[k].init_std, r[k].lr) == (reference[k].init_std, reference[k].lr) for k in reference), fn
    with pytest.raises(FrontendError, match="log"):
        trace(lambda w: Elementwise(w, torch.log), example, (32, 64), {"x": "BF"})


def _ranges(d) -> set:
    """The on-range activations' stated input premises in ``d``, with the data premises they rest on."""
    return {s for s in d.stated if s.name.startswith(("bounded input range", "sub-Gaussian input",
                                                      "bounded data"))}


EXP_CLAIMS = range_claims("exp")


class Hidden(Elementwise):
    """fn reads a linear map over a growing fan-in of a bounded input (tanh of the first layer)."""
    def __init__(self, width: int, fn):
        super().__init__(width, fn)
        self.mid = nn.Linear(width, width)

    def forward(self, x):
        return self.head(self.fn(self.mid(torch.tanh(self.fc(x)))))


def test_exp_abs_and_integer_powers_trace_through_their_rules():
    """exp and abs trace to their activations; x ** k, pow(x, k) and square for a literal integer k >= 1 trace as the
    product of k copies (`mul`, x ** 1 as x itself). Each derives. exp reads a linear map of a bounded input, whose
    entries the graph does not bound but derives sub-Gaussian at init: its derivation states that law at the op, not a
    range, and no data premise (the dense input reaches it only through a tanh)."""
    example = lambda m: (torch.randn(4, 32),)  # noqa: E731
    cases = ((torch.exp, ["act"]), (lambda x: x.exp(), ["act"]), (torch.abs, ["act"]), (lambda x: x.abs(), ["act"]),
             (abs, ["act"]), (torch.absolute, ["act"]),
             (lambda x: x ** 2, ["mul"]), (lambda x: x.pow(3), ["mul", "mul"]), (lambda x: torch.pow(x, 2.0), ["mul"]),
             (torch.square, ["mul"]), (lambda x: x ** 1, []))
    for fn, kinds in cases:
        t = trace(lambda w: Hidden(w, fn), example, (32, 64), {"x": "BF"})
        ops = [op for op in t.graph.ops if op.kind in ("act", "mul") and op.attrs.get("fn") != "tanh"]
        assert [op.kind for op in ops] == kinds, fn
        assert all(op.inputs[1] is ops[0].inputs[0] for op in ops if op.kind == "mul"), fn
        d = derive(t.graph)
        assert d.unresolved == [], fn
        exps = [op.output.name for op in ops if op.kind == "act" and op.attrs["fn"] == "exp"]
        assert _ranges(d) == {subgaussian_input(name, "exp", EXP_CLAIMS) for name in exps}, fn


def test_a_literal_one_multiplied_or_divided_traces_as_no_op():
    """x * 1 and x / 1 are exact no-ops (`_Builder.multiply`), as x + 0 (`add_constant`): no scale op is traced."""
    example = lambda m: (torch.randn(4, 32),)  # noqa: E731
    for fn in (lambda x: x * 1, lambda x: 1.0 * x, lambda x: x / 1, lambda x: x + 0):
        t = trace(lambda w: Hidden(w, fn), example, (32, 64), {"x": "BF"})
        assert [op.kind for op in t.graph.ops if op.kind in ("scale", "offset", "mul")] == []
    doubled = trace(lambda w: Hidden(w, lambda x: x * 2), example, (32, 64), {"x": "BF"})
    assert [op.kind for op in doubled.graph.ops if op.kind in ("scale", "offset", "mul")] == ["scale"]


class Bounded(nn.Module):
    def __init__(self, width: int, fn):
        super().__init__()
        self.fn, self.fc, self.mid, self.head = fn, nn.Linear(32, width), nn.Linear(width, width), nn.Linear(width, 10)
        self.pre = nn.Linear(width, width)

    def forward(self, x):
        h = self.pre(torch.tanh(self.fc(x)))      # a linear map of a bounded input: sub-Gaussian at init
        return self.head(self.mid(self.fn(h, torch.tanh(h))))


@pytest.mark.parametrize(("fn", "bounded"), (
    (lambda h, t: torch.exp(t), True), (lambda h, t: torch.exp(t * t + torch.sigmoid(h) + 1), True),
    (lambda h, t: torch.exp(torch.exp(t)), True), (lambda h, t: torch.exp(h), False),
    (lambda h, t: torch.exp(t + h), False), (lambda h, t: torch.exp(t * h), False)))
def test_exp_states_a_bounded_range_only_where_the_graph_bounds_its_input(fn, bounded):
    """Per exp op, from the graph's structure (`primitives.base.entry_tail`): where every path into its input passes a
    capped activation (tanh, sigmoid) through products and sums, its derivation states the bounded input range at that
    op; where one reads a linear map of a bounded input (sub-Gaussian at init), through a sum or a bounded factor, that
    law."""
    t = trace(lambda w: Bounded(w, fn), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    d = derive(t.graph)
    assert d.unresolved == []
    exps = [op.output.name for op in t.graph.ops if op.kind == "act" and op.attrs["fn"] == "exp"]
    assert exps and _ranges(d) == {(bounded_input_range if bounded else subgaussian_input)(name, "exp", EXP_CLAIMS)
                                   for name in exps}


class Loaded(Bounded):
    def __init__(self, width: int, fn):
        super().__init__(width, fn)
        self.register_buffer("noise", torch.randn(width))

    def forward(self, x):
        h = self.pre(torch.tanh(self.fc(x)))
        return self.head(self.mid(self.fn(self, h, torch.tanh(h))))


@pytest.mark.parametrize("fn", (lambda m, h, t: torch.exp(torch.exp(h)), lambda m, h, t: torch.exp(h * h),
                                lambda m, h, t: torch.exp(t + m.noise), lambda m, h, t: torch.exp(m.mid(torch.exp(h)))))
def test_exp_of_an_input_neither_bounded_nor_sub_gaussian_is_refused(fn):
    """exp of a lognormal-like entry (E e^(2 e^h) is infinite), of a product of two Gaussian ones (E e^(2 h^2) is
    infinite once Var h >= 1/4), of a buffer loaded per width (its largest entry grows with it) or of a linear map of a
    lognormal-like entry (given it Gaussian, unconditionally a mixture of lognormal variance) has no premise its rules
    hold under: refused, never given one the graph contradicts."""
    with pytest.raises(FrontendError, match="derives neither a bounded range nor a sub-Gaussian law at init"):
        trace(lambda w: Loaded(w, fn), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


def test_exp_of_a_fixed_fan_in_linear_map_of_dense_data_rests_on_bounded_data():
    """A linear map over a fixed fan-in of a dense input is sub-Gaussian at init only of bounded data: exp of it states
    the sub-Gaussian input and the bounded data premise (`assumptions.bounded_data`, labelled by the input)."""
    t = trace(lambda w: Elementwise(w, torch.exp), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    (name,) = [op.output.name for op in t.graph.ops if op.attrs.get("fn") == "exp"]
    assert _ranges(derive(t.graph)) == {subgaussian_input(name, "exp", EXP_CLAIMS), bounded_data("x")}


class Projected(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.register_buffer("B", torch.randn(32, width))
        self.head = nn.Linear(width, 10)

    def forward(self, x):
        return self.head(torch.exp(x.detach() @ self.B))


def test_exp_of_a_fixed_projection_of_dense_data_is_refused():
    """x @ B for a buffer B becomes a new dense input the frontend made, not data (`graph.INPUT_ORIGINS`): a random or
    loaded buffer's entries grow with the scale, so no tail is derived and no bounded data premise covers it."""
    with pytest.raises(FrontendError, match="derives neither a bounded range nor a sub-Gaussian law at init for its "
                                            "input matmul"):
        trace(Projected, lambda m: (torch.rand(4, 32),), (32, 64), {"x": "BF"})


class OnInput(Elementwise):
    def forward(self, x):
        return self.head(self.fc(self.fn(x)))


@pytest.mark.parametrize(("fn", "data"), ((torch.exp, True), (lambda x: torch.exp(torch.tanh(x)), False)))
def test_exp_of_dense_data_states_its_data_premise_only_where_it_rests_on_it(fn, data):
    """exp of the dense input itself reads its stated bounded range (`assumptions.bounded_data`, labelled by the
    input); through a tanh the range is bounded whatever the data and no data premise is stated."""
    t = trace(lambda w: OnInput(w, fn), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    d = derive(t.graph)
    assert d.unresolved == []
    (name,) = [op.output.name for op in t.graph.ops if op.attrs.get("fn") == "exp"]
    premise = bounded_input_range(name, "exp", EXP_CLAIMS)
    assert _ranges(d) == ({premise, bounded_data("x")} if data else {premise})


class Decayed(nn.Module):
    """``fn(self, h)`` of a linear map h of a normalised input (no entry tail derived), with GDN's per-head A_log
    (log U(1, 16), a random init) and a bias of ones."""
    def __init__(self, width: int, fn):
        super().__init__()
        self.fn, self.fc, self.head = fn, nn.Linear(32, width, bias=False), nn.Linear(width, 10)
        self.a_log = nn.Parameter(torch.empty(width).uniform_(1, 16).log())
        self.bias = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return self.head(self.fn(self, self.fc(F.rms_norm(x, (32,))) + self.bias))


NONPOSITIVE_EXPS = {
    "negated softplus": lambda m, h: torch.exp(-F.softplus(h)),
    "regrouped": lambda m, h: torch.exp((-F.softplus(h)).reshape(h.shape[0], 2, -1).flatten(1)),
    "GDN decay": lambda m, h: torch.exp(-torch.exp(m.a_log) * F.softplus(h)),
    "negative multiple": lambda m, h: torch.exp(F.softplus(h) * -2.0),
    "negated product": lambda m, h: torch.exp(-(F.softplus(h) * torch.sigmoid(h))),
    "shifted sum": lambda m, h: torch.exp(-F.relu(h) - torch.exp(m.a_log) * F.softplus(h) - 1.0),
}


@pytest.mark.parametrize("fn", NONPOSITIVE_EXPS.values(), ids=NONPOSITIVE_EXPS.keys())
def test_exp_of_an_input_kept_nonpositive_reads_its_claims_there(fn):
    """exp of an input the graph keeps <= 0 at every step (`base.entry_ceiling`: a negated or negatively scaled
    nonnegative activation, a gain through a parameter map of sign -1 such as -exp(A_log), products, sums and
    nonpositive offsets of such) is read on (-inf, 0] (`assumptions.nonpositive_input`, no range or data premise): its
    output lies in (0, 1], capped at every step and bounded at init, ahead of any sub-Gaussian law its input has."""
    t = trace(lambda w: Decayed(w, fn), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    (op,) = [op for op in t.graph.ops if op.attrs.get("fn") == "exp"]
    assert entry_ceiling(op.inputs[0]) == NONPOSITIVE and nonpositive_read(op)
    assert capped(op.output) and entry_tail(op.output).law == BOUNDED and entry_floor(op.output) == NONNEGATIVE
    d = derive(t.graph)
    assert d.unresolved == []
    assert _ranges(d) == set()
    assert nonpositive_input(op.output.name, "exp", nonpositive_claims("exp")) in d.stated


@pytest.mark.parametrize("fn", (lambda m, h: torch.exp(torch.exp(m.a_log) * F.softplus(h)),
                                lambda m, h: torch.exp(-torch.exp(m.a_log) * h),
                                lambda m, h: torch.exp(-(F.softplus(h) * h))))
def test_exp_of_an_input_not_kept_nonpositive_is_refused(fn):
    """No ceiling is derived for a positive gain of a nonnegative input, a negative gain of an unsigned one or a
    product with an unsigned factor: with no derived tail either, refused."""
    with pytest.raises(FrontendError, match="derives neither a bounded range nor a sub-Gaussian law at init"):
        trace(lambda w: Decayed(w, fn), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


def test_a_positive_offset_of_a_nonpositive_input_keeps_no_ceiling():
    """exp(1 - softplus(h)) derives no ceiling, so exp reads its input's sub-Gaussian law instead."""
    t = trace(lambda w: Decayed(w, lambda m, h: torch.exp(-F.softplus(h) + 1.0)), lambda m: (torch.randn(4, 32),),
              (32, 64), {"x": "BF"})
    (op,) = [op for op in t.graph.ops if op.attrs.get("fn") == "exp"]
    assert entry_ceiling(op.inputs[0]) is None and input_regime("exp", op.inputs[0]) == SUBGAUSSIAN_LAW


def test_gated_deltanet_decay_is_bounded_by_its_composition():
    """GDN's exp(-e^A softplus(a)) with A_log = log U(1, 16) traces as softplus, a gain through the parameter map
    -exp(A_log) (sign -1, a bounded random init: `frontend.BOUNDED_PARAMETER_MAP`) and exp read on a nonpositive input:
    capped and bounded like `bounded_decay`, floored at 0 rather than at e^-5, and with no float32 contraction gap
    (it reaches 1 as softplus -> 0), which a delta rule's decay horizon reads (`DeltaRule._decay_issues`)."""
    decays = {"GDN": NONPOSITIVE_EXPS["GDN decay"], "bounded_decay": lambda m, h: bounded_decay(h)}
    traced = {name: trace(lambda w: Decayed(w, fn), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
              for name, fn in decays.items()}
    gdn, stand_in = ({op.attrs["fn"]: op for op in t.graph.ops if op.kind == "act"} for t in traced.values())
    (gain,) = [op for op in traced["GDN"].graph.ops if op.kind == "gain"]
    assert gain.param.name == "a_log" and gain.attrs["parameter_map"].sign == -1
    assert gain.inputs[0] is gdn["softplus"].output and gdn["exp"].inputs[0] is gain.output
    assert traced["GDN"].graph.fixed_inits == {"a_log"}
    assert "regular map of a bounded parameter" in [s.name for s in traced["GDN"].graph.stated]
    for op in (gdn["exp"], stand_in["bounded_decay"]):
        assert capped(op.output) and entry_tail(op.output).law == BOUNDED
    assert (entry_floor(gdn["exp"].output), entry_floor(stand_in["bounded_decay"].output)) == (NONNEGATIVE, POSITIVE)
    assert of(gdn["exp"]).contraction_certificate(gdn["exp"]) is None
    assert of(stand_in["bounded_decay"]).contraction_certificate(stand_in["bounded_decay"]) is not None


@pytest.mark.parametrize(("fn", "sign"), (
    (lambda w: torch.exp(w), 1), (lambda w: -torch.exp(w), -1), (lambda w: torch.exp(w) * -2.0, -1),
    (lambda w: -(-torch.sigmoid(w)), 1), (lambda w: torch.exp(w) / 4.0, 1), (lambda w: -w, None),
    (lambda w: torch.exp(w) + 1.0, None)))
def test_a_parameter_maps_sign_holds_at_every_parameter_value(fn, sign):
    """`frontend.ParameterMap.sign`: a nonnegative activation's output is >= 0 whatever its input, a negation or a
    nonzero numeric factor keeps or flips the sign, anything else (a raw parameter, an offset) derives none."""
    class Mapped(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc, self.head = nn.Linear(32, width), nn.Linear(width, 10)
            self.w = nn.Parameter(torch.empty(width).uniform_(-1, 1))

        def forward(self, x):
            return self.head(self.fc(x) * fn(self.w))
    t = trace(Mapped, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    (gain,) = [op for op in t.graph.ops if op.kind == "gain"]
    assert gain.attrs["parameter_map"].sign == sign


class Reduced(nn.Module):
    """Feature sums of a sub-Gaussian map gathered at fixed node positions and times a gain, of its tanh, and of a
    tanh over a fixed feature count; the exp of the first."""
    def __init__(self, width: int):
        super().__init__()
        self.lin, self.few = nn.Linear(4, width, bias=False), nn.Linear(4, 3, bias=False)
        self.gain = nn.Parameter(torch.ones(width))
        self.out = nn.Linear(1, 2, bias=False)
        self.register_buffer("index", torch.tensor([0, 2, 2, 1, 3]))

    def forward(self, x):
        h = self.lin(x)
        scores = (h[self.index] * self.gain).sum(-1, keepdim=True)
        sums = (scores.exp(), torch.tanh(h).sum(-1, keepdim=True), torch.tanh(self.few(x)).sum(-1, keepdim=True))
        return tuple(self.out(s) for s in sums)


def test_reduction_gain_and_gather_entry_tails():
    """A position selection keeps every entry's tail and a gain at its constant init a sub-Gaussian one, independent
    along the map's output dim. A sum over a growing feature count of sub-Gaussian entries (independent along it given
    their producer's inputs) is sub-Gaussian, so exp of it states that law, as is one of their tanh (independent as
    they are); over a fixed count their tail is kept."""
    traced = trace(Reduced, lambda m: (torch.randn(4, 4),), (32, 64), {"x": "TF"})
    kinds = {kind: [op for op in traced.graph.ops if op.kind == kind] for kind in ("reshape", "gain", "feature_reduce")}
    (selection,) = [op for op in kinds["reshape"] if "position_index" in op.attrs]
    hidden = Tail(SUBGAUSSIAN, frozenset(traced.graph.params["lin.weight"].out_dims))
    assert (entry_tail(selection.output), entry_tail(kinds["gain"][0].output)) == (hidden, hidden)
    assert [entry_tail(op.output) for op in kinds["feature_reduce"]] == [Tail(SUBGAUSSIAN), Tail(SUBGAUSSIAN),
                                                                         Tail(BOUNDED)]
    (name,) = [op.output.name for op in traced.graph.ops if op.attrs.get("fn") == "exp"]
    assert _ranges(derive(traced.graph)) == {subgaussian_input(name, "exp", EXP_CLAIMS), bounded_data("x")}


class Scaled(nn.Module):
    """exp of a gain times a sub-Gaussian map (fc) or a bounded one (its tanh), the gain at a constant or random
    init."""
    def __init__(self, width: int, init, bounded: bool):
        super().__init__()
        self.fc, self.head, self.bounded = nn.Linear(16, width, bias=False), nn.Linear(width, 4, bias=False), bounded
        self.g = nn.Parameter(init(width))

    def forward(self, x):
        h = self.fc(x)
        return self.head(torch.exp((torch.tanh(h) if self.bounded else h) * self.g))


@pytest.mark.parametrize(("init", "bounded", "tail"), (
    (torch.ones, False, SUBGAUSSIAN), (torch.randn, True, SUBGAUSSIAN), (torch.randn, False, None),
    (torch.ones, True, SUBGAUSSIAN)))
def test_a_gain_keeps_a_sub_gaussian_tail_only_under_its_init_law(init, bounded, tail):
    """x * w at init: a sub-Gaussian x times a constant w, or a bounded x times Gaussian entries, is sub-Gaussian; a
    sub-Gaussian x times a Gaussian draw is sub-exponential only, so exp of it is refused at trace (the gain's init law
    is known when the exp is built); a bounded x times a constant of derived (possibly growing) scale keeps no bounded
    range but is sub-Gaussian at its scale (`derived_scale_tail`); a gain on every dim keeps their independence."""
    def traced():
        return trace(lambda w: Scaled(w, init, bounded), lambda m: (torch.randn(4, 6, 16),), (32, 64), {"x": "BTF"})
    if tail is None:
        with pytest.raises(FrontendError, match="exp is Lipschitz and bounded only .* nor a sub-Gaussian law at init"):
            traced()
        return
    graph = traced().graph
    (gain,) = [op for op in graph.ops if op.kind == "gain"]
    assert gain.param.init_law == ("const" if init is torch.ones else "normal")
    assert entry_tail(gain.output) == Tail(tail, frozenset(gain.output.dims))
    (name,) = [op.output.name for op in graph.ops if op.attrs.get("fn") == "exp"]
    assert subgaussian_input(name, "exp", EXP_CLAIMS) in derive(graph).stated


GATES = {
    "after": lambda h, s: h * s,
    "before": lambda h, s: s * h,
    "expanded": lambda h, s: s.expand(-1, -1, h.shape[-1]) * h,
}


class Gated(nn.Module):
    def __init__(self, width: int, spelling: str):
        super().__init__()
        self.fc, self.gate = nn.Linear(16, width, bias=False), nn.Linear(width, 1, bias=False)
        self.head, self.spelling = nn.Linear(width, 4, bias=False), spelling

    def forward(self, x):
        h = torch.tanh(self.fc(x))
        return self.head(GATES[self.spelling](h, torch.sigmoid(self.gate(h))))


@pytest.mark.parametrize("spelling", GATES)
def test_a_size_one_feature_axis_broadcasts_as_copies(spelling):
    """A per-token gate (a size-1 feature axis) times the hidden state is the product with its copies over the
    features (numpy broadcasting: `expand`, whose backward sums over the copies), however it is spelled; the gate's
    map is then a readout of fan-in n (its trained gradient and coefficients the head's). Its eps, sized at its
    smaller gradient scale, is the head's times their init gradients' ratio: at init the gate's gradient comes
    through the head's small init."""
    traced = trace(lambda w: Gated(w, spelling), lambda m: (torch.randn(2, 5, 16),), (32, 64), {"x": "BTF"})
    (expand,) = [op for op in traced.graph.ops if op.kind == "expand"]
    assert expand.inputs[0].dims == traced.graph.params["gate.weight"].out_dims
    assert expand.output.dims == traced.graph.params["fc.weight"].out_dims
    for optimizer in (ADAM, MUON):
        d = derive_for(traced.graph, optimizer)
        init = derive_for(traced.graph, optimizer, Assumptions(gradient_scale=GradientScale.INIT))
        rules = parameterize(d, optimizer)
        gate, head = (tuple(getattr(rules[p], f) for f in ("multiplier", "init_std", "lr", "weight_decay"))
                      for p in ("gate.weight", "head.weight"))
        assert gate == head
        assert d.params["gate.weight"].grad == d.params["head.weight"].grad
        ratio = init.params["gate.weight"].grad - init.params["head.weight"].grad
        assert ratio.value({"width": 64}) < 1
        assert rules["gate.weight"].eps == rules["head.weight"].eps + ratio


def test_linear_entry_tails():
    """A linear map's output is sub-Gaussian at init, independent along its output dim, given a bounded input over
    any fan-in; of a sub-Gaussian input over any fan-in (W2 W1 x, a product of Gaussian weights), or of an input of
    heavier tail, none is derived. A dense input's assumed bounded entries are a data premise exactly where the
    result rests on it (`data_premises`)."""
    g = Graph()
    d_in, n, one = g.dim("in"), g.dim("hidden", width=1), g.dim("one")
    x, u, v = g.input("x", d_in), g.input("u", d_in, encoding="dense"), g.input("v", n, encoding="dense")
    h = g.linear(x, n, "W1")
    hidden = Tail(SUBGAUSSIAN, frozenset({n}))
    assert (entry_tail(x), entry_tail(h), entry_tail(g.linear(h, n, "W2"))) == (Tail(BOUNDED), hidden, None)
    assert entry_tail(g.linear(g.act(h, "tanh", name="th"), n, "W2t")) == hidden
    assert entry_tail(g.linear(g.linear(x, one, "Wa"), n, "Wb")) is None
    assert entry_tail(g.linear(g.act(h, "exp", name="e1"), n, "W3")) is None
    assert entry_tail(g.linear(u, n, "Wu")) == hidden
    wide = g.add(g.linear(v, n, "Wv"), g.linear(g.act(u, "tanh", name="tu"), n, "Wt"), "sum")
    assert (entry_tail(wide), entry_tail(wide, unassumed=v)) == (hidden, None)
    assert (data_premises(wide), data_premises(h), data_premises(u)) == (("v",), (), ("u",))
    g.loss(g.linear(g.act(wide, "exp", name="e2"), d_in, "W_out"))
    assert {subgaussian_input("e2", "exp", EXP_CLAIMS), bounded_data("v")} <= set(derive(g).stated)
    assert bounded_data("u") not in derive(g).stated


class Stacked(nn.Module):
    """exp of a stack of linear maps of the input, each but the last through tanh (``bounded``) or not."""
    def __init__(self, width: int, depth: int, bounded: bool):
        super().__init__()
        self.maps = nn.ModuleList(nn.Linear(32 if k == 0 else width, width) for k in range(depth))
        self.head, self.bounded = nn.Linear(width, 10), bounded

    def forward(self, x):
        for k, layer in enumerate(self.maps):
            x = layer(torch.tanh(x) if self.bounded and k else x)
        return self.head(torch.exp(x))


@pytest.mark.parametrize("depth", (2, 3))
def test_exp_of_stacked_linear_maps_is_refused(depth):
    """W2 W1 x and W3 W2 W1 x at init: given W1 x, W2 W1 x is Gaussian of variance ~ |W1 x|^2, so E e^(lambda W2 W1 x)
    = E e^(lambda^2 sigma^2 |W1 x|^2 / 2) is infinite at small widths, and for three layers (exp of a cubic in
    Gaussians beats their density) at every width: no sub-Gaussian law at every size, so exp of it is refused at trace,
    before any optimizer reads it."""
    with pytest.raises(FrontendError, match="derives neither a bounded range nor a sub-Gaussian law at init for its "
                                            r"input .*stacked linear maps W2 W1 x"):
        trace(lambda w: Stacked(w, depth, False), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


def test_exp_of_a_linear_map_of_a_tanh_is_sub_gaussian_under_adam_and_sgd():
    """W2 tanh(W1 x): given its bounded input, a Gaussian of variance O(1) times its scale's square at every size, so
    exp of it derives under Adam and SGD with the sub-Gaussian input stated and no data premise."""
    traced = trace(lambda w: Stacked(w, 2, True), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    (name,) = [op.output.name for op in traced.graph.ops if op.attrs.get("fn") == "exp"]
    for optimizer in (ADAM, SGD):
        d = derive_for(traced.graph, optimizer)
        assert d.unresolved == [], optimizer
        assert _ranges(d) == {subgaussian_input(name, "exp", EXP_CLAIMS)}, optimizer


def test_a_mean_of_bounded_entries_over_a_growing_count_is_bounded_but_not_a_sum():
    """A mean (multiplier <= 1/count) of bounded entries is bounded, so exp of it states the bounded range; their sum
    over the growing count is not: sub-Gaussian for tanh of sub-Gaussian entries (independent along it given the
    map's input, as those are), none for bounded data (its entries need not be independent)."""
    g = Graph()
    n, one = g.dim("hidden", width=1), g.dim("one", base_size=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W"), "tanh", name="t")
    mean = g.feature_reduce(h, n, one, "mean_h", "mean", (-1,), True)
    total = g.feature_reduce(h, n, one, "sum_h", "sum", (-1,), True)
    other = Graph()
    m = other.dim("hidden", width=1)
    data = other.feature_reduce(other.input("u", m, encoding="dense"), m, other.dim("one", base_size=1), "sum_u", "sum",
                                (-1,), True)
    assert (entry_tail(mean), entry_tail(total), entry_tail(data)) == (Tail(BOUNDED), Tail(SUBGAUSSIAN), None)
    g.loss(g.linear(g.act(mean, "exp", name="e"), g.dim("out"), "W_out"))
    assert bounded_input_range("e", "exp", EXP_CLAIMS) in derive(g).stated
    lint(g, ADAM, sizes={"one": 1})     # a freed mean multiplier (a rescaling site) leaves exp no tail: no crash


def test_bounded_data_gives_no_independence_a_scale_or_a_bounded_map_could_restore():
    """Bounded data need not have independent entries: a derived scale of it is sub-Gaussian at its scale but
    independent along no dim (`derived_scale_tail`), so its sum over a growing count, or that of a tanh of it, derives
    none, as the data's own sum does, and exp of such a sum is refused; so is data times or plus a sub-Gaussian map. A
    tanh of a linear map is bounded and independent along its output dim given the map's input: scaled and summed, it
    is sub-Gaussian. Joined with the map it is a function of, it shares the map's random source: along none
    (conservative: tanh(h_i) h_i are in fact independent given x)."""
    g = Graph()
    n, one = g.dim("hidden", width=1), g.dim("one", base_size=1)
    u = g.input("u", n, encoding="dense")
    h = g.linear(g.input("x", g.dim("in")), n, "W")
    t = g.act(h, "tanh", name="t")

    def total(x, name):
        return g.feature_reduce(x, n, one, name, "sum", (-1,), True)

    scaled = g.scale(u, n.size, name="su")
    sums = [total(u, "s0"), total(scaled, "s1"), total(g.act(scaled, "tanh", name="ts"), "s2")]
    assert (entry_tail(u), entry_tail(scaled), [entry_tail(x) for x in sums]) == \
        (Tail(BOUNDED), Tail(SUBGAUSSIAN), [None] * 3)
    with pytest.raises(DerivationError, match="derives neither a bounded range nor a sub-Gaussian law at init for its "
                                              "input s1"):
        g.act(sums[1], "exp", name="e")
    mixed = [g.mul(u, h, "uh"), g.add(u, h, "u+h")]
    assert ([entry_tail(x) for x in mixed], [entry_tail(total(x, f"s_{x.name}")) for x in mixed]) == \
        ([Tail(SUBGAUSSIAN)] * 2, [None] * 2)
    independent = g.scale(t, n.size, name="st")
    along = frozenset({n})
    assert (entry_tail(t), entry_tail(independent), entry_tail(total(independent, "s3"))) == \
        (Tail(BOUNDED, along), Tail(SUBGAUSSIAN, along), Tail(SUBGAUSSIAN))
    assert (entry_tail(g.mul(t, h, "th")), entry_tail(g.add(t, h, "t+h"))) == (Tail(SUBGAUSSIAN),) * 2


@pytest.mark.parametrize("shared", ("chained", "added"))
def test_a_join_of_operands_sharing_a_random_source_is_independent_along_no_dim(shared):
    """Each operand independent along n does not make their product's terms independent (U_i, B_i = Z U_i on an
    event of probability 1/n, else V_i: E e^(lambda sum_i U_i B_i / sqrt n) >= cosh(lambda sqrt n) / n), so a join
    (product, sum, bias) of operands sharing a random source (`primitives.base.random_sources`: b reads a's map W1,
    chained or through a sum; a bias on such a sum) conservatively keeps its law but no independence (here the terms
    are in fact independent given a; the rule does not see that); a growing sum of their product derives none and exp
    of it is refused. Operands with disjoint sources (other maps, the same data x) are independent as whole vectors:
    their product summed over n is sub-Gaussian and exp of it reads `subgaussian_input`."""
    g = Graph()
    n, one = g.dim("hidden", width=1), g.dim("one", base_size=1)
    x, y = g.input("x", g.dim("in")), g.input("y", g.dim("in2"))
    a = g.act(g.linear(x, n, "W1"), "tanh", name="a")
    pre = g.linear(a, n, "W2") if shared == "chained" else g.add(g.linear(a, n, "W2"), g.linear(y, n, "W3"), "pre")
    b = g.act(pre, "tanh", name="b")
    c = g.act(g.linear(x, n, "W4"), "tanh", name="c")
    along = frozenset({n})
    assert [entry_tail(t) for t in (a, b, c)] == [Tail(BOUNDED, along)] * 3
    joins = [g.mul(a, b, "ab"), g.add(a, b, "a+b"), g.bias(a, "bias", (n,), zero_init=False), g.mul(a, c, "ac")]
    assert [entry_tail(t) for t in joins] == [Tail(BOUNDED), Tail(BOUNDED), Tail(SUBGAUSSIAN, along),
                                              Tail(BOUNDED, along)]
    assert entry_tail(g.bias(g.add(a, g.linear(a, n, "W5"), "a+W5a"), "bias2", (n,), zero_init=False)) == \
        Tail(SUBGAUSSIAN)

    def total(t, name):
        return g.feature_reduce(t, n, one, name, "sum", (-1,), True)

    with pytest.raises(DerivationError, match="or product of operands that share a random source"):
        g.act(total(joins[0], "s_ab"), "exp", name="e_ab")
    disjoint = total(joins[3], "s_ac")
    assert entry_tail(disjoint) == Tail(SUBGAUSSIAN)
    g.loss(g.linear(g.act(disjoint, "exp", name="e"), g.dim("out"), "W_out"))
    assert subgaussian_input("e", "exp", EXP_CLAIMS) in derive(g).stated


def test_a_residual_stream_shares_a_random_source_with_every_random_operand():
    """A stream at a typical layer depends on the draws of the layers before it and what they read (a map V y computed
    before the stream, written into it by every block), which the graph does not list: a join of a function of it with
    any random operand is independent along no dim; with a non-random one it keeps the dims."""
    g = Graph()
    n = g.dim("hidden", width=1)
    s = g.stream(g.linear(g.input("x", g.dim("in")), n, "E"), "s", Mono.of(depth=1))
    read = g.linear(g.act(s, "tanh", name="t"), n, "W")
    joins = [g.add(read, g.linear(g.input("y", g.dim("in2")), n, "V"), "join"),
             g.add(read, g.linear(g.input("z", g.dim("in3")), n, "Z", zero_init=True), "zero")]
    g.residual(s, joins[0], "r")
    assert [entry_tail(t) for t in joins] == [Tail(SUBGAUSSIAN), Tail(SUBGAUSSIAN, frozenset({n}))]


def test_a_bias_joined_with_an_input_sharing_its_random_source_keeps_no_independence():
    """A random bias is an operand of its join (`primitives.base.heavier`'s parameter tail): read after a residual
    stream (`STREAMED`, conservatively a source shared with every random operand) x + b keeps its law but no dims,
    while the same map and bias off the stream keeps the map's dims; a bias tied across two joins is shared by both."""
    def joined(streamed: bool, tied: bool = False):
        g = Graph()
        n = g.dim("hidden", width=1)
        h = g.linear(g.input("x", g.dim("in")), n, "E")
        if streamed:
            h = g.stream(h, "s", Mono.of(depth=1))
        out = g.bias(g.linear(g.act(h, "tanh", name="t"), n, "W"), "b", (n,), zero_init=False)
        if tied:
            out = g.bias(g.act(out, "tanh", name="t2"), "b2", (n,), zero_init=False, param_name="b")
        if streamed:
            g.residual(h, out, "r")
        return entry_tail(out), n

    tail, n = joined(streamed=True)
    assert tail == Tail(SUBGAUSSIAN)
    tail, n = joined(streamed=False)
    assert tail == Tail(SUBGAUSSIAN, frozenset({n}))
    assert joined(streamed=False, tied=True)[0] == Tail(SUBGAUSSIAN)


@pytest.mark.parametrize("data", (True, False))
def test_a_random_parameter_broadcast_over_a_dim_leaves_its_entries_dependent_along_it(data):
    """A Gaussian gain over heads (bounded data, or tanh of a map), or a weight shared over heads (a linear over the
    trailing dim only), multiplies all of a head's entries by one draw, so its entries are dependent along the dims it
    is shared across (w_a sum_b x_ab: sub-exponential over a fixed count, not derived over a growing one). A growing
    sum over such a dim derives no tail and exp of it is refused, as is a linear map summing over such a dim; over the
    dims it varies along, the sum is sub-Gaussian."""
    g = Graph()
    heads, hidden, k = g.dim("heads", width=1), g.dim("hidden", width=1), g.dim("k", base_size=1)
    one, c = g.dim("one", base_size=1), g.dim("c", base_size=1)
    g.init_laws["w"] = "normal"
    x = (g.input("u", (heads, hidden), encoding="dense") if data
         else g.act(g.linear(g.input("x", g.dim("in")), (heads, hidden), "W"), "tanh", name="t"))
    gained = g.gain(x, "gained", (heads,), "w")
    shared = g.linear(g.act(g.linear(g.input("y", g.dim("in2")), (heads, k), "V"), "tanh", name="tv"), c, "S",
                      over=(k,))
    assert (entry_tail(gained), entry_tail(shared)) == (Tail(SUBGAUSSIAN, frozenset({heads})),
                                                        Tail(SUBGAUSSIAN, frozenset({c})))
    assert entry_tail(g.linear(gained, g.dim("out"), "R")) is None
    over_shared = [g.feature_reduce(gained, hidden, (heads, one), "s_hidden", "sum", (-1,), True),
                   g.feature_reduce(shared, heads, (one, c), "s_shared", "sum", (-2,), True)]
    assert [entry_tail(s) for s in over_shared] == [None, None]
    for s in over_shared:
        with pytest.raises(DerivationError, match=f"nor a sub-Gaussian law at init for its input {s.name}"):
            g.act(s, "exp", name=f"e_{s.name}")
    over_heads = g.feature_reduce(gained, heads, (one, hidden), "s_heads", "sum", (-2,), True)
    assert entry_tail(over_heads) == Tail(SUBGAUSSIAN)
    g.loss(g.linear(g.act(over_heads, "exp", name="e"), g.dim("o"), "W_out"))
    assert subgaussian_input("e", "exp", EXP_CLAIMS) in derive(g).stated


@pytest.mark.parametrize("tied", (True, False))
def test_a_tied_weight_derives_no_tail(tied):
    """A tied W may read an input built from its own entries, so a tied linear map derives no tail (`Param.tied`):
    W x and W^T y, their product's sum, and exp of it is refused. An untied pair is independent along the dim; so is
    the sum."""
    g = Graph()
    d, one = g.dim("hidden", width=1), g.dim("one", base_size=1)
    h1 = g.act(g.linear(g.input("x", g.dim("in")), d, "W0"), "tanh", name="t1")
    h2 = g.act(g.linear(g.input("y", g.dim("in2")), d, "V"), "tanh", name="t2")
    a = g.linear(h1, d, "W")
    b = g.linear(h2, d, "W2", shared="W", parameter_transpose=True) if tied else g.linear(h2, d, "W2")
    total = g.feature_reduce(g.mul(g.act(a, "tanh", name="t"), b, "ab"), d, one, "s", "sum", (-1,), True)
    assert [entry_tail(t) for t in (a, b)] == [None if tied else Tail(SUBGAUSSIAN, frozenset({d}))] * 2
    assert entry_tail(total) == (None if tied else Tail(SUBGAUSSIAN))
    if tied:
        with pytest.raises(DerivationError, match="nor a sub-Gaussian law at init for its input s"):
            g.act(total, "exp", name="e")


def test_a_depth_tied_weight_derives_no_tail():
    """A weight shared by every layer of its block (`Graph.tie_depth`) reads an input built from its own entries."""
    g = Graph()
    d = g.dim("hidden", width=1)
    a = g.linear(g.input("x", g.dim("in")), d, "W")
    assert entry_tail(a) == Tail(SUBGAUSSIAN, frozenset({d}))
    g.tie_depth("W")
    assert entry_tail(a) is None


def test_exp_of_a_head_tied_to_its_embedding_is_refused():
    """y_tok = sum_j E_j,tok tanh(E_j,tok) adds coherently (~ sqrt(n) at the derived scales), so its exponential
    moments grow with the width: a linear map tied to the embedding its input is built from derives no tail."""
    g = Graph()
    n, m = g.dim("hidden", width=1), g.dim("tokens", width=1)
    t = g.act(g.linear(g.input("tok", m, encoding="one_hot"), n, "E"), "tanh", name="t")
    y = g.linear(t, m, "head", shared="E", parameter_transpose=True)
    assert entry_tail(y) is None
    with pytest.raises(DerivationError, match="of a tied linear map"):
        g.act(y, "exp", name="e")


def test_an_orthogonal_init_leaves_the_sub_gaussian_input_premise_uncovered():
    """The sub-Gaussian induction reads i.i.d. weight entries: an orthogonal init's rows are dependent, so its stated
    coverage names each exp read under `assumptions.subgaussian_input`; an i.i.d. uniform init's does not."""
    g = Graph()
    g.loss(g.linear(g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W"), "exp", name="e"),
                    g.dim("out"), "W_out"))
    assert "i.i.d. zero-mean weight entries" in subgaussian_input("e", "exp", EXP_CLAIMS).statement
    laws = init_law.InitLaw
    covered = {law: init_law.stated(law, g)[0].statement for law in (laws.ORTHOGONAL, laws.UNIFORM)}
    assert "the sub-Gaussian inputs of e (" in covered[laws.ORTHOGONAL]
    assert "sub-Gaussian inputs" not in covered[laws.UNIFORM]


def test_memoised_entry_tails_keep_their_ops_alive():
    """Inside a derivation scope the entry tails and floors are memoised per op, holding the op: a graph freed inside
    the scope (`solve._pretraining`'s copies) never lends a later one its ids, and with them a stale label. Proxy
    checked: the op stays alive after its graph is freed, so no later op can take its id."""
    with rule_memo.scope():
        g = Graph()
        t = g.act(g.input("u", g.dim("hidden", width=1), encoding="dense"), "tanh", name="t")
        assert (entry_tail(t), entry_floor(t)) == (Tail(BOUNDED), None)
        op = weakref.ref(t.producer)
        del g, t
        gc.collect()
        assert op() is not None


@pytest.mark.parametrize(("zero_init", "law", "tail"), (
    (False, None, SUBGAUSSIAN), (False, "normal", SUBGAUSSIAN), (False, "const", None), (False, "rescaled", None),
    (True, "const", SUBGAUSSIAN)))
def test_a_linear_map_is_sub_gaussian_only_under_its_zero_mean_init_law(zero_init, law, tail):
    """A constant nonzero or kept init over a growing fan-in of a nonzero-mean bounded input grows like sqrt(n); a
    zero init gives zero, within any tail."""
    g = Graph()
    n = g.dim("hidden", width=1)
    if law is not None:
        g.init_laws["W"] = law
    expected = None if tail is None else Tail(tail, frozenset({n}))
    assert entry_tail(g.linear(g.input("x", g.dim("in")), n, "W", zero_init=zero_init)) == expected


@pytest.mark.parametrize(("fn", "reason"), (
    (torch.sqrt, "sqrt is Lipschitz only on inputs at least a positive constant .* no positive floor for its input"),
    (lambda x: (x * x).sqrt(), "no positive floor"), (lambda x: torch.sqrt(torch.sigmoid(x)), "no positive floor"),
    (lambda x: x.rsqrt(), "rsqrt"),
    (lambda x: x ** 0.5, "only literal integer powers.*write x \\*\\* 0.5 as torch.sqrt"),
    (lambda x: x ** -1, "only literal integer powers"),
    (lambda x: x ** x, "tensor exponent"), (lambda x: 2 ** x, "literal base"),
    (lambda x: x ** x.shape[-1], r"varies with a scaling axis \(read from a shape")))
def test_powers_without_a_scale_rule_are_refused(fn, reason):
    """A power with no rule, and sqrt of an input the graph does not floor at a positive constant (h * h is only
    nonnegative; a sigmoid of an unbounded input approaches 0), are refused with the reason."""
    with pytest.raises(FrontendError, match=reason):
        trace(lambda w: Elementwise(w, fn), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


@pytest.mark.parametrize("fn", [
    lambda x: torch.sqrt(x * x + 1), lambda x: (x.square() + 0.5).sqrt(),
    lambda x: torch.sqrt(torch.sigmoid(torch.tanh(x))), lambda x: x * torch.sqrt((x * x).mean(-1, keepdim=True) + 1.0),
    lambda x: x * torch.sqrt((x * x).sum(-1, keepdim=True) + 1.0),
    lambda x: x * torch.sqrt(torch.sigmoid(torch.tanh(x)).mean(-1, keepdim=True))])
def test_sqrt_of_a_floored_input_traces(fn):
    """sqrt of h * h + c (a nonnegative value plus a positive constant), of a sigmoid of a bounded input, or of a mean
    or sum over features of either (a hand-written RMS statistic, not a norm): an act whose derivation states its
    input's positive floor (`assumptions.positive_input_floor`)."""
    traced = trace(lambda w: Elementwise(w, fn), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    (op,) = [o for o in traced.graph.ops if o.kind == "act" and o.attrs["fn"] == "sqrt"]
    assert positive_input_floor(op.output.name, "sqrt", range_claims("sqrt")) in derive(
        traced.graph).stated


class BiasedGate(nn.Module):
    """sqrt of a sigmoid of tanh(h) plus a trained bias: bounded at init (a zero bias), not at every step."""
    def __init__(self, width: int):
        super().__init__()
        self.fc, self.head, self.b = nn.Linear(32, width), nn.Linear(width, 10), nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return self.head(torch.sqrt(torch.sigmoid(torch.tanh(self.fc(x)) + self.b)))


def test_a_sigmoid_floors_only_an_input_capped_at_every_step():
    """sigmoid(x) >= sigmoid(-M) needs |x| <= M at every step: a tanh's output is (its cap), tanh(h) + a trained bias
    is not (the bias drifts), so sqrt of its sigmoid is refused."""
    with pytest.raises(FrontendError, match="no positive floor for its input sigmoid"):
        trace(BiasedGate, lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


@pytest.mark.parametrize("negated", [False, True])
def test_a_one_signed_activation_floors_only_as_declared_nonnegative(monkeypatch, negated):
    """relu is declared nonnegative, so relu(h) + c is floored at c; -relu is one-signed but nonpositive, so
    -relu(h) + c has no floor (it reaches below 0)."""
    flipped = replace(ACTIVATIONS["relu"], torch=lambda x: -torch.relu(x), numpy=lambda x: -np.maximum(x, 0.0),
                      nonnegative=False)
    monkeypatch.setitem(ACTIVATIONS, "relu", flipped if negated else ACTIVATIONS["relu"])
    g = Graph()
    h = g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W")
    shifted = g.offset(g.act(h, "relu", name="r"), "shifted", value=1.0)
    assert ACTIVATIONS["relu"].one_signed
    assert entry_floor(shifted) == (None if negated else POSITIVE)


def test_a_reduction_keeps_a_floor_only_under_a_fixed_multiplier():
    """c n^f sum_j x_j over n entries each >= m > 0 is >= c n^(1+f) m: a mean (f = -1) or a sum (f = 0) of floored
    entries keeps the floor, a fixed shrinking multiplier (f < -1) only nonnegativity, and a freed one (derived, as
    `rescaling` frees it) none."""
    g = Graph()
    d_in, n = g.dim("in"), g.dim("hidden", width=1)
    h = g.linear(g.input("x", d_in), n, "W")
    floored = {POSITIVE: g.offset(g.mul(h, h, "sq"), "pos", value=1.0), NONNEGATIVE: g.mul(h, h, "sq2")}
    for floor, x in floored.items():
        for operation in ("mean", "sum"):
            reduced = g.feature_reduce(x, (n,), (), f"{operation}_{floor}", operation, (-1,), False)
            op = reduced.producer
            assert entry_floor(reduced) == floor
            op.attrs["factor"] = total_size((n,)) * -2
            assert entry_floor(reduced) == NONNEGATIVE
            op.attrs["factor"] = None
            assert entry_floor(reduced) is None


@pytest.mark.parametrize(("fn", "kind", "slope"), [
    (lambda x: F.leaky_relu(x), "leaky_relu", None), (lambda x: F.leaky_relu(x, 0.2), "leaky_relu", 0.2),
    (lambda x: F.leaky_relu(x, negative_slope=0.01), "leaky_relu", None), (nn.LeakyReLU(0.3), "leaky_relu", 0.3),
    (lambda x: F.leaky_relu(x, 0.0), "relu", None), (nn.LeakyReLU(1.0), "identity", None)])
def test_leaky_relu_traces_as_one_family(fn, kind, slope):
    """F.leaky_relu and nn.LeakyReLU at a negative slope s trace to the leaky_relu family's member at s (the default
    0.01 is the registry entry itself); s = 0 is relu and s = 1 the identity exactly."""
    traced = trace(lambda w: Elementwise(w, fn), lambda m: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    acts = [o for o in traced.graph.ops if o.kind == "act"]
    assert [(o.attrs["fn"], o.attrs.get("negative_slope")) for o in acts] == ([(kind, slope)] if kind != "identity"
                                                                              else [("identity", None)])


@pytest.mark.parametrize("slope", [0.0, 1.0])
def test_leaky_relu_at_its_ends_executes_as_the_activation_it_traces_to(slope):
    """F.leaky_relu at s = 0 and s = 1 equals the registry entry its trace names (relu, the identity) in forward and
    backward, at 0 too (torch takes the slope there: relu'(0) = 0, identity'(0) = 1)."""
    traced = trace(lambda w: Elementwise(w, lambda x: F.leaky_relu(x, slope)), lambda m: (torch.randn(4, 32),),
                   (32, 64), {"x": "BF"})
    (fn,) = [op.attrs["fn"] for op in traced.graph.ops if op.kind == "act"]
    x = torch.cat((torch.randn(64, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)))
    ours, theirs = x.clone().requires_grad_(), x.clone().requires_grad_()
    y, expected = resolve(ACTIVATIONS[fn].torch)(ours), F.leaky_relu(theirs, slope)
    g = torch.randn_like(x)
    y.backward(g)
    expected.backward(g)
    assert torch.equal(y, expected) and torch.equal(ours.grad, theirs.grad)


@pytest.mark.parametrize("slope", [-0.1, 1.5])
def test_leaky_relu_outside_its_claims_is_refused(slope):
    with pytest.raises(FrontendError, match=f"negative_slope={slope}: its claims hold for negative_slope in"):
        trace(lambda w: Elementwise(w, lambda x: F.leaky_relu(x, slope)), lambda m: (torch.randn(4, 32),), (32, 64),
              {"x": "BF"})


class IdsPower(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.emb, self.head = nn.Embedding(64, width), nn.Linear(width, 10)

    def forward(self, idx):
        return self.head(self.emb(idx ** 2 % 64))


def test_a_power_of_a_non_activation_is_refused_by_its_kind():
    """A parameter, buffer or position table's power is folded with it (a parameter map, a fixed table); one of
    integer ids reaches the power rule, which refuses it naming the kind."""
    with pytest.raises(FrontendError, match="a power of a value of kind 'ids' \\(not a computed activation\\)"):
        trace(IdsPower, lambda m: (torch.randint(0, 8, (2, 16)),), (32, 64), {"idx": "BT"})


def test_a_shape_derived_constant_exponent_traces_as_a_product():
    """x ** x.shape[0] at a fixed batch of 2 is x ** 2 at every build: one `mul` of x with itself."""
    t = trace(lambda w: Elementwise(w, lambda x: x ** x.shape[0]), lambda m: (torch.randn(2, 32),), (32, 64),
              {"x": "BF"})
    (mul,) = [op for op in t.graph.ops if op.kind == "mul"]
    assert mul.inputs[0] is mul.inputs[1]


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
    assert derive(t.graph).unresolved == []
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


def test_a_learned_table_over_position_pairs_is_a_score_bias_at_the_identity_index():
    traced = trace(PairBias, lambda m: (torch.randn(2, 8, 16),), (32, 64), {"x": "BTF"})
    (op,) = [op for op in traced.graph.ops if op.kind == "score_bias"]
    assert op.param.name == "bias" and [d.base_size for d in op.param.shape] == [64]
    assert op.attrs["index_table"] == tuple(tuple(range(8 * q, 8 * q + 8)) for q in range(8))
    assert parameterize(derive(traced.graph), ADAM)["bias"].lr == Mono()


class BucketBias(nn.Module):
    """Attention whose scores get a learned (bucket, head) table read at the buckets of |key - query| (T5's relative
    position bias), added to the scores ("eager"), as SDPA's mask ("sdpa") or masked causally with -inf or the dtype's
    lowest value, or read by indexing the table's rows ("indexed", timm's Swin); the near misses: buckets of the token
    ids (a data-dependent map), a scaled table, a finite fill, a table added to a parameter, a table that varies along
    the batch, a table passed as SDPA's value (by keyword) and SDPA's operands all passed by keyword. ``bucketing`` maps
    the key - query offsets to buckets; ``shared``: the table biases two attention layers."""

    def __init__(self, width, mode, batch=2, buckets=4, bucketing=lambda offsets: offsets.abs().clamp(max=3)):
        super().__init__()
        self.inp = nn.Linear(3, width)
        self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.rel = nn.Embedding(buckets, 2)
        self.out = nn.Linear(width, 5)
        self.mode, self.batch, self.bucketing = mode, batch, bucketing

    def forward(self, x, tokens):
        h = self.inp(x)
        B, T, D = h.shape
        q, k, v = (f(h).view(B, T, 2, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        pos = torch.arange(T)
        bucket = self.bucketing(pos[None, :] - pos[:, None])
        causal = pos[:, None] >= pos[None, :]
        bias = self.rel(bucket).permute(2, 0, 1).unsqueeze(0)
        if self.mode == "eager":
            att = F.softmax(q @ k.transpose(-1, -2) + bias, dim=-1) @ v
        elif self.mode == "as_value":
            att = v + F.scaled_dot_product_attention(q, k, value=bias).sum(-1, keepdim=True)
        elif self.mode == "keywords":
            att = F.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=bias)
        elif self.mode == "shared":
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            att = F.scaled_dot_product_attention(q, k, att, attn_mask=bias)
        else:
            mask = {"sdpa": lambda: bias, "causal": lambda: torch.where(causal, bias, float("-inf")),
                    "lowest": lambda: torch.where(causal, bias, torch.finfo(torch.float32).min),
                    "data": lambda: self.rel((tokens[:, :, None] - tokens[:, None, :]).abs().clamp(max=3))
                    .permute(0, 3, 1, 2),
                    "indexed": lambda: self.rel.weight[bucket].permute(2, 0, 1).unsqueeze(0),
                    "scaled": lambda: bias * 2, "finite": lambda: torch.where(causal, bias, -1e4),
                    "parameter": lambda: bias + self.out.weight[0, 0],
                    "batch": lambda: self.rel(bucket.expand(B, T, T) % torch.arange(1, B + 1)[:, None, None])
                    .permute(0, 3, 1, 2),
                    }[self.mode]()
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(att.transpose(1, 2).reshape(B, T, D))


def _bucket_example(m):
    return torch.randn(m.batch, 4, 3), torch.randint(0, 9, (m.batch, 4))


def _score_bias_rule(graph):
    """rel.weight's Adam rule; its eps sits at the smaller of the table's two gradient readings (`solve.size_eps`)."""
    d, at_init = derive(graph), derive(graph, Assumptions(gradient_scale="init"))
    rule = parameterize(d, ADAM)["rel.weight"]
    assert rule.eps == mono_min((d.params["rel.weight"].grad, at_init.params["rel.weight"].grad))
    return rule


def _bucket_bias(mode):
    return trace(lambda width: BucketBias(width, mode), _bucket_example, (8, 16), {"x": "BTF", "tokens": "BT"})


@pytest.mark.parametrize("mode", ["eager", "sdpa", "causal", "lowest", "indexed"])
def test_a_table_read_at_fixed_buckets_and_added_to_scores_is_a_score_bias(mode):
    traced = _bucket_bias(mode)
    (op,) = [op for op in traced.graph.ops if op.kind == "score_bias"]
    (softmax,) = [op for op in traced.graph.ops if op.kind == "softmax"]
    buckets = [[min(abs(key - query), 3) for key in range(4)] for query in range(4)]
    masked = mode in ("causal", "lowest")
    assert op.param.name == "rel.weight" and [d.base_size for d in op.param.shape] == [4, 2]
    assert op.attrs["index_table"] == tuple(tuple(-1 if masked and key > query else row for key, row in enumerate(rows))
                                            for query, rows in enumerate(buckets))
    assert softmax.inputs[0] is op.output and softmax.attrs["mask"] == ("causal" if masked else "none")
    assert (id(op), 0) not in solve.unproven_edges(traced.graph)     # a causal first row is a short length only
    rule = _score_bias_rule(traced.graph)
    assert (rule.init_std, rule.lr) == (Mono(), Mono())


def _bucket_trace(mode="sdpa", **options):
    return trace(lambda width: BucketBias(width, mode, **options), _bucket_example, (8, 16),
                 {"x": "BTF", "tokens": "BT"})


def _t5_buckets(bidirectional, buckets):
    """transformers' T5 relative-position map to ``buckets`` buckets (log-spaced up to 8, split by sign if
    ``bidirectional``)."""
    t5 = importlib.import_module("transformers.models.t5.modeling_t5")
    return lambda offsets: t5.T5Attention._relative_position_bucket(offsets, bidirectional, buckets, 8)


def _unread_rows(traced):
    """The rows lint reports as never reaching the loss (e.g. ``4-5`` or ``3-4, 7``), None if it reports none."""
    dead = [f for f in lint(traced) if f.kind == "dead"]
    if not dead:
        return None
    (finding,) = dead
    assert finding.params == ("rel.weight",)
    match = re.fullmatch(r"never reaches the loss \(f\d+ \[([\d, -]+)\]\): score_bias '\w+'@0 reads .*", finding.reason)
    assert match, finding.reason
    return match.group(1)


@pytest.mark.parametrize("buckets, unread", [(2, None), (4, None), (6, "4-5")])
def test_score_bias_over_other_bucket_counts(buckets, unread):
    """Clamped offsets over 4 positions read buckets 0-3 only: a larger table has unread rows, which lint reports."""
    bucketing = lambda offsets: offsets.abs().clamp(max=buckets - 1)  # noqa: E731
    traced = _bucket_trace(buckets=buckets, bucketing=bucketing)
    (op,) = [op for op in traced.graph.ops if op.kind == "score_bias"]
    positions = torch.arange(4)
    assert [d.base_size for d in op.param.shape] == [buckets, 2]
    assert op.attrs["index_table"] == tuple(map(tuple, bucketing(positions[None, :] - positions[:, None]).tolist()))
    rule = _score_bias_rule(traced.graph)
    assert (rule.init_std, rule.lr) == (Mono(), Mono())
    assert _unread_rows(traced) == unread


@pytest.mark.corpus
@pytest.mark.parametrize("bidirectional, buckets, unread", [(True, 8, "3-4, 7"), (True, 6, "3"), (False, 4, "3"),
                                                            (False, 2, None)])
def test_t5_relative_position_buckets_are_a_score_bias(bidirectional, buckets, unread):
    """transformers' sign-split, log-spaced bucket map (a graph of log, where, min, casts on the offsets) is a fixed
    index table: executed on the offsets it is the table the trace records."""
    bucketing = _t5_buckets(bidirectional, buckets)
    traced = _bucket_trace(buckets=buckets, bucketing=bucketing)
    (op,) = [op for op in traced.graph.ops if op.kind == "score_bias"]
    positions = torch.arange(4)
    assert op.attrs["index_table"] == tuple(map(tuple, bucketing(positions[None, :] - positions[:, None]).tolist()))
    assert _unread_rows(traced) == unread
    rule = _score_bias_rule(traced.graph)
    assert (rule.init_std, rule.lr) == (Mono(), Mono())


def test_a_score_bias_table_shared_by_two_attention_layers_is_one_parameter():
    """Each layer reads the table at the same index table (T5 shares the first layer's table through the stack)."""
    shared, single = _bucket_trace("shared"), _bucket_trace()
    biases = [op for op in shared.graph.ops if op.kind == "score_bias"]
    assert [op.param.name for op in biases] == ["rel.weight"] * 2
    assert set(shared.graph.params) == set(single.graph.params)
    assert biases[0].attrs["index_table"] == biases[1].attrs["index_table"]
    shared_rule, single_rule = (parameterize(derive(traced.graph), ADAM)["rel.weight"] for traced in (shared, single))
    assert (shared_rule.multiplier, shared_rule.init_std, shared_rule.lr, shared_rule.eps, shared_rule.weight_decay) \
        == (single_rule.multiplier, single_rule.init_std, single_rule.lr, single_rule.eps, single_rule.weight_decay)
    assert param_geometry(shared.graph)["rel.weight"].uses == param_geometry(single.graph)["rel.weight"].uses


def test_a_score_bias_row_is_read_by_the_whole_batch():
    traced = trace(lambda batch=2: BucketBias(8, "sdpa", batch), _bucket_example, None, {"x": "BTF", "tokens": "BT"},
                   axes={"batch": (2, 4)})
    (op,) = [op for op in traced.graph.ops if op.kind == "score_bias"]
    assert op.attrs["uses"] == Mono.of(batch=1) == param_geometry(traced.graph)["rel.weight"].uses


def test_score_bias_rows_must_not_scale():
    with pytest.raises(FrontendError, match="the rows of a gathered score bias must be a fixed count, not scale"):
        trace(lambda width: BucketBias(width, "sdpa", buckets=width // 2), _bucket_example, (8, 16),
              {"x": "BTF", "tokens": "BT"})


@pytest.mark.parametrize("mode,message", [
    ("data", "scaled_dot_product_attention: an attention mask or score bias whose values depend on the runtime input "
             "'tokens'"),
    ("scaled", "mul: an op on a parameter table read at a fixed index table must copy its entries"),
    ("finite", "scaled_dot_product_attention: a score bias with finite fixed entries"),
    ("parameter", "add: a parameter table read at a fixed index table .* enters the network only added to attention"),
    ("batch", "scaled_dot_product_attention: a gathered table whose entries vary along batch"),
    ("as_value", "scaled_dot_product_attention: a parameter table read at a fixed index table .* enters the network"),
    ("keywords", "scaled_dot_product_attention: scaled_dot_product_attention's query, key and value passed by keyword"),
])
def test_score_bias_near_misses_reject(mode, message):
    with pytest.raises(FrontendError, match=message):
        _bucket_bias(mode)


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

    traced, derivation, rules = rules_for(Net, lambda m: (torch.randn(2, 8),), {"x": "BF"}, objective=CROSS_ENTROPY)
    rule = rules["fc.weight"]
    assert derivation.unresolved == []
    assert (rule.init_std, rule.lr, rule.eps, rule.weight_decay) == (Mono(), Mono(), Mono(), Mono())


def test_a_single_scaled_use_is_fused_into_its_producer():
    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(8, width, bias=False)

        def forward(self, x):
            return self.fc(x) * (32 / self.fc.out_features)

    traced, derivation, rules = rules_for(Net, lambda m: (torch.randn(2, 8),), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert not any(op.kind == "scale" for op in traced.graph.ops)
    rule = rules["fc.weight"]
    assert derivation.unresolved == []
    assert (rule.init_std, rule.lr, rule.eps, rule.weight_decay) == (n(1), n(1), n(-1), n(-1))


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

    _, derivation, rules = rules_for(Net, lambda m: (torch.randn(2, 8),), {"x": "BF"}, objective=CROSS_ENTROPY)
    assert derivation.unresolved == []
    expected = (n(1), n(1), n(-1), n(-1)) if form == "view" else (n(2), n(2), n(-2), n(-2))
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
            return x * (torch.relu(self.gain + -100 * self.width) + 100 * self.width)

    # the shift by a width-dependent constant sits in its add
    with pytest.raises(FrontendError, match="parameter map add of parameter 'gain' has scaling-axis-dependent structure"):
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


def test_export_fallback_loads_width_dependent_buffers():
    """FX cannot trace the assert, so Dynamo does; the nonzero buffer is loaded at each width and checked."""
    from tensor_engine import derive
    from tensor_engine.assumptions import LOADED_TABLE_ENTRIES

    class BufferedAssert(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)
            self.register_buffer("offset", torch.linspace(1.0, 2.0, width))

        def forward(self, x):
            assert x.shape[1] < 8
            return self.proj(x) + self.offset

    with pytest.raises(torch.fx.proxy.TraceError):
        torch.fx.symbolic_trace(BufferedAssert(8))
    traced = trace(BufferedAssert, lambda _m: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    assert next(op for op in traced.graph.ops if op.kind == "offset").attrs["buffer"] == "offset"
    assert LOADED_TABLE_ENTRIES in derive(traced.graph).stated


@pytest.mark.parametrize("consumer", ["offset", "scale"])
@pytest.mark.parametrize("declared", ["matching", "mismatching"])
def test_declared_buffer_family_is_verified_against_the_recorded_table(consumer, declared):
    """A table buffer (an added growing buffer, or eval batch-norm running variance) carries its declared family on
    its op when the family's sample reproduces the buffer at every traced width, and is refused when it does not; a
    target declaring it sets up (`Traced.check_forward` folds it with its families)."""
    from tensor_engine.buffers import BufferFamily

    high = 2.0 if declared == "matching" else 2.5
    family = BufferFamily("linspace profile",
                          lambda op, ctx: torch.linspace(1.0, high, ctx.size(op.inputs[0].dims[-1])))

    class Tabled(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)
            if consumer == "offset":
                self.register_buffer("table", torch.linspace(1.0, 2.0, width))
                self.tensor_engine_buffer_families = {"table": family}
            else:
                self.norm = nn.BatchNorm1d(width).eval()
                self.norm.running_var.copy_(torch.linspace(1.0, 2.0, width))
                self.tensor_engine_buffer_families = {"norm.running_var": family}

        def forward(self, x):
            y = self.proj(x)
            return y + self.table if consumer == "offset" else self.norm(y.transpose(1, 2)).transpose(1, 2)

    example = lambda _: (torch.randn(2, 3, 4),)  # noqa: E731
    if declared == "mismatching":
        with pytest.raises(FrontendError, match="differs from its declared family"):
            trace(Tabled, example, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
        return
    traced = trace(Tabled, example, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    ops = [op for op in traced.graph.ops if op.kind == consumer and "buffer" in op.attrs]
    assert ops and all(op.attrs["buffer_family"] is family for op in ops)
    rules, model, scale = parameterize(derive_for(traced.graph, ADAM), ADAM), Tabled(64), {"width": 64}
    traced.init_(model, rules, scale)
    traced.apply_multipliers(model, rules, scale)
    assert traced.param_groups(model, rules, scale, 1e-3, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99),
                               reference=traced.bases)


def _tabled(families):
    from tensor_engine.buffers import BufferFamily

    class Tabled(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)
            self.register_buffer("table", torch.linspace(1.0, 2.0, width))
            self.register_buffer("unread", torch.ones(width))
            high = 2.0     # a closure variable, so every build's sampler is a distinct function
            built = BufferFamily("linspace profile",
                                 lambda op, ctx: torch.linspace(1.0, high, ctx.size(op.inputs[0].dims[-1])))
            self.tensor_engine_buffer_families = {key: built for key in families}

        def forward(self, x):
            return self.proj(x) + self.table

    return Tabled


@pytest.mark.parametrize("keys,message", [(["table", "ghost"], r"\['ghost'\] are not module buffers"),
                                          (["table", "unread"], r"\['unread'\] are read by no traced op")])
def test_declared_family_keys_must_be_read_module_buffers(keys, message):
    with pytest.raises(FrontendError, match=message):
        trace(_tabled(keys), lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)


def test_family_built_per_build_is_accepted_when_it_reproduces_every_buffer():
    traced = trace(_tabled(["table"]), lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"},
                   objective=CROSS_ENTROPY)
    assert any("buffer_family" in op.attrs for op in traced.graph.ops)


def test_family_that_cannot_sample_its_op_is_a_frontend_error():
    from tensor_engine import AlibiSlopes, RotaryFrequencies
    from tensor_engine.buffers import BufferFamily

    for family in (BufferFamily("needs an absent dim", lambda op, ctx: ctx.size(op.attrs["over"])),
                   RotaryFrequencies(), AlibiSlopes(("x", 1))):
        Tabled = _tabled([])
        original = Tabled.__init__

        def declared(self, width, original=original, family=family):
            original(self, width)
            self.tensor_engine_buffer_families = {"table": family}
        Tabled.__init__ = declared
        with pytest.raises(FrontendError, match="buffer 'table': its declared family cannot sample this op"):
            trace(Tabled, lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"})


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

    traced = trace(Selected, lambda _m: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    assert not derive(traced.graph).unresolved


@pytest.mark.parametrize("layout", ["BTTF", "BTFT"])
@pytest.mark.parametrize("selector", [0, slice(0, 2)])
def test_position_selection_still_rejects_when_combined_with_noncanonical_feature_selection(layout, selector):
    class Selected(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            position = slice(None) if selector is None else selector
            if layout == "BTTF":
                return x[:, position, :, :2]
            return x[:, position, :2, :]

    inputs = (torch.randn(2, 3, 5, 4),)
    with pytest.raises(FrontendError, match="getitem: position selection requires a canonical token layout"):
        trace(Selected, lambda _: inputs, (4, 8), {"x": layout})


@pytest.mark.parametrize("selector", [0, -1, [0, 2], slice(0, 2)])
@pytest.mark.parametrize("layout", ["BTFT", "BTTF"])
@pytest.mark.parametrize("check", [False, True])
def test_position_slice_is_a_crop_and_other_selections_need_canonical_storage(selector, layout, check):
    """A contiguous slice is a crop of the position axis; other selections need a canonical token layout."""
    class Selected(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x[:, selector, :, :]

    inputs = (torch.randn(2, 3, 4, 5),)
    if isinstance(selector, slice):
        traced = trace(Selected, lambda _: inputs, (4, 8), {"x": layout}, check=check)
        _assert_traced_input_gradient(traced, Selected(4), inputs)
        return
    with pytest.raises(FrontendError, match="getitem: position selection requires a canonical token layout"):
        trace(Selected, lambda _: inputs, (4, 8), {"x": layout}, check=check)


@pytest.mark.parametrize("selector", [0, -1, [0, 2], slice(0, 2)])
def test_combined_selection_multiple_features_shapes_values_and_gradients(selector):
    class Selected(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x[:, selector, :2, :2]

    inputs = (torch.randn(2, 3, 5, 4),)
    traced = trace(Selected, lambda _: inputs, (4, 8), {"x": "BTFF"})
    _assert_traced_input_gradient(traced, Selected(4), inputs)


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
    traced = trace(Lookup, lambda _m: (tokens,), (4, 8), {"tokens": "BT"}, objective=CROSS_ENTROPY)
    assert not derive(traced.graph).unresolved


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
    traced = trace(UsesParameter, example, (4, 8), {"x": "BTF", "tokens": "BT"}, objective=CROSS_ENTROPY)
    detached = [op for op in traced.graph.ops if op.attrs.get("parameter_detached")]
    expected = {"linear_weight": "weight", "linear_bias": "bias", "embedding_weight": "weight",
                "layer_norm_bias": "norm_bias"}[kind]
    (op,) = detached
    assert op.param.name == expected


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
        trace(UsesParameter, example, (4, 8), {"x": "BTF", "tokens": "BT"})


def test_frozen_zero_functional_linear_bias_does_not_detach_weight():
    class Linear(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(width, 4))
            self.bias = nn.Parameter(torch.zeros(width), requires_grad=False)

        def forward(self, x):
            return F.linear(x, self.weight, self.bias.detach())

    trace(Linear, lambda _m: (torch.randn(2, 3, 4),), (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)


# 2 x 3 + 2 x 3 uses at the base growing along the ray, which fixes the fans (the vocab, the base width): the smaller
# fixed fan is the limit's rank ("full"), at a vocab 7 below the base uses and a vocab 32 above them
@pytest.mark.parametrize(("vocab", "widths"), [(7, (4, 8)), (32, (16, 32))])
@pytest.mark.parametrize("embedding_first", [False, True])
def test_functional_linear_and_embedding_tied_weight_execute_in_both_orders(embedding_first, vocab, widths):
    class Tied(nn.Module):
        def __init__(self, width, seq, tokens):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(vocab, width))
            self.seq = seq
            self.tokens = tokens

        def forward(self, x, tokens):
            if embedding_first:
                embedded = F.embedding(tokens, self.weight, padding_idx=0, scale_grad_by_freq=True)
                logits = F.linear(x, self.weight)
            else:
                logits = F.linear(x, self.weight)
                embedded = F.embedding(tokens, self.weight, padding_idx=0, scale_grad_by_freq=True)
            return logits, embedded

    example = lambda m: (torch.randn(2, m.seq, m.weight.shape[1]),  # noqa: E731
                         torch.randint(0, vocab, (2, m.tokens)))
    traced = trace(Tied, example, widths=None, axes={"width": widths, "seq": (3, 6), "tokens": (3, 12)},
                   layouts={"x": "BTF", "tokens": "BT"})
    ops = [op for op in traced.graph.ops if op.param is traced.graph.params["weight"]]
    linear = next(op for op in ops if "embedding" not in op.attrs)
    embedding = next(op for op in ops if "embedding" in op.attrs)
    assert linear.attrs["uses"] == Mono.of(seq=1)
    assert embedding.attrs["uses"] == Mono.of(tokens=1)
    assert linear.attrs["positions"] == embedding.attrs["positions"] == Mono()
    projected = param_geometry(traced.graph.along({"seq": 1, "tokens": 1}))["weight"]
    assert projected.uses == Mono.of(t=1)
    assert projected.base_uses == 12 and Orthogonal(rank="auto").resolved(projected).rank == "full"


@pytest.mark.parametrize("groups", [1, 2])
def test_conv2d_executes_with_recorded_spatial_attributes(groups):
    class Convolution(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(4, width, kernel_size=(2, 3), stride=(2, 1), padding=(1, 0),
                                  dilation=(1, 2), groups=groups)

        def forward(self, x):
            return self.conv(x)

    traced = trace(Convolution, lambda _m: (torch.randn(2, 4, 9, 10),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    convolution = next(op for op in traced.graph.ops if "kernel" in op.attrs)
    expected = {"kernel_size": (2, 3), "stride": (2, 1), "padding": (1, 0), "dilation": (1, 2)}
    if groups != 1:
        expected["groups"] = convolution.param.group_dims[0]
    assert convolution.attrs["spatial"] == expected


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("dimensions", [1, 2, 3])
def test_transposed_convolution_rejects(functional, dimensions):
    module = getattr(nn, f"ConvTranspose{dimensions}d")
    function = getattr(F, f"conv_transpose{dimensions}d")

    class Convolution(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = module(4, width, 2, stride=2)

        def forward(self, x):
            if functional:
                return function(x, self.conv.weight, self.conv.bias, stride=2)
            return self.conv(x)

    layout = {1: "BCT", 2: "BCHW", 3: "BCTHW"}[dimensions]
    example = lambda model: (torch.randn(2, 4, *[3] * dimensions),)  # noqa: E731
    with pytest.raises(FrontendError, match="transposed convolution is not supported"):
        trace(Convolution, example, (4, 8), {"x": layout})


@pytest.mark.parametrize(("kernel", "stride", "padding", "dilation"), [(3, 2, 1, 2), (4, 3, 2, 1), (2, 1, 0, 3)])
def test_conv_extent_is_the_executed_output_length(kernel, stride, padding, dilation):
    """`graph.conv_extent`, the one formula conv and unfold extents read."""
    from tensor_engine.graph import count_value
    for length in (9, 16, 23):
        executed = F.conv1d(torch.randn(1, 1, length), torch.randn(1, 1, kernel), stride=stride, padding=padding,
                            dilation=dilation).shape[-1]
        assert count_value(("conv", length, kernel, stride, padding, dilation), None) == executed


@pytest.mark.parametrize("functional", [False, True])
def test_spatial_unfold_executes_with_dynamic_extent_lineage(functional):
    class Windows(nn.Module):
        def __init__(self, width, height):
            super().__init__()
            self.height = height
            self.projection = nn.Conv2d(3, width, 1)
            self.unfold = nn.Unfold((2, 3), dilation=(1, 2), padding=(1, 0), stride=(2, 1))

        def forward(self, x):
            x = self.projection(x)
            if functional:
                return F.unfold(x, (2, 3), dilation=(1, 2), padding=(1, 0), stride=(2, 1))
            return self.unfold(x)

    example = lambda model: (torch.randn(2, 3, model.height, 10, requires_grad=True),)  # noqa: E731
    traced = trace(lambda width, height: Windows(width, height), example, None, {"x": "BCHW"},
                   axes={"width": (4, 8), "height": (7, 9)}, check=True, objective=CROSS_ENTROPY)
    gather = next(op for op in traced.graph.ops if op.kind == "unfold")
    assert gather.attrs["unfold"] == {
        "kind": "spatial", "kernel_size": (2, 3), "dilation": (1, 2),
        "padding": (1, 0), "stride": (2, 1)}
    windows = gather.output.physical_layout[-1]     # not the merged channel x tap entry
    assert extents(traced.graph)[gather.output].axis == windows == ("mul", ("conv", ("input", "x", 2), 2, 2, 1, 1),
                                                                    ("conv", ("input", "x", 3), 3, 1, 0, 2))
    assert gather.output.dims[0] == gather.inputs[0].dims[0]
    assert gather.output.dims[1].size == Mono()


def test_tensor_unfold_executes_and_tracks_window_as_fixed_features():
    class Windows(nn.Module):
        def __init__(self, width, length):
            super().__init__()
            self.length = length
            self.projection = nn.Linear(3, width)

        def forward(self, x):
            return self.projection(x).unfold(1, 3, 2)

    example = lambda model: (torch.randn(2, model.length, 3, requires_grad=True),)  # noqa: E731
    traced = trace(lambda width, length: Windows(width, length), example, None, {"x": "BTF"},
                   axes={"width": (4, 8), "length": (7, 9)}, check=True, objective=CROSS_ENTROPY)
    gather = next(op for op in traced.graph.ops if op.kind == "unfold")
    assert gather.attrs["unfold"] == {"kind": "tensor", "dimension": 1, "size": 3, "step": 2}
    assert gather.output.dims[0] == gather.inputs[0].dims[0]
    assert gather.output.dims[1].size == Mono()


def test_tensor_unfold_rejects_feature_axis_without_scaling_rule():
    class Windows(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.projection = nn.Linear(3, width)

        def forward(self, x):
            return self.projection(x).unfold(-1, 2, 1)

    with pytest.raises(FrontendError, match="unfold: Tensor.unfold has no scaling rule for a feat axis"):
        trace(Windows, lambda _model: (torch.randn(2, 7, 3),), (4, 8), {"x": "BTF"}, check=True)


# 2 x 2 x 3 output positions at the base, growing along batch and space, the fan-out along width, below the fixed
# read fan-in (4 / groups) x 3 x 3: r is fixed on every ray, the uses along width alone (not "full"), at a base width
# below (4) or above (32) them
@pytest.mark.parametrize("widths", [(4, 8), (32, 64)])
@pytest.mark.parametrize("groups", [1, 2])
def test_conv2d_hard_uses_follow_strided_output_positions(groups, widths):
    class Convolution(nn.Module):
        def __init__(self, width, batch, spatial_a, spatial_b):
            super().__init__()
            self.conv = nn.Conv2d(4, width, kernel_size=3, stride=2, groups=groups, bias=False)
            self.batch = batch
            self.spatial_a = spatial_a
            self.spatial_b = spatial_b

        def forward(self, x):
            return self.conv(x)

    example = lambda m: (torch.randn(m.batch, 4, 2 * m.spatial_a + 1, 2 * m.spatial_b + 1),)  # noqa: E731
    traced = trace(Convolution, example, widths=None,
                   axes={"width": widths, "batch": (2, 4), "spatial_a": (2, 4), "spatial_b": (3, 9)},
                   layouts={"x": "BCHW"}, objective=CROSS_ENTROPY)
    op = next(op for op in traced.graph.ops if op.param is not None and op.param.name == "conv.weight")
    assert op.attrs["uses"] == Mono.of(batch=1, spatial_a=1, spatial_b=1)
    assert op.attrs["positions"] == Mono()
    geometry = param_geometry(traced.graph)["conv.weight"]
    assert geometry.base_uses == 12 and Orthogonal(rank="auto").resolved(geometry).rank == ExactRank(ONE)


@pytest.mark.parametrize("padding_mode", ["reflect", "replicate", "circular"])
def test_conv2d_nonzero_padding_modes_execute(padding_mode):
    class Convolution(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 3, padding=1, padding_mode=padding_mode)

        def forward(self, x):
            return self.conv(x)

    traced = trace(Convolution, lambda _m: (torch.randn(2, 3, 8, 8),), (4, 8), {"x": "BCHW"}, check=True,
                   objective=CROSS_ENTROPY)
    convolution = next(op for op in traced.graph.ops if "kernel" in op.attrs)
    assert convolution.attrs["spatial"]["padding_mode"] == padding_mode


def test_conv2d_string_padding_executes():
    class Convolution(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 3, padding="same")

        def forward(self, x):
            return self.conv(x)

    trace(Convolution, lambda _m: (torch.randn(2, 3, 8, 8),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)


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

    trace(Tokens, lambda _m: (torch.randn(2, 3, 8, 8),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)


def test_depthwise_convolution_executes_at_second_width():
    class Depthwise(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(width, width, 3, padding=1, groups=width)

        def forward(self, x):
            return self.conv(x)

    traced = trace(Depthwise, lambda m: (torch.randn(2, m.conv.in_channels, 5, 5),),
                   (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    model = Depthwise(8)
    inputs = (torch.randn(2, 8, 5, 5),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, {"width": 2.0})


def test_width_dependent_table_computed_in_forward_is_rejected():
    """An added buffer is loaded at each scale; a table computed in forward has no values at other scales."""
    class Table(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.proj = nn.Linear(3, width)

        def forward(self, x):
            return self.proj(x) + torch.ones(self.width)

    with pytest.raises(FrontendError, match="grows with a scaling axis .* computed in forward"):
        trace(Table, lambda _m: (torch.randn(2, 3),), (4, 8), {"x": "BF"})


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
              axes={"width": (4, 8), "depth": (1, 2)})


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("check", [False, True])
def test_sparse_embedding_rejects_scale_grad_by_freq(functional, check):
    class Lookup(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))
            self.embedding = nn.Embedding(7, width, sparse=True, scale_grad_by_freq=True)

        def forward(self, tokens):
            if functional:
                return F.embedding(tokens, self.weight, sparse=True, scale_grad_by_freq=True)
            return self.embedding(tokens)

    with pytest.raises(FrontendError, match="scale_grad_by_freq is not supported with sparse gradients"):
        trace(Lookup, lambda _m: (torch.tensor([[1, 2]]),), (4, 8), {"tokens": "BT"}, check=check)


@pytest.mark.parametrize("functional", [False, True])
def test_sparse_embedding_traces_and_checks_dense_numerical_gradient(functional):
    class Lookup(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))
            self.embedding = nn.Embedding(7, width, sparse=True)

        def forward(self, tokens):
            if functional:
                return F.embedding(tokens, self.weight, sparse=True)
            return self.embedding(tokens)

    traced = trace(Lookup, lambda _m: (torch.tensor([[1, 2, 1]]),), (4, 8), {"tokens": "BT"}, objective=CROSS_ENTROPY)
    parameter = "weight" if functional else "embedding.weight"
    assert traced.graph.params[parameter].shape[0].size == n(1)


def test_functional_embedding_sparse_option_must_not_vary_with_width():
    class Lookup(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))
            self.sparse = width == 8

        def forward(self, tokens):
            return F.embedding(tokens, self.weight, sparse=self.sparse)

    with pytest.raises(FrontendError, match="options must not vary with a scaling axis"):
        trace(Lookup, lambda _m: (torch.tensor([[1, 2]]),), (4, 8), {"tokens": "BT"})


@pytest.mark.parametrize("option", [
    lambda width: {"padding_idx": 0 if width == 4 else 1},
    lambda width: {"scale_grad_by_freq": width == 8},
    lambda width: {"sparse": width == 8},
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
                   axes={"width": (4, 8), "depth": (1, 2)}, objective=CROSS_ENTROPY)
    executed = labels[1::-1] if reverse else labels[:2]
    assert traced.stack_members == {"layers": tuple(f"layer_{i}" for i in executed)}
    assert traced.stack_blocks == {"layers": "layer_5"}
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
                   (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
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
    assert not derive(exported.graph).unresolved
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
@pytest.mark.corpus
def test_torchvision_vision_transformer_width_depth_corpus():
    torchvision = importlib.import_module("torchvision.models.vision_transformer")
    VisionTransformer = torchvision.VisionTransformer

    def build(width, depth):
        return VisionTransformer(image_size=8, patch_size=4, num_layers=depth, num_heads=2,
                                 hidden_dim=width, mlp_dim=2 * width, num_classes=3,
                                 dropout=0.0, attention_dropout=0.0)

    traced = trace(build, lambda _m: (torch.randn(2, 3, 8, 8),), None, {"x": "BCHW"},
                   axes={"width": (8, 16), "depth": (1, 2)})
    assert traced.stacks
    assert traced.parameter_layouts["conv_proj.weight"] == "conv"
    assert not derive(traced.graph).unresolved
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


@pytest.mark.parametrize("operation", ["dropout", "add"])
def test_entrywise_operations_on_a_non_token_layout_have_the_rules_of_the_token_layout_form(operation):
    from tests.test_frontend_cases import rendered

    class Model(nn.Module):
        def __init__(self, width, tokens_first):
            super().__init__()
            self.tokens_first = tokens_first
            self.conv = nn.Conv2d(3, width, 1)
            self.out = nn.Linear(width, 2)

        def entrywise(self, x):
            return torch.nn.functional.dropout(x, p=0.2) if operation == "dropout" else x + 1

        def forward(self, x):
            x = self.conv(x)
            if not self.tokens_first:
                x = self.entrywise(x)
            x = x.flatten(2).transpose(1, 2)
            return self.out(self.entrywise(x) if self.tokens_first else x)

    def derived(tokens_first):
        traced = trace(lambda width: Model(width, tokens_first), lambda _: (torch.randn(2, 3, 4, 4),), (4, 8),
                       {"x": "BCHW"}, objective=CROSS_ENTROPY)
        return rendered(derive_for(traced.graph, ADAM))

    assert derived(False) == derived(True)


def test_non_token_layout_scalar_multiplication_executes_exactly():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1)

        def forward(self, x):
            return (self.conv(x) * 2).flatten(2).transpose(1, 2)

    trace(Model, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("operation", ["add", "multiply"])
def test_equal_shape_width_dependent_table_rejects_or_scales(check, operation):
    """Added, a width-dependent table is no fixed offset; multiplied, a one-element table is a scalar constant."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.register_buffer("table", torch.full((1,), float(width)))

        def forward(self, x):
            y = self.proj(x)
            return y + self.table if operation == "add" else y * self.table

    if operation == "add":
        with pytest.raises(FrontendError, match="fixed table values differ"):
            trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check, objective=CROSS_ENTROPY)
    else:
        traced = trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check,
                       objective=CROSS_ENTROPY)
        assert [op.attrs["factor"] for op in traced.graph.ops if op.kind == "scale"] == [n(1)]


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

    trace(Model, lambda model: (torch.randn(3, 2, model.attn.embed_dim),), (4, 8), {"x": "TBF"},
          objective=CROSS_ENTROPY)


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
                   {"x": "BHWC"}, check=check, objective=CROSS_ENTROPY)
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
              axes={"depth": (1, 2)})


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

    first, second = (re.escape(f"'{name}', ('{name}.weight',), ('{name}.bias',)") for name in ("first", "second"))
    with pytest.raises(FrontendError, match=f"block '1' executes the same operations as base block '0' on differently "
                       f"named attributes \\(\\({second}, {first}\\) for \\({first}, {second}\\)\\)"):
        trace(Model, lambda _: (torch.randn(2, 2, 3),), None, {"x": "BTF"},
              axes={"depth": (1, 2)})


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
            self.register_buffer("table", torch.full((3, 1), value))      # one entry per position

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
            trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check, objective=CROSS_ENTROPY)
    else:
        traced = trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check,
                       objective=CROSS_ENTROPY)
        assert any("table_value" in op.attrs for op in traced.graph.ops)
        model = Model(4)
        inputs = (torch.randn(2, 3, 3),)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        with torch.no_grad():
            recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("check", [False, True])
def test_physical_permutation_rejects_unrepresented_order(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.width = width

        def forward(self, x):
            y = self.proj(x)
            return y.reshape(2, 3, 2, self.width // 2).transpose(2, 3)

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
            return self.conv(x)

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

    traced = trace(Model, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"}, check=check,
                   objective=CROSS_ENTROPY)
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

    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)


def test_singleton_axis_is_inserted_before_fixed_table_multiplication():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)
            self.register_buffer("table", torch.tensor([[[1.]], [[2.]], [[3.]]]))

        def forward(self, x):
            return self.proj(x).unsqueeze(2) * self.table

    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)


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

    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)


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

    traced = trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)
    assert len(traced.integer_inputs) == 1


@pytest.mark.slow
def test_golden_vit_position_reduce_executes_with_matching_values_and_gradients():
    build = lambda width: ViT(width, n_layer=1)
    traced = trace(build, IMAGES, (64, 128), {"x": "BCHW"}, stacks={"blocks": "depth"})
    assert "pos_embed_ids" in traced.integer_inputs
    mean = next(op for op in traced.graph.ops if op.output.name == "mean")
    assert mean.attrs["reduce_axes"] == (1,)


@pytest.mark.parametrize("check", [False, True])
def test_spatial_position_permutation_executes(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return x.transpose(1, 2)

    traced = trace(Model, lambda model: (torch.randn(2, 3, 5, model.width),),
                   (4, 8), {"x": "BHWF"}, check=check, objective=CROSS_ENTROPY)
    assert traced.graph.return_inputs[0].producer.attrs["order"] == (0, 2, 1, 3)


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

    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, check=check, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("check", [False, True])
def test_fixed_spatial_feature_position_interleave_executes(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return x.reshape(2, 3, 5, 2, self.width // 2).permute(0, 1, 3, 2, 4).reshape(2, 6, 5, self.width // 2)

    traced = trace(Model, lambda model: (torch.randn(2, 3, 5, model.width),),
                   (4, 8), {"x": "BHWF"}, check=check, objective=CROSS_ENTROPY)
    reshapes = [op for op in traced.graph.ops if "physical_shape" in op.attrs]
    assert reshapes[-1].attrs["physical_shape"][:3] == ("batch", 6, 5)


@pytest.mark.parametrize("check", [False, True])
def test_physical_reshape_uses_permuted_batch_axis(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return x.transpose(0, 1).reshape(3, 2, 5, self.width)

    traced = trace(Model, lambda model: (torch.randn(2, 3, 5, model.width),), (4, 8),
                   {"x": "BHWF"}, check=check, objective=CROSS_ENTROPY)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    assert reshape.attrs["source_batch_axis"] == 1
    model = Model(4)
    inputs = (torch.randn(2, 3, 5, 4),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


def test_physical_reshape_infers_runtime_position_extent():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width, bias=False)

        def forward(self, x):
            y = self.proj(x).transpose(0, 1)
            return y.reshape(x.shape[1], x.shape[0], 1, self.proj.out_features)

    traced = trace(Model, lambda _: (torch.randn(2, 1, 1, 3),), (4, 8), {"x": "BHTF"}, objective=CROSS_ENTROPY)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    assert reshape.attrs["physical_shape"][0] == ("input", "x", 1)

    model = Model(4)
    for positions in (1, 3):
        inputs = (torch.randn(2, positions, 1, 3),)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("dynamic", [False, True])
def test_physical_reshape_uses_size_expression_lineage_not_sample_extent(dynamic):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(2, width, bias=False)

        def forward(self, x):
            y = self.proj(x).transpose(0, 1)
            positions = x.shape[1] if dynamic else 3
            return y.reshape(positions, x.shape[0], self.proj.out_features)

    traced = trace(Model, lambda _: (torch.randn(2, 3, 2),), (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    expected = ("input", "x", 1) if dynamic else 3
    assert reshape.attrs["physical_shape"][:2] == ("batch", expected)

    model = Model(4)
    inputs = (torch.randn(2, 5, 2),)
    if not dynamic:
        with pytest.raises(RuntimeError, match="shape.*is invalid for input of size"):
            model(*inputs)
        with pytest.raises(FrontendError, match="input has 40 elements, but traced reshape requires 24"):
            _check_graph(traced, model, inputs, _symbolic_trace(model, inputs), {})
        return
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("dynamic", [False, True])
def test_physical_reshape_merge_uses_size_expression_lineage(dynamic):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            positions = x.shape[1] * x.shape[2] if dynamic else 15
            return x.reshape(x.shape[0], positions, self.width)

    traced = trace(Model, lambda model: (torch.randn(2, 3, 5, model.width),),
                   (4, 8), {"x": "BHWF"}, objective=CROSS_ENTROPY)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    expected = ("mul", ("input", "x", 1), ("input", "x", 2)) if dynamic else 15
    assert reshape.attrs["physical_shape"][:2] == ("batch", expected)

    model = Model(4)
    inputs = (torch.randn(2, 4, 5, 4),)
    if not dynamic:
        with pytest.raises(RuntimeError, match="shape.*is invalid for input of size"):
            model(*inputs)
        return
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("size", [lambda x: x.size(1), lambda x: x.size()[1]])
def test_physical_reshape_accepts_size_expression_lineage(size):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return x.transpose(0, 1).reshape(size(x), x.shape[0], self.width)

    traced = trace(Model, lambda model: (torch.randn(2, 3, model.width),),
                   (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    assert reshape.attrs["physical_shape"][:2] == ("batch", ("input", "x", 1))


@pytest.mark.parametrize("shape", [lambda x: x.shape, lambda x: x.size()])
def test_reshape_accepts_whole_shape_lineage(shape):
    class Model(nn.Module):
        def __init__(self, width):
            self.width = width
            super().__init__()

        def forward(self, x):
            return x.reshape(shape(x)).transpose(0, 1)

    traced = trace(Model, lambda model: (torch.randn(2, 3, model.width),),
                   (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    assert reshape.attrs["physical_shape"][:2] == ("batch", ("input", "x", 1))


def test_physical_reshape_keeps_runtime_position_through_convolution():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1, bias=False)

        def forward(self, x):
            y = self.conv(x).permute(2, 0, 3, 1)
            return y.reshape(x.shape[2], x.shape[0], x.shape[3], self.conv.out_channels)

    traced = trace(Model, lambda _: (torch.randn(2, 3, 1, 2),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    assert reshape.attrs["physical_shape"][0] == ("input", "x", 2)

    model = Model(4)
    inputs = (torch.randn(2, 3, 3, 2),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


def test_physical_reshape_tracks_each_spatial_source_axis():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1, bias=False)

        def forward(self, x):
            y = self.conv(x).permute(3, 0, 2, 1)
            return y.reshape(x.shape[3], x.shape[0], x.shape[2], self.conv.out_channels)

    traced = trace(Model, lambda _: (torch.randn(2, 3, 2, 5),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    assert reshape.attrs["physical_shape"][:3] == (
        ("input", "x", 3), "batch", ("input", "x", 2))

    model = Model(4)
    for height, width in ((2, 7), (3, 7)):
        inputs = (torch.randn(2, 3, height, width),)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("pool", [
    lambda: nn.MaxPool2d((2, 3), stride=(2, 2), padding=(0, 1)),
    lambda: nn.AvgPool2d((2, 3), stride=(2, 2), padding=(0, 1)),
    lambda: nn.AdaptiveAvgPool2d((None, None)),
    lambda: nn.AdaptiveMaxPool2d((None, None)),
])
def test_physical_reshape_tracks_spatial_pool_extents(pool):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1, bias=False)
            self.pool = pool()

        def forward(self, x):
            y = self.pool(self.conv(x)).permute(3, 0, 2, 1)
            return y.reshape(y.shape[0], y.shape[1], y.shape[2], self.conv.out_channels)

    traced = trace(Model, lambda _: (torch.randn(2, 3, 4, 6),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    model = Model(4)
    for height, width in ((6, 8), (8, 10)):
        inputs = (torch.randn(2, 3, height, width),)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values)


def test_functional_pool_rejects_runtime_extent_configuration():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1, bias=False)

        def forward(self, x):
            return F.max_pool2d(self.conv(x), x.shape[-1])

    examples = lambda _: (torch.randn(2, 3, 4, 4),)
    with pytest.raises(FrontendError, match="max_pool2d: resolving a runtime position extent"):
        trace(Model, examples, (4, 8), {"x": "BCHW"})

    model = Model(4)
    assert model(torch.randn(2, 3, 6, 6)).shape == (2, 4, 1, 1)


def test_functional_pool_rejects_runtime_shape_slice_configuration():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1, bias=False)

        def forward(self, x):
            y = self.conv(x)
            return F.avg_pool2d(y, y.shape[-2:])

    examples = lambda _: (torch.randn(2, 3, 4, 4),)
    with pytest.raises(FrontendError, match="avg_pool2d: resolving a runtime position extent"):
        trace(Model, examples, (4, 8), {"x": "BCHW"})

    model = Model(4)
    assert model(torch.randn(2, 3, 6, 5)).shape == (2, 4, 1, 1)


@pytest.mark.parametrize("extent", [lambda x: x.shape[1], lambda x: x.numel()])
def test_scalar_literal_rejects_runtime_extent_value(extent):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width, bias=False)

        def forward(self, x):
            return self.proj(x) * extent(x)

    examples = lambda _: (torch.randn(2, 4, 3),)
    with pytest.raises(FrontendError, match="mul: resolving a runtime position extent"):
        trace(Model, examples, (4, 8), {"x": "BTF"})

    model = Model(4)
    x = torch.randn(2, 6, 3)
    assert torch.equal(model(x), model.proj(x) * extent(x))


def test_parameter_map_rejects_runtime_extent_operand():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.tensor(1.0))
            self.proj = nn.Linear(3, width, bias=False)

        def forward(self, x):
            gain = self.gain * x.shape[1]
            return self.proj(x) * gain

    examples = lambda _: (torch.randn(2, 4, 3),)
    with pytest.raises(FrontendError, match=r"mul: parameter map of 'gain'.*runtime position extent"):
        trace(Model, examples, (4, 8), {"x": "BTF"})

    model = Model(4)
    x = torch.randn(2, 6, 3)
    assert torch.equal(model(x), model.proj(x) * model.gain * 6)


def test_physical_reshape_tracks_position_slice_and_concat_extents():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width, bias=False)

        def forward(self, x):
            y = self.proj(x)
            y = torch.cat((y[:, 1:], y[:, :2]), dim=1).transpose(0, 1)
            return y.reshape(y.shape[0], y.shape[1], self.proj.out_features)

    traced = trace(Model, lambda _: (torch.randn(2, 4, 3),), (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)
    concat = next(op for op in traced.graph.ops if op.kind == "concat")
    assert extents(traced.graph)[concat.output].axis == (
        "add", ("slice", ("input", "x", 1), 1, None, None), ("slice", ("input", "x", 1), None, 2, None))
    model = Model(4)
    for positions in (6, 9):
        inputs = (torch.randn(2, positions, 3),)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize(("axis", "base_shapes", "changed_shapes"), [
    (0, ((2, 4, 3), (3, 4, 3)), ((4, 7, 3), (1, 7, 3))),
    (1, ((2, 2, 3), (2, 3, 3)), ((3, 5, 3), (3, 2, 3))),
])
def test_concat_over_batch_or_position_executes_changed_extent_and_gradients(axis, base_shapes, changed_shapes):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width, bias=False)

        def forward(self, left, right):
            return torch.cat((self.proj(left), self.proj(right)), dim=axis)

    example = lambda _: tuple(torch.randn(shape) for shape in base_shapes)  # noqa: E731
    traced = trace(Model, example, (4, 8), {"left": "BTF", "right": "BTF"}, check=True, objective=CROSS_ENTROPY)
    concat = next(op for op in traced.graph.ops if op.kind == "concat")
    assert _joined_axis(concat, 3) == axis
    # a batch concat keeps the parts' positions (one runtime extent), a positions one adds theirs
    assert extents(traced.graph)[concat.output].axis == (
        ("input", "left", 1) if axis == 0 else ("add", ("input", "left", 1), ("input", "right", 1)))
    assert traced.graph.return_inputs[0].producer is concat

    model = Model(4)
    inputs = tuple(torch.randn(shape) for shape in changed_shapes)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("dim", [0, 1])
def test_concat_of_a_transposed_value_concatenates_its_executed_axis(dim):
    """Along the positions (dim 0) or the batch (dim 1), each stored apart from its traced dim."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)

        def forward(self, x):
            y = self.proj(x).transpose(0, 1)
            return torch.cat((y, 2 * y), dim=dim).transpose(0, 1)

    trace(Model, lambda _: (torch.randn(2, 5, 3),), (4, 8), {"x": "BTF"}, check=True, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("joined", ["keys", "queries", "batch"])
def test_concat_of_pairwise_scores_joins_the_traced_axis(joined):
    """Window-masked scores joined along the keys or the batch stay unlaid (a layout would drop the mask); scores
    joined along the queries are laid out."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(3, width), nn.Linear(3, width), nn.Linear(3, width),
                                              nn.Linear(width, 5))
            self.sink = nn.Parameter(torch.zeros(2))

        def forward(self, x):
            batch, length, _ = x.shape
            heads = lambda t: t.view(batch, length, 2, -1).transpose(1, 2)  # noqa: E731
            q, k, v = heads(self.q(x)), heads(self.k(x)), heads(self.v(x))
            s = q @ k.transpose(-2, -1)
            if joined == "keys":
                y = sink_softmax(torch.cat((keymask(s, "window", count=2), s), dim=-1), self.sink) @ torch.cat((v, v), 2)
            elif joined == "batch":
                y = torch.cat((keymask(s, "window", count=2), s), 0).softmax(-1) @ torch.cat((v, v), 0)
            else:
                y = torch.cat((s, 2 * s), dim=2).softmax(-1) @ v
            return self.o(y.transpose(1, 2).reshape(y.shape[0], y.shape[2], -1))

    trace(Model, lambda _: (torch.randn(2, 5, 3),), (4, 8), {"x": "BTF"}, check=True, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("join", ["stack", "cat"])
def test_concat_along_an_inserted_trailing_position_interleaves(join):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a, self.b, self.out = nn.Linear(3, width), nn.Linear(3, width), nn.Linear(width, 4)

        def forward(self, x):
            a, b = self.a(x), self.b(x)
            joined = torch.stack((a, b), 2) if join == "stack" else torch.cat((a.unsqueeze(2), b.unsqueeze(2)), 2)
            return self.out(joined.flatten(1, 2))

    trace(Model, lambda _: (torch.randn(2, 5, 3),), (4, 8), {"x": "BTF"}, check=True, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("swap", [False, True])
def test_concat_of_a_channels_first_and_a_permuted_value_joins_their_time(swap):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv, self.proj, self.out = nn.Conv1d(3, width, 1), nn.Linear(3, width), nn.Linear(width, 4)

        def forward(self, x):
            parts = (self.conv(x), self.proj(x.transpose(1, 2)).transpose(1, 2))
            return self.out(torch.cat(parts[::-1] if swap else parts, dim=2).transpose(1, 2))

    # time equal to the base width: joining a channel axis would pass the shape check, not the values'
    trace(Model, lambda _: (torch.randn(2, 3, 4),), (4, 8), {"x": "BCT"}, check=True, objective=CROSS_ENTROPY)


def test_concat_over_spatial_axis_executes_changed_extent_and_gradients():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.top_proj = nn.Conv2d(3, width, 1, bias=False)
            self.bottom_proj = nn.Conv2d(3, width, 1, bias=False)

        def forward(self, top, bottom):
            return torch.cat((self.top_proj(top), self.bottom_proj(bottom)), dim=2)

    example = lambda _: (torch.randn(2, 3, 2, 5), torch.randn(2, 3, 3, 5))  # noqa: E731
    traced = trace(Model, example, (4, 8), {"top": "BCHW", "bottom": "BCHW"}, check=True, objective=CROSS_ENTROPY)
    concat = next(op for op in traced.graph.ops if op.kind == "concat")
    assert concat.attrs["physical_axis"] == 2
    assert extents(traced.graph)[concat.output].axis is None      # axis 1 is the channels: no position axis derived

    model = Model(4)
    inputs = (torch.randn(3, 3, 4, 7), torch.randn(3, 3, 2, 7))
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


def test_concat_over_sliced_batch_tracks_extent_and_executes_changed_batch():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width, bias=False)

        def forward(self, x):
            y = self.proj(x)
            return torch.cat((y[:1], y[1:]), dim=0)

    traced = trace(Model, lambda _: (torch.randn(3, 4, 3),), (4, 8), {"x": "BTF"}, check=True, objective=CROSS_ENTROPY)
    concat = next(op for op in traced.graph.ops if op.kind == "concat")
    assert concat.attrs["physical_axis"] == 0
    assert extents(traced.graph)[concat.output].axis is None      # the batch slices' positions are not derived

    model = Model(4)
    inputs = (torch.randn(7, 5, 3),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("check", [False, True])
def test_concat_dimension_must_match_exactly_across_builds(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.axis = 0 if width == 4 else 1

        def forward(self, left, right):
            return torch.cat((left, right), dim=self.axis)

    example = lambda _: (torch.randn(2, 2, 3), torch.randn(2, 2, 3))  # noqa: E731
    with pytest.raises(FrontendError, match=r"cat: concatenation dimension differs between builds: \(0, 1, 1\)"):
        trace(Model, example, (4, 8), {"left": "BTF", "right": "BTF"}, check=check)


def test_position_integer_index_rejects_runtime_extent_value():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width, bias=False)

        def forward(self, x):
            return self.proj(x)[:, x.shape[1] // 2]

    examples = lambda _: (torch.randn(2, 4, 3),)
    with pytest.raises(FrontendError, match=r"getitem(?:_\d+)?: resolving a runtime position extent"):
        trace(Model, examples, (4, 8), {"x": "BTF"})

    model = Model(4)
    x = torch.randn(3, 6, 3)
    assert torch.equal(model(x), model.proj(x)[:, 3])


def test_flatten_tracks_each_position_extent():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1, bias=False)

        def forward(self, x):
            y = self.conv(x).flatten(2).transpose(0, 2)
            return y.reshape(y.shape[0], y.shape[1], y.shape[2])

    traced = trace(Model, lambda _: (torch.randn(2, 3, 2, 5),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    model = Model(4)
    for height, width in ((3, 7), (4, 6)):
        inputs = (torch.randn(2, 3, height, width),)
        gm = _symbolic_trace(model, inputs)
        recorder = _Recorder(gm)
        recorder.run(*inputs)
        _check_graph(traced, model, inputs, gm, recorder.values)


def test_physical_reshape_split_runtime_position_axis_checks_traced_extent_at_execution():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width, bias=False)

        def forward(self, x):
            y = self.proj(x)
            batch, positions, features = y.shape
            return y.reshape(batch, 2, positions // 2, features).permute(2, 0, 1, 3)

    traced = trace(Model, lambda _: (torch.randn(2, 2, 3),), (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)
    model = Model(4)
    inputs = (torch.randn(2, 2, 3),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    with pytest.raises(FrontendError, match=r"input has 32 elements, but traced reshape requires 16"):
        _check_graph(traced, model, (torch.randn(2, 4, 3),), gm, recorder.values)


def test_physical_reshape_split_spatial_position_axis_replays_its_runtime_extent():
    """``height // 2``, traced as 1, is a runtime extent: the split executes at other heights."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1, bias=False)

        def forward(self, x):
            y = self.conv(x).permute(0, 2, 3, 1)
            batch, height, width, features = y.shape
            return y.reshape(batch, 2, height // 2, width, features).permute(2, 0, 1, 3, 4)

    traced = trace(Model, lambda _: (torch.randn(2, 3, 2, 5),), (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    model = Model(4)
    inputs = (torch.randn(2, 3, 2, 5),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    _check_graph(traced, model, (torch.randn(2, 3, 6, 5),), gm, recorder.values)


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


def test_rope_marker_rejects_an_odd_rotary_dimension_during_trace():
    class Rotary(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width, bias=False)

        def forward(self, x):
            return rotary(self.proj(x))

    with pytest.raises(ValueError, match=r"rope: rotary feature dimension must be even, got 3"):
        trace(Rotary, lambda _: (torch.randn(2, 4, 4),), (3, 5), {"x": "BTF"})


def test_rope_marker_preserves_fractional_position_scale():
    class Rotary(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width, bias=False)

        def forward(self, x):
            return rotary(self.proj(x), position_scale=1.5)

    traced = trace(Rotary, lambda _: (torch.randn(2, 4, 4),), (4, 8), {"x": "BTF"}, check=True, objective=CROSS_ENTROPY)
    rope = next(op for op in traced.graph.ops if op.kind == "rope")
    assert rope.attrs["position_scale"] == 1.5


@pytest.mark.parametrize("literal", ["inverse", "position_scale"])
def test_rope_marker_rejects_literals_that_differ_between_builds(literal):
    class Rotary(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.proj = nn.Linear(4, width, bias=False)

        def forward(self, x):
            inverse = self.width == 8 if literal == "inverse" else False
            position_scale = 1 if literal == "inverse" or self.width == 8 else 1.5
            return rotary(self.proj(x), inverse=inverse, position_scale=position_scale)

    with pytest.raises(FrontendError, match=rf"rope.*{literal} differs between builds"):
        trace(Rotary, lambda _: (torch.randn(2, 4, 4),), (8, 16), {"x": "BTF"})


def test_feature_slice_resolves_fx_bounds_in_each_build():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)

        def forward(self, x):
            y = self.proj(x)
            return y[..., :y.shape[-1] // 2]

    traced = trace(Model, lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    selected = next(op for op in traced.graph.ops if op.attrs.get("select"))
    assert selected.attrs["select"] == {0: (0, 0.5)}


def test_trace_check_fails_when_feature_slice_endpoint_is_off_by_one(monkeypatch):
    from tensor_engine.primitives import reshape

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)

        def forward(self, x):
            y = self.proj(x)
            return y[..., :y.shape[-1] // 2]

    layouts = {"x": "BTF"}
    trace(Model, lambda _: (torch.randn(2, 3, 4),), (8, 16), layouts, objective=CROSS_ENTROPY)
    monkeypatch.setattr(reshape, "round", lambda value: int(value * 100) // 100 + 1, raising=False)
    with pytest.raises(FrontendError, match="graph check"):
        trace(Model, lambda _: (torch.randn(2, 3, 4),), (8, 16), layouts, objective=CROSS_ENTROPY)


def test_trace_check_fails_when_indexed_parameter_row_is_wrong(monkeypatch):
    from dataclasses import replace
    from tensor_engine import frontend

    class Row(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.table = nn.Parameter(torch.randn(3, width))

        def forward(self, x):
            return x * self.table[1]

    parameter_map = frontend.ParameterMap

    def next_row(*args, **kwargs):
        mapped = parameter_map(*args, **kwargs)
        return replace(mapped, apply=lambda value: mapped.apply(value).roll(1, 0))

    example = lambda m: (torch.randn(2, m.table.shape[1]),)  # noqa: E731
    trace(Row, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    monkeypatch.setattr(frontend, "ParameterMap", next_row)
    with pytest.raises(FrontendError, match="graph check"):
        trace(Row, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)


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
    trace(Model, lambda _: (torch.randn(2, 3, 3),), (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)


def _assert_traced_input_gradient(traced, model, inputs, width=None):
    model = model.double()
    engine, _ = _build_check_graph(traced, model, ratios=None if width is None else traced.ratios({"width": width}))
    expected_input = inputs[0].double().clone().requires_grad_()
    actual_input = expected_input.detach().clone().requires_grad_()
    expected = model(expected_input)
    actual = engine(None, inputs={"x": actual_input})[0][0]
    projection = torch.randn_like(expected)
    expected_gradient, = torch.autograd.grad((expected * projection).sum(), expected_input)
    actual_gradient, = torch.autograd.grad((actual * projection).sum(), actual_input)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("operation", ["add", "multiply"])
def test_two_virtual_axis_operands_broadcast_outputs_and_input_gradients(operation):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x, y):
            left = x[:, None, :, :]
            right = y[:, :, None, :]
            combined = left + right if operation == "add" else left * right
            return combined.flatten(1, 2)

    inputs = (torch.randn(2, 3, 4), torch.randn(2, 3, 4))
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF", "y": "BTF"})
    model = Model(4).double()
    engine, _ = _build_check_graph(traced, model)
    expected_inputs = tuple(value.double().clone().requires_grad_() for value in inputs)
    actual_inputs = tuple(value.detach().clone().requires_grad_() for value in expected_inputs)
    expected = model(*expected_inputs)
    actual = engine(None, inputs=dict(zip(("x", "y"), actual_inputs)))[0][0]
    projection = torch.randn_like(expected)
    expected_gradients = torch.autograd.grad((expected * projection).sum(), expected_inputs)
    actual_gradients = torch.autograd.grad((actual * projection).sum(), actual_inputs)
    assert actual.shape == expected.shape == (2, 9, 4)
    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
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
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BF"}, check=check, objective=CROSS_ENTROPY)
    model = Model(4)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    _assert_traced_input_gradient(traced, model, inputs)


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
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)
    _assert_traced_input_gradient(traced, Model(4), inputs)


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


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("construct", _SCALAR_LAYOUT_CONSTRUCTS)
@pytest.mark.parametrize("order", ["before", "after"])
@pytest.mark.parametrize("unsqueeze", [False, True])
def test_frontend_constructs_scalar_buffer_unsqueeze_layout_selection_composition(construct, order, unsqueeze, check):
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
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=check)
    model = Model(4)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    if construct not in {"embedding", "functional_embedding"}:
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
    assert traced.graph.ops[-1].output.dims == traced.graph.params["proj.weight"].out_dims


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
    assert read_fans(gain) == (Mono(), Mono())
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
        def __init__(self, width, head_a, head_b):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(width, 4))
            self.read = nn.Parameter(torch.randn(2, width))
            self.bias = nn.Parameter(torch.randn(width)) if bias else None
            self.head_a = head_a
            self.head_b = head_b

        def forward(self, x):
            return F.linear(F.linear(x, self.weight, self.bias), self.read)

    example = lambda m: (torch.randn(2, 3, m.head_a, m.head_b, 4),)  # noqa: E731
    traced = trace(Model, example, widths=None,
                   axes={"width": (6, 12), "head_a": (2, 4), "head_b": (3, 9)},
                   layouts={"x": "BTFFF"}, check=check, objective=CROSS_ENTROPY)
    p = traced.graph.params["weight"]
    assert [traced.base_sizes[d.name] for d in p.in_dims] == [4]
    assert [traced.base_sizes[d.name] for d in p.out_dims] == [6]
    linear = next(op for op in traced.graph.ops if op.param is p)
    assert read_fans(linear) == (Mono(), n(1))
    assert [traced.base_sizes[d.name] for d in linear.output.dims] == [2, 3, 6]
    assert linear.attrs["uses"] == Mono.of(head_a=1, head_b=1)
    downstream = next(op for op in traced.graph.ops if op.param is traced.graph.params["read"])
    assert read_fans(downstream) == (n(1), Mono())
    assert [traced.base_sizes[d.name] for d in downstream.output.dims] == [2, 3, 2]
    model = Model(6, 2, 3)
    inputs = example(model)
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

    trace(Model, lambda _: (torch.randn(2, length, 4),), (12, 24), {"x": "BTF"}, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("length", [2, 3])
@pytest.mark.parametrize("check", [False, True])
def test_batch_position_transpose_linear_outputs_and_gradients(length, check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(4, width)

        def forward(self, x):
            return self.fc(x.transpose(0, 1)).transpose(0, 1)

    traced = trace(Model, lambda _: (torch.randn(2, length, 4),), (8, 16), {"x": "BTF"}, check=check,
                   objective=CROSS_ENTROPY)
    model = Model(8)
    inputs = (torch.randn(2, length, 4),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("computed", [False, True])
def test_functional_pool_configuration_varies_rejects(check, computed):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.conv = nn.Conv2d(3, width, 1)

        def forward(self, x):
            value = self.conv(x)
            divisor = value.shape[1] if computed else self.width
            return F.avg_pool2d(value, 2, divisor_override=divisor)

    with pytest.raises(FrontendError, match="avg_pool2d.*configuration differs"):
        trace(Model, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"}, check=check)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("dim", [(), []])
def test_empty_mean_dimensions_fold_an_all_axis_reduction_into_the_objective(check, dim):
    """``mean(dim=())`` reduces every axis, the batch's included: the module returns its objective, x's mean over its
    features, positions and batch (`Graph.loss`), checked against the module."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x.mean(dim=dim)

    graph = trace(Model, lambda _: (torch.randn(2, 3, 4),), (4, 8), {"x": "BTF"}, check=check).graph
    (t,) = graph.loss_inputs
    assert t.producer is None and graph.objectives[t] == Objective("value", "mean", "mean", "mean")


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("functional", [False, True])
def test_mean_positional_keepdim_executes_native_shape(check, functional):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return torch.mean(x, 1, True) if functional else x.mean(1, True)

    inputs = (torch.randn(2, 3, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=check)
    engine, _ = _build_check_graph(traced, Model(8))
    actual = engine(None, inputs={"x": inputs[0]})[0][0]
    assert actual.shape == (2, 1, 4)
    assert actual.dtype == inputs[0].dtype
    torch.testing.assert_close(actual, Model(8)(*inputs))
    _assert_traced_input_gradient(traced, Model(8), inputs)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("functional", [False, True])
def test_mean_explicit_dtype_rejects(check, functional):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return torch.mean(x, 1, dtype=torch.float64) if functional else x.mean(1, dtype=torch.float64)

    with pytest.raises(FrontendError, match="mean.*dtype"):
        trace(Model, lambda _: (torch.randn(2, 3, 4),), (4, 8), {"x": "BTF"}, check=check)


# a lower-rank operand's leading size-1 axes, implicit or written out
LEADING_AXIS = {"implicit": lambda y: y, "none": lambda y: y[None], "unsqueeze": lambda y: y.unsqueeze(0),
                "view": lambda y: y.view(1, *y.shape)}


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("operation", ["add", "multiply"])
@pytest.mark.parametrize("spelling", LEADING_AXIS)
def test_unequal_rank_virtual_broadcast_rejects(check, operation, spelling):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x, y):
            left, right = x[:, None, :, :], LEADING_AXIS[spelling](y)
            return left + right if operation == "add" else left * right

    inputs = (torch.randn(2, 3, 4), torch.randn(2, 3, 4))
    with pytest.raises(FrontendError, match="^(add|mul): the operands' batch axes do not align"):
        trace(Model, lambda _: inputs, (4, 8), {"x": "BTF", "y": "BTF"}, check=check)


@pytest.mark.parametrize("spelling", [*LEADING_AXIS, "per_sample"])
def test_a_broadcast_of_samples_against_tokens_of_the_same_extent_rejects_by_role(spelling):
    """Batch and token extents coincide, so torch broadcasts a per-sample vector's leading axis against the samples
    and its samples against the tokens: refused whichever way the axis is spelled; written per sample it traces."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, v, y):
            return (v[:, None] if spelling == "per_sample" else LEADING_AXIS[spelling](v)) * y

    inputs = (torch.randn(2, 4), torch.randn(2, 2, 4))
    if spelling == "per_sample":
        trace(Model, lambda _: inputs, (4, 8), {"v": "BF", "y": "BTF"}, check=True)
    else:
        with pytest.raises(FrontendError, match="^mul: the operands' batch axes do not align"):
            trace(Model, lambda _: inputs, (4, 8), {"v": "BF", "y": "BTF"}, check=True)


@pytest.mark.parametrize("adaptive", [False, True])
def test_max_pool_nonlinear_parity_native_gradient(adaptive):
    from tensor_engine.primitives import of

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.pool = nn.AdaptiveMaxPool2d(1) if adaptive else nn.MaxPool2d(2)

        def forward(self, x):
            return self.pool(x)

    inputs = (torch.tensor([1., 4., 3., 2.]).reshape(1, 1, 2, 2),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BCHW"})
    op = next(op for op in traced.graph.ops if "spatial_pool" in op.attrs)
    primitive = of(op)
    assert primitive.init_parity(op, [{"weight": -1}], None) == {"weight": 0}
    engine, _ = _build_check_graph(traced, Model(8))
    value = inputs[0].clone().requires_grad_()
    output = engine(None, inputs={"x": value})[0][0]
    gradient, = torch.autograd.grad(output.sum(), value)
    torch.testing.assert_close(gradient, torch.tensor([0., 1., 0., 0.]).reshape_as(value))


def test_spatial_pool_fixed_count_scale_and_parity_rules():
    from tensor_engine.primitives import of

    class Average(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.pool = nn.AvgPool2d(2)

        def forward(self, x):
            return self.pool(x)

    traced = trace(Average, lambda _: (torch.randn(1, 1, 2, 2),), (4, 8), {"x": "BCHW"})
    op = next(op for op in traced.graph.ops if "spatial_pool" in op.attrs)
    primitive = of(op)
    scale = {"width": n(1)}
    parity = {"weight": -1}
    assert primitive.forward(op, [scale], None, None) == [scale]
    assert primitive.init_parity(op, [parity], None) == parity


def test_max_pool_check_and_changed_spatial_size():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            return self.pool(self.conv(x))

    example = lambda _: (torch.randn(2, 3, 4, 6),)  # noqa: E731
    traced = trace(Model, example, (4, 8), {"x": "BCHW"}, check=True, objective=CROSS_ENTROPY)
    model = Model(4).eval()
    inputs = (torch.randn(2, 3, 6, 8),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values)
    _assert_traced_input_gradient(traced, model, inputs)


@pytest.mark.parametrize("check", [False, True])
def test_mean_cross_build_keepdim_rejects(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.keep = width == 8

        def forward(self, x):
            return x.mean(1, self.keep)

    with pytest.raises(FrontendError, match="mean.*configuration differs"):
        trace(Model, lambda _: (torch.randn(2, 3, 4),), (4, 8), {"x": "BTF"}, check=check)


@pytest.mark.parametrize("adaptive", [False, True])
def test_pool_config_rejects_positional_indices(adaptive):
    from tensor_engine.frontend import _Builder

    function = F.adaptive_max_pool2d if adaptive else F.max_pool2d
    args = (1, True) if adaptive else (2, None, 0, 1, False, True)
    with pytest.raises(FrontendError, match="max_pool2d returning indices"):
        _Builder.pool_config(function, args)


def test_functional_pool_second_build_executes_values_and_gradients():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1)

        def forward(self, x):
            return F.avg_pool2d(self.conv(x), 2, divisor_override=3)

    inputs = (torch.randn(2, 3, 4, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BCHW"}, objective=CROSS_ENTROPY)
    _assert_traced_input_gradient(traced, Model(8), inputs, width=8)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("module,function,argument", [
    (nn.AvgPool2d, F.avg_pool2d, (1, 2)),
    (nn.MaxPool2d, F.max_pool2d, (1, 2)),
    (nn.AdaptiveAvgPool2d, F.adaptive_avg_pool2d, (1, 2)),
    (nn.AdaptiveMaxPool2d, F.adaptive_max_pool2d, (1, 2)),
])
def test_pool_metadata_layout_shapes_values_input_gradients(functional, module, function, argument):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.pool = module(argument)

        def forward(self, x):
            x = x.transpose(1, 2).unsqueeze(2)
            y = function(x, argument) if functional else self.pool(x)
            return y.flatten(2).transpose(1, 2)

    inputs = (torch.randn(2, 4, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
    engine, _ = _build_check_graph(traced, Model(8))
    assert engine(None, inputs={"x": inputs[0]})[0][0].shape == (2, 2, 3)
    _assert_traced_input_gradient(traced, Model(8), inputs)


@pytest.mark.parametrize("operation", [
    "conv", "batchnorm", "activation", "scale", "offset", "detach", "dropout",
    "add", "multiply", "concat", "repeat", "softmax", "softmax_position", "normalize", "linear", "matmul",
    "slice", "feature_slice",
])
def test_handlers_materialize_metadata_layout_or_reject(operation):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 1)
            self.norm = nn.BatchNorm2d(3, track_running_stats=False)
            self.linear = nn.Linear(4, 4)

        def forward(self, x):
            y = x.transpose(1, 2).unsqueeze(2)
            if operation == "conv":
                y = self.conv(y)
            elif operation == "batchnorm":
                y = self.norm(y)
            elif operation == "activation":
                y = F.gelu(y)
            elif operation == "scale":
                y = y * 2
            elif operation == "offset":
                y = y + 2
            elif operation == "detach":
                y = y.detach() + y
            elif operation == "dropout":
                y = F.dropout(y, p=0.0)
            elif operation == "add":
                y = y + y
            elif operation == "multiply":
                y = y * y
            elif operation == "concat":
                y = torch.cat((y, y), dim=3)
            elif operation == "repeat":
                y = y.repeat_interleave(2, dim=1)
            elif operation == "softmax":
                y = y.softmax(dim=1)
            elif operation == "softmax_position":
                y = y.softmax(dim=-1)
            elif operation == "normalize":
                y = F.normalize(y, dim=1)
            elif operation == "linear":
                y = self.linear(y)
            elif operation == "matmul":
                y = y @ y.transpose(2, 3)
            elif operation == "feature_slice":
                y = y[:, :2]
            elif operation == "slice":
                y = y[:, :, :, :2]
            else:
                raise AssertionError(f"missing handler test operation: {operation}")
            return y.flatten(2).transpose(1, 2)

    inputs = (torch.randn(2, 4, 3),)
    rejected = {"repeat", "softmax", "softmax_position", "normalize",
                "linear", "matmul", "feature_slice"}     # a position slice off a token layout is a crop
    if operation == "repeat":
        native = Model(4)(*inputs)
        expected = inputs[0].repeat_interleave(2, dim=2)
        torch.testing.assert_close(native, expected)
        with pytest.raises(FrontendError, match=r"repeat_interleave: .*non-token physical layout"):
            trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
    elif operation in rejected:
        with pytest.raises(FrontendError, match="non-token physical layout|position axis|position permutation|"
                                               "feature axis|nonstandard position axes|query/key position layout|"
                                               "canonical token layout"):
            trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
    else:
        traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
        _assert_traced_input_gradient(traced, Model(8), inputs)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("layout,shape", [("BF", (2, 4)), ("BTF", (2, 4, 3))])
@pytest.mark.parametrize("operation", ["mean", "select", "slice_flatten", "output"])
def test_handlers_materialize_metadata_only_layout_inserted_position_selection(layout, shape, operation, check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            y = x.unsqueeze(1)
            if operation == "mean":
                return y.mean(1)
            if operation == "select":
                return y[:, 0]
            if operation == "output":
                return y
            return y[:, :1].flatten(1, 2)

    inputs = (torch.randn(*shape),)
    if layout == "BTF" and operation in {"mean", "select"}:    # a position slice off a token layout is a crop
        error = "mean: position_reduce unverified reduction layout" if operation == "mean" \
            else "getitem: position selection requires a canonical token layout"
        with pytest.raises(FrontendError, match=error):
            trace(Model, lambda _: inputs, (4, 8), {"x": layout}, check=check)
        return
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": layout}, check=check)
    _assert_traced_input_gradient(traced, Model(8), inputs)


def test_parameter_bias_preserves_materialized_transpose_layout():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.bias = nn.Parameter(torch.randn(4))

        def forward(self, x):
            return x.transpose(0, 1) + self.bias

    inputs = (torch.randn(2, 3, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
    _assert_traced_input_gradient(traced, Model(8), inputs)


@pytest.mark.parametrize("keep,composition", [(True, "flatten"), (False, "unsqueeze"), (True, "unsqueeze")])
@pytest.mark.parametrize("check", [False, True])
def test_mean_layout_compositions_values_shapes_gradients(keep, composition, check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            y = x.mean(1, keep)
            return y.flatten(1) if composition == "flatten" else y.unsqueeze(1)

    inputs = (torch.randn(2, 3, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=check)
    engine, _ = _build_check_graph(traced, Model(8))
    x = inputs[0].clone().requires_grad_()
    native = x.detach().clone().requires_grad_()
    actual = engine(None, inputs={"x": x})[0][0]
    expected = Model(8)(native)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected)
    cotangent = torch.randn_like(expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x, cotangent)[0],
                               torch.autograd.grad(expected, native, cotangent)[0])


@pytest.mark.parametrize("selector", [0, [0, 2], slice(0, 2), slice(None)])
@pytest.mark.parametrize("feature_selection", [False, True])
@pytest.mark.parametrize("reduce", [False, True])
def test_getitem_none_combined_selection_values_shapes_gradients(selector, feature_selection, reduce):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            y = x[:, None, selector, :2] if feature_selection else x[:, None, selector, :]
            return y.mean(1) if reduce else y

    inputs = (torch.randn(2, 3, 4),)
    if reduce and not isinstance(selector, int):
        with pytest.raises(FrontendError, match="mean: position_reduce unverified reduction layout"):
            trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
        return
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
    _assert_traced_input_gradient(traced, Model(8), inputs)


@pytest.mark.parametrize("keep", [False, True])
def test_mean_multiple_position_axes_executes(keep):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x.mean((1, 2), keep).flatten(1)

    inputs = (torch.randn(2, 3, 5, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTTF"}, check=True)
    _assert_traced_input_gradient(traced, Model(8), inputs)


@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("intervening", [False, True])
@pytest.mark.parametrize("check", [False, True])
def test_mean_sequential_singleton_reduction_executes(keepdim, intervening, check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear = nn.Linear(4, 2)

        def forward(self, x):
            y = x.mean(1, keepdim=keepdim)
            if not keepdim:
                y = y.unsqueeze(1)
            if intervening:
                y = y + y
            return self.linear(y.mean(1))

    inputs = (torch.randn(2, 3, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=check)
    _assert_traced_input_gradient(traced, Model(8), inputs)


@pytest.mark.parametrize("operation", ["add", "mul", "lerp"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("check", [False, True])
def test_mean_equal_shape_broadcast_layout_values_and_both_gradients(operation, reverse, check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.3))

        def forward(self, x, y):
            a, b = x.mean(1).unsqueeze(1), y.transpose(0, 1)
            if reverse:
                a, b = b, a
            if operation == "lerp":
                return torch.lerp(a, b, self.weight)
            return a + b if operation == "add" else a * b

    inputs = (torch.randn(2, 3, 4), torch.randn(1, 2, 4))     # y positions-first: its transpose meets x's samples
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF", "y": "TBF"}, check=check)
    engine, _ = _build_check_graph(traced, Model(8))
    actual_inputs = tuple(x.clone().requires_grad_() for x in inputs)
    native_inputs = tuple(x.clone().requires_grad_() for x in inputs)
    actual = engine(None, inputs=dict(zip(("x", "y"), actual_inputs)))[0][0]
    expected = Model(8)(*native_inputs)
    assert actual.shape == expected.shape == (2, 1, 4)
    torch.testing.assert_close(actual, expected)
    cotangent = torch.randn_like(expected)
    for got, want in zip(torch.autograd.grad(actual, actual_inputs, cotangent),
                         torch.autograd.grad(expected, native_inputs, cotangent)):
        torch.testing.assert_close(got, want)


def test_position_reduce_owns_reduction_and_statistical_rejection():
    from tensor_engine.primitives import of

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x.mean(1)

    traced = trace(Model, lambda _: (torch.randn(2, 3, 4),), (4, 8), {"x": "BTF"})
    op = next(op for op in traced.graph.ops if op.output.name == "mean")
    assert op.kind == "position_reduce"
    primitive = of(op)
    assert primitive.value_preserving_inputs(op) == ()
    with pytest.raises(DerivationError, match="mean.*position covariance"):
        primitive.predict(op, [(1.0, 0.0)], None)
    with pytest.raises(DerivationError, match="mean.*first-step gradient"):
        primitive.first_step(op, None, None, None)


@pytest.mark.parametrize("axis", [1, 2, -2])
@pytest.mark.parametrize("check", [False, True])
def test_cat_multiple_position_axes_records_physical_axis(axis, check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return torch.cat((x, x + 1), dim=axis).flatten(1, 2)

    x = torch.arange(48, dtype=torch.float32).reshape(2, 2, 3, 4)
    traced = trace(Model, lambda _: (x,), (4, 8), {"x": "BTTF"}, check=check)
    concat = next(op for op in traced.graph.ops if op.kind == "concat")
    assert concat.attrs["physical_axis"] == axis % x.ndim


@pytest.mark.parametrize("axis", [2, -1])
def test_graph_position_reduce_rejects_feature_dimension_even_when_it_grows(axis):
    from tensor_engine.graph import Graph

    graph = Graph()
    width = graph.dim("width", width=1)
    x = graph.input("x", width, encoding="dense")
    with pytest.raises(DerivationError, match="mean.*feature-axis reduction"):
        graph.position_reduce(x, "mean", axes=(axis,), keepdim=True)


@pytest.mark.parametrize("kind", ["adaptive_avg", "adaptive_max", "avg", "max"])
def test_graph_pool_rejects_actual_growing_spatial_dimension(kind):
    from tensor_engine.graph import Graph

    graph = Graph()
    width = graph.dim("width", width=1)
    x = graph.input("x", width, encoding="dense")
    spatial = graph.reshape(x, x.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", 1, width, 1), source_batch_axis=0)
    config = {"kind": kind, "output_size": 1} if kind.startswith("adaptive") else {
        "kind": kind, "kernel_size": 1}
    with pytest.raises(DerivationError, match="pool.*fixed pooled count.*width"):
        graph.spatial_pool(spatial, "pool", config)


def test_graph_position_reduce_rejects_unverified_reshape():
    from tensor_engine.graph import Graph

    graph = Graph()
    x = graph.input("x", graph.dim("fixed"), encoding="dense")
    x = graph.reshape(x, x.dims, "unknown", order=(0,))
    with pytest.raises(ValueError, match="mean.*unverified reduction layout"):
        graph.position_reduce(x, "mean")


def test_graph_position_reduce_empty_axes_rejects_unverified_batch_reduction():
    from tensor_engine.graph import Graph

    graph = Graph()
    x = graph.input("x", graph.dim("width", width=1), encoding="dense")
    with pytest.raises(ValueError, match="mean.*unverified reduction dimension batch"):
        graph.position_reduce(x, "mean", axes=())


def test_graph_position_reduce_keeps_layout_through_entrywise_op():
    from tensor_engine.graph import Graph
    from tensor_engine.exponents import ONE

    graph = Graph()
    width = graph.dim("width", width=1)
    x = graph.input("x", width, encoding="dense")
    x = graph.reshape(x, x.dims, "spatial")
    x.producer.attrs.update(physical_shape=("batch", ONE, width), source_batch_axis=0)
    x = graph.add(x, x, "add")
    mean = graph.position_reduce(x, "mean")
    assert x.physical_layout == ("batch", ONE, width)
    assert mean.physical_layout == ("batch", width)


@pytest.mark.parametrize("check", [False, True])
def test_cat_single_position_axis_unequal_parts_values_and_gradient_order(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x, y):
            return torch.cat((2 * x, 3 * y), dim=1)

    inputs = (torch.arange(16, dtype=torch.float32).reshape(2, 2, 4),
              torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) + 100)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF", "y": "BTF"}, check=check)
    engine, _ = _build_check_graph(traced, Model(4))
    actual_inputs = tuple(x.clone().requires_grad_() for x in inputs)
    native_inputs = tuple(x.clone().requires_grad_() for x in inputs)
    actual = engine(None, inputs=dict(zip(("x", "y"), actual_inputs)))[0][0]
    expected = Model(4)(*native_inputs)
    torch.testing.assert_close(actual, expected)
    cotangent = torch.arange(expected.numel(), dtype=expected.dtype).reshape_as(expected)
    for got, want in zip(torch.autograd.grad(actual, actual_inputs, cotangent),
                         torch.autograd.grad(expected, native_inputs, cotangent)):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("check", [False, True])
def test_batch_position_transpose_values_shapes_input_gradients(check):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(3, width)

        def forward(self, x):
            return self.proj(x).transpose(0, 1)

    inputs = (torch.randn(2, 5, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=check, objective=CROSS_ENTROPY)
    _assert_traced_input_gradient(traced, Model(8), inputs, width=8)


@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("axis", [2, -1])
@pytest.mark.parametrize("physical", [False, True])
def test_graph_position_reduce_fixed_feature_rejects_before_downstream_execution(keepdim, axis, physical):
    from tensor_engine import Graph

    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    if physical:
        x = graph.reshape(x, x.dims, "physical")
        x.producer.attrs["physical_shape"] = ("batch", 3, feature)
    with pytest.raises(DerivationError, match="mean.*feature-axis reduction.*output dimensions"):
        reduced = graph.position_reduce(x, "mean", axes=(axis,), keepdim=keepdim)
        graph.linear(reduced, graph.dim("out"), "downstream")


@pytest.mark.parametrize("keepdim", [False, True])
def test_position_reduce_equal_fixed_position_feature_sizes(keepdim):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x.mean(1, keepdim=keepdim)

    inputs = (torch.randn(2, 4, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"})
    _assert_traced_input_gradient(traced, Model(8), inputs)


@pytest.mark.parametrize("operation", ["mean", "sum"])
def test_fused_position_reduction_constant_executes(operation):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.projection = nn.Linear(3, width)

        def forward(self, x):
            return getattr(self.projection(x), operation)(1) * 3.0

    inputs = (torch.randn(2, 4, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=True, objective=CROSS_ENTROPY)
    _assert_traced_input_gradient(traced, Model(8), inputs, width=8)
    op = next(op for op in traced.graph.ops if op.kind == "position_reduce")
    assert op.attrs["base_factor"] == 3.0


@pytest.mark.parametrize("operation", ["mean", "sum"])
@pytest.mark.parametrize("keepdim", [False, True])
def test_feature_reduction_executes_values_and_gradients(operation, keepdim):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.projection = nn.Linear(3, width)

        def forward(self, x):
            value = self.projection(x)
            return getattr(value, operation)(-1, keepdim=keepdim)

    inputs = (torch.randn(2, 4, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=True)
    _assert_traced_input_gradient(traced, Model(8), inputs, width=8)
    op = next(op for op in traced.graph.ops if op.kind == "feature_reduce")
    assert op.attrs["operation"] == operation
    assert op.attrs["keepdim"] is keepdim


@pytest.mark.parametrize("scaled", ["mean_times_constant", "sum_over_width"])
def test_fused_feature_reduction_factor_executes_and_derives_as_written(scaled):
    """A constant fused into a feature reduction (`x.mean(-1) * c`, `x.sum(-1) / width`) is executed (the graph check
    and the values) and derives the scale of the reduction it equals (the plain mean)."""
    class Model(nn.Module):
        def __init__(self, width, how=scaled):
            super().__init__()
            self.width, self.how = width, how
            self.projection, self.readout = nn.Linear(3, width), nn.Linear(1, 4)

        def forward(self, x):
            value = self.projection(x)
            if self.how == "mean_times_constant":
                reduced = value.mean(-1, keepdim=True) * 3.0
            elif self.how == "sum_over_width":
                reduced = value.sum(-1, keepdim=True) / self.width
            else:
                reduced = value.mean(-1, keepdim=True)
            return self.readout(reduced)

    inputs = (torch.randn(2, 4, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=True)
    _assert_traced_input_gradient(traced, Model(8), inputs, width=8)
    op = next(op for op in traced.graph.ops if op.kind == "feature_reduce")
    assert op.has_factor and op.factor.get("width") == -1
    plain = trace(lambda width: Model(width, "plain"), lambda _: inputs, (4, 8), {"x": "BTF"}, check=True)
    plain_op = next(op for op in plain.graph.ops if op.kind == "feature_reduce")
    assert derive_for(traced.graph, ADAM).forward[op.output.name] == \
        derive_for(plain.graph, ADAM).forward[plain_op.output.name]


@pytest.mark.parametrize("operation", ["mean", "sum"])
@pytest.mark.parametrize("keepdim", [False, True])
def test_permuted_feature_reduction_executes_values_and_gradients(operation, keepdim):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            reduced = getattr(x, operation)(3, keepdim=keepdim)
            return reduced.sum(1)

    def inputs(model):
        return (torch.randn(2, model.width, 3, 5),)

    traced = trace(Model, inputs, (4, 8), {"x": "BFTF"}, check=True)
    _assert_traced_input_gradient(traced, Model(8), inputs(Model(8)), width=8)
    op = next(op for op in traced.graph.ops
              if op.kind == "feature_reduce" and op.attrs["reduce_axes"] == (3,))
    assert op.attrs["operation"] == operation
    assert op.attrs["keepdim"] is keepdim
    assert op.attrs["reduce_axes"] == (3,)
    expected_layout = list(op.inputs[0].physical_layout)
    if keepdim:
        expected_layout[3] = op.output.dims[-1]
    else:
        expected_layout.pop(3)
    assert op.output.physical_layout == tuple(expected_layout)


def test_noncanonical_position_reduce_and_exact_dtype_execute():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.projection = nn.Linear(3, width)
            self.downstream = nn.Linear(width, 2)

        def forward(self, x):
            return self.downstream(self.projection(x).mean((0, 2), dtype=x.dtype))

    inputs = (torch.randn(5, 2, 7, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "TBTF"}, check=True)
    _assert_traced_input_gradient(traced, Model(8), inputs, width=8)
    op = next(op for op in traced.graph.ops if op.kind == "position_reduce")
    assert op.attrs["reduce_axes"] == (0, 2)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("keepdim", [False, True])
def test_position_sum_executes_values_and_gradients(functional, keepdim):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            if functional:
                return torch.sum(x, dim=1, keepdim=keepdim)
            return x.sum(1, keepdim=keepdim)

    inputs = (torch.randn(2, 3, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=True)
    _assert_traced_input_gradient(traced, Model(8), inputs)
    op = next(op for op in traced.graph.ops if op.kind == "position_reduce")
    assert op.attrs["operation"] == "sum"
    assert op.attrs["factor"] == Mono()


def test_reduction_missing_rules_reject_precisely():
    class DtypeChange(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x.mean(-1, dtype=torch.float64)

    class Maximum(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return x.amax(1)

    with pytest.raises(FrontendError, match="mean.*dtype must equal the input dtype"):
        trace(DtypeChange, lambda _: (torch.randn(2, 3, 4),), (4, 8), {"x": "BTF"})
    with pytest.raises(FrontendError, match="amax.*winner-dependent reduction and backward rule"):
        trace(Maximum, lambda _: (torch.randn(2, 3, 4),), (4, 8), {"x": "BFT"})


def test_growing_maximum_is_rejected_without_a_stated_tail_law():
    class Maximum(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return x.amax(1)

    def inputs(model):
        return (torch.randn(2, model.width, 3),)

    with pytest.raises(FrontendError, match=r"amax.*depends on the input law.s tail.*no such law is stated"):
        trace(Maximum, inputs, (4, 8), {"x": "BTF"})


@pytest.mark.parametrize(("module", "function", "argument"), [
    (nn.AvgPool2d, F.avg_pool2d, 4),
    (nn.MaxPool2d, F.max_pool2d, 4),
    (nn.AdaptiveAvgPool2d, F.adaptive_avg_pool2d, 1),
    (nn.AdaptiveMaxPool2d, F.adaptive_max_pool2d, 1),
])
@pytest.mark.parametrize("functional", [False, True])
def test_pool_equal_fixed_feature_position_sizes_downstream(module, function, argument, functional):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.pool = module(argument)
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            pooled = function(x, argument) if functional else self.pool(x)
            return self.head(pooled.flatten(1))

    inputs = (torch.randn(2, 4, 4, 4),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BCHW"})
    _assert_traced_input_gradient(traced, Model(8), inputs)
@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("operation", ["repeat_interleave", "repeat", "expand", "feature_chain"])
def test_mean_unsqueeze_repeat_shapes_values_input_gradients(check, operation):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            y = x.mean(1, keepdim=True).unsqueeze(2)
            if operation == "feature_chain":
                return y.repeat_interleave(2, dim=3).repeat_interleave(2, dim=2)
            if operation == "repeat_interleave":
                return y.repeat_interleave(2, dim=2)
            if operation == "repeat":
                return y.repeat(1, 1, 2, 1)
            return y.expand(-1, -1, 2, -1)

    inputs = (torch.randn(2, 4, 3),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"x": "BTF"}, check=check)
    engine, _ = _build_check_graph(traced, Model(4))
    actual = engine(None, inputs={"x": inputs[0]})[0][0]
    assert actual.shape == (2, 1, 2, 6 if operation == "feature_chain" else 3)
    torch.testing.assert_close(actual, Model(4)(*inputs))
    _assert_traced_input_gradient(traced, Model(4), inputs)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("operation", ["reshape", "view"])
def test_runtime_ids_reshape_view_before_embedding(check, operation):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embedding = nn.Embedding(7, width)

        def forward(self, ids):
            if operation == "reshape":
                ids = ids.reshape(ids.shape[0], ids.shape[1])
            else:
                ids = ids.view(ids.shape[0], ids.shape[1])
            return self.embedding(ids)

    inputs = (torch.tensor([[0, 1, 2], [3, 4, 5]]),)
    traced = trace(Model, lambda _: inputs, (4, 8), {"ids": "BT"}, check=check, objective=CROSS_ENTROPY)
    model = Model(4).double()
    engine, _ = _build_check_graph(traced, model)
    graph_input = next(iter(traced.integer_inputs))
    actual = engine(None, inputs={graph_input: F.one_hot(inputs[0], 7).double()})[0][0]
    torch.testing.assert_close(actual, model(*inputs).double())


@pytest.mark.parametrize("functional", [False, True])
def test_runtime_ids_embedding_physical_reshape_uses_graph_input_lineage(functional):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            if functional:
                self.weight = nn.Parameter(torch.randn(7, width))
            else:
                self.embedding = nn.Embedding(7, width)

        def forward(self, ids):
            embedded = F.embedding(ids, self.weight) if functional else self.embedding(ids)
            return embedded.transpose(0, 1).reshape(ids.shape[1], ids.shape[0], embedded.shape[2])

    example_ids = torch.tensor([[0, 1, 2], [3, 4, 5]])
    traced = trace(Model, lambda _: (example_ids,), (4, 8), {"ids": "BT"}, objective=CROSS_ENTROPY)
    model = Model(4).double()
    engine, _ = _build_check_graph(traced, model)
    graph_input = next(iter(traced.integer_inputs))
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    assert reshape.attrs["physical_shape"][1] == ("input", graph_input, 1)

    for ids in (example_ids, torch.tensor([[0, 1, 2, 3, 4], [5, 6, 0, 1, 2]])):
        encoded = F.one_hot(ids, 7).double()
        actual = engine(None, inputs={graph_input: encoded})[0][0]
        torch.testing.assert_close(actual, model(ids).double())
        actual_from_ids = engine(ids)[0][0]
        torch.testing.assert_close(actual_from_ids, model(ids).double())


def test_graph_model_rejects_runtime_lineage_outside_graph_inputs():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embedding = nn.Embedding(7, width)

        def forward(self, ids):
            embedded = self.embedding(ids)
            return embedded.transpose(0, 1).reshape(ids.shape[1], ids.shape[0], embedded.shape[2])

    ids = torch.tensor([[0, 1, 2], [3, 4, 5]])
    traced = trace(Model, lambda _: (ids,), (4, 8), {"ids": "BT"}, objective=CROSS_ENTROPY)
    reshape = next(op for op in traced.graph.ops if "physical_shape" in op.attrs)
    physical_shape = list(reshape.attrs["physical_shape"])
    physical_shape[1] = ("input", "fx_ids", 1)
    reshape.attrs["physical_shape"] = tuple(physical_shape)
    with pytest.raises(ValueError, match=f"{reshape.output.name}.*fx_ids.*not a graph input"):
        _build_check_graph(traced, Model(4).double())


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("shape", [(2, 1, 3), (6,)])
def test_runtime_ids_reshape_noncanonical_embedding_rejects(check, shape):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embedding = nn.Embedding(7, width)

        def forward(self, ids):
            return self.embedding(ids.reshape(shape))

    with pytest.raises(FrontendError, match="reshape.*integer.*layout"):
        trace(Model, lambda _: (torch.zeros(2, 3, dtype=torch.long),), (4, 8), {"ids": "BT"}, check=check)


@pytest.mark.parametrize("operation", ["pad", "interpolate"])
def test_spatial_extent_transform_executes_at_changed_size_with_gradients(operation):
    class SpatialTransform(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.projection = nn.Conv2d(2, width, 1, bias=False)

        def forward(self, x):
            x = self.projection(x)
            if operation == "pad":
                x = F.pad(x, (-1, 2, -2, 1), mode="constant", value=0.25)
            else:
                x = F.interpolate(x, scale_factor=(2, 3), mode="nearest")
            x = x.permute(2, 0, 3, 1)
            return x.reshape(x.shape[0], x.shape[1], x.shape[2], self.projection.out_channels)

    def example(model):
        return (torch.randn(2, 2, 4, 5),)

    traced = trace(SpatialTransform, example, (3, 5), {"x": "BCHW"}, check=True, objective=CROSS_ENTROPY)
    transform = next(op for op in traced.graph.ops if op.kind == "spatial_transform")
    primitive = of(transform)
    assert not primitive.keeps_entries(transform)
    assert primitive.value_preserving_inputs(transform) == ()
    with pytest.raises(DerivationError, match=f"{transform.output.name}.*moment"):
        primitive.predict(transform, [(1.0, 0.0)], None)
    with pytest.raises(DerivationError, match=f"{transform.output.name}.*first-step"):
        primitive.first_step(transform, [], None, None)
    spatial = (("add", ("input", "x", 2), -1), ("add", ("input", "x", 3), 1)) if operation == "pad" else (
        ("mul", ("input", "x", 2), 2), ("mul", ("input", "x", 3), 3))
    assert transform.attrs["physical_shape"][2:] == spatial
    downstream = [op for op in traced.graph.ops if op.kind == "reshape" and "physical_shape" in op.attrs][-1]
    assert downstream.attrs["physical_shape"][:3] == (spatial[0], "batch", spatial[1])

    model = SpatialTransform(5).double()
    inputs = (torch.randn(3, 2, 7, 6, dtype=torch.double),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 5}))

    engine, _ = _build_check_graph(traced, model, traced.ratios({"width": 5}), gm)
    module_input = inputs[0].detach().clone().requires_grad_()
    graph_input = inputs[0].detach().clone().requires_grad_()
    expected = model(module_input)
    _, values = engine(None, inputs={"x": graph_input}, record=True, retain_grad=True)
    actual = values[traced.graph.return_inputs[0].name][-1]
    projection = torch.randn_like(expected)
    expected_input, expected_parameter = torch.autograd.grad(
        (expected * projection).sum(), (module_input, model.projection.weight))
    actual_input, actual_parameter = torch.autograd.grad(
        (actual * projection).sum(), (graph_input, engine.params["projection.weight__0"]))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input, expected_input)
    torch.testing.assert_close(actual_parameter.reshape_as(expected_parameter), expected_parameter)


@pytest.mark.parametrize("operation", ["pad", "interpolate"])
@pytest.mark.parametrize("trace_path", ["export", "fallback"])
def test_exported_spatial_extent_transform_executes_with_gradients(operation, trace_path):
    class SpatialTransform(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            if trace_path == "fallback":
                assert x.shape[2] <= 8
            if operation == "pad":
                return F.pad(x, (-1, 2, -2, 1), mode="constant", value=0.25)
            return F.interpolate(x, scale_factor=(2, 3), mode="nearest")

    def example(model):
        return (torch.randn(2, 3, 4, 5),)

    use_export = trace_path == "export"
    traced = trace(SpatialTransform, example, (3, 5), {"x": "BCHW"}, use_export=use_export)
    model = SpatialTransform(5).double()
    module_input = torch.randn(3, 3, 7, 6, dtype=torch.double, requires_grad=True)
    graph_input = module_input.detach().clone().requires_grad_()
    inputs = (graph_input,)
    gm = _symbolic_trace(model, inputs, use_export=use_export)
    spatial_node = next(node for node in gm.graph.nodes
                        if _is_pad_target(node.target) or _is_interpolate_target(node.target))
    assert (_is_pad_target(spatial_node.target) if operation == "pad"
            else _is_interpolate_target(spatial_node.target))
    if trace_path == "fallback" and operation == "pad":
        assert spatial_node.target is torch._C._nn.pad
    recorder = _Recorder(gm)
    recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 5}))

    engine, _ = _build_check_graph(traced, model, traced.ratios({"width": 5}), gm)
    expected = model(module_input)
    _, values = engine(None, inputs={"x": graph_input}, record=True, retain_grad=True)
    actual = values[traced.graph.return_inputs[0].name][-1]
    projection = torch.randn_like(expected)
    expected_input, = torch.autograd.grad((expected * projection).sum(), (module_input,))
    actual_input, = torch.autograd.grad((actual * projection).sum(), (graph_input,))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input, expected_input)


@pytest.mark.parametrize("operation, first, second", [
    ("pad", ((1, 0), 0.25), ((2, 0), 0.25)),
    ("pad", ((1, 0), 0.25), ((1, 0), 0.5)),
    ("pad", ((1, 0, 0, 0), "constant", 0.25), ((1, 0, 0, 0), "reflect", 0.25)),
    ("interpolate", (2, "nearest", None, None, False), (3, "nearest", None, None, False)),
    ("interpolate", (2, "bilinear", False, None, False), (2, "bilinear", True, None, False)),
    ("interpolate", (2, "nearest", None, None, False), (2, "nearest", None, False, False)),
    ("interpolate", (2, "bilinear", False, None, False), (2, "bilinear", False, None, True)),
])
def test_spatial_extent_transform_rejects_differing_literals(operation, first, second):
    class Differing(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            option = first if self.width == 3 else second
            if operation == "pad":
                pad, mode, value = option if len(option) == 3 else (option[0], "constant", option[1])
                return F.pad(x, pad, mode=mode, value=value if mode == "constant" else None)
            scale, mode, align, recompute, antialias = option
            return F.interpolate(x, scale_factor=scale, mode=mode, align_corners=align,
                                 recompute_scale_factor=recompute, antialias=antialias)

    message = "padding" if operation == "pad" else "interpolation"
    with pytest.raises(FrontendError, match=message + " literals differ"):
        trace(Differing, lambda model: (torch.randn(2, 3, 4, 5),), (3, 5), {"x": "BCHW"})


@pytest.mark.parametrize("operation", ["pad", "interpolate"])
def test_spatial_extent_transform_accepts_same_literals_across_builds(operation):
    class Same(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            if operation == "pad":
                return F.pad(x, (-1, 2), value=0.25)
            return F.interpolate(x, scale_factor=(2, 3), mode="nearest", recompute_scale_factor=False)

    trace(Same, lambda model: (torch.randn(2, 3, 4, 5),), (3, 5), {"x": "BCHW"})


@pytest.mark.parametrize("scale", [True, (2, True)])
def test_spatial_interpolate_rejects_boolean_scale_factor(scale):
    class BooleanScale(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return F.interpolate(x, scale_factor=scale, mode="nearest")

    with pytest.raises(FrontendError, match="fixed positive integer"):
        trace(BooleanScale, lambda model: (torch.randn(2, 3, 4, 5),), (3, 5), {"x": "BCHW"})


@pytest.mark.parametrize("pad", [True, (1, True)])
def test_spatial_pad_rejects_boolean_amount(pad):
    class BooleanPad(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return F.pad(x, pad)

    with pytest.raises(FrontendError, match="integer padding"):
        trace(BooleanPad, lambda model: (torch.randn(2, 3, 4, 5),), (3, 5), {"x": "BCHW"})


def test_spatial_pad_rejects_nonpositive_traced_extent():
    class EmptyCrop(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, x):
            return F.pad(x, (-3, -3))

    with pytest.raises(FrontendError, match="pad.*positive output spatial extents"):
        trace(EmptyCrop, lambda model: (torch.randn(2, 3, 4, model.width + 3),),
              (3, 4), {"x": "BCHW"})


def test_spatial_pad_rejects_constant_only_output_axis():
    class ConstantOnly(nn.Module):
        def __init__(self, width):
            super().__init__()

        def forward(self, x):
            return F.pad(x, (-4, 1), value=0.0)

    with pytest.raises(
            FrontendError,
            match=r"pad.*cropping removes every source entry on spatial axis 3 in a build"):
        trace(ConstantOnly, lambda _: (torch.randn(2, 3, 4, 4),), (3, 5), {"x": "BCHW"})


def test_pure_crop_ignores_its_pad_value():
    from tensor_engine.graph import Graph
    from tensor_engine.primitives.spatial_transform import SpatialTransform
    g = Graph()
    x = g.input("x", (g.dim("width", width=1),), encoding="dense")
    crop = g.spatial_transform(x, "crop", ("pad", (-1, 0), 0.25)).producer
    pad = g.spatial_transform(x, "pad", ("pad", (1, 0), 0.25)).producer
    rule = SpatialTransform()
    assert rule.rescaling(crop).homogeneous == (0,) and rule.rescaling(pad).homogeneous == ()
    assert rule.coordinate_scale_input(crop, None) == 0 and rule.coordinate_scale_input(pad, None) is None
    assert rule.forward_zero(crop, [True], None) and not rule.forward_zero(pad, [True], None)


def test_cross_attention_key_count_is_the_source_extent_without_appended_positions():
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, batch_first=True)

        def forward(self, q, source):
            return self.attn(q, source, source, need_weights=False)[0]

    def example(model):
        return torch.randn(2, 3, model.attn.embed_dim), torch.randn(2, 5, model.attn.embed_dim)

    traced = trace(Attention, example, (8, 16), {"q": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
    attention_ops = [op for op in traced.graph.ops if op.kind in ("contract", "softmax", "attend")]
    extents = {("q", 1): (3, Mono()), ("source", 1): (5, Mono())}
    assert [(op.kind, _context(3, extents).position_count(op.attrs["position_count"]))
            for op in attention_ops] == [("contract", 5), ("softmax", 5), ("attend", 5)]
    softmax_op = attention_ops[1]
    from tensor_engine.primitives.keymask import Visibility
    from tensor_engine.step_constants import Stat, StepContext

    sc = StepContext(_context(3, extents, notes={softmax_op.output: (0.0, Visibility("none"))}), 2, 3, tracked=frozenset())
    rows = of(softmax_op).first_step(softmax_op, [Stat(1.0, positions=3)], None, sc).backward(
        Stat(1.0, positions=3))[0].score_rows
    assert rows.visible.shape == (3, 5) and rows.visible.all()


def test_matmul_cross_attention_key_count_is_the_source_extent():
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q = nn.Linear(width, width)
            self.k = nn.Linear(width, width)
            self.v = nn.Linear(width, width)

        def forward(self, x, source):
            scores = self.q(x) @ self.k(source).transpose(-2, -1)
            return torch.softmax(scores, dim=-1) @ self.v(source)

    traced = trace(Attention, lambda model: (torch.randn(2, 5, model.q.in_features),
                                             torch.randn(2, 3, model.q.in_features)),
                   (8, 16), {"x": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
    assert traced.graph.position_extents == {("x", 1): (5, Mono()), ("source", 1): (3, Mono())}
    attention_ops = [op for op in traced.graph.ops if op.kind in ("contract", "softmax", "attend")]
    assert [(op.kind, _context(5, traced.graph.position_extents).position_count(op.attrs["position_count"]))
            for op in attention_ops] == [("contract", 3), ("softmax", 3), ("attend", 3)]


# unit test only: every traced route gives attention operands an input lineage (parameters cannot be attention operands)
def test_axes_without_lineage_need_equal_traced_extents():
    from types import SimpleNamespace

    from tensor_engine.frontend import Axis, checked_key_count

    n, bare = SimpleNamespace(name="attn"), Axis("pos")
    assert checked_key_count(n, bare, bare, (4, 8), (4, 8)) is None
    with pytest.raises(FrontendError, match=r"attn: attention query extents \(4, 8\) and key extents \(6, 12\) differ"):
        checked_key_count(n, bare, bare, (4, 8), (6, 12))


def test_self_attention_lineage_in_either_operand_order_records_no_key_count():
    from tensor_engine.frontend import Axis, finite_key_count

    a, b = ("input", "x", 1), ("input", "x", 2)
    for query, key in ((("mul", a, b), ("mul", b, a)), (("mul", b, a), ("mul", a, b))):
        assert finite_key_count(Axis("pos", runtime_position=query), Axis("pos", runtime_position=key)) is None
    assert finite_key_count(Axis("pos", runtime_position=a), Axis("pos", runtime_position=("add", a, 1))) == ("add", a, 1)


def test_traced_input_extents_reach_attention_predictions_and_first_step():
    from tensor_engine.primitives.attend import attend_out
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape

    def model_of(bias_kv, query_len, source_len):
        class Attention(nn.Module):
            def __init__(self, width):
                super().__init__()
                self.attn = nn.MultiheadAttention(width, 2, bias=False, batch_first=True, add_bias_kv=bias_kv,
                                                  kdim=2 * width, vdim=2 * width)
                self.head = nn.Linear(width, 5)

            def forward(self, q, source):
                return self.head(self.attn(q, source, source, need_weights=False)[0])

        traced = trace(Attention, lambda model: (torch.randn(2, query_len, model.head.in_features),
                                                 torch.randn(2, source_len, 2 * model.head.in_features)),
                       (8, 16), {"q": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
        derivation = derive_for(traced.graph, ADAM)
        base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
        return traced, GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                                  Shape(base, traced.ratios({"width": 8}), {}))

    from tensor_engine.primitives.keymask import Visibility

    traced, model = model_of(True, 3, 5)
    predicted = model.predicted_rms(3, with_rho=True)
    value_rms, value_rho = predicted["attn_v_append"][0]
    assert predicted["attn_attended"][0][0] == pytest.approx(
        attend_out(3, 6, predicted["attn_scores"][0][0], value_rms, value_rho, Visibility("none"))[0])
    with _rejects_random_appended_keys():
        step_constants(model, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS)
    traced.graph.position_extents.clear()
    with pytest.raises(ValueError, match="concrete extent for input 'source' axis"):
        model.predicted_rms(3)
    traced, model = model_of(False, 3, 3)
    assert step_constants(model, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS).params
    traced, model = model_of(False, 3, 5)
    assert step_constants(model, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS).params[("attn.k_proj_weight", 0)].law.delta.positions == 5


def _rejects_random_appended_keys():
    """A random bias_k gives the appended position energy and a part shared by every sequence: the position concat lacks
    the joint law of its two parts."""
    return pytest.raises(DerivationError, match=r"several parts carrying signal: their uses' cross-part correlation")


@pytest.mark.parametrize("zero_readout", [False, True], ids=["readout", "zero_readout"])    # zero: no backward signal
@pytest.mark.parametrize("option", ["zero_attn", "bias_k", "zero_bias_k"])
def test_multihead_attention_appended_zero_keys_have_first_step_constants(option, zero_readout):
    """An appended zero key / value (add_zero_attn, zero-initialised bias_k / bias_v) is a constant key of the score rows
    and a zero value (`softmax.ScoreClasses`): the projections step on the source extent (6, not the 7 keys), zero bias_k /
    bias_v step on their one position, under the score-row law. A random bias_k still rejects."""
    from tensor_engine.primitives.softmax import SCORE_ROWS
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape

    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, bias=False, batch_first=True, add_bias_kv=option != "zero_attn",
                                              add_zero_attn=option == "zero_attn", kdim=2 * width, vdim=2 * width)
            if option == "zero_bias_k":
                nn.init.zeros_(self.attn.bias_k)
                nn.init.zeros_(self.attn.bias_v)
            self.head = nn.Linear(width, 5)
            if zero_readout:
                nn.init.zeros_(self.head.weight)

        def forward(self, q, source):
            return self.head(self.attn(q, source, source, need_weights=False)[0])

    traced = trace(Attention, lambda model: (torch.randn(2, 4, model.head.in_features),
                                             torch.randn(2, 6, 2 * model.head.in_features)),
                   (8, 16), {"q": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, traced.ratios({"width": 8}), {}))
    if option == "bias_k":
        with _rejects_random_appended_keys():
            step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
        return
    result = step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    if zero_readout:            # nothing reaches the attention: only the readout steps
        assert {name for name, _ in result.params} == {"head.weight", "head.bias"}
        return
    positions = {name: step.law.delta.positions for (name, _), step in result.params.items()}
    assert {name: positions[name] for name in ("attn.q_proj_weight", "attn.k_proj_weight", "attn.v_proj_weight")} == {
        "attn.q_proj_weight": 4, "attn.k_proj_weight": 6, "attn.v_proj_weight": 6}
    biases = {"attn.bias_k", "attn.bias_v"}
    assert biases <= positions.keys() if option == "zero_bias_k" else not biases & positions.keys()
    assert all(positions[name] == 1 and result.params[(name, 0)].gain > 0 for name in biases & positions.keys())
    assert SCORE_ROWS in result.stated


def test_window_attention_scores_keep_the_stored_key_count():
    class Window(nn.Module):
        def __init__(self, width, length):
            super().__init__()
            self.width = width
            self.length = length
            allowed = torch.arange(5 * length)[None, :] <= torch.arange(3 * length)[:, None]
            self.register_buffer("mask", allowed & (torch.arange(3 * length)[:, None]
                                                    - torch.arange(5 * length)[None, :] < 2))

        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)

    example = lambda m: (torch.randn(2, 3 * m.length, m.width),  # noqa: E731
                         torch.randn(2, 5 * m.length, m.width), torch.randn(2, 5 * m.length, m.width))
    traced = trace(Window, example, widths=None, axes={"width": (8, 16), "length": (1, 2)},
                   layouts={name: "BTF" for name in ("q", "k", "v")}, objective=CROSS_ENTROPY)
    ops = {op.kind: op for op in traced.graph.ops}
    for length in (1, 2):           # the key count follows the length axis (5 per unit length)
        ctx = _context(3 * length, traced.graph.position_extents, {"width": 1, "length": length})
        assert [ctx.position_count(ops[kind].attrs["position_count"]) for kind in ("contract", "softmax", "attend")] \
            == [5 * length] * 3
    assert ops["keymask"].attrs["count"] == 2


def test_extent_canonicalisation_flattens_associative_trees_and_folds_literals():
    from tensor_engine.frontend import Axis, finite_key_count

    a, b, c = (("input", "x", k) for k in range(3))
    axis = lambda extent: Axis("pos", runtime_position=extent)  # noqa: E731
    left = ("add", ("add", a, b), ("add", c, 1), 2)
    right = ("add", 3, c, ("add", b, a))
    assert finite_key_count(axis(left), axis(right)) is None
    assert finite_key_count(axis(("mul", ("mul", a, 2), ("mul", b, 3))), axis(("mul", 6, b, a))) is None
    assert finite_key_count(axis(left), axis(("add", 4, c, b, a))) == ("add", a, b, c, 4)


def test_chained_matmul_cross_attention_keeps_query_lineage_and_source_key_count():
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q = nn.Linear(width, width)
            self.k = nn.Linear(width, width)
            self.v = nn.Linear(width, width)

        def forward(self, x, source):
            k, v = self.k(source).transpose(-2, -1), self.v(source)
            first = torch.softmax(self.q(x) @ k, dim=-1) @ v
            return torch.softmax(first @ k, dim=-1) @ v

    traced = trace(Attention, lambda model: (torch.randn(2, 5, model.q.in_features),
                                             torch.randn(2, 3, model.q.in_features)),
                   (8, 16), {"x": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
    attention_ops = [op for op in traced.graph.ops if op.kind in ("contract", "softmax", "attend")]
    assert len(attention_ops) == 6
    assert [_context(5, traced.graph.position_extents).position_count(op.attrs["position_count"])
            for op in attention_ops] == [3] * 6


def test_shared_key_projection_merge_keeps_unequal_source_extent():
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape

    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q, self.q2, self.k = (nn.Linear(width, width, bias=False) for _ in range(3))
            self.head, self.head2 = nn.Linear(width, 5, bias=False), nn.Linear(width, 5, bias=False)

        def forward(self, x, source):
            # two attentions share the key projection; their queries read x only (a query read from the first's output
            # refuses: `test_a_query_read_from_an_attention_over_the_shared_key_refuses_its_first_step`)
            key = self.k(source).transpose(-2, -1)
            first = torch.softmax(self.q(x) @ key, dim=-1) @ source
            second = torch.softmax(self.q2(x) @ key, dim=-1) @ source
            return self.head(first) + self.head2(second)

    traced = trace(Attention, lambda model: (torch.randn(2, 5, model.q.in_features),
                                             torch.randn(2, 3, model.q.in_features)),
                   (8, 16), {"x": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(traced.base_sizes, traced.ratios({"width": 8}), {}))
    assert step_constants(model, ADAM, batch=2, seq_len=5, betas=DEFAULT_BETAS).params[("k.weight", 0)].law.delta.positions == 3


def test_a_query_read_from_an_attention_over_the_shared_key_refuses_its_first_step():
    """A known over-approximation (`provenance.correlated_operands`): the second query, the first attention's output,
    reads k.weight only through softmax weights of scores summed over the growing width (a relative n^-1/2 effect on
    its product with the key), yet lineage counts it a same-coordinate meeting: its first-step constant refuses."""
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape

    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q, self.k = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 5, bias=False)

        def forward(self, x, source):
            key = self.k(source).transpose(-2, -1)
            first = torch.softmax(self.q(x) @ key, dim=-1) @ source
            return self.head(torch.softmax(first @ key, dim=-1) @ source)

    traced = trace(Attention, lambda model: (torch.randn(2, 5, model.q.in_features),
                                             torch.randn(2, 3, model.q.in_features)),
                   (8, 16), {"x": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(traced.base_sizes, traced.ratios({"width": 8}), {}))
    with pytest.raises(DerivationError, match=r"^matmul_2: contract reads matmul_1 and k\.weight as independent at "
                                                  r"init, but both read 'k\.weight' at the same coordinates: its "
                                                  r"first-step constant has no rule for correlated operands$"):
        step_constants(model, ADAM, batch=2, seq_len=5, betas=DEFAULT_BETAS)


def test_coordinate_dropout_first_step_uses_unequal_source_extent():
    import numpy as np

    from tensor_engine.step_constants import Stat
    from tensor_engine.use_kernels import Uses, equicorrelated

    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.dropout = nn.Dropout(0.25)
            self.attn = nn.MultiheadAttention(width, 2, batch_first=True)

        def forward(self, query, source):
            source = self.dropout(source)
            return self.attn(query, source, source, need_weights=False)[0]

    traced = trace(Attention, lambda model: (torch.randn(2, 3, model.attn.embed_dim),
                                             torch.randn(2, 5, model.attn.embed_dim)),
                   (8, 16), {"query": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
    dropout_op = next(op for op in traced.graph.ops if op.kind == "dropout")

    class StepContext:
        seq_len = 3
        ctx = _context(3, traced.graph.position_extents)

        @staticmethod
        def uses_of(stat):
            return stat.uses

    source_uses = Uses(equicorrelated(5, 0.4), np.full((5, 5), 0.2))
    source = Stat(2.0, uses=source_uses, positions=5)
    rule = of(dropout_op).first_step(dropout_op, [source], None, StepContext)
    expected_within = 0.75 * source_uses.within + 0.25 * np.eye(5)
    np.testing.assert_allclose(rule.uses.within, expected_within)
    np.testing.assert_allclose(rule.uses.across_matrix, 0.75 * source_uses.across_matrix)

    gradient = rule.backward(Stat(3.0, uses=source_uses, positions=5))[0]
    np.testing.assert_allclose(gradient.uses.within, expected_within)
    np.testing.assert_allclose(gradient.uses.across_matrix, 0.75 * source_uses.across_matrix)


def test_tracing_leaves_fx_patch_table_unchanged():
    """A trace keeps a leaf function (here an activation) as one node, yet neither it nor a recompile of its graph adds
    to fx's process-wide patch table, which every later trace walks (`frontend._unregistered`)."""
    from torch.fx._symbolic_trace import _wrapped_fns_to_patch

    class Score(nn.Module):
        def forward(self, x):
            return sqrt_softplus(x)

    before = dict(_wrapped_fns_to_patch)
    gm = _symbolic_trace(Score(), (torch.randn(2, 3),))
    gm.recompile()
    assert [n.target for n in gm.graph.nodes if n.op == "call_function"] == [sqrt_softplus]
    assert _wrapped_fns_to_patch == before


class _Hidden(nn.Module):
    def __init__(self, width, batch, seq):
        super().__init__()
        self.inp = nn.Linear(8, width, bias=False)
        self.hidden = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 8, bias=False)
        self.batch = batch
        self.seq = seq

    def forward(self, x):
        return self.out(torch.relu(self.hidden(torch.relu(self.inp(x)))))


@pytest.mark.parametrize(("batch", "seq"), [(1, 1), (2, 8), (8, 16)])
def test_traced_example_shape_sets_hyperp_hidden_lr_through_the_declared_uses(batch, seq):
    """With default momentum, HyperP reads the fixed traced use count as the limit's rank, below or above (8 x 16) the
    base width, and matches that regime's hidden lr."""
    rank = ExactRank(ONE)
    import copy
    from tensor_engine.assumptions import Structure
    from tensor_engine.calculus import CAPPED_RANK_GRADIENT, LAG_LIFT, RANK_ONE_GRADIENT, RANK_READING, Assignment
    from tensor_engine.geometry import HYPERP
    traced = trace(lambda width: _Hidden(width, batch, seq), lambda m: (torch.ones(m.batch, m.seq, 8),), (32, 64),
                   {"x": "BTF"})
    graph = traced.graph
    name = "hidden.weight"
    hidden, geometry = graph.params[name], param_geometry(graph)[name]
    reading = HYPERP.rank_reading(hidden, geometry)
    assert (reading.rank, reading.base) == (rank, min(batch * seq, 32))
    resolved = HYPERP.transform_for(hidden, geometry)
    assert resolved.rank == rank
    assert resolved.structure is Structure.FLAT
    given = Assignment([(applies, Chain(Orthogonal(rank=rank)) if update.name == "muon" else update, manifold)
                        for applies, update, manifold in HYPERP.rules], "hyperp")
    undeclared = copy.deepcopy(graph)
    undeclared.base_uses.clear()
    d, explicit = derive_for(graph, HYPERP), derive_for(undeclared, given)
    assert {RANK_READING, LAG_LIFT} <= set(d.param_stated[name])
    assert not {RANK_ONE_GRADIENT, CAPPED_RANK_GRADIENT} & set(d.param_stated[name])
    if isinstance(rank, ExactRank):
        assert CAPPED_RANK_GRADIENT in explicit.param_stated[name]
    assert parameterize(d, HYPERP)[name].lr == parameterize(explicit, given)[name].lr

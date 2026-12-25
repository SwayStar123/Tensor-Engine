"""Planted faults of engine refusals: the frontend's, attention's and the small modules' input checks."""
from __future__ import annotations

import contextlib
import functools
import math
import operator
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from torch import fx, nn
from torch.nn.utils import parametrize

from tensor_engine import ADAM, RotaryFrequencies, capture, derive, derive_for, format_table, frontend, parameterize
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.capture import factor_scale, require_input_laws
from tensor_engine.claims import act_lower
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.exponents import Mono
from tensor_engine.frontend import (Axis, _activation, _apply_parameter_operation, _fx_trace,
                                    _permutation_order, _record, _third_value, _validate_gqa_heads, finite_key_count,
                                    position_axis, repeated_blocks, trace)
from tensor_engine.fx_ops import ACTIVATION_FUNCTIONS
from tensor_engine.grades import Formed
from tensor_engine.graph import Graph
from tensor_engine.input_set import further_uses, use_bound
from tensor_engine.min_width import _stated, min_widths
from tensor_engine.model_zoo.models import mlp, prenorm_mlp_stack, topk_moe
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.norm_ball import NormBall
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import UnitInit, factor_branches
from tensor_engine.primitives.attend import ATTEND_DEGREE, Attend, attend_output_correlation, mean_cosine
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.softmax import row_law
from tensor_engine.primitives.unfold import Unfold, conformance_graph as unfold_graph
from tensor_engine.rulelang.semantics import _op_env
from tensor_engine.rulelang.vocabulary import _active_members, _param_part, current_item
from tensor_engine.step_constants import Stat, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.use_kernels import Uses
from tensor_engine.working_precision import working_dtype
from tests.setup_cases import CASES, derived_case, rules_case, traced_case
from tests.plants import Plant, calls, guards
from tests.plants.frontend import Branch
from tests.step_constants_cases import ATTENTION_BASE, _attention_graph
from tests.test_batch_norm_statistics import Stack as BatchNormStack, _rows
from tests.test_frontend import InputReadingStackNet, LastToken, _tabled
from tests.test_frontend_reach import (TOKENS as REACH_TOKENS, GrowingAttribute, _Block as _ReachBlock, _Cropped,
                                       _IndexedTable, _Rotary, _scalar_trace)
from tests.test_frontend_refusals import TOKENS as STACK_TOKENS, _Residual, _Stacked
from tests.test_forward_check import Side
from tests.test_min_width import dense_mlp, model_of
from tests.test_tp_limit import dense_tanh_mlp

NOT_CHECKS = {
    "tensor_engine.primitives.unfold:Unfold.predict": "unplantable clean case: an unconditional refusal (no unfold "
                                                      "moment rule), every call raises",
    "tensor_engine.primitives.unfold:Unfold.limit_fluctuation": "unplantable clean case: an unconditional refusal (no "
                                                                "sliding-window fluctuation rule), every call raises",
}


def _op(graph: Graph, name: str):
    return graph.tensors[name].producer


# ---- attention ---------------------------------------------------------------------------------------------------
def _attend(prefix: bool):
    g = Graph()
    a, b, c = g.dim("a"), g.dim("b"), g.dim("c")
    probs = g.input("probs", (a, b), encoding="dense")
    return Attend.attend(g, probs, g.input("v", (a, b, c) if prefix else (b, a, c), encoding="dense"), "out")


@functools.cache
def attention_model():
    g = _attention_graph()
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    return GraphModel(g, d, parameterize(d, ADAM), Shape(ATTENTION_BASE, {}, {}))


def attention_step(**input_stats):
    return step_constants(attention_model(), ADAM, batch=4, seq_len=4, input_stats=input_stats or None,
                          betas=DEFAULT_BETAS)


@functools.cache
def _attend_backward():
    """The attend's first-step rule (its own call's arguments) and the output gradient its backward was given."""
    (args, kwargs), = calls(Attend, "first_step", attention_step)
    rule = Attend.first_step(*args, **kwargs)
    given = []
    with mock.patch.object(Attend, "first_step", lambda *_: replace(
            rule, backward=lambda g: (given.append(g), rule.backward(g))[1])):
        attention_step()
    return rule, given[0]


def _backward(change=lambda g: {}):
    rule, g = _attend_backward()
    return rule.backward(replace(g, **change(g)))


ZERO_FIRST = Stat(1.0, uses=Uses(np.diag([0.0, 4 / 3, 4 / 3, 4 / 3]), 0.0))
CAUSAL = row_law(np.tril(np.ones((2, 2), dtype=bool)), 0.0, ATTEND_DEGREE)

# ---- small modules -------------------------------------------------------------------------------------------------
def _rounded_inward():
    """`gaussian_bracket` with its outward rounding of the upper bound turned inward."""
    with mock.patch.object(act_lower, "_up", lambda q, digits: q - 1):
        return act_lower.gaussian_bracket("silu_sq", 1)


@functools.cache
def _dense_model():
    return model_of(dense_mlp(1))


@functools.cache
def _unfold():
    return _op(unfold_graph(), "unfold")


def _unfolded(**config):
    op = _unfold()
    return replace(op, attrs={**op.attrs, "unfold": {**op.attrs["unfold"], **config}})


def _tensor_unfold(dimension: int):
    g = unfold_graph()
    x = _op(g, "unfold").inputs[0]
    config = {"kind": "tensor", "dimension": dimension, "size": 2, "step": 1}
    return Unfold.unfold(g, x, x.dims, "tensor_unfolded", config)


@functools.cache
def _moe():
    return topk_moe(True)


@functools.cache
def _capture_args(linear: bool):
    """`require_input_laws`' arguments in a derivation of the linear-branch Muon on a one-hot MLP (a frame law) or a
    dense tanh MLP (diffuse)."""
    optimizer = Chain(Orthogonal(branch="linear"), "muon")
    graph = mlp(depth=2) if linear else dense_tanh_mlp()

    def derived():
        with contextlib.suppress(DerivationError):      # the frame law's refusal, after its arguments are recorded
            derive_for(graph, optimizer, init_independent_of=("depth",))
    (args, _), = calls(capture, "require_input_laws", derived)
    return args


# ---- frontend: models a trace refuses ------------------------------------------------------------------------------
def _stopped(method: str, run_trace, at: str | None = None):
    """``run_trace()`` ended as `_Builder.method` returns from its first call (``at``: its first at that node)."""
    real = getattr(frontend._Builder, method)

    class Stop(Exception):
        pass

    def stopping(self, *args):
        out = real(self, *args)
        if at is None or at == getattr(args[0], "name", self.current_node):
            raise Stop
        return out
    with mock.patch.object(frontend._Builder, method, stopping), contextlib.suppress(Stop):
        run_trace()


class _Made(_ReachBlock):
    """`tests.test_frontend_reach._Block` reading ``body(self, y)``, with what ``make(self, width)`` registers."""

    def __init__(self, width, body, make=lambda self, width: None):
        super().__init__(width, body)
        make(self, width)


def _block(body=lambda self, y: y, make=lambda self, width: None, **options):
    return trace(lambda width: _Made(width, body, make), REACH_TOKENS, (8, 16), {"x": "BTF"}, check=False, **options)


def _square(self, width):
    self.square = nn.Parameter(torch.randn(width, width))


def _gain(fill=lambda width: 1.0):
    def make(self, width):
        self.gain = nn.Parameter(torch.full((width,), fill(width)))
    return make


def _indexed(self, width):
    self.table = nn.Parameter(torch.ones(6, width))
    self.cube = nn.Parameter(torch.randn(6, 2, width))
    self.register_buffer("index", torch.tensor([[0, 1, 2, 3]]))


def _biased(self, width):
    self.table = nn.Parameter(torch.zeros(7, 1))
    self.register_buffer("index", torch.arange(4)[None] - torch.arange(4)[:, None] + 3)


def _pair(self, width):
    self.a, self.b = nn.Parameter(torch.ones(width)), nn.Parameter(torch.ones(width))


def _doubled_past_the_base(w):
    """Its parameter as is in the base build (a layout), doubled in the others (a value map)."""
    return w if w.shape[0] == 8 else w * 2


fx.wrap("_doubled_past_the_base")


class _Sliced(nn.Module):
    def __init__(self, width, stop):
        super().__init__()
        self.width, self.stop = width, stop
        self.weight = nn.Parameter(torch.randn(width, width))

    def forward(self, x):
        return F.linear(x, self.weight[:, :self.stop(self.width)])


def _sliced(stop):
    return trace(lambda width: _Sliced(width, stop), lambda m: (torch.randn(2, m.stop(m.width)),), (16, 32),
                 {"x": "BF"}, check=False)


class _Returned(_ReachBlock):
    def forward(self, x):
        return self.out(self.proj(x)), x.shape[1]


class _IdFeature(_ReachBlock):
    """Token features times a feature map of a per-sample id (``mapped``: the map through a linear first)."""

    def __init__(self, width, mapped=False):
        super().__init__(width, None)
        self.mapped = mapped
        self.register_buffer("frequencies", torch.ones(width))
        self.mix = nn.Parameter(torch.eye(width))

    def forward(self, x, ids):
        features = ids[:, None].float() * self.frequencies
        if self.mapped:
            features = F.linear(features, self.mix)
        return self.out(self.proj(x) * features[:, None, :])


class _Dropped(nn.Module):
    """A convolution's feature map (a physical layout) through ``drop`` (a live dropout), then flattened to tokens."""

    def __init__(self, width, drop=lambda width: nn.Dropout(0.2)):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 1)
        self.drop = drop(width)

    def forward(self, x):
        return self.drop(self.conv(x)).flatten(2).transpose(1, 2)


class _Lerped(_ReachBlock):
    def __init__(self, width, shape):
        super().__init__(width, lambda self, y: torch.lerp(y, 2 * y, self.weight))
        self.weight = nn.Parameter(torch.full(shape(width), 0.25))


class _Rolled(nn.Module):
    """A lookup of the sum of token ids rolled by one and by two."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.embed, self.out = nn.Embedding(8, width), nn.Linear(width, 3)

    def forward(self, ids):
        return self.out(self.embed((ids.roll(1, -1) + ids.roll(2, -1)) % 8))


class _WritesInput(_ReachBlock):
    def forward(self, x):
        x.mul_(2)
        return super().forward(x)


class _Deep(nn.Module):
    """A residual stack ``blocks`` of ``depth * repeats`` blocks, the first one (``special``) with an inner block."""

    def __init__(self, width, depth=1, repeats=1, special=False):
        super().__init__()
        self.width = width
        self.inp, self.out = nn.Linear(width, width), nn.Linear(width, 4)
        self.blocks = nn.ModuleList([_Residual(width, int(special and k == 0)) for k in range(depth * repeats)])

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def _deep(axes, build):
    return trace(build, REACH_TOKENS, None, {"x": "BTF"}, axes={"width": (8, 16), **axes}, check=False)


class _Unparameterized(nn.Module):
    """A residual block without parameters (of any width)."""

    def __init__(self, width):
        super().__init__()

    def forward(self, x):
        return x + torch.relu(x)


class _DepthScaled(BatchNormStack):
    """A depth stack whose output is scaled by a 1 / depth buffer, which the graph holds at the base build's 1."""

    def __init__(self, width, depth):
        super().__init__(width, depth)
        self.register_buffer("scale", torch.tensor(1.0 / depth))

    def forward(self, x):
        return super().forward(x) * self.scale


def _batch_norm_stack(build=BatchNormStack):
    return trace(build, _rows(8), None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})


def _stacked(width, depth=1, block=_Residual):
    model = _Stacked(width)
    model.blocks = nn.ModuleList([block(width) for _ in range(depth)])
    return model


def _stack(block=_Residual):
    return trace(functools.partial(_stacked, block=block), STACK_TOKENS, (8, 16), {"x": "BTF"},
                 stacks={"blocks": "depth"}, check=False)


class _Plain(_Residual):
    def forward(self, x):
        return self.fc(torch.relu(x))


class _Parametrized(_ReachBlock):
    def __init__(self, width):
        super().__init__(width, lambda self, y: y)
        parametrize.register_parametrization(self.proj, "weight", nn.Identity())


class _LayerNormed(_ReachBlock):
    def __init__(self, width, zero=False):
        super().__init__(width, lambda self, y: self.norm(y))
        self.norm = nn.LayerNorm(width)
        with torch.no_grad():
            self.norm.weight[0] = 0.0 if zero else 1.0


def _built(build, layouts=None, example=REACH_TOKENS, **options):
    return trace(build, example, (8, 16), layouts or {"x": "BTF"}, check=False, **options)


def _early(width):
    """`InputReadingStackNet` with its block's lookup read before the stream enters the stack."""
    class Early(InputReadingStackNet):
        def forward(self, idx, x):
            h = self.inp(idx) + self.blocks[0].embed(idx)
            for block in self.blocks:
                h = block(h, idx, x)
            return self.out(h)
    return Early(width, "embedding")


def _input_stack(build):
    return trace(build, lambda m: (torch.randint(0, 64, (2, 16)), torch.randn(2, 16, 8)), (32, 64),
                 {"idx": "BT", "x": "BTF"}, stacks={"blocks": "depth"}, check=False)


def _cropped(body):
    return trace(lambda width: _Cropped(width, body), REACH_TOKENS, (8, 16), {"x": "BTF"}, check=False)


def _id_feature(mapped=False):
    return _built(functools.partial(_IdFeature, mapped=mapped), {"x": "BTF", "ids": "B"},
                  lambda m: (torch.randn(2, 4, m.width), torch.randint(0, 5, (2,))))


def _dropped_map(**options):
    return _built(functools.partial(_Dropped, **options), {"x": "BCHW"}, lambda m: (torch.randn(2, 3, 4, 4),))


def _indexed_table(extent: int):
    return _built(lambda width: _IndexedTable(width, extent, False),
                  example=lambda m: (torch.randn(4, 5, m.proj.in_features),))


def _visited(at: str, body, make=lambda self, width: None):
    """A clean case of `visit_materialized`: `_block` up to its node ``at``."""
    return lambda: _stopped("visit_materialized", lambda: _block(body, make), at)


_MAPPED_GAIN = _visited("mul", lambda self, y: y * (self.gain * 2), _gain())

VISITED = {   # a fault of each refusal of `_Builder.visit_materialized`: (body, make[, clean])
    "transposed convolution": (lambda self, y: F.conv_transpose1d(
        y.transpose(1, 2), torch.ones(self.width, self.width, 1)).transpose(1, 2), None),
    "repeat_interleave on a per-token statistic": (
        lambda self, y: y * y.pow(2).mean(-1).repeat_interleave(1, dim=-1)[..., None], None),
    "a library loss": (lambda self, y: y + F.mse_loss(y, torch.zeros_like(y)), None,
                       _visited("pow_1", lambda self, y: y + (y - torch.zeros_like(y)).pow(2))),
    "a gathered table multiplied": (lambda self, y: y * self.table[self.index], _indexed,
                                    _visited(
                                        "scaled_dot_product_attention", lambda self, y: F.scaled_dot_product_attention(
                                            y, y, y, attn_mask=self.table[self.index][..., 0]), _biased)),
    "a rank-three table at fixed indices": (
        lambda self, y: y + self.cube[self.index][..., 0, :], _indexed,
        _visited("getitem", lambda self, y: y + self.table[self.index], _indexed)),
    "a viewed table looked up": (
        lambda self, y: y + F.embedding(self.index, self.table.t().t()), _indexed,
        _visited("embedding", lambda self, y: y + F.embedding(self.index, self.table), _indexed)),
    "two parameters multiplied": (lambda self, y: y * (self.a * self.b), _pair,
                                  _visited("mul", lambda self, y: y * (self.a * 2), _pair)),
    "a transpose varying with the build": (
        lambda self, y: F.linear(
            y, self.square.transpose(0, 1) if self.width == 8 else self.square.transpose(1, 0)), _square,
        _visited("transpose", lambda self, y: F.linear(y, self.square.transpose(0, 1)), _square)),
    "an unsqueeze varying with the build": (
        lambda self, y: y * self.gain.unsqueeze(0 if self.width == 8 else 1).squeeze(), _gain(),
        _visited("unsqueeze", lambda self, y: y * self.gain.unsqueeze(0).squeeze(), _gain())),
    "a flattened matrix": (lambda self, y: F.linear(y, self.square.reshape(-1).view(self.width, self.width)),
                           _square, _visited("view", lambda self, y: y * self.gain.view(1, -1), _gain())),
    "a map structure varying with the build": (
        lambda self, y: y * (self.gain * 2 + torch.arange(self.width)), _gain(), _MAPPED_GAIN),
    "a layout in one build, a value map in another": (
        lambda self, y: y * _doubled_past_the_base(self.gain), _gain(), _MAPPED_GAIN),
    "a map of a width-dependent constant": (
        lambda self, y: y * self.gain.exp(), _gain(lambda width: 1 / width), _MAPPED_GAIN),
    "an operation reading the module's objective": (lambda self, y: y * y.mean(), None),
}
MAPPED = {    # a fault of each refusal of `_parameter_operation`: (map of the gain, its fill)
    "a comparison": (lambda w: (w > 0).float(), 1.0),
    "a reduction": (lambda w: w.sum(-1, keepdim=True), 1.0),
    "a copy": (lambda w: w.clone(), 1.0),
    "a non-finite init": (torch.exp, math.inf),
    "an overflowing map": (lambda w: (w * 100).exp(), 1.0),
    "a prefix sum": (lambda w: w.cumsum(0), 1.0),
    "a map vanishing at its init": (torch.sin, 0.0),
    "a map flat at its executed dtype": (torch.sigmoid, 17.0),        # sigmoid'(17) is 0 in float32, not in float64
}


def _mapped(f, fill=1.0):
    return _block(lambda self, y: y * f(self.gain), _gain(lambda width: fill))


def _cast_dependent(w):
    """A copy of its parameter at its own dtype, one entry of it at another."""
    return w * 1.0 if w.dtype == torch.float32 else w[:1] * 1.0


def _value_dependent(w):
    """A copy of its parameter while its entries are equal, one entry of it otherwise."""
    return w * 1.0 if bool((w == w.reshape(-1)[0]).all()) else w[:1] * 1.0


fx.wrap("_cast_dependent")
fx.wrap("_value_dependent")


def _ramped(self, width):
    _gain()(self, width)
    self.register_buffer("ramp", torch.arange(1.0, width + 1))


def _ones_square(self, width):
    self.square = nn.Parameter(torch.ones(width, width))


def _shaped_gain(self, width):
    self.gain = nn.Parameter(torch.ones(width) if width == 8 else torch.ones(1, width))


def _rebound(index):
    """``square[:, :square.size(1)]`` with its index replaced by ``index`` in every build's graph."""
    real = frontend._Builder.run

    def run(self):
        for gm in self.gms:
            node = next(n for n in gm.graph.nodes if n.target is operator.getitem)
            node.args = (node.args[0], index)
        real(self)
    with mock.patch.object(frontend._Builder, "run", run):
        return _selected()


def _selected():
    return _block(lambda self, y: F.linear(y, self.square[:, :self.square.size(1)]), _square)


def _based(**bases):
    return _block(scale_bases=bases)


def _unread_stack():
    """A declared stack whose blocks feed only each other: no stream leaves it (`tests.test_forward_check.Side`)."""
    return trace(lambda width: Side(width, 1), lambda _: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"},
                 stacks={"blocks": "depth"})


def _faults(check_thunks, clean, raises=FrontendError) -> tuple[Plant, ...]:
    return tuple(Plant(fault, clean, raises=raises) for fault in check_thunks)


IDS = lambda m: (torch.randint(0, 8, (2, 5)),)  # noqa: E731


def _captured(run_trace) -> frontend._Builder:
    """The `_Builder` of the trace ``run_trace()`` runs, after it ran."""
    found, real = [], frontend._Builder.run

    def run(self):
        found.append(self)
        real(self)
    with mock.patch.object(frontend._Builder, "run", run):
        run_trace()
    return found[0]


@functools.cache
def _builder() -> frontend._Builder:
    """The builder of a plain block."""
    return _captured(_block)


@functools.cache
def _rope_frequencies():
    """`_Builder.frequency_options`' builder and arguments in a trace of transformers' RoPE."""
    (args, _), = calls(frontend._Builder, "frequency_options", lambda: _built(_Rotary))
    return args


def _frequencies(frequencies=None, sizes=None):
    b, node, read, traced_sizes = _rope_frequencies()
    return b.frequency_options(node, read if frequencies is None else frequencies(b),
                               traced_sizes if sizes is None else sizes(traced_sizes))


def _declared(families):
    """`tests.test_frontend._tabled`'s table buffer, its family declared as ``families(width)``."""
    def build(width):
        model = _tabled([])(width)
        model.tensor_engine_buffer_families = families(width)
        return model
    return _built(build, example=lambda _: (torch.randn(2, 3, 4),))


def _linspace(high: float):
    from tensor_engine.buffers import BufferFamily
    return BufferFamily("linspace profile", lambda op, ctx: torch.linspace(1.0, high, ctx.size(op.inputs[0].dims[-1])))


@functools.cache
def _family_attached():
    """`_Builder.attach_family`' builder and arguments on the declared table."""
    family = _linspace(2.0)
    (args, _), = calls(frontend._Builder, "attach_family", lambda: _declared(lambda width: {"table": family}))
    return args


def _attached(extra_axis: bool = False):
    b, producer, x, node, target = _family_attached()
    feature = next(axis for axis in x.axes if axis.role == "feat")
    return b.attach_family(producer, replace(x, axes=[*x.axes, feature]) if extra_axis else x, node, target)


class _Shrinking(nn.Module):
    """A per-sample id's row of a buffer whose rows shrink with the width, as a feature map."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.register_buffer("table", torch.linspace(1, 2, 4 * (64 // width)).reshape(64 // width, 4))
        self.embed, self.out = nn.Linear(4, width), nn.Linear(width, 3)

    def forward(self, x, ids):
        return self.out(x + self.embed(self.table[ids])[:, None])


def _shrinking(ids):
    return _built(_Shrinking, {"x": "BTF", "ids": "B"}, lambda m: (torch.randn(2, 4, m.width), ids % len(m.table)))


# ---- frontend: direct calls ----------------------------------------------------------------------------------------
def _linear(out: int = 4, bias: bool = True, frozen: bool = False) -> nn.Linear:
    layer = nn.Linear(4, out, bias=bias)
    layer.weight.requires_grad_(not frozen)
    return layer


class _Named(nn.Module):
    """A gain stored under the attribute ``name``."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.register_parameter(name, nn.Parameter(torch.ones(4)))

    def forward(self, x):
        return x * getattr(self, self.name)


def _tied(first: nn.Linear, second: nn.Linear) -> nn.Linear:
    second.weight = first.weight
    return second


def _shared_with_head():
    head = _linear()
    return nn.Sequential(nn.Sequential(_linear()), _linear()), nn.Sequential(
        nn.Sequential(_linear(), _tied(head, _linear())), head)


def _shared_between_blocks():
    first = _linear()
    return nn.Sequential(_linear()), nn.Sequential(first, _tied(first, _linear()))


def _two_stacks():
    pair = lambda: nn.Sequential(_linear(), nn.ReLU())  # noqa: E731
    return nn.Sequential(_linear(), pair()), nn.Sequential(_linear(), pair(), _linear(), pair())


class _FirstOnly(nn.Module):
    """A stack whose forward runs its first child only."""

    def __init__(self, depth: int):
        super().__init__()
        self.blocks = nn.Sequential(*(_linear() for _ in range(depth)))

    def forward(self, x):
        return self.blocks[0](x)


def _concrete(model: nn.Module):
    return frontend._symbolic_trace(model, (torch.randn(2, 4),))


REPEATED = (    # (base, deeper) builds each refusal of `repeated_blocks` stops
    lambda: (_linear(), _linear(bias=False)),
    lambda: (_linear(bias=False), _linear()),
    lambda: (nn.Sequential(_linear(), _linear()), nn.Sequential(_linear(), _linear(), _linear())),
    lambda: (nn.Sequential(_linear()), nn.Sequential(_linear(), _linear(out=8))),
    _two_stacks,
    lambda: (nn.Sequential(_linear()), nn.Sequential(_linear(frozen=True), _linear())),
    lambda: (nn.Sequential(_Named("w")), nn.Sequential(_Named("w"), _Named("v"))),
    _shared_with_head,
    _shared_between_blocks,
    lambda: (_FirstOnly(1), _FirstOnly(2)),
)


def _permuted(method: str, args: tuple, kwargs=None):
    graph = fx.Graph()
    return _permutation_order(graph.call_method(method, (graph.placeholder("x"), *args), kwargs or {}), 2)


PERMUTATIONS = (("permute", (), {"dims": 3}), ("permute", (0, 0)), ("movedim", ("a", 1)), ("movedim", ((0, 1), 0)),
                ("movedim", ((0, 0), (0, 1))), ("flip", (0,)))


class _Exponentiated(nn.Module):
    def __init__(self, entries: int):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(entries))

    def forward(self, x):
        return x * self.gain.exp()


@functools.cache
def _exponentiated(entries: int = 3):
    """The traced `_Exponentiated` of ``entries`` gain entries, its record, and its nodes by name."""
    gm = frontend._symbolic_trace(_Exponentiated(entries))
    return gm, _record(gm, (torch.ones(entries),)), {node.name: node for node in gm.graph.nodes}


def _reapplied(name: str, replacement):
    gm, record, nodes = _exponentiated()
    return _apply_parameter_operation(nodes[name], record, nodes["gain"], dict(gm.named_modules()), replacement,
                                      "gain")


def _entryless():
    """`_parameter_operation` on the exponential of a gain with no entries (no traced model has one), a view of a
    nonempty storage so that the output does not share the source's."""
    gm, record, nodes = _exponentiated(0)
    return frontend._parameter_operation(nodes["exp"], record, nodes["gain"], torch.ones(1)[:0], record["exp"],
                                         dict(gm.named_modules()), "gain")


def _recorded(features: int):
    gm = frontend._symbolic_trace(_linear())
    return _record(gm, (torch.randn(2, features),))


def _without_duck_shapes(run):
    with mock.patch.object(torch.fx.experimental, "_config", SimpleNamespace()):
        return run()


class _Starred(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = _linear()

    def forward(self, *xs):
        return self.proj(xs[0] + xs[1])


def _exported():
    return _fx_trace(_linear(), (torch.randn(2, 4),), use_export=True)


@functools.cache
def _module_tracer():
    """A tracer `_fx_trace` builds (its `ModuleTracer`)."""
    tracers, real = [], fx.Tracer.trace

    def spy(self, root, *args, **kwargs):
        tracers.append(self)
        return real(self, root, *args, **kwargs)
    with mock.patch.object(fx.Tracer, "trace", spy):
        _fx_trace(_linear())
    return tracers[0]


class _Holding(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x)


# ---- frontend: a traced module's rules applied to it ---------------------------------------------------------------
MLP_INPUTS = lambda m: (torch.randn(2, 32),)  # noqa: E731
SCALE = {"width": 64}


@functools.cache
def _mlp():
    """The traced `MLP` and its rules under Adam."""
    traced = trace(MLP, MLP_INPUTS, (16, 32), {"x": "BF"}, check=False)
    return traced, parameterize(derive(traced.graph), ADAM)


def _stack_groups(reference):
    """`Traced.param_groups` of the depth stack at its traced scale, tuned at ``reference``."""
    traced = _batch_norm_stack()
    scale = {"width": 16, "depth": 1}
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    return traced.param_groups(BatchNormStack(**scale), rules, scale, 1e-3, 1e-8, reference=reference, optimizer=ADAM,
                               base_betas=DEFAULT_BETAS)


def _built_sizes(stored=None, shape=(32, 32)):
    """`Traced._built_sizes` of fc2's weight at twice its width, its traced storage replaced by ``stored``."""
    traced = _mlp()[0]
    if stored is not None:
        traced = replace(traced, stored_shapes={**traced.stored_shapes, "fc2.weight": stored})
    param = traced.graph.params["fc2.weight"]
    return traced._built_sizes(param, param.shape, {"width": 2.0}, shape)


def _engine_model(unit: bool):
    return _mlp()[0]._engine_model(SCALE, _unit(MLP)[1] if unit else _mlp()[1])


class _Kept(MLP):
    """An MLP whose first bias (``bias``) or head weight (``head``) is initialised deterministically: kept, rescaled."""

    def __init__(self, width, kept="bias", zero=False):
        super().__init__(width)
        with torch.no_grad():
            if kept == "bias":
                self.fc1.bias.copy_(torch.linspace(-1.0, 1.0, width) * (not zero))
            else:
                self.head.weight.copy_(torch.linspace(-1.0, 1.0, self.head.weight.numel()).view_as(self.head.weight))


@functools.cache
def _kept(kept: str):
    traced = trace(lambda width: _Kept(width, kept), MLP_INPUTS, (16, 32), {"x": "BF"}, check=False)
    return traced, parameterize(derive(traced.graph), ADAM)


def _init(kept="bias", zero=False):
    traced, rules = _kept(kept)
    return traced.init_(_Kept(64, kept, zero), rules, SCALE)


def _init_plan(kept: str):
    traced, rules = _kept(kept)
    return traced.init_plan(_Kept(64, kept), rules, SCALE)


def _scaled_rules():
    """Adam's rules for the MLP, fc1's multiplier scaling with the width."""
    rules = _mlp()[1]
    return {**rules, "fc1.weight": replace(rules["fc1.weight"], multiplier=Mono.of(width=-1))}


class _TiedHead(MLP):
    """An MLP whose square head reads fc2's weight."""

    def __init__(self, width):
        super().__init__(width, d_out=width)
        self.head.weight = self.fc2.weight


def _unfactored():
    """The tied head's derived multiplier applied without the derivation's factors."""
    traced = trace(_TiedHead, MLP_INPUTS, (16, 32), {"x": "BF"}, free={"head": ("width",)}, check=False,
                   objective=CROSS_ENTROPY)
    return traced.apply_multipliers(_TiedHead(64), parameterize(derive(traced.graph), ADAM), SCALE)


def _unbranched(branched=False):
    """A free module's factor moving with width (the tied GPT head's) applied without its crossover branches
    (``branched``: with them)."""
    scale = CASES["free"][3]
    d = derived_case("free")
    return traced_case("free").apply_multipliers(CASES["free"][0](scale), rules_case("free"), scale, d.factors,
                                                 branches=factor_branches(d) if branched else None)


def _applied(factors=None, registered=False):
    """``registered``: the multipliers applied once already."""
    traced = _mlp()[0]
    model = MLP(64)
    if registered:
        traced.apply_multipliers(model, _scaled_rules(), SCALE, factors)
    return traced.apply_multipliers(model, _scaled_rules(), SCALE, factors)


class _Marked(MLP):
    def forward(self, x):
        return self.head(frontend.multiplier(F.relu(self.fc2(F.relu(self.fc1(x)))), "planted_branch"))


@functools.cache
def _marked():
    traced = trace(_Marked, MLP_INPUTS, (16, 32), {"x": "BF"}, check=False)
    return traced, derive(traced.graph)


def _set_multipliers(missing: bool):
    traced, d = _marked()
    return traced.set_multipliers({} if missing else d.factors, SCALE, factor_branches(d))


class _Twice(MLP):
    """An MLP whose hidden layer is applied twice, to a relu and to ``between`` of its own output: uses whose unit
    factors agree (relu) or differ (tanh)."""

    def __init__(self, width, between=F.relu):
        super().__init__(width)
        self.between = between

    def forward(self, x):
        return self.head(F.relu(self.fc2(self.between(self.fc2(F.relu(self.fc1(x)))))))


class _TiedAfterTanh(_TiedHead):
    """A tied head reading a tanh, its hidden use a relu: the uses' unit factors differ, each under its own name."""

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(F.relu(self.fc1(x)))))


class _Reused(_Residual):
    """A residual block applying its layer twice, to a relu and to a tanh."""

    def forward(self, x):
        return x + self.fc(torch.tanh(self.fc(torch.relu(x))))


def _twice_tanh(width):
    return _Twice(width, torch.tanh)


def _reusing_stack(width, depth=1):
    return _stacked(width, depth, _Reused)


@functools.cache
def _stacked_trace(build):
    return trace(build, STACK_TOKENS, (8, 16), {"x": "BTF"}, stacks={"blocks": "depth"}, check=False)


@functools.cache
def _unit(build):
    """``build`` (`MLP`, a variant of it or a stack) traced, its unit-gauge rules and derivation."""
    if build in (_stacked, _reusing_stack):
        traced = _stacked_trace(build)
    else:
        traced = _mlp()[0] if build is MLP else trace(build, MLP_INPUTS, (16, 32), {"x": "BF"}, check=False,
                                                      objective=CROSS_ENTROPY)
    d = derive(traced.graph)
    return traced, parameterize(d, ADAM, gauge=UnitInit()), d


def _unit_factors(build=MLP, derivation=True, unmapped=False):
    """`Traced.unit_factors` of ``build`` at twice its width (a stack: and depth); ``unmapped``: its uses unnamed."""
    traced, rules, d = _unit(build)
    if unmapped:
        traced = replace(traced, use_names={})
    ratios = dict.fromkeys(traced.bases, 2.0)
    scale = {axis: int(traced.bases[axis] * ratio) for axis, ratio in ratios.items()}
    return traced.unit_factors(build(**scale), rules, ratios, d if derivation else None, 4)


# ---- frontend: the stacks' members, the graph check's gradients ----------------------------------------------------
def _projected(change=lambda args: args):
    """The graph check of the MLP, ``change`` applied to the arguments of each comparison of its parameter
    gradients."""
    real = frontend._compare_one_projection_gradients
    with mock.patch.object(frontend, "_compare_one_projection_gradients", lambda *args: real(*change(list(args)))):
        return trace(MLP, MLP_INPUTS, (16, 32), {"x": "BF"})


def _fc1(args):
    traced, parameters, engine = args[:3]
    return parameters["fc1.weight"], engine, engine.key("fc1.weight", 0)


def _reshaped_gradient(args):
    _, engine, key = _fc1(args)
    engine.params[key] = nn.Parameter(torch.zeros(3))
    engine.params[key].grad = torch.zeros(3)
    return args


def _shifted(args):
    """fc1's module gradient off the graph's; its recomputation by double backward is not."""
    parameter = _fc1(args)[0]
    args[5] = {**args[5], id(parameter): args[5][id(parameter)] + 1}
    return args


def _cancelled(args):
    args = _shifted(args)
    args[6] = lambda: (_ for _ in ()).throw(FrontendError("no double backward"))
    return args


def _dropped(args):
    parameter = _fc1(args)[0]
    args[5] = {key: value for key, value in args[5].items() if key != id(parameter)}
    return args


PLANTS = {
    "tensor_engine.primitives.attend:Attend.attend": Plant(lambda: _attend(False), lambda: _attend(True),
                                                           raises=ValueError),
    "tensor_engine.primitives.attend:Attend.first_step": Plant(
        lambda: attention_step(x=ZERO_FIRST), attention_step, raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.attend:Attend.first_step.<locals>.backward": tuple(
        Plant(lambda change=change: _backward(change), _backward, raises=UnsupportedFirstStepError)
        for change in (lambda g: {"loss_kernel": None},
                       lambda g: {"uses": Uses(0 * g.uses.within, g.uses.across_matrix)})),
    "tensor_engine.primitives.attend:attend_output_correlation": guards(
        attend_output_correlation, (CAUSAL, np.eye(2)), [(CAUSAL, np.array([[1.0, 3.0], [3.0, 1.0]]))]),
    "tensor_engine.primitives.attend:mean_cosine": guards(
        mean_cosine, (np.eye(2), np.ones(2), 1.0), [(np.zeros((2, 2)), np.zeros(2), 1.0)], raises=DerivationError),
    "tensor_engine.claims.act_lower:bracket_ok": guards(act_lower.bracket_ok, ("gelu_d", 1, 1, 0, 1),
                                                        [("swish_sq", 1, 1, 0, 1)]),
    "tensor_engine.claims.act_lower:gaussian_bracket": (
        *guards(act_lower.gaussian_bracket, ("relu_d", 1), [("tanh_sq", 2, 1), ("relu_d", 0)]),
        *guards(act_lower.gaussian_bracket, ("gelu_d", 1), [("swish_sq", 1)]),
        Plant(_rounded_inward, lambda: act_lower.gaussian_bracket("silu_sq", 1), raises=AssertionError)),
    "tensor_engine.min_width:_stated": guards(
        lambda inputs: _stated(_dense_model(), inputs), ({"x": [1.0]},),
        [({"ghost": [1.0]},), ({"x": [-1.0]},), ({"x": []},)]),
    "tensor_engine.min_width:min_widths": guards(
        lambda factor, delta: min_widths(_dense_model(), factor, delta), (2.0, 0.25), [(1.0, 0.25), (2.0, 1.0)]),
    "tensor_engine.primitives.unfold:Unfold.unfold": Plant(
        lambda: _tensor_unfold(0), lambda: _tensor_unfold(2), raises=DerivationError),
    "tensor_engine.primitives.unfold:Unfold.defn": Plant(
        lambda: Unfold().defn(_unfolded(kind="strided")), lambda: Unfold().defn(_unfold()), raises=ValueError),
    "tensor_engine.input_set:further_uses": guards(
        further_uses, (_op(mlp(), "W_h1"),),
        [(_op(mlp(), "h1"),), (replace(_op(mlp(), "W_h1"), inputs=_op(mlp(), "W_h1").inputs * 2),)]),
    "tensor_engine.input_set:use_bound": guards(
        use_bound, (_op(mlp(), "W_h1"), {"h0": None}), [(_op(mlp(), "W_h1"), {})]),
    "tensor_engine.capture:factor_scale": guards(
        factor_scale, (SimpleNamespace(factors={"res": Mono()}), _op(prenorm_mlp_stack(), "res")),
        [({}, _op(prenorm_mlp_stack(), "res"))]),
    "tensor_engine.capture:require_input_laws": Plant(
        lambda: require_input_laws(*_capture_args(True)), lambda: require_input_laws(*_capture_args(False)),
        raises=DerivationError),
    "tensor_engine.rulelang.vocabulary:_active_members": guards(
        lambda name: _active_members(_op_env(_op(_moe(), name))), ("expert_up",), [("gate",)], raises=DerivationError),
    "tensor_engine.rulelang.vocabulary:_param_part.<locals>.read": guards(
        lambda p: _param_part("sigma")(replace(_op_env(_op(mlp(), "h1")), p=p)), (SimpleNamespace(sigma=Mono()),),
        [(None,)], raises=DerivationError),
    "tensor_engine.rulelang.vocabulary:current_item": guards(
        lambda item: current_item(replace(_op_env(_op(mlp(), "h1")), item=item)), (0,), [(None,)]),
    "tensor_engine.norm_ball:NormBall.__post_init__": guards(
        NormBall, (1.0,), [(0.0,), (float("inf"),), (1.0, 0.5)]),
    "tensor_engine.working_precision:working_dtype": guards(
        working_dtype, (Formed.FLOAT32, torch.bfloat16), [("float32", torch.bfloat16)]),
    "tensor_engine.frontend:_Builder.visit_materialized": (
        *(Plant(lambda body=body, make=make: _block(body, make or (lambda self, width: None)),
                clean[0] if clean else _block, raises=FrontendError)
          for body, make, *clean in VISITED.values()),
        *(Plant(fault, clean, raises=FrontendError) for fault, clean in (
            (lambda: _built(lambda width: _Returned(width, None)), _block),
            (_id_feature,
             lambda: _stopped("visit_materialized", lambda: _id_feature(mapped=True), "linear")),
            (lambda: _indexed_table(0),
             lambda: _stopped("visit_materialized", lambda: _indexed_table(1), "getitem_1")),
            *((lambda stop=stop: _sliced(stop), lambda: _stopped("visit_materialized", _selected, "getitem"))
              for stop in (lambda width: width // 3, lambda width: 8)),
            (lambda: _block(lambda self, y: torch.sort(y, dim=-1)[0]), _block),
            (lambda: _built(LastToken, {"tokens": "BT", "lengths": "B"},
                            lambda m: (torch.randint(0, 10, (2, 5)), torch.tensor([4, 2]))), _block),
            (_dropped_map, lambda: _stopped("visit_materialized", lambda: _dropped_map(
                drop=lambda width: nn.Conv2d(width, width, 1)), "drop"))))),
    "tensor_engine.frontend:_parameter_operation": _faults(
        (*(lambda f=f, fill=fill: _mapped(f, fill) for f, fill in MAPPED.values()), _entryless,
         lambda: _block(lambda self, y: y * (self.gain * self.ramp), _ramped),
         lambda: _block(lambda self, y: y * _cast_dependent(self.gain), _gain()),
         lambda: _block(lambda self, y: y * _value_dependent(self.gain), _gain())), lambda: _mapped(lambda w: w * 2)),
    "tensor_engine.frontend:_Builder.parameter_use": _faults(
        (lambda: _block(lambda self, y: F.linear(y, self.square * 2), _ones_square),),
        lambda: _mapped(lambda w: w * 2)),
    "tensor_engine.frontend:_Builder.probe_law": _faults(
        (lambda: _block(lambda self, y: y * math.log(self.width)),
         lambda: _block(lambda self, y: y * (self.width - 8))),
        lambda: _stopped("probe_law", lambda: _block(lambda self, y: y * math.sqrt(self.width)), "mul")),
    "tensor_engine.frontend:_Builder.extent_expression": (
        *_faults((lambda: _block(lambda self, y: F.pad(y, (0, 0, 0, y.shape[-1]))[:, :4]),),
                 lambda: _block(lambda self, y: F.pad(y, (0, 0, 0, 1))[:, :4])),
        *_faults((lambda: _block(lambda self, y: F.pad(y, (0, 0, 0, y.shape[1] ** 2))[:, :4]),
                  lambda: _block(lambda self, y: F.pad(y, (0, 0, 0, y.shape[1] * (self.width // 8)))[:, :4])),
                 lambda: _block(lambda self, y: F.pad(y, (0, 0, 0, y.shape[1]))[:, :4]))),
    "tensor_engine.frontend:_Builder.reject_runtime_literal": _faults(     # view sizes; other literals: `extent_free`
        (lambda: _block(lambda self, y: y * self.gain.view(y.shape[1] - y.shape[1] + 1, self.width), _gain()),),
        lambda: _block(lambda self, y: y * self.gain.view(y.shape[0] - y.shape[0] + 1, self.width), _gain())),
    "tensor_engine.frontend:_Builder.check_batch_copies": _faults(
        (lambda: _block(lambda self, y: (y.unsqueeze(2) * self.gain.expand(y.shape[0], self.width)).sum(2), _gain()),),
        lambda: _block(lambda self, y: y + self.gain.view(1, 1, -1).expand(y.shape[0], 1, -1), _gain())),
    "tensor_engine.frontend:_Builder.find_stream_inputs": _faults((lambda: _stack(_Plain), _unread_stack), _stack),
    "tensor_engine.frontend:_Builder.start_stream": _faults(
        (lambda: _input_stack(_early),), lambda: _stopped(
            "start_stream", lambda: _input_stack(lambda width: InputReadingStackNet(width, "embedding")))),
    "tensor_engine.frontend:_Builder.refuse_zero_gain": _faults(
        (lambda: _built(lambda width: _LayerNormed(width, True)),), lambda: _built(_LayerNormed)),
    "tensor_engine.frontend:_Builder.parameter_storage_shape": _faults(
        (lambda: _block(lambda self, y: y * self.gain.exp(), _shaped_gain),), lambda: _mapped(torch.exp)),
    "tensor_engine.frontend:_Builder.preserve_scalar_storage": _faults(
        (lambda: _built(lambda width: _Lerped(width, lambda width: (1,) if width == 8 else ())),
         lambda: _built(lambda width: _Lerped(width, lambda width: (2, 1, 1)))),
        lambda: _built(lambda width: _Lerped(width, lambda width: ()))),
    "tensor_engine.frontend:_Builder.run": _faults(
        (lambda: _block(lambda self, y: y * 2 if self.width == 8 else y * 2 * 3),
         lambda: _block(lambda self, y: y * 2 if self.width == 8 else y + 2),
         lambda: _block(lambda self, y: (lambda a: (lambda b: (a.add_(1), a + b)[1])(a * 2))(y.exp())),
         lambda: _built(lambda width: _WritesInput(width, lambda self, y: y))), _block),
    "tensor_engine.frontend:_Builder.visit": _faults(
        (lambda: _built(_Rolled, {"ids": "BT"}, IDS), lambda: _block(lambda self, y: F.layer_norm(y, (self.width,),
                                                                                              eps=-1.0))),
        _block),
    "tensor_engine.frontend:_Builder.placeholder": _faults(
        (lambda: _built(lambda width: _Made(width, lambda self, y: y), {"z": "BTF"}),
         lambda: _built(lambda width: _Made(width, lambda self, y: y), {"x": "BF"}),
         lambda: _built(lambda width: _Made(width, lambda self, y: y), {"x": "BQF"})), _block),
    "tensor_engine.frontend:_Builder.feature_input": _faults(
        (lambda: _scalar_trace(lambda self, sig: sig[:, None] * torch.zeros(self.width)[None]),
         lambda: _scalar_trace(lambda self, sig: sig[:, None] * torch.arange(self.width).float()[None]),
         lambda: _scalar_trace(lambda self, sig: (1 + sig)[:, None, None] * torch.ones(self.width)[None, None])),
        lambda: _scalar_trace(lambda self, sig: (1 + sig)[:, None] * torch.ones(self.width)[None])),
    "tensor_engine.frontend:_Builder.selected_table_use": tuple(
        Plant(lambda fault=fault: _cropped(fault),
              lambda at=at, clean=clean: _stopped("selected_table_use", lambda: _cropped(clean), at),
              raises=FrontendError)
        for fault, at, clean in (
            (lambda self, y: y + self.table[: y.shape[1]].to(torch.float16), "float_1",
             lambda self, y: y + self.table[: y.shape[1]].float()),
            (lambda self, y: y + self.table[: y.shape[1]].unsqueeze(dim=0), "unsqueeze",
             lambda self, y: y + self.table[: y.shape[1]].unsqueeze(0)),
            (lambda self, y: y + self.table[: y.shape[1]] * 2, "mul",
             lambda self, y: y * self.table[: y.shape[1]]))),
    "tensor_engine.frontend:_Builder.selector_expression": _faults(
        (lambda: _cropped(lambda self, y: y + self.table[: y.shape[1]].reshape(y.shape[0], -1).reshape(-1, 1)),),
        lambda: _cropped(lambda self, y: y + self.table[: y.shape[1]])),
    "tensor_engine.frontend:trace": (
        *_faults((lambda: _built(_Parametrized),), _block),
        *_faults((lambda: _deep({"depth": (2, 3)}, lambda width, depth: _Deep(width, depth, special=True)),
                  lambda: _deep({"depth": (1, 2), "repeats": (1, 2)}, _Deep)),
                 lambda: _deep({"depth": (1, 2)}, _Deep)),
        *_faults((lambda: _block(lambda self, y: F.pad(y, (True, False))),), _block),
        *_faults((lambda: _stack(_Unparameterized),), _stack),
        *_faults((lambda: _block(free={"ghost": ("a",)}),), _block),
        *_faults((lambda: _based(width=3), lambda: _based(batch=0),     # an effective batch, no traced batch axis
                  lambda: trace(lambda width: _Made(width, lambda self, y: y, lambda self, width: None), REACH_TOKENS,
                                (8, 16), {"x": "TSF"}, check=False, scale_bases={"batch": 4})),
                 lambda: _based(batch=4), ValueError),
        Plant(lambda: _batch_norm_stack(_DepthScaled), _batch_norm_stack, raises=FrontendError),
        *guards(lambda widths=(16, 32), axes=None, objective=None: trace(
            MLP, MLP_INPUTS, widths, {"x": "BF"}, axes=axes, objective=objective, check=False), (), [
            ((16, 32), {"width": (16, 32)}), ((16,),), ((16, 32), None, "mse"), ((16, 16),)],
            raises=(TypeError, ValueError, TypeError, FrontendError)),
        Plant(lambda: trace(lambda d_in: MLP(8, d_in), MLP_INPUTS, (32, 64), {"x": "BF"}, check=False),
              lambda: trace(MLP, MLP_INPUTS, (16, 32), {"x": "BF"}, check=False), raises=FrontendError)),
    "tensor_engine.frontend:Traced._groups": guards(_stack_groups, ({"width": 16, "depth": 1},),
                                                         [({"width": 16},)]),
    "tensor_engine.frontend:_rotary_candidates": _faults(
        (lambda: _built(lambda width: _Rotary(width, tables=(torch.cos, lambda e: torch.sin(2 * e)))),),
        lambda: _built(lambda width: _Rotary(width, head_dim=4, tables=(torch.cos, lambda e: torch.sin(2 * e))))),
    "tensor_engine.frontend:_Builder.visit_materialized.<locals>.scalar_expression": _faults(
        (lambda: _block(lambda self, y: F.linear(y, self.square[:, :self.square.size(dim=1)]), _square),
         lambda: _block(lambda self, y: F.linear(y[..., :self.width // 2],
                                                 self.square[:, :-(self.square.shape[1] // 2)]), _square),
         lambda: _rebound((slice(None), slice(None, 4.0)))),
        lambda: _block(lambda self, y: F.linear(     # its last bound is computed: a step of size // size
            y, self.square[:, ::self.square.size(1) // self.square.size(1)]), _square)),
    "tensor_engine.frontend:_Builder.visit_materialized.<locals>.selector_expression": _faults(
        (lambda: _rebound(4.0),), lambda: _block(lambda self, y: y * self.square[0], _square)),
    "tensor_engine.frontend:_Builder.unified_step": Plant(
        lambda: _builder().unified_step(SimpleNamespace(name="getitem"), [(1, 2), (1,)]),
        lambda: _builder().unified_step(SimpleNamespace(name="getitem"),      # one feature `Dim`'s size per build
                                        [(size,) for size in next(s for s in _builder().dims if len(set(s)) > 1)]),
        raises=FrontendError),
    "tensor_engine.frontend:_Builder.exact_count": Plant(     # 17 rounds the power law 4, 8, 16 at widths 8, 16, 32
        lambda: _builder().exact_count([4, 8, 17]), lambda: _builder().exact_count([4, 8, 16]),
        raises=FrontendError),
    "tensor_engine.frontend:_Builder.record_param": Plant(
        lambda: _builder().record_param("ghost", torch.zeros(2)),
        lambda: _stopped("record_param", _block), raises=FrontendError),
    "tensor_engine.frontend:_Builder.frequency_options": _faults(
        (lambda: _frequencies(frequencies=lambda b: next(iter(b.gms[0].graph.nodes))),
         lambda: _frequencies(sizes=lambda sizes: [size + 2 for size in sizes])), _frequencies),
    "tensor_engine.frontend:_Builder.declared_family": _faults(
        (lambda: _declared(lambda width: {"table": "linspace"}),
         lambda: _declared(lambda width: {"table": _linspace(2.0)} if width == 8 else {})),
        lambda: _declared(lambda width: {"table": _linspace(2.0)})),
    "tensor_engine.frontend:_Builder.attach_family": (
        Plant(lambda: _attached(True), _attached, raises=FrontendError),
        *_faults((lambda: _declared(lambda width: {"table": RotaryFrequencies()}),
                  lambda: _declared(lambda width: {"table": _linspace(2.5)})),
                 lambda: _declared(lambda width: {"table": _linspace(2.0)}))),
    "tensor_engine.frontend:_Builder.select_table": _faults(
        (lambda: _block(lambda self, y: y * torch.ones(y.shape[1], 1)[: y.shape[1]]),
         lambda: _built(GrowingAttribute)),
        lambda: _block(lambda self, y: y + self.table[: y.shape[1]], lambda self, width: self.register_buffer(
            "table", torch.linspace(-1.0, 1.0, 8 * width).reshape(8, width)))),
    "tensor_engine.frontend:_Builder.feature_map_on_base_data": _faults(
        (lambda: _shrinking(torch.tensor([7, 3])),),
        lambda: _scalar_trace(lambda self, sig: (1 + sig)[:, None] * torch.ones(self.width)[None])),
    "tensor_engine.frontend:position_axis": guards(
        lambda *roles: position_axis(SimpleNamespace(name="q"), SimpleNamespace(axes=[Axis(role) for role in roles])),
        ("batch", "pos", "feat"), [("batch", "feat")], raises=FrontendError),
    "tensor_engine.frontend:finite_key_count": guards(
        finite_key_count, (Axis("pos"), Axis("pos")), [(Axis("pos", runtime_position=("input", "x", 1)), Axis("pos"))],
        raises=FrontendError),
    "tensor_engine.frontend:_validate_gqa_heads": guards(
        _validate_gqa_heads, ("sdpa", 8, 2, 2), [("sdpa", 8, 2, 4), ("sdpa", 6, 4, 4)], raises=FrontendError),
    "tensor_engine.frontend:_Recorder.run_node": guards(_recorded, (4,), [(5,)], raises=FrontendError),
    "tensor_engine.frontend:_third_value": guards(_third_value, ("width", 8, 16), [("width", -2, 2)],
                                                  raises=FrontendError),
    "tensor_engine.frontend:_activation": guards(
        lambda f, options: _activation(SimpleNamespace(name="act"), ACTIVATION_FUNCTIONS[f], options),
        (F.leaky_relu, (("negative_slope", 0.1),)),
        [(F.softplus, (("beta", 2.0),)), (F.leaky_relu, (("negative_slope", 2.0),))], raises=FrontendError),
    "tensor_engine.frontend:_apply_parameter_operation": guards(
        _reapplied, ("exp", torch.ones(3)),
        [("gain", torch.ones(3)), ("exp", torch.ones(3, dtype=torch.float8_e4m3fn))],
        raises=FrontendError),
    "tensor_engine.frontend:_permutation_order": (
        *guards(_permuted, ("permute", (1, 0)), PERMUTATIONS[:2], raises=FrontendError),
        *guards(_permuted, ("movedim", (0, 1)), PERMUTATIONS[2:], raises=FrontendError)),
    "tensor_engine.frontend:_permutation_order.<locals>.argument": guards(
        _permuted, ("transpose", (0, 1)), [("transpose", (0,))], raises=FrontendError),
    "tensor_engine.frontend:_permutation_order.<locals>.axis": guards(
        _permuted, ("transpose", (0, 1)), [("transpose", ("a", 1)), ("transpose", (5, 0))], raises=FrontendError),
    "tensor_engine.frontend:repeated_blocks": tuple(
        Plant(lambda builds=builds: repeated_blocks(*builds(), _concrete),
              lambda: repeated_blocks(nn.Sequential(_linear()), nn.Sequential(_linear(), _linear()), _concrete),
              raises=FrontendError) for builds in REPEATED),
    "tensor_engine.frontend:_fx_trace": tuple(
        Plant(fault, clean, raises=FrontendError) for fault, clean in (
            (lambda: _without_duck_shapes(lambda: _fx_trace(Branch(16), (torch.randn(2, 32),))), _exported),
            (lambda: _fx_trace(Branch(16), (torch.randn(2, 32),)), lambda: _fx_trace(_linear())),
            (lambda: _fx_trace(Branch(16)), _exported),
            (lambda: _fx_trace(_Starred(), (torch.randn(2, 4), torch.randn(2, 4)), use_export=True), _exported))),
    "tensor_engine.frontend:_fx_trace.<locals>.ModuleTracer.call_module": _faults(
        (lambda: _module_tracer().trace(_Holding(Branch(16))),
         lambda: _module_tracer().trace(_Holding(nn.GRU(4, 4, batch_first=True)))),
        lambda: _module_tracer().trace(_Holding(_linear())), raises=fx.proxy.TraceError),
    "tensor_engine.frontend:Traced.ratios": guards(lambda scale: _mlp()[0].ratios(scale), (SCALE,), [
        ({"width": -1},), ({"ghost": 1.0},), ({},), (64,)], raises=(ValueError, ValueError, ValueError, TypeError)),
    "tensor_engine.parameterization:format_table": guards(
        lambda derivation: format_table(derive(_mlp()[0].graph) if derivation else _mlp()[1]), (False,), [(True,)],
        raises=TypeError),
    "tensor_engine.frontend:Traced._built_sizes": guards(
        _built_sizes, (), [((7, 16),), ((4, 4, 16), (4, 4, 32))], raises=FrontendError),
    "tensor_engine.frontend:Traced._engine_model": guards(_engine_model, (False,), [(True,)]),
    "tensor_engine.frontend:Traced.init_plan": guards(_init_plan, ("bias",), [("head",)], raises=FrontendError),
    "tensor_engine.setup_plan:_multipliers": (
        *guards(_applied, (), [({"ghost": Mono()},)]), Plant(_unfactored, _applied, raises=ValueError),
        Plant(_unbranched, lambda: _unbranched(branched=True), raises=ValueError)),
    "tensor_engine.frontend:Traced.set_multipliers": guards(_set_multipliers, (False,), [(True,)]),
    "tensor_engine.frontend:Traced.unit_factors": (
        Plant(lambda: _unit_factors(derivation=False), _unit_factors, raises=ValueError),
        Plant(lambda: _unit_factors(_TiedAfterTanh, unmapped=True), lambda: _unit_factors(_TiedAfterTanh),
              raises=FrontendError),
        Plant(lambda: _unit_factors(_twice_tanh), lambda: _unit_factors(_Twice), raises=FrontendError),
        Plant(lambda: _unit_factors(_reusing_stack), lambda: _unit_factors(_stacked), raises=FrontendError)),
    "tensor_engine.frontend:_stack_layer": guards(
        lambda members: frontend._stack_layer(_stacked_trace(_stacked), "blocks.0.fc.weight", members), (None,),
        [({"blocks": ()},)], raises=FrontendError),
    "tensor_engine.frontend:_concrete_stack_members": guards(
        lambda model: frontend._concrete_stack_members(_stacked_trace(_stacked), frontend._symbolic_trace(model)),
        (_Stacked(8),), [(_linear(),)], raises=FrontendError),
    "tensor_engine.frontend:_compare_one_projection_gradients": (
        *_faults((lambda: _projected(_reshaped_gradient), lambda: _projected(_dropped)), _projected),
        Plant(lambda: _projected(_cancelled), lambda: _projected(_shifted), raises=FrontendError)),
}

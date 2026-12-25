"""Planted faults of engine refusals: the frontend's builder, pooling, sinks, depth reads, residuals, relative steps."""
from __future__ import annotations

import contextlib
import importlib
import inspect
import itertools
import math
from dataclasses import replace
from fractions import Fraction
from functools import cache, partial
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from _pytest.mark.structures import ParameterSet
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, Graph, Mono, derive_for, parts
from tensor_engine.claims.schedules import _filter_dc_gain
from tensor_engine.counts import CountAnalysis, raw_scale
from tensor_engine.errors import (DerivationError, FirstStepRefused, FrontendError, LimitRefusal,
                                  UnsupportedMeasurementError)
from tensor_engine.formats import BF16
from tensor_engine.graph import DENSE
from tensor_engine.model_zoo.models import mlp, prenorm_mlp_stack
from tensor_engine.precision.quantity import Quantity
from tensor_engine.precision.rounding import RoundingNoise, neighbours
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.frontend import Axis, _Builder, trace
from tensor_engine.primitives.depth_read import DepthRead, depth_read
from tensor_engine.primitives.depth_stack import depth_stack
from tensor_engine.primitives.residual import Residual
from tensor_engine.primitives.sink_softmax import SinkSoftmax, sink_softmax
from tensor_engine.primitives.spatial_pool import SpatialPool, _max_pool_winners
from tensor_engine.relative import LARS, Relative
from tensor_engine.sde import Undetermined
from tensor_engine.tp.series import Series
from tests.plants import Plant, calls, guards
from tests.step_constants_cases import predict
from tests.frontend_cases_layout import AXES, ConvGLU, image_example
from tests.first_step_graphs import SINK_BASE, sink_attention
from tests.test_frontend_reach import _Grid
from tests.test_frontend_refusals import TOKENS, _FrozenFourier, _scores, _trace as _block_trace
from tests.test_fused_slices import bottlenecked_halves
from tests.test_physical_layouts import IMAGES, TwoAxisGain


# ----- primitives -----------------------------------------------------------------------------------------------------

def _sink(keys="dense", values="dense", zero_init=True):
    """`tests.first_step_graphs` sink attention's first-step constants."""
    return predict(sink_attention(keys, values, zero_init), ADAM, SINK_BASE, {"width": 1.0}, 2, 4)


def _sink_graph(mask="causal"):
    g = Graph()
    heads, hd = g.dim("heads", width=1), g.dim("head_dim")
    q, k = (g.input(name, (heads, hd), encoding=DENSE) for name in "qk")
    return SinkSoftmax.sink_softmax(g, g.contract(q, k, over=hd, name="scores"), "probs", mask=mask)


@cache
def _pool_graph():
    g = Graph()
    channels = g.dim("channels")
    x = g.input("x", channels, encoding=DENSE)
    return g, x, channels


def _pool(shape):
    g, x, _ = _pool_graph()
    return SpatialPool.spatial_pool(g, x, f"pool{len(g.ops)}", {"kind": "avg", "kernel_size": 2}, input_shape=shape)


def _winners(value, config, shape=(1, 1, 2, 2)):
    return _max_pool_winners(Series.of(value), lambda t: t, shape, config, False)


def _depth_read(start):
    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding=DENSE)
    return DepthRead.depth_read(g, start(g, x), "read")


@cache
def stack_ops():
    """A normalised and a plain residual of `prenorm_mlp_stack`, and the capture scales a derivation reads them at."""
    (_, normalized, scales), _ = calls(Residual, "capture_write_scale",
                                       lambda: derive_for(prenorm_mlp_stack(stream="normalized"), ADAM))[0]
    return normalized, scales


def _write_scope(fault):
    from tensor_engine import core
    from tensor_engine.defn import term
    op, _ = stack_ops()
    primitive = Residual()
    if fault == "unavailable":
        with mock.patch.object(core, "_LIB", None):
            return primitive.deferred_inputs(op)
    if fault == "unsupported":
        out = primitive.defn(op).out
        with mock.patch.object(primitive, "defn", return_value=term.Defn(replace(out, step=term.co("sq", out.step)))):
            return primitive.deferred_inputs(op)
    return primitive.deferred_inputs(op)


def _capture(params):
    normalized, scales = stack_ops()
    copied = type(scales)(scales)
    copied.__dict__.update(vars(scales), params=params(scales.params))
    return Residual().capture_write_scale(normalized, copied)


def _eps_statistic(step):
    normalized, _ = stack_ops()
    xs = [torch.randn(2, 4), torch.randn(2, 4)]
    return Residual().eps_statistic(normalized, xs, step, SimpleNamespace(factor=lambda op: 0.5))


class _Sinked(nn.Module):
    """Two-head attention through `sink_softmax` (``how``: "sink"); a feature axis last, a buffer as the sink, or a sink
    of another shape."""
    def __init__(self, width, how="sink"):
        super().__init__()
        self.width, self.how = width, how
        self.q, self.k, self.v = (nn.Linear(width, width) for _ in range(3))
        self.sink = nn.Parameter(torch.zeros((2, 1) if how == "reshaped" else (2,)))
        self.register_buffer("fixed", torch.zeros(2))

    def forward(self, x):
        heads = lambda y: y.view(2, 5, 2, self.width // 2).transpose(1, 2)  # noqa: E731
        scores = heads(self.q(x)) @ heads(self.k(x)).transpose(-2, -1)
        if self.how == "features":
            return sink_softmax(heads(self.v(x)), self.sink)
        sink = self.fixed if self.how == "buffer" else self.sink.view(2) if self.how == "reshaped" else self.sink
        return (sink_softmax(scores, sink, causal=True) @ heads(self.v(x))).transpose(1, 2).flatten(2)


class _DepthRead(nn.Module):
    """A depth stack of the input read once by query ``q`` (``how``: "read"), by a buffer, or twice by ``q``."""
    def __init__(self, width, how="read"):
        super().__init__()
        self.width, self.how = width, how
        self.inp, self.head = nn.Linear(width, width), nn.Linear(width, 3)
        self.q = nn.Parameter(torch.zeros(width))
        self.register_buffer("fixed", torch.zeros(width))

    def forward(self, x):
        stack = depth_stack(self.inp(x))
        y = depth_read(stack, self.fixed if self.how == "buffer" else self.q)
        return self.head(y + depth_read(stack, self.q) if self.how == "twice" else y)


def _traced(module, how):
    """``module`` traced on `TOKENS`."""
    return trace(lambda width: module(width, how), TOKENS, (8, 16), {"x": "BTF"}, check=False)


# ----- relative steps -------------------------------------------------------------------------------------------------

@cache
def _lars_law():
    return calls(Relative, "first_step", lambda: predict(mlp(biases=False), LARS, {"in": 8, "hidden": 16, "out": 4},
                                                         {"width": 1.0}, 2, 1))[0][0]


def _relative_first_step(std=None):
    relative, law, betas = _lars_law()
    return relative.first_step(law if std is None else replace(law, stored_std=std), betas)


def _relative_step(weight):
    return LARS.transform.execute(torch.ones(3, 4), {}, 1, (0.9, 0.99), 1e-8, weight=weight)


# ----- counts, rounding, schedules, slices ----------------------------------------------------------------------------

def _raw(count):
    g = Graph()
    return raw_scale(g.counts, count, CountAnalysis(g.counts))


def _rounding(step):
    return RoundingNoise("W", BF16, Quantity(Mono(), 1.0), step, Quantity(Mono(), 1e-4), Mono(), Mono(),
                         ()).variance({})


@cache
def _bottlenecked():
    return derive_for(bottlenecked_halves(), ADAM)


def _slice_steps(cut: bool):
    from tensor_engine import onset
    real = onset.orders

    def orders(*args, **kwargs):
        run = real(*args, **kwargs)
        return replace(run, lower=None) if cut else run
    with mock.patch.object(onset, "orders", orders):
        return parts.slice_steps(_bottlenecked(), ADAM)


# ----- the frontend's builder -----------------------------------------------------------------------------------------


def _id(value, default: str) -> str:
    """pytest's id of a parameter value."""
    if isinstance(value, str):
        return value.encode("unicode_escape").decode("ascii")
    if isinstance(value, (int, float, bool, type(None))):
        return str(value)
    return getattr(value, "__name__", default) if inspect.isfunction(value) or inspect.isclass(value) else default


def _parametrized(test) -> dict[str, dict]:
    """``test``'s parametrized cases by pytest id (marks bottom-up, ids joined by "-")."""
    marks = [mark for mark in getattr(test, "pytestmark", []) if mark.name == "parametrize"]
    options = []
    for mark in marks:
        names = mark.args[0]
        names = [name.strip() for name in names.split(",")] if isinstance(names, str) else list(names)
        given = mark.kwargs.get("ids")
        found = []
        for k, value in enumerate(mark.args[1]):
            values, case = (value.values, value.id) if isinstance(value, ParameterSet) else \
                ((value,) if len(names) == 1 else tuple(value), None)
            if case is None and given is not None:
                case = given(value) if callable(given) else given[k]
            if case is None:
                case = "-".join(_id(v, f"{name}{k}") for name, v in zip(names, values))
            found.append((str(case), dict(zip(names, values))))
        options.append(found)
    return {"-".join(case for case, _ in combo): {k: v for _, kw in combo for k, v in kw.items()}
            for combo in itertools.product(*options)}


def _unguarded(test, case: str | None = None):
    """``test`` (its parametrized ``case``) run with its `pytest.raises` blocks passing the exception on."""
    kwargs = _parametrized(test)[case] if case is not None else {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pytest, "raises", lambda *args, **kw: contextlib.nullcontext())
        if "monkeypatch" in inspect.signature(test).parameters:
            kwargs["monkeypatch"] = patch
        return test(**kwargs)


def _test(node: str):
    """The test ``"file::name[case]"`` of ``tests/`` run `_unguarded`."""
    module, _, name = node.partition("::")
    name, _, case = name.partition("[")
    return _unguarded(getattr(importlib.import_module(f"tests.{module}"), name), case[:-1] or None)


def _body(body):
    """`tests.test_frontend_refusals`' two projections q, k of the tokens handed to ``body(m, q, k)``, traced."""
    return _block_trace(body, check=False)


class _Ids(nn.Module):
    """An embedding of integer ids handed to ``body(m, ids)``."""
    def __init__(self, width, body):
        super().__init__()
        self.width, self.body = width, body
        self.embed = nn.Embedding(16, width)

    def forward(self, ids):
        return self.body(self, ids)


def _ids(body):
    """`_Ids` traced."""
    return trace(lambda width: _Ids(width, body), lambda m: (torch.randint(0, 16, (2, 5)),), (8, 16), {"ids": "BT"},
                 check=False)


# bodies a recorded `_Builder` call is taken from (`_recorded`)
GAIN = lambda m, q, k: q * m.q.bias          # noqa: E731
TABLE = lambda m, q, k: q + torch.ones(5, 1)  # noqa: E731
SEGMENTS = torch.tensor([0, 0, 1, 1, 2])


def _grouped(m, q, k, alpha=1, rows=slice(None), index=SEGMENTS):
    """A softmax over the fixed groups `SEGMENTS` of q's positions: exp(q) over its group's segment sum."""
    e = q.exp()
    return e / q.new_zeros(2, 3, m.width).index_add_(1, SEGMENTS, e, alpha=alpha)[rows, index]


SEGMENT_SUM = lambda m, q, k: q.new_zeros(2, 3, m.width).index_add_(1, SEGMENTS, q)  # noqa: E731
CROPPED_SUM = lambda m, q, k: SEGMENT_SUM(m, q[:, : q.shape[1]], k)  # noqa: E731
SIZED_SUM = lambda m, q, k: SEGMENT_SUM(m, q.reshape(2, q.shape[1], m.width), k)  # noqa: E731
ADJACENCY = lambda m, q, k: torch.eye(5) @ q  # noqa: E731
CHUNK = lambda m, q, k: q.chunk(2, -1)[0]  # noqa: E731
FEATURE_CAT = lambda m, q, k: torch.cat([q, k], -1)  # noqa: E731
# q transposed back and q's first example: other layouts and sizes to stand in for the second operand
CAT = lambda m, q, k: torch.cat([q, k + q.transpose(1, 2).transpose(1, 2) + q[:1]], 1)  # noqa: E731
MEAN = lambda m, q, k: q.mean(-1, keepdim=True)  # noqa: E731
TABLE_PRODUCT = lambda m, q, k: q * torch.full((5, 1), 2.0)  # noqa: E731
PICKED = lambda m, q, k: q[:, q.shape[2] // m.width + 1]  # noqa: E731
GATHER = lambda m, q, k: q[:, torch.tensor([0, 2, 4])]  # noqa: E731
GATHERED_CAT = lambda m, q, k: torch.cat([GATHER(m, q, k), GATHER(m, k, q)], 1)  # noqa: E731
CROP = lambda m, q, k: q[:, None][:, :, 1:3]  # noqa: E731
COPIES = lambda m, q, k: q[:, :, None].expand(2, 5, 3, m.width).flatten(2)  # noqa: E731
BATCH_MASK = lambda m, q, k: q * torch.ones(q.shape[0], q.shape[1], 1)  # noqa: E731
FOUR_HEADS = lambda m, q, k: q.view(2, 5, 2, m.width // 2)  # noqa: E731
HEADS_FIRST = lambda m, q, k: q.view(2, 5, 2, m.width // 2).permute(0, 2, 1, 3)  # noqa: E731


def _heads(m, y):
    """``y``'s two heads: (batch, heads, positions, head features)."""
    return y.view(2, 5, 2, m.width // 2).transpose(1, 2)


def _sdpa(m, q, k, **options):
    attended = F.scaled_dot_product_attention(_heads(m, q), _heads(m, k), _heads(m, k), **options)
    return attended.transpose(1, 2).flatten(2)


MASKED = lambda m, q, k: _sdpa(m, q, k, attn_mask=torch.ones(5, 5, dtype=torch.bool).tril())  # noqa: E731


def ATTENTION(m, q, k):  # noqa: N802
    """Softmax attention over q, k's two heads (`tests.test_frontend_refusals._scores`)."""
    scores, values = _scores(m, q, k)
    return (scores.softmax(-1) @ values).transpose(1, 2).flatten(2)


def _one_head(m, q, k):
    """SDPA over one inserted head."""
    return F.scaled_dot_product_attention(q[:, None], k[:, None], k[:, None]).flatten(1, 2)


def _broadcast_head(m, q, k):
    """SDPA of q's two heads over one head of k's first half, broadcast over them."""
    one = k[..., : m.width // 2].view(2, 5, 1, m.width // 2).transpose(1, 2)
    return F.scaled_dot_product_attention(_heads(m, q), one, one).transpose(1, 2).flatten(2)


class _UnviewedGain(TwoAxisGain):
    """`TwoAxisGain` with its gain stored in the shape it multiplies, so read without a view."""
    def __init__(self, width):
        super().__init__(width)
        self.gamma = nn.Parameter(torch.ones(1, 2, width // 2, 1, 1))

    def forward(self, x):
        h = self.fc(self.stem(x).permute(0, 2, 3, 1))
        b, hh, ww, c = h.shape
        h = h.permute(0, 3, 1, 2).reshape(b, 2, c // 2, hh, ww) * self.gamma
        return self.head(h.reshape(b, c, hh, ww).permute(0, 2, 3, 1).mean((1, 2)))     # pooled channels last


class _ChannelsLastGLU(ConvGLU):
    """`ConvGLU` chunked over the channels moved last (the chunk is kept per feature axis, not executable)."""
    def forward(self, x):
        a, b = self.conv(x).permute(0, 2, 3, 1).chunk(2, dim=-1)
        return self.out((a * torch.sigmoid(b)).permute(0, 3, 1, 2))


def _traced_by(source):
    """A trace through `_body` (a body) or `_test` (a test's ``"file::name[case]"``)."""
    return _test(source) if isinstance(source, str) else _body(source)


@cache
def _recorded(method: str, source) -> tuple:
    """The arguments (the builder first) and keywords of `_Builder.method`'s last call in `_traced_by(source)`."""
    return calls(_Builder, method, lambda: _traced_by(source))[-1]


def _again(method: str, source, edit=lambda args: args, **keywords):
    """`_Builder.method` called again on its recorded arguments (`_recorded`), ``edit``ed and ``keywords`` updated: an
    internal value the traced models do not produce."""
    args, recorded = _recorded(method, source)
    return getattr(_Builder, method)(*edit(list(args)), **{**recorded, **keywords})


def _model_input(args):
    """An edit of a recorded call's node to the traced model's first input."""
    builder = args[0]
    return [builder, next(n for n in builder.gms[0].graph.nodes if n.op == "placeholder"), *args[2:]]


def _changed(k: int, **fields):
    """An edit of argument ``k`` (a `Value`) to ``fields``, each a value or a function of the old `Value`."""
    return lambda args: [*args[:k], replace(args[k], **{name: field(args[k]) if inspect.isfunction(field) else field
                                                        for name, field in fields.items()}), *args[k + 1:]]


def _growing(axis: int = 0):
    """An edit of a recorded call's node to one reading a node whose ``axis`` grows between the builds."""
    def edit(args):
        builder, n = args[:2]
        node = next(node for node in builder.gms[0].graph.nodes
                    if isinstance(value := builder.records[0].get(node.name), torch.Tensor) and value.dim() > axis
                    and len({record[node.name].shape[axis] for record in builder.records}) > 1)
        return [builder, SimpleNamespace(name=n.name, args=(node, *n.args[1:])), *args[2:]]
    return edit


class _Rekeyed:
    """An fx node read with its keyword arguments updated by ``kwargs``; ``renamed``: under a fresh name, for a call
    that adds ops past the graph's own."""
    def __init__(self, node, renamed: bool, **kwargs):
        self.node, self.kwargs = node, {**node.kwargs, **kwargs}
        self.name = f"{node.name}_again" if renamed else node.name

    def __getattr__(self, name):
        return getattr(self.node, name)


def _rekeyed(edit=lambda args: args, renamed: bool = False, **kwargs):
    """``edit`` and the recorded call's node (argument 1) a `_Rekeyed` one."""
    def rekey(args):
        args = edit(args)
        return [args[0], _Rekeyed(args[1], renamed, **kwargs), *args[2:]]
    return rekey


def _as_positions(*axes: int):
    """An edit of a recorded call's operands (argument 2, a list whose first is a `Value`): its ``axes`` positions."""
    def edit(args):
        x = args[2][0]
        return [*args[:2], [replace(x, axes=[Axis("pos") if k in axes else axis for k, axis in enumerate(x.axes)]),
                            *args[2][1:]], *args[3:]]
    return edit


def _configured(k: int, **options):
    """An edit of a recorded call's argument ``k`` (a dict) to ``options``."""
    return lambda args: [*args[:k], {**args[k], **options}, *args[k + 1:]]


def _batch_second(args):
    """An edit of `expand_copies`' recorded value and axes to a layout whose batch axis is not leading."""
    x, axes = args[2], args[3]
    swap = lambda roles: [roles[1], roles[0], *roles[2:]]  # noqa: E731
    return [*args[:2], replace(x, axes=swap(x.axes), physical_axes=swap([axis.role for axis in x.axes])), swap(axes),
            *args[4:]]


class _Overridden:
    """A builder whose methods ``overrides`` replace, each given the real one first, or whose attribute an override
    value replaces: a callee's result or a record the traced models do not produce (torch or the callee refuses
    first)."""
    def __init__(self, builder, **overrides):
        self.builder, self.overrides = builder, overrides

    def __getattr__(self, name):
        real = getattr(self.builder, name)
        if name in self.overrides and not inspect.isfunction(self.overrides[name]):
            return self.overrides[name]
        if name in self.overrides:
            return lambda *args, **kwargs: self.overrides[name](real, *args, **kwargs)
        return getattr(_Builder, name).__get__(self) if callable(real) and hasattr(_Builder, name) else real


def _overridden(**overrides):
    """An edit of a recorded call's builder to `_Overridden` ``overrides``."""
    return lambda args: [_Overridden(args[0], **overrides), *args[1:]]


def _literal(name: str, value):
    """A `_Builder.literal` override reading ``value`` in every build for argument ``name``."""
    def literal(real, n, k, what=None, *rest):
        found = real(n, k, what, *rest)
        return tuple(value for _ in found) if what == name else found
    return literal


def _zeros_sized(whole: bool):
    """An edit of `base_extent`'s recorded zeros to ones sized by the runtime shape ``q.shape`` ``whole``, or by its
    extent ``q.shape[1]`` read whole."""
    def edit(args):
        builder, n, base, k = args
        shape = next(node for node in builder.gms[0].graph.nodes
                     if node.op == "call_function" and node.args[1:] == ("shape",))
        size = shape if whole else next(iter(shape.users))
        return [builder, n, _Rekeyed(base, False, size=(size,)), k]
    return edit


def _float_index(args):
    """An edit of `index`'s recorded builder to records holding its index as a float."""
    builder, n = args[:2]
    return [_Overridden(builder, records=[{**record, n.args[1][1].name: 2.5} for record in builder.records]), *args[1:]]


def _wide_table(args):
    """An edit of `multiply`'s recorded builder to records holding its fixed table with two extra leading axes."""
    builder, n = args[:2]
    table = next(node for node in n.args
                 if isinstance(node, torch.fx.Node) and builder.records[0][node.name].dim() == 2)
    return [_Overridden(builder, records=[{**record, table.name: record[table.name][None, None]}
                                          for record in builder.records]), *args[1:]]


def _unbroadcastable(args):
    """An edit of `lowered`'s recorded builder to records holding its second operand cut to 3 features."""
    builder, n = args[:2]
    second = n.args[1].name
    return [_Overridden(builder, records=[{**record, second: record[second][..., :3]} for record in builder.records]),
            *args[1:]]


def _grown_position(args):
    """An edit of `reshape`'s recorded call merging a runtime position axis with a fixed position axis that grows
    between the builds (its inferred extent then has no one runtime expression)."""
    builder, n, x = args
    sizes = {n.args[0].name: [(2, 5, 2 << k, 4) for k in range(3)], n.name: [(2, 10 << k, 4) for k in range(3)]}
    return [_Overridden(builder, shapes=lambda real, node: sizes.get(node.name) or real(node)), n,
            replace(x, axes=[*x.axes[:2], Axis("pos"), x.axes[3]])]


def _grid(view):
    """`tests.test_frontend_reach`'s width x width buffer added through ``view``."""
    return trace(lambda width: _Grid(width, view), lambda m: (torch.randn(2, m.width ** 2),), (8, 16), {"x": "BF"},
                 use_export=True, check=False)


CONTRASTIVE = "test_physical_layouts::test_in_batch_scores_read_any_transpose_spelling_alike[T]"
FOLDED = "test_physical_layouts::test_positions_folded_into_the_features_derive_as_an_unfold"
WINDOWS = "test_physical_layouts::test_window_partition_and_reverse_around_a_per_token_map_derive_its_rules"


def _b(body):
    """A case tracing ``body`` (`_body`)."""
    return partial(_body, body)


def _a(method: str, source, edit=lambda args: args, **keywords):
    """A case calling `_Builder.method` again (`_again`)."""
    return partial(_again, method, source, edit, **keywords)


def _case(case):
    """A test's ``"file::name[case]"`` run `_unguarded`, else a call."""
    return _test(case) if isinstance(case, str) else case()


def _node(args, name: str):
    """The recorded builder's base fx node ``name``."""
    return next(node for node in args[0].gms[0].graph.nodes if node.name == name)


def _laid_out(stored: list[str]):
    """A (batch, position, feature) value executed in the axis order ``stored``."""
    return SimpleNamespace(physical_axes=stored, storage_axes=(), axes=[Axis("batch"), Axis("pos"), Axis("feat")])


F_ = "test_frontend::"
P_ = "test_physical_layouts::"
R_ = "test_frontend_refusals::"
G_ = "test_frontend_gather::"
L_ = "test_frontend_cases_layout::"
# a `_Builder` method: a case tracing a model through it, and cases refused at its raises (tests of the repo run with
# their refusal passed on, model bodies, or a recorded call again on an internal value the models do not produce), or a
# list of such groups
BUILDER = {
    "materialize_layout": (_b(lambda m, q, k: q.transpose(1, 2).mean(-1)),
                           (F_ + "test_normalised_integer_ids_are_rejected",)),
    "add_table": (_b(TABLE), (
        _a("add_table", TABLE, _changed(2, kind="ids")), _b(lambda m, q, k: q + torch.ones(3, 1, 1, m.width)),
        _b(lambda m, q, k: q + torch.full((m.width,), float("-inf"))),
        P_ + "test_a_fixed_additive_score_table_is_refused_on_every_layout[per_window]")),
    "add_loaded_table": (partial(_grid, lambda t: t[None]), (
        F_ + "test_width_dependent_table_computed_in_forward_is_rejected",
        "test_frontend_reach::test_added_growing_buffer_read_through_a_reordering_view_rejects[<lambda>-permute]",
        partial(_grid, lambda t: t.expand(2, -1, -1)),
        "test_frontend_reach::test_added_buffer_rms_drift_is_accepted_inside_its_sampling_noise_only[-1-False-pair]",
        "test_frontend_reach::test_added_buffer_growing_along_positions_rejects")),
    # one group per operand kind: a zero table, a fixed table, a parameter, a tensor, a constant
    "multiply": [
        (_b(lambda m, q, k: q * torch.zeros(5, 1)), (
            P_ + "test_a_zero_table_computed_from_a_runtime_extent_is_refused",
            P_ + "test_a_zero_table_that_broadcasts_the_tensor_is_refused")),
        (_b(TABLE_PRODUCT), (
            F_ + "test_fixed_table_products_execute_or_reject_reciprocal[2.0-False-reverse_div]",
            _a("multiply", TABLE_PRODUCT, _overridden(fixed_table_values=lambda real, n, node: [torch.ones(5, 1),
                                                                                               torch.ones(1, 1)])),
            _a("multiply", TABLE_PRODUCT, _wide_table), _b(lambda m, q, k: q / torch.zeros(5, 1)),
            _b(lambda m, q, k: q * torch.full((5, 1), float("inf"))))),
        (_b(GAIN), (_b(lambda m, q, k: q / m.q.bias),)),
        (partial(trace, _UnviewedGain, IMAGES, (8, 16), {"x": "BCHW"}, check=False),
         (P_ + "test_a_view_of_a_gain_over_two_feature_axes_of_a_physical_layout_is_refused",)),
        (_b(lambda m, q, k: q * k), (_b(lambda m, q, k: q / k),)),
        (_b(lambda m, q, k: q * 2.0), (
            F_ + "test_a_constant_divided_by_a_tensor_is_not_a_scale",
            F_ + "test_a_constant_times_the_residual_stream_is_refused"))],
    "varied_axes": (_b(GAIN), (_a("varied_axes", GAIN, _changed(2, axes=lambda x: [*x.axes[:-1], Axis("pos")])),)),
    "power": (F_ + "test_a_shape_derived_constant_exponent_traces_as_a_product", tuple(
        F_ + test for test in (
            "test_a_power_of_a_non_activation_is_refused_by_its_kind",
            "test_powers_without_a_scale_rule_are_refused[<lambda>-varies with a scaling axis \\\\(read from a "
            "shape]"))),
    "lowered": (_b(lambda m, q, k: torch.expm1(q)), (
        _b(lambda m, q, k: torch.atan(q)), _b(lambda m, q, k: F.elu(q, alpha=m.width / 8)),
        _a("lowered", lambda m, q, k: torch.maximum(q, k), _unbroadcastable))),
    "lowered_operand": (_b(lambda m, q, k: torch.maximum(q, k)), (
        _b(lambda m, q, k: torch.maximum(q, m.q.bias)), _b(lambda m, q, k: torch.maximum(q, torch.tensor(-math.inf))))),
    "extent_free": (_b(BATCH_MASK), (
        _b(lambda m, q, k: q / q.new_full((), q.shape[0])),
        _b(lambda m, q, k: q * torch.ones(q.shape[0], 1, 1).add_(q.shape[0])),
        _b(lambda m, q, k: q * torch.ones(q.shape[0]).cumsum(0).reshape(-1, 1, 1)),     # a batch-index table
        _b(lambda m, q, k: q.masked_fill(torch.ones(1, 1, 1, dtype=torch.bool), torch.numel(q))))),
    "value_free": (_b(BATCH_MASK), (_a("value_free", BATCH_MASK, lambda args: [args[0], [_model_input(args)[1]],
                                                                                *args[2:]]),)),
    "replays": (_b(BATCH_MASK), (
        _b(lambda m, q, k: q * torch.ones(q.shape[0]).reshape(2)[0]),
        _b(lambda m, q, k: q / q.new_full((), torch.rand(()).item())))),                 # one sample of a draw
    "copy_extents": (_b(COPIES), (                       # sizes of any spelling, replayed
        _b(lambda m, q, k: q * q.sum(-1, keepdim=True).expand(-1, -1, q.shape[0] + 1).sum(-1, keepdim=True)),
        _b(lambda m, q, k: q * q.sum(-1, keepdim=True).expand(-1, -1, q.shape[0] * q.shape[1]).sum(-1, keepdim=True)),
        _b(lambda m, q, k: q.expand(q.shape[0] // 2 * 2, -1, -1)),
        _b(lambda m, q, k: q * torch.repeat_interleave(q.new_full((2,), 2).long()).sum()))),
    "check_copy_roles": [
        (_b(lambda m, q, k: q + q.mean(1, keepdim=True).expand(-1, q.shape[1], -1)), (
            _b(lambda m, q, k: q * q.sum(-1, keepdim=True).expand(-1, -1, q.shape[1]).sum(-1, keepdim=True)),
            _b(lambda m, q, k: q * q.sum(-1, keepdim=True).repeat_interleave(torch.full((), q.shape[0]), dim=-1)
               .sum(-1, keepdim=True)))),
        (_b(lambda m, q, k: q * torch.ones(1, 1, 1).expand(-1, q.shape[1], 1)),     # a fixed table's copy
         (_b(lambda m, q, k: q + m.q.bias.expand(q.shape[1], -1)),))],
    "lerp": (F_ + "test_mean_equal_shape_broadcast_layout_values_and_both_gradients[False-False-lerp]",
             (_b(lambda m, q, k: torch.lerp(q, k, 0.5)),)),
    "canonical_operand": (_b(lambda m, q, k: q @ k.transpose(-1, -2)),
                          ("test_frontend_reach::test_einsum_lowerings_keep_the_users_node_names",)),
    "attention_operand": [
        (_b(_one_head), (_a("attention_operand", ATTENTION, singleton_indices=(1, 2, 3)),)),
        (_b(_broadcast_head), (lambda: _again("attention_operand", ATTENTION, target_features=[Axis(
            "feat", _recorded("attention_operand", ATTENTION)[0][2].axes[-1].dim)] * 3),))],
    "matmul": [
        (_b(ATTENTION), (
            _b(lambda m, q, k: q @ m.q.bias),
            _a("matmul", ATTENTION, lambda a: [*a[:2], [a[2][0], replace(a[2][1], kind="param")]]),
            F_ + "test_handlers_materialize_metadata_layout_or_reject[matmul]")),
        (_b(ADJACENCY), (_b(lambda m, q, k: torch.ones(2, 5, 5) @ q),)),
        (partial(trace, partial(_FrozenFourier, project=False), TOKENS, (8, 16), {"x": "BTF"}, check=False),
         (R_ + "test_a_fixed_projection_of_a_frozen_value_is_refused_for_its_derived_scale",))],
    "batch_scores": (CONTRASTIVE, (
        _a("batch_scores", CONTRASTIVE, _changed(3, axes=lambda b: [Axis("feat"), b.axes[1]])),
        _a("batch_scores", CONTRASTIVE, _growing()))),
    "sdpa": [
        (_b(_sdpa), (
            F_ + "test_score_bias_near_misses_reject[keywords-scaled_dot_product_attention: scaled_dot_product_"
                 "attention's query, key and value passed by keyword]",
            _b(lambda m, q, k: _sdpa(m, q, k, enable_gqa=m.width > 8)))),
        (F_ + "test_a_table_read_at_fixed_buckets_and_added_to_scores_is_a_score_bias[causal]", (
            F_ + "test_score_bias_near_misses_reject[finite-scaled_dot_product_attention: a score bias with finite "
                 "fixed entries]",)),
        (_b(partial(_sdpa, is_causal=True)), (_a("sdpa", MASKED, _rekeyed(is_causal=True)),))],
    "reshape": [
        (_b(lambda m, q, k: q.view(2, 5, 2, m.width // 2).flatten(2)), (
            _b(lambda m, q, k: q.reshape(2, -1)), _b(lambda m, q, k: q.reshape(2, 5 * m.width)),
            _b(lambda m, q, k: q.view(2, q.shape[1], 2, m.width // 2).reshape(2, 10, m.width // 2)))),
        (_b(lambda m, q, k: q[:, None].reshape(2, 5, m.width)),
         (P_ + "test_one_traced_window_merged_into_the_batch_is_refused",)),
        (_b(lambda m, q, k: q.reshape(10, m.width)), (_b(lambda m, q, k: q.reshape(10, 2, m.width // 2)),)),
        (_b(lambda m, q, k: q.unflatten(-1, k.view(2, 5, 2, m.width // 2).shape[-2:])),
         (R_ + "test_unflatten_sizes_read_off_a_traced_shape_split_features_as_written",)),
        (_b(lambda m, q, k: q.view(2, q.shape[1], 2, m.width // 2).reshape(2, -1, m.width // 2)), (
            _a("reshape", lambda m, q, k: q.view(2, q.shape[1], 2, m.width // 2).reshape(2, -1, m.width // 2),
               _grown_position),))],
    "regroup_rows": (WINDOWS, (_a("regroup_rows", WINDOWS, lambda a: [*a[:3], [*a[3][:-1], Axis("feat")]]),)),
    "kept_fraction": (_b(lambda m, q, k: q[..., : m.width // 2]), (_b(lambda m, q, k: q[..., :4]),)),
    "permute": (_b(HEADS_FIRST), (
        _a("permute", HEADS_FIRST, _as_positions(2)),
        F_ + "test_physical_permutation_rejects_unrepresented_order[False]")),
    "fold_positions": (FOLDED, (_b(lambda m, q, k: q.flatten(1)),)),
    "reduction": [
        (_b(MEAN), (
            _b(lambda m, q, k: q.sum(-1, keepdim=True, dtype=torch.float64 if m.width > 8 else torch.float32)),
            F_ + "test_mean_explicit_dtype_rejects[False-False]", F_ + "test_mean_cross_build_keepdim_rejects[False]",
            _a("reduction", MEAN, _overridden(literal=_literal("dim", (2, -1)))),
            _b(lambda m, q, k: q.view(2, 5, 2, m.width // 2).mean((1, 3))))),
        (_b(lambda m, q, k: q.mean(1)),
         (F_ + "test_getitem_none_combined_selection_values_shapes_gradients[True-False-selector1]",))],
    "fixed_count": (F_ + "test_spatial_positions_flatten_executes_and_canonicalizes[False]", (
        F_ + "test_adaptive_pooling_rejects_growing_output_with_fixed_input[AdaptiveAvgPool2d-adaptive_avg_pool2d-"
             "False]",)),
    "spatial_unfold": (FOLDED, (
        _b(lambda m, q, k: F.unfold(q.view(2, 5, 2, m.width // 2), 1)),
        *(_a("spatial_unfold", FOLDED, _configured(3, **config))
          for config in ({"kernel_size": (0, 1)}, {"padding": (-1, 0)}, {"kernel_size": (100, 100)})))),
    "tensor_unfold": (F_ + "test_tensor_unfold_executes_and_tracks_window_as_fixed_features", (
        _b(lambda m, q, k: q.unfold(1, 2 if m.width > 8 else 3, 1).flatten(2)),
        F_ + "test_tensor_unfold_rejects_feature_axis_without_scaling_rule",
        _b(lambda m, q, k: q.unfold(1, 0, 1).flatten(2)))),
    "pooling": (F_ + "test_spatial_pool_fixed_count_scale_and_parity_rules", (
        F_ + "test_spatial_pooling_rejects_invalid_layout_and_growing_axes[False]",
        F_ + "test_functional_pool_configuration_varies_rejects[False-False]")),
    "concat": [
        (_b(lambda m, q, k: torch.cat([q, k], 1)), (
            partial(_ids, lambda m, ids: m.embed(torch.cat([ids, ids], 1))),
            _a("concat", CAT, _overridden(literal=_literal("dim", 7))),
            F_ + "test_concat_dimension_must_match_exactly_across_builds[False]",
            _b(lambda m, q, k: torch.cat([q, torch.zeros(2, 1, m.width)], 1)),
            _a("concat", CAT, lambda a: [*a[:2], [a[2][0], _node(a, "transpose")]]),
            _a("concat", CAT, lambda a: [*a[:2], [a[2][0], _node(a, "getitem")]]),
            _a("concat", GATHERED_CAT,
               _overridden(sizes=lambda real, node, k: (3, 4, 5) if k == 1 else real(node, k))))),
        (_b(lambda m, q, k: torch.cat([FOUR_HEADS(m, q, k), FOUR_HEADS(m, k, q)], -1)), (     # features not as pieces
            _b(lambda m, q, k: torch.cat([q, torch.ones(2, 5, 3)], -1)),
            _a("concat", FEATURE_CAT, _overridden(position_copies=lambda real, n, node, v, roles, suffix: replace(
                v, axes=[Axis("pos"), *v.axes[1:]]) if suffix == "_part1" else real(n, node, v, roles, suffix)))))],
    "repeat": (F_ + "test_mean_unsqueeze_repeat_shapes_values_input_gradients[feature_chain-False]",
               (R_ + "test_tensor_repeats_are_refused", _b(lambda m, q, k: q * q[0, 0].view(2, m.width // 2).repeat_interleave(2).sum()))),
    "copies": (_b(COPIES), (
        _b(lambda m, q, k: q.expand(3, 2, 5, m.width).sum(0)), _b(lambda m, q, k: q.repeat(1, 1, 2)))),
    "expand_copies": [
        (_b(COPIES), (_a("expand_copies", COPIES, lambda a: [*a[:4], _node(a, "q"), *a[5:]]),)),
        (_b(lambda m, q, k: q.transpose(1, 2)[..., None].expand(-1, -1, -1, 3)),     # batch, features, positions
         (_a("expand_copies", COPIES, _rekeyed(_batch_second, renamed=True)),))],
    "copy_axis": [
        (_b(COPIES), (
            _b(lambda m, q, k: q.repeat(1, 2, 1)),
            "test_frontend_reach::test_copies_over_a_runtime_extent_stay_ambiguous")),
        (_b(lambda m, q, k: q[:, None].expand(2, 3, 5, m.width).sum(1)), (      # inserted, beside a position axis
            _b(lambda m, q, k: q.mean(1, keepdim=True).expand(2, 3, m.width)),
            _b(lambda m, q, k: q.mean(1)[:, None].expand(2, 3, m.width)))),
        (_b(lambda m, q, k: q + q[0].unsqueeze(0).expand(q.shape[0], -1, -1)),       # the one batch axis
         (_b(lambda m, q, k: q[:, :, None].expand(-1, -1, q.shape[0], -1).sum(2)),))],
    "index": [
        (_b(lambda m, q, k: q[:, :, : m.width // 2]), (
            _b(lambda m, q, k: q[:, :, : q.shape[1]]), F_ + "test_position_selector_variation_reject[int-False]",
            _b(lambda m, q, k: q[..., ::2]), _b(lambda m, q, k: q.transpose(0, 1)[:, :1]),
            F_ + "test_handlers_materialize_metadata_layout_or_reject[feature_slice]")),
        (_b(lambda m, q, k: q[:, 0]), (                                             # one position by an int
            F_ + "test_growing_position_selection_is_rejected[False-0]",
            _b(lambda m, q, k: q[:, :, 0, None]), _b(lambda m, q, k: q[:, None][:, :, 2]),
            _a("index", PICKED, _float_index))),
        (_b(lambda m, q, k: q[:, 1:3]), (_b(lambda m, q, k: q[:, None][:, :, 1:3, : m.width // 2]),)),
        (_b(lambda m, q, k: q[:1]), (_b(lambda m, q, k: q.transpose(0, 1)[None][:, 1:3, 0:1, : m.width // 2]),))],
    "feature_index": (F_ + "test_unbind_last_feature_axis_executes_exactly[-1]", (
        F_ + "test_unbind_varying_selection_is_rejected[last]",
        F_ + "test_unbind_of_a_growing_axis_is_refused[False--1]",
        _b(lambda m, q, k: q.unbind(1)[0]))),
    "position_crop": [
        (_b(CROP), (
            _b(lambda m, q, k: q[:, None][:, :, 1:4:2]), _b(lambda m, q, k: q[:, None][:, :, 1:9]))),
        (_b(lambda m, q, k: q[:, None][:, 0:1]), (     # an inserted axis: no runtime extent, one size in every build
            _a("position_crop", CROP, lambda a: _growing(2)(_changed(2, axes=lambda x: [*x.axes[:2], Axis("pos"),
                                                                                      *x.axes[3:]])(a))),))],
    "fixed_index_table": [
        (_b(ADJACENCY), (
            _b(lambda m, q, k: q[:, torch.arange(q.shape[1]).flip(0)]),
            _b(lambda m, q, k: torch.ones(m.width, 5) @ q),
            R_ + "test_a_matmul_with_a_fixed_left_operand_drawn_per_build_is_refused[False]")),
        (_b(lambda m, q, k: q.new_zeros(2, 3, m.width).scatter_add(
            1, SEGMENTS[None, :, None].expand(2, 5, m.width), q)),
         (_b(lambda m, q, k: torch.zeros_like(q).scatter_add(
             1, ((torch.arange(5)[None, :, None] + torch.arange(m.width)) % 5).expand(2, -1, -1), q)),))],
    "gather": (_b(GATHER), (
        _b(lambda m, q, k: q[:, torch.tensor([[0, 1]])].flatten(2)), _b(lambda m, q, k: q[torch.tensor([0, 1])]),
        _a("gather", GATHER, _overridden(sizes=lambda real, node, k: (5, 6, 7))),
        _a("gather", GATHER, lambda a: [*a[:3], [], a[4]]))),
    "segment_base": (_b(SEGMENT_SUM), (_b(lambda m, q, k: q.new_zeros(2, 3, 2 * m.width).scatter_add(
        1, SEGMENTS[None, :, None].expand(2, 5, m.width), q)),)),
    "fresh_zeros": (_b(SEGMENT_SUM), (_b(lambda m, q, k: torch.zeros(2, 3, m.width).index_add_(1, SEGMENTS, q)),
                                      _b(lambda m, q, k: q.new_ones(2, 3, m.width).index_add_(1, SEGMENTS, q)))),
    "group_softmax": (G_ + "test_a_group_with_no_entry_is_a_softmax_over_the_others", (
        _a("group_softmax", G_ + "test_a_group_with_no_entry_is_a_softmax_over_the_others",
           _overridden(val=lambda real, node: replace(real(node), kind="const"))),
        _b(lambda m, q, k: (lambda e: e / q.new_zeros(2, 5, m.width).index_add_(0, torch.tensor([1, 0]), e)[
            torch.tensor([1, 0])])(q.exp())),
        _b(partial(_grouped, alpha=2)), _b(partial(_grouped, rows=slice(0, 1))),
        _b(partial(_grouped, index=torch.tensor([0, 1, 1, 2, 2]))))),
    "segment_sum": (_b(SEGMENT_SUM), (
        _a("segment_sum", SEGMENT_SUM, lambda a: [a[0], _Rekeyed(a[1], False, source=a[1].args[2])]),
        _b(lambda m, q, k: q.new_zeros(2, 3, m.width).index_add_(1, SEGMENTS, q, alpha=1 if m.width == 8 else 2)),
        _b(lambda m, q, k: q.new_zeros(2, 3 + (m.width > 8), m.width).index_add_(1, SEGMENTS, q)),
        _b(lambda m, q, k: q.new_zeros(2, 3, m.width).scatter_add(1, SEGMENTS[None, :, None].expand(2, 5, 1), q)),
        _a("segment_sum", SEGMENT_SUM,
           _overridden(fixed_index_table=lambda real, *args, **kw: real(*args, **kw)[None])))),
    "base_extent": (_a("base_extent", SIZED_SUM, _zeros_sized(True)),
                    (_a("base_extent", SIZED_SUM, _zeros_sized(False)),)),
    "position_table": (_b(ADJACENCY), (
        _b(lambda m, q, k: (torch.eye(2) @ q.view(2, 5, 2, m.width // 2)).flatten(2)),
        _a("position_table", ADJACENCY, lambda a: [*a[:5], torch.ones(3, 4), *a[6:]]),
        _b(lambda m, q, k: (torch.eye(5) - 0.1) @ q))),
    "traced_layout": (_b(SEGMENT_SUM), (_b(CROPPED_SUM),)),
    "tuple_value": (_b(CHUNK), (F_ + "test_unsupported_tensor_tuple_producer_is_explicit",)),
    "getitem": [
        (_b(CHUNK), (
            _a("getitem", CHUNK, lambda a: [*a[:2], [("chunk", SimpleNamespace(name="chunk", args=(), kwargs={})), 0]]),
            _a("getitem", CHUNK, _overridden(val=lambda real, node: replace(real(node), kind="param"))),
            F_ + "test_tuple_slice_varying_arguments_are_rejected[dimension-chunk]",
            F_ + "test_tuple_slice_varying_arguments_are_rejected[selector-chunk]",
            _b(lambda m, q, k: q.chunk(5, 1)[0]))),
        (partial(trace, _ChannelsLastGLU, image_example, None, {"x": "BCHW"}, axes=AXES, check=False),
         (L_ + "test_a_feature_chunk_over_several_position_axes_is_refused_by_its_reason",)),
        (_a("getitem", CHUNK, lambda a: [*a[:2], [(a[2][0],), 0]]), (              # an index inside the tuple
            _a("getitem", CHUNK, lambda a: [*a[:2], [(None,), 0]]), _a("getitem", CHUNK, lambda a: [*a[:2], [5, 0]])))],
}


PLANTS = {
    "tensor_engine.primitives.sink_softmax:SinkSoftmax.first_step": Plant(
        lambda: _sink("dense", "dense", False), _sink, raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.sink_softmax:_uncorrelated_values": Plant(
        lambda: _sink("dense", "tokens"), _sink, raises=UnsupportedFirstStepError),
    "tensor_engine.primitives.sink_softmax:SinkSoftmax.sink_softmax": Plant(
        lambda: _sink_graph(mask="sliding"), _sink_graph, raises=ValueError),
    "tensor_engine.primitives.sink_softmax:SinkSoftmax.trace": tuple(
        Plant(lambda how=how: _traced(_Sinked, how), lambda: _traced(_Sinked, "sink"), raises=FrontendError)
        for how in ("features", "buffer", "reshaped")),
    "tensor_engine.primitives.depth_read:DepthRead.trace": tuple(
        Plant(lambda how=how: _traced(_DepthRead, how), lambda: _traced(_DepthRead, "read"), raises=FrontendError)
        for how in ("buffer", "twice")),
    "tensor_engine.primitives.spatial_pool:SpatialPool.spatial_pool": tuple(
        Plant(lambda shape=shape: _pool(shape), lambda: _pool(("batch", _pool_graph()[2], 2, 2)), raises=error)
        for shape, error in (((("batch", _pool_graph()[2], _pool_graph()[2], 2)), DerivationError),
                             ((2, _pool_graph()[2], 2, 2), ValueError))),
    "tensor_engine.primitives.spatial_pool:_max_pool_winners": tuple(
        Plant(lambda case=case: _winners(*case), lambda: _winners(torch.randn(1, 1, 2, 2), {"kernel_size": 2}),
              raises=LimitRefusal)
        for case in ((torch.ones(1, 1, 1, 1), {"kernel_size": 2, "dilation": 2, "padding": 1}, (1, 1, 1, 1)),
                     (torch.tensor([[[[1.0, float("inf")], [0.0, 2.0]]]]), {"kernel_size": 2}))),
    "tensor_engine.primitives.depth_read:DepthRead.depth_read": tuple(
        Plant(lambda start=start: _depth_read(start),
              lambda: _depth_read(lambda g, x: g.depth_stack(x, "stack")), raises=ValueError)
        for start in (lambda g, x: x, lambda g, x: g.stream(x, "stream", depth=Mono.of(depth=1)))),
    "tensor_engine.defn.fold:_scope": guards(_write_scope, (None,), [("unavailable",), ("unsupported",)], DerivationError),
    "tensor_engine.defn.fold:Write.scale": Plant(
        lambda: _capture(lambda params: {}), lambda: _capture(dict), raises=ValueError),
    "tensor_engine.defn.normalise:measure": Plant(
        lambda: _eps_statistic(None), lambda: _eps_statistic(torch.full((4,), 0.1)), raises=UnsupportedMeasurementError),
    "tensor_engine.relative:Relative.__post_init__": tuple(
        Plant(lambda edit=edit: edit(LARS.transform), lambda: replace(LARS.transform, floor=0.5), raises=ValueError)
        for edit in (lambda lars: replace(lars, floor=2.0, ceiling=1.0),
                     lambda lars: Relative(lars, normalised=False))),
    "tensor_engine.relative:Relative.execute": tuple(
        Plant(lambda weight=weight: _relative_step(weight), lambda: _relative_step(torch.ones(3, 4)), raises=error)
        for weight, error in ((None, ValueError), (torch.zeros(3, 4), UnsupportedMeasurementError))),
    "tensor_engine.relative:Relative.first_step": Plant(
        lambda: _relative_first_step(0.0), _relative_first_step, raises=FirstStepRefused),
    "tensor_engine.counts:raw_scale": tuple(
        Plant(lambda count=count: _raw(count), lambda: _raw(("pool", 8, 2, 2, 0, 1, False)), raises=ValueError)
        for count in ([8], ("pool", 8, 2, 2, 0, 1, "floor"))),
    "tensor_engine.precision.rounding:RoundingNoise.variance": Plant(
        lambda: _rounding(Undetermined("step RMS: open")), lambda: _rounding(Quantity(Mono(), 1e-3)),
        raises=DerivationError),
    "tensor_engine.precision.rounding:neighbours": Plant(
        lambda: neighbours(BF16, Fraction(2) * BF16.max), lambda: neighbours(BF16, Fraction(3, 7)), raises=ValueError),
    "tensor_engine.claims.schedules:_filter_dc_gain": Plant(
        lambda: _filter_dc_gain((), a=1.0, c=0.5, r=1.0), lambda: _filter_dc_gain((), a=1.0, c=0.5, r=0.9),
        raises=ValueError),
    "tensor_engine.frontend:_Builder.executed_axes": Plant(
        lambda: _Builder.executed_axes(SimpleNamespace(name="x"), _laid_out(["batch", "feat", "feat"])),
        lambda: _Builder.executed_axes(SimpleNamespace(name="x"), _laid_out(["batch", "feat", "pos"])),
        raises=FrontendError),
    "tensor_engine.frontend:_Builder.pool_config": (
        Plant(lambda: _Builder.pool_config(nn.MaxPool2d(2, return_indices=True)),
              lambda: _Builder.pool_config(nn.MaxPool2d(2)), raises=FrontendError),
        Plant(lambda: _Builder.pool_config(nn.AdaptiveMaxPool2d(2, return_indices=True)),
              lambda: _Builder.pool_config(nn.AdaptiveMaxPool2d(2)), raises=FrontendError),
        Plant(lambda: _Builder.pool_config(F.max_pool2d, (2, None, 0, 1, False, True)),
              lambda: _Builder.pool_config(F.max_pool2d, (2,)), raises=FrontendError),),
    "tensor_engine.parts:slice_steps": Plant(
        lambda: _slice_steps(True), lambda: _slice_steps(False), raises=DerivationError),
}

PLANTS |= {f"tensor_engine.frontend:_Builder.{method}": tuple(
    Plant(partial(_case, fault), partial(_case, clean), raises=FrontendError)
    for clean, faults in (groups if isinstance(groups, list) else [groups]) for fault in faults)
    for method, groups in BUILDER.items()}

NOT_CHECKS = {
    "tensor_engine.primitives.base:Primitive.stream_role":
        "the pre-binding role label, not a verdict; Graph._op checks it against the term (refusals_8)",
    "tensor_engine.primitives.spatial_pool:SpatialPool.predict":
        "unplantable: refuses unconditionally (no moment rule), so no input returns",
    "tensor_engine.primitives.spatial_pool:SpatialPool.limit_fluctuation":
        "unplantable: refuses unconditionally (no position covariance), so no input returns",
}

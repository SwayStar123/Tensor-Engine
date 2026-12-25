"""Planted faults of the frontend builder's refusals, the claims' attainment reader's, the TP limit's comparison and
update guards, and a few engine invariants."""
from __future__ import annotations

import copy
import functools
import math
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, DUAL, MUON, Mono, derive_for, overdrive, primitives, step_damping
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.claims import attainment
from tensor_engine.claims.attainment import InitStructure, Symbolic, concrete, forward_attained, sym
from tensor_engine.claims.coefficient_certificates import C, Q, theta
from tensor_engine.claims.shift_exp import _difference
from tensor_engine.errors import DerivationError, FrontendError, LimitRefusal
from tensor_engine.frontend import Axis, Value, _Builder, trace
from tensor_engine.graph import Graph
from tensor_engine.linear_filter import Filter
from tensor_engine.model_zoo import models as M
from tensor_engine.onset import TRAINED_ALIGNMENT, zero_at_init
from tensor_engine.overdrive import _use_index, use_drives
from tensor_engine.provenance import Parity, _refuse_undetermined, init_provenance
from tensor_engine.rules import Assumptions, ParamScales
from tensor_engine.tp import compare as tp_compare
from tensor_engine.tp.compare import _alignment_note, copy_deviation_rows, particle_noise
from tensor_engine.tp.series import Floor, Series
from tensor_engine.tp.updates import leading_common, representable
from tensor_engine.validate import at_measurement
from tests.plants import Plant, calls, guards
from tests.plants.refusals_0 import _stopped
from tests.test_dual_overdrive import _tied_head
from tests.test_embedding_max_norm import TOKENS as VIEWED_TOKENS, ViewedTable
from tests.test_frontend_reach import _PositionTable, _trace_positions
from tests.test_tp_rank_regime import BASE, TOKENS, _compare, _derive
from tests.tp_primitive_cases import _mhc_compare

ONE = Mono()
SCALES = ("sigma", "mu", "grown")       # a parameter's symbolic scales (`solve._symbolic_forward`)


# ---- the claims' attainment reader ------------------------------------------------------------------------------
@functools.cache
def _linear():
    """A linear use's op, its init structure and its forward rule attributed (`Symbolic.run`'s arguments too)."""
    g = Graph()
    y = g.linear(g.input("x", g.dim("in", base_size=4)), g.dim("n", base_size=4, width=1), "W")
    g.loss(y)
    run = (y.producer, "forward", None, Assumptions(), ParamScales(*map(sym, SCALES)), (True,))
    return run, InitStructure(g, *zero_at_init(g), Assumptions()), Symbolic().run(*run)


def _attained(found):
    run, init, attributed = _linear()
    values = dict.fromkeys(("x0", "factor", *SCALES), ONE)
    role = concrete(attributed[0].term, values)
    return forward_attained(run[0], role, values, attributed if found == "attributed" else found,
                            attainment.attains_table(), init)


def _running():
    reader = Symbolic()
    reader.running = True
    return reader


def _backward(overlisting: bool):
    """`Symbolic.run` on the linear use's backward, its rule listing a gradient past its one input or not."""
    run = _linear()[0]
    rule = type(primitives.of(run[0]))
    real = rule.backward
    listed = (lambda self, *args: [*real(self, *args), args[2]]) if overlisting else real
    with mock.patch.object(rule, "backward", listed):
        return Symbolic().run(run[0], "backward", *run[2:])


def _helper(read: bool, gain: bool):
    """A helper's value through `Symbolic.helper`, reading a claim coefficient or not."""
    reader = Symbolic()
    return reader.helper(lambda: (read and reader.coef("claim", 0)) or Mono.of(width=1), (), {}, gain)


# ---- the TP limit -----------------------------------------------------------------------------------------------
def _rows(seed: int, fewer: int) -> list:
    """Rows of a replica: one at a real order, jittered by seed, one without an order."""
    jitter = 1 + 0.01 * torch.randn(1, generator=torch.Generator().manual_seed(seed % 2 ** 62)).item()
    return [("delta", "real", 1, Fraction(0), jitter), ("delta", "zero", 1, None, 0.0)]


def _noise(family: set):
    return particle_noise(_rows(0, 1), _rows, 0, 2, family)


def _rank_compare(optimizer, measured: bool):
    """`tests.test_tp_rank_regime`'s comparison of the MLP, its counts declared at the limit's when ``measured``."""
    graph = at_measurement(M.mlp(depth=2), BASE, {}, batch=TOKENS.shape[0], seq=TOKENS.shape[1]) if measured \
        else M.mlp(depth=2)
    return _compare(graph, _derive(graph, optimizer), optimizer)


@functools.cache
def _deviation_call() -> tuple:
    """`copy_deviation_rows`' arguments in the mHC graph's comparison (`tests.tp_primitive_cases`)."""
    return calls(tp_compare, "copy_deviation_rows", _mhc_compare.__wrapped__)[0][0]


def _deviation(change=lambda graph, trace, derivation: (graph, trace, derivation)):
    graph, trace, derivation, ahead, *rest = _deviation_call()
    return copy_deviation_rows(*change(graph, trace, derivation), ahead, *rest)


def _deviating(name: str):
    """The comparison's derivation reading only a deviation of tensor ``name`` along its first deviation's axis."""
    def change(graph, trace, derivation):
        (_, axis), order = next(iter(derivation.deviation.items()))
        return graph, trace, replace(derivation, deviation={(name, axis): order})
    return change


def _off_axis():
    """A flow holding the graph input, which has no copy axis (`copies.flows` never builds one)."""
    real = tp_compare.flows
    with mock.patch.object(tp_compare, "flows", lambda graph: tuple(
            replace(flow, tensors={*flow.tensors, "tokens"}) for flow in real(graph))):
        return _deviation(_deviating("tokens"))


def _absent(graph, trace, derivation):
    """The trace with the deviation's tensor dropped from every step after the first."""
    name, _ = next(iter(derivation.deviation))
    steps = [trace.values[0], *({k: v for k, v in step.items() if k[0] != name} for step in trace.values[1:])]
    return graph, replace(trace, values=steps), replace(derivation, deviation=dict([next(iter(
        derivation.deviation.items()))]))


def _gradient(*rows):
    return leading_common([(Series.of(d) if isinstance(d, torch.Tensor) else d, Series.of(x)) for d, x in rows])


_D, _X, _E = (torch.randn(8, 1, generator=torch.Generator().manual_seed(k), dtype=torch.float64) for k in range(3))
HALF = Fraction(-1, 2)
_ZERO = Series.of(torch.zeros(8, 1, dtype=torch.float64))


# ---- engine invariants ------------------------------------------------------------------------------------------
@functools.cache
def _provenance():
    return init_provenance(M.mlp())


@functools.cache
def _use_call() -> tuple:
    """`_use_index`'s arguments in `use_drives` of the tied head under the dual step."""
    return calls(overdrive, "_use_index", lambda: use_drives(derive_for(_tied_head(ONE), DUAL), DUAL))[0][0]


def _damping(patch=None):
    """`step_damping.damping` of the MLP under Adam, ``patch`` (name, wrapper of the real callee) planted."""
    d = derive_for(M.mlp(), ADAM)
    if patch is None:
        return step_damping.damping(d, ADAM)
    name, wrap = patch
    with mock.patch.object(step_damping, name, wrap(getattr(step_damping, name))):
        return step_damping.damping(d, ADAM)


def _late(real):
    """Every parameter's update starting at step 2: nothing it reads has changed then."""
    return lambda d, strict=True: (lambda on: replace(on, update=dict.fromkeys(on.update, 2)))(real(d, strict=strict))


def _unsettling(real):
    return lambda *args: replace(real(*args), unsettled=("a share still moving",))


PLANTS = {
    "tensor_engine.claims.attainment:Symbolic._read": Plant(
        lambda: Symbolic().coef("claim", 0), lambda: _helper(True, False), raises=DerivationError),
    "tensor_engine.claims.attainment:Symbolic._tag": Plant(
        lambda: _helper(False, True), lambda: _helper(False, False), raises=DerivationError),
    "tensor_engine.claims.attainment:Symbolic.run": (
        Plant(lambda: _running().run(*_linear()[0]), lambda: Symbolic().run(*_linear()[0]), raises=DerivationError),
        Plant(lambda: _backward(True), lambda: _backward(False), raises=ValueError)),
    "tensor_engine.claims.attainment:concrete": guards(
        concrete, (sym("x0"), {"x0": Mono.of(width=1)}), [(sym("x0"), {})], DerivationError),
    "tensor_engine.claims.attainment:forward_attained": guards(
        _attained, ("attributed",), [(None,), ([],)], DerivationError),
    "tensor_engine.tp.compare:_alignment_note": guards(
        _alignment_note, (SimpleNamespace(stated=(TRAINED_ALIGNMENT,)),), [(SimpleNamespace(stated=()),)]),
    "tensor_engine.tp.compare:compare": guards(
        _rank_compare, (MUON.with_settings(rank="auto"), True), [(Chain(Orthogonal(rank="full"), "muon"), False)],
        LimitRefusal),
    "tensor_engine.tp.compare:copy_deviation_rows": guards(
        lambda fault: fault(), (_deviation,), [(lambda: _deviation(_deviating("tokens")),), (_off_axis,),
                                                (lambda: _deviation(_absent),)]),
    "tensor_engine.tp.compare:particle_noise": guards(_noise, ({("delta", "real", 1)},), [({("delta", "zero", 1)},)]),
    "tensor_engine.tp.updates:leading_common": guards(
        _gradient, ((_ZERO, _X),), [((Series(_ZERO.terms, Floor(Fraction(-1))), _X),)], LimitRefusal) + guards(
        _gradient, ((Series.of(_D) + Series.of(_E, HALF), _X), (-_D, _X)), [
            ((Series(Series.of(_D).terms, Floor(Fraction(0))), _X),),
            ((Series.of((0.5 + 1e-12) * _D) + Series.of(_E, HALF), _X), (-(0.5 - 1e-12) * _D, _X)),
            ((_D, _X), (-_D, _X))], LimitRefusal),
    "tensor_engine.tp.updates:representable": guards(
        representable, (torch.ones(2), "a move"), [(torch.tensor([1.0, float("inf")]), "a move")], LimitRefusal),
    "tensor_engine.provenance:Parity.of": guards(Parity.of, ({"a": -1, "b": 0},), [({"a": 1},), ({"a": True},)]),
    "tensor_engine.provenance:_refuse_undetermined": guards(
        lambda change: _refuse_undetermined(change(_provenance())), (lambda out: out,), [
            (lambda out: replace(out, moving=["W_in"]),),
            (lambda out: replace(out, unsettled={"stream": ["W_in"]},
                                 contractions=[replace(out.contractions[0], lineage=True)]),)], DerivationError),
    "tensor_engine.linear_filter:Filter.__post_init__": guards(
        Filter, ((1.0,), ((0.5, 0.5),)), [((),), ((1.0,), ((0.5, 1.5),))]),
    "tensor_engine.linear_filter:Filter.autocorrelation": guards(
        lambda taps: Filter(taps).autocorrelation(), ((1.0, 0.5),), [((0.0,),)]),
    "tensor_engine.claims.shift_exp:_difference": guards(
        _difference, (Q(theta("tau"), Mono.of(width=1)), Q(theta("moment"), Mono.of(width=1)), "a bound"),
        [(Q(theta("tau"), Mono.of(width=1)), C(1), "a bound")]) + guards(
        _difference, (C(1), Q(theta("eta"), Mono()), "a bound"),
        [(C(1), Q(theta("eta"), Mono.of(width=1)), "a bound")]),
    "tensor_engine.step_damping:_damping": (
        Plant(lambda: _damping(("onset_of", _late)), _damping, raises=RuntimeError),
        Plant(lambda: _damping(("evaluate_with_shares", _unsettling)), _damping, raises=DerivationError)),
    "tensor_engine.overdrive:_use_index": guards(
        lambda index: _use_index(index(_use_call()[0]), *_use_call()[1:]), (lambda index: index,),
        [(lambda index: {},)], DerivationError),
}


# ---- the frontend builder ---------------------------------------------------------------------------------------
class _Net(nn.Module):
    """``body(self, x)`` over the modules, parameters and buffers ``parts(width)`` names."""

    def __init__(self, width, body, parts):
        super().__init__()
        self.width, self.body = width, body
        for name, part in parts(width).items():
            if isinstance(part, torch.Tensor) and not isinstance(part, nn.Parameter):
                self.register_buffer(name, part)
            else:
                setattr(self, name, part)

    def forward(self, x):
        return self.body(self, x)


class _Pair(_Net):
    """``body(self, x, y)``."""

    def forward(self, x, y):
        return self.body(self, x, y)


INPUTS = {"BTF": lambda w: torch.randn(2, 5, w), "BFT": lambda w: torch.randn(2, w, 6),
          "BF": lambda w: torch.randn(2, w), "BFHW": lambda w: torch.randn(2, w, 6, 6),
          "BT": lambda w: torch.randint(0, 2, (2, 5)), "B": lambda w: torch.randn(2),
          "TBF": lambda w: torch.randn(5, 2, w)}


def _traced(body, parts=lambda w: {}, layout="BTF", **options):
    """``body`` traced at widths 8 and 16 on inputs x (and y) of ``layout`` ("x layout[,y layout]", `INPUTS`), without
    the graph check."""
    layouts = dict(zip("xy", layout.split(",")))
    module = _Pair if len(layouts) == 2 else _Net
    return trace(lambda width: module(width, body, parts),
                 lambda m: tuple(INPUTS[each](m.width) for each in layouts.values()), (8, 16), layouts, check=False,
                 **options)


def _net(body, parts=lambda w: {}, layout="BTF", **options):
    return functools.partial(_traced, body, parts, layout, **options)


def _heads(m, y):
    return y.view(2, 5, 2, m.width // 2).transpose(1, 2)


def _attend(mask=None, keys=5, **options):
    """Two-head attention of projections of the input, its keys cut to the first ``keys``, under ``mask``."""
    def body(m, x):
        q, k, v = (_heads(m, f(x)) for f in (m.q, m.k, m.v))
        out = F.scaled_dot_product_attention(q, k[:, :, :keys], v[:, :, :keys],
                                             attn_mask=mask(m, x) if mask else None, **options)
        return out.transpose(1, 2).reshape(2, 5, m.width)
    return body


def _projections(w, **parts):
    return {"q": nn.Linear(w, w), "k": nn.Linear(w, w), "v": nn.Linear(w, w), **parts}


def _causal_over_no_keys():
    """Causal attention of the input's queries over a second input without positions."""
    def body(m, x, y):
        k, v = (f(y).view(2, 0, 2, m.width // 2).transpose(1, 2) for f in (m.k, m.v))
        out = F.scaled_dot_product_attention(_heads(m, m.q(x)), k, v, is_causal=True)
        return out.transpose(1, 2).reshape(2, 5, m.width)
    return trace(lambda width: _Pair(width, body, _projections),
                 lambda m: (torch.randn(2, 5, m.width), torch.randn(2, 0, m.width)), (8, 16), {"x": "BTF", "y": "BTF"},
                 check=False)


CAUSAL = torch.ones(5, 5, dtype=torch.bool).tril()


def _window(size: int) -> torch.Tensor:
    """A sliding window of ``size`` keys over 5 positions."""
    return CAUSAL & (torch.arange(5)[:, None] - torch.arange(5)[None, :] < size)


def _masked(mask):
    """Attention under the fixed ``mask(width)``."""
    return _net(_attend(lambda m, x: m.mask), lambda w: _projections(w, mask=mask(w)))


_ADDITIVE = _masked(lambda w: torch.zeros(5, 5).masked_fill(~CAUSAL, -math.inf))     # causal as 0 / -inf


class _Windowed(nn.Module):
    """Attention under a sliding window of ``window`` keys over ``length`` positions."""
    def __init__(self, width, length, window=64):
        super().__init__()
        self.length, self.q, self.k, self.v = length, *(nn.Linear(width, width) for _ in range(3))
        i = torch.arange(length)
        self.register_buffer("mask", (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < window))

    def forward(self, x):
        return F.scaled_dot_product_attention(self.q(x), self.k(x), self.v(x), attn_mask=self.mask)


@functools.cache
def _windowed(window=64):
    """`_Windowed` traced along a length (4, 8, 16); at 64 the window covers every build: its mask reads as causal."""
    return trace(functools.partial(_Windowed, window=window), lambda m: (torch.randn(2, m.length, m.q.in_features),),
                 None, {"x": "BTF"}, axes={"width": (8, 16), "length": (4, 8)})


def _past_window():
    """`_windowed` set up at a length past its window, where its mask is no longer causal (the refusal as the folds
    raised it: `Traced.check_forward` restates it)."""
    try:
        return _windowed().check_forward(_Windowed(16, 128), {"width": 16, "length": 128})
    except FrontendError as refusal:
        raise refusal.__context__ from None


def _mha(call=lambda m, x: m.mha(x, x, x, need_weights=False)[0], layout="BTF", **options):
    return _net(call, lambda w: {"mha": nn.MultiheadAttention(w, 2, batch_first=True, **options),
                                "mask": ~_window(2), "pad": torch.zeros(2, 5, dtype=torch.bool)}, layout)


def _bn(w, training=False, eps=1e-5, variance=1.0):
    norm = nn.BatchNorm1d(w, eps=eps).train(training)
    norm.running_var.fill_(variance)
    return norm


def _bucket(m, x, rows="rel", clamp=3):
    """T5's relative-position table read at the buckets of |key - query|, as scores' (1, head, query, key) bias."""
    pos = torch.arange(5)
    return getattr(m, rows)((pos[None, :] - pos[:, None]).abs().clamp(max=clamp)).permute(2, 0, 1).unsqueeze(0)


def _scored(bias, buckets=lambda w: 4, **embedding):
    """Eager attention scores plus ``bias(m, x)``."""
    def body(m, x):
        q, k, v = (_heads(m, f(x)) for f in (m.q, m.k, m.v))
        return (F.softmax(q @ k.transpose(-1, -2) + bias(m, x), dim=-1) @ v).transpose(1, 2).reshape(2, 5, m.width)
    return _net(body, lambda w: _projections(w, rel=nn.Embedding(buckets(w), 2, **embedding),
                                            other=nn.Embedding(4, 2), p=nn.Parameter(torch.zeros(1, 2, 5, 5))))


def _table(table, op=lambda x, t: x * t):
    return _net(lambda m, x: op(x, m.table), lambda w: {"table": table(w)})


def _param(shape, op=lambda x, p: x + p):
    return _net(lambda m, x: op(x, m.p), lambda w: {"p": nn.Parameter(torch.randn(*shape(w)))})


def _ids(body, **parts):
    return _net(body, lambda w: {"emb": nn.Embedding(10, w), "w": nn.Parameter(torch.randn(10, w)), **parts}, "BT")


VIEWED = functools.partial(trace, lambda width: ViewedTable(width, "transpose"), lambda m: (VIEWED_TOKENS,), (4, 8),
                           {"tokens": "BT"})
ATTENTION = _net(_attend(), _projections)
CAUSAL_ATTENTION = _net(_attend(is_causal=True), _projections)
GROUP_NORM = _net(lambda m, x: m.norm(x), lambda w: {"norm": nn.GroupNorm(2, w)}, "BFT")
TIED = _ids(lambda m, x: F.linear(m.emb(x), m.emb.weight))
PADDED = _net(lambda m, x: F.pad(x, (1, 1)), layout="BFT")
ROLLED = _net(lambda m, x: torch.roll(x, 1, 1))
LINEAR = _net(lambda m, x: m.fc(x), lambda w: {"fc": nn.Linear(w, w)})
CUMSUM = _net(lambda m, x: torch.cumsum(x, 1))
SHIFTED = _ids(lambda m, x: m.emb(F.pad(x, (1, 0))[:, :-1]))


def _corrupt(method: str, change, case):
    """``case`` traced with `_Builder.method` handed ``change(builder, *args)``'s arguments: values no traced model
    reaches it with (the guard is a defensive invariant)."""
    real = getattr(_Builder, method)

    def corrupted(self, *args, **kwargs):
        return real(self, *change(self, *args), **kwargs)
    with mock.patch.object(_Builder, method, corrupted):
        return case()


def _viewed(**fields):
    """A parameter view replaced by one with ``fields`` changed."""
    return lambda builder, name, view: (name, replace(view, **fields))


def _ruleless(builder, n):
    """The leaf module swapped for one without a module rule."""
    builder.modules[0][n.target] = nn.Bilinear(2, 2, 2)
    return (n,)


def _strided(builder, n):
    """Each build's same-padded convolution given stride 2 (torch refuses to build or run one)."""
    for modules in builder.modules:
        modules[n.target] = copy.deepcopy(modules[n.target])
        modules[n.target].stride = (2,)
    return (n,)


def _masks(*tables):
    """The attention mask's per-build tables replaced by ``tables``."""
    return lambda builder, n, value, *args: (n, tables, *args)


def _unpaired(builder, n, mod):
    mod = copy.deepcopy(mod)
    mod.bias_v = None
    return n, mod


def _key_features(builder, n, mod):
    """The key's features read as another dim than the query's."""
    key = n.args[1].name
    value = builder.values[key]
    builder.values[key] = replace(value, axes=value.axes[:-1] + [Axis("feat", builder.dim(3, 3, 3))])
    return n, mod


def _reoriented(builder, *args):
    """A tied weight's stored orientation replaced by one of no matrix."""
    builder.param_orientation = dict.fromkeys(builder.param_orientation, (1, 0, 2))
    return args


def _resized(builder, n, x, source, *rest):
    """The broadcast source's next build recorded with 3 features."""
    builder.records[1][source.name] = torch.zeros(2, 5, 3)
    return n, x, source, *rest


def _unbatched(builder, n, x, *args):
    return (n, replace(x, axes=[Axis("pos")] + x.axes[1:]), *args)


def _padded(pads):
    return lambda builder, n, x, given, *args: (n, x, [pads] * len(given), *args)


def _rankless(builder, n, *args):
    """The second operand's first-build tensor recorded one axis short."""
    node = n.args[1]
    builder.records[0][node.name] = builder.records[0][node.name][0]
    return (n, *args)


def _flattened(builder, n, x, source, *rest):
    """The broadcast source's first-build tensor recorded one axis short."""
    builder.records[0][source.name] = builder.records[0][source.name][0]
    return n, x, source, *rest


def _headless(builder, n, p, p_node, like):
    """The tensor a parameter is used with replaced by one with no axes."""
    return n, p, p_node, replace(like, axes=[])


def _unviewed(builder, n, ids, ids_node, weight):
    """The lookup's table view replaced by one returning a rank-three table."""
    return n, ids, ids_node, replace(weight, parameter_map=replace(weight.parameter_map,
                                                                   apply=lambda value: value[None]))


def _by_width(narrow, wide):
    return lambda w: narrow if w == 8 else wide


def _pairs_table(rows):
    """A lookup of two positions' ids mod 2 in a table of ``rows(width)`` rows."""
    return _net(lambda m, x: m.emb(x) + m.grown((x + F.pad(x, (1, 0))[:, :-1]) % 2),
                lambda w: {"emb": nn.Embedding(10, w), "grown": nn.Embedding(rows(w), w)}, "BT")


def _cross_window():
    """Windowed attention of the first input's queries over a second input twice as long."""
    class Cross(nn.Module):
        def __init__(self, width, length):
            super().__init__()
            self.q, self.k, self.v = (nn.Linear(width, width) for _ in range(3))
            i, j = torch.arange(length), torch.arange(2 * length)
            self.register_buffer("mask", (j[None] <= i[:, None]) & (i[:, None] - j[None] < 3))

        def forward(self, x, y):
            return F.scaled_dot_product_attention(self.q(x), self.k(y), self.v(y), attn_mask=self.mask)
    return trace(Cross, lambda m: (torch.randn(2, len(m.mask), m.q.in_features),
                                   torch.randn(2, m.mask.shape[1], m.q.in_features)), None, {"x": "BTF", "y": "BTF"},
                 axes={"width": (8, 16), "length": (4, 8)}, check=False)


BATCH_NORM = _net(lambda m, x: m.norm(x), lambda w: {"norm": _bn(w)}, "BF")
SCORES = _net(lambda m, x: (_heads(m, m.q(x)) @ _heads(m, m.k(x)).transpose(-1, -2)).softmax(-1), _projections)
# `_Builder.call_function`'s clean cases: each reaches its arm's guards in the model's last call
LAYER_NORM = _table(lambda w: torch.full((w,), 2.0), lambda x, t: F.layer_norm(x, (x.shape[-1],), t))
LOOKUP = _ids(lambda m, x: F.embedding(x, m.wt.t()), wt=nn.Parameter(torch.randn(4, 10)))
FUNCTIONAL_LINEAR = _net(lambda m, x: F.linear(x, m.fc.weight, m.fc.bias), lambda w: {"fc": nn.Linear(w, w)})
FIXED_INTEGER = _ids(lambda m, x: m.emb(x % 5 + torch.ones(1, 1, dtype=torch.long)))
VIEWED_LINEAR = _param(lambda w: (w, w), lambda x, p: F.linear(x, p.t()))
NEW_COPY = _ids(lambda m, x: m.emb(x.unsqueeze(2).expand(-1, -1, x.shape[1])))
KEPT_COPY = _ids(lambda m, x: m.emb(x.unsqueeze(2).expand(-1, -1, 1)))
NORMALIZE = _net(lambda m, x: F.normalize(x, p=2.0, dim=-1, eps=1e-12))


FRONTEND = {
    "call_module": (LINEAR, [
        _net(lambda m, x: x + m.fc(m.emb(m.idx)), lambda w: {"fc": nn.Linear(w, w), "emb": nn.Embedding(10, w),
                                                          "idx": torch.arange(5)}),
        (_net(lambda m, x: m.act(x), lambda w: {"act": nn.ReLU()}, "B"),
         _net(lambda m, x: m.fc(x.unsqueeze(1)), lambda w: {"fc": nn.Linear(1, w)}, "B")),
        functools.partial(_corrupt, "call_module", _ruleless, LINEAR)]),
    "embedding_module": (_ids(lambda m, x: m.emb(x)), [
        _net(lambda m, x: m.e(x), lambda w: {"e": nn.Embedding(10, w, padding_idx=_by_width(0, 1)(w))}, "BT"),
        _net(lambda m, x: m.e(x), lambda w: {"e": nn.Embedding(10, w, sparse=True, scale_grad_by_freq=True)}, "BT")]),
    "linear_module": (LINEAR, [
        _net(lambda m, x: x + m.fc(m.eye).sum(0), lambda w: {"fc": nn.Linear(4, w), "eye": torch.eye(4)}),
        _net(lambda m, x: m.fc(x.transpose(1, 2)), lambda w: {"fc": nn.Linear(5, w)}),
        _net(lambda m, x: m.fc(x.view(2, 5, 2, m.width // 2)), lambda w: {"fc": nn.Linear(w // 2, w)})]),
    "unfold_module": (_net(lambda m, x: m.unfold(x), lambda w: {"unfold": nn.Unfold(2)}, "BFHW"), [
        _net(lambda m, x: m.unfold(x), lambda w: {"unfold": nn.Unfold(_by_width(2, 3)(w))}, "BFHW")]),
    "convolution_module": (_net(lambda m, x: m.conv(x), lambda w: {"conv": nn.Conv1d(w, w, 3)}, "BFT"), [
        _net(lambda m, x: m.conv(x), lambda w: {"conv": nn.Conv1d(5, w, 1)}),
        _net(lambda m, x: m.conv(x), lambda w: {"conv": nn.Conv1d(2, 3, 1)}, "BF"),
        _net(lambda m, x: m.conv(x), lambda w: {"conv": nn.Conv1d(w, w, 1, groups=_by_width(1, 2)(w))}, "BFT"),
        _net(lambda m, x: m.conv(x), lambda w: {"conv": nn.Conv1d(w, w, _by_width(1, 3)(w))}, "BFT"),
        (functools.partial(_corrupt, "call_module", _strided, _net(
            lambda m, x: m.conv(x), lambda w: {"conv": nn.Conv1d(w, w, 3, padding="same")}, "BFT")),
         _net(lambda m, x: m.conv(x), lambda w: {"conv": nn.Conv1d(w, w, 3, padding="same")}, "BFT"))]),
    "feature_norm_module": (_net(lambda m, x: m.norm(x), lambda w: {"norm": nn.LayerNorm(w)}), [
        (_net(lambda m, x: m.norm(x), lambda w: {"norm": _bn(w, training=w == 8)}, "BF"), BATCH_NORM),
        (_net(lambda m, x: m.norm(x), lambda w: {"norm": nn.BatchNorm1d(5)}), BATCH_NORM),
        _net(lambda m, x: m.norm(x), lambda w: {"norm": nn.LayerNorm(_by_width(w, (5, w))(w))}),
        _net(lambda m, x: m.norm(x), lambda w: {"norm": nn.LayerNorm((5, w))}),
        (_net(lambda m, x: m.norm(x), lambda w: {"norm": _bn(w, eps=1e-5 * w)}, "BF"), BATCH_NORM),
        (_net(lambda m, x: m.norm(x), lambda w: {"norm": _bn(w, variance=float(w) ** 8)}, "BF"), BATCH_NORM)]),
    "softmax": (_net(lambda m, x: x.softmax(-1)), [
        _net(lambda m, x: F.softmax(x)),
        _net(lambda m, x: x.reshape(10, m.width).softmax(0)),
        _net(lambda m, x: (_heads(m, m.q(x)) @ _heads(m, m.k(x)).transpose(-1, -2) + m.table).softmax(-1),
            lambda w: _projections(w, table=torch.arange(25.0).view(5, 5) / 25)),
        (_net(lambda m, x: x.softmax(0)), SCORES),
        (_net(lambda m, x: x.softmax(1)), SCORES),
        _net(lambda m, x: x.masked_fill(m.mask, -math.inf).softmax(-1),
             lambda w: {"mask": torch.ones(5, w, dtype=torch.bool)})]),
    "group_norm": (GROUP_NORM, [
        _net(lambda m, x: m.norm(x), lambda w: {"norm": nn.GroupNorm(_by_width(2, 4)(w), w)}, "BFT"),
        _net(lambda m, x: m.norm(x), lambda w: {"norm": nn.GroupNorm(1, 5)}),
        _net(lambda m, x: F.group_norm(x, 2, m.gain), lambda w: {"gain": torch.ones(w)}, "BFT")]),
    "attention": (ATTENTION, [
        (_net(_attend(lambda m, x: m.mask, keys=3), lambda w: _projections(w, mask=_window(3)[:, :3])),
         _cross_window)]),
    "attention_mask": (_masked(lambda w: CAUSAL), [
        _net(_attend(lambda m, x: m.mask), lambda w: _projections(w, mask=nn.Parameter(torch.zeros(5, 5)))),
        *((_masked(table), _ADDITIVE) for table in (       # a float mask, against one of 0 and -inf only
            lambda w: torch.full((5, 5), 0.5),
            lambda w: torch.zeros(5, 5).index_put_((torch.tensor(0), torch.tensor(1)), torch.tensor(math.inf)))),
        _masked(lambda w: torch.stack([CAUSAL, torch.ones(5, 5, dtype=torch.bool)])[None]),
        _masked(lambda w: torch.ones(5, 5, dtype=torch.bool).index_fill_(0, torch.tensor(0), False)),
        (_masked(lambda w: CAUSAL.index_put((torch.tensor(3), torch.tensor(1)), torch.tensor(False))),
         functools.partial(_windowed.__wrapped__, 3)),
        _masked(_by_width(CAUSAL, torch.ones(5, 5, dtype=torch.bool))),
        _past_window,
        *(functools.partial(_corrupt, "attention_mask", _masks(table), _masked(lambda w: CAUSAL)) for table in (
            torch.ones(5, dtype=torch.bool), torch.ones(3, 3, dtype=torch.bool))),
        (functools.partial(_corrupt, "attention_mask", _masks(torch.ones(5, 5, dtype=torch.long)),
                           _masked(lambda w: CAUSAL)),
         _ADDITIVE)]),
    "reject_runtime_masks": (ATTENTION, [
        _net(_attend(lambda m, x: x[:, None, :, :1] > 0), _projections)]),
    "require_supported_causal_rows": (CAUSAL_ATTENTION, [_causal_over_no_keys]),
    "multihead_attention": (_mha(), [
        _mha(lambda m, x: m.mha(x, key=x, value=x, need_weights=False)[0]),
        _mha(lambda m, x: m.mha(x, x, x)[0]),
        _mha(lambda m, x: m.mha(x, x, x, key_padding_mask=m.pad, need_weights=False)[0]),
        _mha(lambda m, x: m.mha(x, x, x, attn_mask=m.mask, need_weights=False)[0], add_bias_kv=True),
        _mha(layout="TBF"),
        (_mha(lambda m, x: m.mha(x, x, x, attn_mask=m.mask, is_causal=True, need_weights=False)[0]),
         _mha(lambda m, x: m.mha(x, x, x, attn_mask=~CAUSAL, is_causal=True, need_weights=False)[0])),
        functools.partial(_corrupt, "multihead_attention", _unpaired, _mha(add_bias_kv=True)),
        functools.partial(_corrupt, "multihead_attention", _key_features, _mha(
            lambda m, x: m.mha(x, x * 1.0, x * 1.0, need_weights=False)[0]))]),
    "param_linear": (TIED, [(_net(lambda m, x: m.fc(x), lambda w: {"fc": nn.Linear(w, w)}, free={"fc": ("width",)}),
                             LINEAR),
                            functools.partial(_corrupt, "param_linear", _reoriented, TIED)]),
    "limit_lookup_rows": (_net(lambda m, x: m.e(x), lambda w: {"e": nn.Embedding(10, w, max_norm=1.0)}, "BT"), [
        _ids(lambda m, x: F.embedding(x, m.w, max_norm=1.0) + F.embedding(x, m.w, max_norm=2.0)),
        _ids(lambda m, x: F.embedding(x, m.w, max_norm=1.0) + F.embedding(x, m.w))]),
    "call_function": (LAYER_NORM, [
        (_net(lambda m, x: x.to(torch.long).to(torch.float32)),
         _net(lambda m, x: x.to(torch.float64).to(torch.float32))),
        (_net(lambda m, x: F.unfold(x, _by_width(2, 3)(m.width)), layout="BFHW"),
         _net(lambda m, x: F.unfold(x, 2), layout="BFHW")),
        _net(lambda m, x: F.layer_norm(x, _by_width((8,), (5, m.width))(m.width))),
        _net(lambda m, x: F.layer_norm(x, (5, m.width))),
        _net(lambda m, x: F.layer_norm(x, (m.width,), x[0, 0])),
        _net(lambda m, x: F.layer_norm(x, (m.width,), eps=1e-5 * m.width)),
        _table(lambda w: torch.randn(w), lambda x, t: F.layer_norm(x, (x.shape[-1],), t)),
        _table(lambda w: torch.full((w,), float(w)), lambda x, t: F.layer_norm(x, (x.shape[-1],), t)),
        (_table(lambda w: torch.zeros(w), lambda x, t: F.layer_norm(x, (x.shape[-1],), None, t)),
         _param(lambda w: (w,), lambda x, p: F.layer_norm(x, (x.shape[-1],), None, p))),
        (_net(lambda m, x, y: F.embedding(x, y), layout="BT,BF"),
         LOOKUP),
        (_ids(lambda m, x: F.embedding(x, m.w, padding_idx=_by_width(0, 1)(m.width))),
         LOOKUP),
        (_ids(lambda m, x: F.embedding(x, m.w, scale_grad_by_freq=True, sparse=True)),
         LOOKUP),
        (_ids(lambda m, x: F.embedding(x, m.wt.t(), max_norm=1.0), wt=nn.Parameter(torch.randn(4, 10))),
         LOOKUP),
        (_table(lambda w: torch.randn(w, w), lambda x, t: F.linear(x, t)),
         FUNCTIONAL_LINEAR),
        (_net(lambda m, x: F.linear(x.transpose(1, 2), m.p), lambda w: {"p": nn.Parameter(torch.randn(4, 5))}),
         FUNCTIONAL_LINEAR),
        (_net(lambda m, x: F.linear(x.t(), m.p), lambda w: {"p": nn.Parameter(torch.randn(4, 2))}, "BF"),
         FUNCTIONAL_LINEAR),
        (_net(lambda m, x: torch.index_select(x, _by_width(1, 2)(m.width), m.idx), lambda w: {"idx": torch.arange(2)}),
         _net(lambda m, x: torch.index_select(x, 1, m.idx), lambda w: {"idx": torch.arange(2)})),
        (_net(lambda m, x, y: y.unsqueeze(1).expand_as(x).sum(1, keepdim=True) + x, layout="BTF,BF"),
         functools.partial(_stopped, "call_function", _net(lambda m, x, y: y.unsqueeze(1).expand_as(x) + x,
                                                           layout="BTF,BF"), "expand_as")),
        (_net(lambda m, x: F.linear(x, m.fc.weight, m.b), lambda w: {"fc": nn.Linear(w, w), "b": torch.zeros(w)}),
         FUNCTIONAL_LINEAR),
        (_net(lambda m, x: F.normalize(x, p=1.0, dim=-1)),
         NORMALIZE),
        (_net(lambda m, x: F.normalize(x, dim=-1, eps=1e-12 * m.width)),
         NORMALIZE),
        (_ids(lambda m, x: m.emb(x.repeat(1, 2))),
         _ids(lambda m, x: m.emb(x.unsqueeze(2).repeat(1, 1, x.shape[1])))),
        (_ids(lambda m, x: m.emb(x.unsqueeze(2).expand(-1, -1, x.shape[0]))),
         NEW_COPY),  # a second batch axis
        (functools.partial(trace, lambda width: _PositionTable(width, "expand", "batch"),
                          lambda m: (torch.randint(0, 16, (1, 4)),), (8, 16), {"tokens": "BT"}, use_export=True),
         KEPT_COPY),
        (functools.partial(trace, lambda width: _PositionTable(width, "expand", "mixed", reduce=True),
                          lambda m: (torch.randint(0, 16, (1, 4)),), (8, 16), {"tokens": "BT"}, use_export=True),
         NEW_COPY),
        (functools.partial(_trace_positions, "expand", "literal", False, reduce=True),
         KEPT_COPY),
        (_net(lambda m, x: torch.einsum("btf,of->btfo", m.fc(x), m.other),
            lambda w: {"fc": nn.Linear(w, w), "other": nn.Parameter(torch.randn(4, w))}),
         _net(lambda m, x: torch.expm1(x)))]),
    "spatial_pad": (PADDED, [
        _net(lambda m, x: F.pad(x, (1, 1), value=_by_width(0.0, 1.0)(m.width)), layout="BFT"),
        _net(lambda m, x: F.pad(x, (1, 1), mode="reflect"), layout="BFT"),
        (_net(lambda m, x: F.pad(x, x.shape[1:2] * 2), layout="BFT"),
         _net(lambda m, x: F.pad(x, x.mean(1, keepdim=True).shape[1:2] * 2), layout="BFT")),
        _net(lambda m, x: F.pad(x, _by_width((1, 1), (2, 2))(m.width)), layout="BFT"),
        (_ids(lambda m, x: m.emb(F.pad(x, (x.shape[1] // 2, 0))[:, :x.shape[1]])), SHIFTED)]),
    "feature_pad": (_net(lambda m, x: F.pad(x, (0, m.width))), [
        _net(lambda m, x: F.pad(x, (0, m.width), value=1.0)),
        _net(lambda m, x: F.pad(x, (0, m.width, 1, 1))),
        _net(lambda m, x: F.pad(x, (0, 4))),
        _net(lambda m, x: F.pad(x, (0, -(m.width // 2))))]),
    "pad_positions": (PADDED, [
        _net(lambda m, x: F.pad(x, (x.shape[-1], 0), value=1.0), layout="BFT"),
        _net(lambda m, x: F.pad(x, (0, 0, 0, 0, 1, 0)), layout="BFT"),
        _net(lambda m, x: F.pad(x, (-6, 0)), layout="BFT"),
        _net(lambda m, x: F.pad(x, (-6, 3)), layout="BFT"),
        _net(lambda m, x: F.pad(x.unsqueeze(-1), (x.shape[-1], 0)), layout="BFT"),
        *(functools.partial(_corrupt, "pad_positions", _padded(pads), PADDED) for pads in ((1,), (1.0, 1.0)))]),
    "spatial_interpolate": (_net(lambda m, x: F.interpolate(x, scale_factor=2), layout="BFT"), [
        _net(lambda m, x: F.interpolate(x, scale_factor=_by_width(2, 3)(m.width)), layout="BFT"),
        _net(lambda m, x: F.interpolate(x, size=12), layout="BFT"),
        _net(lambda m, x: F.interpolate(x, scale_factor=2, mode="linear"), layout="BFT"),
        _net(lambda m, x: F.interpolate(x, scale_factor=2)),
        _net(lambda m, x: F.interpolate(x, scale_factor=1.5), layout="BFT")]),
    "roll": (ROLLED, [
        _net(lambda m, x: torch.roll(x, _by_width(1, 2)(m.width), 1)),
        _net(lambda m, x: torch.roll(x, 1)),
        _net(lambda m, x: torch.roll(x, m.shift, 1), lambda w: {"shift": torch.tensor(1)}),
        functools.partial(_corrupt, "roll", lambda builder, n, x: (n, replace(x, kind="const")), ROLLED)]),
    "rolled_entries": (ROLLED, [
        _net(lambda m, x: x + torch.roll(m.emb(torch.arange(x.shape[1])), 1, 0),
             lambda w: {"emb": nn.Embedding(5, w)})]),
    "rolled_lookup": (_ids(lambda m, x: m.emb(torch.roll(x, 1, 1))), [
        _ids(lambda m, x: m.emb(torch.roll(x, 1, 1) + 1))]),
    "along": (ROLLED, [_net(lambda m, x: torch.roll(x, 1, 0))]),
    "scan": (CUMSUM, [
        _net(lambda m, x: torch.cumsum(x, _by_width(1, 2)(m.width))),
        _net(lambda m, x: torch.cumsum(x, 1, dtype=torch.float64).float()),
        _ids(lambda m, x: m.emb(torch.cumsum(x, 1))),
        _net(lambda m, x: torch.cumprod(x, 2))]),
    "refuse_ids_as_data": (_net(lambda m, x: x + x), [
        _net(lambda m, x: x + torch.arange(x.shape[1])[None, :, None])]),
    "positional_operands": (_net(lambda m, x: torch.add(x, x)), [_net(lambda m, x: torch.add(x, other=x))]),
    "combination": (_net(lambda m, x: torch.add(x, x, alpha=2.0)), [
        _net(lambda m, x: torch.add(x, x, alpha=_by_width(1.0, 2.0)(m.width))),
        _net(lambda m, x: x + m.emb(torch.rsub(torch.arange(x.shape[1]), 8, alpha=2))[None],
             lambda w: {"emb": nn.Embedding(10, w)})]),
    "window_ids": (_ids(lambda m, x: m.emb((x * 7 + F.pad(x, (1, 0))[:, :-1] * 3) % 10)), [
        _ids(lambda m, x: m.emb((x + torch.arange(x.shape[1])) % 10)),
        _ids(lambda m, x: m.emb((x + torch.ones(3, 1, 1, dtype=torch.long)) % 10)),
        (_ids(lambda m, x: m.emb(x + torch.arange(8)[x])), FIXED_INTEGER),
        (_ids(lambda m, x: m.emb((x + torch.arange(5)[None]) % 10)), FIXED_INTEGER)]),
    "shift_ids": (SHIFTED, [_ids(lambda m, x: m.emb(F.pad(x, (1, 0), value=1.5)[:, :-1])),
                            _ids(lambda m, x: m.emb(F.pad(x, (0, 0, 1, 0))[:-1]))]),
    "slice_ids": (SHIFTED, [
        _ids(lambda m, x: m.emb(F.pad(x, (1, 0))[:, :_by_width(-1, -2)(m.width)])),
        _ids(lambda m, x: m.emb(F.pad(x, (1, 0))[:1, :-1])),
        _ids(lambda m, x: m.emb(F.pad(x, (1, 0))[:, -5:]))]),
    "window_lookup": (SHIFTED, [_ids(lambda m, x: m.emb(F.pad(x, (1, 0))))]),
    "reach_rows": (_ids(lambda m, x: m.emb(x) + m.emb(x % 4)), [
        _ids(lambda m, x: m.emb(x) + m.emb(x * 0)), _ids(lambda m, x: m.emb(x) + m.emb(x + 3)),
        (_pairs_table(lambda w: w), _pairs_table(lambda w: 2))]),
    "reached": (_ids(lambda m, x: m.emb(x) + m.emb(x % 4)), [_ids(lambda m, x: m.emb(x) + m.emb((x % 4).view(2, 5)))]),
    "addition": (_net(lambda m, x: x + x), [
        _net(lambda m, x: x.mean(-1, keepdim=True) + x.mean(-1).unsqueeze(1))]),
    "materialize_virtual_broadcast": (_net(lambda m, x: x + x), [
        _net(lambda m, x: x + x.unsqueeze(1)),
        functools.partial(_corrupt, "materialize_virtual_broadcast", _rankless, _net(
            lambda m, x: x + x.mean(-1, keepdim=True)))]),
    "param_variation": (_param(lambda w: (w,)), [
        _param(lambda w: (1, 2, 5, w)),
        _param(lambda w: (2 * w,), lambda x, p: x + p.as_strided((5, x.shape[-1]), (1, 1))),
        functools.partial(_corrupt, "param_variation", _headless, _param(lambda w: (w,)))]),
    "param_tensor": (_param(lambda w: (5, w)), [_param(lambda w: (5, 1))]),
    "add_param": (_param(lambda w: (w,)), [_param(lambda w: (1,))]),
    "gathered_lookup": (_scored(_bucket), [_scored(_bucket, padding_idx=0)]),
    "gathered_view": (_scored(_bucket), [
        _scored(lambda m, x: _bucket(m, x) * _bucket(m, x, "other"))]),
    "gathered_entries": (_scored(_bucket), [
        _scored(lambda m, x: _bucket(m, x).long()), _scored(lambda m, x: _bucket(m, x) * 2)]),
    "score_bias": (_scored(_bucket), [
        _net(lambda m, x: x + m.emb(m.idx), lambda w: {"emb": nn.Embedding(10, w), "idx": torch.arange(5)}),
        _scored(lambda m, x: m.rel((torch.arange(5)[None, :] - torch.arange(5)[:, None]).abs().clamp(max=3).expand(
            2, 5, 5) % torch.arange(1, 3)[:, None, None]).permute(0, 3, 1, 2)),
        _scored(_bucket, buckets=lambda w: w // 2),
        _scored(lambda m, x: _bucket(m, x, clamp=_by_width(1, 2)(m.width))),
        functools.partial(_corrupt, "score_bias", lambda builder, n, gathered, axes, shapes: (
            n, gathered, axes, [(2, 2, 5, 3)] * len(shapes)), _scored(_bucket))]),
    "add_score_bias": (_scored(_bucket), [
        _scored(lambda m, x: m.p + _bucket(m, x)),
        _scored(lambda m, x: torch.where(CAUSAL, _bucket(m, x), -math.inf) + 0.0)]),
    "add_constant": (_net(lambda m, x: x + 1.0), [_net(lambda m, x: x + _by_width(1.0, 2.0)(m.width))]),
    "fixed_table_values": (_table(lambda w: torch.full((5, 1), 2.0)), [
        _table(lambda w: torch.randn(w)), _table(lambda w: torch.full((5, 1), float(w)))]),
    "executor_table": (_table(lambda w: torch.ones(5, 1), lambda x, t: x + t), [
        functools.partial(_corrupt, "executor_table", lambda builder, n, x, *args: (
            n, replace(x, axes=x.axes[:1]), *args), _table(lambda w: torch.ones(5, 1), lambda x, t: x + t))]),
    "broadcast": (_net(lambda m, x: x * x.mean(-1, keepdim=True)), [
        _param(lambda w: (5, w), lambda x, p: x.mean(1, keepdim=True) * p),
        (_net(lambda m, x: x[:, 0] + x[:, 1:2].mean(-1)),
         _net(lambda m, x: x[:, 0] + x[:, 1].mean(-1).unsqueeze(-1))),
        functools.partial(_corrupt, "broadcast", _flattened, _net(lambda m, x: x * x.mean(-1, keepdim=True))),
        functools.partial(_corrupt, "broadcast", _resized, _net(lambda m, x: x * x.mean(-1, keepdim=True)))]),
    "parameter_bias": (_net(lambda m, x: F.linear(x, m.fc.weight, m.fc.bias), lambda w: {"fc": nn.Linear(w, w)}), [
        _net(lambda m, x: F.linear(x, m.fc.weight, m.b.view(-1)),
             lambda w: {"fc": nn.Linear(w, w), "b": nn.Parameter(torch.zeros(1, w))})]),
    "parameter_orientation": (VIEWED, [
        (_ids(lambda m, x: F.embedding(x, m.cube.reshape(10, -1)), cube=nn.Parameter(torch.randn(10, 2, 4))),
         # an unviewed rank-three parameter: no traced model multiplies by one
         lambda: _Builder.parameter_orientation(SimpleNamespace(params=[{"cube": torch.zeros(10, 2, 4)}]), "cube",
                                                None)),
        *((functools.partial(_corrupt, "parameter_orientation", _viewed(**view), VIEWED_LINEAR), VIEWED_LINEAR)
          for view in ({"apply": lambda value: value[None]}, {"axes": (0, None)}, {"axes": (0, 0)}))]),
    "parameter_embedding": (VIEWED, [functools.partial(_corrupt, "parameter_embedding", _unviewed, VIEWED)]),
    "physical_token_order": (ATTENTION, [functools.partial(_corrupt, "physical_token_order", _unbatched, ATTENTION)]),
    "feature_softmax": (_net(lambda m, x: x.softmax(-1)), [
        _net(lambda m, x: x.view(2, 5, 2, m.width // 2).softmax(2)),
        _net(lambda m, x: m.fc(x).softmax(-1), lambda w: {"fc": nn.Linear(w, w)})]),
    "count": (GROUP_NORM, [_net(lambda m, x: x + F.normalize(m.emb(torch.arange(m.width)[None].expand(
        x.shape[0], -1)), dim=1).mean(1, keepdim=True), lambda w: {"emb": nn.Embedding(64, w)})]),
}

PLANTS["tensor_engine.frontend:_Builder.position_axis_of"] = tuple(
    Plant(lambda axes=axes: _Builder.position_axis_of(SimpleNamespace(name="ids"), Value(None, axes, "ids")),
          lambda: _Builder.position_axis_of(SimpleNamespace(name="ids"), Value(None, [Axis("batch"), Axis("pos")],
                                                                              "ids")), raises=FrontendError)
    for axes in ([Axis("batch")], [Axis("pos"), Axis("pos")]))

# a fault given as (fault, clean) has its own clean case, else its method's
PLANTS |= {f"tensor_engine.frontend:_Builder.{method}": tuple(
    Plant(*(case if isinstance(case, tuple) else (case, clean)), raises=FrontendError) for case in faults)
    for method, (clean, faults) in FRONTEND.items()}

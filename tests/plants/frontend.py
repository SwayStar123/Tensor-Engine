"""Planted faults of the frontend's checks: the traced graph against the model and builds it was traced from."""
from __future__ import annotations

import copy
import functools
import threading
import types
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from tensor_engine import ADAM, Mono, derive, frontend, linting, parameterize
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import Axis, _Builder, _data_dependent_branch, checked_key_count, trace
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.torch_optim import refuse_step_hooks
from tensor_engine.torch_model import GraphModel
from tests.plants import Plant, calls
from tests.test_codegen import FrozenHidden, MappedGain, mapped_setup
from tests.test_embedding_max_norm import TOKENS as TABLE_TOKENS, Table, _trace as _table_trace
from tests.test_frontend import SCENARIOS, MaybeUnused, _tabled
from tests.test_forward_check import Tempered, _normed, _set_up, _shadowed
from tests.test_frontend_refusals import (TOKENS, _Channelled, _GradScale, _Stacked, _blocks, _channelled, _counted,
                                          _extents, _gated_by_data, _gated_by_statistics, _harmonic, _python_counter, _tokens)
from tests.test_frontend_postnorm import (DECLARED, Early, GatedBlock, LaterGated, MixedStream, PostNorm, TupleStack,
                                         example as postnorm_example, stack)
from tests.test_generality_audit_frontend import TOKENS as PAIRED_TOKENS, _TiedNorms
from tests.test_lint import _unscaled
from tests.test_physical_layouts import IMAGES, WS, Windows


def _stashed_on(module: nn.Module, value) -> nn.Module:
    module.aux = value
    return module


def _overlapping(view) -> _Channelled:
    model = _Channelled(8, lambda m, h: h)
    model.part = nn.Parameter(view(model.key.weight.data))
    return model


def _hooked_sgd(hooked: bool, patched: bool = False) -> torch.optim.SGD:
    """An SGD under torch's LR scheduler (its step wrapped on the instance), hooked, or with a step patched under the
    scheduler's wrapper."""
    optimizer = torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1)
    if hooked:
        optimizer.register_step_pre_hook(lambda opt, args, kwargs: None)
    if patched:
        optimizer.step = types.MethodType(lambda self, closure=None: None, optimizer)
    torch.optim.lr_scheduler.StepLR(optimizer, 1)
    return optimizer


@functools.cache
def _normed_rules():
    return _normed("train", (0.0, 0.0))


def _guarded(change, before=lambda model: None) -> None:
    """The setup guard's check of a `Tempered` model after ``before``, a first step and ``change``."""
    model = Tempered(16, 2, (0.0, 0.0))
    optimizer = _set_up(*_normed_rules(), model, {"width": 16, "depth": 2}, before)
    change(model)
    return optimizer.param_groups[0]["guard"].check()


def _retempered(model):
    model.temperature = 0.5


class _Unconvertible(MLP):
    """An MLP holding what the float64 graph check cannot convert (``what``), read by no op."""
    def __init__(self, width, what=None):
        super().__init__(width)
        if what == "integer parameter":
            self.count = nn.Parameter(torch.zeros(3, dtype=torch.long), requires_grad=False)
        elif what == "complex buffer":
            self.register_buffer("phase", torch.zeros(3, dtype=torch.complex64))



class _TwoInputs(MLP):
    def forward(self, x, z):
        return super().forward(x)


class _Scaled(nn.Module):
    """A linear map times 1/width, clamped at 1/32 when ``clamped`` (a scalar the third build leaves the pair's law)."""
    def __init__(self, width, clamped):
        super().__init__()
        self.width, self.clamped = width, clamped
        self.fc, self.head = nn.Linear(32, width), nn.Linear(width, 4)

    def forward(self, x):
        return self.head(self.fc(x) * (max(1 / self.width, 1 / 32) if self.clamped else 1 / self.width))


def _scaled(clamped: bool):
    return trace(lambda width: _Scaled(width, clamped), lambda _: (torch.randn(4, 32),), (16, 32), {"x": "BF"})


class _Noisy(nn.Module):
    """Noise added to the input, when ``draws``."""
    def __init__(self, draws):
        super().__init__()
        self.draws = draws

    def forward(self, x):
        return x + torch.randn(2, 3) if self.draws else x


def _replayed(draws: bool):
    """`_module_outputs` of a module that makes its random draw only if ``draws``, on the trace of one that makes it."""
    inputs = (torch.zeros(2, 3),)
    gm = frontend._symbolic_trace(_Noisy(True), inputs)
    return frontend._module_outputs(_Noisy(draws), inputs, gm, frontend._record(gm, inputs))


def _mlp(what=None):
    return trace(lambda width: _Unconvertible(width, what), lambda m: (torch.randn(2, 32),), (16, 32), {"x": "BF"})


def _complex_input():
    """A second input, complex, that the forward does not read."""
    return trace(_TwoInputs, lambda m: (torch.randn(2, 32), torch.zeros(2, dtype=torch.complex64)), (16, 32),
                 {"x": "BF", "z": "B"})


def _doubled_executor():
    """The trace with the engine executor's output doubled (`GraphModel.forward`)."""
    original = GraphModel.forward

    def doubled(self, *args, **kwargs):
        outputs, recorded = original(self, *args, **kwargs)
        return [outputs[0] * 2], recorded

    with mock.patch.object(GraphModel, "forward", doubled):
        return _mlp()


GRAPH_CHECK_FAULTS = (_doubled_executor, lambda: _graph_checked(change=lambda m: setattr(m, "lock", threading.Lock())),
                      lambda: _mlp("integer parameter"),
                      lambda: _mlp("complex buffer"), _complex_input)


@functools.cache
def _unused_rules():
    traced = trace(MaybeUnused, lambda m: (torch.randn(4, 16),), (32, 64), {"x": "BF"}, check=False)
    return traced, parameterize(derive(traced.graph), ADAM)


def _unused_plan(build):
    traced, rules = _unused_rules()
    return traced.init_plan(build(), rules, {"width": 128})


@functools.cache
def _stacked_rules():
    traced = _stacked(1)
    return traced, parameterize(derive(traced.graph), ADAM)


def _stacked_plan(blocks: int):
    traced, rules = _stacked_rules()
    return traced.init_plan(_Stacked(8, blocks), rules, {"width": 8, "depth": 1})


@functools.cache
def _frozen(pretrained: bool):
    traced = trace(FrozenHidden, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, pretrained=pretrained,
                   check=False)
    d = derive(traced.graph)
    return traced, d, parameterize(d, ADAM)


def _multipliers(pretrained: bool):
    """A non-unit multiplier set by hand on the frozen ``b.weight``, a pretrained checkpoint's or kept at a fresh init.
    UnitInit derives a non-unit b.weight multiplier, but its unit factors refuse the pretrained b.bias first
    (unit_factors / predicted_rms)."""
    traced, d, rules = _frozen(pretrained)
    rules = {**rules, "b.weight": replace(rules["b.weight"], multiplier=Mono.of(width=-1))}
    return traced.parameter_multipliers(FrozenHidden(64), rules, traced.ratios({"width": 64}), d, 1)


def _mapped_multipliers():
    """A non-unit multiplier on ``g``, read through exp (a value-changing map)."""
    traced, _, rules = mapped_setup()
    rules = {**rules, "g": replace(rules["g"], multiplier=Mono.of(width=-1))}
    return traced.parameter_multipliers(MappedGain(64), rules, traced.ratios({"width": 64}))


def _balled_multipliers():
    """A multiplier on a max_norm table of fixed width (its ball does not bind, so the derivation accepts it)."""
    traced, _ = _table_trace(dim=8, max_norm=0.5)
    d = derive(traced.graph)
    rules = parameterize(d, ADAM)
    rules["embed.weight"] = replace(rules["embed.weight"], multiplier=Mono.of(width=Fraction(1, 2)))
    return traced.parameter_multipliers(Table(64, dim=8, max_norm=0.5), rules, traced.ratios({"width": 64}), d,
                                        TABLE_TOKENS.shape[1])


def _families(keys: list[str]):
    return trace(_tabled(keys), lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, check=False)


class _SplitRows(Windows):
    """Window rows read through a view splitting them, with the batch, into (rows / 4, 4) when ``split``."""
    def __init__(self, width, split):
        super().__init__(width, "partition")
        self.split = split

    def forward(self, x):
        x = self.patch(x).permute(0, 2, 3, 1)
        b, hh, ww, c = x.shape
        s = x.view(b, hh // WS, WS, ww // WS, WS, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, WS * WS, c)
        t = s.view(s.shape[0] // 4, 4, WS * WS, c) if self.split else s
        return self.head(self.fc(t)).mean()


def _split_rows(split: bool):
    return trace(lambda width: _SplitRows(width, split), IMAGES, (8, 16), {"x": "BCHW"}, check=False)


def _tied(tied):
    return trace(lambda width: _TiedNorms(width, tied), PAIRED_TOKENS, (16, 32), {"x": "BTF"}, check=False)


def _stacked(n: int, stacks=None, inner: int = 0):
    return trace(lambda width: _Stacked(width, n, inner), TOKENS, (8, 16), {"x": "BTF"},
                 stacks=stacks or {"blocks": "depth"}, check=False)


class _Residual(nn.Module):
    """A residual block gated by its buffer, or by ``held``; ``h``: its projection, where not made here; ``scale``: the
    output scaled."""
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 3)
        self.register_buffer("memory", torch.zeros(3, 3))

    def forward(self, x, held=None, scale=None, h=None):
        h = self.proj(x) if h is None else h
        memory = self.memory
        y = x + h + memory * (x if held is None else held)
        return y if scale is None else y * scale


def _interleaved(m, x):
    """The second block's projection and its sum with the third block's projection, which comes between."""
    a = m.blocks[0](x)
    p1 = m.blocks[1].proj(a)
    p2 = m.blocks[2].proj(p1)
    return m.blocks[2](m.blocks[1](a, h=p2), h=p2)


# how a build of residual blocks returns: sequential stacking, and faults of it (the fault, its depth)
RETURNS = {
    "sequential": (lambda m, x: m.blocks(x), 2),
    "scaled by the depth": (lambda m, x: m.blocks(x) * len(m.blocks), 2),
    "only the first block": (lambda m, x: m.blocks[0](x), 2),
    "every block on the input": (lambda m, x: [block(x) for block in m.blocks][-1], 2),
    "branching on the input's shape": (lambda m, x: m.blocks(x) if x.shape[1] > 1 else x, 2),
    "a block of another structure": (lambda m, x: m.blocks[1](m.blocks[0](x), scale=2.0), 2),
    "a block reading a later block": (_interleaved, 3),
    "a block reading a tensor computed from an earlier block": (
        lambda m, x: m.blocks[1](a := m.blocks[0](x), a * 2), 2),
    "an interior block's output read outside": (lambda m, x: m.blocks[1](a := m.blocks[0](x)) + a, 2),
    "the stream entering also read by every block": (lambda m, x: m.blocks[1](m.blocks[0](x, x), x), 2),
}


class _Sequential(nn.Module):
    def __init__(self, depth, how):
        super().__init__()
        self.blocks = nn.Sequential(*(_Residual() for _ in range(depth)))
        self.how = how

    def forward(self, x):
        return RETURNS[self.how][0](self, x) if len(self.blocks) > 1 else self.blocks(x)    # the base is one block


def _connected(how: str):
    """`_check_stack_connections` of the one-block and the deeper build of `_Sequential`, the stack declared."""
    def concrete(model):
        return frontend._symbolic_trace(model, (torch.randn(2, 3, 3),))

    return frontend._check_stack_connections(_Sequential(1, how), _Sequential(RETURNS[how][1], how),
                                             {"blocks": frozenset()}, concrete)


def _key_count(key_sizes: tuple, query: Axis = Axis("pos"), same_inputs: bool = True):
    """Keys without an extent lineage beside ``query``, at query extents (4, 4, 4)."""
    return checked_key_count(SimpleNamespace(name="scores"), query, Axis("pos"), (4, 4, 4), key_sizes, same_inputs)


def _drift(rms: list[float]):
    """A feature map's RMS measured in the base build and one built along the width, on the same data."""
    return _Builder.rms_exponent_drift(SimpleNamespace(build_axes=["width"]), rms)


class Branch(MLP):
    """An MLP whose forward branches on its input's values."""
    def forward(self, x):
        return super().forward(x) if x.sum() > 0 else x


@functools.cache
def _export_error(module) -> Exception:
    """What Dynamo's export of ``module`` at width 16 raised (an MLP's two-input forward called with one input is not a
    branch)."""
    try:
        torch._dynamo.export(module(16), aten_graph=False)(torch.randn(2, 32))
    except Exception as error:      # the export's failure is the case
        return error
    raise AssertionError(f"{module.__name__} exported")


class _Shifted(nn.Module):
    """A linear map, a buffer added to its output, a readout; the buffer and one bias also under a second name."""
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(32, width)
        self.register_buffer("shift", torch.ones(width))
        self.register_parameter("bias_alias", self.fc.bias)
        self.head = nn.Linear(width, 4)

    def forward(self, x):
        return self.head(self.fc(x) + self.shift)


@functools.cache
def _graph_check():
    """The arguments of the graph check's first run on `_Shifted`, at the base build (traced, float64 module, engine,
    inputs, fx graph, records)."""
    with mock.patch.object(frontend, "_run_check_graph", wraps=frontend._run_check_graph) as spy:
        trace(_Shifted, lambda m: (torch.randn(2, 32),), (16, 32), {"x": "BF"})
    return spy.call_args_list[0].args


def _module(change=lambda model: None) -> nn.Module:
    """The graph check's float64 copy of `_Shifted`, changed in place by ``change``."""
    model = copy.deepcopy(_graph_check()[1])
    change(model)
    return model


def _loaded(load, change=lambda model: None, aliases=None):
    """``load`` (the graph check's buffer or parameter loader) from `_module(change)`, the trace's ``aliases`` added."""
    traced, _, engine, *_ = _graph_check()
    traced = replace(traced, aliases={**traced.aliases, **(aliases or {})})
    return load(traced, _module(change), engine)


def _drop(*names: str):
    def change(model):
        for name in names:
            for table in (model._buffers, model._parameters, model._modules):
                table.pop(name, None)
    return change


def _aliased(offset: float):
    """The buffer registered again as ``again``, ``offset`` added."""
    return lambda model: model.register_buffer("again", model.shift + offset)


def _rerun(model=None, inputs=None):
    traced, checked, engine, given, gm, recorded = _graph_check()
    return frontend._run_check_graph(traced, model or checked, engine, inputs or given, gm, recorded)


def _graph_checked(*extra, change=lambda model: None):
    """`_check_graph` on `_Shifted`'s graph check's arguments, ``extra`` inputs passed beyond the module's one, its
    module changed by ``change``."""
    traced, _, _, given, gm, recorded = _graph_check()
    return frontend._check_graph(traced, _module(change), (*given, *extra), gm, recorded)


def _rerouted(outputs):
    """The `_Shifted` trace with the graph check's module outputs replaced by ``outputs(model, inputs, outputs)``."""
    real = frontend._run_check_graph

    def run(traced, model, engine, inputs, gm, recorded):
        module_outputs, engine_outputs = real(traced, model, engine, inputs, gm, recorded)
        return outputs(model, inputs, module_outputs), engine_outputs
    with mock.patch.object(frontend, "_run_check_graph", run):
        return trace(_Shifted, lambda m: (torch.randn(2, 32),), (16, 32), {"x": "BF"})


def _detached_input(model, inputs, outputs):
    """The module's outputs on its inputs detached: no gradient reaches them."""
    return [model(*(x.detach() for x in inputs))]


def _bent_gradient(model, inputs, outputs):
    """The module's outputs plus a term zero in value whose gradient in fc.weight is not."""
    square = model.fc.weight.square().sum()
    return [outputs[0] + (square - square.detach())]


def _spent(model, inputs, outputs):
    """The module's outputs after a backward pass through them freed their graph's saved tensors."""
    outputs = [model(*inputs)]
    outputs[0].sum().backward()
    return outputs


def _balled(change=lambda stored: None):
    """The max_norm table's trace (`tests.test_embedding_max_norm`), ``change`` applied to the engine's stored rows
    before the constrained parameters are compared."""
    real = frontend._compare_check_constrained_parameters

    def compare(traced, parameters, engine, members):
        with torch.no_grad():
            change(engine.params["embed.weight__0"])
        return real(traced, parameters, engine, members)
    with mock.patch.object(frontend, "_compare_check_constrained_parameters", compare):
        return _table_trace(max_norm=0.5)


class _Returned(nn.Module):
    """A projection handed to ``body(y)``, whose value the module returns."""
    def __init__(self, width, body):
        super().__init__()
        self.width, self.body = width, body
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        return self.body(self.proj(x))


def _returned(body, objective=None):
    return trace(lambda width: _Returned(width, body), TOKENS, (8, 16), {"x": "BTF"}, check=False,
                 objective=objective)


def _edges(build=PostNorm, shape=(32, 16)):
    """`_check_stack_edges` of ``build`` at depth 2, its stream taken to be of ``shape`` (`_stream_leaves`)."""
    model = build(16, 2)
    calls = frontend._block_calls(model, postnorm_example(model), {"blocks": ("0", "1")})
    return frontend._check_stack_edges(calls, frontend._stream_leaves(calls, {"blocks": shape}))


class _Broadcast(PostNorm):
    """The first block gated by a stream-shaped tensor, later ones by one row broadcast over the stream."""
    block = GatedBlock

    def forward(self, x):
        x = self.embed_norm(self.embed(x))
        for index, block in enumerate(self.blocks):
            x = block(torch.ones_like(x) if index == 0 else torch.ones(1, x.shape[-1]), x)
        return self.head(x)


def _postnorm(build=PostNorm, **declared):
    """``build`` traced along width without a deeper build, or along width and depth unchecked."""
    return trace(build, postnorm_example, None, {"x": "BF"}, **(declared or DECLARED[1]))


def _size_scalars(slope):
    traced, _ = _unscaled(lambda w: nn.LeakyReLU(slope(w)))
    return linting._size_scalars(traced, traced.graph)


VALUE = torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=torch.float64)


class _ShapeRead(nn.Module):
    """A linear map times a mask shaped like a computed tensor: its certificate sizes a stand-in for that tensor."""
    def __init__(self, width):
        super().__init__()
        self.fc, self.head = nn.Linear(8, width), nn.Linear(width, 4)

    def forward(self, x):
        return self.head(self.fc(x) * torch.ones_like(torch.relu(x)).sum(-1, keepdim=True))


@functools.cache
def _stand_in_leaf():
    """The leaf `_Builder.stand_in` evaluates a runtime position extent with, from a trace that sizes a stand-in."""
    seen = calls(frontend, "count_value", lambda: trace(_ShapeRead, lambda _: (torch.randn(4, 6, 8),), (16, 32),
                                                        {"x": "BTF"}))
    return next(args[1] for args, _ in seen
                if args[1].__qualname__ == "_Builder.stand_in.<locals>.extent.<locals>.leaf")


SEQUENCE = torch.randn(4, 16, 3)
SHORT = SEQUENCE[:, :8].contiguous()


def _unsolved_guard(m, x):
    h = m.proj(x)
    if x.shape[1] % 1000003 != 1000002:
        h = h * 2
    return m.head(h)


def _dynamo(body, x):
    return _extents(body, x, objective=CROSS_ENTROPY, use_export=True)


def _rerouted_when_long(m, x):
    h = m.proj(x)
    if x.shape[1] > 64:     # the same outputs past T = 64 by another graph
        h = h + 0
    return m.head(h)


def _same_when_long(m, x):
    h = m.proj(x)
    if x.shape[1] > 64:     # the same graph past T = 64: its re-trace's guard covers it
        h = h
    return m.head(h)


def _divided(m, x):
    h = m.proj(x)
    if x.shape[1] / 3 > 100:        # a true division: outside the guard language
        h = h * 2
    return m.head(h)


def _laddered(m, x):
    h = m.proj(x)
    for t in range(20, 60, 2):      # each threshold a re-trace of the same graph
        if x.shape[1] > t:
            h = h
    return m.head(h)


def _opaque_when_long(m, x):
    if x.shape[1] > 64 and x.sum() > 0:     # past T = 64 a data-dependent branch, which Dynamo's export does not trace
        x = x + 0
    return m.head(m.proj(x))


class _TwoBatches(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj, self.head = nn.Linear(3, width), nn.Linear(width, 5)

    def forward(self, x, y):
        return self.head(self.proj(torch.cat([x, y])))


def _two_batches(sizes):
    return trace(_TwoBatches, lambda _: tuple(torch.randn(b, 8, 3) for b in sizes), (4, 8), {"x": "BTF", "y": "BTF"},
                 objective=CROSS_ENTROPY, use_export=True)


PLANTS = {
    "tensor_engine.frontend:_Builder.dynamo_guards": (
        # T specialised to 1; two inputs' batch axes traced at different extents
        Plant(fault=lambda: _dynamo(_harmonic, SEQUENCE[:, :1]), raises=FrontendError,
              clean=lambda: _dynamo(lambda m, x: m.head(m.proj(x)), SEQUENCE)),
        Plant(fault=lambda: _two_batches((4, 6)), clean=lambda: _two_batches((4, 4)), raises=FrontendError)),
    # a guard false only at T = 1000002 (not found, not proved); a ladder of thresholds past RETRACES rounds; a guard
    # outside the language the engine reads
    "tensor_engine.frontend:_Builder.solve_guards": tuple(
        Plant(fault=lambda body=body: _dynamo(body, SHORT), raises=FrontendError,
              clean=lambda: _dynamo(_same_when_long, SHORT)) for body in (_unsolved_guard, _laddered, _divided)),
    # a guard T == 16 (the graph not the model's at 15); a branch past T = 64 to another graph computing the same
    # outputs, and one Dynamo does not re-trace there
    "tensor_engine.frontend:_Builder.solve_guards.<locals>.visit": tuple(
        Plant(fault=lambda body=body: _dynamo(body, SEQUENCE), raises=FrontendError,
              clean=lambda: _dynamo(_same_when_long, SEQUENCE))
        for body in (_harmonic, _rerouted_when_long, _opaque_when_long)),
    # a float64 output off by 2e-8 of its value, past the graph check's 1e-8; within it at 5e-9
    "tensor_engine.frontend:_same_outputs": Plant(
        fault=lambda: frontend._same_outputs([SEQUENCE.double()], [SEQUENCE.double() * (1 + 2e-8)]),
        clean=lambda: frontend._same_outputs([SEQUENCE.double()], [SEQUENCE.double() * (1 + 5e-9)])),
    "tensor_engine.frontend:_Builder.stand_in.<locals>.extent.<locals>.leaf": tuple(
        Plant(fault=lambda e=e: _stand_in_leaf()(e), clean=lambda: _stand_in_leaf()(("input", "x", 1)),
              raises=ValueError) for e in ("batch", None)),       # no input's axis: the stand-in is declined
    "tensor_engine.frontend:_mask_positions": tuple(
        Plant(fault=lambda mask=mask, extents=extents: frontend._mask_positions("m", mask, extents),
              clean=lambda: frontend._mask_positions("m", [True, False, True, False], (4, 4)), raises=FrontendError)
        for mask, extents in (([True, False, True], (4, 4)), ([True, False, True, False], (6, 6)),
                              ([True, False, True, False], (4, 6)))),
    "tensor_engine.frontend:_check_graph": tuple(Plant(fault=fault, clean=_mlp, raises=FrontendError)
                                                 for fault in GRAPH_CHECK_FAULTS)
    + (Plant(lambda: _graph_checked(torch.zeros(2, 32, dtype=torch.float64)), _graph_checked,
             raises=FrontendError),),
    "tensor_engine.frontend:_Builder._check_third_build": Plant(
        fault=lambda: _scaled(True), clean=lambda: _scaled(False), raises=FrontendError),
    "tensor_engine.frontend:Traced._check_built_at": (
        *(Plant(fault=lambda build=build: _unused_plan(build), clean=lambda: _unused_plan(lambda: MaybeUnused(128)),
                raises=error) for build, _, error in SCENARIOS.values()),
        Plant(fault=lambda: _stacked_plan(2), clean=lambda: _stacked_plan(1), raises=ValueError)),
    "tensor_engine.frontend:Traced.check_multiplier": tuple(
        Plant(fault=fault, clean=lambda: _multipliers(False), raises=FrontendError)
        for fault in (lambda: _multipliers(True), _mapped_multipliers, _balled_multipliers)),
    "tensor_engine.frontend:_check_families_consumed": Plant(
        fault=lambda: _families(["table", "ghost"]), clean=lambda: _families(["table"]), raises=FrontendError),
    "tensor_engine.frontend:_check_batch_unsplit": Plant(
        fault=lambda: _split_rows(True), clean=lambda: _split_rows(False), raises=FrontendError),
    "tensor_engine.frontend:_check_parameter_sharing": Plant(
        fault=lambda: _tied(lambda width: width == 16), clean=lambda: _tied(lambda width: False),
        raises=FrontendError),
    "tensor_engine.frontend:_check_stacks": tuple(
        Plant(fault=fault, clean=lambda: _stacked(1), raises=FrontendError)
        for fault in (lambda: _stacked(2), lambda: _stacked(1, {"blocks": "depth", "blocks.0.inner": "depth_inner"}, 1),
                      lambda: _stacked(1, {"block": "depth"}))),
    "tensor_engine.frontend:_check_stack_connections": tuple(
        Plant(fault=lambda how=how: _connected(how), clean=lambda: _connected("sequential"), raises=FrontendError)
        for how in RETURNS if how != "sequential"),
    "tensor_engine.frontend:checked_key_count": tuple(
        Plant(fault=fault, clean=lambda: _key_count((4, 4, 4)), raises=FrontendError) for fault in (
            lambda: _key_count((6, 6, 6)), lambda: _key_count((4, 4, 4), Axis("pos", runtime_position=4)),
            lambda: _key_count((4, 4, 4), Axis("pos", runtime_position=("input", "x", 1))),
            lambda: _key_count((4, 4, 4), same_inputs=False))),
    "tensor_engine.frontend:_Builder.rms_exponent_drift": (
        Plant(fault=lambda: _drift([1.0, 1.015]), clean=lambda: _drift([1.0, 1 + 1e-8])),
        Plant(fault=lambda: _drift([0.0, 1.0]), clean=lambda: _drift([0.0, 0.0]))),
    "tensor_engine.frontend:_load_check_buffers": (
        Plant(lambda: _loaded(frontend._load_check_buffers, _drop("shift")),
              lambda: _loaded(frontend._load_check_buffers), raises=FrontendError),
        Plant(lambda: _loaded(frontend._load_check_buffers, _aliased(1.0), aliases={"again": "shift"}),
              lambda: _loaded(frontend._load_check_buffers, _aliased(0.0), aliases={"again": "shift"}),
              raises=FrontendError)),
    "tensor_engine.frontend:_load_check_parameters": (
        Plant(lambda: _loaded(frontend._load_check_parameters, _drop("head")),
              lambda: _loaded(frontend._load_check_parameters), raises=FrontendError),
        Plant(lambda: _loaded(frontend._load_check_parameters, lambda model: model.register_parameter(
            "bias_alias", nn.Parameter(model.fc.bias.detach() + 1))),
              lambda: _loaded(frontend._load_check_parameters), raises=FrontendError),
        Plant(lambda: _loaded(frontend._load_check_parameters, lambda model: setattr(
            model.fc, "weight", nn.Parameter(torch.zeros(17, 32, dtype=torch.float64)))),
              lambda: _loaded(frontend._load_check_parameters), raises=FrontendError)),
    "tensor_engine.frontend:_build_check_graph": Plant(
        lambda: frontend._build_check_graph(_graph_check()[0], _module(_drop("head"))),
        lambda: frontend._build_check_graph(_graph_check()[0], _module()), raises=FrontendError),
    "tensor_engine.frontend:_run_check_graph": (
        Plant(lambda: _rerun(inputs=(torch.zeros(2, 7, dtype=torch.float64),)), _rerun, raises=FrontendError),
        Plant(lambda: _rerun(model=nn.Linear(5, 5).double()), _rerun, raises=FrontendError)),
    "tensor_engine.frontend:_compare_check_outputs": (
        Plant(lambda: frontend._compare_check_outputs([VALUE], [VALUE, VALUE]),
              lambda: frontend._compare_check_outputs([VALUE], [VALUE.clone()]), raises=FrontendError),
        Plant(lambda: frontend._compare_check_outputs([VALUE], [2 * VALUE]),
              lambda: frontend._compare_check_outputs([VALUE], [VALUE.clone()]), raises=FrontendError)),
    "tensor_engine.frontend:_compare_check_tensor": tuple(
        Plant(lambda graph=graph: frontend._compare_check_tensor(VALUE, graph, "output", 4.0),
              lambda: frontend._compare_check_tensor(VALUE, VALUE + 1e-14, "output", 4.0), raises=FrontendError)
        for graph in (VALUE + 1e-6, VALUE.reshape(1, 4), VALUE.clone().fill_(float("nan")))),
    "tensor_engine.frontend:_compare_check_gradients": tuple(
        Plant(lambda outputs=outputs: _rerouted(outputs), lambda: _rerouted(lambda model, inputs, outputs: outputs),
              raises=FrontendError) for outputs in (_detached_input, _bent_gradient)),
    "tensor_engine.frontend:_compare_check_gradients.<locals>.module_gradients_of": Plant(
        lambda: _rerouted(_spent), lambda: _rerouted(lambda model, inputs, outputs: outputs), raises=FrontendError),
    "tensor_engine.frontend:_compare_check_constrained_parameters": Plant(
        lambda: _balled(lambda stored: stored.mul_(2)), _balled, raises=FrontendError),
    "tensor_engine.frontend:_engine_outputs": Plant(
        lambda: _rerun(inputs=(torch.zeros(2, 7, dtype=torch.float64),)), _rerun, raises=FrontendError),
    "tensor_engine.frontend:_module_outputs": (
        Plant(lambda: _rerun(model=nn.Linear(5, 5).double()), _rerun, raises=FrontendError),
        Plant(lambda: _replayed(False), lambda: _replayed(True), raises=FrontendError)),
    "tensor_engine.frontend:_Builder.objective_reduction": tuple(
        Plant(lambda body=body: _returned(body), lambda: _returned(lambda y: y.mean()), raises=FrontendError)
        for body in (lambda y: y.mean(0), lambda y: y.sum((0, 1, 2), keepdim=True))),
    "tensor_engine.frontend:_Builder.boundary_objective": Plant(
        lambda: _returned(lambda y: y.mean(), CROSS_ENTROPY),
        lambda: _returned(lambda y: y.mean(), Objective(batch="mean")), raises=FrontendError),
    "tensor_engine.frontend:_Builder.continuation": Plant(
        lambda: _postnorm(stack(MixedStream)), _postnorm, raises=FrontendError),
    "tensor_engine.frontend:_Builder.refuse_other_feedback": Plant(
        lambda: _postnorm(Early, **DECLARED[0]), lambda: _postnorm(**DECLARED[0]), raises=FrontendError),
    "tensor_engine.frontend:_stream_leaves": Plant(lambda: _edges(shape=(32, 8)), _edges, raises=FrontendError),
    "tensor_engine.frontend:_check_stack_edges": tuple(
        Plant(lambda build=build: _edges(build), _edges, raises=FrontendError)
        for build in (LaterGated, _Broadcast, TupleStack)),
    "tensor_engine.linting:_size_scalars": Plant(
        lambda: _size_scalars(lambda w: 0.02 * w / 4), lambda: _size_scalars(lambda w: 0.02),
        fired=lambda found: [f.kind for f in found] == ["size_scalar"], silent=lambda found: found == []),
    "tensor_engine.frontend:_carried_out": Plant(
        lambda: frontend._carried_out(_stashed_on(nn.Linear(2, 2), torch.ones(2, requires_grad=True).sum()), "",
                                      frozenset()),
        lambda: frontend._carried_out(_stashed_on(nn.Linear(2, 2), torch.ones(2)), "", frozenset()),
        raises=FrontendError),
    "tensor_engine.frontend:_check_forward_writes": tuple(
        Plant(lambda body=body: _channelled(body), lambda: _channelled(lambda m, h: h), raises=FrontendError)
        for body in (_counted, _python_counter, _gated_by_statistics, _gated_by_data)),
    "tensor_engine.frontend:_check_autograd_functions": Plant(
        lambda: frontend._check_autograd_functions(_GradScale.apply(torch.ones(2, requires_grad=True), 2.0)),
        lambda: frontend._check_autograd_functions(torch.ones(2, requires_grad=True) * 2.0), raises=FrontendError),
    "tensor_engine.frontend:_check_block_inits": Plant(lambda: _blocks(True), lambda: _blocks(False),
                                                       raises=FrontendError),
    **{f"tensor_engine.frontend:_Builder.{name}": tuple(
        Plant(lambda rows=rows: _tokens(rows), lambda clean=clean: _tokens(clean), raises=FrontendError)
        for rows in faults)
       for name, faults, clean in (
           ("check_batch_rows", (lambda h: h[::2],), lambda h: torch.cat([h[:3], h[3:]])),
           ("join_parts", (lambda h: h[:3], lambda h: h[:3] + h[3:]), lambda h: torch.cat([h[:3], h[3:]])),
           ("unstack", (lambda h: torch.cat([h, 2 * h]), lambda h: torch.cat([h, 2 * h])[3:9]),
            lambda h: torch.cat([h, 2 * h])[6:]))},
    "tensor_engine.frontend:_check_module_flags": Plant(
        lambda: frontend._check_module_flags("emb", [nn.Embedding(10, 8, scale_grad_by_freq=True)]),
        lambda: frontend._check_module_flags("emb", [nn.Embedding(10, 8, padding_idx=0)]), raises=FrontendError),
    "tensor_engine.frontend:_check_storage_overlap": Plant(
        lambda: frontend._check_storage_overlap(_overlapping(lambda w: w.t())),
        lambda: frontend._check_storage_overlap(_overlapping(lambda w: w.clone())), raises=FrontendError),
    "tensor_engine.frontend:SetupGuard.check": (
        *(Plant(lambda change=change: _guarded(change), lambda: _guarded(lambda model: None), raises=FrontendError)
          for change in (lambda model: model.eval(), _retempered)),
        Plant(lambda: _guarded(lambda model: None, _shadowed), lambda: _guarded(lambda model: None),
              raises=FrontendError)),
    "tensor_engine.torch_optim:refuse_step_hooks": tuple(
        Plant(lambda faulty=faulty: refuse_step_hooks(faulty(), "SGD"),
              lambda: refuse_step_hooks(_hooked_sgd(False), "SGD"), raises=ValueError)
        for faulty in (lambda: _hooked_sgd(True), lambda: _hooked_sgd(False, patched=True))),
    "tensor_engine.frontend:_data_dependent_branch": Plant(
        fault=lambda: _data_dependent_branch(_export_error(Branch)),
        clean=lambda: _data_dependent_branch(_export_error(_TwoInputs))),
}

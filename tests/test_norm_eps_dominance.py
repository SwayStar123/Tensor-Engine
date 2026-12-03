"""`validate.norm_eps_dominance` diagnoses, at init, the branch of the eps-aware rule each floored divisor sits in at
the base build: it confirms the default epsilons, it refutes exactly where an epsilon passes the smallest row moment
the null runs measure (eps <= ms), on every kind of op with an eps moment, and it leaves unmeasured what it cannot
read. It is no premise of a coefficient."""
from dataclasses import dataclass
from fractions import Fraction
import math
import statistics
import sys
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from tensor_engine.codegen import generate
from tensor_engine.parameterization import COMPARED, coefficient_premises, crossings, factor_branches
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, LION, SGD, derive, derive_for, far_side, parameterize, roles, torch_ops
from tensor_engine.assumptions import CHECKS, FLOOR_SIDES, Rung, floor_attained
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.frontend import canonical_graph, trace
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import deep_transformer, tied_roundtrip
from tensor_engine.primitives import PRIMITIVES, depth_read, of
from tensor_engine.primitives.base import Primitive
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.primitives.base import (AT_LEAST, AT_MOST, EXACT, UNIT, Base, above_floor, centred_write,
                                          declared_base, floor_bound, fresh_use)
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import ShippedModel, UserModule, CheckReading, _ModuleRecorder, norm_eps_dominance

from tests import bands

SEEDS = 3


def _evidence(held, ratios) -> dict:
    """An executed check's evidence of ``held`` at a synthetic build at ``ratios`` (a graph of one width dim), with
    that build, as `crossings` reads them."""
    from tensor_engine.evidence import Build, _read
    g = Graph()
    g.dim("hidden", base_size=32, width=1)
    build = Build.of(g, ratios, None)
    return {"confirmed": _read(held, build), "build": build}
TRANSFORMER = {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
NORM_MLP = {"in": 16, "hidden": 32, "out": 8}


def test_the_diagnostic_checks_no_assumption_and_the_lower_side_is_stated_with_its_training_part_beside_it():
    """The eps-aware rule needs no eps <= ms premise; what it leaves open (its lower side) is stated per op, the init
    part first, and the diagnostic discharges neither."""
    assert "norm_eps_dominance" not in CHECKS and not hasattr(norm_eps_dominance, "checks")
    stated = derive(deep_transformer(modern=True)).stated
    for side in FLOOR_SIDES:
        init = floor_attained(side, "ln_f")
        assert init.rung is Rung.STATED and init.remainder.rung is Rung.STATED
        assert stated.index(init.remainder) == stated.index(init) + 1


def test_every_primitive_with_an_eps_moment_executes_its_statistic():
    with_moment = [p for p in PRIMITIVES.values() if type(p).eps_moment is not Primitive.eps_moment]
    assert with_moment
    for p in with_moment:
        assert type(p).eps_statistic is not Primitive.eps_statistic, p.kind


def _shipped(graph, base, depth=None, **kwargs):
    """``graph`` derived with inits independent of depth (a depth factor sits in a derived multiplier), executed."""
    return ShippedModel(derive_for(graph, ADAM, init_independent_of=("depth",)), ADAM, base, depth, **kwargs)


def _stating(d, kind):
    """The ops of ``kind`` with a floored divisor (an eps moment): what the diagnostic reads."""
    return {op.output.name for op in d.graph.ops if op.kind == kind and of(op).eps_moment(
        op, [d.forward[t.name] for t in op.inputs], [None] * len(op.inputs)) is not None}


@pytest.mark.parametrize("graph, base, depth", [
    (lambda: deep_transformer(modern=True), TRANSFORMER, {"stream": 2}),           # norms
    (lambda: deep_transformer(stream="normalized"), TRANSFORMER, {"stream": 2}),   # and renormalised residuals
    (lambda: attnres_graph(branch_scale=None), dict(ATTNRES_BASE), {"stack": 2}),   # and a depth read's keys
], ids=["prenorm", "normalized", "attnres"])
def test_default_epsilons_are_dominated_on_every_op_with_a_floored_divisor(graph, base, depth):
    """On drawn inputs declared the data every op is read and confirms; undeclared, the ops after a position mix of
    the ids are unmeasured (their joint law decides them) and the ids-wise ones still read."""
    found = norm_eps_dominance(_shipped(graph(), base, depth, batch=2, seq=8, inputs_are_data=True), seeds=SEEDS)
    assert found.margins and found.confirmed and not found.unmeasured
    assert all(len(seeds) == SEEDS for seeds in found.margins.values())
    undeclared = norm_eps_dominance(_shipped(graph(), base, depth, batch=2, seq=8), seeds=SEEDS)
    assert undeclared.unmeasured and not undeclared.confirmed
    assert undeclared.unmeasured.keys() | undeclared.margins.keys() == found.margins.keys()
    assert all("joint law is not declared" in why for why in undeclared.unmeasured.values())


def _bracket(read, eps, names, power=1):
    """The verdicts at the null's epsilon ``eps``, and at epsilons just past the smallest row moments of ops ``names``
    it measured: below every one (half the least) and above every one (twice the largest). ``power``: the executed
    epsilon is eps^power (a clamp compares the squared norm with eps^2)."""
    null = read(eps)
    moments = [ratio * eps ** power for name in names for ratio in null.margins[name]]
    return null, read((min(moments) / 2) ** (1 / power)), read((max(moments) * 2) ** (1 / power))


def _assert_fires(null, below, above, names):
    assert null.confirmed and below.confirmed
    assert set(above.refuted) == set(names) and not above.unmeasured
    assert all(r < 1 for name in names for r in above.margins[name])


def _norm_mlp(kind: str, eps: float, clamp: bool = False) -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in), n, "W_in"), "norm", kind=kind, eps=eps, clamp=clamp)
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("kind, clamp", [("rms", False), ("layer", False), ("l2", False), ("l2", True)],
                         ids=["rms", "layer", "l2", "l2_clamped"])
def test_the_graph_check_fires_where_an_epsilon_passes_the_moment(kind, clamp):
    def read(eps):
        return norm_eps_dominance(_shipped(_norm_mlp(kind, eps, clamp), NORM_MLP, batch=4, seq=4), seeds=SEEDS)
    _assert_fires(*_bracket(read, 1e-12 if not clamp else 1e-6, ["norm"], 2 if clamp else 1), ["norm"])


def _scaled_norm(base_factor: float) -> Graph:
    """The norm reads its input through a fixed multiplier of exponent 0 executed at ``base_factor``."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), ONE, "scaled", base_factor=base_factor)
    g.loss(g.linear(g.norm(h, "norm", eps=1e-6), d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("base_factor", [1.0, 1e-4], ids=["unit", "small"])
def test_a_width_constant_moment_keeps_its_eps_regime_at_every_width(base_factor):
    """A moment of exponent 0 on every axis has no eps crossover: the branch its base constant sets (eps over the
    declared base moment, `primitives.base.floor_bound`, as the engine's predicted moment against eps) is the
    diagnostic's verdict at the base build and at 4x its width alike."""
    d = derive_for(_scaled_norm(base_factor), ADAM)
    op = next(op for op in d.graph.ops if op.output.name == "norm")
    moment, ratio, side = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs],
                                            [declared_base(t) for t in op.inputs])
    assert not moment.axes and not {name for name, _ in d.eps_crossovers()} & {"norm"}
    assert side == EXACT and ratio == pytest.approx(op.attrs["eps"] / base_factor ** 2)
    assert floor_bound(op) is (ratio >= 1)
    for k in (1, 4):
        base = {**NORM_MLP, "hidden": NORM_MLP["hidden"] * k}
        model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}))
        dominated = model.predicted_rms(1)["scaled"][0] ** 2 < op.attrs["eps"]
        assert dominated is (ratio > 1)
        found = norm_eps_dominance(_shipped(d.graph, base, batch=4, seq=4), seeds=SEEDS)
        assert set(found.refuted) == ({"norm"} if dominated else set()) and found.confirmed is not dominated


@pytest.mark.parametrize("graph, base, depth, kind, module, constant", [
    (lambda: deep_transformer(stream="normalized"), TRANSFORMER, {"stream": 2}, "residual", torch_ops,
     "NORMALIZED_EPS"),
    (lambda: attnres_graph(branch_scale=None), dict(ATTNRES_BASE), {"stack": 2}, "depth_read", depth_read, "KEY_EPS"),
], ids=["normalized_residual", "depth_read_keys"])
def test_the_check_fires_on_a_fixed_epsilon_the_model_executes(graph, base, depth, kind, module, constant,
                                                                monkeypatch):
    """Each fixed epsilon changed where the model executes it (and its statistic reads it): its ops alone refute."""
    model = _shipped(graph(), base, depth, batch=2, seq=8, inputs_are_data=True)
    names = _stating(model.derivation, kind)
    assert names

    def read(eps):
        monkeypatch.setattr(module, constant, eps)
        return norm_eps_dominance(model, seeds=SEEDS)
    _assert_fires(*_bracket(read, getattr(module, constant), names), names)


@dataclass(frozen=True)
class Replayed:
    """A model whose executions ``executions_of`` gives."""
    derivation: object
    executions_of: object

    def executions(self, ops, seed):
        return self.executions_of(ops, seed)

    def undeclared(self, op):
        return None


def test_an_op_with_no_nonzero_row_is_unmeasured_not_confirmed():
    shipped = _shipped(_norm_mlp("rms", 1e-5), NORM_MLP, batch=4, seq=4)
    for executions in ([], [([torch.zeros(4, 4, 32)], None, None)]):
        found = norm_eps_dominance(Replayed(shipped.derivation, lambda ops, seed, e=executions: {op: e for op in ops}))
        assert not found.confirmed and not found.refuted
        assert found.unmeasured == {"norm": "no row with a moment above its rounding floor executed"}


def test_an_empty_verdict_confirms_nothing():
    assert not CheckReading({}, {}).confirmed
    empty = CheckReading({"op": ()}, {})
    assert not empty.confirmed and empty.unmeasured == {"op": "no observation"} and empty.observations == 0


def test_an_op_the_model_returns_nothing_for_raises():
    shipped = _shipped(_norm_mlp("rms", 1e-5), NORM_MLP, batch=4, seq=4)
    with pytest.raises(ValueError, match="returned nothing for norm"):
        norm_eps_dominance(Replayed(shipped.derivation, lambda ops, seed: {}), seeds=1)


def test_a_model_the_executor_cannot_measure_leaves_every_op_unmeasured():
    shipped = _shipped(_norm_mlp("rms", 1e-5), NORM_MLP, batch=4, seq=4)

    def unsupported(ops, seed):
        raise UnsupportedMeasurementError("no executor for it")
    found = norm_eps_dominance(Replayed(shipped.derivation, unsupported), seeds=1)
    assert found.unmeasured == {"norm": "no executor for it"} and not found.margins and not found.confirmed


def test_a_non_finite_moment_raises():
    shipped = _shipped(_norm_mlp("rms", 1e-5), NORM_MLP, batch=4, seq=4)
    rows = torch.randn(4, 4, 32)
    rows[0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="non-finite"):
        norm_eps_dominance(Replayed(shipped.derivation, lambda ops, seed: {op: [([rows], None, None)] for op in ops}),
                           seeds=1)


def _with_constant_rows(dtype):
    """Random rows, then rows of one value, every other entry one float32 ulp above it: constant before the float32
    rounding, their centred mean square ~1e-17 (far below eps = 1e-5)."""
    rows = torch.randn(2, 4, 32, dtype=dtype)
    near = torch.full((2, 4, 32), 0.1, dtype=torch.float32)
    near[..., ::2] = torch.nextafter(near[..., ::2], torch.tensor(1.0))
    return torch.cat([rows, near.to(dtype)])


def test_zero_rows_make_the_op_partial_and_a_centred_one_is_read_at_its_dtype():
    """An exact zero row (an uncentred norm) and a layer norm's row constant up to the recorded dtype's rounding of
    its centring are zero rows: counted and reported, the op partial (not confirmed); the same values recorded in
    float64 are a real moment, below eps."""
    def read(kind, rows):
        shipped = _shipped(_norm_mlp(kind, 1e-5), NORM_MLP, batch=4, seq=4)
        return norm_eps_dominance(Replayed(shipped.derivation, lambda ops, seed: {op: [([rows], None, None)]
                                                                                  for op in ops}), seeds=1)
    zero = torch.cat([torch.randn(3, 4, 32), torch.zeros(1, 4, 32)])
    for found, zeros in ((read("rms", zero), 4), (read("layer", _with_constant_rows(torch.float32)), 8)):
        assert found.partial.keys() == {"norm"}
        assert found.partial["norm"].startswith(f"{zeros} of 16 sampled rows have a zero moment")
        assert not found.refuted and not found.unmeasured and not found.confirmed
    assert read("layer", _with_constant_rows(torch.float64)).refuted == ("norm",)


def test_a_seed_left_unmeasured_keeps_the_other_seeds_margins_and_blocks_confirmation():
    shipped = _shipped(_norm_mlp("rms", 1e-5), NORM_MLP, batch=4, seq=4)

    def every_other(ops, seed):
        return shipped.executions(ops, seed) if seed % 2 == 0 else {op: [] for op in ops}
    found = norm_eps_dominance(Replayed(shipped.derivation, every_other), seeds=3)
    assert len(found.margins["norm"]) == 2 and min(found.margins["norm"]) >= 1
    assert found.unmeasured.keys() == {"norm"} and not found.refuted and not found.confirmed


def test_a_renormalised_residual_read_without_its_step_is_unmeasured():
    """A user's module supplies no used parameter: the nGPT residual's moment reads its step, so it is unmeasured."""
    shipped = _shipped(deep_transformer(stream="normalized"), TRANSFORMER, {"stream": 2}, batch=2, seq=8)

    def unread(ops, seed):
        return {op: [(xs, None, None) for xs, _, _ in found] for op, found in shipped.executions(ops, seed).items()}
    found = norm_eps_dominance(Replayed(shipped.derivation, unread), seeds=1)
    residuals = _stating(shipped.derivation, "residual")
    assert residuals and set(found.unmeasured) == residuals and not found.refuted
    assert all("reads its step" in found.unmeasured[name] for name in residuals)
    assert set(found.margins) == _stating(shipped.derivation, "norm")


class NormMLP(nn.Module):
    def __init__(self, width, norm):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.norm = norm(width)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(self.norm(self.up(x)))


class NormConv(nn.Module):
    """Channels first (B, C, H, W): the module's layout is not the executor's (channels last)."""
    def __init__(self, width, norm):
        super().__init__()
        self.up = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.norm = norm(width)
        self.down = nn.Conv2d(width, 2, 1, bias=False)

    def forward(self, x):
        return self.down(self.norm(self.up(x)))


DENSE = (NormMLP, lambda model: (torch.randn(8, 16),), {"x": "BF"})
CONV = (NormConv, lambda model: (torch.randn(4, 3, 6, 6),), {"x": "BCHW"})


def _declared(build, example, traced, d) -> UserModule:
    """The module on its example, declared the user's data."""
    return UserModule(build, example, traced, d, parameterize(d, ADAM), inputs_are_data=True)


def _module_read(norm, net=DENSE):
    module, example, layout = net

    def read(eps):
        def build(width):
            return module(width, lambda n: norm(n, eps=eps))
        traced = trace(build, example, (16, 32), layout, objective=CROSS_ENTROPY)
        d = derive(traced.graph)
        return norm_eps_dominance(_declared(build, example, traced, d), seeds=SEEDS)
    return read


@pytest.mark.parametrize("norm, net", [(nn.LayerNorm, DENSE), (nn.RMSNorm, DENSE),
                                       (lambda n, eps: nn.GroupNorm(4, n, eps=eps), CONV), (nn.BatchNorm2d, CONV)],
                         ids=["layer", "rms", "group_conv", "batch_conv"])
def test_the_module_check_fires_where_an_epsilon_passes_the_moment(norm, net):
    """Read in the executor's layout: a channels-first module tensor is permuted before its statistic."""
    read = _module_read(norm, net)
    (name,) = read(1e-5).margins
    _assert_fires(*_bracket(read, 1e-5, [name]), [name])          # torch's default


def test_the_module_check_reads_a_default_epsilon_at_the_traced_dtype():
    found = _module_read(nn.RMSNorm)(None)       # torch.finfo(float32).eps
    assert found.confirmed and len(found.margins) == 1


def test_a_module_op_without_a_recorded_layout_is_unmeasured():
    def build(width):
        return NormMLP(width, nn.LayerNorm)
    example, layout = DENSE[1:]
    traced = trace(build, example, (16, 32), layout, objective=CROSS_ENTROPY)
    traced.executed_layouts.clear()
    d = derive(traced.graph)
    found = norm_eps_dominance(_declared(build, example, traced, d), seeds=1)
    assert not found.margins and not found.confirmed
    assert all("no recorded layout" in reason for reason in found.unmeasured.values()) and found.unmeasured


def test_a_graph_without_a_base_build_is_unmeasured():
    found = norm_eps_dominance(ShippedModel(derive(_norm_mlp("rms", 1e-5)), ADAM))
    assert found.unmeasured.keys() == {"norm"} and "no base build" in found.unmeasured["norm"]
    assert not found.confirmed and not found.refuted


@pytest.mark.parametrize("eps", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_a_non_finite_epsilon_is_unmeasured_not_confirmed(eps):
    found = norm_eps_dominance(_shipped(_norm_mlp("rms", eps), NORM_MLP, batch=4, seq=4), seeds=1)
    assert not found.confirmed and not found.margins
    assert found.unmeasured == {"norm": f"a non-finite epsilon {eps}"}


def test_a_nan_margin_is_refuted():
    assert CheckReading({"norm": (2.0, float("nan"))}, {}).refuted == ("norm",)


def test_an_infinite_moment_raises():
    shipped = _shipped(_norm_mlp("rms", 1e-5), NORM_MLP, batch=4, seq=4)
    rows = torch.randn(4, 4, 32)
    rows[0, 0, 0] = float("inf")
    with pytest.raises(FloatingPointError, match="non-finite"):
        norm_eps_dominance(Replayed(shipped.derivation, lambda ops, seed: {op: [([rows], None, None)] for op in ops}),
                           seeds=1)


class PreNormBlock(nn.Module):
    """x + W(norm(x) + offset): the norm reads the stream entering the block."""
    def __init__(self, width, norm, offset):
        super().__init__()
        self.norm = norm(width)
        self.lin = nn.Linear(width, width, bias=False)
        self.offset = offset

    def forward(self, x):
        return x + self.lin(self.norm(x) + self.offset)


class PreNormStack(nn.Module):
    """A stream entering a repeated pre-norm stack through a fixed multiplier ``scale``."""
    def __init__(self, width, depth, norm, scale, offset):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.blocks = nn.ModuleList(PreNormBlock(width, norm, offset) for _ in range(depth))
        self.down = nn.Linear(width, 8, bias=False)
        self.scale = scale

    def forward(self, x):
        h = self.up(x) * self.scale
        for block in self.blocks:
            h = block(h)
        return self.down(h)


SMALL_STREAMS = {   # a stream entering the stack far below eps = 1e-5, which each block's update lifts to O(1)
    "rms_small_multiplier": (nn.RMSNorm, 1e-4, 0.0, lambda model: (torch.randn(8, 16),)),
    "layer_offset_small_input": (nn.LayerNorm, 1.0, 1.0, lambda model: (torch.randn(2, 16) * 1e-6,)),
}


def _pre_norm_stack(kind):
    norm, scale, offset, example = SMALL_STREAMS[kind]

    def build(width, depth):
        return PreNormStack(width, depth, lambda n: norm(n, eps=1e-5), scale, offset)
    traced = trace(build, example, None, {"x": "BF"}, axes={"width": (32, 64), "depth": (1, 2)},
                   objective=CROSS_ENTROPY)
    return build, example, traced, derive(traced.graph)


@pytest.mark.parametrize("kind", SMALL_STREAMS)
def test_the_module_check_reads_the_stream_entering_a_block_not_leaving_it(kind):
    build, example, traced, d = _pre_norm_stack(kind)
    found = norm_eps_dominance(_declared(build, example, traced, d), seeds=SEEDS)
    assert len(found.margins) == 1 and found.refuted == tuple(found.margins) and not found.confirmed


@pytest.mark.parametrize("depth", [1, 3])
def test_the_recorded_stream_is_each_blocks_input(depth):
    build, example, traced, _ = _pre_norm_stack("rms_small_multiplier")
    model = build(32, depth)
    inputs = example(model)
    recorder = _ModuleRecorder(canonical_graph(model, inputs)[0], traced)
    recorder.run(*inputs)
    entering = []
    for block in model.blocks:
        block.register_forward_pre_hook(lambda module, args: entering.append(args[0]))
    model(*inputs)
    streams = recorder.streams("blocks")
    assert len(streams) == len(entering) == depth
    for got, want in zip(streams, entering):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("depth", [1, 3])
def test_the_graph_check_reads_the_stream_entering_each_block(depth):
    d = _pre_norm_stack("rms_small_multiplier")[3]
    found = norm_eps_dominance(ShippedModel(d, ADAM, base_depth={s: depth for s in roles.blocks(d.graph)},
                                            inputs_are_data=True),
                               seeds=SEEDS)
    assert len(found.margins) == 1 and found.refuted == tuple(found.margins) and not found.confirmed


# ----- break-it pass (#168): confirmations resting on what the shipped model assumes, not on the user's model -----

DENSE_BASE = {"in": 16, "hidden": 32, "out": 8}


def _dense_norm_mlp() -> Graph:
    """x (dense features) -> W_in -> RMSNorm (eps 1e-5) -> W_out: the norm's moment is the data's scale times O(1)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), "norm", eps=1e-5)
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


def _executed_attenuation(shipped: ShippedModel, input_rms: float, seed: int = 0) -> float:
    """The shipped model's norm run on dense inputs of RMS ``input_rms``: the smallest row ratio of its output's mean
    square to the same op's at eps = 0 (1: eps dominated, below 1/2: eps dominates)."""
    from tensor_engine.primitives.norm import _normalise
    from tensor_engine.validate import _model_and_inputs
    d = shipped.derivation
    model, inputs = _model_and_inputs(d.graph, ADAM, dict(shipped.base), {}, batch=shipped.batch, seq=shipped.seq,
                                      seed=seed, base_depth={}, data=None, derivation=d, init_independent_of=())
    model.tape = []
    with torch.no_grad():
        model(None, inputs={name: x * input_rms for name, x in inputs.items()})
    ((op, _, xs, _),) = [entry for entry in model.tape if entry[0].kind == "norm"]
    with_eps = _normalise(op, xs[0], None, model.ctx).pow(2).mean(-1)
    return (with_eps / _normalise(op, xs[0], None, model.ctx, eps=0.0).pow(2).mean(-1)).min().item()


def test_the_shipped_check_does_not_confirm_on_an_undeclared_dense_input_law():
    shipped = ShippedModel(derive_for(_dense_norm_mlp(), ADAM), ADAM, DENSE_BASE, batch=4, seq=4)
    assert _executed_attenuation(shipped, 1.0) > 0.99 and _executed_attenuation(shipped, 1e-3) < 0.5
    assert not norm_eps_dominance(shipped, seeds=SEEDS).confirmed


def test_negative_control_the_module_check_refutes_on_the_users_small_dense_data():
    """The same dense MLP as a user's module, fed its own data of RMS 1e-3: the check reads it and refutes."""
    def build(width):
        return NormMLP(width, lambda n: nn.RMSNorm(n, eps=1e-5))

    def read(scale):
        def example(model):
            return (torch.randn(8, 16) * scale,)
        traced = trace(build, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
        d = derive(traced.graph)
        return norm_eps_dominance(_declared(build, example, traced, d), seeds=SEEDS)
    assert read(1.0).confirmed
    small = read(1e-3)
    assert small.refuted and not small.confirmed


class _ScaledDefaultEps(nn.Module):
    """RMSNorm at torch's default eps (finfo of the input dtype) on an input of RMS ~1e-4 (ms ~1e-8 < float32 eps)."""
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(self.norm(self.up(x) * 1e-4))


@pytest.fixture(scope="module")
def default_eps_case():
    def example(model):
        return (torch.randn(8, 16),)
    traced = trace(_ScaledDefaultEps, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    d = derive(traced.graph)
    return example, traced, d, _module_attenuation(traced, d, example)


def _module_attenuation(traced, d, example) -> float:
    """The user's float32 module at its engine init: the smallest row ratio of the norm's output mean square to the
    same torch norm's at eps = 0."""
    model = _ScaledDefaultEps(traced.bases["width"])
    traced.init_(model, parameterize(d, ADAM), dict(traced.bases))
    with torch.no_grad():
        x = model.up(example(model)[0]) * 1e-4
        out = model.norm(x)
        exact = torch.nn.functional.rms_norm(x, model.norm.normalized_shape, model.norm.weight, 0.0)
    return (out.pow(2).mean(-1) / exact.pow(2).mean(-1)).min().item()


def test_the_shipped_check_reads_a_default_eps_at_the_dtype_the_module_runs(default_eps_case):
    _, _, d, attenuation = default_eps_case
    assert attenuation < 0.5
    assert not norm_eps_dominance(ShippedModel(d, ADAM, batch=8, seq=1), seeds=SEEDS).confirmed
    declared = norm_eps_dominance(ShippedModel(d, ADAM, batch=8, seq=1, inputs_are_data=True), seeds=SEEDS)
    assert declared.refuted and not declared.unmeasured       # the float64 executor reads the module's float32 eps


def test_negative_control_the_module_check_refutes_a_default_eps_the_module_attenuates_at(default_eps_case):
    example, traced, d, attenuation = default_eps_case
    assert attenuation < 0.5
    found = norm_eps_dominance(_declared(_ScaledDefaultEps, example, traced, d), seeds=SEEDS)
    assert found.refuted and not found.confirmed


# ----- break-it pass #168, round 2: `validate.law_free` and `UserModule.inputs_are_data` -----

ID_BASE = {"vocab": 64, "d": 32}


def _centring_stream(eps: float, upstream: bool) -> Graph:
    """ids -> E -> a residual stream whose block reads ``norm(s)`` and also writes ``-mean over positions(s)`` (the
    stream re-centred per sequence); ``upstream``: the centring is done once before the stream instead, so the norm's
    representative upstream holds the mix."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("d", width=1)
    e = g.linear(g.input("tokens", vocab), n, "E")
    if upstream:
        e = g.add(e, g.scale(g.position_reduce(e, "mean", keepdim=True), ONE, "neg", base_factor=-1.0), "centred")
    s = g.stream(e, "s", depth=Mono.of(depth=1))
    s = g.residual(s, g.linear(g.norm(s, "ln", eps=eps), n, "W"), "res")
    if not upstream:
        s = g.residual(s, g.scale(g.position_reduce(s, "mean", keepdim=True), ONE, "neg", base_factor=-1.0), "centre")
    g.loss(g.linear(s, vocab, "U"), CROSS_ENTROPY)
    return g


def _tied_difference(eps: float, vocab: int, mixed: bool) -> Graph:
    """``E[a] - E[b] + 0.1`` (one tied table) -> RMSNorm: rows of ~0.01 wherever b selects a's row; ``mixed``: b is
    not a second input but ``a``'s mean row over positions (a position mix of the ids)."""
    g = Graph()
    v, n = g.dim("vocab"), g.dim("d", width=1)
    ea = g.linear(g.input("a", v), n, "E")
    eb = (g.position_reduce(ea, "mean", keepdim=True) if mixed else
          g.linear(g.input("b", v), n, "E_b", shared="E"))
    x = g.offset(g.add(ea, g.scale(eb, ONE, "neg", base_factor=-1.0), "diff"), "c", value=0.1)
    g.loss(g.linear(g.norm(x, "ln", eps=eps), v, "U"), CROSS_ENTROPY)
    return g


def _ids_attenuation(shipped: ShippedModel, ids: dict, seed: int = 0) -> float:
    """The shipped model run on the given ids (one-hot, per input; the others as drawn): over every execution of op
    ``ln``, the smallest row ratio of its output's mean square to the same op's at eps = 0 (below 1/2: eps
    dominates)."""
    from tensor_engine.primitives.norm import _normalise
    from tensor_engine.validate import _model_and_inputs
    d = shipped.derivation
    (batch, seq), = {tuple(t.shape) for t in ids.values()}
    model, inputs = _model_and_inputs(d.graph, ADAM, dict(shipped.base), {}, batch=batch, seq=seq, seed=seed,
                                      base_depth=dict(shipped.base_depth or {}), data=None, derivation=d,
                                      init_independent_of=())
    model.tape = []
    with torch.no_grad():
        given = {name: torch.nn.functional.one_hot(t, inputs[name].shape[-1]).to(inputs[name].dtype)
                 for name, t in ids.items()}
        model(None, inputs=inputs | given)
    ratios = [(_normalise(op, xs[0], None, model.ctx).pow(2).mean(-1)
               / _normalise(op, xs[0], None, model.ctx, eps=0.0).pow(2).mean(-1)).min().item()
              for op, _, xs, _ in model.tape if op.output.name == "ln"]
    assert ratios
    return min(ratios)


def _near_constant(batch: int, seq: int, vocab: int) -> torch.Tensor:
    """Each sequence one token repeated, its first position another token."""
    ids = torch.randint(0, vocab, (batch, 1), generator=torch.Generator().manual_seed(0)).expand(batch, seq).clone()
    ids[:, 0] = (ids[:, 0] + 1) % vocab
    return ids


def test_law_free_does_not_confirm_a_norm_reading_a_stream_an_earlier_block_mixed():
    shipped = ShippedModel(derive_for(_centring_stream(0.2, upstream=False), ADAM, init_independent_of=("depth",)),
                           ADAM, ID_BASE, {"s": 3}, batch=4, seq=8)
    iid = torch.randint(0, 64, (4, 8), generator=torch.Generator().manual_seed(1))
    assert _ids_attenuation(shipped, {"tokens": iid}) > 0.5
    assert _ids_attenuation(shipped, {"tokens": _near_constant(4, 8, 64)}) < 0.5
    assert not norm_eps_dominance(shipped, seeds=SEEDS).confirmed


def test_negative_control_a_position_mix_upstream_of_the_norm_leaves_it_unmeasured():
    shipped = ShippedModel(derive_for(_centring_stream(0.2, upstream=True), ADAM, init_independent_of=("depth",)),
                           ADAM, ID_BASE, {"s": 3}, batch=4, seq=8)
    assert _ids_attenuation(shipped, {"tokens": _near_constant(4, 8, 64)}) < 0.5
    found = norm_eps_dominance(shipped, seeds=SEEDS)
    assert "ln" in found.unmeasured and "joint law is not declared" in found.unmeasured["ln"] and not found.confirmed


def test_law_free_does_not_confirm_a_norm_reading_two_id_inputs_jointly():
    vocab = 4096                # the independent draws (3 seeds, 32 positions) never put b on a's row
    shipped = ShippedModel(derive_for(_tied_difference(0.1, vocab, mixed=False), ADAM), ADAM,
                           {"vocab": vocab, "d": 32}, batch=4, seq=8)
    a, b = (torch.randint(0, vocab, (4, 8), generator=torch.Generator().manual_seed(k)) for k in (1, 2))
    assert _ids_attenuation(shipped, {"a": a, "b": b}) > 0.5
    assert _ids_attenuation(shipped, {"a": a, "b": a}) < 0.5
    assert not norm_eps_dominance(shipped, seeds=SEEDS).confirmed


def test_negative_control_a_tied_difference_through_a_position_mix_is_unmeasured():
    shipped = ShippedModel(derive_for(_tied_difference(0.1, 64, mixed=True), ADAM), ADAM, ID_BASE, batch=4, seq=8)
    assert _ids_attenuation(shipped, {"a": _near_constant(4, 8, 64)}) < 0.5
    found = norm_eps_dominance(shipped, seeds=SEEDS)
    assert "ln" in found.unmeasured and "joint law is not declared" in found.unmeasured["ln"] and not found.confirmed


def test_a_module_traced_on_a_synthetic_example_is_not_confirmed_by_default():
    def build(width):
        return NormMLP(width, lambda n: nn.RMSNorm(n, eps=1e-5))

    def example(model):
        return (torch.randn(8, 16),)            # a tracing example, not the user's data
    traced = trace(build, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    d = derive(traced.graph)
    model = build(traced.bases["width"])
    traced.init_(model, parameterize(d, ADAM), dict(traced.bases))
    with torch.no_grad():
        x = model.up(torch.randn(8, 16) * 1e-3)             # the user's data, RMS 1e-3
        ratio = model.norm(x).pow(2).mean(-1) / torch.nn.functional.rms_norm(x, (x.shape[-1],), model.norm.weight,
                                                                              0.0).pow(2).mean(-1)
    assert ratio.min().item() < 0.5
    assert not norm_eps_dominance(UserModule(build, example, traced, d, parameterize(d, ADAM)), seeds=SEEDS).confirmed


def _token_minus_position(eps: float) -> Graph:
    """``E[a] - E[pos] + 0.1`` (the position table tied to the token table) -> RMSNorm: rows of ~0.01 wherever a
    token id equals its position."""
    g = Graph()
    v, n = g.dim("vocab"), g.dim("d", width=1)
    ea = g.linear(g.input("a", v), n, "E")
    ep = g.linear(g.input("p", v, encoding="position_index"), n, "E_p", shared="E")
    x = g.offset(g.add(ea, g.scale(ep, ONE, "neg", base_factor=-1.0), "diff"), "c", value=0.1)
    g.loss(g.linear(g.norm(x, "ln", eps=eps), v, "U"), CROSS_ENTROPY)
    return g


def test_law_free_does_not_confirm_a_norm_reading_ids_with_their_positions():
    """A position index is a second input the ids' joint law reaches the norm with: ids equal to their positions put
    eps above every row, which the independent draws never show."""
    vocab = 4096
    shipped = ShippedModel(derive_for(_token_minus_position(0.1), ADAM), ADAM, {"vocab": vocab, "d": 32},
                           batch=4, seq=8)
    iid = torch.randint(0, vocab, (4, 8), generator=torch.Generator().manual_seed(1))
    assert _ids_attenuation(shipped, {"a": iid}) > 0.5
    assert _ids_attenuation(shipped, {"a": torch.arange(8).expand(4, 8).contiguous()}) < 0.5
    found = norm_eps_dominance(shipped, seeds=SEEDS)
    assert "ln" in found.unmeasured and "joint law is not declared" in found.unmeasured["ln"] and not found.confirmed


# ----- P402 executed controls (results/pro_answers/verify/P402.md, item 4): measured width slopes = the derivation's
# exponents, the init diagnostic beside them. GraphModel, float64, SEEDS seeds; slopes gated as `validate.conformance`'s
# (`Check.failure` at the `SMALL_SIZES` allowance plus k se, `validate.off`). -----

WIDTHS = (1, 2, 4, 8)       # width ratios to the base build
P402_EPS = 1e-6


def _scaled_mlp(factor, base_factor: float, kind: str = "rms", clamp: bool = False, eps: float = P402_EPS,
                branch: str | None = None) -> Graph:
    """x -> W_in -> a fixed multiplier ``factor`` (``base_factor`` at the base) -> norm (``eps``, ``branch``) -> W_out,
    its base sizes declared (the engine reads the base moment)."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), factor, "scaled", base_factor=base_factor)
    g.loss(g.linear(g.norm(h, "norm", kind=kind, eps=eps, clamp=clamp, branch=branch), d_out, "W_out"), CROSS_ENTROPY)
    return g


def _base_sizes(d, ratio: float) -> dict:
    graph = d.graph
    shape = Shape({name: dim.base_size for name, dim in graph.dims.items()}, {"width": float(ratio)}, {})
    return {name: shape.size(graph, name) for name in graph.dims}


def _rows(tensors) -> torch.Tensor:
    return torch.cat([t.reshape(-1, t.shape[-1]) for t in tensors])


def _passes(d, op, batch: int, seq: int) -> list[list[tuple]]:
    """Per width ratio, per seed: (x, x grad, y, y grad) of ``op`` (rows over its last axis) in one float64 backward
    pass of the shipped model at that width."""
    from tensor_engine.validate import _backward_pass
    assert [o for o in d.graph.ops if op.inputs[0] in o.inputs] == [op]    # x's gradient is the norm's VJP alone
    out = []
    for ratio in WIDTHS:
        seeds = []
        for seed in range(SEEDS):
            *_, rec, _ = _backward_pass(d.graph, ADAM, _base_sizes(d, 1), {"width": ratio}, batch=batch, seq=seq,
                                       seed=seed, base_depth=d.graph.base_depths, data=None, derivation=d,
                                       init_independent_of=())
            xs, ys = rec[op.inputs[0].name], rec[op.output.name]
            seeds.append((_rows(xs).detach(), _rows([x.grad for x in xs]), _rows(ys).detach(),
                          _rows([y.grad for y in ys])))
        out.append(seeds)
    return out


def _rms(t: torch.Tensor) -> float:
    return t.pow(2).mean().sqrt().item()


def _derived(d, op) -> tuple[float, float]:
    """The derivation's slopes over WIDTHS of ``op``'s output (forward row) and of its VJP gain (its input's gradient
    row less its output's)."""
    from tensor_engine.validate import engine_slope
    grad = {t.name: engine_slope(d.grad[t.name], "width", WIDTHS) for t in (op.inputs[0], op.output)}
    return engine_slope(d.forward[op.output.name], "width", WIDTHS), grad[op.inputs[0].name] - grad[op.output.name]


def _onset(d, op):
    """The (forward, gain) slopes the derivation reads for ``op``, with the onset it records along width asserted: one
    crossover its floor-bound reading holds below, past WIDTHS."""
    onsets = [c for c in d.crossovers.get(("forward", op.output.name), ())
              if c.tensor == op.output.name and c.axis == "width" and c.holds == "below"]
    assert onsets, f"{op.output.name}: no onset recorded along width"
    (onset,) = onsets
    assert onset.crossover is not None and onset.crossover > max(WIDTHS), onset
    return _derived(d, op)


def _slope_failures(op, passes, derived: tuple[float, float]) -> list[str]:
    """`validate.off` of the measured output-RMS and VJP-gain slopes against ``derived``."""
    import numpy as np

    from tensor_engine.validate import SMALL_SIZES, Check, fit, off
    x = np.log(np.array(WIDTHS, dtype=float))
    forward = [[_rms(y) for _, _, y, _ in seeds] for seeds in passes]
    gain = [[_rms(xbar) / _rms(u) for _, xbar, _, u in seeds] for seeds in passes]
    checks = [Check(quantity, op.output.name, engine, f.slope, f.se, SEEDS)
              for quantity, engine, f in (("forward", derived[0], fit(x, forward, 1, varying=False)),
                                          ("gain", derived[1], fit(x, gain, 1, varying=False)))]
    return off(checks, SMALL_SIZES)


def far_values(rule) -> dict:
    """``rule``'s coefficients past its crossovers: the far side's where it differs (`PastCrossover.beyond`), else its
    own."""
    beyond = {name: value for p in rule.past_crossover for name, value in p.beyond}
    return {name: beyond.get(name, getattr(rule, name)) for name in COMPARED}


def _far_rules(d, axis: str, side: str) -> dict:
    """The rules of ``d``'s one regime along ``axis`` on ``side`` (`far_side.chain`)."""
    (regime,) = far_side.chain(d, axis, side).regimes
    return parameterize(regime.derivation, ADAM)


def _continues(rules, far) -> bool:
    """Whether every rule past its crossovers reads the far side's coefficients."""
    return all(far_values(rule) == {name: getattr(far[rule.param], name) for name in COMPARED}
               for rule in rules.values())


def _norm(d, name: str):
    return next(op for op in d.graph.ops if op.output.name == name)


def _diagnostic(d, ratio: float, **kwargs):
    return norm_eps_dominance(ShippedModel(d, ADAM, _base_sizes(d, ratio), batch=4, seq=4, **kwargs), seeds=SEEDS)


def _rms_norm_identity(x, u, eps: float) -> tuple[float, float]:
    """(output RMS, VJP gain) of a unit-gain RMS norm at ``eps`` on rows ``x`` with cotangent ``u``: y = x / D,
    x̄ = (u_⊥ + ρ u_∥) / D, D² = m + eps, ρ = eps / D² (P402 1a, 1g)."""
    m = x.pow(2).mean(-1, keepdim=True)
    D, rho = (m + eps).sqrt(), eps / (m + eps)
    along = (u * x).sum(-1, keepdim=True) / x.pow(2).sum(-1, keepdim=True) * x
    return _rms(x / D), _rms((u - along + rho * along) / D) / _rms(u)


@pytest.mark.parametrize("base_factor", [1e-4, 1.0], ids=["A_below_eps", "A_prime_null"])
def test_p402_a_width_constant_moment_keeps_its_derived_slopes_with_eps_on_either_side(base_factor):
    """A (moment ~1e-8 << eps, order 0): the diagnostic refutes at every width, the slopes are the derived ones, and
    the constants are eps-aware (out RMS √(m/(m+eps)), gain ~1/√(m+eps)), not the eps-free 1 and 1/√m. A′ (multiplier
    1): confirmed, same slopes."""
    d = derive_for(_scaled_mlp(ONE, base_factor), ADAM)
    op = _norm(d, "norm")
    for ratio in WIDTHS:
        found = _diagnostic(d, ratio)
        assert found.confirmed is (base_factor == 1) and set(found.margins) == {"norm"}
        assert all((r < 1) is (base_factor < 1) for r in found.margins["norm"])
    passes = _passes(d, op, batch=4, seq=4)
    assert not _slope_failures(op, passes, _derived(d, op))
    for x, xbar, y, u in (run for seeds in passes for run in seeds):
        out, gain = _rms_norm_identity(x, u, P402_EPS)
        assert _rms(y) == pytest.approx(out, rel=1e-10) and _rms(xbar) / _rms(u) == pytest.approx(gain, rel=1e-10)
        if base_factor < 1:     # the eps-free reading is ~10x off on both
            free = _rms_norm_identity(x, u, 0.0)
            assert free[0] > 5 * out and free[1] > 5 * gain


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_p402_negative_control_b_a_moment_falling_below_eps_takes_its_eps_dominated_slopes(kind):
    """B: a multiplier width^-1 (moment order -2, below eps over WIDTHS): the floor-bound branch, whose output is the
    input over eps^1/2 times the gain. On the shipped graph the gain's multiplier is width^+1, so out RMS slope 0, VJP
    gain slope +1, derived and measured. Fails on the eps-free rule (it reads only the base API: transplantable)."""
    d = derive_for(_scaled_mlp(Mono.of(width=-1), 1e-4, kind=kind), ADAM)
    op = _norm(d, "norm")
    failures = _slope_failures(op, _passes(d, op, batch=4, seq=4), _derived(d, op))
    assert not failures, failures


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_b_reads_its_base_moment_below_eps_on_the_limits_side(kind):
    """B's base moment, 1e-8 over eps 1e-6 (a centred statistic only bounded by the input's), proves the floor-bound
    branch, which a falling moment leaves only below the base build, at 0.1x (moment order -2), and the diagnostic
    refutes at the base build."""
    d = derive_for(_scaled_mlp(Mono.of(width=-1), 1e-4, kind=kind), ADAM)
    op = _norm(d, "norm")
    _, ratio, side = of(op).eps_moment(op, [d.forward["scaled"]], [declared_base(op.inputs[0])])
    assert ratio == pytest.approx(100) and side == (EXACT if kind == "rms" else AT_MOST) and floor_bound(op)
    (onset,) = d.crossovers[("forward", "norm")]
    assert (onset.holds, onset.crossover) == ("above", pytest.approx(0.1))
    assert _diagnostic(d, 1).refuted == ("norm",)       # it reads the base build only, where the multiplier is 1e-4


def test_p402_negative_control_a_double_prime_a_growing_moment_below_a_clamp_reads_its_onset():
    """A″: a clamped L2 norm over the width dim, its norm below eps on all of WIDTHS (moment order +1): the floor-bound
    branch ends where the moment, 32 x 1e-18 at the base, meets eps^2 = 1e-12 (31,250x the base width), and the
    measured slopes (+½, +½) are the branch's before it; past it the eps-free branch changes the gain's coefficients
    only."""
    from tensor_engine.crossover import FLOORED_DIVISOR
    d = derive_for(_scaled_mlp(ONE, 1e-9, kind="l2", clamp=True), ADAM)
    op = _norm(d, "norm")
    (onset,) = [c for c in d.crossovers[("forward", "norm")] if c.claim == FLOORED_DIVISOR and c.tensor == "norm"]
    assert (onset.axis, onset.holds, onset.leading, onset.dropped) == ("width", "below", 0, 1)
    assert onset.crossover == pytest.approx(31250)
    rules = parameterize(d, ADAM)
    assert _continues(rules, _far_rules(d, "width", "past")) and not rules["W_out"].past_crossover
    (past,) = rules["norm"].past_crossover
    assert past.beyond and "eps-free branch of norm" in str(past)
    assert all(_diagnostic(d, ratio).refuted == ("norm",) for ratio in WIDTHS)
    failures = _slope_failures(op, _passes(d, op, batch=4, seq=4), _derived(d, op))
    assert not failures, failures


GDN_BATCH = 16      # sequences per pass: ~4% of position-0 heads below eps leaves no seed without one at the base


def _release_gdn():
    """The release Llama with one `DeltaMixer("gdn")` block (head_dim 8, seq 8), traced and derived along width."""
    from experiments.models.llama import Llama

    def build(**sizes):
        return Llama(depth=1, vocab=64, seq=8, head_dim=8, mixers=("gdn",), **sizes)

    def example(model):
        return (torch.randint(0, 64, (2, 8)),)
    return derive_for(trace(build, example, None, {"idx": "BT"}, axes={"width": (32, 64)},
                            objective=CROSS_ENTROPY).graph, ADAM)


@pytest.mark.slow       # the release model's trace alone takes ~30 s
def test_p402_c_the_release_gdn_output_norm_refutes_the_diagnostic_and_keeps_its_derived_slopes(monkeypatch):
    """C: the mixer's output RMS norm (eps `OUTPUT_NORM_EPS`), read on the declared drawn ids: at every width a share
    of position-0 heads sits below eps, the diagnostic refutes at the base build, confirmed with eps below its
    smallest row moment, while over widths 32-256 its output-RMS and VJP-gain slopes are the derived exponents."""
    from experiments.models.llama import OUTPUT_NORM_EPS
    from tensor_engine.validate import _backward_pass
    d = _release_gdn()
    (op,) = [op for op in d.graph.ops if op.kind == "norm" and op.inputs[0].producer is not None
             and op.inputs[0].producer.kind == "delta_rule"]
    name = op.output.name
    assert op.attrs["eps"] == OUTPUT_NORM_EPS
    for ratio in WIDTHS:        # (batch, position, head, head_dim): position 0's heads, every seed pooled
        heads = torch.cat([_backward_pass(d.graph, ADAM, _base_sizes(d, 1), {"width": ratio}, batch=GDN_BATCH, seq=8,
                                         seed=seed, base_depth=d.graph.base_depths, data=None, derivation=d,
                                         init_independent_of=())[-2][op.inputs[0].name][0][:, 0].detach().flatten(0, 1)
                           for seed in range(SEEDS)])
        share = (heads.pow(2).mean(-1) < OUTPUT_NORM_EPS).double().mean().item()
        assert 0 < share < 0.2, (ratio, share)
    failures = _slope_failures(op, _passes(d, op, batch=GDN_BATCH, seq=8), _derived(d, op))
    assert not failures, failures

    def read(eps):      # the statistic and the executor read the op's eps; its moment lies upstream of it
        monkeypatch.setitem(op.attrs, "eps", eps)
        return norm_eps_dominance(ShippedModel(d, ADAM, batch=GDN_BATCH, seq=8, inputs_are_data=True), seeds=SEEDS)
    null, below, above = _bracket(read, OUTPUT_NORM_EPS, [name])
    assert null.refuted == (name,) and all(r < 1 for r in null.margins[name]) and not null.unmeasured
    assert below.confirmed and above.refuted == (name,)


# ----- the branch statement and its check (`assumptions.floor_branch`, `validate.floor_branch`) -----

BRANCH = "floored divisor base branch"


def _branch(d):
    return [s for s in d.stated if s.name == BRANCH]


def _at_scale(shipped: ShippedModel, factor: float) -> Replayed:
    """``shipped`` with every recorded input of its ops scaled by ``factor``: the data, or a tuned base constant, off
    the unit value the branch is read at."""
    def executions(ops, seed):
        return {op: [([x * factor for x in xs], w, ctx) for xs, w, ctx in found]
                for op, found in shipped.executions(ops, seed).items()}
    return Replayed(shipped.derivation, executions)


@pytest.mark.parametrize("factor, base_factor, kind, clamp, bound, moved", [
    (Mono.of(width=-1), 1e-4, "rms", False, True, 1e3),     # B: floor-bound as built, above its floor at data x1e3
    (Mono.of(width=-1), 1e-4, "layer", False, True, 1e3),   # its centred statistic, bounded by the input's
    (ONE, 1e-9, "l2", True, True, 1e6),                     # A'': likewise under a clamp
    (ONE, 1.0, "l2", True, False, 1e-8),                    # a clamped l2 norm above its floor, below it at data x1e-8
    (Mono.of(width=-1), 1.0, "rms", False, False, 1e-8),    # the eps-free branch of B's graph
], ids=["B", "B_centred", "A''", "clamped_eps_free", "eps_free"])
def test_the_branch_is_stated_where_it_sets_exponents_and_its_check_refutes_a_base_on_the_other_side(
        factor, base_factor, kind, clamp, bound, moved):
    """A moment moving along width: the side of the floor its base value is read on is stated (the unit base constants
    it rests on named), confirmed by its check as built and refuted where the executed rows sit on the other side."""
    from tensor_engine.validate import floor_branch
    d = derive_for(_scaled_mlp(factor, base_factor, kind, clamp), ADAM)
    (stated,) = _branch(d)
    assert stated.rung is Rung.CHECKABLE and floor_bound(_norm(d, "norm")) is bound
    assert ("at most" in stated.statement) is bound and "scaled: " in stated.statement
    shipped = ShippedModel(d, ADAM, _base_sizes(d, 1), batch=4, seq=4)
    built = floor_branch(shipped, seeds=SEEDS)
    assert built.confirmed and set(built.margins) == {"norm"}
    off_side = floor_branch(_at_scale(shipped, moved), seeds=SEEDS)
    assert off_side.refuted == ("norm",) and all(margin < 1 for margin in off_side.margins["norm"])


@pytest.mark.parametrize("base_factor", [1.0, 1e-4], ids=["above", "below"])
def test_no_branch_is_stated_where_both_share_their_exponents(base_factor):
    """A moment of order 0 on every axis: either branch gives the same exponents, so nothing rests on the choice and
    the check reads no op."""
    from tensor_engine.validate import floor_branch
    d = derive_for(_scaled_mlp(ONE, base_factor), ADAM)
    assert not _branch(d)
    found = floor_branch(ShippedModel(d, ADAM, _base_sizes(d, 1), batch=4, seq=4), seeds=SEEDS)
    assert not found.margins and not found.unmeasured


def test_a_floor_bound_norms_gain_reads_the_attenuated_entries():
    """B with its trainable gain: the gain multiplies normalised entries of scale m^1/2 / eps^1/2, so its gradient and
    its update's change of the output carry that factor; the measured slopes are the derived ones."""
    from tensor_engine.validate import SMALL_SIZES, conformance, off
    graph = _scaled_mlp(Mono.of(width=-1), 1e-4)
    d = derive_for(graph, ADAM)
    assert d.params["norm"].grad == d.grad["norm"] + d.forward["scaled"]
    base = {name: dim.base_size for name, dim in graph.dims.items()}
    checks = [c for c in conformance(graph, ADAM, "width", WIDTHS, base=base, seeds=2 * SEEDS)
              if (c.quantity, c.name) in {("param", "norm"), ("delta", "norm")}]
    assert len(checks) == 2 and not off(checks, SMALL_SIZES)


# ----- the rows a branch change reaches, and the base value the branch is read from (`declared_base`) -----

def _conformance(graph, widths, seeds: int, optimizer=ADAM):
    from tensor_engine.validate import conformance
    base = {name: dim.base_size for name, dim in graph.dims.items()}
    return {(c.quantity, c.name): c for c in conformance(graph, optimizer, "width", widths, base=base, seeds=seeds)}


# rows read off others (a class's step, decay, own change or update off delta rows, a damped eps off a gradient
# row): they follow the rows they read
DERIVED_ROWS = ("own", "step", "decay", "damped", "update")


def test_past_a_floored_divisors_crossover_every_row_resting_on_it_is_not_derived():
    """B on its eps-free branch (base moment 1e-2 over eps 1e-6: it ends at 100x the base width). Below it every
    row's measured slope is the derived one; past it the rows resting on the divisor (`solve.rests_on`: forward and
    change, and the gradient and parameter rows its backward reaches) are reported across the crossover, the measured
    input gradient off its eps-free exponent, and the other rows still pass."""
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.validate import SMALL_SIZES, engine_slope, off
    graph = _scaled_mlp(Mono.of(width=-1), 1e-1)
    d = derive_for(graph, ADAM)
    resting = {key for key, found in d.crossovers.items() if any(c.claim == FLOORED_DIVISOR for c in found)}
    assert all(c.crossover == pytest.approx(100) and c.holds == "below"
               for key in resting for c in d.crossovers[key] if c.claim == FLOORED_DIVISOR)
    assert resting >= {("forward", "norm"), ("delta", "norm"), ("grad", "scaled"), ("grad", "W_in"),
                       ("param", "W_in"), ("param", "norm")}
    assert not resting & {("forward", "scaled"), ("forward", "W_in"), ("grad", "W_out")}
    below = _conformance(graph, WIDTHS, 2 * SEEDS)
    assert not off(list(below.values()), SMALL_SIZES)
    past_widths = (256, 512, 1024)
    past = _conformance(graph, past_widths, SEEDS)
    undetermined = {key for key, c in past.items() if c.undetermined is not None}
    derived = {key for key in undetermined if key[0] in DERIVED_ROWS}
    assert undetermined - derived == resting & past.keys()
    assert all(FLOORED_DIVISOR in past[key].undetermined for key in undetermined)
    assert not off([c for c in past.values() if c.undetermined is None], SMALL_SIZES)
    eps_free = engine_slope(d.grad["W_in"], "width", past_widths)
    assert abs(past["grad", "W_in"].measured - eps_free) > 3 * SMALL_SIZES


@pytest.mark.parametrize("optimizer", [SGD, ADAM, LION], ids=lambda o: o.name)
def test_a_step_sized_by_its_gradient_carries_the_divisors_crossover_to_its_change_rows(optimizer):
    """The same B: `W_in`'s gradient rests on the divisor, so the change rows its step feeds rest on it exactly where a
    coefficient of the step is read from the gradient's scale (`solve.gradient_coefficients`: SGD's lr, Adam's eps;
    none of Lion's). Past the crossover the measured change is off its derived exponent where the lr is one, and no
    row still derived is off; below it every row is derived and passes."""
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.param_geometry import param_geometry
    from tensor_engine.solve import gradient_coefficients
    from tensor_engine.validate import SMALL_SIZES, engine_slope, off
    graph = _scaled_mlp(Mono.of(width=-1), 1e-1)
    d = derive_for(graph, optimizer)
    read = set(gradient_coefficients(d, optimizer, param_geometry(d.graph), "W_in"))
    resting = {key for key, found in d.crossovers.items() if any(c.claim == FLOORED_DIVISOR for c in found)}
    assert ("param", "W_in") in resting
    assert ({("delta", "W_in"), ("delta", "scaled")} <= resting) is bool(read)
    assert read or not resting & {("delta", "W_in"), ("delta", "scaled")}
    assert not off(list(_conformance(graph, WIDTHS, 2 * SEEDS, optimizer).values()), SMALL_SIZES)
    past_widths = (256, 512, 1024)
    past = _conformance(graph, past_widths, SEEDS, optimizer)
    undetermined = {key for key, c in past.items() if c.undetermined is not None}
    assert undetermined - {key for key in undetermined if key[0] in DERIVED_ROWS} == resting & past.keys()
    assert not off([c for c in past.values() if c.undetermined is None], SMALL_SIZES)
    moved = abs(past["delta", "W_in"].measured - engine_slope(d.delta["W_in"], "width", past_widths)) > 3 * SMALL_SIZES
    assert moved is ("lr" in read)


def _through(mid, eps: float) -> Graph:
    """x -> W_in -> ``mid`` -> an RMS norm at ``eps`` -> W_out, its base sizes declared."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = mid(g, g.linear(g.input("x", d_in), n, "W_in"), n)
    g.loss(g.linear(g.norm(h, "norm", eps=eps), d_out, "W_out"), CROSS_ENTROPY)
    return g


def _unit_l2(g, x, n):
    return g.norm(x, "mid", kind="l2", eps=0.0, gain=False)


# what feeds the norm -> whether its rule gives its output's base value (`BaseValue`)
FEEDS = {
    "unit_l2": (_unit_l2, True),                                                        # entries size^-1/2
    "floor_bound_norm": (lambda g, x, n: g.norm(x, "mid", eps=100.0, gain=False), True),    # (m / (m + eps))^1/2
    "gain": (lambda g, x, n: g.gain(x, "mid", ()), True),
    "softmax": (lambda g, x, n: g.feature_softmax(x, n, "mid"), False),                 # 1 / n
    "relu": (lambda g, x, n: g.act(x, "relu", name="mid"), True),                    # (E y^2 / 2)^1/2
    "gelu": (lambda g, x, n: g.act(x, "gelu", name="mid"), False),
    "product": (lambda g, x, n: g.mul(g.scale(x, ONE, "a", base_factor=1e-2),
                                      g.scale(x, ONE, "b", base_factor=1e-2), "mid"), False),
}


@pytest.mark.parametrize("feed", FEEDS)
def test_a_declared_base_value_is_the_executed_rms_or_not_derived(feed):
    """`declared_base` holds a value only through ops whose rule gives it, and it is then the RMS the base build
    executes; elsewhere it is not derived and the norm's moment has no known ratio to its eps."""
    build, derived = FEEDS[feed]
    d = derive_for(_through(build, 1e-2), ADAM)
    op = _norm(d, "norm")
    base = declared_base(op.inputs[0])
    assert (base is not None) is derived
    assert (of(op).eps_moment(op, [d.forward["mid"]], [base])[2] != UNIT) is derived
    if derived:
        assert base.side == (AT_MOST if feed == "floor_bound_norm" else EXACT)     # a floored norm's: Jensen's bound
        assert _within(base, _executed_squares(d, "mid"))      # a mean over draws: one has 32 features


def test_a_tied_use_reads_its_draw_afresh_unless_its_inputs_read_a_use_of_it():
    """`fresh_use`: a tied parameter's uses whose inputs no use of it computes (parallel uses, a tied embedding) read a
    fresh draw, and a lookup's then has its base value; a use reading one (the tied unembedding, W on a detached W^T c)
    or a depth-tied one (its later layers) does not."""
    uses = {op.output.name: op for op in tied_roundtrip().ops if op.param is not None}
    assert {name for name in ("W", "Wt", "Wf") if fresh_use(uses[name])} == {"W", "Wt"}
    assert declared_base(uses["Wt"].output) is None         # drawn at W's gain, its code side's base size undeclared
    d = derive_for(deep_transformer(tied=True), ADAM)
    g = d.graph
    ops = {op.output.name: op for op in g.ops if op.param is not None}
    embed, unembed = ops["embed"], next(op for op in g.ops if op.param is ops["embed"].param and op is not ops["embed"])
    assert fresh_use(embed) and not fresh_use(unembed)
    base = declared_base(embed.output, g)
    assert base == Base(abs(embed.attrs.get("base_factor", 1.0)), EXACT, centred=frozenset(embed.output.dims))
    assert _within(base, _executed_squares(d, "embed", {"stream": 2}))      # a selected column's 1, as executed
    g = deep_transformer(tied=True)
    w_o = next(op for op in g.ops if op.param is not None and op.param.name == "W_o")
    assert fresh_use(w_o)
    g.tie_depth("W_o")
    assert w_o.param.tied and not fresh_use(w_o)


def test_a_tied_read_summed_over_its_draws_dims_has_its_base_value_with_their_base_size_undeclared():
    """W read by two dense inputs over the same dim, whose base size is undeclared: the second read sums over the dims
    its entries are drawn at (`Param.init_use`), so it reads them at that use's gain whatever the size: its base value
    is the first read's. Read transposed, over the other dim, it has none."""
    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", base_size=8)
    first, second = (g.linear(g.input(f"x{i}", a, encoding="dense"), b, name, shared=shared)
                     for i, (name, shared) in enumerate((("W", None), ("W2", "W"))))
    across = g.linear(g.input("y", b, encoding="dense"), a, "Wt", shared="W")
    g.loss(g.add(g.add(first, second, "s"), g.linear(across, b, "R"), "logits"), CROSS_ENTROPY)
    assert declared_base(second) == declared_base(first) is not None and declared_base(across) is None


def _stream_and_outside(tied: bool) -> Graph:
    """W in a stream's block and, outside it, a read of the stream start: shared with W (``tied``) or its own."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in, encoding="dense"), n, "U"), "stream", depth=Mono.of(depth=1))
    r = g.residual(h, g.linear(g.norm(h, "ln", gain=False), n, "W"), "res", scale=Mono.of(depth=-1))
    side = g.linear(h, n, "Wo", shared="W" if tied else None)
    g.loss(g.linear(g.add(r, side, "sum"), d_out, "v"), CROSS_ENTROPY)
    return g


def test_a_tied_read_of_a_stream_is_not_fresh():
    """The stream start a read outside the block takes holds the last layer's output, which the block's use of the
    shared W computes (a back-edge no producer records): the read is not fresh, nor W's own in-block one; untied,
    both are."""
    for tied in (True, False):
        g = _stream_and_outside(tied)
        ops = {op.output.name: op for op in g.ops}
        assert [op.output.name for op in roles.blocks(g)["stream"].ops if op.param is not None] == ["W"]
        assert (fresh_use(ops["Wo"]), fresh_use(ops["W"])) == (not tied, not tied)


def _parallel_reads(code: int, reaching: bool = True) -> Graph:
    """A dense W (64 -> ``code``) and its transpose reading an independent dense input, RMS-normed at eps 0.25; W's
    own read added to the logits (``reaching``) or left off the loss path."""
    g = Graph()
    a, b = g.dim("a", base_size=64, width=1), g.dim("b", base_size=code)
    z = g.linear(g.input("x1", a, encoding="dense"), b, "W")
    zt = g.linear(g.input("x2", b, encoding="dense"), a, "Wt", shared="W")
    out = g.linear(g.norm(zt, "ln", kind="rms", eps=0.25, gain=False), b, "R")
    g.loss(g.add(out, z, "logits") if reaching else out, CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("code", [4, 64])
def test_a_fresh_tied_read_has_a_base_value_only_at_its_initialising_uses_gain(code):
    """W (64 -> code) is drawn at its first use's gain 1/8, so the parallel transposed read of unit-RMS data executes at
    RMS sqrt(code / 64) under the default gauge (1 under a unit one): a base value 1 holds only for code = 64. At code
    4 it is not derived, and the norm's eps (0.25 against a mean square 1/16) is not read as exceeded."""
    d = derive_for(_parallel_reads(code), ADAM)
    t = d.graph.ops[[op.output.name for op in d.graph.ops].index("Wt")]
    norm = next(op for op in d.graph.ops if t.output in op.inputs)
    base = declared_base(t.output, d.graph)
    executed, band = _rms_band(_executed_squares(d, "Wt"), 2)
    assert abs(executed - math.sqrt(code / 64)) <= band                     # the stored entries' gain, read through Wt
    found = of(norm).eps_moment(norm, [ONE], [base])
    if code == 64:
        assert base == Base(1.0, EXACT, centred=frozenset(t.output.dims)) and _within(base, _executed_squares(d, "Wt"))
        assert above_floor(found) and not floor_bound(norm)
    else:
        assert base is None and found[2] == UNIT and not above_floor(found) and not floor_bound(norm)


@pytest.mark.parametrize("code", [4, 64])
@pytest.mark.parametrize("variant", ["reordered", "pruned"])
def test_a_tied_weight_is_drawn_and_derived_at_its_first_built_use(code, variant):
    """W's entries are drawn at its first built read (`Param.init_use`) after `Graph.reaching` drops that read from the
    derived graph: the source graph and the derived one execute the transpose at the same RMS sqrt(code / 64), the one
    its base value is derived at. A topological reorder putting the transpose first (``reordered``, derived on the
    graph itself) is the control."""
    g = _parallel_reads(code, reaching=variant == "reordered")
    if variant == "reordered":
        g.ops[:2] = g.ops[1::-1]
    d = derive_for(g, ADAM)
    assert (d.graph is g) is (variant == "reordered") and d.graph.params["W"].init_use.output.name == "W"
    t = next(op for op in d.graph.ops if op.output.name == "Wt")
    base = declared_base(t.output, d.graph)
    assert base == (Base(1.0, EXACT, centred=frozenset(t.output.dims)) if code == 64 else None)
    for graph in (g, d.graph):
        executed, band = _rms_band(_executed_squares(d, "Wt", graph=graph), 4)
        assert abs(executed - math.sqrt(code / 64)) <= band
    shape, rules = Shape(_base_sizes(d, 1), {"width": 1.0}, {}), parameterize(d, ADAM)
    unit = [GraphModel(graph, d, rules, shape, unit=True).multiplier("W") for graph in (g, d.graph)]
    assert unit[0] == unit[1]       # the unit gauge's multiplier at W's first built use, kept outside the graph


BAND_SEEDS = 16      # draws per executed RMS


def _executed_squares(d, name: str, base_depth=None, graph=None) -> list[float]:
    """Per seed, ``name``'s mean square in one float64 backward pass of the shipped base build of ``graph`` (default
    the derived one; BAND_SEEDS draws)."""
    from tensor_engine.validate import _backward_pass
    return [_rms(_rows(_backward_pass(graph or d.graph, ADAM, _base_sizes(d, 1), {"width": 1}, batch=4, seq=4,
                                      seed=seed, base_depth=base_depth or {}, data=None, derivation=d,
                                      init_independent_of=())[-2][name])
                 .detach()) ** 2 for seed in range(BAND_SEEDS)]


def _rms_band(squares: list[float], tests: int) -> tuple[float, float]:
    """(the RMS of the draws' mean square, its band): `bands.mean` of the mean square over the draws (``tests`` bands
    in the test), through d sqrt(m) = dm / 2 sqrt(m), and at least the RMS's round-off where the draws agree."""
    mean = statistics.fmean(squares)
    return math.sqrt(mean), max(bands.mean(squares, tests) / (2 * math.sqrt(mean)), 1e-12 * math.sqrt(mean))


def _within(base, squares: list[float], tests: int = 1) -> bool:
    """The executed RMS of ``squares`` against ``base``: equal within its band (`EXACT`), at most it (`AT_MOST`, the
    two-sided band read one-sided: conservative)."""
    executed, band = _rms_band(squares, tests)
    return executed <= base.value + band if base.side == AT_MOST else abs(executed - base.value) <= band

def _ids_through(direct: bool, vocab: int | None = 1024) -> Graph:
    """One-hot ids read by a lookup (``direct``) or, through a fixed multiplier 1, by a dense map; then a multiplier
    width^-1 and a norm at eps 0.02."""
    g = Graph()
    v, n, o = g.dim("vocab", base_size=vocab), g.dim("d", base_size=32, width=1), g.dim("out", base_size=8)
    x = g.input("tokens", v)
    h = g.scale(g.linear(x if direct else g.scale(x, ONE, "ids"), n, "W"), Mono.of(width=-1), "s")
    g.loss(g.linear(g.norm(h, "norm", eps=0.02, gain=False), o, "U"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("direct", [True, False], ids=["lookup", "dense_read"])
def test_a_graph_inputs_base_value_is_its_encodings(direct):
    """A lookup's row has RMS 1. One-hot ids a dense map reads have RMS vocab^-1/2, and so has the map's output: below
    eps 0.02, the floor-bound branch, whose derived slopes are the measured ones. Without a declared vocab size that
    value is not derived."""
    d = derive_for(_ids_through(direct), ADAM)
    op = _norm(d, "norm")
    base = declared_base(op.inputs[0])
    assert base[:2] == (pytest.approx(1.0 if direct else 1024 ** -0.5), EXACT) and floor_bound(op) is not direct
    assert _within(base, _executed_squares(d, op.inputs[0].name))
    if not direct:      # the lookup's eps-free branch ends inside WIDTHS
        assert not _slope_failures(op, _passes(d, op, batch=4, seq=4), _derived(d, op))
    assert (declared_base(_ids_through(direct, vocab=None).tensors["s"]) is None) is not direct


@pytest.mark.parametrize("kind, clamp, head, at_mean", [
    ("rms", False, 1, 0.5 ** 0.5), ("rms", False, 2, 0.5 ** 0.5), ("l2", True, 1, 1.0)],
    ids=["rms_1", "rms_2", "clamped_l2"])
def test_a_floored_norm_over_a_fixed_entry_count_has_no_base_value(kind, clamp, head, at_mean):
    """A norm at eps 1 over ``head`` entries of unit rows: the row moment fluctuates at order 1 and m / D^2 is concave,
    so the executed RMS is below ``at_mean``, its value at E m. The base value is not derived, and the next norm reads
    its ratio to its eps at the unit reading only."""
    from tensor_engine.validate import _backward_pass
    g = Graph()
    vocab, heads, per = g.dim("vocab", base_size=64), g.dim("heads", base_size=32, width=1), g.dim("h", base_size=head)
    a = g.norm(g.linear(g.input("tokens", vocab), (heads, per), "E"), "a", over=(per,), kind=kind, eps=1.0,
               clamp=clamp, gain=False)
    g.loss(g.linear(g.norm(a, "b", eps=0.42, gain=False), g.dim("out", base_size=8), "U"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    b = _norm(d, "b")
    assert declared_base(a) is None and of(b).eps_moment(b, [d.forward["a"]], [declared_base(a)])[2] == UNIT
    for seed in range(SEEDS):
        *_, rec, _ = _backward_pass(d.graph, ADAM, _base_sizes(d, 1), {"width": 1}, batch=4, seq=4, seed=seed,
                                   base_depth={}, data=None, derivation=d, init_independent_of=())
        assert _rms(torch.cat([t.detach().flatten() for t in rec["a"]])) < 0.95 * at_mean


def test_a_default_eps_branch_is_neither_confirmed_nor_compared_in_another_dtype():
    """A default eps is the traced dtype's machine eps (float32: the base moment 1e-10 is below it, the floor-bound
    branch, stated with that eps). A float32 run is on that branch: every row's slope is the derived one. A float64
    run executes eps 2.2e-16, far below the moment: the branch check reads nothing and names the mismatch, and
    conformance reports the rows resting on the norm as not derived (its measured output slope off the derived one)."""
    from tensor_engine.validate import SMALL_SIZES, floor_branch, off
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1), "scaled", base_factor=1e-5)
    eps = torch.finfo(torch.float32).eps
    g.loss(g.linear(g.norm(h, "norm", eps=eps, default_eps=True), d_out, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    (stated,) = _branch(d)
    assert floor_bound(_norm(d, "norm")) and f"default epsilon at the traced dtype ({eps:g})" in stated.statement
    found = floor_branch(ShippedModel(d, ADAM, _base_sizes(d, 1), batch=4, seq=4), seeds=SEEDS)      # float64
    assert not found.confirmed and not found.margins and "torch.float64" in found.unmeasured["norm"]
    assert torch.get_default_dtype() == torch.float32
    traced = _conformance(g, WIDTHS, 2 * SEEDS)
    assert all(c.undetermined is None for c in traced.values()) and not off(list(traced.values()), SMALL_SIZES)
    torch.set_default_dtype(torch.float64)
    try:
        other = _conformance(g, WIDTHS, SEEDS)
    finally:
        torch.set_default_dtype(torch.float32)
    resting = {key for key, c in other.items() if c.undetermined is not None}
    assert resting >= {("forward", "norm"), ("delta", "norm"), ("grad", "scaled"), ("param", "W_in")}
    assert ("forward", "scaled") not in resting
    # a step sized by its gradient (`Derivation.gradient_sized`) carries the mismatch on to its change rows
    assert ({("delta", "scaled"), ("delta", "W_in")} <= resting) is ("W_in" in d.gradient_sized)
    assert all("torch.float64" in other[key].undetermined for key in resting)
    assert abs(other["forward", "norm"].measured - traced["forward", "norm"].engine) > 3 * SMALL_SIZES
    assert not off([c for c in other.values() if c.undetermined is None], SMALL_SIZES)


@pytest.mark.parametrize("eps", [1e-2, 5e-2], ids=["eps_free", "floor_bound"])
def test_a_norm_after_a_unit_l2_norm_reads_its_branch_at_the_unit_vectors_entries(eps):
    """A unit-l2 vector over 32 entries has moment 1/32, falling as the width: above eps 1e-2 (the eps-free branch,
    ending at 3.125x the base width), below 5e-2 (floor-bound, the measured slopes the derived ones, left below 0.625x).
    The branch check confirms each."""
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.validate import SMALL_SIZES, floor_branch, off
    graph = _through(_unit_l2, eps)
    d = derive_for(graph, ADAM)
    bound = eps * 32 >= 1
    assert floor_bound(_norm(d, "norm")) is bound
    assert floor_branch(ShippedModel(d, ADAM, _base_sizes(d, 1), batch=4, seq=4), seeds=SEEDS).confirmed
    ends = [c.crossover for c in d.crossovers.get(("forward", "norm"), ()) if c.claim == FLOORED_DIVISOR]
    assert ends == [pytest.approx(1 / (32 * eps))]
    if bound:
        assert not off(list(_conformance(graph, WIDTHS, 2 * SEEDS).values()), SMALL_SIZES)


def _small_start_stream() -> Graph:
    """A stream started at 1e-4 width^-1 whose blocks write a pre-normed branch at width^-1."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=64), g.dim("d", base_size=32, width=1)
    x = g.scale(g.linear(g.input("tokens", vocab), n, "embed"), Mono.of(width=-1), "start", base_factor=1e-4)
    s = g.stream(x, "s", depth=ONE)
    write = g.scale(g.linear(g.norm(s, "pre", eps=P402_EPS, gain=False), n, "W"), Mono.of(width=-1), "write")
    g.loss(g.linear(g.residual(s, write, "res", scale=ONE), vocab, "U"), CROSS_ENTROPY)
    return g


def test_a_streams_base_value_is_only_bounded_below_by_its_starts():
    """Past block 0 the pre-norm reads the writes (moment ~1, not the start's 1e-8): the stream's base value is only
    at least its start's (centred writes), so the norm's eps-free end is placed from that lower bound, below the base
    build (every field resting on it undetermined at any larger width), and over blocks 1-3 its measured output slope
    is the derived one. A normalised residual's moment (it reads the write and the step) is not derived."""
    import numpy as np

    from tensor_engine.crossover import FLOORED_DIVISOR, UNIT_CROSSOVER_CONSTANT
    from tensor_engine.validate import SMALL_SIZES, Check, _backward_pass, engine_slope, fit, off
    d = derive_for(_small_start_stream(), ADAM, init_independent_of=("depth",))
    op = _norm(d, "pre")
    assert declared_base(op.inputs[0]) is None and not floor_bound(op)
    assert declared_base(op.inputs[0], d.graph)[:2] == (pytest.approx(1e-4), AT_LEAST)
    (end,) = [c for c in d.crossovers["forward", "pre"] if c.tensor == "pre"]
    assert end.claim == FLOORED_DIVISOR and end.holds == "below" and end.unit == ("the moment's base value",)
    assert end.crossover < 1 and UNIT_CROSSOVER_CONSTANT in end.stated
    resting = [[p for p in rule.past_crossover if p.tensor == "pre"] for rule in parameterize(d, ADAM).values()]
    assert any(resting) and all(crossings(found, {"width": 2})[0] for found in resting if found)
    (branch,) = _branch(d)
    assert "is above its epsilon" in branch.statement and "s: at least 0.0001" in branch.statement
    rms = [[_rms(_rows(_backward_pass(
        d.graph, ADAM, _base_sizes(d, 1), {"width": ratio}, batch=4, seq=4, seed=seed, base_depth={"s": 4}, data=None,
        derivation=d, init_independent_of=("depth",))[-2]["pre"][1:]).detach()) for seed in range(SEEDS)]
        for ratio in WIDTHS]
    f = fit(np.log(np.array(WIDTHS, dtype=float)), rms, 1, varying=False)
    assert not off([Check("forward", "pre", engine_slope(d.forward["pre"], "width", WIDTHS), f.slope, f.se, SEEDS)],
                   SMALL_SIZES)
    renormalised = next(op for op in deep_transformer(stream="normalized").ops if op.kind == "residual")
    assert of(renormalised).eps_moment(renormalised, [ONE, ONE], [None, None])[2] == UNIT
    assert not floor_bound(renormalised)


def test_a_divisor_after_one_that_crosses_is_placed_no_later_than_it_under_the_upstream_premise():
    """Two floored norms, each after a multiplier width^-1, the first above eps at the base (break-it (a): the second's
    own reading put its end at 1e3, the true one ~1e6). The first's output base value is an upper bound (Jensen): it
    places the second's end only under `upstream floored rows above eps`, and no later than the first's own
    crossover, past which the second's moment moves at another order. With the first unfloored (an exact base value,
    no crossover) the second's end is its own, resting on nothing."""
    from tensor_engine.crossover import FLOORED_DIVISOR

    def stacked(first_eps):
        g = Graph()
        d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
        h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1), "s1")
        h = g.scale(g.norm(h, "n1", eps=first_eps, gain=False), Mono.of(width=-1), "s2", base_factor=10.0)
        g.loss(g.linear(g.norm(h, "n2", eps=P402_EPS, gain=False), d_out, "W_out"), CROSS_ENTROPY)
        return derive_for(g, ADAM)

    def located(d, name):
        return [(c.crossover, [s.name for s in c.under]) for c in d.crossovers[("forward", name)]
                if c.claim == FLOORED_DIVISOR and c.tensor == name]
    ((first, _),) = located(stacked(P402_EPS), "n1")
    ((alone, rests),) = located(stacked(0.0), "n2")
    assert alone > first and not rests
    assert located(stacked(P402_EPS), "n2") == [(pytest.approx(first), ["upstream floored rows above eps"])]


def test_a_floored_norms_base_value_bounds_a_row_moment_that_does_not_concentrate():
    """One looked-up coordinate Z mapped to a wide row: the row moment tends to Z^2, so a norm at eps 1 executes
    E[Z^2 / (1 + Z^2)] ~ 0.34 in mean square, below the 1/2 its base value reads at E m: the value is an upper bound
    (`AT_MOST`), not the executed RMS (64 seeds: the mean square's standard error ~0.04)."""
    from tensor_engine.validate import _backward_pass
    g = Graph()
    one, n, d_out = g.dim("one", base_size=1), g.dim("hidden", base_size=512, width=1), g.dim("out", base_size=8)
    z = g.linear(g.input("tokens", one), g.dim("z", base_size=1), "E")
    g.loss(g.linear(g.norm(g.linear(z, n, "W"), "norm", eps=1.0, gain=False), d_out, "U"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    base = declared_base(d.graph.tensors["norm"])
    assert base.side == AT_MOST and base.value == pytest.approx(0.5 ** 0.5, rel=1e-12)
    squares = [_rms(_rows(_backward_pass(d.graph, ADAM, _base_sizes(d, 1), {"width": 1}, batch=4, seq=4, seed=seed,
                                        base_depth={}, data=None, derivation=d, init_independent_of=())[-2]["norm"])
                    .detach()) ** 2 for seed in range(64)]       # each seed one draw of Z: its law over seeds
    assert sum(squares) / len(squares) < 0.8 * base.value ** 2
    assert _within(base, squares, 2) and not _within(base._replace(side=EXACT), squares, 2)    # it fires on the gap


def test_every_coefficient_the_far_side_changes_reports_it_and_the_json_keeps_it():
    """B above its floor at the base (crossover 100x): a rule whose coefficients the far side changes names the axis,
    the ratio and the far side's coefficients, gating no undetermined field; one it leaves alone names nothing (W_out's
    init as with eps 0, on both sides); the JSON keeps them."""
    import json

    from tensor_engine.rules_data import export_rules, load_rules
    graph = _scaled_mlp(Mono.of(width=-1), 1e-1)
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    assert _continues(rules, _far_rules(d, "width", "past"))
    assert rules["norm"].past_crossover and not rules["W_in"].past_crossover and not rules["W_out"].past_crossover
    for c in rules["norm"].past_crossover:
        assert (c.tensor, c.axis, c.fields, c.why) == ("norm", "width", (), None) and c.at == pytest.approx(100)
        assert "past crossover at width ~100x: eps-dominated branch of norm" in str(c)
    free = parameterize(derive_for(_scaled_mlp(Mono.of(width=-1), 1e-1, eps=0.0), ADAM), ADAM)
    assert not any(rule.past_crossover for rule in free.values()) and free["W_out"].init_std == rules["W_out"].init_std
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})))
    assert load_rules(data).rules["norm"].past_crossover == rules["norm"].past_crossover


@pytest.mark.parametrize("side, bounded", [(EXACT, True), (AT_MOST, True), (AT_LEAST, False), (UNIT, False)])
def test_a_floored_norms_base_value_is_an_upper_bound_only_from_an_input_bounded_above(side, bounded):
    """Its output's moment rises with its input's: an input value exact or an upper bound gives an upper bound; one
    bounded from below only, or on no side, gives none."""
    from tensor_engine.primitives.base import Base
    d = derive_for(_scaled_mlp(ONE, 1.0), ADAM)
    op = _norm(d, "norm")
    found = of(op).base_value(op, [Base(1.0, side)], d.graph)
    assert (found is not None and found.side == AT_MOST) is bounded and (found is None) is not bounded


def _onset_l2(base_size):
    """Break-it A1: x -> W_in -> W_mid -> a multiplier width (1e-4 at the base) -> an L2 norm over the width at eps
    1e-6 (moment order +1, 3.7e-7 at the base build) -> W_out; ``base_size``: the width's declared base size."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1, base_size=base_size), g.dim("out")
    h = g.linear(g.linear(g.input("x", d_in), n, "W_in"), n, "W_mid")
    h = g.scale(h, Mono.of(width=1), "scaled", base_factor=1e-4)
    g.loss(g.linear(g.norm(h, "norm", eps=P402_EPS, kind="l2"), d_out, "W_out"), CROSS_ENTROPY)
    return g


def test_a_moment_bounded_only_below_leaves_every_field_undetermined_below_its_onset():
    """Break-it A1. With the width's base size undeclared the base moment is only bounded below (one entry): its
    eps-free reading holds only past an onset at most 100x away, so at the base build every field is undetermined
    below it, never read as determined (the executed output grows ~n^1/2 there against the eps-free 0), and no far
    side is derived (the base may lie past it). Declared, the floor-bound branch is proved and ends at 3.125x, past
    which the eps-free branch's coefficients are read."""
    d = derive_for(_onset_l2(None), ADAM)
    _, ratio, side = of(_norm(d, "norm")).eps_moment(_norm(d, "norm"), [d.forward["scaled"]],
                                                       [declared_base(_norm(d, "norm").inputs[0])])
    assert side == AT_LEAST and ratio == pytest.approx(100) and not floor_bound(_norm(d, "norm"))
    for rule in parameterize(d, ADAM).values():
        (past,) = rule.past_crossover
        assert (past.side, past.branch, past.at) == ("below", "eps-dominated", pytest.approx(100))
        assert set(past.fields) >= {"init_std", "lr"} and "may then lie off its branch" in past.why
    built = derive_for(_onset_l2(32), ADAM)
    declared, far = parameterize(built, ADAM), _far_rules(built, "width", "past")
    differ = {name: {f for f in COMPARED if getattr(rule, f) != getattr(far[name], f)}
              for name, rule in declared.items()}
    assert differ["norm"]
    for name, rule in declared.items():      # one eps-free far side entry carrying exactly the fields it changes
        assert [(p.side, p.branch, p.fields, {f for f, _ in p.beyond}) for p in rule.past_crossover] == (
            [("past", "eps-free", (), differ[name])] if differ[name] else [])


def _relu_feed(relu: bool):
    """Break-it A2: x -> W_in (-> ReLU) -> W_mid -> a multiplier width^-1 (1e-4 at the base) -> RMS norm (eps 1e-6)."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.linear(g.input("x", d_in), n, "W_in")
    h = g.linear(g.act(h, "relu", name="act") if relu else h, n, "W_mid")
    h = g.scale(h, Mono.of(width=-1), "scaled", base_factor=1e-4)
    g.loss(g.linear(g.norm(h, "norm", eps=P402_EPS), d_out, "W_out"), CROSS_ENTROPY)
    return g


def test_a_relu_of_a_fresh_draw_keeps_its_declared_base_value_and_the_branch_it_selects():
    """Break-it A2. A ReLU of a sign-symmetric draw has E relu(y)^2 = E y^2 / 2 (claims.ACT_RELU_FORWARD): the base
    value passes through it (7.07e-5, the executed RMS), so the norm reads the floor-bound branch its moment (~5e-9)
    is on, as without the ReLU, and the measured slopes are the derived ones (not the eps-free reading's -1)."""
    d = derive_for(_relu_feed(True), ADAM)
    op = _norm(d, "norm")
    base = declared_base(op.inputs[0])
    assert base[:2] == (pytest.approx(1e-4 * 0.5 ** 0.5), EXACT) and floor_bound(op)
    assert parameterize(d, ADAM)["norm"] == parameterize(derive_for(_relu_feed(False), ADAM), ADAM)["norm"]
    assert _within(base, _executed_squares(d, op.inputs[0].name))
    assert not _slope_failures(op, _passes(d, op, batch=4, seq=4), _derived(d, op))


def test_an_underived_base_value_leaves_its_crossover_location_unknown():
    """A base value no rule derives (a GELU of the draw) is never read at 1 as a location: the crossover is unknown,
    and the fields the far side changes (the gain's) are gated at any build off the base's, printed as such."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.linear(g.act(g.linear(g.input("x", d_in), n, "W_in"), "gelu", name="act"), n, "W_mid")
    g.loss(g.linear(g.norm(g.scale(h, Mono.of(width=-1), "scaled"), "norm", eps=P402_EPS), d_out, "W_out"),
           CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert declared_base(_norm(d, "norm").inputs[0]) is None
    rules = parameterize(d, ADAM)
    assert _continues(rules, _far_rules(d, "width", "past")) and rules["norm"].past_crossover
    for rule in rules.values():
        assert all(past.at is None and "at width an underived ratio" in str(past) for past in rule.past_crossover)


def _premised(input_factor: float) -> Graph:
    """x -> W_in -> a fixed multiplier (``input_factor`` at the base) -> RMS norm h (eps 1e-6) -> W_q -> an L2 norm q
    over the width (eps 1e-6, moment order +1) -> W_out: q's base value passes through h, an upper bound only."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), ONE, "scaled", base_factor=input_factor)
    q = g.linear(g.norm(h, "h", eps=P402_EPS, gain=False), n, "W_q")
    g.loss(g.linear(g.norm(q, "q", eps=P402_EPS, kind="l2", gain=False), d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("input_factor, above", [(1.0, True), (1e-5, False)], ids=["above", "negative_control"])
def test_an_upper_bound_places_a_location_only_under_its_checked_premise(input_factor, above):
    """q's base value is only an upper bound (h is floored): it places q's onset under the stated `upstream floored
    rows above eps` (h's rows each at least half through), never its exponents. Its check reads h's executed rows:
    confirmed with h's input at unit RMS, refuted at 1e-5 (rows ~1e-10 below eps 1e-6), where conformance reads the
    location unknown and the rows resting on it undetermined."""
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.validate import premised_locations, upstream_floor_rows
    graph = _premised(input_factor)
    d = derive_for(graph, ADAM)
    (onset,) = [c for c in d.crossovers[("forward", "q")] if c.claim == FLOORED_DIVISOR and c.tensor == "q"]
    assert onset.crossover is not None and [s.name for s in onset.under] == ["upstream floored rows above eps"]
    assert "upstream floored rows above eps" in [s.name for s in d.stated]
    assert {op.output.name: [s.output.name for s in found] for op, found in premised_locations(d).items()} == {
        "q": ["h"]}
    found = upstream_floor_rows(ShippedModel(d, ADAM, _base_sizes(d, 1), batch=4, seq=4, inputs_are_data=True))
    assert found.confirmed is above and set(found.refuted) == (set() if above else {"h"})
    checks = _conformance(graph, WIDTHS, 2 * SEEDS)
    crossed = {key for key, c in checks.items() if c.undetermined is not None}
    assert bool(crossed) is not above and all("q forward" in checks[key].undetermined for key in crossed)


def _gelu_feed(base_factor: float, eps: float = P402_EPS) -> Graph:
    """x -> W_in -> GELU (no base value derived) -> W_mid -> a multiplier width^-1 (``base_factor`` at the base) -> RMS
    norm (``eps``) -> W_out: the norm's crossover location is unknown."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.linear(g.act(g.linear(g.input("x", d_in), n, "W_in"), "gelu", name="act"), n, "W_mid")
    h = g.scale(h, Mono.of(width=-1), "scaled", base_factor=base_factor)
    g.loss(g.linear(g.norm(h, "norm", eps=eps, gain=False), d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("build", ["its own", "another base size", "another norm eps"])
def test_an_own_rows_reading_admits_only_the_build_it_executed(build):
    """`own_floor_rows` executed on the shipped model at 2x the GELU feed's width (its norm's end unlocated, so every
    wider build is past it) holds the norm: the groups of a model built there admit with it, carrying the statement.
    The same reading at the same ratio admits no other build: one of another base size (hidden 64, not 32), or one
    whose norm executes another eps (1e-5)."""
    from tensor_engine.assumptions import own_floor_rows as own_floor_rows_stated
    from tensor_engine.errors import DerivationError
    from tensor_engine.torch_bridge import stated_text
    from tensor_engine.torch_model import param_groups
    from tensor_engine.validate import own_floor_rows
    feed = derive_for(_gelu_feed(1.0), ADAM)
    held = own_floor_rows(ShippedModel(feed, ADAM, batch=4, seq=4, ratios={"width": 2}), seeds=SEEDS).held_at
    applied = feed if build != "another norm eps" else derive_for(_gelu_feed(1.0, eps=1e-5), ADAM)
    base = {name: dim.base_size for name, dim in applied.graph.dims.items()}
    base |= {"hidden": 64} if build == "another base size" else {}
    model = GraphModel(applied.graph, applied, parameterize(applied, ADAM), Shape(base, {"width": 2.0}, {}))

    def groups():
        return param_groups(model, 1e-3, 1e-8, base_betas=(0.9, 0.99), confirmed=held, stock=True)
    if build == "its own":
        stated = {g["name"].rsplit("__", 1)[0]: g.get("stated") for g in groups()}
        assert stated["W_out"] == (stated_text(own_floor_rows_stated("norm")),)
    else:
        with pytest.raises(DerivationError, match="norm is admitted where `validate.own_floor_rows`"):
            groups()


@pytest.mark.parametrize("params", ["another base size", "another dtype"])
def test_the_bridge_refuses_evidence_with_its_own_build_for_parameters_of_another(params):
    """At the low-level bridge the build is declared: genuine `own_floor_rows` evidence with its own build (the shipped
    model's at 2x the GELU feed's width) is refused for parameters that are not that build's (a model of hidden 64,
    not 32, at the same ratio; or the build's own model in another dtype)."""
    from tensor_engine.torch_bridge import param_groups
    from tensor_engine.validate import own_floor_rows
    feed = derive_for(_gelu_feed(1.0), ADAM)
    shipped = ShippedModel(feed, ADAM, batch=4, seq=4, ratios={"width": 2})
    held, build = own_floor_rows(shipped, seeds=SEEDS).held_at, shipped.build(torch.float64)
    base = {name: dim.base_size for name, dim in feed.graph.dims.items()}
    base |= {"hidden": 64} if params == "another base size" else {}
    rules = parameterize(feed, ADAM)
    model = GraphModel(feed.graph, feed, rules, Shape(base, {"width": 2.0}, {}))
    model = model.double() if params == "another base size" else model.half()
    with pytest.raises(ValueError, match="not the build's"):
        param_groups(dict(model.params), rules, {"width": 2.0}, 1e-3, 1e-8, base_betas=(0.9, 0.99),
                     engine_name=lambda key: key.rsplit("__", 1)[0], confirmed=held, build=build, stock=True)


@pytest.mark.parametrize("base_factor, stays", [(1.0, True), (2e-3, False)], ids=["stays", "leaves"])
def test_an_unknown_location_is_compared_only_where_the_measured_runs_stay_on_its_branch(base_factor, stays):
    """The location is unknown in both, so every rule names it. A measurement compares the rows resting on it only
    where its own runs keep the norm's mean row moment on the eps-free side at every measured width
    (`Executed.on_branch`): at unit base factor (moment ~0.4 down to ~6e-3 at 8x) they are compared and pass; at 2e-3
    (moment ~1.7e-6 down to ~3e-8, past eps 1e-6 inside the widths) they stay undetermined."""
    from tensor_engine.validate import SMALL_SIZES, measure, off
    graph = _gelu_feed(base_factor)
    d = derive_for(graph, ADAM)
    assert all(p.at is None for rule in parameterize(d, ADAM).values() for p in rule.past_crossover)
    base = {name: dim.base_size for name, dim in graph.dims.items()}
    *_, executed = measure(graph, ADAM, "width", WIDTHS, base, {}, seeds=2)
    assert (executed.on_branch == {"norm"}) is stays
    checks = _conformance(graph, WIDTHS, 2 * SEEDS)
    undetermined = {key for key, c in checks.items() if c.undetermined is not None}
    assert (("forward", "norm") in undetermined) is not stays
    assert not off([c for c in checks.values() if c.undetermined is None], SMALL_SIZES)


# ----- break-it pass on 70cd14639: branch validity downstream, at the target, and across executors -----

def test_a_downstream_location_outside_the_upstream_branch_is_unknown():
    """x -> RMS norm h0 -> width^-1 -> RMS norm h (eps 0.4) -> width^-1/4 -> clamped L2 q (eps^2 22.4): h's eps-free
    branch ends at ~1.118x, below q's own onset, so q's onset lies outside where its premise's bound holds: unknown,
    not moved to h's end (where q is still clamped)."""
    from tensor_engine.crossover import FLOORED_DIVISOR
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.norm(g.linear(g.input("x", d_in), n, "W_in"), "h0", eps=P402_EPS, gain=False), Mono.of(width=-1),
                "s1")
    h = g.scale(g.norm(h, "h", eps=0.4, gain=False), Mono.of(width=Fraction(-1, 4)), "s2")
    g.loss(g.linear(g.norm(h, "q", eps=math.sqrt(22.4), kind="l2", clamp=True, gain=False), d_out, "W_out"),
           CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    found = {c.tensor: (c.holds, c.crossover) for key, cs in d.crossovers.items() if key[0] == "forward"
             for c in cs if c.claim == FLOORED_DIVISOR and c.tensor == key[1]}
    assert found["h"] == ("below", pytest.approx(1.118, abs=1e-3)) and found["q"] == ("above", None)


def _machine_premised(dtype: torch.dtype) -> Graph:
    """`_premised` with h at a default eps traced in ``dtype`` and its input rows at 2^-15 RMS (moment 2^-30: above
    float64's eps 2^-52, below float32's 2^-23)."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), ONE, "scaled", base_factor=2.0 ** -15)
    q = g.linear(g.norm(h, "h", eps=torch.finfo(dtype).eps, default_eps=True, gain=False), n, "W_q")
    g.loss(g.linear(g.norm(q, "q", eps=P402_EPS, kind="l2", gain=False), d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("executed, above", [(torch.float64, True), (torch.float32, False)], ids=["same", "float32"])
def test_the_upstream_premise_is_read_against_the_eps_the_run_executes(executed, above):
    """Traced in float64, h's rows (moment 2^-30) are above its default eps, placing q's onset under the premise. A
    float32 run executes eps 2^-23, above every row: its evidence refutes the premise and q's location is unknown."""
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.validate import _evidenced, executed_eps, measure
    graph = _machine_premised(torch.float64)
    d = derive_for(graph, ADAM)
    assert executed_eps(_norm(d, "h"), torch.float32, torch.finfo(torch.float64).eps) == torch.finfo(torch.float32).eps
    (onset,) = [c for c in d.crossovers[("forward", "q")] if c.claim == FLOORED_DIVISOR and c.tensor == "q"]
    assert onset.crossover is not None
    base = {name: dim.base_size for name, dim in graph.dims.items()}
    previous = torch.get_default_dtype()
    torch.set_default_dtype(executed)
    try:
        *_, evidence = measure(graph, ADAM, "width", WIDTHS, base, {}, seeds=2, derivation=d)
    finally:
        torch.set_default_dtype(previous)
    assert ("h" in evidence.above_eps) is above
    (read,) = [c for c in _evidenced(d, evidence).crossovers[("forward", "q")]
               if c.claim == FLOORED_DIVISOR and c.tensor == "q"]
    assert (read.crossover is not None) is above


def test_a_rule_is_refused_at_a_target_outside_its_established_branch():
    """B's eps-free branch ends at 100x the base width (a known location) and the GELU feed's at an unknown one: the
    coefficient table marks both, and applying a field the far side changes (B's gain, the gainless feed's W_out)
    refuses past the end (and for an unknown end, at any width but the base's), never returns the numeric rule
    there."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.parameterization import STEP_FIELDS, format_table, require_branch
    known = parameterize(derive_for(_scaled_mlp(Mono.of(width=-1), 1e-1), ADAM), ADAM)
    unknown = parameterize(derive_for(_gelu_feed(1.0), ADAM), ADAM)
    for rules in (known, unknown):
        table = format_table(rules)
        assert all(f"^ {name}: " in table for name, rule in rules.items() if rule.past_crossover)
    (end,) = known["norm"].past_crossover
    assert end.at == pytest.approx(100)
    require_branch(known["norm"], {"width": 64}, STEP_FIELDS)
    with pytest.raises(DerivationError, match="norm at ratios"):
        require_branch(known["norm"], {"width": 128}, STEP_FIELDS)
    require_branch(unknown["W_out"], {"width": 1}, STEP_FIELDS)
    with pytest.raises(DerivationError, match="an underived ratio"):
        require_branch(unknown["W_out"], {"width": 4096}, STEP_FIELDS)


def test_a_divisors_own_rows_above_eps_at_a_build_admit_it_past_its_eps_free_branchs_end():
    """A build whose executed rows of a divisor's own normalising moment are all above its eps (`own_floor_rows`) is on
    its eps-free base branch: passed as confirmed, it admits that build past the branch's end, located (B's, at 100x)
    or not (the GELU feed's), and its coefficients stay the derived ones. The refusal names the check. A confirmation
    naming another divisor admits nothing, nor does one read at another build, or not bound to a build, nor one past
    an onset (B's floor-bound base, eps-free below 0.1x). An admitted build returns exactly the statement.
    Executed at 128x B's width the rows are below eps (its end is located exactly): nothing held, still refused. Nor
    do own rows above eps admit past an end whose far side is eps-free (the rule rests on the eps-dominated branch).
    A check of another build's rows reads that build; one of the base build's (`floor_branch`) refuses it."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.assumptions import own_floor_rows as own_floor_rows_stated
    from tensor_engine.evidence import _read
    from tensor_engine.parameterization import STEP_FIELDS, require_branch
    from tensor_engine.validate import floor_branch, own_floor_rows
    ended = derive_for(_scaled_mlp(Mono.of(width=-1), 1e-1), ADAM)
    for rule, ratios in ((parameterize(ended, ADAM)["norm"], {"width": 128}),
                         (parameterize(derive_for(_gelu_feed(1.0), ADAM), ADAM)["W_out"], {"width": 4096})):
        (end,) = rule.past_crossover
        assert (end.side, end.branch) == ("past", "eps-dominated")
        with pytest.raises(DerivationError, match=f"{end.tensor} is admitted where `validate.own_floor_rows`"):
            require_branch(rule, ratios, STEP_FIELDS)
        here = _evidence({end.tensor}, ratios)
        elsewhere = _evidence({end.tensor}, {axis: 2 * ratio for axis, ratio in ratios.items()})["confirmed"]
        for unbound in (_evidence({"another"}, ratios), {**here, "confirmed": elsewhere}):
            with pytest.raises(DerivationError):
                require_branch(rule, ratios, STEP_FIELDS, **unbound)
        for names in (frozenset({end.tensor}), {end.tensor}):      # no check ran: not a reading
            with pytest.raises(ValueError, match="not an executed check's reading"):
                require_branch(rule, ratios, STEP_FIELDS, names, build=here["build"])
        with pytest.raises(ValueError, match="admits only at the build it executed"):     # nor without its build
            require_branch(rule, ratios, STEP_FIELDS, here["confirmed"])
        assert require_branch(rule, ratios, STEP_FIELDS, **here) == (own_floor_rows_stated(end.tensor),)
    onset = parameterize(derive_for(_scaled_mlp(Mono.of(width=-1), 1e-4), ADAM), ADAM)["norm"]
    (below,) = onset.past_crossover
    assert below.side == "below"
    with pytest.raises(DerivationError) as refused:
        require_branch(onset, {"width": 0.05}, STEP_FIELDS, **_evidence({below.tensor}, {"width": 0.05}))
    assert "own_floor_rows" not in str(refused.value)
    for ratio, held in ((1, True), (128, False)):
        shipped = ShippedModel(ended, ADAM, _base_sizes(ended, 1), batch=4, seq=4, ratios={"width": ratio})
        found = own_floor_rows(shipped, seeds=SEEDS)
        assert ("norm" in found.held) is held and found.confirmed is held
        assert found.held_at == _read(found.held, shipped.build(torch.float64))
        diagnostic = norm_eps_dominance(ShippedModel(ended, ADAM, _base_sizes(ended, 1), batch=4, seq=4,
                                                     ratios={"width": ratio}), seeds=1)
        assert diagnostic.at == {"width": ratio} and diagnostic.held_at is None     # no premise check: admits none
    with pytest.raises(ValueError, match="floor_branch reads the base build"):     # a base-build check
        floor_branch(ShippedModel(ended, ADAM, _base_sizes(ended, 1), batch=4, seq=4, ratios={"width": 2}))
    from tensor_engine.parameterization import PastCrossover
    free_past = PastCrossover(("lr",), "norm", "width", "past", None, "eps-free", (("width", Fraction(1)),))
    assert crossings([free_past], {"width": 4}, **_evidence({"norm"}, {"width": 4}))[0]
    assert not crossings([free_past], {"width": 4}, **_evidence({"norm"}, {"width": 4}))[1]


@pytest.mark.parametrize("at, refused", [(4.0, False), (1.5, True)], ids=["inside", "past"])
def test_the_release_application_path_refuses_a_target_past_a_rules_branch(monkeypatch, at, refused):
    """The release arm's init, multipliers and groups at width 64 (2x the traced base) with one rule's fields resting
    on an eps-free branch that ends at ``at``x: applied inside it, refused past it."""
    from dataclasses import replace
    from experiments.release import arms
    from tensor_engine.errors import DerivationError
    from tensor_engine.parameterization import PastCrossover
    from tests.test_demos_dryrun import tiny
    cfg = replace(tiny("dense"), width=64)
    traced, derivation, rules = arms.engine(cfg)
    name = next(n for n, rule in rules.items() if rule.init_std is not None and rule.lr is not None)
    end = PastCrossover(("multiplier", "init_std", "lr", "eps", "weight_decay"), "a norm", "width", "past", at,
                        "eps-free", (("width", Fraction(1)),))
    edited = {**rules, name: replace(rules[name], past_crossover=(end,))}
    monkeypatch.setattr(arms, "engine", lambda _: (traced, derivation, edited))
    model = arms.construct(cfg)
    if not refused:
        arms.make_groups(cfg, model, arms.initialize(cfg, model))
        return
    with pytest.raises(DerivationError, match=f"{name} at ratios"):
        arms.initialize(cfg, model)
    info = {"traced": traced, "derivation": derivation, "rules": edited}
    with pytest.raises(DerivationError, match=f"{name} at ratios"):
        arms.make_groups(cfg, arms.construct(cfg), info)
    with pytest.raises(DerivationError, match=f"{name} at ratios"):
        traced.apply_multipliers(arms.construct(cfg), edited, arms.target_scale(cfg), factors=derivation.factors,
                                 branches=factor_branches(derivation), derivation=derivation, seq_len=cfg.seq)


class _Premised(nn.Module):
    """x -> up -> x ``factor`` -> RMS norm h (eps 1e-6) -> mid -> an L2 normalisation (eps 1e-3) -> down: the
    normalisation's onset is placed under the upstream premise on h."""
    def __init__(self, width, factor):
        super().__init__()
        self.factor = factor
        self.up = nn.Linear(16, width, bias=False)
        self.h = nn.RMSNorm(width, eps=P402_EPS, elementwise_affine=False)
        self.mid = nn.Linear(width, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.nn.functional.normalize(self.mid(self.h(self.up(x) * self.factor)), dim=-1, eps=1e-3))


@pytest.mark.parametrize("factor, above", [(1.0, True), (1e-5, False)], ids=["above", "refuted"])
def test_module_conformance_carries_a_refuted_premise(factor, above):
    """On the user's module, h's rows below eps (factor 1e-5) refute the premise: the rows resting on the
    normalisation are undetermined, not compared at the premised location."""
    from tensor_engine.validate import module_conformance, premised_locations

    def build(width):
        return _Premised(width, factor)

    def example(model):
        return (torch.randn(8, 16),)
    traced = trace(build, example, (32, 64), {"x": "BF"}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    assert {op.output.name: [s.output.name for s in found] for op, found in premised_locations(d).items()} == {
        "normalize": ["h"]}
    checks = module_conformance(build, example, traced, d, parameterize(d, ADAM), ADAM, ratios=(1, 2, 4), seeds=2)
    resting = {(c.quantity, c.name) for c in checks["width"] if c.undetermined and "normalize" in c.undetermined}
    assert (("forward", "normalize") in resting) is not above
    assert not above or not resting


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_a_refuted_premise_survives_a_gradient_reread(gradient_scale):
    """`_premised(1e-5)` at either gradient scale (the other one rederives the gradient rows): q's premised location
    stays refuted and the gradient rows resting on q stay undetermined."""
    from tensor_engine.validate import conformance
    graph = _premised(1e-5)
    base = {name: dim.base_size for name, dim in graph.dims.items()}
    checks = {(c.quantity, c.name): c for c in conformance(graph, ADAM, "width", WIDTHS, base=base, seeds=SEEDS,
                                                           gradient_scale=gradient_scale)}
    assert checks["forward", "q"].undetermined is not None and checks["grad", "q"].undetermined is not None


def _crossing_update(eps: float) -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    g.loss(g.linear(g.norm(g.linear(g.input("x", d_in), n, "W_in"), "norm", eps=eps, gain=False), d_out, "W_out"),
           CROSS_ENTROPY)
    return g


class _Crossing(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=4.0, elementwise_affine=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(self.norm(self.up(x)))


@pytest.mark.parametrize("executed_factor", [1.0, 0.07], ids=["on_branch", "off_branch"])
def test_a_run_off_its_branch_is_not_compared_wherever_the_crossover_lies(executed_factor):
    """B (crossover 100x, forward slope 0 on its branch) executed with its input 0.07x the RMS the rule reads: the
    executed crossover is ~7x, so the 8x run is off the branch while the recorded location is outside the measured
    sizes; its forward slope (~-0.19) would pass the allowance against 0. The measured violation, not the location,
    makes every row resting on the norm undetermined, its delta included; at the read RMS they are compared."""
    from tensor_engine.validate import _checks, measure
    graph = _scaled_mlp(Mono.of(width=-1), 1e-1)
    base = {name: dim.base_size for name, dim in graph.dims.items()}
    d = derive_for(graph, ADAM)
    d.graph.tensors["scaled"].producer.attrs["base_factor"] = 1e-1 * executed_factor     # what executes, not read
    d, rules, data, executed = measure(graph, ADAM, "width", WIDTHS, base, {}, seeds=SEEDS, derivation=d)
    assert [c.crossover for c in d.crossovers["forward", "norm"]] == [pytest.approx(100.0)]
    checks = {(c.quantity, c.name): c for c in _checks(d.graph, d, rules, "width", WIDTHS, data,
                                                        d.assumptions.gradient_scale, executed, step=1)}
    off = executed_factor != 1.0
    for key in (("forward", "norm"), ("delta", "norm"), ("forward", "W_out")):
        assert (checks[key].undetermined is not None) is off, key
        assert not off or "norm: its executed rows left the floored divisor's branch" in checks[key].undetermined, key


@pytest.mark.parametrize("lr, stays", [(1e-6, True), (3.0, False)], ids=["stays", "crosses"])
def test_the_evidence_reads_both_ends_of_the_update(lr, stays):
    """A norm at eps 4 on rows of moment ~1 (eps/4, the floor-bound branch): an lr-3 Adam step moves the rows' RMS by
    ~3 (moment ~10, above eps) after the measured pass before it, where nothing moved: both executors read the
    divisor off its branch only from the update's far end, and its delta row is then undetermined, not compared, as
    is every class row read off the delta rows resting on it (each class's step and decay, its uses' own change)."""
    from tensor_engine.validate import _checks, _module_measure, measure, module_conformance
    graph = _crossing_update(4.0)
    base = {name: dim.base_size for name, dim in graph.dims.items()}
    d, rules, data, executed = measure(graph, ADAM, "width", (1, 2, 4), base, {}, seeds=2, base_lr=lr)
    assert floor_bound(_norm(derive_for(graph, ADAM), "norm"))
    assert ("norm" in executed.on_branch) is stays
    delta = {(c.quantity, c.name): c for c in _checks(d.graph, d, rules, "width", (1, 2, 4), data,
                                                       d.assumptions.gradient_scale, executed, step=1)}["delta", "norm"]
    assert (delta.undetermined is None) is stays

    def build(width):
        return _Crossing(width)

    def example(model):
        return (torch.randn(8, 16),)
    traced = trace(build, example, (32, 64), {"x": "BF"}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    (name,) = [op.output.name for op in d.graph.ops if op.kind == "norm"]
    assert floor_bound(_norm(d, name))
    _, module, *_ = _module_measure(build, example, traced, d, parameterize(d, ADAM), ADAM, "width", (1, 2, 4),
                                base_lr=lr, base_eps=1e-8, base_betas=(0.9, 0.95), seeds=2, steps=1, device="cpu",
                                stack_sizes={})
    assert (name in module.on_branch) is stays
    checks = module_conformance(build, example, traced, d, parameterize(d, ADAM), ADAM, ratios=(1, 2, 4), seeds=2,
                                base_lr=lr, base_eps=1e-8, base_betas=(0.9, 0.95))
    (delta,) = [c for c in checks["width"] if (c.quantity, c.name) == ("delta", name)]
    assert (delta.undetermined is None) is stays
    classes = [c for c in checks["width"] if c.quantity in ("step", "decay", "own")]     # read off the loss's rows
    assert {c.name for c in classes} == {"up.weight", "down.weight"}
    off = [("left the floored divisor's branch" in (c.undetermined or "")) is stays for c in classes]
    assert not any(off), [(c.quantity, c.name, c.undetermined) for c, o in zip(classes, off) if o]


# ----- own break-it pass on bfe0a67c2 -----

def test_a_joint_move_along_several_axes_is_read_as_one():
    """A norm (eps 0.1) whose moment moves as width^-2 batch^-2: each axis alone ends the branch at ~3.16x, so 2x
    along both (moment 1/16, below eps) is refused for the gain (its far side differs) though each axis alone is
    inside."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.parameterization import STEP_FIELDS, require_branch
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1, batch=-1), "scaled")
    g.loss(g.linear(g.norm(h, "norm", eps=1e-1), d_out, "W_out"), CROSS_ENTROPY)
    rule = parameterize(derive_for(g, ADAM), ADAM)["norm"]
    assert [dict(p.orders) for p in rule.past_crossover] == [{"batch": -2, "width": -2}] * 2
    require_branch(rule, {"width": 2, "batch": 1}, STEP_FIELDS)
    require_branch(rule, {"width": 1, "batch": 2}, STEP_FIELDS)
    with pytest.raises(DerivationError):
        require_branch(rule, {"width": 2, "batch": 2}, STEP_FIELDS)


def test_an_onset_below_the_base_build_refuses_a_target_below_it():
    """q (a clamped L2 norm, eps^2 8) after an RMS norm h: its onset sits at 0.5x the base width under h's rows above
    eps, so a build at 0.25x lies below it even where that build confirmed them, and one at 2x applies only there (to
    W_q, whose coefficients the clamped side changes)."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.parameterization import STEP_FIELDS, require_branch
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    q = g.linear(g.norm(g.linear(g.input("x", d_in), n, "W_in"), "h", eps=P402_EPS, gain=False), n, "W_q")
    g.loss(g.linear(g.norm(q, "q", eps=math.sqrt(8.0), kind="l2", clamp=True, gain=False), d_out, "W_out"),
           CROSS_ENTROPY)
    rule = parameterize(derive_for(g, ADAM), ADAM)["W_q"]
    (onset,) = [p for p in rule.past_crossover if p.tensor == "q"]
    assert (onset.side, onset.at, onset.premise) == ("below", pytest.approx(0.5), ("h",))
    require_branch(rule, {"width": 2}, STEP_FIELDS, **_evidence({"h"}, {"width": 2}))
    for target, evidence in (({"width": 2}, {}), ({"width": 0.25}, _evidence({"h"}, {"width": 0.25}))):
        with pytest.raises(DerivationError):
            require_branch(rule, target, STEP_FIELDS, **evidence)


def test_training_a_graph_model_past_a_crossover_is_refused_and_only_measuring_bypasses_it():
    """B (crossover 100x): the `GraphModel` groups an optimizer trains with keep the application guard, so a 200x
    build is refused; the engine's measuring executors alone build them there, to check the rules past it."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups, param_groups
    graph = _scaled_mlp(Mono.of(width=-1), 1e-1)
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    for ratio, refused in ((2.0, False), (200.0, True)):
        model = GraphModel(graph, d, rules, Shape({n: dim.base_size for n, dim in graph.dims.items()},
                                                   {"width": ratio}, {}))
        assert _measuring_param_groups(model, 1e-3, 1e-8, base_betas=(0.9, 0.95), stock=True)
        if refused:
            with pytest.raises(DerivationError, match="norm at ratios .* past crossover at width ~100x"):
                param_groups(model, 1e-3, 1e-8, base_betas=(0.9, 0.95), stock=True)
        else:
            assert param_groups(model, 1e-3, 1e-8, base_betas=(0.9, 0.95), stock=True)


def _clamped_l2(eps: float) -> Graph:
    """x -> W_in -> a clamped L2 norm q (``eps``) over the width (base 64), moment order +1 -> W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=64, width=1), g.dim("out", base_size=8)
    g.loss(g.linear(g.norm(g.linear(g.input("x", d_in), n, "W_in"), "q", eps=eps, kind="l2", clamp=True, gain=False),
                    d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("graph, at, branch, below, above", [
    (lambda: _clamped_l2(6.0), 36 / 64, "eps-dominated", 16 / 64, 2.0),
    (lambda: _scaled_mlp(Mono.of(width=-1), 1e-4), 0.1, "eps-free", 0.05, 2.0)], ids=["growing_onset", "falling_mirror"])
def test_a_branch_end_below_the_base_build_refuses_a_smaller_target(graph, at, branch, below, above):
    """The boundary is recorded on whichever side of the base the moment moves toward eps. A clamped L2 norm (eps 6,
    moment width over its 64 base entries) is eps-free at the base and clamped below width 36: a build at width 16
    reads another output exponent (0, not -1/2), so it is refused. Its mirror, a norm on its floor at the base whose
    moment falls as width^-2 (1e-8 against eps 1e-6), leaves the floor below 0.1x. Larger builds stay on the branch.
    Each is read on every rule the boundary gates: the mirror's far side changes one rule; the clamp's is flat at its
    epsilon on the clamped branch (on neither), so it gates every rule undetermined."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.parameterization import STEP_FIELDS, require_branch
    rules = [rule for rule in parameterize(derive_for(graph(), ADAM), ADAM).values() if rule.past_crossover]
    assert rules
    for rule in rules:
        (end,) = rule.past_crossover
        assert (end.side, end.at, end.branch) == ("below", pytest.approx(at), branch)
        assert bool(end.fields) == (branch == "eps-dominated")
        require_branch(rule, {"width": above}, STEP_FIELDS)
        with pytest.raises(DerivationError):
            require_branch(rule, {"width": below}, STEP_FIELDS)


class _ClampedL2(nn.Module):
    """x -> w_in -> a clamped L2 normalisation (eps 6 on the norm) over the width -> w_out: traced at width 64 its
    branch (eps-free) ends below width 36, where the clamp holds the output at x / 6."""
    def __init__(self, width):
        super().__init__()
        self.w_in = nn.Linear(16, width, bias=False)
        self.w_out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.w_out(F.normalize(self.w_in(x), dim=-1, eps=6.0))


def test_a_class_probe_reads_the_branch_at_its_own_endpoints(monkeypatch):
    """An isolated class step can move a moment the full update leaves on its side: `_class_changes` reads each
    probe's endpoints. A stubbed step (no real optimizer: the endpoints are what is read) doubling W_in keeps the
    norm's rows above eps; a decayed step zeroing it puts them on the floor, so only the decay probe records the
    divisor off its branch."""
    from tensor_engine import validate
    d = derive_for(_scaled_mlp(ONE, 1.0), ADAM)
    model, x = nn.Linear(16, 32, bias=False), torch.randn(8, 16)

    class Step:     # a step doubles the weights, a decayed step zeroes them
        def __init__(self, groups):
            self.groups = groups

        def step(self):
            with torch.no_grad():
                for group in self.groups:
                    for p in group["params"]:
                        p.mul_(0.0 if group["weight_decay"] else 2.0)
    monkeypatch.setattr(validate, "EngineOptimizer", Step)

    def probe():
        with torch.no_grad():
            h = model(x)
        return [h], {}, {"scaled": [h]}
    groups, decayed = ([{"params": [model.weight], "lr": 1e-3, "weight_decay": wd}] for wd in (0.0, 1.0))
    _, _, probed = validate._class_changes(model, {id(model.weight): "W_in"}, parameterize(d, ADAM), groups,
                                           decayed, probe, {}, d.graph)
    assert probed == {("step", "W_in"): set(), ("decay", "W_in"): {"norm"}}


def test_a_class_row_off_its_own_probes_branch_is_not_derived():
    """`Executed.class_off`: the decay probe's endpoints read the norm off its branch, the full update did not; the
    decay row is not derived for the run, the step row still compared."""
    from dataclasses import replace
    from tensor_engine import validate
    d = derive_for(_scaled_mlp(ONE, 1.0), ADAM)
    ratios, rng = (1, 2, 4), np.random.default_rng(0)
    data = {r: {(q, "W_in"): tuple(r ** -1.0 * (1 + 0.01 * rng.standard_normal(8))) for q in ("decay", "step")}
            for r in ratios}
    floored = validate._floored(d.graph)
    executed = validate.Executed(tuple(np.log(ratios)), None, True, on_branch=floored, above_eps=floored)
    plain = {c.quantity: c for c in validate.compare(d.graph, d, "width", ratios, data, executed=executed)}
    probed = {c.quantity: c for c in validate.compare(d.graph, d, "width", ratios, data, executed=replace(
        executed, class_off={("decay", "W_in"): frozenset({"norm"})}))}
    assert plain["decay"].undetermined is None and probed["step"].undetermined is None
    assert "left the floored divisor's branch" in probed["decay"].undetermined


OFF_BRANCH = r"at ratios \{'width': Fraction\(1, 4\)\}: .*below crossover at width ~0\.562x"


@pytest.fixture(scope="module")
def clamped_l2():
    traced = trace(_ClampedL2, lambda model: (torch.randn(4, 16),), (64, 128), {"x": "BF"}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    for name in ("w_in.weight", "w_out.weight"):     # the clamped branch's moment is flat at eps: not derived
        (end,) = rules[name].past_crossover
        assert end.side == "below" and end.at == pytest.approx(36 / 64)
        assert "flipped at its epsilon, it stays there" in end.why
    return traced, d, rules


def test_a_transfer_from_a_reference_off_the_branch_is_refused(clamped_l2):
    """Base values tuned at a reference move by F(target) / F(reference): both builds must be on the branch. Target 64
    (the trace) with reference 16 (past the boundary at 36) is refused; reference 128 is not. `generate` inherits it."""
    from tensor_engine.errors import DerivationError
    traced, d, rules = clamped_l2
    kwargs = dict(base_betas=(0.9, 0.95), base_eps=1e-8, stock=True)
    assert traced.param_groups(_ClampedL2(64), rules, {"width": 64}, 1e-3, reference={"width": 128}, **kwargs)
    with pytest.raises(DerivationError, match=OFF_BRANCH):
        traced.param_groups(_ClampedL2(64), rules, {"width": 64}, 1e-3, reference={"width": 16}, **kwargs)
    with pytest.raises(DerivationError, match=OFF_BRANCH):
        generate(traced, _ClampedL2(64), rules, {"width": 64}, 1e-3, 1e-8, reference={"width": 16},
                 premises=coefficient_premises(d), base_betas=(0.9, 0.95))


def test_the_public_engine_model_refuses_a_build_off_the_branch(clamped_l2):
    """`Traced.engine_model` draws the rules' init and multipliers at its scale: past the boundary it is refused, at the
    trace it builds; measurement's private builder builds anywhere."""
    from tensor_engine.errors import DerivationError
    traced, d, rules = clamped_l2
    assert traced.engine_model({"width": 64}, rules, d) is not None
    with pytest.raises(DerivationError, match=OFF_BRANCH):
        traced.engine_model({"width": 16}, rules, d)
    assert traced._engine_model({"width": 16}, rules, d) is not None


@pytest.mark.parametrize("traced, applies", [(torch.float64, True), (torch.float32, False)], ids=["float64", "float32"])
def test_a_premised_location_applies_only_where_the_target_build_confirms_its_premise(traced, applies):
    """`_machine_premised`: q's onset is located under h's rows above eps (moment 2^-30). Without evidence a build at
    2x reads the location as not derived and is refused. With `upstream_floor_rows` read at that build: traced in
    float64 (eps 2^-52) h is confirmed and the step fields apply; traced in float32 (eps 2^-23, above every row) h is
    refuted and the build stays refused. The reading is bound to the build it executed: applied to one of another base
    size at the same ratio it confirms nothing. Read on W_q, whose coefficients the clamped side changes."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.evidence import Build, _read
    from tensor_engine.parameterization import STEP_FIELDS, require_branch
    from tensor_engine.validate import upstream_floor_rows
    d = derive_for(_machine_premised(traced), ADAM)
    rule = parameterize(d, ADAM)["W_q"]
    (onset,) = [p for p in rule.past_crossover if p.tensor == "q"]
    assert onset.premise == ("h",) and onset.at is not None
    assert not crossings([onset], {"width": 2}, **_evidence({"h"}, {"width": 2}))[0]
    with pytest.raises(DerivationError):
        require_branch(rule, {"width": 2}, STEP_FIELDS)
    shipped = ShippedModel(d, ADAM, _base_sizes(d, 1), batch=4, seq=4, inputs_are_data=True, ratios={"width": 2})
    reading, build = upstream_floor_rows(shipped, seeds=SEEDS), shipped.build(torch.float64)
    assert ("h" in reading.held) is applies and reading.held_at == _read(reading.held, build)
    if applies:
        require_branch(rule, {"width": 2}, STEP_FIELDS, reading.held_at, build=build)
    else:
        with pytest.raises(DerivationError):
            require_branch(rule, {"width": 2}, STEP_FIELDS, reading.held_at, build=build)
    wider = Build.of(d.graph, {"width": 2}, torch.float64, {**_base_sizes(d, 1), "hidden": 64})
    with pytest.raises(DerivationError):
        require_branch(rule, {"width": 2}, STEP_FIELDS, reading.held_at, build=wider)


def test_a_derived_factor_past_a_crossover_is_refused():
    """A free factor after a gainless norm whose branch ends at ~3.16x: past it the norm is linear and the factor grows
    to hold its output (the far side's), so applying it at 100x refuses, at 2x it does not."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.parameterization import require_factor_branch
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1), "scaled")
    g.loss(g.linear(g.scale(g.norm(h, "norm", eps=1e-1, gain=False), None, "free"), d_out, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert "free" in d.factors
    require_factor_branch(factor_branches(d), ["free"], {"width": 2})
    with pytest.raises(DerivationError, match="free: factor = "):
        require_factor_branch(factor_branches(d), ["free"], {"width": 100})


def test_an_unbounded_branch_end_exports_as_strict_json():
    """A branch end past the float range (order -1/2000) rounds down to the largest float (`solve._meets`), exports
    as strict JSON and loads back equal."""
    import json

    from tensor_engine.rules_data import export_rules, load_rules
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=Fraction(-1, 2000)), "scaled")
    g.loss(g.linear(g.norm(h, "norm", eps=P402_EPS), d_out, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    assert [p.at for p in rules["norm"].past_crossover] == [sys.float_info.max]
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32}),
                                 allow_nan=False))
    assert load_rules(data).rules["norm"].past_crossover == rules["norm"].past_crossover


def test_the_float64_executor_reads_the_premise_at_the_traced_default_eps():
    """Traced in float32 (default eps 2^-23, h's rows at 2^-30 below it), the float64 executor's own eps 2^-52 does
    not confirm the premise: it is read against the larger of the two."""
    from tensor_engine.validate import upstream_floor_rows
    d = derive_for(_machine_premised(torch.float32), ADAM)
    found = upstream_floor_rows(ShippedModel(d, ADAM, _base_sizes(d, 1), batch=4, seq=4, inputs_are_data=True),
                                seeds=SEEDS)
    assert not found.confirmed and "h" in found.refuted


def test_disjoint_upstream_intervals_leave_no_supported_region():
    from tensor_engine.solve import _inside, _intersected
    assert _intersected([{"width": (5.0, math.inf)}, {"width": (0.0, 2.0)}]) == {"width": None}
    assert _inside(1.0, None, "above") is None


# ----- O26: base values through streams and centred writes -----

def _centred_stream(write_source: str) -> Graph:
    """tokens -> embed (fresh) -> a stream whose block writes ``write_source``: "fresh" W(gelu(s)), "zero" a
    zero-initialised W, "self" the stream negated (not independent of it) -> a LayerNorm over d -> U."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=64), g.dim("d", base_size=32, width=1)
    s = g.stream(g.linear(g.input("tokens", vocab), n, "embed"), "s", depth=ONE)
    if write_source == "self":
        write = g.scale(s, Mono(), "write", base_factor=-0.5)
    else:
        write = g.linear(g.act(s, "gelu", name="act"), n, "W")
        if write_source == "zero":
            g.params["W"].zero_init = True
    h = g.residual(s, write, "res", scale=ONE)
    g.loss(g.linear(g.norm(h, "ln", kind="layer", eps=P402_EPS, gain=False), vocab, "U"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("write_source, side", [("fresh", AT_LEAST), ("zero", AT_LEAST), ("self", None)])
def test_a_stream_keeps_its_starts_moment_only_under_a_write_independent_of_it(write_source, side):
    """A fresh or zero write keeps at least the embedding's mean square (a lookup: 1) on the stream and after the
    update; a write computed from the stream itself (x - x/2, the break-it repro) keeps none."""
    d = derive_for(_centred_stream(write_source), ADAM, init_independent_of=("depth",))
    for name in ("s", "res"):
        base = declared_base(d.graph.tensors[name], d.graph)
        assert (None if base is None else base.side) == side
        assert base is None or base.value == pytest.approx(1.0)


def test_the_derived_lower_sides_hold_on_the_shipped_executor():
    """Over 4 blocks of fresh writes, at the base build, in expectation (the seeds' mean within 3 standard errors): the
    stream's and the update's mean square are at least the embedding's (1), and the LayerNorm's centred moment at
    least (1 - 1/32) of it."""
    import numpy as np

    from tensor_engine.validate import _backward_pass
    d = derive_for(_centred_stream("fresh"), ADAM, init_independent_of=("depth",))
    ln = _norm(d, "ln")
    moment, ratio, side = of(ln).eps_moment(ln, [d.forward["res"]], [declared_base(ln.inputs[0], d.graph)])
    assert side == AT_LEAST and ratio == pytest.approx(P402_EPS / (1 - 1 / 32))
    found = {"s": [], "res": [], "var": []}
    for seed in range(4 * SEEDS):
        recorded = _backward_pass(d.graph, ADAM, _base_sizes(d, 1), {"width": 1}, batch=8, seq=8, seed=seed,
                                 base_depth={"s": 4}, data=None, derivation=d, init_independent_of=("depth",))[-2]
        for name in ("s", "res"):
            found[name].append(_rows(recorded[name]).detach().pow(2).mean().item())
        found["var"].append(_rows(recorded["res"]).detach().var(-1, unbiased=False).mean().item())
    for name, bound in (("s", 1.0), ("res", 1.0), ("var", 1 - 1 / 32)):
        values = np.array(found[name])
        assert values.mean() + 3 * values.std(ddof=1) / np.sqrt(len(values)) >= bound, (name, values)


# ----- O26: base values through depth stacks -----

def _stack(write: str = "fresh", zero_query: bool = True, pushes: int = 1, depth: Mono = Mono.of(depth=1),
           partial: str | None = None, blocks: int = 2) -> Graph:
    """tokens -> embed -> start (x 1) -> a depth stack (``blocks`` base blocks, ``depth`` of them) whose block
    ``pushes`` times reads it (``zero_query``: a zero-initialised query; ``partial``: with a partial sum, "fresh"
    W_p(norm(pre)) of a first read pre, "cancel" -pre) and pushes ``write``: "fresh" W(gelu(norm(read))), "zero" that
    with W zero-initialised, "self" the read times -1/2 (not independent of the stack) -> a final read -> norm -> U."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=64), g.dim("d", base_size=32, width=1)
    stack = g.depth_stack(g.scale(g.linear(g.input("tokens", vocab), n, "embed"), ONE, "start"), "stack", depth=depth)
    for k in "abc"[:pushes]:
        p = None
        if partial is not None:
            pre = g.depth_read(stack, f"pre{k}")
            p = (g.scale(pre, ONE, f"cancel{k}", base_factor=-1.0) if partial == "cancel" else
                 g.linear(g.norm(pre, f"lnp{k}", eps=1e-12), n, f"P{k}"))
        r = g.depth_read(stack, f"read{k}", partial=p, zero_init=zero_query)
        entry = (g.scale(r, ONE, f"write{k}", base_factor=-0.5) if write == "self" else
                 g.linear(g.act(g.norm(r, f"ln{k}", eps=1e-12), "gelu", name=f"act{k}"), n, f"W{k}",
                          zero_init=write == "zero"))
        stack = g.depth_push(stack, entry, f"push{k}")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out", zero_init=zero_query), "ln_f", eps=1e-12), vocab, "U"),
           CROSS_ENTROPY)
    g.base_depths = {"stack": blocks}
    return g


def _located(d) -> dict:
    from tensor_engine.crossover import FLOORED_DIVISOR
    return {c.tensor: c.crossover for (row, name), found in d.crossovers.items() for c in found
            if row == "forward" and c.tensor == name and c.claim == FLOORED_DIVISOR}


def _placed(d, read: str, eps: float = 1e-12) -> float:
    """Where ``read``'s base value, read at its derived order along depth, meets ``eps``."""
    return (declared_base(d.graph.tensors[read], d.graph).value / math.sqrt(eps)) ** (-1 / d.forward[read].get("depth"))


@pytest.mark.parametrize("write, zero_query, pushes, kept", [
    ("fresh", True, 1, True), ("fresh", True, 2, True), ("fresh", False, 1, True), ("self", True, 1, False)])
def test_a_depth_stack_keeps_its_starts_moment_and_a_zero_query_reads_it_over_its_sources(write, zero_query, pushes,
                                                                                        kept):
    """Under pushes centred given the stack the state keeps at least the embedding's mean square; a zero query's read
    is the mean of its sources, a lower side below the start's, and the norm after it is located where that, at the
    read's derived order, meets eps. A random query's read, or any read of a stack pushed a write computed from it,
    has no base value: its norm's location stays unknown."""
    d = derive_for(_stack(write, zero_query, pushes), ADAM)
    t, start = d.graph.tensors, declared_base(d.graph.tensors["embed"], d.graph)
    for name in ("stack", "pusha"):
        base = declared_base(t[name], d.graph)
        assert (base is not None and base[:2] == (start.value, AT_LEAST)) is kept
    reads = {name: declared_base(t[name], d.graph) for name in ("reada", "read_out")}
    if not (kept and zero_query):
        assert reads == {"reada": None, "read_out": None} and _located(d)["ln_f"] is None
        return
    assert all(base.side == AT_LEAST and base.value < start.value for base in reads.values())
    assert _located(d)["ln_f"] == pytest.approx(_placed(d, "read_out"))


def test_a_reads_keys_read_every_source_it_normalises():
    """The keys' moment reads every source (the stack's start and pushed entries, not its state, and the partial):
    AttnRes's reads without a partial record their keys' end along depth too, unlocated (the blocks' sums have no
    base value); over a fixed number of blocks none is recorded. The first source to fall to eps binds: the
    fastest-falling order at the least base, exact for a lone exact source, else a lower side (several sources); a
    source at or below eps, or one unbounded below, is not derived."""
    from tensor_engine.validate import at_measurement
    d = derive_for(at_measurement(attnres_graph(), dict(ATTNRES_BASE), {"stack": 2}, batch=4, seq=8), ADAM)
    op = _norm(d, "read_attn0")
    assert [t.name for t in of(op).eps_sources(op, d.graph)] == ["embed", "sum_mlp1"]
    assert _located(d)["read_attn0"] is None and _located(d)["read_out"] is None
    assert not any(name.startswith("read") for name in _located(derive_for(_stack(depth=ONE), ADAM)))
    eps, flat, rising = depth_read.KEY_EPS, ONE, Mono.of(depth=1)
    above, below = math.sqrt(eps) * 10, math.sqrt(eps) / 10
    read = of(op).eps_moment
    assert read(op, [flat, rising], [Base(above, EXACT), Base(4 * above, AT_LEAST)]) == (
        flat, eps / above ** 2, AT_LEAST)
    assert read(op, [flat], [Base(above, AT_LEAST)])[2] == AT_LEAST
    assert read(op, [rising], [Base(above, EXACT)]) == (rising * 2, eps / above ** 2, EXACT)
    assert read(op, [flat, rising], [Base(above, EXACT), Base(2 * above, EXACT)]) == (flat, eps / above ** 2, AT_LEAST)
    for mixed in ([Base(above, EXACT), Base(below, EXACT)], [Base(below, AT_LEAST), Base(above, EXACT)],
                  [Base(above, AT_MOST), Base(above, EXACT)], [Base(below, EXACT), Base(below / 2, EXACT)]):
        assert read(op, [flat, rising], mixed)[2] == UNIT


def test_a_reads_count_grows_as_its_stacks_depth():
    """A stack whose entries grow like L^2 bounds its reads at the start's order minus 2 (each read over B L^2
    entries), the read's derived order there, so its norm is located at that order; one shrinking along depth (a
    negative exponent) bounds nothing."""
    d = derive_for(_stack(depth=Mono.of(depth=2)), ADAM)
    base = declared_base(d.graph.tensors["read_out"], d.graph)
    assert ("read_out", "start", Mono.of(depth=-2)) in base.proved_at and d.forward["read_out"] == Mono.of(depth=-2)
    assert _located(d)["ln_f"] == pytest.approx(_placed(d, "read_out"))
    shrinking = derive_for(_stack(depth=Mono.of(depth=-1)), ADAM)
    assert declared_base(shrinking.graph.tensors["read_out"], shrinking.graph) is None


def _outgrown(term: Mono) -> Graph:
    """h = W_in x; a = h ``term``, b = (W_b h) n^-1 (a fresh write); a + b -> norm -> W_out: the sum is at least a at
    every width (b centred given a), proved at a's order."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.linear(g.input("x", d_in), n, "W_in")
    b = g.scale(g.linear(h, n, "W_b"), Mono.of(width=-1), "b")
    g.loss(g.linear(g.norm(g.add(g.scale(h, term, "a"), b, "sum"), "norm", eps=1e-12), d_out, "W_out"),
           CROSS_ENTROPY)
    return g


def test_a_lower_side_places_a_location_only_at_an_order_it_is_proved_at():
    """A lower side proved at a term's order places a location at the bounded tensor's derived order only where that
    is at most it (`Base.extrapolates`): a sum falling like n^-1 bounded below by a term falling like n^-2 places
    none (read at n^-1 the bound overstates the moment past the base); with the term at n^-1 it is placed. A read's
    lower side is proved at its start's order minus its count's growth, past the base only: an onset (below it) is
    never placed from it, nor from keys read over several exact sources (a lower side past the base only), whose end
    past the base is placed. Such a lower side is read at builds no smaller along any axis only (`larger_only`): a
    smaller build, or a joint one smaller along one axis (width 4x, depth 1/4x: the per-axis least orders read no fall
    where the width source fell 4x), is off it; a larger one is read as before. The stability rows keep activations
    O(1), so no derived forward rises; the onset runs on a synthetic one (named as such) where the read rises like L
    under a start rising like L^2."""
    from tensor_engine import solve
    for term, placed in ((Mono.of(width=-2), False), (Mono.of(width=-1), True)):
        d = derive_for(_outgrown(term), ADAM)
        base = declared_base(d.graph.tensors["sum"], d.graph)
        assert base.side == AT_LEAST and ("sum", "a", ONE) in base.proved_at and d.forward["sum"] == Mono.of(width=-1)
        assert (base.extrapolates(lambda name: d.forward[name]) is not None) is placed
        assert (_located(d)["norm"] is not None) is placed
    d = derive_for(_stack(), ADAM)
    assert ("read_out", "start", Mono.of(depth=-1)) in declared_base(d.graph.tensors["read_out"], d.graph).proved_at
    stack = derive_for(_stack(), ADAM)
    fwd = {t: stack.forward[t.name] for t in stack.graph.tensors.values() if t.name in stack.forward}
    rising = {stack.graph.tensors[name]: order for name, order in (
        ("start", Mono.of(depth=2)), ("stack", Mono.of(depth=2)), ("pusha", Mono.of(depth=2)),
        ("read_out", Mono.of(depth=1)))}
    (onset,) = [c for c in solve._eps_crossovers(stack.graph, fwd | rising)["forward", "ln_f"] if c.tensor == "ln_f"]
    assert onset.holds == "above" and onset.crossover is None
    sources = [stack.graph.tensors[name] for name in ("start", "Wa")]
    exact = {t: Base(1e-5 * 2 ** k, EXACT) for k, t in enumerate(sources)}    # the reads' keys' two sources, exact
    with mock.patch.object(solve, "declared_base", lambda t, graph=None: exact.get(t, declared_base(t, graph))):
        for order, holds, placed in ((1, "above", False), (-1, "below", True)):
            moved = solve._eps_crossovers(stack.graph, fwd | {t: Mono.of(depth=order) for t in sources})
            (keys,) = moved["forward", "reada"]
            assert keys.holds == holds and (keys.crossover is not None) is placed
    (end,) = parameterize(derive_for(_outgrown(Mono.of(width=-1)), ADAM), ADAM)["W_out"].past_crossover
    assert end.larger_only and crossings([end], {"width": 0.5})[0] and not crossings([end], {"width": 2})[0]
    from tensor_engine.parameterization import PastCrossover
    joint = (("width", Fraction(-2)), ("depth", Fraction(-2)))      # sources falling along width and depth
    for larger_only, mixed in ((True, True), (False, False)):
        two = PastCrossover(("lr",), "keys", "width", "past", 100.0, "eps-dominated", joint,
                            larger_only=larger_only)
        assert bool(crossings([two], {"width": 4, "depth": 0.25})[0]) is mixed
        assert not crossings([two], {"width": 4, "depth": 1})[0]


def test_a_larger_only_reading_says_nothing_below_the_base_build():
    """`_outgrown`'s norm reads its sum's lower side, proved at larger widths only (`Crossover.larger_only`): its
    branch holds from the base build to its end (`solve._validity`), so an upstream onset falling before the base is
    read at the base, not where it falls (`solve._inside`); a sweep reaching below the base crosses it
    (`Derivation.crossed_along`), one from the base up does not. Unlocated, it is crossed at every build, and its
    `PastCrossover` is off at any build smaller along any axis, the base build alone on it."""
    from dataclasses import replace
    from tensor_engine import solve
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.parameterization import PastCrossover
    d = derive_for(_outgrown(Mono.of(width=-1)), ADAM)
    (read,) = {c for found in d.crossovers.values() for c in found if c.claim == FLOORED_DIVISOR}
    assert read.larger_only and read.holds == "below" and read.crossover is not None
    either = replace(read, larger_only=False)
    assert solve._validity(read) == (1.0, read.crossover) and solve._validity(either) == (0.0, read.crossover)
    assert solve._inside(0.5, solve._validity(read), "above") == 1.0
    assert solve._inside(0.5, solve._validity(either), "above") == 0.5
    assert any(read in found for found in d.crossed_along("width", [0.5, 2], step=1).values())
    assert not d.crossed_along("width", [1, 2], step=1)
    assert any(read in found for found in d.crossed_along("depth", [0.5, 2], step=1).values())     # no depth record
    assert not d.crossed_along("depth", [1, 2], step=1)
    assert read.crossed_by(0.5, 2) and not either.crossed_by(0.5, 2) and not read.crossed_by(1, 2)
    unlocated = replace(read, crossover=None)
    assert solve._validity(unlocated) is None and unlocated.crossed_by(1, 1) and unlocated.crossed_by(0.5, 0.5)
    end = PastCrossover(("lr",), "norm", "width", "past", None, "eps-dominated", (("width", Fraction(-2)),),
                        larger_only=True)
    assert [bool(crossings([end], {"width": w})[0]) for w in (0.5, 1, 2)] == [True, False, True]
    assert crossings([end], {"width": 1, "depth": 0.5})[0]       # smaller along an axis its moment does not move on


def test_a_larger_only_branch_executed_at_every_measured_size_holds_below_the_base_too():
    """`validate._held_over` is the one reading of a larger-only branch as holding at smaller sizes: its divisor's rows
    were read on the branch at every measured size, so a sweep below the base no longer crosses its (unlocated) end;
    without that reading it does."""
    from dataclasses import replace
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.validate import _held_over
    d = derive_for(_outgrown(Mono.of(width=-1)), ADAM)
    unlocated = replace(d, crossovers={key: tuple(replace(c, crossover=None) for c in found)
                                       for key, found in d.crossovers.items()})

    def floored(derivation):
        return {c.tensor for found in derivation.crossed_along("width", [0.5, 2], step=1).values() for c in found
                if c.claim == FLOORED_DIVISOR}
    assert floored(unlocated) == {"norm"} and floored(_held_over(unlocated, frozenset())) == {"norm"}
    assert not floored(_held_over(unlocated, frozenset({"norm"})))


def test_a_floor_bound_divisor_reads_no_lower_side_so_is_never_larger_only():
    """The `not bound` exemption of `solve._eps_crossovers`: no shipped graph has a floor-bound divisor with several
    sources (several arise on a depth read alone, whose moment over them is a lower side or none, never the exact or
    upper one `floor_bound` needs), so a mock gives the floor-bound norm of `_scaled_mlp` two sources: still not
    larger-only, where the eps-free one is."""
    from tensor_engine import solve
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.primitives.base import floor_bound

    def ends(base_factor):
        d = derive_for(_scaled_mlp(Mono.of(width=-1), base_factor), ADAM)
        (norm,) = [op for op in d.graph.ops if op.output.name == "norm"]
        fwd = {t: d.forward[t.name] for t in d.graph.tensors.values() if t.name in d.forward}
        with mock.patch.object(type(of(norm)), "eps_sources", lambda self, op, graph: op.inputs * 2):
            found = solve._eps_crossovers(d.graph, fwd)["forward", "norm"]
        return floor_bound(norm), {c.larger_only for c in found if c.claim == FLOORED_DIVISOR}
    assert ends(1e-4) == (True, {False}) and ends(1e-1) == (False, {True})


def test_sources_moving_zero_and_up_along_an_axis_hide_it_from_the_record_not_from_the_refusal():
    """Two exact sources of `_stack`'s read keys (synthetic orders: no derived forward rises, the stability rows keep
    activations O(1), so the shipped primitives give no source a rising order): both fall like n^-1, one is flat and
    one rises like L along depth. The keys' moment reads the least order per axis, so depth (orders 0 and +1) gets no
    record; the crossover is larger-only, and its `PastCrossover` (as `parameterize` converts it, `_past`) refuses a
    build at the base width and half the depth all the same."""
    from dataclasses import replace
    from tensor_engine import solve
    from tensor_engine.parameterization import _past
    stack = derive_for(_stack(), ADAM)
    fwd = {t: stack.forward[t.name] for t in stack.graph.tensors.values() if t.name in stack.forward}
    start, keys = (stack.graph.tensors[name] for name in ("start", "Wa"))
    exact = {start: Base(1e-5, EXACT), keys: Base(2e-5, EXACT)}
    moved = {start: Mono.of(width=-1), keys: Mono.of(width=-1, depth=1)}
    with mock.patch.object(solve, "declared_base", lambda t, graph=None: exact.get(t, declared_base(t, graph))):
        found = solve._eps_crossovers(stack.graph, fwd | moved)
    (read,) = found["forward", "reada"]
    assert read.axis == "width" and read.larger_only
    synthetic = replace(stack, forward={**stack.forward, **{t.name: order for t, order in moved.items()}},
                        crossovers={("forward", "reada"): (read,)})
    (end,) = _past(synthetic, {("forward", "reada"): ("lr",)})
    assert end.larger_only and dict(end.orders).get("depth", 0) == 0
    assert crossings([end], {"width": 1, "depth": 0.5})[0] and not crossings([end], {"width": 1, "depth": 2})[0]


def test_evidence_holds_its_divisors_only_at_the_build_it_executed():
    """`evidence.Evidence` holds its divisors' rows at the build it executed alone: there it confirms a premised
    location; at a build of another key it confirms none (read as not derived, refused past the base), while a location
    without a premise stands either way. Only an executed check mints one (`validate._row_margins`): names alone are
    refused, as is evidence without the build it is applied to or with a build at other ratios; a reading's `held_at`
    holds its own sites; pickling keeps it. The key (`build_key`) moves with a graph attribute (the norm's eps) and
    every dim's built size (the base sizes, not only the ratios: one build reached either way has one key), and with
    the dtype only where a default epsilon is then larger than the traced one."""
    import pickle
    from dataclasses import replace
    from tensor_engine.evidence import Build, Evidence, build_key
    from tensor_engine.parameterization import PastCrossover
    onset = PastCrossover(("lr",), "q", "width", "past", 100.0, "eps-dominated", (("width", Fraction(-2)),),
                          premise=("h",))
    here, there = _evidence({"h"}, {"width": 2}), _evidence({"h"}, {"width": 4})
    assert not crossings([onset], {"width": 2}, **here)[0]
    assert crossings([onset], {"width": 2}, there["confirmed"], build=here["build"])[0]
    assert crossings([onset], {"width": 2})[0]
    for names in (frozenset({"h"}), {"h"}):
        with pytest.raises(ValueError, match="not an executed check's reading"):
            crossings([onset], {"width": 2}, names, build=here["build"])
    with pytest.raises(ValueError, match="admits only at the build it executed"):
        crossings([onset], {"width": 2}, here["confirmed"])
    with pytest.raises(ValueError, match="is not the one at ratios"):
        crossings([onset], {"width": 2}, **there)
    unpremised = replace(onset, premise=())
    assert not crossings([unpremised], {"width": 2}, there["confirmed"], build=here["build"])[0]
    with pytest.raises(ValueError, match="an executed check's reading"):       # never built from names,
        Evidence(frozenset({"h"}), here["confirmed"].build)
    assert CheckReading({"h": (2.0,)}, {}, at={"width": 2}).held_at is None     # nor from a reading no check executed
    with pytest.raises(ValueError, match="not this reading's own"):              # nor another reading's
        CheckReading({"h": (2.0,)}, {}, at={"width": 2}, held_at=_evidence({"k"}, {"width": 2})["confirmed"])
    assert pickle.loads(pickle.dumps(here["confirmed"])) == here["confirmed"]

    def key(eps=P402_EPS, base=None, ratios=(("width", 2),), dtype=torch.float32, default=False):
        g = _scaled_mlp(Mono.of(width=-1), 1e-1, eps=eps)
        next(op for op in g.ops if op.kind == "norm").attrs["default_eps"] = default
        return build_key(Build.of(g, dict(ratios), dtype, base))
    assert len({key(), key(eps=1e-5), key(base={"hidden": 64})}) == 3
    assert key(base={"hidden": 64}) == key(ratios=(("width", 4),))     # the same built sizes
    assert key(dtype=torch.float64) == key()       # a fixed epsilon: the dtype is not read
    assert key(default=True, dtype=torch.float64) == key(default=True) != key(default=True, dtype=torch.float16)
    with pytest.raises(ValueError, match="name the dtype the build runs in"):
        key(default=True, dtype=None)


def test_an_odd_nonlinearity_above_a_sum_of_centred_writes_is_not_centred():
    """b1 = W1 h, b2 = W2 relu(b1): each term is centred given x, and so is their sum (linearity), but tanh(b1 + b2)
    is not (a joint sign flip of W1, W2 flips the sum, not b2 alone): executed at h = x + 1 and width 1 (the diagonal
    term carries it; it shrinks with width), E[x . tanh(b1 + b2)] sits many standard errors from zero (about -0.034)
    while E[x . (b1 + b2)] does not. The engine admits the sum alone (h = x in its
    graph: the structure, not the shift, decides)."""
    g = Graph()
    n = g.dim("d", base_size=32, width=1)
    x = g.input("x", n)
    b1 = g.linear(x, n, "W1")
    s = g.add(b1, g.linear(g.act(b1, "relu", name="r"), n, "W2"), "s")
    b = g.act(s, "tanh", name="b")
    assert centred_write(s, x) == frozenset() and centred_write(b, x) is None
    assert declared_base(g.add(x, s, "xs"), g).side == AT_LEAST and declared_base(g.add(x, b, "xb"), g) is None
    torch.manual_seed(0)
    draws = 400_000
    xs, w1, w2 = torch.randn(3, draws, dtype=torch.float64)
    b1 = w1 * (xs + 1)
    s = b1 + w2 * b1.relu()
    for value, centred in ((s, True), (s.tanh(), False)):
        cross = xs * value
        z = float(cross.mean() / (cross.std() / math.sqrt(draws)))
        assert (abs(z) < 4) is centred, z


def _depth_squares(d, name: str, depths, seeds: int) -> dict[int, np.ndarray]:
    """Per stack depth, per seed and layer, ``name``'s mean square in one float64 backward pass of the shipped base
    widths."""
    from tensor_engine.validate import _backward_pass
    stack = next(op.output.name for op in d.graph.ops if op.kind == "depth_stack")
    found = {}
    for depth in depths:
        rows = []
        for seed in range(seeds):
            _, _, _, recording, _ = _backward_pass(
                d.graph, ADAM, _base_sizes(d, 1), {"width": 1}, batch=4, seq=8, seed=seed, base_depth={stack: depth},
                data=None, derivation=d, init_independent_of=())
            rows.append([x.detach().pow(2).mean().item() for x in recording[name]])
        found[depth] = np.array(rows)
    return found


DEPTHS = (2, 4, 8)      # stack depths (the base build's 2 blocks first)
LOWER_SEEDS = 8


def _bounds(d, read: str) -> dict[int, float]:
    """Per stack depth, ``read``'s engine lower side squared: its base value at its derived order along depth."""
    base, order = declared_base(d.graph.tensors[read], d.graph), d.forward[read].get("depth")
    assert base.side == AT_LEAST
    return {depth: (base.value * (depth / DEPTHS[0]) ** order) ** 2 for depth in DEPTHS}


def test_the_depth_reads_lower_sides_hold_on_the_shipped_executor():
    """AttnRes's located divisors (its norms; its keys' sources have no base value, unlocated): at the base build and
    at 2x and 4x its depth, each seed's every layer's read keeps a mean square of at least its engine lower side
    (base value at the derived order), as does a stack pushed twice per block's final read and a stack pushed zero
    writes (exactly the embedding over its count). Their own located branch is confirmed at the base. Observed least
    ratios over seeds and layers (8 seeds): 5.8, 3.4 and 1.35 (the zero stack's: the count's rounding slack).
    Negative controls, each executed below the bound the engine would give it (its centred twin's), which it withholds:
    pushing the read times -1/2 (a write computed from the stack), a partial cancelling the first layer's read (not
    centred given the stack); and a base depth stated as 1 block where 2 execute (the count understated: below its
    own bound)."""
    from tensor_engine.validate import at_measurement, floor_branch
    d = derive_for(at_measurement(attnres_graph(), dict(ATTNRES_BASE), {"stack": 2}, batch=4, seq=8), ADAM)
    located = _located(d)
    keys = {"read_attn0", "read_mlp0", "read_attn1", "read_mlp1", "read_out"}
    assert {name for name, at in located.items() if at is None} == keys
    norms = {name for name in located if name not in keys}
    assert norms == {"ln_attn0", "ln_mlp0", "ln_attn1", "ln_mlp1", "ln_f"}
    assert floor_branch(ShippedModel(d, ADAM, dict(ATTNRES_BASE), {"stack": 2}, batch=2, seq=8, inputs_are_data=True),
                        seeds=SEEDS).confirmed
    held = [(d, _norm(d, name).inputs[0].name) for name in norms]
    held += [(derive_for(_stack(pushes=2), ADAM), "read_out"), (derive_for(_stack("zero"), ADAM), "read_out")]
    for model, read in held:
        bounds = _bounds(model, read)
        for depth, squares in _depth_squares(model, read, DEPTHS, LOWER_SEEDS).items():
            assert (squares >= bounds[depth]).all(), (read, depth, squares / bounds[depth])
    controls = [(_stack("self"), _stack(), "read_out", slice(None)),
                (_stack(partial="cancel"), _stack(partial="fresh"), "reada", 0),
                (_stack("zero", blocks=1), _stack("zero", blocks=1), "read_out", slice(None))]
    for control, twin, read, layers in controls:
        bound = _bounds(derive_for(twin, ADAM), read)[DEPTHS[0]]
        squares = _depth_squares(derive_for(control, ADAM), read, DEPTHS[:1], LOWER_SEEDS)[DEPTHS[0]]
        assert (squares[:, layers] < bound).all(), (read, squares / bound)
    for control, read in ((_stack("self"), "read_out"), (_stack(partial="cancel"), "reada")):
        graph = derive_for(control, ADAM).graph
        assert declared_base(graph.tensors[read], graph) is None


def test_a_divisor_is_located_at_its_blocks_earliest_layer_too(monkeypatch):
    """At AttnRes's earliest layer each read is over O(1) sources (forward 1, against the representative's L^-1): its
    norms' moments are flat along depth there and the earliest reading adds no end (the representative's divisor
    crosses first). With no shipped graph known to record an earliest layer's own end, the reading's other half runs
    on a synthetic forward (named as such): a read falling like L^-2 there adds that layer's own end, stated under
    `EARLIEST_LAYER`, on the rows resting on it."""
    from tensor_engine import solve
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.validate import at_measurement
    seen = []

    def spy(graph, fwd, earliest, represented, assumptions):
        found = original(graph, fwd, earliest, represented, assumptions)
        seen.append((graph, fwd, earliest, represented, assumptions, found))
        return found
    original = solve._earliest_eps_crossovers
    monkeypatch.setattr(solve, "_earliest_eps_crossovers", spy)
    derive_for(at_measurement(attnres_graph(), dict(ATTNRES_BASE), {"stack": 2}, batch=4, seq=8), ADAM)
    graph, fwd, earliest, represented, assumptions, found = seen[0]
    ((names, at),) = earliest.items()
    reads = {t: v for t, v in at.items() if t.producer.kind == "depth_read"}
    assert reads and all(v == ONE and fwd[t] == Mono.of(depth=-1) for t, v in reads.items()) and found == {}
    read = graph.tensors["read_attn0"]
    falling = original(graph, fwd, {names: {**at, read: Mono.of(depth=-2)}}, represented, assumptions)
    (end,) = [c for c in falling["forward", "ln_attn0"] if c.tensor == "ln_attn0"]
    base = declared_base(read, graph).value
    assert end.claim == FLOORED_DIVISOR and solve.EARLIEST_LAYER in end.under
    assert end.crossover == pytest.approx((base ** 2 / 1e-12) ** 0.25)
    assert any(c == end for key, cs in falling.items() if key[0] == "grad" for c in cs)

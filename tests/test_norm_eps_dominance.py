"""`validate.norm_eps_dominance` checks `assumptions.NORM_EPS_DOMINANCE` at init: it confirms the default epsilons, it
refutes exactly where an epsilon passes the smallest row moment the null runs measure (the claim's eps <= ms), on every
kind of op stating it, and it leaves unmeasured what it cannot read."""
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive, derive_for, parameterize, roles, torch_ops
from tensor_engine.assumptions import NORM_EPS_DOMINANCE, NORM_EPS_DOMINANCE_BEYOND_SAMPLE, Rung
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.exponents import ONE
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.primitives import PRIMITIVES, depth_read, of
from tensor_engine.primitives.base import Primitive
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import ShippedModel, UserModule, Verdict, _ModuleRecorder, norm_eps_dominance

SEEDS = 3
TRANSFORMER = {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
NORM_MLP = {"in": 16, "hidden": 32, "out": 8}


def test_the_init_part_is_checked_and_the_remainder_stated_beside_it():
    assert NORM_EPS_DOMINANCE.rung is Rung.CHECKED and NORM_EPS_DOMINANCE_BEYOND_SAMPLE.rung is Rung.STATED
    names = [s.name for s in derive(deep_transformer(modern=True)).stated]
    assert NORM_EPS_DOMINANCE.name in names and NORM_EPS_DOMINANCE_BEYOND_SAMPLE.name in names


def test_every_primitive_with_an_eps_moment_executes_its_statistic():
    with_moment = [p for p in PRIMITIVES.values() if type(p).eps_moment is not Primitive.eps_moment]
    assert with_moment
    for p in with_moment:
        assert type(p).eps_statistic is not Primitive.eps_statistic, p.kind


def _shipped(graph, base, depth=None, **kwargs):
    return ShippedModel(derive_for(graph, ADAM, init_independent_of=("depth",)), ADAM, base, depth, **kwargs)


def _stating(d, kind):
    return {op.output.name for op in d.graph.ops if op.kind == kind and NORM_EPS_DOMINANCE in of(op).stated(op)}


@pytest.mark.parametrize("graph, base, depth", [
    (lambda: deep_transformer(modern=True), TRANSFORMER, {"stream": 2}),           # norms
    (lambda: deep_transformer(stream="normalized"), TRANSFORMER, {"stream": 2}),   # and renormalised residuals
    (attnres_graph, dict(ATTNRES_BASE), {"stack": 2}),                                # and a depth read's keys
], ids=["prenorm", "normalized", "attnres"])
def test_default_epsilons_are_dominated_on_every_op_resting_on_it(graph, base, depth):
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
    g.loss(g.linear(h, d_out, "W_out"))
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
    g.loss(g.linear(g.norm(h, "norm", eps=1e-6), d_out, "W_out"))
    return g


@pytest.mark.parametrize("base_factor", [1.0, 1e-4], ids=["unit", "small"])
def test_a_width_constant_moment_keeps_its_eps_regime_at_every_width(base_factor):
    """A moment of exponent 0 on every axis has no eps crossover: the regime its base constant sets (the engine's
    predicted moment against eps) is the check's verdict at the base build and at 4x its width alike."""
    d = derive_for(_scaled_norm(base_factor), ADAM)
    op = next(op for op in d.graph.ops if op.output.name == "norm")
    moment, eps = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs])
    assert not moment.axes and not {name for name, _ in d.eps_crossovers()} & {"norm"}
    for k in (1, 4):
        base = {**NORM_MLP, "hidden": NORM_MLP["hidden"] * k}
        model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}))
        dominated = model.predicted_rms(1)["scaled"][0] ** 2 < eps
        found = norm_eps_dominance(_shipped(d.graph, base, batch=4, seq=4), seeds=SEEDS)
        assert set(found.refuted) == ({"norm"} if dominated else set()) and found.confirmed is not dominated


@pytest.mark.parametrize("graph, base, depth, kind, module, constant", [
    (lambda: deep_transformer(stream="normalized"), TRANSFORMER, {"stream": 2}, "residual", torch_ops,
     "NORMALIZED_EPS"),
    (attnres_graph, dict(ATTNRES_BASE), {"stack": 2}, "depth_read", depth_read, "KEY_EPS"),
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
    assert not Verdict({}, {}).confirmed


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


def _module_read(norm, net=DENSE):
    module, example, layout = net

    def read(eps):
        def build(width):
            return module(width, lambda n: norm(n, eps=eps))
        traced = trace(build, example, (16, 32), layout)
        d = derive(traced.graph)
        return norm_eps_dominance(UserModule(build, example, traced, d, parameterize(d, ADAM)), seeds=SEEDS)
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
    traced = trace(build, example, (16, 32), layout)
    traced.executed_layouts.clear()
    d = derive(traced.graph)
    found = norm_eps_dominance(UserModule(build, example, traced, d, parameterize(d, ADAM)), seeds=1)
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
    assert Verdict({"norm": (2.0, float("nan"))}, {}).refuted == ("norm",)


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
    traced = trace(build, example, None, {"x": "BF"}, axes={"width": (32, 64), "depth": (1, 2)})
    return build, example, traced, derive(traced.graph)


@pytest.mark.parametrize("kind", SMALL_STREAMS)
def test_the_module_check_reads_the_stream_entering_a_block_not_leaving_it(kind):
    build, example, traced, d = _pre_norm_stack(kind)
    found = norm_eps_dominance(UserModule(build, example, traced, d, parameterize(d, ADAM)), seeds=SEEDS)
    assert len(found.margins) == 1 and found.refuted == tuple(found.margins) and not found.confirmed


@pytest.mark.parametrize("depth", [1, 3])
def test_the_recorded_stream_is_each_blocks_input(depth):
    build, example, traced, _ = _pre_norm_stack("rms_small_multiplier")
    model = build(32, depth)
    inputs = example(model)
    recorder = _ModuleRecorder(model, inputs, traced.stack_outside)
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
    g.loss(g.linear(h, d_out, "W_out"))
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
        traced = trace(build, example, (16, 32), {"x": "BF"})
        d = derive(traced.graph)
        return norm_eps_dominance(UserModule(build, example, traced, d, parameterize(d, ADAM)), seeds=SEEDS)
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


def _default_eps_case():
    def example(model):
        return (torch.randn(8, 16),)
    traced = trace(_ScaledDefaultEps, example, (16, 32), {"x": "BF"})
    return example, traced, derive(traced.graph)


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


def test_the_shipped_check_reads_a_default_eps_at_the_dtype_the_module_runs():
    example, traced, d = _default_eps_case()
    assert _module_attenuation(traced, d, example) < 0.5
    assert not norm_eps_dominance(ShippedModel(d, ADAM, batch=8, seq=1), seeds=SEEDS).confirmed
    declared = norm_eps_dominance(ShippedModel(d, ADAM, batch=8, seq=1, inputs_are_data=True), seeds=SEEDS)
    assert declared.refuted and not declared.unmeasured       # the float64 executor reads the module's float32 eps


def test_negative_control_the_module_check_refutes_a_default_eps_the_module_attenuates_at():
    example, traced, d = _default_eps_case()
    assert _module_attenuation(traced, d, example) < 0.5
    found = norm_eps_dominance(UserModule(_ScaledDefaultEps, example, traced, d, parameterize(d, ADAM)), seeds=SEEDS)
    assert found.refuted and not found.confirmed

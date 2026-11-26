"""`premise_checks.norm_eps_dominance` checks `assumptions.NORM_EPS_DOMINANCE` at init: it confirms the default
epsilons, it refutes exactly where an epsilon passes the smallest row moment the null runs measure (the claim's
eps <= ms), on every kind of op stating it, and it leaves unmeasured what it cannot read."""
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive, derive_for, parameterize, roles, torch_ops
from tensor_engine.assumptions import EPS_ATTENUATED_ROWS, NORM_EPS_DOMINANCE, NORM_EPS_DOMINANCE_BEYOND_SAMPLE, Rung
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.frontend import canonical_graph, trace
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.primitives import PRIMITIVES, depth_read, of
from tensor_engine.primitives.base import Primitive
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.premise_checks import norm_eps_dominance
from tensor_engine.validate import ShippedModel, UserModule, CheckReading, Outcome, _ModuleRecorder
from tests.premise_fixtures import shipped

SEEDS = 3
TRANSFORMER = {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
NORM_MLP = {"in": 16, "hidden": 32, "out": 8}


def test_the_init_part_is_checked_and_the_remainder_stated_beside_it():
    assert NORM_EPS_DOMINANCE.rung is Rung.CHECKABLE and NORM_EPS_DOMINANCE_BEYOND_SAMPLE.rung is Rung.STATED
    names = [s.name for s in derive(deep_transformer(modern=True)).stated]
    assert NORM_EPS_DOMINANCE.name in names and NORM_EPS_DOMINANCE_BEYOND_SAMPLE.name in names


def test_every_primitive_with_an_eps_moment_executes_its_statistic():
    with_moment = [p for p in PRIMITIVES.values() if type(p).eps_moment is not Primitive.eps_moment]
    assert with_moment
    for p in with_moment:
        assert type(p).eps_statistic is not Primitive.eps_statistic, p.kind


def _shipped(graph, base, depth=None, **kwargs):
    """``graph`` derived with inits independent of depth (a depth factor sits in a derived multiplier), executed."""
    return shipped(graph, base, depth, init_independent_of=("depth",), **kwargs)


def _stating(d, kind):
    return {op.output.name for op in d.graph.ops if op.kind == kind and NORM_EPS_DOMINANCE in of(op).stated(op)}


@pytest.mark.parametrize("graph, base, depth", [
    (lambda: deep_transformer(modern=True), TRANSFORMER, {"stream": 2}),           # norms
    (lambda: deep_transformer(stream="normalized"), TRANSFORMER, {"stream": 2}),   # and renormalised residuals
    (lambda: attnres_graph(branch_scale=None), dict(ATTNRES_BASE), {"stack": 2}),   # and a depth read's keys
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
    check, stated = NORM_EPS_DOMINANCE.check, (NORM_EPS_DOMINANCE,)
    assert not CheckReading(check, {}).confirmed and not CheckReading(check, {}).consistent
    empty = CheckReading(check, {"op": stated}, {"op": ()})
    assert not empty.confirmed and empty.unmeasured == {"op": "no observation"}
    assert empty.outcomes == {"op": Outcome.UNMEASURED}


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
        traced = trace(build, example, (16, 32), layout)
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
    traced = trace(build, example, (16, 32), layout)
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
    found = CheckReading(NORM_EPS_DOMINANCE.check, {"norm": (NORM_EPS_DOMINANCE,)}, {"norm": (2.0, float("nan"))},
                         reads={"norm": 2})
    assert found.refuted == ("norm",) and found.outcomes == {"norm": Outcome.REFUTED}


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
    traced = trace(_ScaledDefaultEps, example, (16, 32), {"x": "BF"})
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
    g.loss(g.linear(s, vocab, "U"))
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
    g.loss(g.linear(g.norm(x, "ln", eps=eps), v, "U"))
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
    traced = trace(build, example, (16, 32), {"x": "BF"})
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
    g.loss(g.linear(g.norm(x, "ln", eps=eps), v, "U"))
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


DELTA = {"in": 8, "d": 16, "heads": 4, "dk": 4, "dv": 4, "hv": 16, "out": 8}
DELTA_BATCH = 64        # enough position-0 rows that one holds the smallest moment


def _normalised_delta_read(eps: float) -> Graph:
    """Gated DeltaNet's read (L2-normalised q, k; sigmoid beta; per-head decay) under a head-wise RMS norm over dv."""
    g = Graph()
    d_in, d, heads = g.dim("in"), g.dim("d", width=1), g.dim("heads", width=1)
    dk, dv, hv, out = g.dim("dk"), g.dim("dv"), g.dim("hv", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), d, "W_in"), "h")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    v = g.linear(h, (heads, dv), "W_v")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads,), "a_proj"), "bounded_decay", "decay")
    o = g.norm(g.delta_rule(q, k, v, decay, beta, "o"), "o_norm", gain=False, over=(dv,), eps=eps)
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), out, "W_out"))
    return g


def _delta_read(eps: float):
    return norm_eps_dominance(_shipped(_normalised_delta_read(eps), DELTA, batch=DELTA_BATCH, seq=4,
                                       inputs_are_data=True), seeds=SEEDS)


def test_a_normalised_delta_read_leaves_out_its_declared_rows_and_bounds_every_other():
    """The delta rule declares position 0 vanishing (`DeltaRule.vanishing_rows`): the norm reading it states
    `EPS_ATTENUATED_ROWS` and the check reports those rows instead of refuting on them, at an eps above their smallest
    moment; an eps above a later position's moment (planted) still refutes, and the q, k norms keep every row."""
    model = _shipped(_normalised_delta_read(1.0), DELTA, batch=DELTA_BATCH, seq=4, inputs_are_data=True)
    op = next(op for op in model.derivation.graph.ops if op.output.name == "o_norm")
    stating = {o.output.name for o in model.derivation.graph.ops if EPS_ATTENUATED_ROWS in of(o).stated(o)}
    assert stating == {"o_norm"}
    first, later = [], []
    for seed in range(SEEDS):
        for xs, w, ctx in model.executions([op], seed)[op]:
            moment = of(op).eps_statistic(op, xs, w, ctx)[0]
            first.append(moment[:, 0].min().item())
            later.append(moment[:, 1:].min().item())
    assert min(first) < min(later)          # a declared row holds the smallest moment: its exclusion decides
    eps = (min(first) * min(later)) ** 0.5
    found = _delta_read(eps)
    assert found.confirmed and "o_norm" not in found.partial
    assert found.margins["o_norm"] == pytest.approx(tuple(m / eps for m in later))
    assert found.excluded == {"o_norm": f"{SEEDS * DELTA_BATCH * DELTA['heads']} rows at the leading positions its input's "
                                        f"producer declares vanishing, read under {EPS_ATTENUATED_ROWS.name!r}"}
    planted = _delta_read(2 * min(later))
    assert set(planted.refuted) == {"o_norm"} and planted.excluded.keys() == {"o_norm"}


def _delta_replayed(kept):
    """The delta read's norm reading its seed-0 executions with ``kept`` (an index) applied to each input."""
    model = _shipped(_normalised_delta_read(1.0), DELTA, batch=DELTA_BATCH, seq=4, inputs_are_data=True)
    op = next(op for op in model.derivation.graph.ops if op.output.name == "o_norm")
    runs = [([xs[0][kept]], w, ctx) for xs, w, ctx in model.executions([op], 0)[op]]
    return norm_eps_dominance(Replayed(model.derivation, lambda ops, seed: {o: runs for o in ops}), seeds=1)


def test_a_read_whose_every_row_is_declared_vanishing_is_reported_under_them():
    """Only position 0 executed: every row is read under `EPS_ATTENUATED_ROWS`, the site unmeasured as such with its
    rows counted, not read as one with no row above its rounding floor."""
    found = _delta_replayed((slice(None), slice(0, 1)))
    assert found.unmeasured == {"o_norm": "every sampled row lies at the leading positions its input's producer "
                                          f"declares vanishing, read under {EPS_ATTENUATED_ROWS.name!r}"}
    assert found.excluded == {"o_norm": f"{DELTA_BATCH * DELTA['heads']} rows at the leading positions its input's "
                                        f"producer declares vanishing, read under {EPS_ATTENUATED_ROWS.name!r}"}


def test_declared_vanishing_rows_are_located_on_the_executed_position_axis_or_refused():
    """With the position axis dropped from the executed input, no axis leads the declared rows: refused (unmeasured),
    never read off another axis (the heads)."""
    found = _delta_replayed((slice(None), 0))
    assert "o_norm" not in found.margins and not found.excluded
    assert found.unmeasured == {"o_norm": "o: its executed layout ('batch', 'heads', 'dv') places no single "
                                          "position axis to lead its vanishing rows"}

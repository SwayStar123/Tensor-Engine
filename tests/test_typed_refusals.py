"""Every failure of the public path over the zoo models and the fuzzer's graphs is a typed refusal with a reason
(`errors.REFUSALS`): a bug (a raw NotImplementedError, KeyError, IndexError ...) fails here. The path runs through the
derivation (`derive_for`, `parameterize`), the executor (`validate.measure`) and the TP limit (`limit_reference`); a
limit refusal may also come back as a run refusal in the reference's `out_of_reach`."""
import functools
import inspect
import random

import pytest
import torch
from torch import nn

from experiments.fuzz.graphs import OPTIMIZERS, build, random_recipe
from tensor_engine import derive_for, parameterize, validate
from tensor_engine.calculus import LION, ADAM
from tensor_engine.frontend import Traced, canonical_graph
from tensor_engine.graph import Graph
from tensor_engine.errors import (REFUSALS, DerivationError, FrontendError, LimitRefusal,
                                  UnsupportedMeasurementError)
from tensor_engine.model_zoo import models
from tensor_engine.torch_model import MissingBaseDepth
from tensor_engine.tp.reference import limit_reference
from tests import derivation_grid
from tools.behaviour_dump import graph_lines

REQUIRED = {"dropout_stack": {"alpha": 0}, "prenorm_tanh_stack": {"alpha": 0}, "topk_moe": {"growing_experts": True}}
ZOO = {name: fn for name, fn in inspect.getmembers(models, inspect.isfunction) if fn.__module__ == models.__name__}
EVERY_OPTIMIZER = tuple(OPTIMIZERS.values())


def refusal_or_none(graph, optimizer):
    """The typed refusal the public path raises on ``graph`` under ``optimizer``, None if it derives and parameterizes."""
    try:
        parameterize(derive_for(graph, optimizer), optimizer)
    except Exception as error:
        assert isinstance(error, REFUSALS), f"{type(error).__name__}: {error}"
        assert str(error).strip(), f"{type(error).__name__} refuses without a reason"
        return error
    return None


def zoo_graph(name):
    built = ZOO[name](**REQUIRED.get(name, {}))
    return built[0] if isinstance(built, tuple) else built    # slow_stream also returns its scales


# zoo model -> its `derivation_grid` graph: the derivation golden derives and parameterizes these default builds and
# pins the whole result
GOLDEN_GRAPHS = {"attention_block": "attn_plain", "deep_transformer": "deep", "hdit_graph": "hdit",
                 "hourglass": "hourglass", "mlp": "mlp2_relu", "readout_into_stack": "readout_stack",
                 "transformer": "transformer"}
GOLDEN = {(name, optimizer) for name in GOLDEN_GRAPHS for optimizer in ("sgd", "adam", "muon")}


def test_the_zoo_cases_left_to_the_golden_are_its_graphs_and_optimizers():
    """Each skipped zoo case's default build is its golden grid graph, under the same optimizer."""
    for name, grid in GOLDEN_GRAPHS.items():
        assert graph_lines(zoo_graph(name)) == graph_lines(derivation_grid.GRAPHS[grid]()), name
    assert all(OPTIMIZERS[o] is derivation_grid.OPTIMIZERS[o] for _, o in GOLDEN)


@pytest.mark.parametrize("name, optimizer", [(name, o) for name in sorted(ZOO) for o in EVERY_OPTIMIZER
                                             if (name, o.name) not in GOLDEN], ids=lambda x: getattr(x, "name", x))
def test_zoo_models_derive_or_refuse_with_a_reason(name, optimizer):
    refusal_or_none(zoo_graph(name), optimizer)


# Executed base sizes: 8 where a dim declares none; a model whose dims constrain each other (heads * head_dim =
# d_model, a concat's extent) names them. Test data, as the zoo's models are.
EXECUTED = {"kv_heads": 1, "heads": 2, "head_dim": 4, "heads0": 2, "heads1": 4, "w1": 16, "w0x4": 32, "cat": 16}
MEASURE = {"seeds": 1, "batch": 2, "seq": 2}
LIMIT = {"lr": 1e-2, "steps": 1, "robust": 0, "virtual": 32, "sample": 128}
DEPTH = 2


def executed_sizes(graph) -> dict:
    return {name: d.base_size or EXECUTED.get(name, 8) for name, d in graph.dims.items()}


def executor_refusals(graph, optimizer) -> set:
    """The typed refusals of `validate.measure` along every scaling axis and of `limit_reference` on ``graph``, each
    checked; the graph's stacks are given ``DEPTH`` blocks."""
    try:
        d = derive_for(graph, optimizer)
    except REFUSALS as error:
        return {type(error)}            # no derivation to execute (the stage `refusal_or_none` checks)
    base, depth, found = executed_sizes(graph), {}, set()
    for axis in sorted(graph.scaling_axes):
        while True:
            try:
                validate.measure(graph, optimizer, axis, (1.0, 2.0), base, depth, derivation=d, **MEASURE)
            except MissingBaseDepth as missing:     # a stack the caller names its base blocks of
                assert missing.stream not in depth, missing
                depth[missing.stream] = DEPTH
                continue
            except Exception as error:
                assert isinstance(error, REFUSALS), f"measure {axis}: {type(error).__name__}: {error}"
                assert str(error).strip(), f"{type(error).__name__} refuses without a reason"
                found.add(type(error))
            break
    try:
        reference = limit_reference(d, base, base_depth=depth, **LIMIT)
    except Exception as error:
        assert isinstance(error, REFUSALS), f"limit_reference: {type(error).__name__}: {error}"
        found.add(type(error))
    else:
        by_name = {c.__name__: c for c in REFUSALS}
        kinds = [o.kind for o in reference.out_of_reach if o.category == "run refusal"]
        assert set(kinds) <= {*by_name, "unsettled"}, kinds     # `unsettled`: no rules to run, not an error
        found |= {by_name[k] for k in kinds if k in by_name}
    return found


@functools.cache
def zoo_refusals(name, optimizer_name) -> frozenset:
    return frozenset(executor_refusals(zoo_graph(name), OPTIMIZERS[optimizer_name]))


# A few small cases, about 30 s together, that between them reach every layer's refusal: the limit declines a graph
# (cat_norm, lookup_mlp, topk_moe), the executor an optimizer (copy_sum under HyperP's sphere) and the derivation a
# graph (fuzz seed 12 does not settle).
FAST_CASES = (("mlp", "adam"), ("cat_norm", "sgd"), ("lookup_mlp", "adam"), ("topk_moe", "adam"), ("copy_sum", "hyperp"))
FAST_FUZZ = 12


@pytest.mark.parametrize("name, optimizer", FAST_CASES)
def test_fast_executor_and_limit_stages_refuse_with_a_reason(name, optimizer):
    zoo_refusals(name, optimizer)


def test_the_fast_cases_reach_every_layers_refusal():
    reached = set().union(*(zoo_refusals(*case) for case in FAST_CASES))
    reached |= executor_refusals(build(random_recipe(random.Random(FAST_FUZZ))), ADAM)
    assert {DerivationError, LimitRefusal, UnsupportedMeasurementError} <= reached, reached


def test_axis_links_joining_different_dims_are_a_limit_refusal(monkeypatch):
    from tensor_engine.model_zoo.models import copy_sum
    from tensor_engine.primitives import of
    from tensor_engine.tp.spaces import index_spaces
    graph = copy_sum()
    op = next(op for op in graph.ops if op.kind == "linear")
    primitive = type(of(op))
    declared = primitive.axis_links
    last = len(op.output.dims) - 1
    assert op.inputs[0].dims[0] != op.output.dims[last]

    def joining_different_dims(self, other):
        return (*declared(self, other), (("in", 0, 0), ("out", last))) if other is op else declared(self, other)

    monkeypatch.setattr(primitive, "axis_links", joining_different_dims)
    with pytest.raises(LimitRefusal, match="join different dims"):
        index_spaces(graph)


def test_a_prefixed_refusal_keeps_a_subclass_callers_catch_by_name():
    from tensor_engine.errors import ScaleTooComplex, reraise_prefixed
    with pytest.raises(DerivationError, match="^p: x$") as plain:
        reraise_prefixed(DerivationError("x"), "p: ")
    assert type(plain.value) is DerivationError
    with pytest.raises(ScaleTooComplex, match="^x$"):
        reraise_prefixed(ScaleTooComplex("x"), "p: ")
    with pytest.raises(ValueError, match="^p: x$"):
        reraise_prefixed(ValueError("x"), "p: ")


# ----- single refusal sites, each reached through the most public API that gets there ------------------------------

def _traced_gain(forward_gain):
    """A traced one-gain module whose stored gain reaches the output through ``forward_gain(self)``."""
    from tensor_engine.frontend import trace

    class Gained(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.gain = nn.Parameter(torch.ones(4))
            self.register_buffer("ramp", torch.arange(4.0))

        def forward(self, x):
            return x * forward_gain(self)

    return trace(Gained, lambda m: (torch.randn(2, 4),), (4, 8), {"x": "BF"})


def test_a_parameter_map_that_is_not_uniform_at_init_is_a_derivation_error():
    from types import SimpleNamespace
    from tensor_engine.primitives.gain import Gain

    op = next(op for op in _traced_gain(lambda m: m.gain + m.ramp).graph.ops if op.kind == "gain")
    ctx = SimpleNamespace(init_scale=lambda operation: 1.0, numel=lambda dims: 4, multiplier=lambda operation: 3.0,
                          base_std={}, unit=False)
    with pytest.raises(DerivationError, match="uniform finite values and derivatives at initialization"):
        Gain().predict(op, [(1.0, 0.0)], ctx)


def test_a_score_bias_on_scores_that_are_not_pairwise_is_a_limit_refusal():
    from tensor_engine.graph import Graph
    g = Graph()
    d, hd, heads = g.dim("d", width=1), g.dim("head_dim"), g.dim("heads", width=1)
    feats, classes, rows = g.dim("feats"), g.dim("classes"), g.dim("rows", base_size=2)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W")
    project = lambda name: g.linear(h, (heads, hd), name)       # noqa: E731
    scores = g.contract(project("W_q"), project("W_k"), over=hd, name="scores")
    attended = g.attend(g.softmax(scores, "probs"), project("W_v"), "attn")      # (B, P, heads, head_dim): no keys
    g.loss(g.linear(g.reshape(g.score_bias(attended, "sb", rows, [[0, 1, 0, 1]] * 4), (d,), "merge"), classes, "W_o"))
    base = {"feats": 8, "d": 8, "classes": 8, "rows": 2, "heads": 2, "head_dim": 4}
    reference = limit_reference(derive_for(g, ADAM), base, base_depth={}, **LIMIT)
    (refused,) = [o for o in reference.out_of_reach if o.category == "run refusal"]
    assert refused.kind == "LimitRefusal" and "score_bias needs pairwise (B, P, K) scores" in refused.reason


def test_a_stacked_optimizer_state_has_no_adam_metric():
    from tensor_engine.probes import gradient_noise_scale
    from tensor_engine.torch_optim import EngineOptimizer

    model = nn.Module()
    model.w = nn.Parameter(torch.randn(3, 4, 5, dtype=torch.float64))
    optimizer = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "eps": 1e-8, "params": [model.w], "lr": 0.05,
                                  "direction": "adam", "group_ndim": 1, "out_ndim": 1}])
    model.w.grad = torch.randn_like(model.w)
    optimizer.step()
    gradients = [{model.w: torch.randn_like(model.w)} for _ in range(3)]
    with pytest.raises(UnsupportedMeasurementError, match="stacked .per-member. optimizer state"):
        gradient_noise_scale(model, gradients, optimizer)


@pytest.mark.parametrize("call, message", [
    (lambda c, f: c.scalar_moments("f", f, 0.0, 0.5), "f: the correlation is undefined at zero input RMS"),
    (lambda c, f: c.scalar_moments("f", f, 1.0, 0.5), "f: the correlation is undefined: second moment zero"),
    (lambda c, f: c.act_corr_map("relu", 0.0, derivative=True)(0.5),
     "act_corr_map is undefined for relu at zero input RMS"),
    (lambda c, f: c.act_corr_map("abs", 1e-200, derivative=True)(0.5),
     "abs: the correlation input variance underflows"),
], ids=["zero-rms", "zero-moment", "derivative-zero-rms", "derivative-variance-underflow"])
def test_an_activation_correlation_with_no_scale_is_a_derivation_error(call, message):
    import numpy as np
    from tensor_engine import constants
    with pytest.raises(DerivationError, match=message):
        call(constants, np.zeros_like)


def test_a_piecewise_quantity_has_no_value():
    from tensor_engine.exponents import Mono, mono_max
    from tensor_engine.precision.quantity import Quantity
    with pytest.raises(DerivationError, match="a value needs one power law"):
        Quantity(mono_max([Mono.of(width=1), Mono.of(depth=1)]), 1.0).at({})


def test_a_rounding_variance_over_an_undetermined_input_is_a_derivation_error():
    from tensor_engine import Mono
    from tensor_engine.formats import BF16
    from tensor_engine.precision.quantity import Quantity
    from tensor_engine.precision.rounding import RoundingNoise
    from tensor_engine.sde import Undetermined
    record = RoundingNoise("W", BF16, Undetermined("step RMS: open"), Quantity(Mono()), Quantity(Mono()),
                           Mono(), Mono(), ())
    with pytest.raises(DerivationError, match="W: undetermined .step RMS: open."):
        record.variance({})


def test_a_runtime_slice_that_leaves_the_axis_fails_in_the_executor_under_the_frontends_wrap():
    from tests.test_frontend_gather import Conv, _conv
    from tests.test_frontend_reach import _check_at
    crop = lambda x: 3 * x.shape[2] - 6        # noqa: E731    (in the axis at the traced 4 positions, past it at 6)
    with pytest.raises(FrontendError, match="the slice's bounds leave the axis or cross") as refusal:
        _check_at(Conv(8, crop), (torch.randn(2, 3, 6),), _conv(crop))
    assert isinstance(refusal.value.__cause__, UnsupportedMeasurementError)


def test_a_table_sized_by_a_runtime_extent_fails_in_the_executor_at_another_extent():
    from tests.test_frontend_gather import EXAMPLES, NODES, LikeNodes
    from tests.test_frontend_reach import _check_at
    from tensor_engine.frontend import trace
    traced = trace(lambda width: LikeNodes(width, "index_add"), EXAMPLES["TF"], (8, 16), {"x": "TF"})
    with pytest.raises(FrontendError, match="follow a runtime extent of") as refusal:
        _check_at(LikeNodes(8, "index_add"), (torch.randn(NODES + 2, 4),), traced)
    assert isinstance(refusal.value.__cause__, UnsupportedMeasurementError)


def test_a_proof_search_past_its_budget_is_a_derivation_error(monkeypatch):
    from tensor_engine import uniqueness
    from tensor_engine.model_zoo.models import mlp
    derivation = derive_for(mlp(), ADAM)
    monkeypatch.setattr(uniqueness, "MAX_LPS", 0)       # the natural budget (50000 LPs) is out of a test's reach
    with pytest.raises(DerivationError, match="proof search over the desiderata's alternatives is too large"):
        derivation.uniqueness()


def test_a_block_count_shrinking_along_the_ray_is_a_derivation_error():
    from fractions import Fraction
    from tensor_engine import lipschitz as L, lipschitz_growth as G
    from tensor_engine.exponents import Mono
    stack = L.Stack("s", Mono.of(width=-1), 4, None, None, frozenset(), {})
    with pytest.raises(DerivationError, match="s: a block count shrinking along the ray"):
        G.blocks_product(1 + L.const(0.3, Mono.of(depth=-1)), stack, {"width": Fraction(1)}, {}.__getitem__)


def test_rope_over_two_position_axes_is_a_derivation_error():
    from tensor_engine.graph import Graph
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 3, 5, d)       # a spatial grid: two position axes
    with pytest.raises(DerivationError, match="rot: rope requires exactly one verified position axis"):
        g.rope(x, "rot", over=d)


def test_max_pooling_over_an_infinite_entry_is_a_limit_refusal():
    from tensor_engine.graph import DENSE, Graph
    g = Graph()
    width, out = g.dim("width", width=1), g.dim("out")
    h = g.offset(g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in"), "inf", value=float("inf"))
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    pooled = g.spatial_pool(spatial, "max_pool", {"kind": "max", "kernel_size": 2}, input_sizes=(2, 16, 2, 2))
    tokens = g.reshape(pooled, pooled.dims, "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 1, width), source_batch_axis=0)
    g.loss(g.linear(tokens, out, "W_out"))
    reference = limit_reference(derive_for(g, ADAM), {"in": 8, "width": 16, "out": 8}, base_depth={}, **LIMIT)
    (refused,) = reference.out_of_reach
    assert refused.kind == "LimitRefusal" and "max pooling over a non-finite entry has no limit selection" in refused.reason


def test_a_ratchet_path_of_an_unfrozen_state_is_a_derivation_error():
    from tensor_engine.compounding import ratchet_path
    from tensor_engine.formats import BF16
    with pytest.raises(DerivationError, match="exceeds u/2 = 0.001953125: the state is not frozen"):
        ratchet_path([1.0], 0.5, 1.0, BF16)


def test_a_mix_with_target_dims_and_pair_values_is_a_derivation_error():
    from tensor_engine import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    a, b, t = g.dim("a"), g.dim("b"), g.dim("t")
    weights, values = g.input("w", (a, t), encoding="dense"), g.input("v", (a, b), encoding="dense")
    with pytest.raises(DerivationError, match="mix m: target dims and pair values together are not supported"):
        g.mix(weights, values, a, "m", keys=Mono.of(seq=1))


def test_a_batch_ratio_that_renders_a_beta_below_zero_is_a_derivation_error():
    from tensor_engine import Mono
    from tensor_engine.calculus import Chain, Elementwise, MemoryClocks
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.sde import TrainingScale
    from tensor_engine.torch_bridge import param_groups
    # a moving gap shrinks with batch and horizon (6bad609500)
    gap, horizon = Mono.of(batch=-1, tokens=-1), Mono.of(batch=1, tokens=-1)
    optimizer = Chain(Elementwise(), memory_clocks=MemoryClocks(gap, gap))
    graph = mlp(biases=False)
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                             mean_noise_ratio=1, stationary_mean_response=Mono(), integrated_covariance=-horizon)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=training)["W_h1"]
    with pytest.raises(DerivationError, match=r"W_h1: rendered beta1=-1\.0\d* is outside \[0, 1\)"):
        param_groups({"W_h1": nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                     {"width": 1, "batch": 1 / 200, "tokens": 1}, 1.0, optimizer=optimizer, graph=graph,
                     base_eps=1e-8, base_betas=(0.99, 0.999), base_weight_decay=0.0)


def test_a_seed_with_zero_rms_has_no_log_slope(monkeypatch):
    """Forces the branch: a real run does not draw an exact zero in one seed only, so one seed's value is zeroed."""
    from tensor_engine.model_zoo.models import mlp
    real = validate.measure

    def with_a_zero_seed(*args, **kwargs):
        derivation, rules, data, executed = real(*args, **kwargs)
        first = next(iter(data))
        data[first][("forward", "h0")] = (0.0, *data[first][("forward", "h0")][1:])
        return derivation, rules, data, executed

    monkeypatch.setattr(validate, "measure", with_a_zero_seed)
    with pytest.raises(UnsupportedMeasurementError, match="forward h0: a seed's RMS is zero, so it has no log-slope"):
        validate.conformance(mlp(), ADAM, "width", ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32},
                             batch=1, seq=1, seeds=2)


def test_a_module_returning_a_non_float_tensor_is_an_unsupported_measurement():
    """The frontend refuses such outputs at trace time, so the executor's recorder is run on the module itself."""
    class Returns(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)

        def forward(self, x):
            y = self.a(x)
            return y, y.long()

    model, inputs = Returns(), (torch.randn(2, 4),)
    with pytest.raises(UnsupportedMeasurementError, match="the user's module must return a tensor or a sequence"):
        validate._ModuleRecorder(canonical_graph(model, inputs)[0], Traced(Graph(), {})).run(*inputs)


def test_an_alibi_buffer_without_a_run_extent_is_a_frontend_error():
    from tensor_engine import AlibiSlopes
    from tensor_engine.frontend import trace

    class Tabled(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width)
            self.register_buffer("table", torch.linspace(1.0, 2.0, width))
            self.tensor_engine_buffer_families = {"table": AlibiSlopes(("x", 1))}

        def forward(self, x):
            return self.proj(x) + self.table

    with pytest.raises(FrontendError, match="its declared family cannot sample this op") as refusal:
        trace(Tabled, lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"})
    assert isinstance(refusal.value.__cause__, FrontendError)
    assert str(refusal.value.__cause__) == "AlibiSlopes needs the run's position extent"


@pytest.mark.parametrize("certificate, message", [
    ("infeasible", "mu has no finite regional map"),
    ("inhomogeneous", "mu has a non-homogeneous regional map"),
])
def test_an_atlas_without_a_homogeneous_finite_map_has_no_envelope(certificate, message):
    from fractions import Fraction as F
    from tensor_engine.parametric import (InfeasibleCertificate, ParameterRegion, ParametricAtlas, ParametricFamily,
                                          RegionalCertificate)
    from tensor_engine.parametric_verify import atlas_envelope
    region = ParameterRegion(nonnegative=((F(0), (F(1), F(0))), (F(0), (F(0), F(1)))))
    family = ParametricFamily(("mu",), ("positions", "width"), (), (), ())
    found = {"infeasible": InfeasibleCertificate(region, {}),
             "inhomogeneous": RegionalCertificate(region, ((F(1), (F(0), F(0))),), (), ())}[certificate]
    with pytest.raises(DerivationError, match=message):
        atlas_envelope(family, ParametricAtlas((found,), None), 0)


def test_a_tangent_step_with_a_zero_vector_on_a_per_row_sphere_is_an_unsupported_measurement():
    from tensor_engine.torch_optim import EngineOptimizer
    w = nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
    optimizer = EngineOptimizer([{"optimizer": LION, "params": [w], "lr": 0.1, "betas": (0.9, 0.99), "eps": 1e-8, "direction": "lion",
                                  "name": "w", "sphere": True, "step": "tangent", "per": "row"}])
    with torch.no_grad():
        w[1].zero_()
    w.grad = torch.randn_like(w)
    with pytest.raises(UnsupportedMeasurementError, match="per-vector sphere needs every vector nonzero"):
        optimizer.step()


def test_a_seeded_factor_used_twice_is_refused_and_an_unused_name_is_bad_input():
    from tensor_engine.seeded import pair_path
    from tests.test_seeded import _twice_used_pair
    with pytest.raises(DerivationError, match="W_1: a seeded escape needs a parameter with one use, found 2"):
        pair_path(_twice_used_pair(), "W_1", "W_2")
    with pytest.raises(ValueError, match="nosuch: no op uses this parameter"):
        pair_path(_twice_used_pair(), "nosuch", "W_2")


def test_an_exhausted_built_search_never_escapes_a_public_entry_point_untyped(monkeypatch):
    """`SearchExhausted` (an internal signal, not a refusal) is caught where `provenance.built_parts` sets its step
    budget: with none left, every public entry point (`derive_for`, `parameterize`, `lint`, `export_rules`) still
    returns, and the exhausted search is stated by name (`Derivation.capped_shares`) instead of escaping."""
    from tensor_engine import export_rules, lint, provenance
    monkeypatch.setattr(provenance, "BUILT_SEARCH_STEPS", 0)
    graph = models.hourglass()
    assert refusal_or_none(graph, ADAM) is None
    d = derive_for(graph, ADAM)
    assert d.capped_shares and all("normal-form searches took more than 0 steps" in why
                                   for why in d.capped_shares.values())
    rules = parameterize(d, ADAM)
    lint(graph, ADAM, derivation=d)
    export_rules(d, rules, optimizer=ADAM, base_sizes=dict.fromkeys(graph.scaling_axes, 8))

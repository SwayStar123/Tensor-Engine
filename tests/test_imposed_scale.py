from fractions import Fraction
import math
import statistics
import time
from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import Assumptions, DerivationError, Graph, Mono, derive_for, parameterize, solve
from tensor_engine.calculus import ADAM, MUON, SGD
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
from tensor_engine.primitives import of
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.exponents import ONE, Affine, Envelope, Var
from tests import bands

Named = namedtuple("Named", "name")     # a tensor as `_forward_paths` reads it


HALF = Mono.of(depth="-1/2")
SEEDS = 24      # independent draws of the first block: its mean square over 16 outputs has a chi-square spread


@pytest.mark.parametrize(
    "build, writers",
    [
        (lambda scale: deep_transformer(branch_scale=scale), ("W_o", "W_down")),
        (lambda scale: prenorm_mlp_stack(scale, gain=True), ("W_b",)),
    ],
)
@pytest.mark.parametrize(
    "optimizer, lr, eps",
    [(SGD, 0, None), (ADAM, Fraction(-1, 2), Fraction(-1, 2)),
     (MUON, Fraction(-1, 2), Fraction(-1, 2))],
)
def test_imposed_half_scale_does_not_move_into_branch_init(build, writers, optimizer, lr, eps):
    derivation = derive_for(build(HALF), optimizer, Assumptions())
    rules = parameterize(derivation, optimizer)
    for name in writers:
        assert derivation.params[name].sigma.get("depth") == 0
        assert derivation.params[name].mu.get("depth") == Fraction(-1, 2)
        assert rules[name].lr.get("depth") == lr
        assert (None if rules[name].eps is None else rules[name].eps.get("depth")) == eps


@pytest.mark.parametrize(
    "build, writer, base, dense",
    [
        (
            deep_transformer,
            "W_o",
            {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32},
            False,
        ),
        (prenorm_mlp_stack, "W_b", {"in": 8, "d_model": 16, "d_ff": 32, "out": 4}, True),
    ],
)
@pytest.mark.parametrize("alpha", [Fraction(1, 2), Fraction(3, 4)])
def test_executed_branch_mean_square_follows_imposed_scale(build, writer, base, dense, alpha):
    """Only the imposed multiplier changes the first block's contribution: its unscaled mean square has the same law at
    every depth, so the log-ratio of the contributions over depth 1 and 4 averages, over independent seeds, to the
    multiplier's -2 alpha."""
    graph = build(Mono.of(depth=-alpha))
    derivation = derive_for(graph, ADAM, Assumptions())
    rules = parameterize(derivation, ADAM)
    residual = next(op for op in graph.ops if op.kind == "residual" and op.inputs[1].name == writer)
    exponents = []
    for seed in range(7, 7 + SEEDS):
        measurements = []
        for depth in (1, 4):
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            shape = Shape(base, {"width": 1.0, "depth": float(depth)}, {"stream": 2})
            model = GraphModel(graph, derivation, rules, shape)
            with torch.no_grad():
                if dense:
                    inputs = {"x": torch.randn(8, 8, base["in"], generator=generator)}
                    _, recorded = model(None, inputs=inputs, record=True)
                else:
                    _, recorded = model(torch.randint(0, base["vocab"], (8, 8), generator=generator), record=True)
            branch = recorded[writer][0]
            measurements.append((branch * model.ctx.factor(residual)).square().mean().item())
        exponents.append(math.log(measurements[1] / measurements[0], 4))
    assert statistics.fmean(exponents) == pytest.approx(-2 * float(alpha), abs=bands.mean(exponents))


def _normalization_boundary_graph():
    graph = Graph()
    model = graph.dim("model")
    source = graph.dim("source", depth=1)
    output = graph.dim("output")
    stream = graph.stream(graph.input("x", model, encoding="dense"), "stream", depth=Mono.of(depth=1))
    before = graph.linear(graph.input("z", source, encoding="dense"), model, "W_before")
    branch = graph.linear(graph.norm(before, "norm", gain=False), model, "W_after")
    stream = graph.residual(stream, branch, "res", scale=HALF)
    main = graph.linear(graph.norm(stream, "final", gain=False), output, "W_read")
    side = graph.linear(graph.input("side", source, encoding="dense"), output, "W_side")
    graph.loss(graph.add(main, side, "logits"))
    return graph


def test_imposed_scale_only_pins_contributing_initializations():
    derivation = derive_for(_normalization_boundary_graph(), ADAM)
    assert derivation.params["W_before"].sigma.get("depth") == Fraction(-1, 2)
    assert derivation.params["W_side"].sigma.get("depth") == Fraction(-1, 2)
    assert derivation.params["W_after"].sigma.get("depth") == 0


def test_explicit_init_conflict_stops_at_normalization_boundary():
    graph = _normalization_boundary_graph()
    derive_for(graph, ADAM, init={"W_before": HALF})
    with pytest.raises(DerivationError, match="residual op 'res'.*parameter 'W_after'"):
        derive_for(graph, ADAM, init={"W_after": HALF})


def test_normalized_residual_imposed_scale_rejects_step_init():
    graph = deep_transformer(branch_scale=HALF, stream="normalized")
    with pytest.raises(DerivationError, match="residual op 'res_attn'.*parameter 'step_attn'"):
        derive_for(graph, ADAM, init={"step_attn": HALF})


def test_normalized_residual_half_scale_uses_saturated_change_piece():
    derivation = derive_for(deep_transformer(branch_scale=HALF, stream="normalized"), ADAM)
    rules = parameterize(derivation, ADAM)
    for name in ("step_attn", "step_mlp"):
        assert rules[name].init_std == Mono.of()
        assert rules[name].lr == Mono.of(depth="-1/2")
        assert rules[name].eps == Mono.of(depth="-1/2", width=-1)
    for name in ("W_v", "W_o", "W_up", "W_down"):
        assert rules[name].init_std == Mono.of(width="-1/2")
        assert rules[name].lr == Mono.of(depth="-1/2", width=-1)
        assert rules[name].eps == Mono.of(depth="-1/2", width=-1)


def test_normalized_stream_transport_is_structural_and_parameter_visible():
    """On the rules reading a normalised residual's rows: upstream its carried gradient (the embedding's included),
    downstream its stream and that stream's change (the readout's)."""
    normalized = derive_for(deep_transformer(stream="normalized"), ADAM)
    plain = derive_for(deep_transformer(), ADAM)
    assumption = next(item for item in normalized.stated if item.name == "normalised-stream transport")
    residuals = [op.output for op in normalized.graph.ops if assumption in of(op).stated(op)]
    expected = solve.upstream_params(residuals) | {op.param.name for op in normalized.graph.ops if op.param is not None
                                                   and op.output in solve.downstream(normalized.graph, residuals)}
    assert {name for name, rule in parameterize(normalized, ADAM).items() if assumption in rule.assumes} == expected
    assert {name for name, stated in normalized.param_stated.items() if assumption in stated} == expected
    assert all(assumption not in stated for stated in plain.param_stated.values())
    assert all(item.name != assumption.name for item in plain.stated)
    assert all(assumption not in rule.assumes for rule in parameterize(plain, ADAM).values())


def _additive_branch_graph(per_block: bool = True):
    """A residual adding A z + B z, z an input: built inside the block (after the stream starts) each block has its
    own A and B; built before the stream (``per_block=False``) it is one tensor every block adds (`roles.blocks`)."""
    graph = Graph()
    model = graph.dim("model")
    output = graph.dim("output")
    z = graph.input("z", model, encoding="dense")

    def branch():
        return graph.add(graph.linear(z, model, "A"), graph.linear(z, model, "B"), "branch")

    shared = None if per_block else branch()
    stream = graph.stream(graph.input("x", model, encoding="dense"), "stream", depth=Mono.of(depth=1))
    stream = graph.residual(stream, branch() if per_block else shared, "res", scale=HALF)
    graph.loss(graph.linear(graph.norm(stream, "norm", gain=False), output, "readout"))
    return graph


@pytest.mark.parametrize("subdominant", ["A", "B"])
def test_imposed_scale_accepts_subdominant_additive_alternative(subdominant):
    derivation = derive_for(_additive_branch_graph(), ADAM, init={subdominant: Mono.of(depth=-1)})
    dominant = "B" if subdominant == "A" else "A"
    assert derivation.params[subdominant].sigma.get("depth") == -1
    assert derivation.params[dominant].sigma.get("depth") == 0
    assert derivation.forward["branch"].get("depth") == 0


def test_imposed_scale_rejects_dominating_additive_alternative():
    with pytest.raises(DerivationError, match="residual op 'res'.*parameter.*'A'.*imposed scale cannot be honoured"):
        derive_for(_additive_branch_graph(), ADAM, init={"A": Mono.of(depth=1)})


def test_imposed_scale_rejects_one_write_added_by_every_block():
    """The same branch computed once and added by all L blocks sums coherently (L, not sqrt L), so the imposed
    L^-1/2 cannot keep it within the stream whichever of A, B is subdominant."""
    with pytest.raises(DerivationError, match="residual op 'res'.*imposed scale cannot be honoured"):
        derive_for(_additive_branch_graph(per_block=False), ADAM, init={"A": Mono.of(depth=-1)})


def test_imposed_scale_propagates_piecewise_forward_alternatives():
    graph = Graph()
    model = graph.dim("model", width=1)
    output = graph.dim("output")
    z = graph.input("z", model, encoding="dense")
    stream = graph.stream(graph.input("x", model, encoding="dense"), "stream", depth=Mono.of(depth=1))
    branch = graph.add(graph.linear(z, model, "A"), graph.linear(z, model, "B"), "branch")    # per block
    stream = graph.residual(stream, branch, "res", scale=HALF)
    graph.loss(graph.linear(graph.norm(stream, "norm", gain=False), output, "readout"))
    derivation = derive_for(
        graph,
        ADAM,
        init={"A": Mono.of(width=-1), "B": Mono.of(width="-1/2", depth=-1)},
    )
    branch = derivation.forward["branch"]
    assert isinstance(branch, Envelope)
    assert branch.at({"width": 1, "depth": 1}) == Fraction(-1, 2)
    assert derivation.params["A"].sigma == Mono.of(width=-1)
    assert derivation.params["B"].sigma == Mono.of(width="-1/2", depth=-1)


def test_additive_forward_paths_compose_without_a_cartesian_product():
    left, right = Named("left"), Named("right")
    op = SimpleNamespace(kind="add", inputs=(left, right), output=Named("sum"))
    terms = [Affine.var(Var("F", "left")), Affine.var(Var("F", "right"))]
    left_paths = [Affine(Mono.of(depth=k)) for k in range(-32, 0)]
    right_paths = [Affine(Mono.of(depth=k)) for k in range(1, 33)]
    assert solve._forward_paths(op, terms, {left: left_paths, right: right_paths}) == left_paths + right_paths


def test_a_negatively_read_tensor_keeps_its_variable_in_the_paths():
    """A negative read is a min of its alternatives: the term keeps the upper-bound variable, a lower bound of it."""
    x = Named("x")
    op = SimpleNamespace(kind="norm", inputs=(x,), output=Named("y"))
    paths = [Affine(Mono.of(depth=-1)), Affine(Mono.of(depth=1))]
    term = Affine(ONE) - Affine.var(Var("F", "x"))
    assert solve._forward_paths(op, [term], {x: paths}) == [term]


def test_imposed_scale_derives_balanced_sum_of_64_writers():
    graph = Graph()
    model = graph.dim("model")
    output = graph.dim("output")
    z = graph.input("z", model, encoding="dense")
    stream = graph.stream(graph.input("x", model, encoding="dense"), "stream", depth=Mono.of(depth=1))
    branches = [graph.linear(z, model, f"W_{index}") for index in range(64)]     # per block
    level = 0
    while len(branches) > 1:
        branches = [graph.add(branches[index], branches[index + 1], f"sum_{level}_{index // 2}")
                    for index in range(0, len(branches), 2)]
        level += 1
    stream = graph.residual(stream, branches[0], "res", scale=HALF)
    graph.loss(graph.linear(graph.norm(stream, "norm", gain=False), output, "readout"))

    start = time.perf_counter()
    derivation = derive_for(graph, ADAM, init={f"W_{index}": Mono() for index in range(64)})
    assert time.perf_counter() - start < 60    # ~4 s; the per-tuple enumeration this guards against took > 40 s

    assert derivation.params["W_0"].sigma.get("depth") == 0
    assert derivation.params["W_63"].mu.get("depth") == Fraction(-1, 2)
    assert derivation.forward["sum_5_0"].get("depth") == 0

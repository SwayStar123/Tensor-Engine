"""Every failure of the public path over the zoo models and the fuzzer's graphs is a typed refusal with a reason
(`errors.REFUSALS`): a bug (a raw NotImplementedError, KeyError, IndexError ...) fails here. The path runs through the
derivation (`derive_for`, `parameterize`), the executor (`validate.measure`) and the TP limit (`limit_reference`); a
limit refusal may also come back as a run refusal in the reference's `out_of_reach`."""
import functools
import inspect
import random

import pytest

from experiments.fuzz.graphs import OPTIMIZERS, SWEEP_OPTIMIZERS, build, random_recipe
from tensor_engine import derive_for, parameterize, validate
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.geometry import HYPERP
from tensor_engine.errors import REFUSALS, DerivationError, LimitRefusal, UnsupportedMeasurementError
from tensor_engine.model_zoo import models
from tensor_engine.tp.reference import limit_reference

REQUIRED = {"dropout_stack": {"alpha": 0}, "prenorm_tanh_stack": {"alpha": 0}, "topk_moe": {"growing_experts": True}}
ZOO = {name: fn for name, fn in inspect.getmembers(models, inspect.isfunction) if fn.__module__ == models.__name__}
FUZZ_SEEDS = range(40)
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


@pytest.mark.parametrize("optimizer", EVERY_OPTIMIZER, ids=lambda o: o.name)
@pytest.mark.parametrize("name", sorted(ZOO))
def test_zoo_models_derive_or_refuse_with_a_reason(name, optimizer):
    refusal_or_none(zoo_graph(name), optimizer)


@pytest.mark.parametrize("optimizer", SWEEP_OPTIMIZERS, ids=lambda o: o.name)
@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_fuzz_graphs_derive_or_refuse_with_a_reason(seed, optimizer):
    refusal_or_none(build(random_recipe(random.Random(seed))), optimizer)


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
            except KeyError as missing:     # a stack the caller names its base blocks of
                assert any(a.startswith("depth") for a in graph.scaling_axes) and missing.args[0] not in depth, missing
                depth[missing.args[0]] = DEPTH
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


@pytest.mark.parametrize("optimizer", EVERY_OPTIMIZER, ids=lambda o: o.name)
@pytest.mark.parametrize("name", sorted(ZOO))
def test_zoo_executor_and_limit_stages_refuse_with_a_reason(name, optimizer):
    zoo_refusals(name, optimizer.name)


def test_axis_link_failures_are_a_limit_refusal(monkeypatch):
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

    def undeclared(self, other):
        raise NotImplementedError("undeclared")

    monkeypatch.setattr(primitive, "axis_links", undeclared)
    with pytest.raises(LimitRefusal, match="undeclared"):
        index_spaces(graph)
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

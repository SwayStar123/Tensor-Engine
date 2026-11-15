"""The op-soup generator (experiments/fuzz/ops.py): deterministic, valid, shrinkable, covering every builder."""
import random
from collections import Counter

from experiments.fuzz.graphs import ACTIVATIONS, Recipe, build, check, smoke
from experiments.fuzz.ops import random_ops_recipe
from experiments.fuzz.shrink import shrink_recipe
import torch

from tensor_engine.calculus import ADAM

COVERAGE_SEEDS = range(300)
DERIVE_SEEDS = range(50)
# Graph builders each soup entry emits (a few soup entries add steps of other builders around their own)
EMITTED = {"linear", "bias", "act", "mul", "add", "norm", "reshape", "expand", "contract", "feature_reduce",
           "position_reduce", "mix", "concat", "gain", "scale", "feature_softmax", "softmax", "stop_gradient",
           "stream", "residual", "tie_depth", "input", "loss"}


def grows(dim):
    return bool(dim.size.powers)


def descendants(graph, tensors):
    """The ops downstream of ``tensors``."""
    found, frontier = [], list(tensors)
    while frontier:
        t = frontier.pop()
        for op in graph.ops:
            if t in op.inputs and op not in found:
                found.append(op)
                frontier.append(op.output)
    return found


def copy_axis_read(graph):
    """A growing axis of copies (an expand's new axis), mapped by a linear, then reduced over."""
    for e in (op for op in graph.ops if op.kind == "expand"):
        if any(src is None and grows(d) for src, d in zip(e.attrs["sources"], e.output.dims)):
            for lin in (op for op in descendants(graph, [e.output]) if op.kind == "linear"):
                if any(op.kind in ("feature_reduce", "mix", "contract") for op in descendants(graph, [lin.output])):
                    return True
    return False


def repeated_dim_reduced(graph):
    """A reduction, mix, contraction or softmax of a tensor holding one growing dim twice."""
    return any(op.kind in ("feature_reduce", "mix", "contract", "feature_softmax")
               and any(grows(d) and t.dims.count(d) > 1 for t in op.inputs for d in t.dims) for op in graph.ops)


def growing_data_reduced(graph):
    """Dense data with a growing feature axis, through an activation, then a feature reduction."""
    for t in graph.tensors.values():
        if t.encoding == "dense" and any(grows(d) for d in t.dims):
            after = {op.kind for op in descendants(graph, [t])}
            if {"act", "feature_reduce"} <= after:
                return True
    return False


def recipes(seeds):
    return [random_ops_recipe(random.Random(seed)) for seed in seeds]


def test_deterministic():
    assert [r.to_json() for r in recipes(range(20))] == [r.to_json() for r in recipes(range(20))]
    assert len({r.to_json() for r in recipes(range(20))}) == 20


def test_json_round_trip():
    for r in recipes(range(30)):
        assert Recipe.from_json(r.to_json()) == r


def test_every_soup_entry_builds_somewhere():
    used = {s.builder for r in recipes(COVERAGE_SEEDS) for s in r.steps}
    assert EMITTED <= used, f"missing {sorted(EMITTED - used)}"
    assert any(s.builder == "reshape" and "order" in s.kwargs for r in recipes(COVERAGE_SEEDS) for s in r.steps)


def test_historical_bug_patterns_arise():
    graphs = [build(r) for r in recipes(COVERAGE_SEEDS)]
    for pattern in (copy_axis_read, repeated_dim_reduced, growing_data_reduced):
        assert any(pattern(g) for g in graphs), pattern.__name__


def test_every_activation_is_drawn():
    drawn = {s.args[1] for r in recipes(COVERAGE_SEEDS) for s in r.steps if s.builder == "act"}
    assert drawn == set(ACTIVATIONS)


def test_fixed_seeds_derive_at_the_measured_rate():
    # Seed 30 is refused (a zero-initialised chain with an identically zero gradient), seed 47 as infeasible
    outcomes = Counter(check(r, (ADAM,))[0].status for r in recipes(DERIVE_SEEDS))
    assert outcomes == {"derived": 48, "rejected": 2}


def test_derived_recipes_execute():
    torch.set_num_threads(1)
    assert [smoke(r).status for r in recipes((0, 1, 2))] == ["measured"] * 3


def test_recipes_shrink():
    for r in recipes((1, 2, 4, 7, 12)):
        small = shrink_recipe(r, lambda c: any(s.builder == "expand" for s in c.steps))
        build(small)
        assert any(s.builder == "expand" for s in small.steps)
        assert len(small.steps) < len(r.steps)

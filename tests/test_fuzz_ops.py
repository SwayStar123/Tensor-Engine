"""The op-soup generator (experiments/fuzz/ops.py): deterministic, valid, shrinkable, covering every builder."""
import random
from collections import Counter

import pytest

from experiments.fuzz import understate
from experiments.fuzz.graphs import ACTIVATIONS, REFUSALS, Recipe, build, check
from experiments.fuzz.ops import random_ops_recipe
from experiments.fuzz.shrink import shrink_recipe
from tensor_engine.calculus import ADAM

pytestmark = pytest.mark.usefixtures("one_thread")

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


def reduces(op, index):
    """Whether ``op`` (a reduction, mix, contraction or softmax) sums over the axis at ``index`` of its first input."""
    rank = len(op.inputs[0].dims)
    if op.kind == "feature_reduce":
        return index + 2 in {axis % (rank + 2) for axis in op.attrs["reduce_axes"]}
    if op.kind == "mix":
        return index < len(op.attrs["over"])
    if op.kind == "contract":
        return index >= rank - len(op.attrs["over"])
    return op.kind == "feature_softmax" and index == rank - 1


def copy_axis_read(graph):
    """A growing axis of copies (an expand's new axis) kept out of a linear's ``over`` (mapped per copy), then summed
    over by a reduction, mix or contraction."""
    for e in (op for op in graph.ops if op.kind == "expand"):
        for src, copies in zip(e.attrs["sources"], e.output.dims):
            if src is not None or not grows(copies):
                continue
            for lin in (op for op in descendants(graph, [e.output]) if op.kind == "linear"):
                if copies in lin.inputs[0].dims and copies not in lin.param.in_dims and copies in lin.output.dims:
                    at = lin.output.dims.index(copies)
                    if any(op.kind in ("feature_reduce", "mix", "contract") and op.inputs[0] is lin.output
                           and reduces(op, at) for op in descendants(graph, [lin.output])):
                        return True
    return False


def repeated_dim_reduced(graph):
    """A reduction, mix, contraction or softmax over the second occurrence of a growing dim held twice."""
    for op in graph.ops:
        dims = op.inputs[0].dims
        second = [i for i, d in enumerate(dims) if grows(d) and d in dims[:i]]
        if op.kind in ("feature_reduce", "mix", "contract", "feature_softmax") and any(reduces(op, i) for i in second):
            return True
    return False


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
    # Seeds 7, 20, 27 and 49 are refused loudly (infeasible width, zero-initialised chains, an imposed residual scale)
    outcomes = Counter(check(r, (ADAM,))[0].status for r in recipes(DERIVE_SEEDS))
    assert outcomes == {"derived": 46, "rejected": 4}


def test_every_op_reaches_a_loss():
    for r in recipes(range(50)):
        graph = build(r)
        assert graph.reaching() is graph


def test_fixed_seeds_screen():
    """The understatement screen (`gate.slopes` with its gradient scales) runs on live recipes or refuses loudly."""
    outcomes = {}
    for seed in (1, 2, 3, 7, 55):
        try:
            understate.screen(random_ops_recipe(random.Random(seed)), ADAM, "width")
            outcomes[seed] = "screened"
        except REFUSALS as e:
            outcomes[seed] = type(e).__name__
    assert outcomes == {1: "screened", 2: "screened", 3: "screened", 7: "Infeasible", 55: "DerivationError"}


def test_recipes_shrink():
    for r in recipes((1, 2, 15, 16, 17)):
        small = shrink_recipe(r, lambda c: any(s.builder == "expand" for s in c.steps))
        build(small)
        assert any(s.builder == "expand" for s in small.steps)
        assert len(small.steps) < len(r.steps)

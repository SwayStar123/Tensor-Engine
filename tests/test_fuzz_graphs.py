"""The fuzzer's random-architecture generator and shrinker (experiments/fuzz/graphs.py, shrink.py)."""
import itertools
import random
from collections import Counter
from dataclasses import replace

import pytest

from experiments.fuzz.graphs import (SWEEP_OPTIMIZERS, Recipe, RecipeError, Step, axes, build, check, measure_kwargs,
                                     random_recipe, refusal_family, smoke)
from experiments.fuzz.shrink import ddmin, describe, kept, shrink_recipe, signatures
from tensor_engine import Graph
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.calculus import ADAM
from tensor_engine.primitives import KINDS, of
from tensor_engine.primitives.base import BOUNDED, NORMALISED, SUBGAUSSIAN, Tail

COVERAGE_SEEDS = range(200)
DERIVE_SEEDS = range(8)
# Each sampled recipe is derived under the four optimizers; a refusal is recorded with its message. Seeds 0-99 derive
# 85% under each (every refusal one positivity-classification family, an engine-bug candidate); the floor of one half
# leaves room for that family at 8 seeds, and below it the generator would mostly emit refused graphs.
DERIVE_FLOOR = 0.5


def structure(graph) -> list:
    """A graph's structure, independent of object identity."""
    return [(op.kind, op.output.name, tuple(t.name for t in op.inputs), tuple(d.name for d in op.output.dims),
             None if op.param is None else (op.param.name, tuple(d.name for d in op.param.shape)))
            for op in graph.ops]


def test_json_round_trip():
    for seed in range(20):
        r = random_recipe(random.Random(seed))
        back = Recipe.from_json(r.to_json())
        assert back == r
        assert structure(build(back)) == structure(build(r))


def test_deterministic():
    for seed in range(10):
        a, b = random_recipe(random.Random(seed)), random_recipe(random.Random(seed))
        assert a == b
        assert structure(build(a)) == structure(build(b))
    assert random_recipe(random.Random(0)) != random_recipe(random.Random(1))


def test_sweep_covers_every_kind_and_activation():
    ops = [op for seed in COVERAGE_SEEDS for op in build(random_recipe(random.Random(seed))).ops]
    kinds = {op.kind for op in ops}
    assert kinds == KINDS, f"missing {sorted(KINDS - kinds)}"
    activations = {op.attrs["fn"] for op in ops if op.kind == "act"}
    assert activations == set(ACTIVATIONS), f"missing {sorted(set(ACTIVATIONS) - activations)}"


def tails(x) -> list:
    """Tails of ``x`` (`base.Tail`): each law independent along no dim, its first, its last or all, and None."""
    alongs = {frozenset(), frozenset(x.dims[:1]), frozenset(x.dims[-1:]), frozenset(x.dims)}
    normalised = [Tail(NORMALISED, over=over) for over in alongs if over]
    return [Tail(law, along) for law in (BOUNDED, SUBGAUSSIAN) for along in alongs] + normalised + [None]


def lighter_or_equal(a, b) -> bool:
    """The tails' order (`base.Tail`): a lighter law (BOUNDED below SUBGAUSSIAN) independent along a superset of dims;
    None above all. NORMALISED is ordered against itself only (finer groups lighter): a tail carries one law, so the
    mean-square bound a bounded tail implies is not kept beside the sub-Gaussian one (`derived_scale_tail`)."""
    if b is None or a is None:
        return b is None
    if NORMALISED in (a.law, b.law):
        return a.law == b.law and a.over <= b.over
    return (a.law == BOUNDED or b.law == SUBGAUSSIAN) and a.along >= b.along


def test_a_lighter_input_tail_never_gives_a_heavier_output_tail():
    """Every primitive's `entry_tail` is monotone in the tails' order: an input of a lighter tail never makes the
    output's tail heavier, on every op of the sweep, every input lighter in turn; and is independent along output dims
    only."""
    ops = [op for seed in COVERAGE_SEEDS for op in build(random_recipe(random.Random(seed))).ops]
    kinds, compared = set(), 0
    for op in ops:
        primitive = of(op)
        options = [tails(x) for x in op.inputs[:3]]
        for given in itertools.product(*options):
            given = list(given) + [Tail(SUBGAUSSIAN)] * (len(op.inputs) - len(given))
            out = primitive.entry_tail(op, given)
            assert out is None or out.along <= frozenset(op.output.dims), (op.kind, op.output.name, given, out)
            for k, tail in enumerate(given[:3]):
                for light in (t for t in options[k] if t != tail and lighter_or_equal(t, tail)):
                    lighter = primitive.entry_tail(op, given[:k] + [light] + given[k + 1:])
                    assert lighter_or_equal(lighter, out), (op.kind, op.output.name, given, k, light, lighter, out)
                    compared += lighter != out
        kinds.add(op.kind)
    assert kinds == KINDS and compared


def test_invalid_recipes_raise_recipe_error():
    r = random_recipe(random.Random(0))
    for bad in (Step("no_such_builder"), Step("act", ({"$ref": len(r.steps) + 5}, "relu", "x")),
                Step("act", ({"$ref": 0},), {"bogus": 1})):
        with pytest.raises(RecipeError):
            build(Recipe(r.dims, r.steps + (bad,)))
    with pytest.raises(RecipeError, match="no loss"):
        build(Recipe(r.dims, tuple(s for s in r.steps if s.builder != "loss")))


def test_attrs_on_a_step_without_an_output_are_a_recipe_error():
    r = random_recipe(random.Random(0))
    at = next(i for i, s in enumerate(r.steps) if s.builder == "loss")
    steps = r.steps[:at] + (replace(r.steps[at], attrs={"a": 1}),) + r.steps[at + 1:]
    with pytest.raises(RecipeError, match="no output"):
        build(replace(r, steps=steps))


@pytest.mark.parametrize("run", [check, smoke], ids=["check", "smoke"])
def test_a_builder_crash_is_a_recorded_crash(monkeypatch, run):
    def boom(*args, **kwargs):
        raise KeyError("boom")
    recipe = random_recipe(random.Random(0))         # generating may build (tied weights replay the recipe)
    monkeypatch.setattr(Graph, "input", boom)
    outcomes = run(recipe)
    for o in [outcomes] if run is smoke else outcomes:
        assert o.status == "crashed" and "KeyError" in o.message and "boom" in o.message


def test_refusal_family_groups_refusals_across_names_and_numbers():
    a = "ValueError: step 12 linear: weight 'W_h1' of dims (d3, ff4) is shared"
    b = "ValueError: step 40 linear: weight 'W_out' of dims (d7, ff9) is shared"
    assert refusal_family(a) == refusal_family(b)
    assert refusal_family(a) != refusal_family("ValueError: step 12 norm: no gain")


def test_measurement_settings():
    """The axes come from the graph's scales: width always; depth where a stack repeats; seq where positions grow."""
    for seed in range(40):
        r = random_recipe(random.Random(seed))
        got, kwargs = set(axes(r)), measure_kwargs(r)
        assert "width" in got
        assert ("depth" in got) == bool(r.depth)
        assert ("seq" in got) == bool(r.seq)
        assert set(kwargs["base_depth"]) <= set(build(r).tensors)


@pytest.mark.slow
def test_derive_rate():
    """Each recipe derives or is refused loudly (a crash is any other exception); report the rate per optimizer."""
    outcomes = [check(random_recipe(random.Random(seed))) for seed in DERIVE_SEEDS]
    rates = {o.name: sum(row[k].status == "derived" for row in outcomes) / len(outcomes)
             for k, o in enumerate(SWEEP_OPTIMIZERS)}
    refusals = Counter((o.status, refusal_family(o.message)) for row in outcomes for o in row if o.status != "derived")
    print(f"derive rate {rates}; refusals {dict(refusals)}")
    assert all(o.message for row in outcomes for o in row if o.status != "derived")
    assert all(rate >= DERIVE_FLOOR for rate in rates.values()), rates


@pytest.mark.slow
def test_smoke_measure():
    """The executor accepts derived recipes: a one-seed measurement at width ratios (1, 2)."""
    measured, refused = [], []
    for seed in range(6):
        r = random_recipe(random.Random(seed))
        if check(r, (ADAM,))[0].status == "derived":
            measured.append((seed, smoke(r)))
        else:
            refused.append(seed)
    assert len(measured) >= 3, f"{len(refused)} of 6 seeds refused under adam: {refused}"
    assert all(o.status == "measured" for _, o in measured), [(s, o.message) for s, o in measured]


def test_ddmin_finds_the_minimal_failing_subset():
    items = list(range(64))
    random.Random(0).shuffle(items)
    calls = []

    def fails(subset):
        calls.append(list(subset))
        return {3, 17, 42} <= set(subset)
    assert ddmin(items, fails) == [x for x in items if x in {3, 17, 42}]
    assert ddmin(items, lambda subset: 5 in subset) == [5]
    assert ddmin(items, lambda subset: True) == []
    assert ddmin([7], lambda subset: True) == []
    assert all(c == [x for x in items if x in set(c)] for c in calls)       # order kept


def _kinds(recipe):
    return {op.kind for op in build(recipe).ops}


def test_shrink_recipe_keeps_only_what_the_predicate_needs():
    """Planted predicate: the graph has a softmax and a mul. The shrunk recipe still has both, and dropping any one of
    its steps (with the same rewiring) or shrinking any knob further loses one of them or stops it building."""
    def fails(recipe):
        return {"softmax", "mul"} <= _kinds(recipe)
    seed = next(s for s in range(200) if fails(random_recipe(random.Random(s))))
    original = random_recipe(random.Random(seed))
    small = shrink_recipe(original, fails)
    print(describe(small))
    assert fails(small)
    assert len(small.steps) < len(original.steps)
    dims = signatures(small)
    for i in range(len(small.steps)):
        try:
            still = fails(kept(small, set(range(len(small.steps))) - {i}, dims))
        except RecipeError:
            still = False
        assert not still, f"step {i} is not needed"
    assert all(d.base in (None, 1) for d in small.dims)       # sizes don't matter to this predicate: all minimal
    assert (small.seq_len, small.batch) == (1, 1) and all(blocks == 1 for _, blocks in small.depth)
    assert len(describe(small).splitlines()) == len(small.steps) + 2

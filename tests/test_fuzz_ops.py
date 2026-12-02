"""The op-soup generator (experiments/fuzz/ops.py): deterministic, valid, shrinkable, covering every builder."""
import random

import pytest

from experiments.fuzz import controls, understate
from experiments.fuzz.graphs import ACTIVATIONS, OPTIMIZERS, REFUSALS, Recipe, build, check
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


def test_every_control_s_structure_arises():
    """Each negative control's bug pattern (`controls.Control.pattern`) is built by some seed: a hunt can reach it."""
    graphs = [build(r) for r in recipes(COVERAGE_SEEDS)]
    assert [c.name for c in controls.CONTROLS if not any(c.pattern(g) for g in graphs)] == []


def test_every_activation_is_drawn():
    drawn = {s.args[1] for r in recipes(COVERAGE_SEEDS) for s in r.steps if s.builder == "act"}
    assert drawn == set(ACTIVATIONS)


def test_fixed_seeds_derive_but_the_known_refusals():
    """Seeds 18, 21, 45 have no stable parameterization; 19, 24 an imposed residual scale: refused loudly."""
    statuses = {seed: check(r, (ADAM,))[0].status for seed, r in zip(DERIVE_SEEDS, recipes(DERIVE_SEEDS))}
    refused = {seed: s for seed, s in statuses.items() if s != "derived"}
    assert refused == dict.fromkeys((18, 19, 21, 24, 45), "rejected")


def test_every_op_reaches_a_loss():
    for r in recipes(range(50)):
        graph = build(r)
        assert graph.reaching() is graph


def test_fixed_seeds_screen():
    """The understatement screen (`gate.slopes` with its gradient scales) runs on live recipes or refuses loudly."""
    outcomes = {}
    for seed in (1, 2, 3, 18, 19):
        try:
            understate.screen(random_ops_recipe(random.Random(seed)), ADAM, "width")
            outcomes[seed] = "screened"
        except REFUSALS as e:
            outcomes[seed] = type(e).__name__
    assert outcomes == {1: "screened", 2: "screened", 3: "screened", 18: "Infeasible", 19: "DerivationError"}


def test_recipes_shrink():
    for r in recipes((1, 2, 14, 16, 17)):
        small = shrink_recipe(r, lambda c: any(s.builder == "expand" for s in c.steps))
        build(small)
        assert any(s.builder == "expand" for s in small.steps)
        assert len(small.steps) < len(r.steps)


@pytest.mark.parametrize("optimizer", sorted(OPTIMIZERS))
def test_a_live_broadcast_parameter_derives_on_the_depth_ray(optimizer):
    """Seed 171: a layer norm's gain broadcast along width-growing copies, behind a depth stream. Its derived init
    coherence names the copies, which do not grow along the depth ray (`solve._along_assumptions`; it refused there)."""
    (outcome,) = check(random_ops_recipe(random.Random(171)), (OPTIMIZERS[optimizer],))
    assert outcome.status == "derived", outcome

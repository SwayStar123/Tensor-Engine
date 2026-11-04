"""The optimizer fuzzer (experiments/fuzz/optim.py): generator, shrinker, measurement calibration, engine comparisons."""
import json

import pytest
import torch

from experiments.fuzz import optim
from experiments.fuzz.optim import Condition, Quadratic
from tensor_engine import ADAM, LION, SGD, Chain, Mono
from tensor_engine.calculus import Elementwise, executed_transforms

BASE = Condition(1, 64)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def tolerance():
    return optim.finite_grid_tolerance()


def test_sweep_is_deterministic_and_round_trips_through_json():
    first, second = optim.sweep(3, 60), optim.sweep(3, 60)
    assert [optim.describe(c) for c in first.chains] == [optim.describe(c) for c in second.chains]
    assert first.rejections == second.rejections
    for chain in first.chains:
        spec = json.loads(json.dumps(optim.describe(chain)))
        assert optim.build(spec).transform == chain.transform


def test_sweep_covers_every_transform_class_and_counts_refusals():
    found = optim.sweep(0, 300)
    seen = {type(t) for c in found.chains for t in optim._nested(c.transform)}
    assert seen == optim.transform_classes()
    assert {type(t) for t in executed_transforms()} <= optim.transform_classes()
    assert found.rejections["ValueError: transform sgd cannot use hybrid memory: it has no running second moment"] > 0


def test_shrink_reaches_a_locally_minimal_failing_chain():
    def undamped(spec):
        return any(isinstance(t, Elementwise) and not t.damped for t in optim._nested(optim.build(spec).transform))

    wrapped = next(optim.describe(c) for c in optim.sweep(1, 200).chains
                   if undamped(optim.describe(c)) and optim._children(c.transform))
    minimal = optim.shrink_chain(wrapped, undamped)
    assert undamped(minimal)
    assert not optim._children(optim.build(minimal).transform)
    assert optim.build(minimal).transform == Elementwise(damped=False)


def test_measurement_recovers_the_closed_form_sgd_exponent(tolerance):
    exact, exact_optima = optim.exact_residual(Quadratic(), "fixed_tokens", BASE)
    measured = optim.slope(SGD, Quadratic(), "fixed_tokens", BASE)
    assert measured.ci[0] <= exact <= measured.ci[1]
    assert measured.predicted == 2 and not measured.flagged(tolerance)


def test_a_planted_wrong_lr_exponent_is_flagged(tolerance):
    planted = optim.compare(SGD, Quadratic(), "fixed_tokens", 64, tolerance, mutant={"lr": Mono.of(batch="1/2")})
    assert planted.verdict == "mismatch"
    assert planted.large.ci[0] - tolerance <= -0.5 <= planted.large.ci[1] + tolerance


def test_adam_and_sign_after_a_slow_ema_match_their_schedules(tolerance):
    adam = optim.slope(ADAM, Quadratic(), "fixed_batch", BASE)
    sign = optim.slope(Chain(Elementwise(damped=False, memory_class="slow")), Quadratic(), "fixed_batch", BASE)
    assert (adam.predicted, sign.predicted) == (-0.5, -1)        # lr ~ (B / D)^(1/2), and lr ~ K^-1 at fixed B
    assert not adam.flagged(tolerance) and not sign.flagged(tolerance)


def test_an_undetermined_rule_is_recorded_with_its_reason(tolerance):
    lion = optim.compare(LION, Quadratic(), "fixed_tokens", 16, tolerance, seeds=16)
    assert lion.verdict == "undetermined"
    assert "fixed-beta stationary response and integrated covariance are underived" in lion.large.reason


def test_stacked_seeds_equal_members_for_every_entrywise_chain():
    chains = [c for c in optim.sweep(2, 150).chains if c.transform.executable and c.transform.entrywise]
    assert {c.transform.name for c in chains} >= {"sgd", "adam", "lion"}
    for chain in chains:
        assert optim.stacked_matches_members(chain, Quadratic()), optim.describe(chain)


@pytest.mark.slow
def test_named_cases_run_end_to_end(tolerance):
    rows = {row["case"] + " " + row["path"]: row for row in map(lambda c: optim.run_case(c, tolerance),
                                                                optim.named_cases())}
    assert rows["p9 sign after a slow EMA fixed_batch"]["engine_verdict"] == "consistent"
    assert rows["p11 one step, sgd (d=1) fixed_steps"]["claim_verdict"] == "consistent"
    assert rows["fixed-beta lion fixed_tokens"]["engine"] is None


@pytest.mark.slow
def test_held_out_sgd_false_positive_rate(tolerance):
    verdicts = [optim.compare(SGD, q, kind, 64, tolerance, seed=10).verdict
                for q in optim.HELD_OUT for kind in ("fixed_tokens", "fixed_batch")]
    assert verdicts.count("mismatch") <= 1, verdicts

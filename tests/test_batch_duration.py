"""Two-moment batch/duration rule."""
import math

import pytest

from tensor_engine import ADAM, LION, MUON, SGD, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.calculus import Chain, Elementwise, Identity, MemoryClass
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import (FORGETTING_CONDITION, HYBRID_LIMIT, Undetermined,
                               momentum_filter_tau, schedule)


def ranged(A=Mono(), sigma=Mono(), **kwargs):
    return TrainingScale(A, sigma, axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), **kwargs)


@pytest.mark.parametrize("scale, expected", [
    (ranged(Mono.of(tokens=-1)), (Mono.of(batch="1/2", tokens="-1/2"), Mono.of(batch="-1/2"), Mono.of(batch="1/2", tokens="-1/2"))),
    (ranged(Mono.of(tokens="-1/4")), (Mono.of(batch="1/2", tokens="-3/4"), Mono.of(batch="-1/2"), Mono.of(batch="1/2", tokens="-1/4"))),
    (ranged(Mono()), (Mono.of(batch=1, tokens=-1), Mono(), Mono())),
])
def test_adam_regime_rows_are_derived(scale, expected):
    result = schedule(Elementwise(), scale)
    assert (result.lr, result.eps, result.weight_decay) == expected


def test_crossing_and_missing_ranges_are_undetermined():
    missing = schedule(Elementwise(), TrainingScale(Mono(), Mono()))
    assert isinstance(missing.lr, Undetermined)
    crossing = schedule(Elementwise(), TrainingScale(
        Mono.of(batch="-1/4"), Mono(), axis_ranges=(("batch", 1 / 16, 16), ("tokens", 1, 1))))
    assert isinstance(crossing.lr, Undetermined)
    assert "cross" in crossing.lr.reason


def test_memory_clocks_and_hybrid_all_regimes():
    h = Mono.of(batch=1, tokens=-1)
    slow = schedule(Elementwise(), ranged())
    hybrid = schedule(Elementwise(memory_class="hybrid"), ranged(Mono()))
    fixed = schedule(Identity(memory_class="fixed"), ranged())
    assert (slow.one_minus_beta1, slow.one_minus_beta2) == (h, h)
    assert (hybrid.one_minus_beta1, hybrid.one_minus_beta2) == (Mono(), h)
    assert HYBRID_LIMIT in hybrid.assumes
    assert (fixed.one_minus_beta1, fixed.one_minus_beta2) == (Mono(), Mono())


def test_fixed_response_sources():
    transform = Identity(memory_class="fixed")
    derived = schedule(transform, ranged())
    stated = schedule(transform, TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                                                stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"),
                                                integrated_covariance=Mono()))
    underived = schedule(LION.transform, ranged())
    assert derived.response_source == "transform"
    assert stated.response_source == "stated"
    assert isinstance(underived.lr, Undetermined)
    assert "underived" in underived.lr.reason


def test_epsilon_fixed_dominant_is_derived():
    result = schedule(Elementwise(), ranged(Mono.of(tokens=-1), epsilon_response="fixed_dominant"))
    assert result.eps == Mono()
    assert result.lr == Mono.of(batch=1, tokens="-1/2")


def test_forgetting_condition_all_memory_classes():
    result = schedule(Identity(), TrainingScale(axis_ranges=(("batch", 1, 2), ("tokens", 1, 2)), regime_change=True))
    assert FORGETTING_CONDITION in result.assumes


def test_tau_w_closed_form_matches_sum():
    transform = Identity()
    got = momentum_filter_tau(transform, (0.9, 0.99))
    weights = [1.0] + [0.9 ** k for k in range(1, 10000)]
    brute = sum(abs(x) ** 3 for x in weights) / sum(x * x for x in weights) ** 1.5
    assert got == pytest.approx(brute)


def test_parameterize_passes_transform_data():
    optimizer = Chain(Elementwise(memory_class=MemoryClass.HYBRID))
    rule = parameterize(derive_for(mlp(biases=False), optimizer), optimizer, training=ranged())["W_h1"]
    assert rule.one_minus_beta1 == Mono()
    assert rule.one_minus_beta2 == Mono.of(batch=1, tokens=-1)

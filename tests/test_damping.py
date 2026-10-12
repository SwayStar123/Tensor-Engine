"""`damping`: the per-step damped regime from the derivation's gradient series (retained init-scale term, built term)."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, LION, MUON, SGD, Sphere, derive_for
from tensor_engine.damping import damping
from tensor_engine.exponents import ONE, Mono

from .models import deep_transformer, gpt
from .tp_models import attention_graph, mlp_zero_readout

HALF = Mono.of(width=Fraction(1, 2))


def _report(graph, optimizer, steps=3):
    return damping(derive_for(graph, optimizer), optimizer, steps)


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=["adam", "sgd", "muon"])
def test_retained_attention_gradient_damps_the_first_step_only(optimizer):
    """head_dim growing: W_q / W_k's gradient is a CLT sum at init (n^-3/2) against its training scale n^-1, where the
    damping (and SGD's lr) sit; one step of every other parameter builds the training-scale term."""
    r = _report(attention_graph(scale_heads=False), optimizer)
    assert r.damped == {"W_q": [1], "W_k": [1]}
    for p in ("W_q", "W_k"):
        first, second = r.steps[p][:2]
        assert (first.grad, first.built, first.deficit) == (Mono.of(width=Fraction(-3, 2)), False, HALF)
        assert (second.grad, second.built, second.deficit) == (Mono.of(width=-1), True, ONE)
        assert r.update(p, 1) == r.derivation.params[p].mu - HALF


def test_an_undamped_normaliser_takes_the_full_step():
    r = _report(attention_graph(scale_heads=False), LION)
    assert r.damped == {}
    assert r.steps["W_q"][0].grad == Mono.of(width=Fraction(-3, 2))


def test_a_normalised_sphere_step_is_not_damped():
    optimizer = Sphere(ADAM)
    r = _report(attention_graph(scale_heads=False), optimizer)
    assert "W_q" not in r.damped and "W_k" not in r.damped


def test_structural_zeros_stay_the_onsets():
    """Zero readout: the hidden layers' first gradient is exactly zero; from step 2 it is built, at its full size."""
    r = _report(mlp_zero_readout(), ADAM)
    assert r.damped == {}
    assert [s.deficit for s in r.steps["W_h1"]] == [None, ONE, ONE]
    assert r.steps["W_h1"][1].built
    assert r.change[0]["h1"] is None and r.change[1]["h1"] is not None


def test_qk_norm_gains_are_damped_at_the_first_step():
    """The tied-head k_norm discrepancy (findings 2026-10-10): its gradient sums independent heads at init."""
    for graph in (deep_transformer(tied=True), deep_transformer()):
        r = _report(graph, ADAM)
        assert r.damped == {"q_norm": [1], "k_norm": [1]}
        assert r.steps["k_norm"][0].deficit == HALF


def test_a_gradient_built_only_by_damped_changes_stays_damped():
    """Nothing else trains: the only changes W_q's gradient reads are the damped updates of W_q and W_k themselves, so
    the built term is as damped as they are and the deficit persists at every finite step."""
    graph = attention_graph(scale_heads=False)
    for name, p in graph.params.items():
        p.trainable = name in ("W_q", "W_k")
    r = _report(graph, ADAM)
    assert r.damped == {"W_q": [1, 2, 3], "W_k": [1, 2, 3]}


def test_undamped_steps_reproduce_the_derivation():
    d = derive_for(gpt(), ADAM)
    r = damping(d, ADAM, 2)
    assert r.damped == {}
    assert r.change[1] == {t: v for t, v in d.delta.items()}

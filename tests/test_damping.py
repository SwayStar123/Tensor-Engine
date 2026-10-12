"""`damping`: the per-step damped regime from the derivation's gradient series (retained init-scale term, built term)."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import (ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SOAP, Chain, Elementwise, Grafted, Kronecker,
                           Sphere, derive_for)
from tensor_engine.damping import damping
from tensor_engine.assumptions import BUILT_DERIVATIVE_ORDER, MOMENTUM_NONCANCELLATION
from tensor_engine.exponents import ONE, Mono
from tensor_engine.param_geometry import param_geometry
from tensor_engine.update_norms import Balanced, UnitRMS

from .models import deep_transformer, gpt
from .tp_models import attention_graph, mlp_zero_readout
from tensor_engine.primitives.sinkhorn import _conformance_graph as sinkhorn_graph
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.contract import Contract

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
        assert r.update(p, 1).value == r.derivation.params[p].mu - HALF
        assert r.update(p, 1).status == "exact"


def test_an_undamped_normaliser_takes_the_full_step():
    r = _report(attention_graph(scale_heads=False), LION)
    assert r.damped == {}
    assert r.steps["W_q"][0].grad == Mono.of(width=Fraction(-3, 2))


@pytest.mark.parametrize("optimizer, degree", [
    (SGD, 1), (ADAM, 1), (ADAFACTOR, 1), (MUON, 1), (SHAMPOO, 1), (SOAP, 1),
    (Chain(UnitRMS()), 1), (Sphere(ADAM, step="raw"), 1),
    (Chain(Grafted(Elementwise(), Kronecker(0.25, 0.25))), 1),
    (LION, 0), (Chain(Balanced()), 0), (Chain(UnitRMS(by="actual")), 0), (Sphere(ADAM), 0),
    (Chain(Grafted(Elementwise(damped=False), Kronecker(0.25, 0.25))), 0)])
def test_below_damping_homogeneity_composes(optimizer, degree):
    graph = attention_graph(scale_heads=False)
    w_q = graph.params["W_q"]
    derived = optimizer.below_damping_degree(w_q, param_geometry(graph)["W_q"])
    assert derived == degree
    assert ("W_q" in _report(graph, optimizer).damped) is bool(degree)


@pytest.mark.parametrize("optimizer", [ADAM, SGD, LION, MUON, SHAMPOO, SOAP, Chain(UnitRMS()),
                                        Chain(Balanced()), Chain(UnitRMS(by="actual"))])
def test_executed_transform_has_its_declared_below_damping_degree(optimizer):
    graph = attention_graph(scale_heads=False)
    parameter = graph.params["W_q"]
    geometry = param_geometry(graph)["W_q"]
    transform = optimizer.transform_for(parameter, geometry)
    degree = optimizer.below_damping_degree(parameter, geometry)
    gradient = torch.arange(1, 21, dtype=torch.float64).reshape(4, 5) * 1e-12
    base = transform.execute(gradient, {}, 1, (0.9, 0.99), 1e-3).norm()
    for scale in (0.125, 0.5):
        scaled = transform.execute(scale * gradient, {}, 1, (0.9, 0.99), 1e-3).norm()
        assert scaled / base == pytest.approx(scale ** degree, rel=2e-3, abs=2e-3)


@pytest.mark.parametrize("transform", [ADAFACTOR.transform, Grafted(Elementwise(), Kronecker(0.25, 0.25))])
def test_unexecuted_transform_is_rejected(transform):
    assert not transform.executable
    with pytest.raises(NotImplementedError, match="no torch execution for transform"):
        transform.execute(torch.ones(4, 5), {}, 1, (0.9, 0.99), 1e-3)


def test_damping_reports_its_assumptions_on_the_derivation():
    result = _report(attention_graph(scale_heads=False), ADAM)
    assert BUILT_DERIVATIVE_ORDER in result.derivation.stated
    assert MOMENTUM_NONCANCELLATION in result.derivation.stated


def test_sinkhorn_derivative_order_is_undetermined():
    result = _report(sinkhorn_graph(), ADAM, steps=2)
    step = result.steps["W_logits"][1]
    assert step.grad is None and step.deficit is None
    assert step.status == "undetermined: sinkhorn derivative order"


def test_built_gradient_derivative_orders_are_composed(monkeypatch):
    class SecondOrderContract(Contract):
        built_gradient_order = 2

    graph = attention_graph(scale_heads=False)
    for name, param in graph.params.items():
        param.trainable = name in ("W_q", "W_k")
    first_order = _report(graph, ADAM)
    monkeypatch.setitem(PRIMITIVES, "contract", SecondOrderContract())
    second_order = _report(graph, ADAM)
    assert first_order.steps["W_q"][1].built
    assert first_order.steps["W_q"][1].status == "upper_bound"
    assert not second_order.steps["W_q"][1].built
    assert second_order.steps["W_q"][1].status == "exact"

    SecondOrderContract.built_gradient_order = None
    unsupported = _report(graph, ADAM)
    assert unsupported.steps["W_q"][1].status == "undetermined: contract derivative order"


def test_alternating_gradient_exhibits_the_excluded_momentum_cancellation():
    beta = 0.9
    g1 = 1.0
    g2 = -beta * g1
    numerator = beta * g1 + g2
    second_moment = 0.99 * g1 ** 2 + g2 ** 2
    assert numerator == pytest.approx(0.0)
    assert second_moment > 0


@pytest.mark.parametrize("beta2", [0.5, 0.9, 0.99])
@pytest.mark.parametrize("history", [(4.0, 1.0, 1.0), (1.0, 1.0, 4.0)])
def test_bias_corrected_second_moment_bounds_and_exact_recurrence(beta2, history):
    state = 0.0
    for value in history:
        state = beta2 * state + (1 - beta2) * value ** 2
    exact = state / (1 - beta2 ** len(history))
    weights = [(1 - beta2) * beta2 ** (len(history) - i - 1) / (1 - beta2 ** len(history))
               for i in range(len(history))]
    weighted = sum(w * value ** 2 for w, value in zip(weights, history))
    assert exact == pytest.approx(weighted)
    assert min(value ** 2 for value in history) <= exact <= max(value ** 2 for value in history)
    assert sum(weights) == pytest.approx(1.0)


def test_structural_zeros_stay_the_onsets():
    """Zero readout: the hidden layers' first gradient is exactly zero; from step 2 it is built, at its full size."""
    r = _report(mlp_zero_readout(), ADAM)
    assert r.damped == {}
    assert [s.deficit for s in r.steps["W_h1"]] == [None, ONE, ONE]
    assert r.steps["W_h1"][1].built
    assert r.change[0]["h1"] is None and r.change[1]["h1"] is not None


def test_a_pretrained_zero_init_weight_is_not_a_structural_zero():
    graph = mlp_zero_readout()
    graph.freeze("W_out", pretrained=True)
    r = _report(graph, ADAM)
    assert [s.deficit for s in r.steps["W_h1"]] == [ONE, ONE, ONE]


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
    assert r.update("W_q", 2).status == "upper_bound"
    assert {change.status for change in r.change[1].values() if change is not None} == {"upper_bound"}


def test_undamped_steps_reproduce_the_derivation():
    d = derive_for(gpt(), ADAM)
    r = damping(d, ADAM, 2)
    assert r.damped == {}
    assert {t: None if v is None else v.value for t, v in r.change[1].items()} == {t: v for t, v in d.delta.items()}

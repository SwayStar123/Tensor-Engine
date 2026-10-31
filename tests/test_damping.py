"""`damping`: the per-step damped regime from the derivation's gradient series (retained init-scale term, built term)."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import (ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SOAP, Chain, Elementwise, Graph, Grafted,
                           Kronecker, Rotated, Sphere, derive_for)
from tensor_engine.damping import Estimate, _built_deficit, damping
from tensor_engine.assumptions import BUILT_DERIVATIVE_ORDER, MOMENTUM_NONCANCELLATION
from tensor_engine.exponents import ONE, Mono
from tensor_engine.param_geometry import param_geometry
from tensor_engine.update_norms import Balanced, UnitRMS

from tensor_engine.model_zoo.models import deep_transformer, gpt
from .tp_models import attention_graph, mlp_zero_readout
from tensor_engine.primitives.sinkhorn import _conformance_graph as sinkhorn_graph

HALF = Mono.of(width=Fraction(1, 2))


def _report(graph, optimizer, steps=3):
    return damping(derive_for(graph, optimizer), optimizer, steps)


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=["adam", "sgd", "muon"])
def test_retained_attention_gradient_damps_the_first_step_only(optimizer):
    """The first retained attention gradient is damped."""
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
    (SGD, 1), (ADAM, 1), (MUON, 1), (SHAMPOO, 1), (SOAP, 1),
    (Chain(UnitRMS()), 1), (Sphere(ADAM, step="raw"), 1),
    (LION, 0), (Chain(Balanced()), 0), (Chain(UnitRMS(by="actual")), 0), (Sphere(ADAM), 0),
    ])
def test_below_damping_homogeneity_composes(optimizer, degree):
    graph = attention_graph(scale_heads=False)
    w_q = graph.params["W_q"]
    derived = optimizer.below_damping_degree(w_q, param_geometry(graph)["W_q"])
    transform = optimizer.transform_for(w_q, param_geometry(graph)["W_q"])
    manifold = optimizer.manifold_for(w_q, param_geometry(graph)["W_q"])
    has_damping_rule = transform.eps(Mono.of(gradient=1), ONE, ONE) is not None
    assert derived == (degree if has_damping_rule and (manifold is None or manifold.step == "raw") else None)
    assert ("W_q" in _report(graph, optimizer).damped) is bool(degree)


@pytest.mark.parametrize("optimizer", [ADAM, SGD, LION, MUON, SHAMPOO, SOAP, Chain(UnitRMS()),
                                        Chain(Balanced()), Chain(UnitRMS(by="actual")),
                                        Chain(Kronecker()), Chain(Rotated()), Sphere(ADAM),
                                        Sphere(ADAM, step="raw")])
def test_executed_transform_has_its_declared_below_damping_degree(optimizer):
    graph = attention_graph(scale_heads=False)
    parameter = graph.params["W_q"]
    geometry = param_geometry(graph)["W_q"]
    transform = optimizer.transform_for(parameter, geometry)
    degree = optimizer.below_damping_degree(parameter, geometry)
    if degree is None:
        degree = transform.entry(Mono.of(gradient=1), ONE, ONE).get("gradient")
    manifold = optimizer.manifold_for(parameter, geometry)
    if manifold is not None and manifold.step == "normalized":
        degree = 0
    gradient = torch.arange(1, 21, dtype=torch.float64).reshape(4, 5) * 1e-12

    def later_step(scale):
        state = {}
        transform.execute(scale * gradient, state, 1, (0.9, 0.99), 1e-3)
        update = transform.execute(scale * gradient.flip(0), state, 2, (0.9, 0.99), 1e-3)
        if manifold is not None and manifold.step == "normalized":
            update = update / update.norm()
        return update.norm()

    base = later_step(1)
    for scale in (0.125, 0.5):
        assert later_step(scale) / base == pytest.approx(scale ** degree, rel=2e-3, abs=2e-3)


@pytest.mark.parametrize("transform", [ADAFACTOR.transform,
                                       Grafted(Elementwise(), Kronecker(block=(ONE, ONE)))])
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


def test_unused_unsupported_branch_does_not_taint_gradient_order():
    graph = Graph()
    input_dim, hidden = graph.dim("input"), graph.dim("hidden", width=1)
    value = graph.linear(graph.input("x", input_dim), hidden, "W")
    graph.loss(value)
    side = graph.dim("unused_side")
    logits = graph.linear(value, (side, side), "unused_W")
    graph.sinkhorn(logits, side, side, "unused_sinkhorn")

    result = _report(graph, ADAM, steps=2)

    assert result.steps["W"][1].status == "exact"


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
    assert r.steps["W_h1"][1].status == "exact"
    assert r.change[0]["h1"] is None and r.change[1]["h1"] is not None


def test_built_term_status_follows_its_inputs():
    exact = Estimate(HALF)
    uncertain = Estimate(ONE, "upper_bound")

    assert _built_deficit([exact]).status == "exact"
    assert _built_deficit([exact, uncertain]).status == "upper_bound"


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
    """Self-built gradients remain damped."""
    graph = attention_graph(scale_heads=False)
    for name, p in graph.params.items():
        p.trainable = name in ("W_q", "W_k")
    r = _report(graph, ADAM)
    assert r.damped == {"W_q": [1, 2, 3], "W_k": [1, 2, 3]}
    assert r.update("W_q", 2).status == "exact"
    assert {change.status for change in r.change[1].values() if change is not None} == {"exact"}


def test_uncertain_updates_do_not_taint_an_independent_branch():
    graph = attention_graph(scale_heads=False)
    independent = graph.linear(graph.input("independent_x", graph.dim("independent_in")),
                               graph.dim("independent_out"), "independent_W")
    graph.loss(independent)
    for name, parameter in graph.params.items():
        parameter.trainable = name in ("W_q", "W_k", "independent_W")

    result = _report(graph, ADAM, steps=2)

    assert result.steps["W_q"][1].status == "exact"
    assert result.change[1]["scores"].status == "exact"
    assert result.change[1]["independent_W"].status == "exact"


def test_undamped_steps_reproduce_the_derivation():
    d = derive_for(gpt(), ADAM)
    r = damping(d, ADAM, 2)
    assert r.damped == {}
    assert {t: None if v is None else v.value for t, v in r.change[1].items()} == {t: v for t, v in d.delta.items()}


def test_the_first_gate_step_follows_the_damped_reading_only_while_its_gradient_sits_below_eps():
    """mHC's res-logit weights read near-identical stream copies, so their step-0 gradient is init-scale (n^-1/2 below
    the training scale eps tracks): `damping` reads their first update, and the logits' and the Sinkhorn mixing's
    change, at n^-1/2. Measured at ``BASE_EPS`` the step is g / eps there and the changes follow it; at a negligible
    eps the same step is sign-like and they follow the undamped reading (n^0). W_pre's larger gradient stays above eps
    at both. So the regime of a first change, and with it the reference of a step-1 delta check, is set by the
    gradient's base constant against eps's, which the exponents do not carry."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.validate import BASE_EPS, _ratios, measure
    graph, ratios = conformance_graph(), (1, 2, 4, 8)
    d = derive_for(graph, ADAM, init_independent_of=())
    first = damping(d, ADAM, 1).change[0]
    x = np.log(ratios)

    def engine(m):
        return np.polyfit(x, [np.log(m.value(_ratios("width", r))) for r in ratios], 1)[0]

    measured = {}
    for eps in (BASE_EPS, 1e-12):
        data = measure(graph, ADAM, "width", ratios, {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}, {"stream": 2},
                       batch=2, seq=4, seeds=3, derivation=d, base_eps=eps)[2]
        measured[eps] = {t: np.polyfit(x, np.log([data[r]["delta", t] for r in ratios]), 1)[0]
                         for t in ("W_res", "B", "W_pre")}
    for t in ("W_res", "B", "W_pre"):
        assert engine(first[t].value) == pytest.approx(-0.5) and engine(d.delta[t]) == pytest.approx(0)
    for t in ("W_res", "B"):
        assert abs(measured[BASE_EPS][t] + 0.5) < 0.15 and abs(measured[1e-12][t]) < 0.2, (t, measured)
    assert abs(measured[BASE_EPS]["W_pre"]) < 0.25 and abs(measured[1e-12]["W_pre"]) < 0.25, measured

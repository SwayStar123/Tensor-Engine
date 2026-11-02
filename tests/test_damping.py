"""`damping`: the per-step damped regime from the derivation's gradient series (retained init-scale term, built term)."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import (ADAFACTOR, ADAM, ADAM_MINI, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Chain, Elementwise, Graph,
                           Grafted, Kronecker, Rotated, Sphere, derive_for)
from tensor_engine.damping import StepStatus, damping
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
        assert r.update(p, 1) == r.derivation.params[p].mu - HALF


def test_damping_measures_from_the_gradient_the_lr_is_sized_by():
    """The reference is `Optimizer.step_gradient`: a normaliser makes W_r's init gradient (n^1/2) exceed its training
    one (1); SGD's lr is sized by that peak, so W_r's and embed's delayed steps (a zero-init readout) fall n^1/2 short;
    Shampoo's falling step (degree -1) is sized by the training gradient, so they are full."""
    g = Graph()
    vocab, d, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("k")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    y = g.norm(g.linear(g.norm(h, "ln"), k, "W_r"), "ln_r")
    g.loss(g.linear(y, vocab, "unembed", zero_init=True))
    for optimizer, deficit in ((SGD, HALF), (SHAMPOO2, ONE)):
        r = _report(g, optimizer)
        assert (r.retained["W_r"], r.training["W_r"]) == (HALF, ONE)
        for p in ("embed", "W_r"):
            assert [s.deficit for s in r.steps[p]] == [None, deficit, deficit], (optimizer.name, p)


def test_a_falling_step_at_an_init_gradient_below_the_training_one_is_damped_not_enlarged():
    """Shampoo2's matrices (degree -1) state `FALLING_STEP`, its Adam vectors and SGD / Adam do not. W_q's init gradient
    (n^-3/2) is below its training one (n^-1): the damping set at the training scale makes its first step n^1/2 smaller,
    not larger (degree +1 below the damping); W_v's equal gradients give the full step."""
    from tensor_engine.calculus import FALLING_STEP
    graph = attention_graph(scale_heads=False)
    r = _report(graph, SHAMPOO2, steps=1)
    matrices = {name for name, p in graph.params.items() if p.is_matrix}
    assert matrices and set(graph.params) - matrices
    assert {name for name, s in r.derivation.param_stated.items() if FALLING_STEP in s} == matrices
    for optimizer in (ADAM, SGD):
        d = derive_for(graph, optimizer)
        assert FALLING_STEP not in d.stated and not any(FALLING_STEP in s for s in d.param_stated.values())
    assert r.training["W_q"] - r.retained["W_q"] == HALF
    assert r.steps["W_q"][0].deficit == HALF and r.update("W_q", 1).value == r.derivation.params["W_q"].mu - HALF
    assert r.retained["W_v"] == r.training["W_v"] and r.steps["W_v"][0].deficit == ONE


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


@pytest.mark.parametrize("optimizer", [ADAM, SGD, LION, ADAFACTOR, ADAM_MINI, MUON, SHAMPOO, SOAP, Chain(UnitRMS()),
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


def test_unexecuted_transform_is_rejected():
    transform = Grafted(Elementwise(), Kronecker(block=(ONE, ONE)))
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
    assert (step.status, step.undetermined_by) == (StepStatus.UNDETERMINED, "sinkhorn")
    assert "undetermined: sinkhorn derivative order" in str(result)


def test_an_undetermined_deficit_changes_at_most_its_smallest_so_far():
    """With the input frozen, W_logits' output changes by its own update alone: at step 2 (deficit undetermined) its
    gradient's terms only add, so the change is read at step 1's deficit, not dropped."""
    graph = sinkhorn_graph()
    graph.freeze("embed")
    r = _report(graph, ADAM, steps=2)
    assert r.update("W_logits", 2) is None
    assert r.change[1]["W_logits"] == r.change[0]["W_logits"] == Mono.of(width=Fraction(-1, 2))


def test_unused_unsupported_branch_does_not_taint_gradient_order():
    graph = Graph()
    input_dim, hidden = graph.dim("input"), graph.dim("hidden", width=1)
    value = graph.linear(graph.input("x", input_dim), hidden, "W")
    graph.loss(value)
    side = graph.dim("unused_side")
    logits = graph.linear(value, (side, side), "unused_W")
    graph.sinkhorn(logits, side, side, "unused_sinkhorn")

    result = _report(graph, ADAM, steps=2)

    assert result.steps["W"][1].status == StepStatus.EXACT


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
    assert r.steps["W_h1"][1].status == StepStatus.EXACT
    assert r.steps["W_h1"][0].status == StepStatus.STRUCTURAL_ZERO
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
    """Self-built gradients remain damped."""
    graph = attention_graph(scale_heads=False)
    for name, p in graph.params.items():
        p.trainable = name in ("W_q", "W_k")
    r = _report(graph, ADAM)
    assert r.damped == {"W_q": [1, 2, 3], "W_k": [1, 2, 3]}


def test_undamped_steps_reproduce_the_derivation():
    d = derive_for(gpt(), ADAM)
    r = damping(d, ADAM, 2)
    assert r.damped == {}
    assert r.change[1] == dict(d.delta)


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
        assert engine(first[t]) == pytest.approx(-0.5) and engine(d.delta[t]) == pytest.approx(0)
    for t in ("W_res", "B"):
        assert abs(measured[BASE_EPS][t] + 0.5) < 0.15 and abs(measured[1e-12][t]) < 0.2, (t, measured)
    assert abs(measured[BASE_EPS]["W_pre"]) < 0.25 and abs(measured[1e-12]["W_pre"]) < 0.25, measured

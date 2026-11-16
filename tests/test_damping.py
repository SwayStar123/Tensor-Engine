"""`damping`: the per-step damped regime from the derivation's gradient series (retained init-scale term, built term)."""
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import (ADAFACTOR, ADAM, ADAM_MINI, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Chain, Elementwise, Graph,
                           Grafted, Kronecker, Rotated, Sphere, derive_for, provenance, step_damping)
from tensor_engine.solve import UNSETTLED_SHARES, evaluate_resolved
from tensor_engine.assumptions import BUILT_DERIVATIVE_ORDER, MOMENTUM_NONCANCELLATION
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.model_zoo.models import deep_transformer, gpt, readout_into_stack, two_heads
from tensor_engine.onset import _step_order, orders, untrained
from tensor_engine.provenance import PER_AXIS_KEPT, WHOLE_CHANGE_READ
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives.sinkhorn import _conformance_graph as sinkhorn_graph
from tensor_engine.step_damping import Estimate, _built_deficit, _gradient, _peak, damping
from tensor_engine.update_norms import Balanced, UnitRMS

from .test_tp_compare_conventions import MUON_HIDDEN_ADAM_EDGES
from .tp_models import attention_graph, mlp_zero_readout

HALF = Mono.of(width=Fraction(1, 2))


def _report(graph, optimizer, steps=3):
    return damping(derive_for(graph, optimizer), optimizer, steps)


def test_retained_attention_gradient_damps_the_first_step_only():
    """The first retained attention gradient falls short of the training one SGD's lr is sized by."""
    r = _report(attention_graph(scale_heads=False), SGD)
    assert r.damped == {"W_q": [1], "W_k": [1]}
    for p in ("W_q", "W_k"):
        first, second = r.steps[p][:2]
        assert (first.grad, first.built, first.deficit) == (Mono.of(width=Fraction(-3, 2)), False, HALF)
        assert (second.grad, second.built, second.deficit) == (Mono.of(width=-1), True, ONE)
        assert r.update(p, 1).value == r.derivation.params[p].mu - HALF
        assert r.update(p, 1).status == "exact"


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_an_eps_sized_at_the_retained_gradient_takes_the_full_first_step(optimizer):
    """A damped step's eps sits at its run's smallest gradient (`solve.size_eps`), here the retained one: no step is
    damped."""
    r = _report(attention_graph(scale_heads=False), optimizer)
    assert r.damped == {}
    for p in ("W_q", "W_k"):
        assert r.steps[p][0].grad == r.retained[p] == r.derivation.params[p].eps_gradient
        assert r.retained[p].strictly_below(r.training[p])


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
    # an eps sits at its run's smallest gradient (`solve.size_eps`): only an undamped step growing with it falls short
    assert ("W_q" in _report(graph, optimizer).damped) is (derived is None and bool(degree))


def test_a_growing_damped_step_is_continuous_at_its_eps():
    """A step growing with the gradient (Kronecker powers 1/8: degree 1/2) whose eps sits below its sizing gradient
    (`onset._step_order`): at the eps its damped and undamped orders meet; below it the step falls at the below-damping
    degree from there, not from the sizing gradient."""
    optimizer = Chain(Kronecker(0.125, 0.125))
    graph = attention_graph(scale_heads=False)
    p, geometry = graph.params["W_q"], param_geometry(graph)["W_q"]
    degree, damped = optimizer.noise_powers(p, geometry)[0], optimizer.below_damping_degree(p, geometry)
    assert 0 < degree != damped
    mu, training, eps_at = Mono.of(width=-1), Mono.of(width=-1), Mono.of(width=Fraction(-3, 2))

    def step(g, at):
        return _step_order(optimizer, p, geometry, mu, g, training, training, at)
    assert step(eps_at, eps_at) == step(eps_at, None)
    g = Mono.of(width=-2)
    assert step(g, eps_at) == step(eps_at, None) + (g - eps_at) * damped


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


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_qk_norm_gains_take_the_full_first_step(tied):
    """Their init gradient sums independent heads (measured r^-0.49 untied; tied, a Stein term through ln_f gives r^0
    that the INIT reading misses: todo item 5, findings 2026-10-25): eps sized at it (`solve.size_eps`) damps
    neither."""
    r = _report(deep_transformer(tied=tied), ADAM)
    assert r.damped == {}
    for gain in ("q_norm", "k_norm"):
        assert r.retained[gain] == r.derivation.params[gain].eps_gradient
        assert r.retained[gain].le(r.training[gain]) and r.retained[gain] != r.training[gain]


def test_a_gradient_built_only_by_damped_changes_stays_damped():
    """Self-built gradients remain damped (SGD: its lr is sized by the training gradient)."""
    graph = attention_graph(scale_heads=False)
    for name, p in graph.params.items():
        p.trainable = name in ("W_q", "W_k")
    r = _report(graph, SGD)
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


@pytest.mark.parametrize("init", [None, {"W_o": "zero"}])
def test_damping_reads_the_init_provenance_once_at_its_derivation_s_zero_set(init, monkeypatch):
    """Damping evaluates under its derivation's zero set (`provenance.memoized`): the init provenance the stream updates'
    write means read is computed once, for that zero set."""
    graph = deep_transformer()
    d = derive_for(graph, ADAM, init=init)
    calls, real = [], provenance._init_provenance
    monkeypatch.setattr(provenance, "_init_provenance", lambda g, zero: calls.append(zero) or real(g, zero))
    damping(d, ADAM)
    assert calls == [provenance.zero_params(graph, init or {})]


def test_an_evaluation_outside_a_derivation_reads_the_init_provenance_once(monkeypatch):
    """`solve.evaluate_resolved` outside any `provenance.memoized` scope opens one at no zero set: one computation."""
    graph = deep_transformer()
    d = derive_for(graph, ADAM)
    calls, real = [], provenance._init_provenance
    monkeypatch.setattr(provenance, "_init_provenance", lambda g, zero: calls.append(zero) or real(g, zero))
    evaluate_resolved(graph, d.scales, d.assumptions, d.evaluated_factors)
    assert calls == [provenance.zero_params(graph, {})]


def test_a_reader_of_a_derivation_evaluates_at_its_zero_set(monkeypatch):
    """`onset.orders` at another reading, outside any scope, evaluates at the derivation's zero set
    (`provenance.zero_set`), not at none."""
    graph, init = deep_transformer(), {"W_o": "zero"}
    d = derive_for(graph, ADAM, init=init)
    calls, real = [], provenance._init_provenance
    monkeypatch.setattr(provenance, "_init_provenance", lambda g, zero: calls.append(zero) or real(g, zero))
    assert provenance.zero_params(graph, init) != provenance.zero_params(graph, {})
    orders(d, ADAM, reading=d.assumptions)
    assert calls == [provenance.zero_params(graph, init)]


def _attention_qk():
    graph = attention_graph(scale_heads=False)
    for name, p in graph.params.items():
        p.trainable = name in ("W_q", "W_k")
    return graph


@pytest.mark.parametrize("build, note, status", [(two_heads, PER_AXIS_KEPT, "undetermined"),
                                                 (_attention_qk, WHOLE_CHANGE_READ, "upper_bound")],
                         ids=["axes settle: per-axis product", "an axis does not settle: whole change"])
def test_a_step_read_at_per_axis_built_shares_keeps_its_reason_and_status(build, note, status, monkeypatch):
    """Damping's evaluations whose built shares do not settle jointly (`provenance.derive_propagation`): where each axis
    settles, the per-axis product is kept, checking neither joint stability nor optimality, so the step's changes are
    undetermined; where an axis does not, the share is the whole change built, a bound. The reason is an issue."""
    d = derive_for(build(), ADAM)
    real = provenance.built_parts

    def unsettled(derivation):
        found = real(derivation)
        return found if isinstance(derivation, provenance._Along) else [replace(p, settled=False) for p in found]

    monkeypatch.setattr(provenance, "built_parts", unsettled)
    r = damping(d, ADAM)
    reasons = [i for i in r.derivation.issues if i.startswith("step damping")]
    assert reasons and all(i.endswith(note) for i in reasons)
    assert {c.status for change in r.change for c in change.values() if c is not None} == {status}


def test_a_built_term_leading_on_some_ray_carries_its_bound():
    """Retained n^-1 exact, built bounded above by L^-1: their max is neither (the built term sets it where n > L), so
    the gradient is a bound; a built bound below or equal to the retained term leaves it exact."""
    retained, bounded = Mono.of(width=-1), Estimate(Mono.of(depth=-1), "upper_bound")
    g, leads = _gradient(retained, bounded)
    assert g == Estimate(retained.max(bounded.value), "upper_bound") and leads
    assert g.value not in (retained, bounded.value)
    assert _gradient(retained, Estimate(Mono.of(width=-2), "upper_bound")) == (Estimate(retained, "exact"), False)
    assert _gradient(retained, Estimate(retained, "upper_bound")) == (Estimate(retained, "exact"), False)
    assert _gradient(None, bounded) == (bounded, True)


def test_an_undetermined_term_leaves_its_gradient_and_peak_undetermined_wherever_it_is():
    """An undetermined built term below the retained one, or an undetermined gradient below an exact peak, may truly
    lead: the gradient or peak is undetermined, not exact."""
    retained, low = Mono.of(width=-1), Mono.of(width=-2)
    assert _gradient(retained, Estimate(low, "undetermined")) == (Estimate(retained, "undetermined"), False)
    assert _peak(Estimate(retained, "exact"), Estimate(low, "undetermined")) == Estimate(retained, "undetermined")
    assert _peak(Estimate(low, "undetermined"), Estimate(retained, "exact")) == Estimate(retained, "undetermined")


def test_a_deficit_off_an_earlier_bounded_peak_is_a_bound():
    """A later exact gradient below a peak an upper-bound step set takes the peak's status; one above it, its own."""
    bounded = Estimate(Mono.of(width=Fraction(1, 2)), "upper_bound")
    assert _peak(bounded, Estimate(ONE, "exact")) == bounded
    assert _peak(bounded, Estimate(Mono.of(width=1), "exact")) == Estimate(Mono.of(width=1), "exact")
    assert _peak(None, Estimate(ONE, "exact")) == Estimate(ONE, "exact")


def test_undamped_steps_reproduce_the_derivation():
    """gpt's key biases are untrained (`onset.untrained`): unstepped, they take no damped steps."""
    d = derive_for(gpt(), ADAM)
    r = damping(d, ADAM, 2)
    assert r.damped == {}
    assert set(r.steps) == {name for name, p in d.params.items() if p.mu is not None}
    assert "b_q0" in r.steps and "b_k0" in untrained(d.source) and "b_k0" not in r.steps
    assert {t: None if v is None else v.value for t, v in r.change[1].items()} == {t: v for t, v in d.delta.items()}


@pytest.mark.parametrize("optimizer", [ADAM, MUON, MUON_HIDDEN_ADAM_EDGES], ids=lambda o: o.name)
def test_a_reading_at_no_one_time_that_does_not_settle_is_refused_with_its_reason(optimizer):
    """The init-scale reading damping sizes its steps at does not settle here: refused, saying why."""
    d = derive_for(readout_into_stack(final_norm=True), optimizer)
    assert d.settled
    with pytest.raises(DerivationError, match="a state at no one time.*residual stream gradients change by"):
        damping(d, optimizer)


def test_a_step_read_at_capped_shares_keeps_its_reason_and_reads_its_changes_as_bounds(monkeypatch):
    """Step 2's damped evaluation succeeds only through a capped share: its reason is an issue of the report and every
    change read off it is an upper bound, never exact. Step 3's built gradient, bounded by those, does not lead W_q's
    retained one (it is at most that), so its update stays exact (SGD: damped by its gradient, not by an eps)."""
    real, calls = step_damping.evaluate_with_shares, []

    def capped(*args):
        result = real(*args)
        calls.append(result)
        if len(calls) != 2:
            return result
        # `solve._derived_propagation`'s pin issue
        pin = (f"{UNSETTLED_SHARES}read by W_k are not derived (a reduced scale of 33 monomials (more than 32)): "
               "read as the whole change built (the operator-norm bound)")
        return replace(result, issues=result.issues + [pin], capped_shares={"W_k": pin})

    monkeypatch.setattr(step_damping, "evaluate_with_shares", capped)
    graph = attention_graph(scale_heads=False)
    for name, p in graph.params.items():
        p.trainable = name in ("W_q", "W_k")
    r = _report(graph, SGD)
    assert [i for i in r.derivation.issues if i.startswith("step damping")] == [
        f"step damping at step 2: {UNSETTLED_SHARES}read by W_k are not derived (a reduced scale of 33 monomials (more "
        "than 32)): read as the whole change built (the operator-norm bound)"]
    assert {c.status for c in r.change[0].values() if c is not None} == {"exact"}
    assert {c.status for c in r.change[1].values() if c is not None} == {"upper_bound"}
    step = r.steps["W_q"][2]
    assert not step.built and step.grad == r.retained["W_q"] and r.update("W_q", 3).status == "exact"

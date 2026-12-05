"""`EPS_DAMPED_ONSET`: a damped step's eps sized at the smallest reading of its run (`solve.size_eps`), so nothing is
stated, and its fallback where a reading is refused, does not settle or is exactly zero."""
import copy
from dataclasses import replace

import pytest

from tensor_engine import ADAM, MUON, SHAMPOO2, Sphere, SOAP, TrainingScale, derive, derive_for, onset, parameterize, parts, solve
from tensor_engine.assumptions import (EPS_BELOW_TRAINED_GRADIENT, EPS_DAMPED_ONSET, EPS_UPPER_READING,
                                       ONSET_EPS_SCHEDULE, Assumptions, GradientScale)
from tensor_engine.claims.core import Bounds
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.model_zoo.models import hourglass, transformer
from tensor_engine.solve import InvalidState
from tests.test_delta_mixers_gate import mixer, smallest_readings
from tests.test_fused_slices import Attention, derived
from tests.test_gradient_peak import normalised_projection
from tests.tp_models import attention_graph


def stated(d) -> set[str]:
    return {name for name, items in d.param_stated.items() if EPS_DAMPED_ONSET in items}


def damped(d, optimizer=ADAM) -> set[str]:
    """The parameters whose step has an eps, as `solve` filters them (not an independent oracle: the other tests compare
    the stated set with derived gradients)."""
    return set(solve.eps_params(d, optimizer))


def test_an_init_sized_eps_sits_at_the_smaller_trained_gradient():
    """Under `GradientScale.INIT` a normaliser makes W_r's (and upstream) gradient larger at init than in training:
    eps sits at the smaller trained one (the run's smallest reading), so no step is damped and nothing is stated."""
    init = derive_for(normalised_projection(), ADAM, Assumptions(gradient_scale="init"))
    trained = derive_for(normalised_projection(), ADAM)
    smallest = smallest_readings(init, ADAM)
    assert set(smallest) == damped(init) and stated(init) == stated(trained) == set()
    assert {n: init.params[n].eps_gradient for n in smallest} == smallest
    below = {n for n in smallest if not init.params[n].grad.le(trained.params[n].grad)}
    assert below and all(smallest[n].le(trained.params[n].grad) and smallest[n] != init.params[n].grad for n in below)


@pytest.mark.parametrize("failure", ["refused", "unsettled"])
def test_an_unread_other_scale_states_every_damped_step(monkeypatch, failure):
    """The other scale's evaluation refused, or not settled: every damped step is stated, none skipped."""
    real = solve.evaluate_resolved

    def other(graph, scales, assumptions, factors, unsettled=False):
        result = real(graph, scales, assumptions, factors, unsettled)
        if assumptions.gradient_scale is not GradientScale.INIT:
            return result
        if failure == "refused":
            raise DerivationError("planted refusal")
        result.unsettled = ("planted",)
        return result

    monkeypatch.setattr(solve, "evaluate_resolved", other)
    d = derive_for(mixer(False), ADAM)
    assert stated(d) == damped(d) != set()


def test_an_exactly_zero_other_scale_gradient_states_its_step(monkeypatch):
    """A parameter whose gradient at the other scale is exactly zero (None) has no order to size its eps at: it alone
    is stated."""
    real = solve.evaluate_resolved

    def other(graph, scales, assumptions, factors, unsettled=False):
        result = real(graph, scales, assumptions, factors, unsettled)
        if assumptions.gradient_scale is GradientScale.INIT:
            result.params["W_v"].grad = None
        return result

    monkeypatch.setattr(solve, "evaluate_resolved", other)
    d = derive_for(mixer(False), ADAM)
    assert "W_v" in damped(d) and stated(d) == {"W_v"}


def test_an_unread_slice_reading_states_every_damped_step(monkeypatch):
    def refused(*args, **kwargs):
        raise DerivationError("planted refusal")

    monkeypatch.setattr(parts, "slice_gradients", refused)
    d = derived(lambda w: Attention(w, "chunk"))[1]
    assert stated(d) == damped(d) != set()


def test_a_falling_step_keeps_eps_at_its_sizing_gradient_and_states_its_onset():
    """Shampoo2's matrices step with gradient degree -1 (`calculus.FALLING_STEP`): eps caps them at the training
    gradient, so where a reading falls below it (attention's W_q / W_k at init) the onset is stated and eps not
    lowered."""
    d = derive_for(transformer(), SHAMPOO2)
    smallest = smallest_readings(d, SHAMPOO2)
    below = {n for n, g in smallest.items() if g != d.params[n].grad and SHAMPOO2.noise_powers(
        d.params[n].param, d.params[n].geometry)[0] < 0}
    assert below and below <= stated(d)
    assert all((d.params[n].eps_gradient or d.params[n].grad) == d.params[n].grad for n in below)


def test_a_step_still_damped_rechecks_the_others_in_the_damped_recurrence(monkeypatch):
    """Where a step stays unsized (here: a planted zero at the other scale), the others' readings are re-read in the
    damped recurrence it changes; a reading there below a sized eps states that step too."""
    real_other, real_orders = solve.evaluate_resolved, onset.orders

    def zero(graph, scales, assumptions, factors, unsettled=False):
        result = real_other(graph, scales, assumptions, factors, unsettled)
        if assumptions.gradient_scale is GradientScale.INIT:
            result.params["W_v"].grad = None
        return result

    def lowered(d, optimizer, damping=True, reading=None, peak=None):
        out = real_orders(d, optimizer, damping, reading, peak)
        if not damping:
            return out
        typed = [step | {"W_q": r._replace(gradient=r.gradient - Mono.of(width=1))} if (r := step.get("W_q")) else step
                 for step in out.typed]
        return replace(out, typed=typed)

    monkeypatch.setattr(solve, "evaluate_resolved", zero)
    monkeypatch.setattr(onset, "orders", lowered)
    d = derive_for(mixer(False), ADAM)
    assert stated(d) == {"W_v", "W_q"}


@pytest.mark.parametrize("refused", ["recurrence", "unaligned", "cut", "cut unaligned"])
def test_a_refused_recurrence_states_every_eps_step(monkeypatch, refused):
    """A refused recurrence, or one cut before its fixed point (later steps unread: no smallest reading), sizes no
    eps: every eps step states its onset; a cut free run is not read as damping nothing."""
    real = onset.orders

    def planted(d, optimizer, damping=True, reading=None, peak=None):
        if refused == "recurrence":
            raise InvalidState("planted refusal")
        out = real(d, optimizer, damping, reading, peak)
        if refused == "unaligned":
            return replace(out, lower=None)
        return replace(out, lower=replace(out.lower, converged=False)) if "unaligned" in refused else replace(
            out, converged=False)

    monkeypatch.setattr(onset, "orders", planted)
    d = derive_for(mixer(False), ADAM)
    assert stated(d) == damped(d) != set()
    if refused.startswith("cut"):
        assert not onset._damps_nothing(d, ADAM, onset.orders(d, ADAM, damping=False))


def test_damping_reads_the_damped_recurrence_where_an_eps_is_above_a_reading():
    """`onset.orders` returns the undamped recurrence only where every eps sits at or below each gradient it meets
    (`_damps_nothing`); with W_q's eps planted above one, the damped recurrence differs."""
    d = derive_for(mixer(False), ADAM)
    free = onset.orders(d, ADAM, damping=False)
    assert onset.orders(d, ADAM) is free
    d.params["W_q"].eps_gradient = d.params["W_q"].grad + Mono.of(width=1)
    assert not onset._damps_nothing(d, ADAM, free)
    assert onset.orders(d, ADAM) is not free and onset.orders(d, ADAM).update != free.update


def attained(run: onset.Orders) -> onset.Orders:
    """``run`` with every reading taken as attained: the eps comparison alone decides `_damps_nothing`."""
    exact = [{p: r._replace(bound=Bounds.EXACT) for p, r in step.items()} for step in run.typed]
    layers = [{p: tuple(r._replace(bound=Bounds.EXACT) for r in found) for p, found in step.items()}
              for step in run.layer_grad]
    lower = None if run.lower is None else attained(run.lower)
    return replace(run, typed=exact, layer_grad=layers, lower=lower)


def test_an_eps_at_a_reading_only_bounded_above_leaves_its_damping_open():
    """AttnRes reads its depth queries' representative gradients only bounded above (`solve.GradReading`): an eps at or
    below every reading may still damp the step (the gradient may be smaller): the damped recurrence runs, records
    where (`Orders.open`) and rests its later steps on `EPS_UPPER_READING`; the same readings taken as attained damp
    nothing."""
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive_for(attnres_graph(), ADAM)
    free = onset.orders(d, ADAM, damping=False)
    upper = {p for step in (*free.typed, *free.lower.typed) for p, r in step.items() if r.bound is Bounds.UPPER}
    assert {"read_attn0", "q_norm0"} <= upper
    assert onset._damps_nothing(d, ADAM, attained(free)) and not onset._damps_nothing(d, ADAM, free)
    damped = onset.orders(d, ADAM)
    assert "read_attn0" in damped.open[0] and EPS_UPPER_READING in damped.stated
    assert upper <= {n for n, items in d.param_stated.items() if EPS_UPPER_READING in items}


def test_the_largest_reading_is_exact_only_where_an_exact_one_reaches_it():
    """`solve._largest`: the layers' largest reading is EXACT only where an EXACT reading attains it on every ray."""
    n, depth = Mono.of(width=-1), Mono.of(depth=-1)
    exact, upper = Bounds.EXACT, Bounds.UPPER
    largest = lambda *readings: solve._largest([solve.GradReading(g, b) for g, b in readings])
    assert largest((n, exact), (depth, upper)).bound is upper        # the upper one sets it where L < n
    assert largest((n, exact), (n + depth, upper)) == solve.GradReading(n, exact)
    assert largest((n, upper), (n, exact)).bound is exact
    assert largest((n, upper), (n + depth, exact)).bound is upper


def test_an_earliest_layer_is_typed_at_its_own_state():
    """AttnRes's depth queries: the representative's init reading max(L^(-3/2) n^(-1/2), L^-1 n^-1) is only bounded
    above, the earliest layer's L^-2 n^(-1/2), read at its own state (`solve.earliest_layer`), attained: only the
    representative's states are short (`ParamResult.eps_short`), not inherited by the earliest copy."""
    from fractions import Fraction
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive_for(attnres_graph(), ADAM)
    r = d.params["read_attn0"]
    assert [x.bound for x in r.layer_grads] == [Bounds.EXACT, Bounds.EXACT] and r.grad_bound is Bounds.EXACT
    short = {(s.scale, s.step, s.bracket) for s in r.eps_short}
    assert ("init", None, None) in short and (None, 1, "aligned") in short
    assert r.eps_gradient == Mono.of(depth=-2, width=Fraction(-1, 2))      # sized at the earliest layer's reading
    assert not any(s.earliest for s in r.eps_short)


def test_an_eps_above_the_earliest_layers_reading_damps_that_copy_alone(monkeypatch):
    """`_damps_nothing` reads each layer's reading (`Orders.layer_grad`): an AttnRes query's eps planted at L^(-3/2)
    n^(-1/2), at or below every representative step reading but above the earliest layer's L^-2 n^(-1/2), damps the
    earliest copy's Adam step by L^(-1/2) (`_step_order`); that copy grows by its damped step, the representative's by
    its own (`solve.state`'s ``earliest``)."""
    from fractions import Fraction
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive_for(attnres_graph(), ADAM)
    free = onset.orders(d, ADAM, damping=False)
    assert onset._damps_nothing(d, ADAM, attained(free))
    eps = Mono.of(depth=Fraction(-3, 2), width=Fraction(-1, 2))
    assert [g for step in free.grad for g in (step["read_attn0"],) if not eps.le(g)] == []
    assert any(not eps.le(r.gradient) for step in free.layer_grad for r in step["read_attn0"])
    d.params["read_attn0"].eps_gradient = eps
    assert not onset._damps_nothing(d, ADAM, attained(free))
    calls, real = [], onset.state

    def spy(derivation, scales, a, forward=None, layers=True, forward_at=None, earliest=None):
        if layers:
            calls.append((scales["read_attn0"].grown, (earliest or scales)["read_attn0"].grown))
        return real(derivation, scales, a, forward, layers, forward_at, earliest)
    monkeypatch.setattr(onset, "state", spy)
    damped = onset.orders(d, ADAM)
    mu = d.scales["read_attn0"].mu
    assert damped is not free and calls[1] == (mu, mu + Mono.of(depth=Fraction(-1, 2))), calls


def test_an_eps_below_the_trained_gradient_is_stated_exactly_where_sized_below_it():
    """Here the init-scale reading is the run's smallest (the softmax score's gradient below the trained one at W_q,
    W_k): an eps sized there falls relative to the trained gradient in training (its share n^(e_min - e_trained)),
    stated on exactly those parameters (`EPS_BELOW_TRAINED_GRADIENT`), nowhere else."""
    d = derive_for(attention_graph(scale_heads=False), ADAM)
    at_init = solve._at_other_scale(d)
    lowered = {n for n, r in d.params.items() if not r.grad.le(at_init.params[n].grad)}
    assert lowered and lowered != set(d.params)
    assert {n for n, s in d.param_stated.items() if EPS_BELOW_TRAINED_GRADIENT in s} == lowered


def test_an_onset_eps_under_the_batch_law_is_stated():
    """With batch / duration factors, an eps sized below the trained gradient takes the training noise's law, which the
    first gradients it sits at need not follow: stated on exactly those rules (`ONSET_EPS_SCHEDULE`)."""
    d = derive_for(attention_graph(scale_heads=False), ADAM)
    rules = parameterize(d, ADAM, training=TrainingScale())
    lowered = {n for n, r in d.params.items() if r.eps_gradient is not None and not r.grad.le(r.eps_gradient)}
    assert lowered and {n for n, rule in rules.items() if ONSET_EPS_SCHEDULE in rule.assumes} == lowered
    assert not any(ONSET_EPS_SCHEDULE in rule.assumes for rule in parameterize(d, ADAM).values())


def test_eps_sized_for_one_optimizer_are_refused_for_another():
    """`solve.eps_mismatch`: a transformer's eps sized for Adam are not Shampoo2's (its falling steps keep W_q / W_k's
    at the training gradient), so Shampoo2 refuses that derivation and takes the one derived for it; SOAP sizes the
    same gradients as Adam, but reads other update structures, so `parameterize` refuses it there
    (`solve.structure_mismatch`)."""
    adam = derive_for(transformer(), ADAM)
    with pytest.raises(ValueError, match="its eps are sized for adam, not shampoo2: W_k0, W_k1, W_q0, W_q1 sized"):
        parameterize(adam, SHAMPOO2)
    shampoo = derive_for(transformer(), SHAMPOO2)
    assert solve.eps_mismatch(shampoo, SHAMPOO2) is None and parameterize(shampoo, SHAMPOO2)
    names = solve.eps_params(adam, SOAP)
    resized = solve.eps_sized_for(adam, SOAP)
    assert names and all(resized.params[n].eps_gradient == adam.params[n].eps_gradient for n in names)
    assert stated(resized) == stated(adam) and solve.eps_mismatch(adam, SOAP) is None
    with pytest.raises(ValueError, match="derived for adam, which reads its structures otherwise than soap"):
        parameterize(adam, SOAP)


def test_a_derivation_without_an_optimizer_has_its_eps_sized_by_parameterize():
    """`derive` without an optimizer sizes no eps (each sits at its gradient): `parameterize` sizes them for its
    optimizer on a copy, as `derive(optimizer=...)` and `derive_for` size them (Adam's W_q / W_k at their smaller init
    reading). It derives what the optimizer's sizing needs and nothing of another optimizer, so sizing is not refused."""
    plain, sized = derive(transformer()), derive_for(transformer(), ADAM)
    lowered = sorted(n for n, r in sized.params.items() if r.eps_gradient not in (None, r.grad))
    assert lowered
    rules, expected = parameterize(plain, ADAM), parameterize(sized, ADAM)
    assert {n: rules[n].eps for n in lowered} == {n: expected[n].eps for n in lowered}
    assert plain.eps_sized is None and all(r.eps_gradient is None for r in plain.params.values())
    stepped = derive(transformer(), optimizer=ADAM)
    eps_gradients = [{n: r.eps_gradient for n, r in d.params.items()} for d in (stepped, sized)]
    assert eps_gradients[0] == eps_gradients[1] and stated(stepped) == stated(sized)


def test_a_copied_derivation_keeps_the_sizes_of_its_own_optimizer():
    """An optimizer is its descriptor, not its object: a deep copy of a derivation sized for Adam (its optimizer copied
    with it) is Adam's, so its eps sizes and row steps are kept, not re-read; another optimizer's sizing still differs."""
    d = derive_for(transformer(), ADAM)
    copied = copy.deepcopy(d)
    assert copied.eps_sized is not ADAM and copied.eps_sized == ADAM == copy.deepcopy(ADAM) != SHAMPOO2
    assert solve.eps_sized_for(copied, ADAM) is copied and solve.eps_mismatch(copied, ADAM) is None
    assert parts.row_steps_mismatch(copied, ADAM) is None
    assert parameterize(copied, copy.deepcopy(ADAM)) == parameterize(d, ADAM)
    assert solve.eps_mismatch(copied, SHAMPOO2) is not None


@pytest.mark.parametrize("optimizer, name", [(ADAM, "W_b"), (Sphere(MUON, edge=ADAM, exclude_input=True), "merge")],
                         ids=["adam", "hyperp"])
def test_a_standalone_init_derivation_reads_another_networks_gradient(optimizer, name):
    """A standalone init-scale derivation reads ``name``'s gradient lower than eps on some rays, but it picks other
    inits (``merge``'s, ``split``'s sigma): another network. At the shipped scales the init reading is eps exactly."""
    d = derive_for(hourglass(), optimizer)
    standalone = derive_for(hourglass(), optimizer, Assumptions(gradient_scale="init"))
    eps = d.params[name].eps_gradient
    assert not eps.le(standalone.params[name].grad)
    assert {p for p in d.params if d.scales[p] != standalone.scales[p]} == {"merge", "split"}
    assert all(d.scales[p].sigma != standalone.scales[p].sigma for p in ("merge", "split"))
    assert solve._at_other_scale(d).params[name].grad == eps and name not in stated(d)

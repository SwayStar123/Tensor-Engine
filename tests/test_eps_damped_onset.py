"""`EPS_DAMPED_ONSET`: a damped step's eps sized at the smallest reading of its run (`solve.size_eps`), so nothing is
stated, and its fallback where a reading is refused, does not settle or is exactly zero."""
import copy
from dataclasses import fields, replace

import pytest
import torch

from tensor_engine import (ADAM, MUON, SHAMPOO2, Graph, Sphere, SOAP, TrainingScale, derive, derive_for, onset, parameterize,
                           parts, solve, trace)
from tensor_engine.assumptions import (EPS_BELOW_TRAINED_GRADIENT, EPS_DAMPED_ONSET, EPS_UPPER_READING,
                                       ONSET_EPS_SCHEDULE, Assumptions, Cause, GradientScale)
from tensor_engine.claims.core import Bounds
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.grad_reading import exact, largest, mapped, upper
from tensor_engine.model_zoo.models import hourglass, transformer
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.solve import InvalidState
from tensor_engine.validate import upper_only_eps
from tests.test_delta_mixers_gate import mixer, smallest_readings
from tests.test_fused_slices import Attention, derived
from tests.test_gradient_peak import normalised_projection
from tests.test_unread_positions import FEATURES, GatedHeads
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
            result.params["W_v"].reading = exact(None)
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
            result.params["W_v"].reading = exact(None)
        return result

    def lowered(d, optimizer, damping=True, reading=None, peak=None):
        out = real_orders(d, optimizer, damping, reading, peak)
        if not damping:
            return out
        grad = [step | {"W_q": mapped(r, lambda g: g - Mono.of(width=1))} if (r := step.get("W_q")) else step
                for step in out.grad]
        return replace(out, grad=grad)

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
    grad = [{p: exact(r.gradient) for p, r in step.items()} for step in run.grad]
    layers = [{p: {k: exact(r.gradient) for k, r in found.items()} for p, found in step.items()} for step in run.layers]
    lower = None if run.lower is None else attained(run.lower)
    return replace(run, grad=grad, layers=layers, lower=lower)


def test_an_eps_at_a_reading_only_bounded_above_leaves_its_damping_open():
    """AttnRes reads its depth queries' representative gradients only bounded above (`grad_reading`): an eps at or
    below every reading may still damp the step (the gradient may be smaller): the damped recurrence runs, records
    where (`Orders.open`) and rests its later steps on `EPS_UPPER_READING`; the same readings taken as attained damp
    nothing."""
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive_for(attnres_graph(), ADAM)
    free = onset.orders(d, ADAM, damping=False)
    upper = {p for step in (*free.grad, *free.lower.grad) for p, r in step.items() if r.bound is Bounds.UPPER}
    assert {"read_attn0", "q_norm0"} <= upper
    assert onset._damps_nothing(d, ADAM, attained(free)) and not onset._damps_nothing(d, ADAM, free)
    damped = onset.orders(d, ADAM)
    assert "read_attn0" in damped.open[0] and EPS_UPPER_READING in damped.stated
    assert upper <= {n for n, items in d.param_stated.items() if EPS_UPPER_READING in items}


def test_the_largest_reading_is_exact_only_where_an_exact_one_reaches_it():
    """`grad_reading.largest`: the layers' largest reading is EXACT only where a lower end reaches it on every ray;
    else bounded above, its lower end the largest one."""
    n, depth = Mono.of(width=-1), Mono.of(depth=-1)
    why = {Cause.UNATTAINED}
    assert largest([exact(n), upper(depth, why)]) == upper(n.max(depth), why, n)   # the upper one sets it where L < n
    assert largest([exact(n), upper(n + depth, why)]) == exact(n)
    assert largest([upper(n, why), exact(n)]) == exact(n)
    assert largest([upper(n, why), exact(n + depth)]) == upper(n, why, n + depth)
    assert largest([upper(n, why), upper(depth, why, n)]) == upper(n.max(depth), why, n)


def test_an_earliest_layer_is_typed_at_its_own_state():
    """AttnRes's depth queries: the representative's init reading max(L^(-3/2) n^(-1/2), L^-1 n^-1) is only bounded
    above, the earliest layer's L^-2 n^(-1/2), read at its own state (`solve.earliest_layer`), attained: only the
    representative's states are short (`ParamResult.eps_short`), not inherited by the earliest copy."""
    from fractions import Fraction
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive_for(attnres_graph(), ADAM)
    r = d.params["read_attn0"]
    assert [x.bound for x in r.layers.values()] == [Bounds.EXACT, Bounds.EXACT] and r.reading.bound is Bounds.EXACT
    short = {(s.scale, s.step, s.bracket) for s in r.eps_short}
    assert ("init", None, None) in short and (None, 1, "aligned") in short
    assert r.eps_gradient == Mono.of(depth=-2, width=Fraction(-1, 2))      # sized at the earliest layer's reading
    assert not any(s.layer for s in r.eps_short)


def _softplus_read() -> Graph:
    """A depth stack whose block reads it (zero queries) through softplus, an unattained claim, and pushes back."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack", depth=Mono.of(depth=1))
    a = g.norm(g.act(g.depth_read(stack, "read", zero_init=True), "softplus", name="soft"), "ln")
    stack = g.depth_push(stack, g.linear(a, d, "W"), "push")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out", zero_init=True), "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_an_earliest_layer_bounded_above_at_its_own_state_is_short_there():
    """Behind softplus the depth query's copies are both only bounded above, at their own orders (the representative
    L^-2, the earliest layer L^-1): each copy's states are short under its own key (`EpsState.layer`), and the
    parameter's reading, their largest, is the earliest one's."""
    r = derive_for(_softplus_read(), ADAM).params["read"]
    assert {k: (x.gradient, x.bound) for k, x in r.layers.items()} == {
        None: (Mono.of(depth=-2), Bounds.UPPER), "stack": (Mono.of(depth=-1), Bounds.UPPER)}
    assert r.reading == r.layers["stack"]
    short = {(s.scale, s.step, s.bracket, s.layer) for s in r.eps_short}
    for layer in (None, "stack"):
        assert {("init", None, None, layer), ("training", None, None, layer), (None, 1, "aligned", layer)} <= short


def test_an_eps_above_the_earliest_layers_reading_damps_that_copy_alone(monkeypatch):
    """`_damps_nothing` reads each layer's reading (`Orders.layers`): an AttnRes query's eps planted at L^(-3/2)
    n^(-1/2), at or below every representative step reading but above the earliest layer's L^-2 n^(-1/2), damps the
    earliest copy's Adam step by L^(-1/2) (`_step_order`); that copy grows by its damped step, the representative's by
    its own (`solve.state`'s ``earliest``)."""
    from fractions import Fraction
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive_for(attnres_graph(), ADAM)
    free = onset.orders(d, ADAM, damping=False)
    assert onset._damps_nothing(d, ADAM, attained(free))
    eps = Mono.of(depth=Fraction(-3, 2), width=Fraction(-1, 2))
    assert [r for step in free.grad for r in (step["read_attn0"],) if not eps.le(r.gradient)] == []
    assert any(not eps.le(r.gradient) for step in free.layers for r in step["read_attn0"].values())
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


def test_sizing_eps_for_another_optimizer_writes_nothing_of_the_derivation(monkeypatch):
    """`solve.eps_sized_for` sizes a copy: the crossover the other reading's gradient rule lists for a parameter
    (planted) lands on the copy alone, every field of the derivation as it was (a shallow copy shares the
    ``crossovers`` `size_eps` writes)."""
    d = derive_for(transformer(), ADAM)
    name = solve.eps_params(d, SOAP)[0]
    other = solve._at_other_scale(d)
    claim = next(c for found in d.crossovers.values() for c in found)
    planted = replace(other, crossovers={**other.crossovers, ("param", name): (claim,)})
    monkeypatch.setattr(solve, "_at_other_scale", lambda d: planted)
    before = solve._own_copy(d)
    assert claim in solve.eps_sized_for(d, SOAP).crossovers["param", name]
    assert [field.name for field in fields(d)
            if field.init and getattr(d, field.name) != getattr(before, field.name)] == []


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


def test_a_state_the_damped_recurrence_reads_only_by_an_upper_bound_is_short(monkeypatch):
    """Shampoo2 leaves GatedHeads' heads p and q damped at onset, so `size_eps` rereads the others in the damped
    recurrence. A step-2 reading of r there only bounded above (planted: the term a damped step exposes) is short
    like the undamped run's (`ParamResult.eps_short`), stated, and opens the runs reading step 2
    (`validate.upper_only_eps`); unplanted, r has no short state."""
    traced = trace(GatedHeads, lambda m: (torch.randn(4, 5, FEATURES),), None, {"x": "BTF"}, axes={"width": (32, 64)})
    init = {"r.weight": "zero", "s.weight": "zero"}
    clean = derive_for(traced.graph, SHAMPOO2, init=init)
    assert {"p.weight", "q.weight"} <= {n for n, s in clean.param_stated.items() if EPS_DAMPED_ONSET in s}
    assert not clean.params["r.weight"].eps_short
    real = onset.orders

    def exposed(derivation, optimizer, damping=True, **kwargs):
        run = real(derivation, optimizer, damping, **kwargs)
        if not damping:
            return run
        at = run.grad[1]["r.weight"]
        return replace(run, grad=[run.grad[0], {**run.grad[1], "r.weight": upper(at.gradient, {Cause.UNATTAINED})},
                                  *run.grad[2:]])
    monkeypatch.setattr(onset, "orders", exposed)
    d = derive_for(traced.graph, SHAMPOO2, init=init)
    r = d.params["r.weight"]
    assert EPS_UPPER_READING in d.param_stated["r.weight"]
    assert [(s.step, s.bracket) for s in r.eps_short] == [(2, "aligned")]
    assert upper_only_eps(r, (), 2) == f"{EPS_UPPER_READING.name} at step=2 bracket=aligned"
    assert upper_only_eps(r, (), 1) is None

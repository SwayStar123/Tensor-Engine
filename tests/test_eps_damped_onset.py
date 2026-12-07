"""`EPS_DAMPED_ONSET`: a damped step's eps sized at its trained gradient (`solve.size_eps`), stated where a reading is
below it, and where a trained reading is refused, does not settle or is exactly zero."""
import copy
from dataclasses import replace

import pytest

from tensor_engine import ADAM, SHAMPOO2, SOAP, derive, derive_for, onset, parameterize, parts, solve
from tensor_engine.assumptions import EPS_BELOW_TRAINED_GRADIENT, EPS_DAMPED_ONSET, Assumptions, GradientScale
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono, mono_min
from tensor_engine.model_zoo.models import transformer
from tensor_engine.solve import InvalidState
from tests.test_delta_mixers_gate import check_eps_sizes, mixer
from tests.test_fused_slices import Attention, derived
from tests.test_gradient_peak import normalised_projection


def stated(d) -> set[str]:
    return {name for name, items in d.param_stated.items() if EPS_DAMPED_ONSET in items}


def damped(d, optimizer=ADAM) -> set[str]:
    """The parameters whose step has an eps, as `solve` filters them (not an independent oracle: the other tests compare
    the stated set with derived gradients)."""
    return set(solve.eps_params(d, optimizer))


def free_eps(d, optimizer=ADAM) -> None:
    """Plants each eps at or below every reading of the undamped recurrence, so it damps none of its steps."""
    free = onset.orders(d, optimizer, damping=False)
    for n in damped(d, optimizer):
        d.params[n].eps_gradient = mono_min(
            [g for run in (free, free.lower) for step in run.grad if (g := step.get(n)) is not None]
            + [g for run in (free, free.lower) for step in run.layer_grad for g in step.get(n, ())])


def test_an_init_scale_derivation_sizes_eps_at_the_trained_gradient():
    """Under `GradientScale.INIT` a normaliser makes W_r's (and upstream) gradient larger at init than in training:
    eps sits at the trained one (`check_eps_sizes`), below its own init-scale gradient there."""
    init = derive_for(normalised_projection(), ADAM, Assumptions(gradient_scale="init"))
    check_eps_sizes(init, ADAM)
    at_training = solve._at_other_scale(init)
    below = {n for n in damped(init) if not init.params[n].grad.le(at_training.params[n].grad)}
    assert below and all(init.params[n].eps_gradient != init.params[n].grad for n in below)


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


def zeroed(name: str, scale: GradientScale):
    """`solve.evaluate_resolved` with ``name``'s gradient at ``scale`` planted exactly zero."""
    real = solve.evaluate_resolved

    def planted(graph, scales, assumptions, factors, unsettled=False):
        result = real(graph, scales, assumptions, factors, unsettled)
        if assumptions.gradient_scale is scale:
            result.params[name].grad = None
        return result
    return planted


def test_an_exactly_zero_trained_gradient_states_its_step(monkeypatch):
    """A parameter whose training-scale gradient is exactly zero (None) has no order to size its eps at: it is stated
    (read from an init-scale derivation, whose other scale is the training one)."""
    clean = derive_for(mixer(False), ADAM, Assumptions(gradient_scale="init"))
    monkeypatch.setattr(solve, "evaluate_resolved", zeroed("W_v", GradientScale.TRAINING))
    d = derive_for(mixer(False), ADAM, Assumptions(gradient_scale="init"))
    assert "W_v" in damped(d) and d.params["W_v"].eps_gradient is None and stated(d) == stated(clean) | {"W_v"}


def test_an_exactly_zero_init_gradient_sizes_its_eps_at_the_trained_one(monkeypatch):
    """An exactly zero init-scale gradient takes no step and sizes nothing: eps stays at the trained gradient."""
    clean = derive_for(mixer(False), ADAM)
    monkeypatch.setattr(solve, "evaluate_resolved", zeroed("W_v", GradientScale.INIT))
    d = derive_for(mixer(False), ADAM)
    assert d.params["W_v"].eps_gradient == clean.params["W_v"].eps_gradient is not None and stated(d) == stated(clean)


def test_an_unread_slice_reading_states_every_damped_step(monkeypatch):
    def refused(*args, **kwargs):
        raise DerivationError("planted refusal")

    monkeypatch.setattr(parts, "slice_gradients", refused)
    d = derived(lambda w: Attention(w, "chunk"))[1]
    assert stated(d) == damped(d) != set()


@pytest.mark.parametrize("optimizer", [ADAM, SHAMPOO2], ids=lambda o: o.name)
def test_an_onset_reading_below_the_trained_gradient_states_its_step(optimizer):
    """Attention's W_q / W_k gradients are below their trained ones at init: eps stays above that reading (Adam's and
    Shampoo2's falling steps alike) and their onset is stated."""
    d = derive_for(transformer(), optimizer)
    at_init = solve._at_other_scale(d)
    below = {n for n in damped(d, optimizer) if not d.params[n].grad.le(at_init.params[n].grad)}
    assert below and below <= stated(d)
    assert all(not d.params[n].eps_gradient.le(at_init.params[n].grad) for n in below)


def damped_lowered(name: str, before_fixed_point: bool):
    """`onset.orders` with ``name``'s damped-recurrence gradients lowered by n^-1: at the steps before its fixed point
    only, or at every step."""
    real = onset.orders

    def lowered(d, optimizer, damping=True, reading=None, peak=None):
        out = real(d, optimizer, damping, reading, peak)
        if not damping:
            return out
        last = len(out.grad) - 1 if before_fixed_point else len(out.grad)
        grad = [dict(step) | {name: step[name] - Mono.of(width=1)} if k < last and step.get(name) is not None
                else step for k, step in enumerate(out.grad)]
        return replace(out, grad=grad)
    return lowered


def test_a_damped_recurrence_reading_below_eps_states_that_step(monkeypatch):
    """A reading of the damped recurrence (here W_q's, planted n^-1 lower before its fixed point) below a sized eps
    states that step; its fixed point unchanged, its eps is not lowered."""
    clean = derive_for(mixer(False), ADAM)
    monkeypatch.setattr(onset, "orders", damped_lowered("W_q", True))
    d = derive_for(mixer(False), ADAM)
    assert stated(d) == stated(clean) | {"W_q"} and d.params["W_q"].eps_gradient == clean.params["W_q"].eps_gradient


def test_a_fixed_point_falling_with_every_lowering_states_every_step(monkeypatch):
    """A damped loop whose fixed point stays below eps lowers eps to it; one that falls with every lowering (planted:
    always n^-1 below) never settles, and every eps step is stated."""
    monkeypatch.setattr(onset, "orders", damped_lowered("W_q", False))
    d = derive_for(mixer(False), ADAM)
    assert stated(d) == damped(d) != set()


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
    (`_damps_nothing`; planted so, `free_eps`); with W_q's eps planted above one, the damped recurrence differs."""
    d = derive_for(mixer(False), ADAM)
    free_eps(d)
    free = onset.orders(d, ADAM, damping=False)
    assert onset.orders(d, ADAM) is free
    d.params["W_q"].eps_gradient = d.params["W_q"].grad + Mono.of(width=1)
    assert not onset._damps_nothing(d, ADAM, free)
    assert onset.orders(d, ADAM) is not free and onset.orders(d, ADAM).update != free.update


def test_an_eps_above_the_earliest_layers_reading_damps_that_copy_alone(monkeypatch):
    """`_damps_nothing` reads each layer's reading (`Orders.layer_grad`): an AttnRes query's eps planted at L^(-3/2)
    n^(-1/2), at or below every representative step reading but above the earliest layer's L^-2 n^(-1/2), damps the
    earliest copy's Adam step by L^(-1/2) (`_step_order`); that copy grows by its damped step, the representative's by
    its own (`solve.state`'s ``earliest``)."""
    from fractions import Fraction
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive_for(attnres_graph(), ADAM)
    free_eps(d)
    free = onset.orders(d, ADAM, damping=False)
    assert onset._damps_nothing(d, ADAM, free)
    eps = Mono.of(depth=Fraction(-3, 2), width=Fraction(-1, 2))
    assert [g for step in free.grad for g in (step["read_attn0"],) if not eps.le(g)] == []
    assert any(not eps.le(g) for step in free.layer_grad for g in step["read_attn0"])
    d.params["read_attn0"].eps_gradient = eps
    assert not onset._damps_nothing(d, ADAM, free)
    calls, real = [], onset.state

    def spy(derivation, scales, a, forward=None, layers=True, forward_at=None, earliest=None):
        if layers:
            calls.append((scales["read_attn0"].grown, (earliest or scales)["read_attn0"].grown))
        return real(derivation, scales, a, forward, layers, forward_at, earliest)
    monkeypatch.setattr(onset, "state", spy)
    damped = onset.orders(d, ADAM)
    mu = d.scales["read_attn0"].mu
    assert damped is not free and calls[1] == (mu, mu + Mono.of(depth=Fraction(-1, 2))), calls


def test_an_eps_below_the_whole_trained_gradient_is_stated_exactly_where_a_slice_puts_it_there():
    """A per-entry eps sized at a fused parameter's smallest trained slice, below its whole trained gradient, falls
    relative to the larger slices: stated on exactly those parameters (`EPS_BELOW_TRAINED_GRADIENT`)."""
    d = derived(lambda w: Attention(w, "chunk"))[1]
    by_slice = parts.slice_gradients(d, GradientScale.TRAINING)[0]
    below = {n for n, found in by_slice.items() if n in damped(d)
             and any(not d.params[n].grad.le(g) for layers in found for g in layers)}
    assert below and {n for n, s in d.param_stated.items() if EPS_BELOW_TRAINED_GRADIENT in s} == below


def test_eps_sized_for_one_optimizer_are_refused_for_another():
    """`solve.eps_mismatch`: eps sized otherwise than Shampoo2 sizes them (planted: W_q0's lowered) are refused for it,
    and Shampoo2 takes the derivation derived for it; SOAP sizes the same gradients as Adam, but reads other update
    structures, so `parameterize` refuses it there (`solve.structure_mismatch`)."""
    adam = derive_for(transformer(), ADAM)
    planted = copy.deepcopy(adam)
    planted.params["W_q0"].eps_gradient -= Mono.of(width=1)
    with pytest.raises(ValueError, match="its eps are sized for adam, not shampoo2: .*W_q0"):
        parameterize(planted, SHAMPOO2)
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
    optimizer on a copy, as `derive(optimizer=...)` and `derive_for` size them. It derives what the optimizer's sizing
    needs and nothing of another optimizer, so sizing is not refused."""
    plain, sized = derive(transformer()), derive_for(transformer(), ADAM)
    names = solve.eps_params(sized, ADAM)
    assert names
    rules, expected = parameterize(plain, ADAM), parameterize(sized, ADAM)
    assert {n: rules[n].eps for n in names} == {n: expected[n].eps for n in names}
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

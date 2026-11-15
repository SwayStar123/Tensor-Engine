"""`EPS_DAMPED_ONSET`: a damped step's eps sized at the smallest reading of its run (`solve.eps_sizes`), so nothing is
stated, and its fallback where a reading is refused, does not settle or is exactly zero."""
import pytest

from tensor_engine import ADAM, derive_for, parts, solve
from tensor_engine.assumptions import EPS_DAMPED_ONSET, Assumptions, GradientScale
from tensor_engine.errors import DerivationError
from tests.test_delta_mixers_gate import mixer, smallest_readings
from tests.test_fused_slices import Attention, derived
from tests.test_gradient_peak import normalised_projection


def stated(d) -> set[str]:
    return {name for name, items in d.param_stated.items() if EPS_DAMPED_ONSET in items}


def damped(d) -> set[str]:
    """The damped parameters, as `solve` filters them (not an independent oracle: the other tests compare the stated
    set with derived gradients)."""
    return set(solve.damped_params(d, ADAM))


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

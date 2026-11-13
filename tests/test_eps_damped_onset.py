"""`EPS_DAMPED_ONSET`: a damped step whose gradient at the run's other gradient scale is below the gradient its eps is
sized at (`solve.eps_damped`), in both directions, and its fallback where that reading is refused or does not settle."""
import pytest

from tensor_engine import ADAM, derive_for, parts, solve
from tensor_engine.assumptions import EPS_DAMPED_ONSET, Assumptions, GradientScale
from tensor_engine.errors import DerivationError
from tests.test_delta_mixers_gate import mixer
from tests.test_fused_slices import Attention, derived
from tests.test_gradient_peak import normalised_projection


def stated(d) -> set[str]:
    return {name for name, items in d.param_stated.items() if EPS_DAMPED_ONSET in items}


def damped(d) -> set[str]:
    """The damped parameters, as `solve` filters them (not an independent oracle: the other tests compare the stated
    set with derived gradients)."""
    return set(solve.damped_params(d, ADAM))


def test_an_init_sized_eps_above_the_trained_gradient_is_stated():
    """Under `GradientScale.INIT` eps is sized at the init gradient; a normaliser makes W_r's (and upstream) larger at
    init than in training, so every trained step is eps-damped. Sized at the training gradient nothing is: the init
    one is the larger."""
    init = derive_for(normalised_projection(), ADAM, Assumptions(gradient_scale="init"))
    trained = derive_for(normalised_projection(), ADAM)
    # stated where the init gradient (its eps's size) is above the trained one on some ray
    assert stated(init) == {n for n in damped(init) if not init.params[n].grad.le(trained.params[n].grad)} != set()
    assert all(trained.params[n].grad.le(init.params[n].grad) and trained.params[n].grad != init.params[n].grad
               for n in stated(init))
    assert stated(trained) == set()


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


def test_an_unread_slice_reading_states_every_damped_step(monkeypatch):
    def refused(d, gradient_scale=None):
        raise DerivationError("planted refusal")

    monkeypatch.setattr(parts, "slice_gradients", refused)
    d = derived(lambda w: Attention(w, "chunk"))[1]
    assert stated(d) == damped(d) != set()

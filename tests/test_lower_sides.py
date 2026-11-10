"""Lower-side attribution (`lower_sides`): an assumption read only upper-free is stated only where a consumer at the
returned rules needs its lower side, found by re-reading the evaluation with its readings as rest
(`solve.lower_parts`); where only tight rows need it, the rule is reported maximal under it (`NotMaximal.stated`)."""
from dataclasses import replace

import pytest

from tensor_engine import ADAM, SGD, derive_for
from tensor_engine.assumptions import (ACTIVATION_ALIGNMENT, BACKWARD_ALIGNMENT, GROWN_MAP_ATTAINMENT,
                                       READOUT_COHERENCE, READOUT_COHERENCE_GENERIC, NotMaximal)
from tensor_engine.lower_sides import _statuses
from tensor_engine.param_geometry import param_geometry
from tensor_engine.provenance import backward_regimes
from tensor_engine.solve import dominance, gradient_parts, gradient_readers, lower_parts
from tests.derivation_grid import ASSUMPTIONS, GRAPHS


def _derive(model: str, optimizer, assumptions: str = "default"):
    return derive_for(GRAPHS[model](), optimizer, ASSUMPTIONS[assumptions])


def _lost(d, optimizer, name: str) -> set:
    """The consumers whose certificate re-read with ``name``'s upper-free readings as rest is worse."""
    readers = gradient_readers(d, d.params, optimizer, param_geometry(d.graph))
    before = _statuses(d, lower_parts(d, frozenset()), readers)
    return {key for key, status in _statuses(d, lower_parts(d, frozenset({name})), readers).items()
            if status > before.get(key, 2)}


@pytest.mark.parametrize("model, optimizer", [("transformer", ADAM), ("mlp2_relu", SGD), ("deep", ADAM)])
def test_the_counterfactual_with_nothing_rested_is_the_gradient_split(model, optimizer):
    """`lower_parts` with no assumption rested reads the gradients exactly as `gradient_parts`."""
    d = _derive(model, optimizer)
    assert lower_parts(d, frozenset()).grad == gradient_parts(d)


def test_a_readout_whose_witness_is_the_built_term_states_readout_coherence_on_that_use():
    """mlp2 under SGD: the readout W_out's own change is not witnessed once its coherent built term (claims.
    PROPAGATION_SPLIT term 0) is rest, so readout coherence is stated, for that use (the non-lazy W_out) only."""
    d = _derive("mlp2_relu", SGD)
    lost = _lost(d, SGD, READOUT_COHERENCE_GENERIC)
    assert ("non-lazy", "W_out") in lost
    assert "non-lazy W_out" in d.lower_uses[READOUT_COHERENCE_GENERIC]
    assert READOUT_COHERENCE in {s.name for s in d.stated}
    assert not any(kind == "gradient" for kind, _ in lost)


def test_a_gradient_whose_attained_part_still_dominates_states_no_backward_alignment():
    """deep at alpha 1/2 under Adam: q_norm's gradient passes upper-free backward-alignment readings (the transposed
    grown parts), yet stays certified with them as rest, so q_norm does not rest on it; W_q's loses its certificate and
    does."""
    d = _derive("deep_alpha_half", ADAM)
    upstream = backward_regimes(d.graph, d.assumptions, d.scales, upper_free=True)
    assert BACKWARD_ALIGNMENT in upstream["q_norm"] and BACKWARD_ALIGNMENT in upstream["W_q"]
    rested = lower_parts(d, frozenset({BACKWARD_ALIGNMENT.name})).grad
    assert dominance(*rested["param", "q_norm"]) == dominance(*gradient_parts(d)["param", "q_norm"])
    assert BACKWARD_ALIGNMENT not in d.param_stated["q_norm"]
    assert ("gradient", "W_q") in _lost(d, ADAM, BACKWARD_ALIGNMENT.name)
    assert BACKWARD_ALIGNMENT in d.param_stated["W_q"]


@pytest.mark.parametrize("model, optimizer, assumptions, stated", [
    ("moe", SGD, "init_grads", ACTIVATION_ALIGNMENT), ("readout_stack", ADAM, "default", GROWN_MAP_ATTAINMENT)])
def test_a_tight_row_led_by_a_lower_only_reading_is_maximal_under_it(model, optimizer, assumptions, stated):
    """Where only tight rows lose their certificate without it, the assumption is not stated: the rules upstream are
    reported maximal under it (a `NotMaximal` carrying it), and the rules read without it are the same."""
    d = _derive(model, optimizer, assumptions)
    assert stated not in d.stated
    assert {kind for kind, _ in _lost(d, optimizer, stated.name)} <= {"row", "requirement"}
    under = [i for i in d.issues if isinstance(i, NotMaximal) and i.stated == stated]
    assert len(under) == 1 and under[0].params
    safe = derive_for(GRAPHS[model](), optimizer, replace(ASSUMPTIONS[assumptions], without=(stated.name,)))
    assert ({n: (r.sigma, r.mu) for n, r in safe.params.items()}, safe.factors) == (
        {n: (r.sigma, r.mu) for n, r in d.params.items()}, d.factors)

"""Lower-side attribution (`lower_sides`): an assumption read only upper-free is stated only where a consumer at the
returned rules needs its lower side, found by re-reading the evaluation with its readings as rest
(`solve.lower_parts`); where only tight rows need it, the rule is reported maximal under it (`NotMaximal.stated`)."""
import pytest

from tensor_engine import ADAM, SGD, derive_for
from tensor_engine.assumptions import (ACTIVATION_ALIGNMENT, BACKWARD_ALIGNMENT, GROWN_MAP_ATTAINMENT,
                                       READOUT_COHERENCE, READOUT_COHERENCE_GENERIC, NotMaximal)
from tensor_engine.lower_sides import _needs
from tensor_engine.param_geometry import param_geometry
from tensor_engine.provenance import backward_regimes
from tensor_engine.solve import dominance, gradient_parts, gradient_readers, lower_parts
from tests.derivation_grid import ASSUMPTIONS, GRAPHS


def _derive(model: str, optimizer, assumptions: str = "default"):
    return derive_for(GRAPHS[model](), optimizer, ASSUMPTIONS[assumptions])


def _lost(d, optimizer, name: str) -> set:
    """The consumers needing ``name``'s lower side alone (`lower_sides._needs`)."""
    readers = gradient_readers(d, d.params, optimizer, param_geometry(d.graph))
    return _needs(d, lower_parts(d, frozenset()), frozenset({name}), readers).get(name, set())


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


def test_a_tight_row_led_by_a_lower_only_reading_is_maximal_under_it():
    """moe at init gradients: activation alignment's readings lead only the routed output's change at its O(1) row.
    Without its lower side no requirement, bound or negative read loses anything (stability does not rest on it), only
    that row's attained part: it is not stated, and the rules upstream are reported maximal under it."""
    d = _derive("moe", SGD, "init_grads")
    assert ACTIVATION_ALIGNMENT not in d.stated and not d.unsound
    base, rested = lower_parts(d, frozenset()), lower_parts(d, frozenset({ACTIVATION_ALIGNMENT.name}))
    assert rested.rested.flagged <= base.rested.flagged and not rested.rested.negative
    assert {kind for kind, _ in _lost(d, SGD, ACTIVATION_ALIGNMENT.name)} == {"row"}
    under = [i for i in d.issues if isinstance(i, NotMaximal) and i.stated == ACTIVATION_ALIGNMENT]
    assert len(under) == 1 and under[0].params


def test_a_requirement_bounded_by_a_lower_only_reading_states_it():
    """readout_stack: the grown-map depth sum bounds the per-block grown action from above (residual's
    GROWN_RESPONSE requirement, the premise of claims.FORCED_RESPONSE_NEAR_IDENTITY): its lower side is a stability
    input, so grown-map attainment is stated, never reported maximal under."""
    d = _derive("readout_stack", ADAM)
    assert ("requirement", "mid.res") in _lost(d, ADAM, GROWN_MAP_ATTAINMENT.name)
    assert GROWN_MAP_ATTAINMENT in d.stated
    assert not [i for i in d.issues if isinstance(i, NotMaximal) and i.stated == GROWN_MAP_ATTAINMENT]


def test_a_rule_reading_a_rest_part_as_a_bound_fails_closed():
    """deep, normalised stream at alpha 1/2: re-read without grown-map attainment, a residual's rule bounds its writes
    by the rested stream change (`solve._probe_rests`): the op is flagged and the assumption stated for it."""
    d = _derive("deep_normalized_alpha_half", ADAM)
    lost = _lost(d, ADAM, GROWN_MAP_ATTAINMENT.name)
    assert any(kind == "flagged" for kind, _ in lost)
    assert GROWN_MAP_ATTAINMENT in d.stated
    assert any(use.endswith("not split by attainment") for use in d.lower_uses[GROWN_MAP_ATTAINMENT.name])


def test_an_evaluation_not_split_states_every_lower_only_reading_on_its_gradients():
    """Copies' deviations are not split by attainment: every assumption read only upper-free is stated, on every
    trained parameter whose gradient reads it."""
    from tensor_engine.primitives import hyper_residual
    d = derive_for(hyper_residual.conformance_graph(), ADAM)
    reading = backward_regimes(d.graph, d.assumptions, d.scales)
    for name, uses in d.lower_uses.items():
        assert "the evaluation, not split by attainment here" in uses
        assert name in {s.name for s in d.stated}
        assert all(name in {s.name for s in d.param_stated[p]} for p, found in reading.items()
                   if name in {s.name for s in found} and d.params[p].mu is not None)


def test_a_replayed_rule_call_logs_the_sides_a_run_logs():
    """`rule_memo` replays a recorded call's bound sides: an evaluation inside `bound_sides` logs the same sides with
    the memo on and off (each once: `claims.core.lower_only` reads them as a set)."""
    from tensor_engine import rule_memo
    from tensor_engine.claims.core import bound_sides
    from tensor_engine.solve import evaluate_resolved
    d = _derive("transformer", ADAM)

    def sides():
        with bound_sides() as (found, _):
            evaluate_resolved(d.graph, d.scales, d.assumptions, d.evaluated_factors)
        return set(found)
    with rule_memo.scope(fresh=True):
        recorded, replayed = sides(), sides()
    with rule_memo.suspended():
        assert recorded == replayed == sides()

"""DeepSeek-V4 replica: the Muon derivation and its capture certificates (see `test_frontier_replicas.py`)."""

import pytest

from tensor_engine import MUON, derive_for, parameterize
from tensor_engine.rules_data import _stated
from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import rules, traced

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_deepseek_v4_capture_is_not_inferred_from_feedback_reachability",
    "test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
})


shared.define_tests(globals())


@pytest.mark.slow
@shared.reading("deepseek_v4", "muon")
def test_deepseek_v4_capture_is_not_inferred_from_feedback_reachability(replica_tier):
    """The exported certificates apply the propagated input law, not a feedback-name proxy."""
    import json
    import re

    from tensor_engine import export_rules, load_rules
    from tensor_engine.capture import DICTIONARY_GAP, NORMALISATION_FLOOR, Law, Outcome

    names = list(traced("deepseek_v4", replica_tier).graph.params)
    feedback = tuple(name for name in names if name.endswith(".hc.fn.weight"))
    controls = (*(name for name in names if re.fullmatch(r"blocks\.0\.(csa|hca)\.body\.(wkv|wgate_c)\.weight", name)),
                "collapse.fn.weight")
    assert feedback and len(controls) > 1 and {"collapse.fn.weight"} <= set(names)

    derivation = rules("deepseek_v4", "muon", replica_tier)[0]
    renamed = traced("deepseek_v4", replica_tier).graph
    targets = feedback + controls
    ordered = [*targets, *(name for name in names if name not in targets)]
    shift = len(targets)
    if len(ordered) < 2 * shift:
        raise ValueError("DeepSeek-V4 graph has too few non-target parameters for the rename probe")
    rename = dict(zip(ordered, ordered[shift:] + ordered[:shift]))
    renamed.params = {rename[name]: param for name, param in renamed.params.items()}
    for name, param in renamed.params.items():
        param.name = name
    renamed.depth_tied = {rename[name] for name in renamed.depth_tied}

    renamed_derivation = derive_for(renamed, MUON, init_independent_of=())
    muon_rules = parameterize(derivation, MUON)
    renamed_rules = parameterize(renamed_derivation, MUON)
    exported = json.loads(json.dumps(export_rules(
        derivation, muon_rules, optimizer=MUON,
        base_sizes={"width": 32, "depth": 1, "experts": 1, "granularity": 1})))
    renamed_exported = json.loads(json.dumps(export_rules(
        renamed_derivation, renamed_rules, optimizer=MUON,
        base_sizes={"width": 32, "depth": 1, "experts": 1, "granularity": 1})))
    loaded = load_rules(exported)
    renamed_loaded = load_rules(renamed_exported)
    for name in targets:
        certificate = derivation.capture[name]
        renamed_name = rename[name]
        assert renamed_name not in targets
        assert renamed_derivation.capture[renamed_name] == certificate
        assert certificate.law is Law.FRAME
        assert not certificate.position_null
        assert certificate.population.outcome is Outcome.CONDITIONAL
        assert certificate.population.stated == (DICTIONARY_GAP, NORMALISATION_FLOOR)

        serialized = exported["parameters"][name]["capture"]
        assert renamed_exported["parameters"][renamed_name]["capture"] == serialized
        assert serialized["law"] == Law.FRAME.value
        assert serialized["position_null"] is False
        assert serialized["population"]["outcome"] == Outcome.CONDITIONAL.value
        assert serialized["population"]["rests_on"] == [_stated(item) for item in (DICTIONARY_GAP, NORMALISATION_FLOOR)]

        round_tripped = loaded.rules[name].capture
        assert renamed_loaded.rules[renamed_name].capture == round_tripped
        assert round_tripped is not None
        assert round_tripped.law is Law.FRAME
        assert not round_tripped.position_null
        assert round_tripped.population.outcome is Outcome.CONDITIONAL
        assert round_tripped.population.stated == (DICTIONARY_GAP, NORMALISATION_FLOOR)

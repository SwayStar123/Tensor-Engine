"""Release-rule rendering (split from `tests/test_formalization_map.py`: its own unit)."""
from tools import formalization_map as fm


def test_release_rules_render_every_release_model():
    """`release_rules` traces, derives and renders every release model as the engine arm does (the replica's
    objective declared, which #441's batch rules read): one rule set per model, every stepped rule verified."""
    from tests.known_misses import RELEASE_MODELS
    found = fm.release_rules()
    assert set(found) == set(RELEASE_MODELS)
    for model, rules in found.items():
        stepped = [rule for rule in rules.values() if rule.lr is not None]
        assert stepped and all(rule.verification for rule in stepped), model

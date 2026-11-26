import math

from experiments.release.arms import predicted
from tests.release_coord import _CHECKS, _row, _run_coord

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_coord_fails_an_undetermined_prediction"})


def test_coord_fails_an_undetermined_prediction(tmp_path):
    def without_logit_change(cfg):
        traced, derivation = predicted(cfg)
        if cfg.arm == "mup":    # evaluated afresh for each call: the engine's cached derivation is untouched
            derivation.crossover_reach("width")     # read off the rows as derived, before one is removed
            del derivation.delta[traced.graph.loss_inputs[0].name]
        return traced, derivation

    code, result = _run_coord(
        tmp_path, "128,256", 1, gate=True, LOOKS={"llama": (3, 3)}, predicted=without_logit_change,
        engine_conformance=lambda cfg, **options: _CHECKS,
    )
    row = _row(result, "mup", "delta", "out.weight")
    assert row["undetermined"] == "the derivation's delta exponent is None" and row["predicted"] is None
    assert math.isfinite(row["measured"])    # only the comparison is impossible
    assert row["passed"] is False and result["kind"] == "check" and result["verdict"] == "FAIL" and code == 1
    assert ("mup delta out.weight: undetermined (the derivation's delta exponent is None)"
            in result["looks"][0]["reasons"])

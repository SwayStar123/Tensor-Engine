import math

from experiments.release import coord
from experiments.release.arms import predicted
from tensor_engine import ADAM, derive_for, validate
from tests.release_coord import _CHECKS, _row, _run_coord
from tests.test_crossovers import _floored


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


def test_coord_reads_the_forward_rows_of_a_refused_init_reading_undetermined():
    """`coord.criteria` on a derivation whose init reading is refused (`NoLimit`): each forward row is undetermined with
    the refusal and predicts nothing, a change row no crossover reaches is gated at its derived exponent (b5b3fd4:
    predicted at the normaliser's eps-free reading)."""
    d = derive_for(_floored(zero_normed=True), ADAM)
    keys = [("forward", "zn"), ("forward", "res"), ("delta", "embed")]
    widths = [128, 256, 512]
    rms = {w: {k: [w ** 0.5 * (1 + 0.01 * s) for s in range(3)] for k in keys} for w in widths}
    rows = {(row["quantity"], row["tensor"]): row for row in coord.criteria("engine", d, widths, rms, coord.STEPS)}
    for key in keys[:2]:
        assert rows[key]["predicted"] is None and rows[key]["undetermined"].startswith(
            "the derivation's forward exponent is undetermined (its init reading is refused: zn: its divisor's"), key
    assert rows["delta", "embed"]["undetermined"] is None
    derived = validate.engine_slope(coord.compared(d).delta["embed"], "width", widths)
    assert rows["delta", "embed"]["predicted"] == derived

import copy

from experiments.normalized_stream_depth import build_case
from experiments.normalized_stream_transport import measure_model, run_case


def test_transport_measurement_reports_path_and_positive_denominators():
    rows = run_case(4, 2, 0, 0.05, iterations=2)

    assert [(step, t) for step, t, *_ in rows] == [
        (0, 0.0),
        (1, 0.0), (1, 0.5), (1, 1.0),
        (2, 0.0), (2, 0.5), (2, 1.0),
    ]
    for _, _, transport, branch_rms, pre_rms in rows:
        assert transport > 0
        assert branch_rms > 0
        assert pre_rms > 0


def test_transport_measurement_detects_a_large_step_multiplier():
    model, x, _, _ = build_case(4, 1, 0, "alpha_half", 0.05)
    baseline = measure_model(model, x, iterations=4)[0]
    changed = copy.deepcopy(model)
    changed.params["step__0"].data.fill_(8.0)

    assert measure_model(changed, x, iterations=4)[0] > 2 * baseline

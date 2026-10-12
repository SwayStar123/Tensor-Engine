import pytest

from experiments.sgd_adapter_onset import crossing, growth_by_width, onset_by_width


def test_crossing_is_first_step_and_reports_no_crossing():
    assert crossing([0.1, 0.3, 0.2], 0.25) == 2
    assert crossing([0.1, 0.2], 0.25) is None


def test_growth_is_reported_per_width_with_seed_uncertainty():
    traces = {
        0: {8: [0, 1, 2, 4, 8, 16], 16: [0, 1, 3, 9, 27, 81]},
        1: {8: [0, 1, 4, 16, 64, 256], 16: [0, 1, 5, 25, 125, 625]},
    }
    growth = growth_by_width(traces, [8, 16], [0, 1])
    assert growth[8] == {"median": 3.0, "seed_range": [2.0, 4.0], "by_seed": [2.0, 4.0]}
    assert growth[16] == {"median": 4.0, "seed_range": [3.0, 5.0], "by_seed": [3.0, 5.0]}

    traces[1][16][3] = 0
    with pytest.raises(ValueError, match="width 16 seed 1 step 4 has nonpositive denominator"):
        growth_by_width(traces, [16], [1])


def test_onset_is_reported_per_width_with_seed_spread():
    onsets = [[7, 9], [6, 10], [6, 9]]
    assert onset_by_width(onsets, [64, 128]) == {
        64: {"median": 6.0, "seed_range": [6, 7], "by_seed": [7, 6, 6]},
        128: {"median": 9.0, "seed_range": [9, 10], "by_seed": [9, 10, 9]},
    }


@pytest.mark.parametrize("onsets,widths", [([], [64, 128]), ([[]], []), ([[7]], [64, 128])])
def test_onset_summary_rejects_missing_seeds_or_widths(onsets, widths):
    with pytest.raises(ValueError):
        onset_by_width(onsets, widths)


@pytest.mark.parametrize("trace", [[1, 2, 4, 8, 16], [1, 2, 4, 8, 16, float("nan")]])
def test_growth_summary_rejects_short_or_non_finite_traces(trace):
    with pytest.raises(ValueError):
        growth_by_width({0: {64: trace}}, [64], [0])

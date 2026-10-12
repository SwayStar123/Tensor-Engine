import itertools
import math

import pytest

from experiments.sgd_adapter_onset import crossing, growth_by_width, permutation_p, slope_statistic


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


def test_width_permutation_null_and_detector_controls():
    widths = [64, 128, 256, 512, 1024]
    delayed = [[6, 7, 9, 10, 12], [6, 8, 9, 10, 11], [7, 8, 9, 11, 12]]
    flat = [[8] * 5 for _ in range(3)]
    reversed_delay = [list(reversed(row)) for row in delayed]
    assert slope_statistic(widths, delayed) > 1
    assert permutation_p(widths, delayed) < 0.01
    assert slope_statistic(widths, flat) == pytest.approx(0)
    assert permutation_p(widths, flat) == 1
    assert slope_statistic(widths, reversed_delay) < 0


def test_permutation_null_permutes_each_seed_independently():
    widths = [64, 128, 256]
    onsets = [[1, 2, 3], [1, 3, 2], [3, 1, 2]]
    permutations = list(itertools.permutations(range(3)))
    observed = slope_statistic(widths, onsets)
    exhaustive = [slope_statistic(widths, [[row[i] for i in order] for row, order in zip(onsets, orders)])
                  for orders in itertools.product(permutations, repeat=3)]
    expected = sum(value >= observed - 1e-12 for value in exhaustive) / len(exhaustive)
    assert permutation_p(widths, onsets) == pytest.approx(expected)


def test_permutation_null_accepts_other_seed_counts():
    widths = [64, 128, 256]
    assert permutation_p(widths, [[1, 2, 3]]) == pytest.approx(1 / 6)
    assert permutation_p(widths, [[1, 2, 3], [1, 3, 2]]) == pytest.approx(5 / 36)


def test_permutation_null_rejects_unsupported_work_before_enumeration():
    widths = [2 ** index for index in range(6)]
    seeds = [[index for index in range(6)] for _ in range(3)]
    with pytest.raises(ValueError, match=f"{math.factorial(6) ** 3:,} assignments"):
        permutation_p(widths, seeds)


def test_permutation_null_validates_shape_and_widths():
    with pytest.raises(ValueError, match="positive widths"):
        permutation_p([0, 2], [[1, 2]])
    with pytest.raises(ValueError, match="nonzero log variance"):
        permutation_p([2, 2], [[1, 2]])
    with pytest.raises(ValueError, match="one onset per width"):
        permutation_p([1, 2], [[1]])

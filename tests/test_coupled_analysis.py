import math

import numpy as np
import pytest

from experiments import coupled_optimum, coupled_widths, verdicts
from experiments.release import coord

WIDTHS = [128, 160, 192, 224, 256]
RATIOS = [w / WIDTHS[0] for w in WIDTHS]
LAW = 1 + 2 / np.square(RATIOS)    # RMS^2 = a + b r^-2: e 0, power 2, one drop of 1
SD = 0.03
RHO = {"independent": 0.0, "registered": 0.5, "coupled": 0.9}
SEEDS = 400
REPS = 30


def equicorrelated(rho, size):
    return SD**2 * ((1 - rho) * np.eye(size) + rho)


def sampling_bound(seeds, ratio=1.0):
    """Four se of a ratio of two variance estimates (each se sqrt(2 / (n - 1)) of the estimate), relative."""
    return ratio * 4 * math.sqrt(4 / (seeds - 1))


def _rows(noise):
    rms = (LAW * (1 + noise)) ** 0.5    # seeds x widths
    fit = coord.low_side(0.0, 2.0, [1.0], RATIOS, rms)
    row = {"arm": "engine", "quantity": "forward", "tensor": "x", "undetermined": None, "low_side": [fit],
           "rms": {str(w): rms[:, i].tolist() for i, w in enumerate(WIDTHS)}}
    return [row, {**row, "tensor": "skipped", "undetermined": "no single exponent", "low_side": []}]


def widths_record(seed=0):
    rng = np.random.default_rng(seed)
    designs = {design: {"criteria": _rows(rng.multivariate_normal(np.zeros(5), equicorrelated(rho, 5), size=SEEDS))}
               for design, rho in RHO.items()}
    return {"widths": WIDTHS, "designs": designs}


@pytest.fixture(scope="module")
def widths_result():
    return coupled_widths.analyse(widths_record(), reps=REPS)


def test_widths_reductions_match_equicorrelation(widths_result):
    """Equicorrelation leaves every contrast (Σc = 0) and the lack-of-fit trace at (1 − ρ) of the independent design's,
    so the factor against the coupled design is (1 − ρ_other) / (1 − ρ_coupled)."""
    (row,) = widths_result["rows"].values()
    for other in ("independent", "registered"):
        factor = (1 - RHO[other]) / (1 - RHO["coupled"])
        bound = sampling_bound(SEEDS, factor)
        key = f"{other}/coupled"
        assert row["slope_reduction"][key] == pytest.approx(factor, abs=bound)
        assert row["difference_reduction"][key] == pytest.approx([factor] * 4, abs=2 * bound)
        assert row["fits"][0]["trace_reduction"][key] == pytest.approx(factor, abs=2 * bound)


def test_widths_correlation_and_counts(widths_result):
    (row,) = widths_result["rows"].values()
    for design, rho in RHO.items():
        assert row["designs"][design]["mean_correlation"] == pytest.approx(rho, abs=0.1)
    (fit,) = row["fits"]
    assert widths_result["levels"] == {design: coord.test_level(1) for design in RHO}
    assert all(isinstance(fit["designs"][d]["t_count"]["n"], int) for d in RHO)
    assert set(fit["calibration"]) == {"naive", "hotelling"}


def test_widths_table_renders(widths_result):
    text = coupled_widths.render(widths_result)
    assert "| engine | forward | x |" in text
    assert "skipped" not in text.split("\n\n")[1]
    assert "conformance tests not counted" in text


def optimum_record(edge_seeds=3, seeds=96, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    designs = {}
    for design, rho in RHO.items():
        v = -4 + rng.multivariate_normal(np.zeros(3), equicorrelated(rho, 3), size=seeds)
        cells = [[{"vertex": float(v[s, i]), "offset": 0.0, "edge": False} for s in range(seeds)] for i in range(3)]
        for s in range(edge_seeds):
            cells[s % 3][s] = {"vertex": None, "offset": None, "edge": True}
        designs[design] = {"vertices": cells}
    return {"widths": [32, 64, 128], "seeds": seeds, "designs": designs}


@pytest.fixture(scope="module")
def optimum_result():
    return coupled_optimum.analyse(optimum_record(), reps=REPS)


def test_optimum_excludes_and_counts_edge_seeds(optimum_result):
    for design in RHO:
        assert optimum_result[design]["excluded"] == 3
        assert optimum_result[design]["seeds"] == 93
    assert "| 3 |" in coupled_optimum.render(optimum_result)


def test_optimum_reduction_matches_equicorrelation(optimum_result):
    """With equal weights the slope contrast has Σc = 0, so its variance is (1 − ρ) of the independent design's."""
    for other in ("independent", "registered"):
        factor = (1 - RHO[other]) / (1 - RHO["coupled"])
        assert optimum_result["reduction"][f"{other}/coupled"] == pytest.approx(factor, abs=sampling_bound(93, factor))
    assert optimum_result["coupled"]["slope_variance"] == pytest.approx(
        SD**2 * (1 - RHO["coupled"]) * 0.5, rel=sampling_bound(93) / 2)


def test_optimum_tolerance_and_table(optimum_result):
    assert coupled_optimum.TAU == verdicts.drift_tolerance(2) == 0.125
    assert set(optimum_result["calibration"]) == {0.125, -0.125}
    assert optimum_result["coupled"]["count"]["n"] >= 2
    text = coupled_optimum.render(optimum_result)
    assert "tau = 0.125" in text and "| coupled |" in text and "per_seed" in text


def test_optimum_too_few_interior_seeds_is_reported():
    result = coupled_optimum.analyse(optimum_record(edge_seeds=94), reps=REPS)
    assert result["independent"]["seeds"] == 2 and "reason" in result["independent"]
    assert result["reduction"] == {} and result["calibration"] is None

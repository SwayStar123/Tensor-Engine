"""Executable checks for the post-filter momentum certificates."""
import math

import pytest

from tensor_engine.calculus import Orthogonal


def _closed_moments(mu: float) -> tuple[float, float, float]:
    return tuple(
        (1 - mu**2) ** p + (1 - mu) ** p * mu ** (2 * p) / (1 - mu**p)
        for p in (2, 3, 4)
    )


@pytest.mark.parametrize("mu", [0.0, 0.5, 0.9, 0.99])
def test_muon_nesterov_filter_power_sums_match_executed_filter(mu):
    """Closed S2/S3/S4 use the taps returned by the executed transform."""
    a, c, r = Orthogonal(momentum=mu).momentum_filter(None)
    taps = [(1 - mu) * a]
    taps.extend((1 - mu) * c * r**j for j in range(1, 4000))
    brute = [math.fsum(w**p for w in taps) for p in (2, 3, 4)]
    closed = _closed_moments(mu)
    assert taps[0] == pytest.approx(1 - mu**2)
    assert taps[1:5] == pytest.approx([(1 - mu) * mu ** (j + 1) for j in range(1, 5)])
    assert brute == pytest.approx(closed, rel=2e-12, abs=1e-15)
    tau = closed[1] / closed[0] ** 1.5
    n_cov_per_batch = closed[0] ** 2 / closed[2]
    assert tau == pytest.approx(math.fsum(w**3 for w in taps) / math.fsum(w**2 for w in taps) ** 1.5)
    assert n_cov_per_batch == pytest.approx(math.fsum(w**2 for w in taps) ** 2 / math.fsum(w**4 for w in taps))

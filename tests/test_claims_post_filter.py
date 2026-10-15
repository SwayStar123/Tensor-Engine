"""Executable checks for the post-filter momentum certificates."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import newton_schulz, walk
from tensor_engine.calculus import Orthogonal


def _closed_moments(mu: float) -> tuple[float, float, float]:
    return tuple(
        (1 - mu**2) ** p + (1 - mu) ** p * mu ** (2 * p) / (1 - mu**p)
        for p in (2, 3, 4)
    )


@pytest.mark.parametrize("mu", [0.0, 0.5, 0.9, 0.99, 0.999])
def test_muon_nesterov_filter_power_sums_match_executed_filter(mu, monkeypatch):
    """Closed moments and walk correlations use the transform's complete taps."""
    transform = Orthogonal(momentum=mu)
    filt = walk.momentum_filter(transform, None)
    a, c, r = filt
    captured = []

    def capture(value, *, eps):
        captured.append(value.detach().clone())
        return value

    monkeypatch.setattr(newton_schulz, "orthogonalise", capture)
    state = {}
    for step in range(6):
        gradient = torch.tensor([[1.0 if step == 0 else 0.0]], dtype=torch.double)
        transform.execute(gradient, state, step + 1, (mu, 0.0), 1e-8)
    executed_taps = [value.item() for value in captured]
    assert executed_taps == pytest.approx([a] + [c * r**j for j in range(1, 6)])

    count = 6 if mu == 0 else max(6, math.ceil(math.log(1e-14) / math.log(mu)))
    taps = [(1 - mu) * a]
    taps.extend((1 - mu) * c * r**j for j in range(1, count))
    brute = [math.fsum(w**p for w in taps) for p in (2, 3, 4)]
    closed = _closed_moments(mu)
    assert taps[0] == pytest.approx(1 - mu**2)
    assert taps[1:5] == pytest.approx([(1 - mu) * mu ** (j + 1) for j in range(1, 5)])
    assert brute == pytest.approx(closed, rel=2e-12, abs=1e-15)
    tau = closed[1] / closed[0] ** 1.5
    n_cov_per_batch = closed[0] ** 2 / closed[2]
    assert tau == pytest.approx(math.fsum(w**3 for w in taps) / math.fsum(w**2 for w in taps) ** 1.5)
    assert n_cov_per_batch == pytest.approx(math.fsum(w**2 for w in taps) ** 2 / math.fsum(w**4 for w in taps))

    kappa, ratio = walk.lag_correlation(*filt)
    for lag in (1, 2, 5):
        direct = math.fsum(taps[j] * taps[j + lag] for j in range(len(taps) - lag)) / brute[0]
        assert direct == pytest.approx(kappa * ratio**lag, rel=2e-11, abs=1e-15)

    start, stop = 20_000, 20_006
    indices = np.arange(stop - start)
    distances = np.abs(np.subtract.outer(indices, indices))
    stationary = np.where(distances == 0, 1.0, kappa * ratio**distances)
    np.testing.assert_allclose(walk.filter_gram(filt, start, stop), stationary, rtol=2e-12, atol=1e-15)

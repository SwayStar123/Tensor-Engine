"""The executed tests' sample-Gram kernel read (`finite_width_measure.sample_corrected`)."""
import math

import numpy as np
import pytest

from tensor_engine.effective_positions import from_kernels
from tests.finite_width_measure import sample_corrected


def test_sample_gram_correction():
    """n = 4 Gaussian coordinates: (plug - 1/n)/(1 - 1/n), averaged over all 4000 seeded Grams (those below the 1/n
    floor included, which `sample_corrected` refuses), matches the population value within 4 standard errors (the
    ratio's unremoved sample-trace bias is below one here); `sample_corrected` returns it, error None, on the others;
    the ratio-of-expectations correction (plug - 1/n)/(1 + 1/n) misses by over 20."""
    rng = np.random.default_rng(1)
    t, n, draws = 64, 4, 4000
    sigma = np.kron(np.eye(8), 0.7 * np.eye(8) + 0.3)
    d = rng.normal(size=(t, 16))
    population = from_kernels(sigma, d).inverse
    chol = np.linalg.cholesky(sigma)
    corrected, plug, refused = [], [], 0
    for _ in range(draws):
        x = chol @ rng.normal(size=(t, n))
        gram = x @ x.T / n
        plug.append(from_kernels(gram, d).inverse)
        corrected.append((plug[-1] - 1 / n) / (1 - 1 / n))
        if corrected[-1] > 0:
            r = sample_corrected(gram, d, n)
            assert r.inverse == pytest.approx(corrected[-1], rel=1e-12) and r.error is None
        else:
            with pytest.raises(ValueError, match="floor"):
                sample_corrected(gram, d, n)
            refused += 1
    assert 0 < refused < draws / 2
    corrected = np.array(corrected)
    se = corrected.std() / math.sqrt(draws)
    assert abs(corrected.mean() - population) < 4 * se
    assert abs((np.mean(plug) - 1 / n) / (1 + 1 / n) - population) > 20 * se

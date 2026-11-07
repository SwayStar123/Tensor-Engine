"""Area Readouts: the claims in tensor_engine/claims/readouts.py.

`aligned_readout_exponent`: the d^(1/2 - a) growth of an aligned update's readout change on seeded Gaussian inputs (the
claim's Gaussian witness), for a below, at and above 1/2, and the order-one change lost without alignment.
"""
from __future__ import annotations

import numpy as np
import pytest


# ----- the aligned readout --------------------------------------------------------------------------------------

def _readout_change(d, a, v, x):
    return d ** -0.5 * np.sum((d ** -a * v) * x)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("a", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_aligned_change_grows_like_d_to_the_half_minus_a(seed, a):
    ds = [256, 4096, 65536]
    changes = []
    for d in ds:
        x = np.random.default_rng(1000 * seed + d).standard_normal(d)
        changes.append(abs(_readout_change(d, a, x, x)))
    slope = np.polyfit(np.log(ds), np.log(changes), 1)[0]
    # Q_d = mean(x²) has standard deviation sqrt(2 / d); propagating the smallest-width fluctuation
    # through the log-slope gives this six-standard-deviation bound.
    slope_sd = np.sqrt(2 / ds[0]) / np.log(ds[-1] / ds[0])
    assert slope == pytest.approx(0.5 - a, abs=6 * slope_sd)
    if a < 0.5:
        assert changes[0] < changes[1] < changes[2]
    elif a > 0.5:
        assert changes[0] > changes[1] > changes[2]
    else:
        # at a = 1/2 the change is Q_d itself: within six standard deviations sqrt(2 / d) of 1 at the smallest width
        assert max(abs(c - 1) for c in changes) <= 6 * np.sqrt(2 / ds[0])


def test_unaligned_update_is_not_order_one_at_the_aligned_exponent():
    # the alignment is a hypothesis: for v independent of x, Q_d = O(d^-1/2), so a = 1/2 gives change d^-1/2
    ds = [256, 4096, 65536]
    changes = []
    for d in ds:
        rng = np.random.default_rng(2000 + d)
        changes.append(np.sqrt(np.mean([_readout_change(d, 0.5, rng.standard_normal(d), rng.standard_normal(d)) ** 2
                                        for _ in range(64)])))
    slope = np.polyfit(np.log(ds), np.log(changes), 1)[0]
    # 64 draws: an RMS estimate has relative error 1 / sqrt(2 * 64) = 9%, so the slope error is ~0.02; tolerance 0.1
    assert slope == pytest.approx(-0.5, abs=0.1)

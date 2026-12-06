"""Area Readouts: the claims in tensor_engine/claims/readouts.py.

`aligned_readout_exponent`: the d^(1/2 - a) growth of an aligned update's readout change on seeded Gaussian inputs (the
claim's Gaussian witness), for a below, at and above 1/2, and the order-one change lost without alignment.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests import bands

pytestmark = pytest.mark.on_change("tensor_engine/claims/readouts.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")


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
    # slope - (1/2 - a) = (log Q_hi - log Q_lo) / log(d_hi / d_lo), independent Q_d = mean(x²) with sd(log Q_d) = sqrt(2 / d)
    z = bands.z(4)
    slope_sd = np.sqrt(2 / ds[0] + 2 / ds[-1]) / np.log(ds[-1] / ds[0])
    assert slope == pytest.approx(0.5 - a, abs=z * slope_sd)
    if a < 0.5:
        assert changes[0] < changes[1] < changes[2]
    elif a > 0.5:
        assert changes[0] > changes[1] > changes[2]
    else:
        # at a = 1/2 the change is Q_d itself, sd sqrt(2 / d) at each width
        assert all(abs(c - 1) <= z * np.sqrt(2 / d) for c, d in zip(changes, ds))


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

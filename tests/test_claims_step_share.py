"""Area StepShare: the claims in tensor_engine/claims/step_share.py, on the shipped code paths they bear on.

`entry_attainment_criterion`: the reconciled P40 counterexample (u = (1, -1), V = (|Z|, (-Z)_+), x = V_2) has a nonzero
gradient and tr(A B) > 0 on a training input, yet the shipped Adam step's response on that input is exactly zero, as
tr(A B_x) = 0 says; x = V_1 has tr(A B_x) > 0 and a positive response. `damped_entry_share` reads the executed first
step g / (|g| + eps). `rank_window`'s endpoint: a flat spectrum at t = delta lies in the shipped band.
"""
from __future__ import annotations

import pytest
import torch

from tensor_engine.calculus import transform_named
from tensor_engine.claims import NEWTON_SCHULZ_BAND
from tensor_engine.newton_schulz import spectrum_status
from tensor_engine.probes import optimizer_response_fraction


def _counterexample(rows: int, columns: int, seed: int):
    """Signals u_i = xi_i (1, -1), values V_j = (|Z_j|, (-Z_j)_+), uses along dim 0 (`optimizer_response_fraction`).
    Dyadic draws keep every product and sum exact, so the cancellation is exact in any summation order."""
    gen = torch.Generator().manual_seed(seed)
    xi = torch.randint(1, 5, (rows,), generator=gen).double() * (2 * torch.randint(0, 2, (rows,), generator=gen) - 1)
    z = torch.round(8 * torch.randn(columns, generator=gen, dtype=torch.float64)) / 8
    signals = torch.stack((xi, -xi))
    values = torch.stack((z.abs(), (-z).clamp(min=0)))
    return signals, values


def _gram_traces(signals, values, tested):
    """tr(A B) and tr(A B_x) for A = sum_i u_i u_i^T, B = sum_j v_j v_j^T, B_x = sum_j x_j^2 v_j v_j^T."""
    a = signals @ signals.T
    return torch.trace(a @ (values @ values.T)), torch.trace(a @ ((values * tested ** 2) @ values.T))


@pytest.mark.parametrize("seed", range(3))
def test_nonzero_gradient_on_a_training_input_does_not_attain_the_entry_share(seed):
    signals, values = _counterexample(16, 64, seed)
    gradient = signals.T @ values
    adam = transform_named("adam")
    for coordinate, attained in ((1, False), (0, True)):
        tested = values[coordinate]
        trace_ab, trace_abx = _gram_traces(signals, values, tested)
        assert gradient.abs().max() > 0 and trace_ab > 0 and tested.abs().max() > 0
        assert (trace_abx > 0) == attained
        if not attained:
            assert trace_abx == 0
        state = (values, signals, tested.expand_as(gradient))
        response = optimizer_response_fraction([state], adam, eps=1e-12)
        assert (response > 0.1) == attained and (attained or response == 0), (coordinate, float(response))


def test_damped_entry_share_reads_the_executed_first_step():
    gen = torch.Generator().manual_seed(0)
    g = torch.randn(8, 32, generator=gen, dtype=torch.float64)
    eps = 0.3 * g.square().mean().sqrt()
    step = transform_named("adam").execute(g, {}, 1, (0.9, 0.999), float(eps))
    torch.testing.assert_close(step, g / (g.abs() + eps))
    c, d = 0.5, 0.3
    share = (g.abs() >= c * g.square().mean().sqrt()).double().mean()
    assert step.square().mean() >= share * (c / (c + d)) ** 2


def test_rank_window_endpoint_is_in_the_band():
    delta = float(NEWTON_SCHULZ_BAND.value("delta"))
    rank = round(delta ** -2)
    status = spectrum_status(torch.full((rank,), delta, dtype=torch.float64).numpy())
    assert status.polar_like            # every direction maps into [lo, hi]

"""Area StepShare: the claims in tensor_engine/claims/step_share.py, on the shipped code paths they bear on.

`entry_attainment_criterion`: the reconciled P40 counterexample (u = (1, -1), V = (|Z|, (-Z)_+), x = V_2) has a nonzero
gradient and tr(A B) > 0 on a training input, yet the shipped Adam step's response on that input is exactly zero, as
tr(A B_x) = 0 says; x = V_1 has tr(A B_x) > 0 and a positive response. `damped_entry_share` reads the executed first
step under input-energy weights. `rank_window`'s endpoint: the executed damping of a flat spectrum at t = delta lands
in the band.
"""
from __future__ import annotations

import pytest
import torch

from tensor_engine.calculus import transform_named
from tensor_engine.claims import NEWTON_SCHULZ_BAND
from tensor_engine.newton_schulz import newton_schulz_polynomial, orthogonalise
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
    traces = []
    for coordinate in (1, 0):       # x = V_2 (the counterexample), x = V_1
        tested = values[coordinate]
        trace_ab, trace_abx = _gram_traces(signals, values, tested)
        assert gradient.abs().max() > 0 and trace_ab > 0 and tested.abs().max() > 0
        state = (values, signals, tested.expand_as(gradient))
        response = optimizer_response_fraction([state], adam, eps=1e-12)
        assert (response > 0) == (trace_abx > 0) and (response == 0) == (trace_abx == 0), (coordinate, float(response))
        traces.append(float(trace_abx))
    assert traces[0] == 0 < traces[1]


@pytest.mark.parametrize("seed", range(3))
def test_damped_entry_share_bounds_the_executed_first_step(seed):
    """Input-energy weights w_ij = x_j^2 / (rows sum x^2), not uniform; eps = d rms(G) at the bound's edge."""
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(8, 32, generator=gen, dtype=torch.float64)
    x = torch.randn(32, generator=gen, dtype=torch.float64)
    weights = (x.square() / (8 * x.square().sum())).expand_as(g)
    c, d = 0.5, 0.3
    rms = g.square().mean().sqrt()
    step = transform_named("adam").execute(g, {}, 1, (0.9, 0.999), float(d * rms))
    share = weights[g.abs() >= c * rms].sum()
    assert 0 < share < 1
    assert (weights * step.square()).sum() >= share * (c / (c + d)) ** 2


@pytest.mark.parametrize("rank", [1, 4, 25])
def test_rank_window_endpoint_runs_the_executed_damping_into_the_band(rank):
    """A flat rank-r gradient with eps chosen so r delta^2 = v0^2 exactly (t = delta on every direction): the
    executed damped Newton-Schulz puts every direction in the band [lo, hi]."""
    delta, lo, hi = (float(NEWTON_SCHULZ_BAND.value(k)) for k in ("delta", "lo", "hi"))
    g = torch.eye(rank, dtype=torch.float64)
    eps = 1 / delta - rank ** 0.5
    v0 = rank ** 0.5 / (rank ** 0.5 + eps)
    assert rank * delta ** 2 == pytest.approx(v0 ** 2, rel=1e-12)
    values = torch.linalg.svdvals(orthogonalise(g, eps=eps))
    assert torch.all((values >= lo) & (values <= hi))
    torch.testing.assert_close(values, torch.full((rank,), float(newton_schulz_polynomial(delta)), dtype=torch.float64))

"""Area ProgramsAS (tensor_engine/claims/programs_as.py): the rate behind the almost-sure Tensor Program claims.
`netsor_general_master_as`: the fourth central moment of a test average of the transposed-and-reused NETSOR⊤ program
decays like n^-2 (the fourth-moment LLN, not the Chebyshev n^-1), limit from the Z recursion. `netsor_mlp_tanh_logistic_as`:
the executed tanh/logistic network's output after one μP SGD step approaches the limit at the n^-1/2 scale along one
sequence of widths drawn independently per width (Yang's product coupling).
"""
import math

import numpy as np
import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.claims import NETSOR_GENERAL_MASTER_AS, NETSOR_MLP_TANH_LOGISTIC_AS

from .test_claims_programs import (D, ETA, RHO_M, S_M, _limit_g, _limit_m, _prog_mlp, _run_g, _run_m, _stats_g)


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    """Width <= 1024 mat-vecs and matrix draws are slower multithreaded; the global setting is restored."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_claims_state_the_rate():
    for claim in (NETSOR_GENERAL_MASTER_AS, NETSOR_MLP_TANH_LOGISTIC_AS):
        assert claim.terms == () and claim.lean_scaling is None and claim.constants == ()
        assert "≤ C / (n : ENNReal) ^ 2" in claim.lean_identity and "Filter.Tendsto" in claim.lean_identity


# ----- the rate of netsor_general_master_as: E (avg_n - E psi(Z))^4 = Theta(n^-2) --------------------------------------

WIDTHS, SEEDS, BOOT = (32, 64, 128, 256, 512), 300, 4000
LEVEL = 0.0005                       # two-sided 99.9% bootstrap interval: family-wise error < 1% over 14 intervals


@pytest.fixture(scope="module")
def deviations():
    """avg_n - E psi(Z) for the seven test averages of the training-step program (W1 forward, transposed, forward
    again; W0 forward, transposed, forward on its own transposed output: `_prog_g`), at SEEDS independent draws per
    width. E psi(Z) is the limit row map's `_limit_g` (Monte Carlo over ξ, 1e6 samples), never the large-n run."""
    targets = np.array(_stats_g(_limit_g()[2], np))
    out = []
    for width in WIDTHS:
        gen = torch.Generator().manual_seed(1000 + width)
        out.append(np.array([_stats_g(_run_g(width, gen), torch) for _ in range(SEEDS)]) - targets)
    return np.array(out)                                                    # widths x seeds x statistics


def _slope_ci(dev, p):
    """Log-log slope in n of E|dev|^p, with a bootstrap interval (seeds resampled independently per width)."""
    x = np.log(WIDTHS)
    w = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    moments = lambda d: np.mean(np.abs(d) ** p, axis=-1)                    # (..., widths)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, SEEDS, (BOOT, len(WIDTHS), SEEDS))
    boot = np.log(moments(np.take_along_axis(dev[None], idx, axis=-1))) @ w
    return float(np.log(moments(dev)) @ w), np.quantile(boot, [LEVEL, 1 - LEVEL])


def test_fourth_moment_decays_like_n_minus_two(deviations):
    """The rate behind the C/n² bad-event bound: the fourth moment's slope is consistent with -2 and excludes -1 (the
    Chebyshev-only rate); the second moment is the null control (slope -1, excludes -2), so the fit tells the two
    rates apart at this seed count."""
    for j in range(deviations.shape[-1]):
        dev = deviations[:, :, j]
        s4, (lo4, hi4) = _slope_ci(dev, 4)
        s2, (lo2, hi2) = _slope_ci(dev, 2)
        print(f"statistic {j}: slope of E dev^4 {s4:.3f} CI [{lo4:.3f}, {hi4:.3f}]; of E dev^2 {s2:.3f} "
              f"CI [{lo2:.3f}, {hi2:.3f}]")
        assert lo4 <= -2 <= hi4 and hi4 < -1, (j, s4, lo4, hi4)
        assert lo2 <= -1 <= hi2 and lo2 > -2, (j, s2, lo2, hi2)


# ----- netsor_mlp_tanh_logistic_as: the executed output along a sequence of widths --------------------------------------

def _draw(n, gen):
    """Initial weights (U, W, v) of the executed network, iid N(0, 1): the law of the program's arrays (U = [g0, g1],
    W, v = g2), as in `netsor_mlp_sgd_step_executed`."""
    return (torch.randn(n, 2, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
            torch.randn(n, generator=gen, dtype=D))


def _executed_output(U, W, v):
    """f(x̄) after one μP SGD step (lr η n on U, W, v; loss log(1 + e^-f)) of f(x) = <v, tanh(W tanh(U x)/√n)>_n on
    x0 = (1, 0), by torch autograd on the executed op; x̄ = (ρ, s)."""
    n = len(v)
    U, W, v = (a.clone().requires_grad_(True) for a in (U, W, v))

    def f(U_, W_, v_, x):
        h2 = torch_ops.linear(torch.tanh(U_ @ x), W_, 1, 1, factor=1 / math.sqrt(n))
        return (v_ * torch.tanh(h2)).sum() / n
    x0, xbar = torch.tensor([1.0, 0.0], dtype=D), torch.tensor([RHO_M, S_M], dtype=D)
    gU, gW, gv = torch.autograd.grad(torch.nn.functional.softplus(-f(U, W, v, x0)), (U, W, v))
    with torch.no_grad():
        return float(f(U - ETA * n * gU, W - ETA * n * gW, v - ETA * n * gv, xbar))


def _limit_output(seeds=4):
    """The limit m*_7 of `netsor_mlp_tanh_logistic_as` (`_limit_m` on the program of the step), averaged over Monte
    Carlo seeds; returns (value, standard error)."""
    vals = [_limit_m(_prog_mlp(), seed=s)[3][7] for s in range(seeds)]
    return float(np.mean(vals)), float(np.std(vals, ddof=1) / math.sqrt(seeds))


def test_executed_output_converges_along_a_coupled_sequence_of_widths():
    """One RNG stream, independent weights per width (the product coupling), widths 64..1024 (33 of them). The
    executed output's deviation from the limit has the n^-1/2 size a pilot at width 256 predicts: (1) the scaled
    deviations √n (out_n - f*) / σ have mean square 1 within a calibrated interval; (2) for every n0 the scaled
    tail supremum √n0 max_(n >= n0) |out_n - f*| / σ lies inside the band that n^-1/2 fluctuations give (pilot
    z-scores, resampled; Bonferroni 1%), i.e. the tail supremum shrinks at the rate predicted, not just somehow. A
    limit off by 6σ/√n_max (a null that must fire) leaves the band. The limit's Monte Carlo error is far below
    σ/√n_max."""
    fstar, se = _limit_output()
    widths = [round(64 * 2 ** (k / 8)) for k in range(33)]
    gen = torch.Generator().manual_seed(0)
    # the executed op at the first-step input equals the program's moment m7 for the same weights
    _, m, w = _run_m(_prog_mlp(), 200, torch.Generator().manual_seed(5), keep=True)
    g, *_ = _run_m(_prog_mlp(), 200, torch.Generator().manual_seed(5))
    assert abs(_executed_output(torch.stack([g[0], g[1]], dim=1), w[3], g[2]) - m[7]) < 1e-10

    pilot_n = 256
    pilot = np.array([_executed_output(*_draw(pilot_n, gen)) for _ in range(300)])
    z_pilot = (pilot - pilot.mean()) / pilot.std(ddof=1)
    sigma = pilot.std(ddof=1) * math.sqrt(pilot_n)
    kurt = float(np.mean(z_pilot ** 4))
    n_max = widths[-1]
    assert se < 0.02 * sigma / math.sqrt(n_max), (se, sigma)

    outs = np.array([_executed_output(*_draw(n, gen)) for n in widths])      # one sequence, independent per width
    dev = outs - fstar
    z = np.sqrt(widths) * dev / sigma
    print(f"f* {fstar:.5f} (MC se {se:.1e}), sigma {sigma:.3f}, kurtosis {kurt:.2f}, mean z^2 {np.mean(z ** 2):.3f}")
    se_z2 = math.sqrt((kurt - 1) / len(z))
    assert abs(np.mean(z ** 2) - 1) < 3.3 * se_z2, (np.mean(z ** 2), se_z2)                       # (1)

    def scaled_tail_sup(d):
        """√n0 max_(n >= n0) |d_n| / σ for every n0 of the sequence."""
        return np.sqrt(widths) * np.maximum.accumulate(np.abs(d)[::-1])[::-1] / sigma

    # null: the same sequence with deviations σ z_n / √n, z_n resampled from the pilot (n^-1/2 fluctuations)
    rng = np.random.default_rng(1)
    null = np.abs(rng.choice(z_pilot, (100_000, len(widths))) / np.sqrt(widths))
    null = np.sqrt(widths) * np.maximum.accumulate(null[:, ::-1], axis=1)[:, ::-1]
    alpha = 0.01 / len(widths)
    lo, hi = np.quantile(null, [alpha / 2, 1 - alpha / 2], axis=0)

    def consistent(d):
        s = scaled_tail_sup(d)
        return bool(np.all((lo <= s) & (s <= hi)))
    ts = scaled_tail_sup(dev)
    print(f"scaled tail suprema {np.round(ts[::8], 2)} vs null bands {np.round(lo[::8], 2)} .. {np.round(hi[::8], 2)}")
    assert consistent(dev)                                                                        # (2)
    assert not consistent(dev + 6 * sigma / math.sqrt(n_max))                                      # null control
    assert np.abs(dev).max() > np.abs(dev[-1])                              # the tail supremum shrinks with n0

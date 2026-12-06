"""Area ProgramsAS (tensor_engine/claims/programs_as.py): the rate behind the almost-sure Tensor Program claims.
`netsor_general_master_as`: the fourth central moment of a test average of the transposed-and-reused NETSOR⊤ program
decays like n^-2, which gives P(bad event) = O(n^-2) by Markov (the second moment, n^-1, gives only Chebyshev's
O(n^-1)); limit from the Z recursion. `netsor_moment_master_stable_as` / `netsor_mlp_sgd_step_free_as`: the same
rate with NO rank hypothesis, checked on the degenerate one-step MLP (squared loss, target 0). `netsor_mlp_tanh_logistic_as`:
the executed tanh/logistic network's output after one μP SGD step approaches the limit at the n^-1/2 scale along one
sequence of widths drawn independently per width (Yang's product coupling).
"""
import math

import numpy as np
import pytest
import torch

from tensor_engine import torch_ops
from tests import bands

from .test_claims_programs import (D, XBAR, _limit_deg, _limit_g, _limit_m, _mlp_forward, _mlp_sgd_step, _prog_mlp,
                                   _run_g, _run_m, _stats_g, _stats_mlp)

pytestmark = pytest.mark.on_change("tensor_engine/claims/programs_as.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    """Width <= 1024 mat-vecs and matrix draws are slower multithreaded; the global setting is restored."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


# ----- the rate of netsor_general_master_as: E (avg_n - E psi(Z))^4 = Theta(n^-2) --------------------------------------

WIDTHS, SEEDS, BOOT = (32, 64, 128, 256, 512), 300, 4000
LEVEL = 0.0005                       # two-sided 99.9% bootstrap interval; Bonferroni over the 14 intervals: family-wise error 1.4%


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
    """The rate behind the C/n² bad-event bound: the fourth moment's slope is consistent with -2 and its interval
    excludes -1 (the rate a second-moment-only bound would give); that exclusion is what discriminates n^-2 from n^-1.
    The second moment's slope being consistent with -1 (and above -2) is a sanity check of the variance scaling of
    the deviations (n^-1/2 fluctuations), not a discriminating control."""
    for j in range(deviations.shape[-1]):
        dev = deviations[:, :, j]
        s4, (lo4, hi4) = _slope_ci(dev, 4)
        s2, (lo2, hi2) = _slope_ci(dev, 2)
        print(f"statistic {j}: slope of E dev^4 {s4:.3f} CI [{lo4:.3f}, {hi4:.3f}]; of E dev^2 {s2:.3f} "
              f"CI [{lo2:.3f}, {hi2:.3f}]")
        assert lo4 <= -2 <= hi4 and hi4 < -1, (j, s4, lo4, hi4)
        assert lo2 <= -1 <= hi2 and lo2 > -2, (j, s2, lo2, hi2)


# ----- netsor_moment_master_stable_as: the rate with no rank hypothesis, on a degenerate program -----------------------
#
# The one-step MLP with the squared loss and target 0 (ℓ'(f) = f): the limit output is f*_0 = 0, so the limit input of
# the first transposed use of W, δh2 = ℓ'(m4) v act'(h2), is 0 and the limit pivot of that use is 0, while the empirical
# pivot |m4| ‖v act'(h2)‖_n is nonzero: in-probability rank stability fails, and the O(n^-2) rate must hold without it.

DEG_STATS = {0: "output f = m4", 1: "m5", 2: "m6 = <x1, x̄1'>_n", 3: "output after the step m7", 4: "avg dh1²",
             5: "avg g5²", 6: "avg g6 g3", 7: "avg g6²", 8: "avg g5 g0"}
# Every statistic reading g5 (the zero-pivot use's G-var) has deviations of size n^-1, so its fourth moment decays like
# n^-4: the claim is the upper bound O(n^-2), so these are checked one-sided (decays at least like n^-2).
DEG_FAST = (1, 4, 5, 8)


@pytest.fixture(scope="module")
def degenerate():
    """Limit (`_limit_deg`: the Z recursion with the zero pivot read as 0 and m*_4 = 0 exactly, as a moment that is 0 in
    the limit must be; Monte Carlo over ξ, 4e5 antithetic samples, never a large-n run). The same recursion without the
    override gives m*_4 (Monte Carlo, to be checked against 0), its standard error (on the 2e5 independent
    antithetic-pair averages; the integrand v act(Z3) is even in ξ) and its limit pivot L*_55 (read as 0 by the
    tolerance of `_chol_rec_tol`). Per-width deviations of the degenerate program's nine statistics from the limit, and
    its empirical pivots |m4| ‖v act'(h2)‖_n (the instruction's input x⁵ = ℓ'(m4) v act'(h2) has pivot ‖x⁵‖_n)."""
    prog = _prog_mlp(dl_override=lambda f: f)
    samples = 400_000
    L, z, m = _limit_deg(prog, exact_m={4: 0.0}, samples=samples, with_m=True)
    L_free, z_free, m_free = _limit_deg(prog, samples=samples, with_m=True)
    q = z_free[2] * np.tanh(z_free[3])
    pairs = (q[:samples // 2] + q[samples // 2:]) / 2
    targets = np.array(_stats_mlp(z, m, np))
    devs, pivots = [], []
    for width in WIDTHS:
        gen = torch.Generator().manual_seed(2000 + width)
        runs = [_run_m(prog, width, gen) for _ in range(SEEDS)]
        devs.append(np.array([_stats_mlp(g, mm, torch) for g, mm in runs]) - targets)
        pivots.append([float(torch.sqrt(((mm[4] * g[2] * (1 - torch.tanh(g[3]) ** 2)) ** 2).mean())) for g, mm in runs])
    return dict(L=L, z=z, L_free=L_free, m4_free=m_free[4], band4=bands.mean(pairs),
                dev=np.array(devs), pivots=np.array(pivots))


def test_the_program_is_degenerate_at_the_operating_point(degenerate):
    """(a) The limit pivot of the first transposed use of W is 0 although the empirical pivot is nonzero.
    Limit: the Z recursion without any override gives m*_4 = E v act(Z3) within Monte Carlo error of 0 (so
    ℓ'(m*_4) = m*_4 = 0) and reads the pivot L*_55 as 0, so the limit row of Wᵀ is zero; the
    nondegenerate logistic loss has a positive L*_55 (contrast, same code). Empirical: the pivot is positive in
    all runs of every width, and √n · pivot is constant in n, equal to the value theory predicts: given U, W the
    output m4 = (1/n) Σ v_i tanh(h2_i) is N(0, ‖tanh h2‖²_n / n) exactly, so E √n |m4| ‖v act'(h2)‖_n →
    √(2/π) (E tanh²Z3)^(1/2) (E (Z2 act'(Z3))²)^(1/2), computed from the limit row map: the pivot is Θ(n^-1/2),
    nonzero at every n."""
    L, L_free, z, piv = degenerate["L"], degenerate["L_free"], degenerate["z"], degenerate["pivots"]
    m4_free, band4 = degenerate["m4_free"], degenerate["band4"]
    assert abs(m4_free) < band4, (m4_free, band4)                           # f*_0 = 0
    assert L_free[5, 5] == 0.0 and L[3, 3] > 0.3                            # zero limit pivot from the recursion; a later one is not
    logistic_L55 = _limit_deg(_prog_mlp(), samples=400_000)[0][5, 5]
    assert logistic_L55 > 0.1, logistic_L55                                  # the same code reads a positive pivot
    assert np.all(piv > 0)
    scaled = piv * np.sqrt(WIDTHS)[:, None]
    predicted = (math.sqrt(2 / math.pi) * math.sqrt(np.mean(np.tanh(z[3]) ** 2))
                 * math.sqrt(np.mean((z[2] * (1 - np.tanh(z[3]) ** 2)) ** 2)))
    mean, se = scaled.mean(axis=1), scaled.std(axis=1, ddof=1) / math.sqrt(SEEDS)
    print(f"limit pivot L*_55 {L_free[5, 5]} (logistic {logistic_L55:.3f}); m*_4 MC {m4_free:.1e} (band {band4:.1e}); "
          f"min empirical pivot {piv.min():.1e}; sqrt(n) pivot {np.round(mean, 3)} (se {np.round(se, 3)}), "
          f"predicted {predicted:.3f}")
    # finite-n bias of the limit row map: widths >= 128; 4 se with 3 widths: family-wise error 2e-4
    assert np.all(np.abs(mean[2:] - predicted) < 4 * se[2:]), (mean, se, predicted)


def test_degenerate_fourth_moment_decays_like_n_minus_two(degenerate):
    """(b) Without any rank hypothesis the fourth central moment of the output (before and after the step), of the
    moment m6 and of the degree-1 averages avg g6 g3, avg g6² decays like n^-2: slope consistent with -2 and its
    interval excludes -1 (what Chebyshev's second-moment rate gives). The statistics reading g5 (`DEG_FAST`) are
    checked one-sided: the interval's upper end is at most -2. Control (same runs, same detector): the second moment of
    the n^-1/2-scale statistics has slope consistent with -1 and its interval excludes -2, so an n^-1 rate is
    distinguished from n^-2 at this sample size. The limits are the limit object's. LEVEL as above: 10 two-sided and
    4 one-sided intervals, family-wise error 1.2%."""
    dev = degenerate["dev"]
    for j, name in DEG_STATS.items():
        s4, (lo4, hi4) = _slope_ci(dev[:, :, j], 4)
        s2, (lo2, hi2) = _slope_ci(dev[:, :, j], 2)
        print(f"{name}: slope of E dev^4 {s4:.3f} CI [{lo4:.3f}, {hi4:.3f}]; of E dev^2 {s2:.3f} CI [{lo2:.3f}, {hi2:.3f}]")
        if j in DEG_FAST:
            assert hi4 <= -2, (name, s4, lo4, hi4)
        else:
            assert lo4 <= -2 <= hi4 and hi4 < -1, (name, s4, lo4, hi4)
            assert lo2 <= -1 <= hi2 and lo2 > -2, (name, s2, lo2, hi2)


# ----- netsor_mlp_tanh_logistic_as: the executed output along a sequence of widths --------------------------------------

def _draw(n, gen):
    """Initial weights (U, W, v) of the executed network, iid N(0, 1): the law of the program's arrays (U = [g0, g1],
    W, v = g2), as in `netsor_mlp_sgd_step_executed`."""
    return (torch.randn(n, 2, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
            torch.randn(n, generator=gen, dtype=D))


def _executed_output(U, W, v):
    """f(x̄) after one μP SGD step (`_mlp_sgd_step`), x̄ = (ρ, s)."""
    new = _mlp_sgd_step(U, W, v)[1]
    with torch.no_grad():
        return float(_mlp_forward(*new, XBAR)[2])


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
    z-scores, resampled; Bonferroni 1%), i.e. the tail supremum shrinks at the rate predicted, not just somehow.
    Two alternatives that must leave the band: a limit off by 6σ/√n_max, and deviations that do not shrink
    (n^-1/2 times √(n/64), which has the same size at n = 64). The limit's Monte Carlo error is far below
    σ/√n_max."""
    fstar, se = _limit_output()
    widths = [round(64 * 2 ** (k / 8)) for k in range(33)]
    gen = torch.Generator().manual_seed(0)
    # (that `_executed_output` is the program's m7 for the same weights: `test_mlp_program_is_the_sgd_step`)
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
    # null of (1): the 33 scaled deviations and the 300 pilot draws behind sigma, both resampled from the pilot's z-scores
    boot = np.random.default_rng(2)
    null_z2 = np.concatenate([(boot.choice(z_pilot, (10_000, len(widths))) ** 2).mean(1)
                              / boot.choice(z_pilot, (10_000, len(z_pilot))).var(1, ddof=1) for _ in range(10)])
    tail = (1 - bands.LEVEL) / 4                                            # two banded checks
    low_z2, high_z2 = np.quantile(null_z2, [tail, 1 - tail])
    assert low_z2 < np.mean(z ** 2) < high_z2, (np.mean(z ** 2), low_z2, high_z2)              # (1)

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
    assert not consistent(dev + 6 * sigma / math.sqrt(n_max))                                      # a wrong limit: fires
    assert not consistent(dev * np.sqrt(np.array(widths) / widths[0]))        # deviations that do not shrink: fires

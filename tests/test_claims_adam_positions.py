"""Area AdamPositions (tensor_engine/claims/adam_positions.py): Adam / sign updates of a weight used at K > 1 positions.

The Lean theorems are exact for the Gaussian positions model; these tests check, float64 on CPU with the shipped Adam
direction (`calculus.Elementwise.execute`, the function `calculus.Elementwise.execute` calls):
  * the exact second moment E (Sum_j x_qj sign G_j)^2 = n (n - 1) (2/pi) gamma^2/w + n S_qq for general covariances
    (independent, unequal backward signals, equally correlated, random mixing), three seeds, and the mean-square error
    of the average over coordinates (S_qq - mu^2)/n;
  * Adam with damping eps stays below the sign's value and matches its exact form (coherent mean by quadrature);
  * P_eff = S_qq w/gamma^2 of equally correlated positions saturates at 1/rho (measured through the coherent mean);
  * the engine's exponent reading max(fan_in - p/2, fan_in/2) of `rules.update_gains('sign')` against the measured gain
    along rays n = N, P_eff = N^p;
  * Cauchy-Schwarz (P_eff >= 1) and the size certificate numerically.
"""
from __future__ import annotations

import math
from fractions import Fraction as F

import numpy as np
import pytest
import torch
from scipy import integrate

from tensor_engine import Mono, rules
from tensor_engine.claims import ADAM_DAMPING, AREAS
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.probes import tested_use_noncancellation as action_noncancellation
from tensor_engine.calculus import Elementwise

from tests import bands
from tests.slope_null import SETS, log_slope

from .gaussian_blocks import randn_blocks

D = torch.float64
BETAS = (0.9, 0.999)
SEEDS = (0, 1, 2)
DRAWS = 32      # independent tested vectors of the Gaussian joint law's action (its replicates)


# ----- the model's quantities (mirrors Proofs/AdamPositions/Defs.lean) ---------------------------------------------

def gram(A):
    return A @ A.T


def pos_gamma(A, g, q):
    return float(gram(A)[q] @ g)


def pos_var(A, g):
    return float(g @ gram(A) @ g)


def sign_second_moment(A, g, q, n):
    S, gam, w = gram(A)[q, q], pos_gamma(A, g, q), pos_var(A, g)
    return n * (n - 1) * (2 / math.pi) * gam ** 2 / w + n * S


def peff(A, g, q):
    return gram(A)[q, q] * pos_var(A, g) / pos_gamma(A, g, q) ** 2


def equicorr(K, rho):
    """x_k = sqrt(rho) Z_last + sqrt(1 - rho) Z_k (`equiMat`)."""
    A = np.zeros((K, K + 1))
    A[:, K] = math.sqrt(rho)
    A[np.arange(K), np.arange(K)] = math.sqrt(1 - rho)
    return A


def model(kind, K=6, seed=0):
    """(A, g rows (m x K), q)."""
    rng = np.random.default_rng(100 + seed)
    if kind == "independent_equal":
        return np.eye(K), np.ones((4, K)), 0
    if kind == "independent_unequal":
        return np.eye(K), np.abs(rng.normal(size=(4, K))) + 0.2, 1
    if kind == "equicorrelated":
        return equicorr(K, 0.2), np.ones((4, K)), 2
    if kind == "random_mixing":
        return rng.normal(size=(K, K + 3)) / math.sqrt(K + 3), rng.normal(size=(4, K)), 3
    raise ValueError(kind)


def run_actions(A, gs, q, n, trials, eps, seed, chunk=250):
    """Per trial and row: Sum_j x_qj dW_ij for dW = the shipped Adam's first step on G_ij = Sum_k g_ik x_kj."""
    gen = torch.Generator().manual_seed(seed)
    At, gt = torch.tensor(A, dtype=D), torch.tensor(gs, dtype=D)
    out, ss_terms = [], []
    k = A.shape[1]
    chunk = min(chunk, max(16, 2 ** 24 // (n * k) // 16 * 16))   # at most 2^24 values at once (n*k is a multiple of 16)
    for Z in randn_blocks(trials, (n, k), chunk, gen, D):
        tested = (Z @ At[q]).unsqueeze(-1)                    # (block, n, 1)
        G = Z @ (At.T @ gt.T)                                 # (block, n, m)
        step = Elementwise().execute(G.reshape(-1, G.shape[-1]), {}, 1, BETAS, eps).reshape_as(G)
        out.append((tested * step).sum(dim=1))
        ss_terms.append(((tested * step) ** 2).mean(dim=1))
    return torch.cat(out).numpy(), torch.cat(ss_terms).numpy()


# ----- the exact second moment of the sign update ------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["independent_equal", "independent_unequal", "equicorrelated", "random_mixing"])
@pytest.mark.parametrize("n", [64, 256])
def test_sign_second_moment_matches_exact_formula(kind, n):
    """Every seed and row, and the three seeds pooled (rows share a trial's draws: one replicate per trial)."""
    A, gs, q = model(kind)
    want = np.array([sign_second_moment(A, g, q, n) for g in gs])
    tests = len(SEEDS) * len(gs) + 1
    pooled = []
    for seed in SEEDS:
        acts, _ = run_actions(A, gs, q, n, trials=2000, eps=1e-13, seed=seed)
        ratios = acts ** 2 / want                                 # (trials, rows)
        for row in ratios.T:
            assert abs(row.mean() - 1) < bands.mean(row, tests), (seed, row.mean())
        pooled.append(ratios.mean(1))
    pooled = np.concatenate(pooled)
    assert abs(pooled.mean() - 1) < bands.mean(pooled, tests), pooled.mean()


@pytest.mark.parametrize("kind", ["independent_equal", "equicorrelated"])
def test_average_over_coordinates_converges_with_the_exact_error(kind):
    """E (action/n - mu)^2 = (S_qq - mu^2)/n, mu = sqrt(2/pi) gamma/sqrt(w)."""
    n = 128
    A, gs, q = model(kind)
    errs = []
    for seed in SEEDS:
        acts, _ = run_actions(A, gs, q, n, trials=3000, eps=1e-13, seed=seed)
        mu = np.array([math.sqrt(2 / math.pi) * pos_gamma(A, g, q) / math.sqrt(pos_var(A, g)) for g in gs])
        want = (gram(A)[q, q] - mu ** 2) / n
        errs.append((((acts / n - mu) ** 2) / want).mean(1))      # per trial (independent), rows averaged
    errs = np.concatenate(errs)
    assert abs(errs.mean() - 1) < bands.mean(errs), errs.mean()


# ----- Adam with damping ---------------------------------------------------------------------------------------------

def coherent_mean(eps, w):
    f = lambda x: x * x / (abs(x) + eps) * math.exp(-x * x / (2 * w)) / math.sqrt(2 * math.pi * w)
    return integrate.quad(f, -12 * math.sqrt(w), 12 * math.sqrt(w), points=[0.0], limit=200)[0]


@pytest.mark.parametrize("eps_rel", [0.1, 1.0, 5.0])
def test_damped_adam_is_below_the_sign_and_matches_its_exact_form(eps_rel):
    A, gs, q = model("equicorrelated")
    n = 128
    g = gs[0]
    w, gam, S = pos_var(A, g), pos_gamma(A, g, q), gram(A)[q, q]
    eps = eps_rel * math.sqrt(w)
    squares, forms = [], []
    for seed in SEEDS:
        acts, terms = run_actions(A, g[None, :], q, n, trials=3000, eps=eps, seed=seed)
        mu = gam / w * coherent_mean(eps, w)
        squares.append(acts[:, 0] ** 2)
        forms.append(n * (n - 1) * mu ** 2 + n * terms[:, 0])   # exact form with the measured E (x s)^2
        sign = sign_second_moment(A, g, q, n)                                     # the sign is the most coherent
        assert (acts ** 2).mean() <= sign + bands.mean((acts ** 2).mean(1), tests=len(SEEDS) + 1)   # per trial
        assert mu >= 0 and abs(mu) <= math.sqrt(2 / math.pi) * abs(gam) / math.sqrt(w) + 1e-12
        assert coherent_mean(eps, w) >= math.sqrt(2 / math.pi) * math.sqrt(w) - eps - 1e-12
    squares, forms = np.concatenate(squares), np.concatenate(forms)
    band = bands.ratio(squares, forms, 1.0, tests=len(SEEDS) + 1)
    assert abs(squares.mean() / forms.mean() - 1) < band, squares.mean() / forms.mean()


@pytest.mark.parametrize("input_scale", [1.0, 3.0])
def test_damped_adam_negative_gamma_mean_and_coherence_magnitude(input_scale):
    A = input_scale * np.eye(2)
    g, q = np.array([-1.0, 1.0]), 0
    w, gam = pos_var(A, g), pos_gamma(A, g, q)
    m_s = coherent_mean(0.1, w)
    assert m_s > 0
    assert gam / w * m_s < 0
    assert abs(gam) / math.sqrt(w) == pytest.approx(math.sqrt(gram(A)[q, q]) / math.sqrt(peff(A, g, q)))
    claim = AREAS["AdamPositions"].POSITIONS_STEP_BOUND
    assert "tested-use mean is (γ/w) m_s" in claim.statement
    assert "|γ|/sqrt(w) = sqrt(S_qq)/sqrt(P_eff)" in claim.statement
    assert "sign_coherent_actions" not in claim.used_by


@pytest.mark.parametrize("a_scale,g_scale,eps_scale", [
    (1.0, 1.0, 1.0),
    (3.0, 1.0, 1.0),
    (1.0, 2.5, 1.0),
    (1.0, 1.0, 4.0),
])
def test_linear_step_exact_second_moment_scales_with_inputs_and_epsilon(a_scale, g_scale, eps_scale):
    A0 = equicorr(4, 0.2)
    g0 = np.array([1.0, -0.5, 0.75, 1.25])
    A, g, q, n, eps = a_scale * A0, g_scale * g0, 1, 24, eps_scale * 3.0
    w, gam, S = pos_var(A, g), pos_gamma(A, g, q), gram(A)[q, q]
    entry = n * S * w / eps ** 2
    coherent = n * (n + 1) * gam ** 2 / eps ** 2
    want = entry + coherent
    ratios = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((8000, n, A.shape[1])) @ A.T
        G = x @ g
        linear_action = (x[:, :, q] * (G / eps)).sum(axis=1)
        ratios.append(linear_action ** 2 / want)
    ratios = np.concatenate(ratios)
    assert abs(ratios.mean() - 1) < bands.mean(ratios), ratios.mean()


def test_linear_step_scale_laws_and_engine_epsilon_cancel_gradient_scale():
    A = equicorr(4, 0.2)
    g, q, n, eps = np.array([1.0, -0.5, 0.75, 1.25]), 1, 24, 3.0

    def second_moment(A, g, eps):
        w, gam, S = pos_var(A, g), pos_gamma(A, g, q), gram(A)[q, q]
        return (n * S * w + n * (n + 1) * gam ** 2) / eps ** 2

    base = second_moment(A, g, eps)
    assert second_moment(3 * A, g, eps) / base == pytest.approx(3 ** 4)
    assert second_moment(A, 2.5 * g, eps) / base == pytest.approx(2.5 ** 2)
    assert second_moment(A, g, 4 * eps) / base == pytest.approx(4 ** -2)
    assert second_moment(A, 2.5 * g, 2.5 * eps) == pytest.approx(base)

    grad = Mono.of(width=F(-3, 2), depth=F(2, 3))
    (eps_exponent,) = ADAM_DAMPING.exponent(grad=grad)
    assert eps_exponent == grad
    assert 2 * grad - 2 * eps_exponent == Mono()


def test_shipped_adam_action_matches_summed_outer_product_reference():
    gen = torch.Generator().manual_seed(7)
    K, m, n = 5, 3, 11
    delta = torch.randn(K, m, generator=gen, dtype=D)
    x = torch.randn(K, n, generator=gen, dtype=D)
    eps = 0.4
    shipped_step = Elementwise().execute(delta.T @ x, {}, 1, BETAS, eps)
    shipped_action = shipped_step @ x[2]

    outer_gradient = sum((torch.outer(delta[k], x[k]) for k in range(K)), torch.zeros(m, n, dtype=D))
    reference_action = (outer_gradient / (outer_gradient.abs() + eps)) @ x[2]
    torch.testing.assert_close(shipped_action, reference_action)


# ----- P_eff of equally correlated positions saturates at 1/rho ---------------------------------------------------

def test_equicorrelated_peff_saturates():
    rho, n, counts = 0.1, 256, (2, 8, 32, 128)
    for K in counts:
        A = equicorr(K, rho)
        g = np.ones((1, K))
        actions = np.concatenate([run_actions(A, g, 0, n, trials=1500, eps=1e-13, seed=seed, chunk=100)[0][:, 0]
                                  for seed in SEEDS]) / n
        formula = K / (1 + (K - 1) * rho)
        assert abs(peff(A, g[0], 0) - formula) < 1e-9
        mu = math.sqrt((2 / math.pi) * gram(A)[0, 0] / formula)          # P_eff = (2/pi) S_qq / mu^2
        assert abs(actions.mean() - mu) < bands.mean(actions, tests=len(counts)), (K, actions.mean(), mu)
    assert formula < 1 / rho and formula > 0.9 / rho * (1 - 0.1)       # K = 128 is within ~7% of the cap


# ----- the engine's exponent reading against the measured gain along rays ---------------------------------------

@pytest.mark.parametrize("p", [F(0), F(1, 2), F(1)])
def test_engine_exponent_reading_matches_measured_gain(p):
    """rules.update_gains('sign') = max(fan_in - p/2, fan_in/2) for P_eff = N^p, against the measured RMS gain slope of
    independent equal positions (K = P_eff = n^p) with n = N. Each seed set is one sweep over the widths on one stream
    (common random numbers inside it) and gives one slope; the mean over SETS independent sets is t-banded about the
    exact formula's slope at these widths, whose gap to the engine's large-width exponent is the finite-size part."""
    widths = [64, 256, 1024]
    fi = Mono.of(width=1)
    engine = float(max(t.get("width") for t in rules.update_gains(fi, fi, "sign", Mono.of(width=p))))
    exact, slopes = [], []
    for seed in range(SETS):
        rms = []
        for n in widths:
            K = max(1, round(n ** float(p)))
            A, gs = np.eye(K), np.ones((2, K))
            acts, _ = run_actions(A, gs, 0, n, trials=400, eps=1e-13, seed=seed, chunk=100)
            rms.append(math.sqrt((acts ** 2).mean()))
            if seed == 0:
                exact.append(math.sqrt(sign_second_moment(A, gs[0], 0, n)))
        slopes.append(log_slope(widths, rms))
    exact_slope = log_slope(widths, exact)
    assert abs(np.mean(slopes) - exact_slope) < bands.mean(slopes), (slopes, exact_slope, engine)


# ----- structure: Cauchy-Schwarz and the size certificate ---------------------------------------------------------

def test_cauchy_schwarz_and_peff_at_least_one():
    rng = np.random.default_rng(0)
    for _ in range(200):
        K, R = rng.integers(1, 9), rng.integers(1, 9)
        A, g = rng.normal(size=(K, R)), rng.normal(size=K)
        q = int(rng.integers(K))
        assert pos_gamma(A, g, q) ** 2 <= gram(A)[q, q] * pos_var(A, g) * (1 + 1e-12)
        if abs(pos_gamma(A, g, q)) > 1e-8:
            assert peff(A, g, q) >= 1 - 1e-9


def test_size_certificate_and_independent_positions():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n, S, c = int(rng.integers(2, 5000)), rng.uniform(0, 3), rng.uniform(0, 3)
        exact = n * (n - 1) * (2 / math.pi) * c + n * S
        assert (n * S + n * n * c) / math.pi <= exact <= n * S + n * n * c
    for K in (1, 3, 17):                                          # independent equal positions: P_eff = K
        assert peff(np.eye(K), np.ones(K), 0) == pytest.approx(K)
    A = equicorr(10, 0.3)
    assert peff(A, np.ones(10), 0) == pytest.approx(10 / (1 + 9 * 0.3))


def test_tested_use_action_can_cancel_despite_positive_adam_pairing():
    eps = 0.1
    gradient = torch.tensor([[1.0, -1.0]], dtype=D)
    tested = torch.ones(2, dtype=D)
    update = gradient / (gradient.abs() + eps)
    assert (gradient * update).sum() > 0
    assert action_noncancellation(update, tested, 2) == 0


def test_gaussian_joint_law_retains_a_quantitative_tested_use_action():
    """The independent-Gaussian action follows n + n^2/P, including its fluctuation floor; the probe's ratio squared,
    times the draw's |tested|^2 / n, has the mean theoretical / (n + n^2/P) against that factor's mean 1 (Fieller)."""
    configs = ((8, 512), (128, 2048), (2048, 4096))
    measured, scaled, norms = ({config: [] for config in configs} for _ in range(3))
    for seed in range(DRAWS):                       # the tested vector is shared by a draw's trials: one replicate
        generator = torch.Generator().manual_seed(seed)
        for positions_count, width in configs:
            trials = 256
            tested = torch.randn(width, dtype=D, generator=generator)
            other_sum = math.sqrt(positions_count - 1) * torch.randn(
                trials, width, dtype=D, generator=generator)
            gradient = tested + other_sum
            update = gradient.sign()
            actions = update @ tested
            theoretical = (width * (1 - 2 / (math.pi * positions_count))
                           + (2 / math.pi) * width**2 / positions_count)
            measured[positions_count, width].append(float(actions.square().mean()) / theoretical)
            norm = float(tested.square().mean())
            ratio = float(action_noncancellation(update, tested, positions_count))
            scaled[positions_count, width].append(ratio ** 2 * norm)
            norms[positions_count, width].append(norm)
    tests = 2 * len(configs)
    for (positions_count, width), values in measured.items():
        assert abs(np.mean(values) - 1) < bands.mean(values, tests), (positions_count, width)
        theoretical = width * (1 - 2 / (math.pi * positions_count)) + (2 / math.pi) * width**2 / positions_count
        expected = theoretical / (width + width**2 / positions_count)
        num, den = scaled[positions_count, width], norms[positions_count, width]
        band = bands.ratio(num, den, expected, tests)
        assert abs(np.mean(num) / np.mean(den) - expected) < band, (positions_count, width, expected)


def test_tested_use_probe_rejects_a_zero_gradient():
    with pytest.raises(UnsupportedMeasurementError, match="zero predicted scale"):
        action_noncancellation(torch.zeros(1, 2), torch.ones(2), 1)


@pytest.mark.parametrize(
    ("update", "values"),
    [
        (torch.tensor([[torch.inf, 1.0]]), torch.ones(2)),
        (torch.ones(1, 2), torch.tensor([torch.nan, 1.0])),
    ],
)
def test_tested_use_probe_rejects_nonfinite_inputs(update, values):
    with pytest.raises(UnsupportedMeasurementError, match="tested-use (update|values) is non-finite"):
        action_noncancellation(update, values, 1)


def test_tested_use_probe_rejects_nonfinite_reductions():
    finite = torch.finfo(torch.float64).max
    with pytest.raises(UnsupportedMeasurementError, match="tested-use action is non-finite"):
        action_noncancellation(
            torch.full((1, 2), finite, dtype=torch.float64),
            torch.full((2,), finite, dtype=torch.float64),
            1,
        )


@pytest.mark.parametrize("effective_positions", [0.5, -torch.inf])
def test_tested_use_probe_rejects_invalid_effective_positions(effective_positions):
    with pytest.raises(ValueError, match="effective positions must be at least one"):
        action_noncancellation(torch.ones(1, 2), torch.ones(2), effective_positions)


def test_area_is_registered_with_its_theorems():
    area = AREAS["AdamPositions"]
    assert [c.name for c in area.CLAIMS] == ["positions_stein", "positions_sign_action", "positions_step_bound",
                                             "positions_linear_step", "positions_effective", "positions_witness"]

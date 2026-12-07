"""Area AdamPositions (tensor_engine/claims/adam_positions.py): Adam / sign updates of a weight used at K > 1 positions.

The Lean theorems are exact for the Gaussian positions model; the checks kept are exact or run the shipped code: the
damping epsilon's gradient scale and the coherent mean's sign, the shipped Adam direction against an outer-product
reference, Cauchy-Schwarz and the size certificate, and the shipped tested-use probe against its null. The Monte Carlo
of the exact second-moment formulas and of the engine's gain exponent (`rules.update_gains('sign')`) against the
measured gain along rays is not kept.
"""
from __future__ import annotations

import math
from fractions import Fraction as F

import numpy as np
import pytest
import torch
from scipy import integrate

from tensor_engine import Mono
from tensor_engine.claims import ADAM_DAMPING, AREAS
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.probes import tested_use_noncancellation as action_noncancellation
from tensor_engine.calculus import Elementwise

from tests import bands

D = torch.float64
BETAS = (0.9, 0.999)
DRAWS = 32      # independent tested vectors of the Gaussian joint law's action (its replicates)


# ----- the model's quantities (mirrors Proofs/AdamPositions/Defs.lean) ---------------------------------------------

def gram(A):
    return A @ A.T


def pos_gamma(A, g, q):
    return float(gram(A)[q] @ g)


def pos_var(A, g):
    return float(g @ gram(A) @ g)


def peff(A, g, q):
    return gram(A)[q, q] * pos_var(A, g) / pos_gamma(A, g, q) ** 2


def equicorr(K, rho):
    """x_k = sqrt(rho) Z_last + sqrt(1 - rho) Z_k (`equiMat`)."""
    A = np.zeros((K, K + 1))
    A[:, K] = math.sqrt(rho)
    A[np.arange(K), np.arange(K)] = math.sqrt(1 - rho)
    return A


# ----- the exact second moment of the sign update ------------------------------------------------------------------

# ----- Adam with damping ---------------------------------------------------------------------------------------------

def coherent_mean(eps, w):
    f = lambda x: x * x / (abs(x) + eps) * math.exp(-x * x / (2 * w)) / math.sqrt(2 * math.pi * w)
    return integrate.quad(f, -12 * math.sqrt(w), 12 * math.sqrt(w), points=[0.0], limit=200)[0]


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

# ----- the engine's exponent reading against the measured gain along rays ---------------------------------------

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

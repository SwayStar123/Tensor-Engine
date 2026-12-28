"""Area AdamPositions (tensor_engine/claims/adam_positions.py): Adam / sign updates of a weight used at K > 1 positions.

The Lean theorems are exact for the Gaussian positions model; the checks kept are exact or run the shipped code: the
damping epsilon's gradient scale and the coherent mean's sign, the shipped Adam direction against an outer-product
reference, and the shipped tested-use probe against its null and its non-finite refusals. The Monte Carlo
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


# ----- Adam with damping ---------------------------------------------------------------------------------------------

def coherent_mean(eps, w):
    f = lambda x: x * x / (abs(x) + eps) * math.exp(-x * x / (2 * w)) / math.sqrt(2 * math.pi * w)
    return integrate.quad(f, -12 * math.sqrt(w), 12 * math.sqrt(w), points=[0.0], limit=200)[0]


def test_damped_adam_negative_gamma_mean_and_coherence_magnitude():
    A = np.eye(2)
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


def test_damped_linear_step_engine_epsilon_cancels_the_gradient_scale():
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


def test_area_is_registered_with_its_theorems():
    area = AREAS["AdamPositions"]
    assert [c.name for c in area.CLAIMS] == ["positions_stein", "positions_sign_action", "positions_step_bound",
                                             "positions_linear_step", "positions_effective", "positions_witness"]

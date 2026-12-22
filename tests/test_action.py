"""The action ratio of a first step on its own inputs (`tensor_engine.action`): each map's closed form against an
independent evaluation of the same law (the transform's executed step simulated in the report, not here), its
coherent share without the finite-width spread counted twice, and the refusals where no closed form exists."""
import math

import numpy as np
import pytest
from scipy import integrate, stats

from dataclasses import replace

from tensor_engine import step_constants as sc
from tensor_engine.action import action_ratio
from tensor_engine.assumptions import INDEPENDENT_INPUT_COORDINATES
from tensor_engine.calculus import Elementwise, Identity, Orthogonal
from tensor_engine.errors import FirstStepRefused
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.use_kernels import Uses, coherence, equicorrelated

BETAS = (0.9, 0.999)
SIGN, POLAR = Elementwise(damped=False), Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR)


def _law(m, n, k, rho, coh=None, x=None):
    x = sc.Stat(1.0, rho) if x is None else x
    return sc.GradientLaw(m, sc.dense_columns(n, k, x), 1.0, sc.Stat(0.1), float(k), True, x, corr=rho,
                          coherence=coh)


def _scale_free_share(k, rho):
    """E[gamma_q^2 / w] of K equicorrelated Gaussian uses by the Beta law of one coordinate's share: with S's eigenvalues
    l1 = 1 + (K - 1) rho (once) and l2 = 1 - rho, (1 / K) E[(l1^2 z1^2 + l2^2 Q) / (l1 z1^2 + l2 Q)] for Q ~ chi^2_(K-1),
    and z1^2 / (z1^2 + Q) ~ Beta(1/2, (K - 1) / 2)."""
    if k == 1:
        return 1.0
    l1, l2 = 1 + (k - 1) * rho, 1 - rho
    beta = stats.beta(0.5, (k - 1) / 2)
    tilt, _ = integrate.quad(lambda b: l1 * b / (l1 * b + l2 * (1 - b)) * beta.pdf(b), 0, 1, limit=200)
    return (l2 + (l1 - l2) * tilt) / k


@pytest.mark.parametrize("batch, rho", [(1, 0.0), (8, 0.0), (8, 0.5)])
def test_sgd_action_is_its_wick_value(batch, rho):
    """SGD on Gaussian inputs: 1 + (n + 1) (rho^2 + (1 - rho^2) / K), n + 2 for one use (master read 1 there), with
    and without the finite-width spread (the realised Gram's fluctuation is inside Wick's value already); a constant
    input's is 1."""
    n = 24
    expected = 1.0 + (n + 1) * (rho ** 2 + (1.0 - rho ** 2) / batch)
    s, g = Uses(equicorrelated(1, 0.0), rho), Uses(equicorrelated(1, 0.0), 0.0)
    for coh in (None, coherence(s, g, batch), coherence(s, g, batch, inputs=n)):
        assert action_ratio(_law(16, n, batch, rho if batch > 1 else 0.0, coh), Identity(), BETAS) == pytest.approx(
            expected, rel=1e-12)
    ones = sc.Stat(1.0, 1.0, 1.0, 1.0)
    bias = sc.GradientLaw(16, (sc.Column(1, batch, batch ** 0.5),), 1.0, sc.Stat(0.1), float(batch), False, ones,
                          coherence=coherence(Uses(np.ones((1, 1)), 1.0), g, batch))
    assert action_ratio(bias, Identity(), BETAS) == pytest.approx(1.0, rel=1e-12)


def test_correlated_signals_weigh_one_uses_action_not_the_signals_gram():
    """Uncorrelated inputs (S = I) under fully coherent signals (Gamma = 1 1^T): one use's share is
    tr(S Gamma S) / (K tr(S Gamma)) = 1 / K, so SGD's action is 1 + (n + 1) / K (Wick), and the sign step's
    E[gamma_q^2 / w] = E[delta_q^2 / |delta|^2] = 1 / K at any Gamma (the branch's tr(Gamma S Gamma S) read 1)."""
    n, k = 24, 8
    coh = coherence(Uses(np.eye(1), 0.0), Uses(np.ones((1, 1)), 1.0), k, inputs=n)
    law = _law(16, n, k, 0.0, coh)
    assert action_ratio(law, Identity(), BETAS) == pytest.approx(1.0 + (n + 1) / k, rel=1e-12)
    assert action_ratio(law, SIGN, BETAS) == pytest.approx(1.0 + (n - 1) * 2.0 / math.pi / k, rel=1e-7)


def test_a_closed_form_states_the_independent_coordinates_it_reads():
    class Context:
        def __init__(self):
            self.stated = []

        def state(self, premise):
            self.stated.append(premise)
    context = Context()
    action_ratio(replace(_law(16, 24, 8, 0.5), context=context), Identity(), BETAS)
    assert context.stated == [INDEPENDENT_INPUT_COORDINATES]


@pytest.mark.parametrize("batch, rho", [(1, 0.0), (8, 0.0), (8, 0.5), (4, 0.9)])
def test_sign_action_is_its_arcsine_value(batch, rho):
    """The sign step (Adam's first step): 1 + (n - 1) (2/pi) E[gamma_q^2 / w], the exact mean of the ratio (the Beta
    law here), not the ratio of means, and not raised by the finite-width spread (master, n = 24, K = 8: 3.36 for 2.83
    at rho = 0 with the spread; 6.03 for 4.90 at rho = 1/2)."""
    n = 24
    expected = 1.0 + (n - 1) * 2.0 / math.pi * _scale_free_share(batch, rho)
    s, g = Uses(equicorrelated(1, 0.0), rho), Uses(equicorrelated(1, 0.0), 0.0)
    for coh in (None, coherence(s, g, batch, inputs=n)):
        assert action_ratio(_law(16, n, batch, rho, coh), SIGN, BETAS) == pytest.approx(expected, rel=1e-7)


def test_sign_action_of_one_use_reads_the_inputs_own_law():
    """One use is exact for any input law: E ||x||_1^2 / (E nnz(x) E x^2) = (1 + (n - 1) (E|x|)^2 / E x^2) / P(x != 0)
    (a relu input: half its entries zero, E|x| = 1 / sqrt(2 pi), E x^2 = 1/2)."""
    n = 24
    relu = sc.Stat(math.sqrt(0.5), abs_mean=1 / math.sqrt(2 * math.pi), atom=sc.PointMass(0.5, zero=True))
    expected = (1.0 + (n - 1) * (1 / (2 * math.pi)) / 0.5) / 0.5
    assert action_ratio(_law(16, n, 1, 0.0, x=relu), SIGN, BETAS) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("m, n, k, rho, expected", [
    (16, 24, 1, 0.5, 24.0),         # one use: the step is along x, ||U x||^2 = ||x||^2 (master: 1.25)
    (16, 24, 8, 0.6, 3.0),          # m >= K: U^T U projects on the inputs' span, n / K (master: 1.3)
    (8, 24, 16, 0.0, 2.0),          # m < K, uncorrelated: (n + K - m) / K (master: 1)
    (32, 8, 64, 0.0, 1.0),          # n <= m < K: U^T U = I (master: 1)
])
def test_polar_action_projects_on_the_gradients_row_space(m, n, k, rho, expected):
    assert action_ratio(_law(m, n, k, rho), POLAR, BETAS) == pytest.approx(expected, rel=1e-12)


def test_any_step_along_a_rank_one_gradient_acts_on_its_input_fully():
    """One use: Muon's quintic (a positive multiple of G, degree 0) acts as n, its input's norm (master: 1)."""
    assert action_ratio(_law(16, 24, 1, 0.0), Orthogonal(), BETAS) == pytest.approx(24.0, rel=1e-12)


def test_a_polar_step_on_correlated_uses_past_its_rank_has_no_closed_form():
    """m < K with correlated inputs: E s_q^2 is not derived; the gradient's draw of many i.i.d. uses keeps no inputs, so
    it refuses (master: 1 + rho (n - r) / r)."""
    with pytest.raises(FirstStepRefused, match="keeps no per-use inputs"):
        action_ratio(_law(4, 6, 64, 0.5), POLAR, BETAS)


def test_lookup_action_weighs_the_selected_column_by_its_count():
    """A token lookup (uniform over V, Binomial(K, 1/V) counts c): SGD's column energy is c, so the column a use selects
    carries E c^2 / E c of it, A E c^2 / (K^2 / V) over the A active columns (master: 1 at every K); a sign step's
    columns all have unit entries: 1."""
    vocab, k, delta = 32, 64, sc.Stat(0.1)
    law = sc.GradientLaw(64, sc.uniform_token_columns(vocab, k, delta), 1.0, delta, float(k), True, None)
    p = 1.0 / vocab
    active = vocab * (1 - (1 - p) ** k)
    expected = active * (k * p * (1 - p) + (k * p) ** 2) / (k * k * p)
    assert action_ratio(law, Identity(), BETAS) == pytest.approx(expected, rel=1e-12)
    assert expected > 1.25
    assert action_ratio(law, SIGN, BETAS) == 1.0

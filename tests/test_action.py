"""The action ratio of a first step on its own inputs (`tensor_engine.action`): each map's closed form against an
independent evaluation of the same law, its coherent share without the finite-width spread counted twice, the draw
and the stated readings where no closed form exists."""
import math

import numpy as np
import pytest
from scipy import integrate, stats

from dataclasses import replace

from tensor_engine import step_constants as sc
from tensor_engine.action import action_ratio
from tensor_engine.assumptions import (GAUSSIAN_PROBE_INPUT, INDEPENDENT_INPUT_COORDINATES, LOOKUP_COLUMN_ACTION,
                                       UNDRAWN_ACTION)
from tensor_engine.calculus import Elementwise, Identity, Orthogonal
from tensor_engine.errors import FirstStepRefused
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.relative import LAMB, LARS
from tensor_engine.use_kernels import Uses, coherence, equicorrelated
from tests import bands

BETAS = (0.9, 0.999)
SIGN, POLAR = Elementwise(damped=False), Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR)


class Context:
    """A step context recording what is stated."""
    def __init__(self):
        self.stated = []

    def state(self, premise):
        self.stated.append(premise)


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
    """SGD on Gaussian inputs: 1 + (n + 1) (rho^2 + (1 - rho^2) / K), n + 2 for one use (the earlier code read 1 there),
    with and without the finite-width spread (the realised Gram's fluctuation is inside Wick's value already); a
    constant input's is 1."""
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
    context = Context()
    action_ratio(replace(_law(16, 24, 8, 0.5), context=context), Identity(), BETAS)
    assert context.stated == [INDEPENDENT_INPUT_COORDINATES]


@pytest.mark.parametrize("batch, rho", [(1, 0.0), (8, 0.0), (8, 0.5), (4, 0.9)])
def test_sign_action_is_its_arcsine_value(batch, rho):
    """The sign step (Adam's first step): 1 + (n - 1) (2/pi) E[gamma_q^2 / w], the exact mean of the ratio (the Beta
    law here), not the ratio of means, and not raised by the finite-width spread (the earlier code, n = 24, K = 8: 3.36
    for 2.83 at rho = 0 with the spread; 6.03 for 4.90 at rho = 1/2)."""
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
    (16, 24, 1, 0.5, 24.0),         # one use: the step is along x, ||U x||^2 = ||x||^2 (earlier code: 1.25)
    (16, 24, 8, 0.6, 3.0),          # m >= K: U^T U projects on the inputs' span, n / K (earlier code: 1.3)
    (8, 24, 16, 0.0, 2.0),          # m < K, uncorrelated: (n + K - m) / K (earlier code: 1)
    (32, 8, 64, 0.0, 1.0),          # n <= m < K: U^T U = I (earlier code: 1)
])
def test_polar_action_projects_on_the_gradients_row_space(m, n, k, rho, expected):
    assert action_ratio(_law(m, n, k, rho), POLAR, BETAS) == pytest.approx(expected, rel=1e-12)


def test_any_step_along_a_rank_one_gradient_acts_on_its_input_fully():
    """One use: Muon's quintic (a positive multiple of G, degree 0) acts as n, its input's norm (earlier code: 1)."""
    assert action_ratio(_law(16, 24, 1, 0.0), Orthogonal(), BETAS) == pytest.approx(24.0, rel=1e-12)


def test_a_polar_step_on_correlated_many_uses_past_its_rank_is_read_isotropic_and_stated():
    """m < K with correlated inputs: E s_q^2 is not derived, and a draw of many uses keeps no correlated inputs: R = 1,
    stated (earlier code: 1 + rho (n - r) / r)."""
    context = Context()
    assert action_ratio(replace(_law(4, 6, 64, 0.5), context=context), POLAR, BETAS) == 1.0
    assert context.stated == [UNDRAWN_ACTION]


def test_a_polar_step_onto_every_input_direction_is_isotropic_and_zero_rows_leave_its_rank():
    """r = n (8 rows over 6 inputs, correlated uses past the rows): U^T U = I, 1; a signal zeroing half of 16 rows draws
    8 directions, so on 16 uncorrelated uses (n + K - m') / K = 2, not the m >= K value n / K = 1.5."""
    assert action_ratio(_law(8, 6, 16, 0.5), POLAR, BETAS) == 1.0
    x = sc.Stat(1.0)
    half = sc.Stat(0.1, profile=np.repeat([2.0, 0.0], 8))
    law = sc.GradientLaw(16, sc.dense_columns(24, 16, x), 1.0, half, 16.0, True, x)
    assert action_ratio(law, POLAR, BETAS) == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize("inputs, signals, k, expected", [
    (np.eye(4), np.eye(4), 8, 3.0),                         # m >= K: n / K
    (np.eye(4), np.eye(4), 16, 2.0),                        # m < K, S = I: (n + K - m) / K
    (equicorrelated(4, 0.5), np.eye(4), 8, 3.0),            # m >= K = rank(Gamma S) = rank(S): n / K
    (np.eye(4), equicorrelated(4, 1.0), 16, 2.25),          # rank(Gamma) = K / T = 4: (n - (n - 4) (1 - 4 / K)) / 4
])
def test_polar_action_closes_on_a_coherence_from_its_structures_ranks(inputs, signals, k, expected):
    """The coherence every graph-built law carries (here at finite width) closes the polar step from the ranks of S and
    Gamma S: the earlier branch returned None for every law with a coherence."""
    m, n = 8, 24
    coh = coherence(Uses(inputs, 0.0), Uses(signals, 0.0), k // 4, inputs=n)
    context = Context()
    law = replace(_law(m, n, k, 0.0, coh), context=context)
    assert action_ratio(law, POLAR, BETAS) == pytest.approx(expected, rel=1e-12)
    assert context.stated == [INDEPENDENT_INPUT_COORDINATES]


@pytest.mark.parametrize("transform, expected", [
    (Identity(), lambda n, k: 1 + (n + 1) / k),
    (SIGN, lambda n, k: 1 + (n - 1) * 2 / math.pi / k),
    (POLAR, lambda n, k: (n + k - 32) / k),
])
def test_many_uncorrelated_uses_are_drawn_through_their_span(transform, expected, monkeypatch):
    """K = 1024 > 8 max(m, n) uncorrelated uses: the draw reads the step's action through the signals' span
    (`step_constants._span_action`); over 16 of its seeds (the shipped one, 0, among them) R - 1's mean is each closed
    form's within its t band."""
    m, n, k = 32, 48, 1024
    context = Context()
    sc.drawn_action(replace(_law(m, n, k, 0.0), context=context), transform, BETAS)
    assert context.stated == [sc.DRAWN_STEP]
    rng = np.random.default_rng
    draws = []
    for seed in range(16):
        monkeypatch.setattr(np.random, "default_rng", lambda _, seed=seed: rng(seed))
        draws.append(sc.drawn_action(_law(m, n, k, 0.0), transform, BETAS) - 1)
    assert abs(np.mean(draws) - (expected(n, k) - 1)) < bands.mean(draws)


def test_a_quintic_muon_step_is_drawn_and_one_over_the_cap_is_read_isotropic(monkeypatch):
    """Muon's quintic declares no map: on K > 1 uses its action is the draw's; above the draw's cap of entries it is
    1, stated, where the earlier ratio refused the composition."""
    law = _law(16, 24, 8, 0.5)
    context = Context()
    ratio = action_ratio(replace(law, context=context), Orthogonal(), BETAS)
    assert ratio == sc.drawn_action(law, Orthogonal(), BETAS) != 1.0
    assert context.stated == [sc.DRAWN_STEP]
    monkeypatch.setattr(sc, "DRAWN_ENTRIES", 16 * 24 - 1)
    context = Context()
    assert action_ratio(replace(law, context=context), Orthogonal(), BETAS) == 1.0
    assert context.stated == [UNDRAWN_ACTION]


def test_wrappers_read_their_steps_map_and_degree():
    """AdEMAMix's first step is a multiple of its inner's (its sign step's closed form); UnitRMS("actual") over SGD is
    G / RMS(G), grade 0: n on one use (not SGD's n + kappa - 1), and on several uses read on the draw; a clip of SGD
    has grade 1 under its stated `UPDATE_CLIPPING` (the clip inactive): SGD's."""
    from tensor_engine.calculus import MemoryClass
    from tensor_engine.filter_transforms import AdEMAMix
    from tensor_engine.update_norms import Clipped, UnitRMS
    law, one = _law(16, 24, 8, 0.5), _law(16, 24, 1, 0.0)
    assert action_ratio(law, AdEMAMix(), BETAS) == action_ratio(law, SIGN, BETAS) != 1.0
    normalised = UnitRMS(Identity(memory_class=MemoryClass.FIXED), by="actual")
    assert action_ratio(one, normalised, BETAS) == 24.0
    assert action_ratio(one, Identity(), BETAS) == action_ratio(one, Clipped(Identity()), BETAS) == 26.0
    assert action_ratio(law, normalised, BETAS) == sc.drawn_action(law, normalised, BETAS)


def test_the_uses_spread_adds_its_variance_to_the_diagonal_of_s_squared():
    """A one-hot input's random pair correlations (`indicator_uses`, variance V per pair): E[S^2] = S^2 + diag(V 1),
    so SGD's share tr(Gamma E[S^2]) / (K tr(Gamma S)) on the K x K matrices."""
    from tensor_engine.use_kernels import dense, indicator_uses, use_spectrum
    batch, s, g = 3, indicator_uses(4, 0.3, 0.1), Uses(equicorrelated(4, 0.2), 0.05)
    big_s, big_g = dense(s, batch), dense(g, batch)
    spread = dense(Uses(s.spread_within, s.spread_across), batch)
    a = big_s @ big_s + np.diag(spread.sum(axis=1))
    expected = np.trace(big_g @ a) / (12 * np.trace(big_g @ big_s))
    assert use_spectrum(s, g, batch).share(1) == pytest.approx(expected, rel=1e-12)


def test_a_use_structure_beyond_rounding_of_a_covariance_is_refused():
    from tensor_engine.use_kernels import use_spectrum
    with pytest.raises(FirstStepRefused, match="not a covariance"):
        use_spectrum(Uses(equicorrelated(3, -0.9), 0.0), Uses(np.eye(3), 0.0), 2)


def test_a_lookup_without_a_closed_action_states_its_average_column():
    """A polar step on fewer rows than a lookup's columns: the selected column read at the average energy, 1, under
    its own premise (the earlier code stated the draw, which drew nothing)."""
    delta = sc.Stat(0.1)
    context = Context()
    law = sc.GradientLaw(16, sc.uniform_token_columns(32, 64, delta), 1.0, delta, 64.0, True, None, context=context)
    assert action_ratio(law, POLAR, BETAS) == 1.0
    assert context.stated == [LOOKUP_COLUMN_ACTION]


def test_lookup_action_weighs_the_selected_column_by_its_count():
    """A token lookup (uniform over V, Binomial(K, 1/V) counts c): SGD's column energy is c, so the column a use selects
    carries E c^2 / E c of it, A E c^2 / (K^2 / V) over the A active columns (earlier code: 1 at every K); a sign step's
    columns all have unit entries: 1."""
    vocab, k, delta = 32, 64, sc.Stat(0.1)
    law = sc.GradientLaw(64, sc.uniform_token_columns(vocab, k, delta), 1.0, delta, float(k), True, None)
    p = 1.0 / vocab
    active = vocab * (1 - (1 - p) ** k)
    expected = active * (k * p * (1 - p) + (k * p) ** 2) / (k * k * p)
    assert action_ratio(law, Identity(), BETAS) == pytest.approx(expected, rel=1e-12)
    assert expected > 1.25
    assert action_ratio(law, SIGN, BETAS) == 1.0


def _mlp_steps(optimizer):
    from tensor_engine import derive_for, parameterize
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _ratios_of
    graph = mlp(depth=2)
    derivation = derive_for(graph, optimizer)
    model = GraphModel(graph, derivation, parameterize(derivation, optimizer),
                       Shape({"in": 8, "hidden": 16, "out": 8}, _ratios_of({"width": 1.0}), {}))
    return sc.step_constants(model, optimizer, batch=4, betas=BETAS)


def test_polar_action_closes_on_graph_built_laws():
    """An MLP's matrix laws (K = 4 uses, coherences from the graph, inputs of rank K): the polar step's closed form,
    n / K, on every one with at least K rows and more than K inputs, without a draw."""
    from tensor_engine import MUON
    laws = [p.law for p in _mlp_steps(MUON).params.values() if p.law.matrix and p.law.x is not None]
    closed = [law for law in laws if law.rows >= law.uses and law.cols > law.uses]
    assert closed and all(law.coherence is not None for law in closed)
    for law in closed:
        context = Context()
        assert action_ratio(replace(law, context=context), POLAR, BETAS) == pytest.approx(law.cols / law.uses, rel=1e-12)
        assert context.stated == [INDEPENDENT_INPUT_COORDINATES]


def test_a_muon_model_wider_than_the_draw_composes_its_first_step_stating_the_isotropic_action(monkeypatch):
    """The quintic's action is drawn on K > 1 uses; a model whose matrices pass the draw's cap (here lowered under an
    MLP's) composes its first step with R = 1, stated, where the earlier draw refused the whole composition."""
    from tensor_engine import MUON
    monkeypatch.setattr(sc, "DRAWN_ENTRIES", 8)
    out = _mlp_steps(MUON)
    assert UNDRAWN_ACTION in out.stated
    assert {p.action_ratio for p in out.params.values() if p.law.matrix and p.law.uses > 1} == {1.0}


@pytest.mark.parametrize("relative", [LARS, LAMB], ids=["lars", "lamb"])
def test_a_weight_relative_action_is_its_inner_transforms_draw(relative):
    """R is scale-free and a draw has no weight, so the inner step is drawn; the wrapper's raised for want of one. The
    mean sends LAMB's sign step past its closed form to the draw."""
    wrapper = relative.transform
    law = replace(_law(16, 24, 4, 0.0), uses=4.0, mean=0.05)
    assert action_ratio(law, wrapper, BETAS) == sc.drawn_action(law, wrapper.inner, BETAS)


def test_a_one_use_step_on_a_declared_input_spectrum_reads_it():
    """One use on a Gaussian input of covariance eigenvalues s (mean 1): SGD's R = E|x|^4 / (E|x|^2 E x^2) =
    n + 2 mean(s^2), not the equal-variance n + 2; Sign's independent-coordinate form does not apply (the draw)."""
    n = 24
    s = np.zeros(n)
    s[:2] = n / 2
    for spectrum, expected in ((s, n + 2.0 * n / 2), (np.ones(n), n + 2.0)):
        context = Context()
        law = replace(_law(16, n, 1, 0.0, x=sc.Stat(1.0, spectrum=spectrum)), context=context)
        assert action_ratio(law, Identity(), BETAS) == pytest.approx(expected, rel=1e-12)
        assert context.stated == [GAUSSIAN_PROBE_INPUT]
    context = Context()
    law = replace(_law(16, n, 1, 0.0, x=sc.Stat(1.0, spectrum=s)), context=context)
    assert action_ratio(law, SIGN, BETAS) == sc.drawn_action(replace(law, context=None), SIGN, BETAS)
    assert context.stated == [sc.DRAWN_STEP]

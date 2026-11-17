"""`position_cov`: grouped position covariances, their algebra against dense matrices, the covariance ratio consumers
read, the cap, and the Mehler pair map (`constants.gaussian_pairs`) against closed forms and quadrature."""
import math

import numpy as np
import pytest

from tensor_engine import constants, position_cov
from tensor_engine.errors import DerivationError
from tensor_engine.position_cov import PositionCov, combine, hadamard


def _grouped():
    """Six positions in three cross groups (sizes 3, 2, 1), powers differing within a group too."""
    groups = np.array([0, 0, 1, 2, 0, 1])
    cross = np.array([[0.3, 0.1, -0.2], [0.1, 0.5, 0.05], [-0.2, 0.05, 2.0]])
    return PositionCov(groups, cross, np.array([1.0, 1.2, 0.8, 2.0, 1.0, 0.9]))


def _dense(seed, positions=6):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((positions, positions + 2))
    return a @ a.T / positions


def test_a_grouped_covariance_is_its_dense_matrix():
    """K_tu = cross[g_t, g_u] off the diagonal, each position's power on it."""
    k = _grouped().matrix()
    assert k[0, 4] == 0.3 and k[0, 2] == 0.1 and k[2, 5] == 0.5 and k[3, 3] == 2.0 and k[1, 1] == 1.2
    np.testing.assert_array_equal(k, k.T)


def test_homogeneous_groups_split_by_power_and_keep_the_matrix():
    """A pair map reads one power per group: groups split by power, a singleton's own entry its power."""
    h = _grouped().homogeneous()
    np.testing.assert_array_equal(h.matrix(), _grouped().matrix())
    for g in range(len(h.cross)):
        assert len(set(h.power[h.groups == g])) == 1
    single = np.flatnonzero(np.bincount(h.groups) == 1)
    np.testing.assert_array_equal(np.diag(h.cross)[single], [h.power[h.groups == g][0] for g in single])


def test_rms_and_rho_are_the_mean_power_and_the_covariance_ratio():
    """rho = Sum_{t != u} K_tu / ((T - 1) Sum_t K_tt): the uniform off-diagonal covariance rho rms^2 a consumer reads."""
    for cov in (_grouped(), PositionCov.from_matrix(_dense(0))):
        k = cov.matrix()
        assert cov.rms == pytest.approx(math.sqrt(np.trace(k) / len(k)), rel=1e-14)
        assert cov.rho == pytest.approx((k.sum() - np.trace(k)) / ((len(k) - 1) * np.trace(k)), rel=1e-13)


def test_one_position_reads_its_cross_entry_as_between_sequences():
    """At one position no pair is within a sequence: rho is cross / power (`step_constants`' one-position pass)."""
    assert PositionCov.exchangeable(1, 2.0, 0.25).rho == 0.25


@pytest.mark.parametrize("seed", range(3))
def test_combine_and_hadamard_refine_the_groups_and_match_the_dense_algebra(seed):
    """Sums and entrywise products over operands of different groupings: the common refinement, dense-exact."""
    a, b = _grouped(), PositionCov.from_matrix(_dense(seed))
    np.testing.assert_allclose(combine([(2.0, a), (0.5, b)]).matrix(), 2 * a.matrix() + 0.5 * b.matrix(), rtol=1e-14)
    np.testing.assert_allclose(hadamard(a, b, 3.0).matrix(), 3 * a.matrix() * b.matrix(), rtol=1e-14)
    exchangeable = PositionCov.exchangeable(6, 1.5, 0.2)
    joined = combine([(1.0, a), (1.0, exchangeable)])
    assert len(joined.cross) == 3                   # an exchangeable operand splits no group
    np.testing.assert_allclose(joined.matrix(), a.matrix() + exchangeable.matrix(), rtol=1e-14)


def test_operands_over_different_position_counts_are_refused():
    with pytest.raises(DerivationError, match="different position counts"):
        combine([(1.0, PositionCov.exchangeable(3, 1.0, 0.0)), (1.0, PositionCov.exchangeable(4, 1.0, 0.0))])


def test_from_matrix_keeps_the_groups_the_caller_derives():
    """Positions of equal keys are one group: their cross entry is read off two distinct members."""
    k = PositionCov.exchangeable(4, 1.0, 0.3).matrix()
    grouped = PositionCov.from_matrix(k, np.zeros(4))
    assert len(grouped.cross) == 1 and grouped.cross[0, 0] == pytest.approx(0.3) and (grouped.power == 1.0).all()


def test_a_covariance_past_the_cap_is_refused(monkeypatch):
    """No silent summary: more exchangeable groups than `MAX_GROUPS` raise."""
    monkeypatch.setattr(position_cov, "MAX_GROUPS", 4)
    PositionCov.from_matrix(_dense(0, 4))
    with pytest.raises(DerivationError, match="exceeds the cap of 4"):
        PositionCov.from_matrix(_dense(0, 5))


def test_an_exchangeable_covariance_reads_no_position_count():
    """Resized exactly when exchangeable; refused otherwise."""
    out = PositionCov.exchangeable(3, 2.0, 0.25).resized(7)
    assert out.positions == 7 and out.rms == 2.0 and out.rho == pytest.approx(0.25)
    with pytest.raises(DerivationError, match="read at 7"):
        _grouped().resized(7)


def test_uncorrelated_reads_only_distinct_positions():
    assert PositionCov.exchangeable(5, 2.0, 0.0).uncorrelated
    assert PositionCov.from_matrix(np.diag([1.0, 2.0, 3.0])).uncorrelated
    assert not PositionCov.exchangeable(5, 2.0, 0.1).uncorrelated
    assert PositionCov.exchangeable(1, 2.0, 0.5).uncorrelated      # one position: no pair within a sequence


def _relu_pair(a, b, r):
    """E relu(x) relu(y), x ~ N(0, a), y ~ N(0, b), correlation r: sqrt(a b) (sqrt(1 - r^2) + r (pi - acos r)) / 2 pi."""
    return np.sqrt(a * b) * (np.sqrt(1 - r * r) + r * (np.pi - np.arccos(r))) / (2 * np.pi)


def test_the_mehler_series_matches_relu_s_arc_cosine_kernel_at_unequal_powers():
    """Many distinct pairs (the series, not the direct quadrature): relu's closed form at unequal powers, |r| <= 0.9."""
    rng = np.random.default_rng(3)
    power = rng.uniform(0.2, 3.0, 40)
    r = np.clip(rng.uniform(-0.9, 0.9, (40, 40)), -0.9, 0.9)
    r = (r + r.T) / 2
    np.fill_diagonal(r, 1.0)
    cov = r * np.sqrt(np.outer(power, power))
    out = constants.gaussian_pairs("relu", constants.act_pairs("relu"), power, power, cov)
    np.testing.assert_allclose(out, _relu_pair(power[:, None], power[None, :], r), rtol=1e-8, atol=1e-12)


def test_relu_s_series_is_certified_to_its_edge_and_refused_past_it():
    """At |r| = 0.95 (unequal powers) the series' tail bound holds: within 1e-9 of the closed form; at 0.97 it no
    longer certifies and nothing else reads unequal powers: refused."""
    power = np.array([0.6, 1.4])
    for r, certified in ((0.95, True), (0.97, False)):
        cov = np.array([[power[0], r * np.sqrt(power.prod())], [r * np.sqrt(power.prod()), power[1]]])
        if certified:
            out = constants.gaussian_pairs("relu", constants.act_pairs("relu"), power, power, cov)
            assert out[0, 1] == pytest.approx(_relu_pair(power[0], power[1], r), rel=1e-9)
        else:
            with pytest.raises(DerivationError, match="past the certified Mehler series"):
                constants.gaussian_pairs("relu", constants.act_pairs("relu"), power, power, cov)


def test_the_mehler_series_matches_quadrature_for_a_smooth_activation():
    """gelu at unequal powers against the 2-D tensor-product rule (`gaussian_mean_vector`)."""
    power = np.array([0.4, 1.0, 2.5])
    cov = np.array([[0.4, 0.3, -0.5], [0.3, 1.0, 1.2], [-0.5, 1.2, 2.5]])
    reading = constants.act_pairs("gelu")
    out = constants.gaussian_pairs("gelu", reading, power, power, cov)
    f = reading[0]
    for t in range(3):
        for u in range(3):
            ref = constants.gaussian_mean_vector(lambda v: f(v[..., 0]) * f(v[..., 1]),
                                                 [[power[t], cov[t, u]], [cov[t, u], power[u]]])
            assert out[t, u] == pytest.approx(ref, rel=1e-10)


def test_few_equal_power_pairs_are_the_direct_quadrature():
    """At most `DIRECT_PAIRS` distinct equal-power pairs: `act_corr`'s 2-D quadrature times E f^2, exactly."""
    power = np.ones(4)
    cov = np.full((4, 4), 0.37) + 0.63 * np.eye(4)
    out = constants.gaussian_pairs("silu", constants.act_pairs("silu"), power, power, cov)
    assert out[0, 1] == constants.act_rms("silu", 1.0) ** 2 * constants.act_corr("silu", 1.0, 0.37)
    assert out[2, 2] == constants.act_rms("silu", 1.0) ** 2


def test_a_pair_past_the_series_and_the_direct_quadrature_is_refused():
    """relu near r = 1 at unequal powers: the series' tail is not certified and no direct rule reads unequal powers."""
    power = np.linspace(0.5, 1.5, 20)
    cov = 0.995 * np.sqrt(np.outer(power, power))
    np.fill_diagonal(cov, power)
    with pytest.raises(DerivationError, match="past the certified Mehler series"):
        constants.gaussian_pairs("relu", constants.act_pairs("relu"), power, power, cov)

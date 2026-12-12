"""Area Gaussian: the Gaussian conditioning trick (stage 1 of the Tensor Programs master theorem),
tensor_engine/claims/gaussian.py.

No engine rule computes from these claims (they have no exponent reading), so there is no rule-routing test. The
tests check the proved statements numerically, float64 on CPU, with the executed ops (`torch_ops.linear`, also
with ``transpose=True`` for W^T y):
  * the decomposition W = E(W X, W^T Y) + P_Y^⊥ W P_X^⊥ holds exactly, with Yang's formula for E;
  * E is the Gaussian conditional mean: it equals Cov(W, obs) Cov(obs)^+ obs computed from the iid covariance
    (exact linear algebra), and the residual's covariance completes it: Cov(E(obs)) + v P_Y^⊥ ⊗ P_X^⊥ = v I
    (so (obs, E(obs) + P_Y^⊥ W~ P_X^⊥) has the second moments of (obs, W), as the joint-law identity says);
  * Monte Carlo: the observations are uncorrelated with the remainder entries, a least-squares regression of W
    on the observations recovers E, and the rank-one observation has variance v κ² |x|².
"""
import math

import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.claims import (ADAPTIVE_GAUSSIAN, ADAPTIVE_MATRIX_GAUSSIAN,
                                  GAUSSIAN_CONDITIONING_ONE_SIDED, GAUSSIAN_CONDITIONING_PROJECTIONS,
                                  GAUSSIAN_CONDITIONING_RANK_ONE, GAUSSIAN_CONDITIONING_TWO_SIDED)
from tests import bands

D = torch.float64
MONTE_CARLO_FALSE_FAILURE_RATE = 1e-6


def _perp(x):
    """I - X (X^T X)^-1 X^T (`GaussianCond.perp`)."""
    return torch.eye(x.shape[0], dtype=D) - x @ torch.linalg.inv(x.T @ x) @ x.T


def _cond_mean(a, b, x, y):
    """Yang's E[W | W X = A, W^T Y = B] = A Gx^-1 X^T + Y Gy^-1 B^T - Y Gy^-1 Y^T A Gx^-1 X^T (the claim's
    `condMean`, with A the n x k matrix W X and B^T the l x m matrix Y^T W)."""
    gx, gy = torch.linalg.inv(x.T @ x), torch.linalg.inv(y.T @ y)
    return a @ gx @ x.T + y @ gy @ b.T - y @ gy @ y.T @ a @ gx @ x.T


def _setup(n=5, m=4, k=2, l=2, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(m, k, generator=gen, dtype=D)
    y = torch.randn(n, l, generator=gen, dtype=D)
    return gen, x, y


def _observe(w, x, y):
    """The observations through the executed op: columns W x_a and W^T y_c."""
    a = torch.stack([torch_ops.linear(x[:, i], w, 1, 1) for i in range(x.shape[1])], dim=-1)
    b = torch.stack([torch_ops.linear(y[:, c], w, 1, 1, transpose=True) for c in range(y.shape[1])], dim=-1)
    return a, b


def test_claims_registered_without_exponent_reading():
    for claim in (GAUSSIAN_CONDITIONING_ONE_SIDED, GAUSSIAN_CONDITIONING_TWO_SIDED,
                  GAUSSIAN_CONDITIONING_PROJECTIONS, GAUSSIAN_CONDITIONING_RANK_ONE,
                  ADAPTIVE_GAUSSIAN, ADAPTIVE_MATRIX_GAUSSIAN):
        assert claim.terms == () and claim.lean_scaling is None
        assert "IndepFun" in claim.lean_identity or "prod" in claim.lean_identity or "condDistrib" in claim.lean_identity
    assert "Ops.linearT 1 W" in GAUSSIAN_CONDITIONING_TWO_SIDED.lean_identity
    assert "Ops.linear 1 W" in GAUSSIAN_CONDITIONING_ONE_SIDED.lean_identity


def test_adaptive_claims_match_generated_statements_and_axiom_checks():
    from tensor_engine.claims import (AXIOMS_DIR, GENERATED_DIR, ADAPTIVE_GAUSSIAN,
                                      ADAPTIVE_MATRIX_GAUSSIAN, axioms_lean, generated_lean)

    assert (GENERATED_DIR / "Gaussian.lean").read_text(encoding="utf-8") == generated_lean("Gaussian")
    audit = (AXIOMS_DIR / "Gaussian.lean").read_text(encoding="utf-8")
    assert audit == axioms_lean("Gaussian")
    for claim in (ADAPTIVE_GAUSSIAN, ADAPTIVE_MATRIX_GAUSSIAN):
        assert claim.terms == () and claim.lean_scaling is None
        assert f"#print axioms Gaussian.AdaptiveQueries.{claim.name}" in audit.splitlines()


def test_decomposition_exact():
    """W = E(W X, W^T Y) + P_Y^⊥ W P_X^⊥ for every W (the two-sided claim's first conjunct; l = 0 is the
    one-sided one: W = (W X) Gx^-1 X^T + W P_X^⊥)."""
    gen, x, y = _setup()
    for _ in range(5):
        w = torch.randn(y.shape[0], x.shape[0], generator=gen, dtype=D)
        a, b = _observe(w, x, y)
        assert torch.allclose(a, w @ x, atol=1e-13) and torch.allclose(b, w.T @ y, atol=1e-13)
        recon = _cond_mean(a, b, x, y) + _perp(y) @ w @ _perp(x)
        assert torch.allclose(recon, w, atol=1e-12)
        one = a @ torch.linalg.inv(x.T @ x) @ x.T + w @ _perp(x)
        assert torch.allclose(one, w, atol=1e-12)


def _vec_maps(n, m, x, y):
    """Linear maps on vec(W) (row-major, entry (i, j) at i*m + j): obs = O vec(W), vec(E(obs)) = M vec(W),
    vec(P_Y^⊥ W P_X^⊥) = R vec(W)."""
    basis = torch.eye(n * m, dtype=D).reshape(n * m, n, m)
    obs, mean, res = [], [], []
    for e in basis:
        a, b = e @ x, e.T @ y
        obs.append(torch.cat([a.flatten(), b.flatten()]))
        mean.append(_cond_mean(a, b, x, y).flatten())
        res.append((_perp(y) @ e @ _perp(x)).flatten())
    return torch.stack(obs, 1), torch.stack(mean, 1), torch.stack(res, 1)


def test_yang_formula_is_the_gaussian_conditional_mean():
    """With Cov(vec W) = v I: the Gaussian conditional mean of W given obs is Cov(W, obs) Cov(obs)^+ obs =
    O^T (O O^T)^+ O vec(W) (pseudo-inverse: W X and W^T Y share Y^T W X, so obs is rank deficient). It equals
    Yang's E. And Cov(E(obs)) + v P_Y^⊥ ⊗ P_X^⊥ = v I: (obs, E(obs) + P_Y^⊥ W~ P_X^⊥) has the covariance of
    (obs, W)."""
    _, x, y = _setup()
    n, m = y.shape[0], x.shape[0]
    o, mean, res = _vec_maps(n, m, x, y)
    v = 0.7
    gauss_mean = (v * o.T) @ torch.linalg.pinv(v * o @ o.T) @ o
    assert torch.allclose(gauss_mean, mean, atol=1e-10)
    assert torch.allclose(v * mean @ mean.T + v * res @ res.T, v * torch.eye(n * m, dtype=D), atol=1e-10)
    # the residual is uncorrelated with the observations (Cov = v R O^T = 0), the content of independence
    assert torch.allclose(res @ o.T, torch.zeros(n * m, o.shape[0], dtype=D), atol=1e-10)
    # it is the Kronecker product of the two complement projections
    assert torch.allclose(res, torch.kron(_perp(y), _perp(x)), atol=1e-12)


def test_projection_form_exact():
    """gaussian_conditioning_projections: for symmetric idempotent P, Q, W = W P + Q W (I - P) + (I - Q) W (I - P)
    and the data (W P, Q W) are uncorrelated with (I - Q) W (I - P)."""
    _, x, y = _setup()
    n, m = y.shape[0], x.shape[0]
    p, q = torch.eye(m, dtype=D) - _perp(x), torch.eye(n, dtype=D) - _perp(y)
    basis = torch.eye(n * m, dtype=D).reshape(n * m, n, m)
    data = torch.stack([torch.cat([(e @ p).flatten(), (q @ e).flatten()]) for e in basis], 1)
    rest = torch.stack([((torch.eye(n, dtype=D) - q) @ e @ (torch.eye(m, dtype=D) - p)).flatten() for e in basis], 1)
    assert torch.allclose(rest @ data.T, torch.zeros(n * m, data.shape[0], dtype=D), atol=1e-12)
    for e in basis:
        recon = e @ p + q @ e @ (torch.eye(m, dtype=D) - p) + (torch.eye(n, dtype=D) - q) @ e @ (torch.eye(m, dtype=D) - p)
        assert torch.allclose(recon, e, atol=1e-12)


def _normal_threshold(comparisons):
    """Two-sided normal Bonferroni threshold targeting the approximate test-wide rate."""
    tail = MONTE_CARLO_FALSE_FAILURE_RATE / (2 * comparisons)
    return torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(1 - tail, dtype=D)).item()


def _check_monte_carlo_conditioning(cond_mean):
    """Sampled W with iid N(0, v) entries: (1) every observation entry is uncorrelated with every entry of
    P_Y^⊥ W P_X^⊥ (one-sided too: W x_a vs W P_X^⊥); (2) least-squares regression of W's entries on the
    observations agrees with Yang's E on a spanning set, up to Monte Carlo error."""
    gen, x, y = _setup(n=4, m=3, k=2, l=1, seed=1)
    n, m = y.shape[0], x.shape[0]
    v, samples = 1.7, 200_000
    w = torch.randn(samples, n, m, generator=gen, dtype=D) * math.sqrt(v)
    # the batched products are the executed ops, sample by sample
    for s in range(3):
        a_s, b_s = _observe(w[s], x, y)
        assert torch.allclose(a_s, w[s] @ x, atol=1e-13) and torch.allclose(b_s, w[s].T @ y, atol=1e-13)
    a, b = w @ x, w.transpose(1, 2) @ y
    obs = torch.cat([a.flatten(1), b.flatten(1)], 1)
    res2 = (_perp(y) @ w @ _perp(x)).flatten(1)
    res1 = (w @ _perp(x)).flatten(1)
    o, _, res_map2 = _vec_maps(n, m, x, y)
    basis = torch.eye(n * m, dtype=D).reshape(n * m, n, m)
    res_map1 = torch.stack([(e @ _perp(x)).flatten() for e in basis], 1)
    # Under the null the centered covariance estimator has SE
    # sqrt(Var(X) Var(Y) (N - 1)) / N.  Bonferroni plus a normal
    # approximation targets an approximate test-wide false-failure rate of 10^-6.
    u, _, vh = torch.linalg.svd(o, full_matrices=False)
    rank = int(torch.linalg.matrix_rank(o).item())
    comparisons = obs.shape[1] * res2.shape[1] + a.numel() // samples * res1.shape[1] + rank * n * m
    z = _normal_threshold(comparisons)
    centered_factor = math.sqrt(samples - 1) / samples
    obs_sd = (v * torch.diagonal(o @ o.T)).sqrt()
    a_sd = obs_sd[:a.numel() // samples]
    res2_sd = (v * torch.diagonal(res_map2 @ res_map2.T)).sqrt()
    res1_sd = (v * torch.diagonal(res_map1 @ res_map1.T)).sqrt()
    cross2 = (obs - obs.mean(0)).T @ (res2 - res2.mean(0)) / samples
    cross1 = (a.flatten(1) - a.flatten(1).mean(0)).T @ (res1 - res1.mean(0)) / samples
    threshold2 = z * centered_factor * obs_sd[:, None] * res2_sd[None, :]
    threshold1 = z * centered_factor * a_sd[:, None] * res1_sd[None, :]
    assert torch.all(cross2.abs() < threshold2), "two-sided residual covariance"
    assert torch.all(cross1.abs() < threshold1), "one-sided residual covariance"
    # Regress on independent observation coordinates; prediction SE is sqrt(v diag(R R^T) leverage).
    features = obs @ u[:, :rank]
    coef = torch.linalg.lstsq(features, w.flatten(1), rcond=None).solution
    # Right singular vectors map to a spanning set of the observation space.
    test_features = vh[:rank] @ o.T @ u[:, :rank]
    fitted = test_features @ coef
    exact = torch.stack([cond_mean(*_observe(e.reshape(n, m), x, y), x, y).flatten()
                         for e in vh[:rank]])
    leverage = (test_features * torch.linalg.solve(features.T @ features, test_features.T).T).sum(1)
    prediction_se = leverage[:, None].sqrt() * res2_sd[None, :]
    assert torch.all((fitted - exact).abs() < z * prediction_se), "conditional mean regression"



def test_monte_carlo_conditioning():
    """Bonferroni thresholds targeting an approximate test-wide false-failure rate of 10^-6."""
    _check_monte_carlo_conditioning(_cond_mean)


@pytest.mark.parametrize("corruption", ["overlap", "coordinate"])
def test_monte_carlo_conditioning_detects_corrupted_formula(corruption):
    """The spanning check rejects overlap and single-coordinate coefficient errors."""
    def corrupted_mean(a, b, x, y):
        if corruption == "coordinate":
            return _cond_mean(a, b, x, y) + 0.5 * a[0, 1]
        return a @ torch.linalg.inv(x.T @ x) @ x.T + y @ torch.linalg.inv(y.T @ y) @ b.T

    with pytest.raises(AssertionError, match="conditional mean regression"):
        _check_monte_carlo_conditioning(corrupted_mean)


def test_monte_carlo_rank_one():
    """gaussian_conditioning_rank_one: the coordinates of linear(κ) W x are iid N(0, v κ² |x|²) and uncorrelated
    with W (I - x x^T / |x|²)."""
    gen = torch.Generator().manual_seed(2)
    n, m, v, kappa, samples = 3, 4, 0.5, 1.3, 400_000
    x = torch.randn(m, generator=gen, dtype=D)
    w = torch.randn(samples, n, m, generator=gen, dtype=D) * math.sqrt(v)
    h = (w @ x) * kappa
    for s in range(3):
        assert torch.allclose(torch_ops.linear(x, w[s], 1, 1, factor=kappa), h[s], atol=1e-14)
    var = v * kappa ** 2 * x.pow(2).sum().item()
    assert torch.allclose(h.var(0), torch.full((n,), var, dtype=D), rtol=bands.second_moment_rel(samples, 3, tests=n))
    cov_h = torch.cov(h.T)
    assert (cov_h - torch.diag(torch.diagonal(cov_h))).abs().max().item() < 0.02 * var
    perp = torch.eye(m, dtype=D) - torch.outer(x, x) / x.pow(2).sum()
    rest = (w @ perp).flatten(1)
    cross = (h - h.mean(0)).T @ (rest - rest.mean(0)) / samples
    assert cross.abs().max().item() < 6 * math.sqrt(var * v) / math.sqrt(samples)

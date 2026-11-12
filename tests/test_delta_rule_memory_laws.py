"""Refereed memory laws of the erasing scan, checked on the shipped `torch_ops.delta_rule` (and, for the recursion, on
`DeltaRule.predict`).

The erasing response R_T = sum_s P_{T:s+1} u_s (unit keys u, theta = beta ||k||^2, h = theta (2 - theta)) is read from
the scan as S_T = theta R_T, with unit values and one query per basis vector. Monte-Carlo means are compared with the
exact formula at |mean - exact| <= Z standard errors of the sample's own mean (fixed seeds); deterministic cases at
the float64 roundoff of the scan.
"""
import math
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import Graph
from tensor_engine.primitives.delta_rule import DeltaRule
from tensor_engine.torch_ops import delta_rule

Z = 5.0                    # two-sided level 6e-7 per check
EPS = torch.finfo(torch.float64).eps


def h_of(theta):
    return theta * (2 - theta)


def sphere(gen, *shape):
    x = torch.randn(*shape, generator=gen, dtype=torch.float64)
    return x / x.norm(dim=-1, keepdim=True)


def response_sq(keys, theta, decay=None, values=None, scale=1.0):
    """||R_T||^2 per draw of keys (B, T, n) (rows of norm ``scale``), values (B, T), decay None / (B, T) / (B, T, n)."""
    B, T, n = keys.shape
    k = keys.repeat_interleave(n, 0).unsqueeze(2) * scale
    q = torch.zeros(B * n, T, 1, n, dtype=torch.float64)
    q[:, -1, 0] = torch.eye(n, dtype=torch.float64).repeat(B, 1)
    v = torch.ones(B * n, T, 1, 1, dtype=torch.float64) if values is None else values.repeat_interleave(n, 0)[
        ..., None, None]
    beta = torch.full((B * n, T, 1), theta / scale ** 2, dtype=torch.float64)
    a = None
    if decay is not None:
        a = decay.repeat_interleave(n, 0)
        a = a.unsqueeze(2)
    out = delta_rule(q, k, v, a, beta, erase=True)[:, -1, 0, 0].reshape(B, n)
    return ((out * scale / theta) ** 2).sum(-1)


def within(sample, exact):
    """The sample mean is within Z standard errors of ``exact``; returns (mean, tolerance)."""
    mean, tol = sample.mean().item(), Z * sample.std().item() / math.sqrt(len(sample))
    assert abs(mean - exact) <= tol, (mean, exact, tol)
    assert tol <= 0.1 * exact, "the sample is too small to test the formula"
    return mean, tol


def roundoff(T, n):
    return 1e3 * T * n * EPS


# ----- a. iid isotropic keys, no decay ----------------------------------------------------------------------------
@pytest.mark.parametrize("n,theta,T,scale", [(3, 1.5, 10, 1.0), (6, 0.7, 25, 1.0), (4, 1.9, 30, 1.0),
                                             (8, 1.0, 20, 1.0), (5, 0.8, 15, 2.5)])
def test_a_iid_isotropic_keys_energy_is_the_finite_rank_law(n, theta, T, scale):
    gen = torch.Generator().manual_seed(1)
    energy = response_sq(sphere(gen, 3000, T, n), theta, scale=scale)
    h = h_of(theta)
    within(energy, n / h * (1 - (1 - h / n) ** T))


# ----- b. scalar decay --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,theta,T,rho", [(4, 1.5, 30, 0.9), (6, 0.6, 40, 0.97), (3, 1.0, 20, 0.5), (4, 1.2, 15, 1.0)])
def test_b_scalar_decay_energy_is_the_geometric_law(n, theta, T, rho):
    gen = torch.Generator().manual_seed(2)
    decay = torch.full((3000, T), rho, dtype=torch.float64)
    energy = response_sq(sphere(gen, 3000, T, n), theta, decay=decay)
    gamma = rho ** 2 * (1 - h_of(theta) / n)
    within(energy, (1 - gamma ** T) / (1 - gamma))


# ----- c. the engine's init recursion -----------------------------------------------------------------------------
def predicted_power(dk, theta, rho, T):
    """`DeltaRule.predict`'s output RMS for unit keys (entry RMS dk^-1/2), fixed beta = theta, scalar decay rho."""
    g = Graph()
    heads, d_k, d_v = g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
    q, k, v = (g.input(name, (heads, dim)) for name, dim in (("q", d_k), ("k", d_k), ("v", d_v)))
    out = g.delta_rule(q, k, v, g.input("a", (heads,)), g.input("b", (heads,)), "o", erase=True)
    ctx = SimpleNamespace(numel=lambda dims: dk, seq_len=T)
    stats = {"q": (1.0, 0.0), "k": (dk ** -0.5, 0.0), "v": (1.0, 0.0), "beta": (theta, 1.0), "decay": (rho, 1.0)}
    rms, _ = DeltaRule().predict(out.producer, [stats[s] for s in out.producer.attrs["slots"]], ctx)
    return (rms / theta) ** 2           # q = v = 1: rms = theta sqrt(mean_t sigma_t)


@pytest.mark.parametrize("dk,theta,rho", [(4, 1.5, 0.9), (16, 0.6, 0.97), (8, 1.9, 0.8), (5, 1.0, 1.0)])
def test_c_engine_recursion_is_the_geometric_law(dk, theta, rho):
    gamma = rho ** 2 * (1 - h_of(theta) / dk)
    mean_sigma = {T: predicted_power(dk, theta, rho, T) for T in range(1, 13)}
    sigma = {T: T * mean_sigma[T] - (T - 1) * mean_sigma[T - 1] if T > 1 else mean_sigma[1] for T in mean_sigma}
    assert sigma[2] - sigma[1] == pytest.approx(gamma, rel=1e-12)           # g = sigma_2 - 1
    for T, value in sigma.items():
        assert value == pytest.approx((1 - gamma ** T) / (1 - gamma), rel=1e-9)


# ----- d. deterministic counterexamples ---------------------------------------------------------------------------
@pytest.mark.parametrize("theta", [0.3, 1.0, 1.7])
def test_d_orthonormal_keys_give_response_energy_T(theta):
    n, T = 8, 6
    keys = torch.eye(n, dtype=torch.float64)[:T].unsqueeze(0)
    assert response_sq(keys, theta).item() == pytest.approx(T, rel=roundoff(T, n))


@pytest.mark.parametrize("theta,T", [(0.3, 12), (1.0, 5), (1.7, 9)])
def test_d_identical_keys_give_the_geometric_response(theta, T):
    n = 4
    keys = torch.eye(n, dtype=torch.float64)[:1].expand(1, T, n)
    exact = abs(1 - (1 - theta) ** T) / theta
    assert response_sq(keys, theta).item() ** 0.5 == pytest.approx(exact, rel=roundoff(T, n))


# ----- e. rank-one fair signs -------------------------------------------------------------------------------------
@pytest.mark.parametrize("theta", [0.5, 1.0, 1.5, 1.9])
def test_e_rank_one_fair_signs_are_one_over_h(theta):
    T, B, n = 80, 40000, 1
    gen = torch.Generator().manual_seed(3)
    keys = torch.eye(n, dtype=torch.float64)[:1].expand(B, T, n)
    signs = torch.randint(0, 2, (B, T), generator=gen).to(torch.float64) * 2 - 1
    energy = response_sq(keys, theta, values=signs)
    h = h_of(theta)
    within(energy, (1 - (1 - theta) ** (2 * T)) / h)
    assert (1 - theta) ** (2 * T) < 1e-3


def test_e_one_over_h_is_order_one_over_theta_only_up_to_one():
    thetas = torch.linspace(0.01, 1.0, 100, dtype=torch.float64)
    ratio = (1 / h_of(thetas)) / (1 / thetas)                        # = 1 / (2 - theta)
    assert ratio.min() >= 0.5 and ratio.max() <= 1.0 + 1e-12
    near_two = (1 / h_of(1.999)) / (1 / 1.999)
    assert near_two > 500 and 1 / 1.999 < 1


# ----- f. per-channel decay does not follow the isotropic rank law -------------------------------------------------
def test_f_channel_decay_breaks_the_isotropic_rank_law():
    n, T, B, theta = 4, 60, 16000, 1.0
    gen = torch.Generator().manual_seed(4)
    rho = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    decay = rho.expand(B, T, n)
    energy = response_sq(sphere(gen, B, T, n), theta, decay=decay)
    gamma = (rho ** 2).mean().item() * (1 - h_of(theta) / n)
    isotropic = (1 - gamma ** T) / (1 - gamma)
    mean, tol = energy.mean().item(), Z * energy.std().item() / math.sqrt(B)
    assert abs(mean - isotropic) > Z * tol, (mean, isotropic, tol)
    assert mean > isotropic          # the retained channels hold the undamped law's growth


# ----- g, h. the init read scale ----------------------------------------------------------------------------------
def overlap_sq(x):
    """C_sr = x_s . x_r / d over the last two dims, squared (rows of norm sqrt(d))."""
    return (x @ x.transpose(-1, -2) / x.shape[-1]) ** 2


def test_g_vocabulary_model_mean_read_scale():
    d, V, T, B = 12, 20, 8, 20000
    gen = torch.Generator().manual_seed(5)
    p = 1 / torch.arange(1, V + 1, dtype=torch.float64)
    p = p / p.sum()
    pi = (p ** 2).sum().item()
    w = torch.tensor([1, 2, 3, 1, 2, 3, 1, 2], dtype=torch.float64)
    table = sphere(gen, B, V, d) * math.sqrt(d)
    ids = torch.multinomial(p, B * T, replacement=True, generator=gen).reshape(B, T)
    x = torch.gather(table, 1, ids[..., None].expand(B, T, d))
    Q = torch.einsum("s,bsr,r->b", w, overlap_sq(x), w)
    H1, H2 = w.sum().item(), (w ** 2).sum().item()
    f = pi + (1 - pi) / d
    within(Q, H2 + f * (H1 ** 2 - H2))


def test_h_crossover_bound_and_overlap_sandwich():
    d, r, tau, T, B = 16, 3, 1.0, 6, 40000
    gen = torch.Generator().manual_seed(6)
    A = torch.linalg.qr(torch.randn(d, r, generator=gen, dtype=torch.float64))[0]

    def directions(*shape):
        x = torch.randn(*shape, r, generator=gen, dtype=torch.float64) @ A.T + tau * sphere(gen, *shape, d)
        return x / x.norm(dim=-1, keepdim=True) * math.sqrt(d)

    w = torch.tensor([1, 2, 3, 1, 2, 3], dtype=torch.float64)
    H1, H2 = w.sum().item(), (w ** 2).sum().item()
    Q = torch.einsum("s,bsr,r->b", w, overlap_sq(directions(B, T)), w)
    z, z2 = (torch.randn(B, r, generator=gen, dtype=torch.float64) for _ in range(2))
    m = ((z * z2).sum(-1) ** 2 / ((z.square().sum(-1) + tau ** 2) * (z2.square().sum(-1) + tau ** 2)))
    m_mean, m_tol = m.mean().item(), Z * m.std().item() / math.sqrt(B)
    mu, mu_tol = Q.mean().item(), Z * Q.std().item() / math.sqrt(B)
    c = lambda mt: max(H2, H1 ** 2 * (mt + 1 / d))
    assert mu + mu_tol >= c(m_mean - m_tol) / 5
    assert mu - mu_tol <= 2 * c(m_mean + m_tol)
    pair = overlap_sq(directions(B, 2))[:, 0, 1]
    f, f_tol = pair.mean().item(), Z * pair.std().item() / math.sqrt(B)
    assert f + f_tol >= (m_mean - m_tol + 1 / d) / 5
    assert f - f_tol <= m_mean + m_tol + 1 / d

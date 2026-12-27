"""Refereed memory laws of the erasing scan, checked on the shipped `torch_ops.delta_rule` (and, for the recursion, on
`DeltaRule.predict`).

The erasing response R_T = sum_s P_{T:s+1} u_s (unit keys u, theta = beta ||k||^2, h = theta (2 - theta)) is read from
the scan as S_T = theta R_T, with unit values and one query per basis vector, using read-only steps after the final write.
Monte-Carlo means are compared with the exact formula within `bands.mean` (fixed seeds); deterministic cases at the
float64 roundoff of the scan.
"""
import math
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import Graph
from tensor_engine.primitives.delta_rule import DeltaRule
from tensor_engine.torch_ops import delta_rule
from tests import bands

EPS = torch.finfo(torch.float64).eps


def h_of(theta):
    return theta * (2 - theta)


def sphere(gen, *shape):
    x = torch.randn(*shape, generator=gen, dtype=torch.float64)
    return x / x.norm(dim=-1, keepdim=True)


def _basis_reads(keys, basis, theta, decay=None, values=None, scale=1.0):
    """Read the terminal scan state in every basis direction, with zero writes and unit decay after T."""
    B, T, n = keys.shape
    length = T + basis.shape[-2] - 1
    q = keys.new_zeros((B, length, 1, n))
    q[:, T - 1:, 0] = basis
    k = torch.zeros_like(q)
    k[:, :T, 0] = keys * scale
    v = keys.new_ones((B, length, 1, 1))
    if values is not None:
        v[:, :T, 0, 0] = values
    beta = keys.new_zeros((B, length, 1))
    beta[:, :T, 0] = theta / scale ** 2
    a = None
    if decay is not None:
        a = decay.new_ones((B, length, 1, *decay.shape[2:]))
        a[:, :T, 0] = decay
    return delta_rule(q, k, v, a, beta, erase=True)[:, T - 1:, 0, 0]


def response_sq(keys, theta, decay=None, values=None, scale=1.0):
    """||R_T||^2 for unit keys (B, T, n) run at norm ``scale``, values (B, T), and scalar or per-channel decay."""
    basis = torch.eye(keys.shape[-1], dtype=keys.dtype)
    energies = []
    for start in range(0, len(keys), 1000):
        batch = slice(start, start + 1000)
        out = _basis_reads(keys[batch], basis, theta, None if decay is None else decay[batch],
                           None if values is None else values[batch], scale)
        energies.append(((out * scale / theta) ** 2).sum(-1))
    return torch.cat(energies)


def within(sample, exact, tests=1):
    """The sample mean is within its band of ``exact``; returns (mean, tolerance)."""
    mean, tol = sample.mean().item(), bands.mean(sample, tests)
    assert abs(mean - exact) <= tol, (mean, exact, tol)
    assert tol <= 0.03 * exact, "the sample is too small to test the formula"
    return mean, tol


def roundoff(T, n):
    return 1e3 * T * n * EPS


# ----- a. iid isotropic keys, no decay ----------------------------------------------------------------------------
@pytest.mark.parametrize("n,theta,T,scale", [(3, 1.5, 10, 1.0), (6, 0.7, 25, 1.0), (4, 1.9, 30, 1.0),
                                             (8, 1.0, 20, 1.0), (5, 0.8, 15, 2.5)])
def test_a_iid_isotropic_keys_energy_is_the_finite_rank_law(n, theta, T, scale):
    gen = torch.Generator().manual_seed(1)
    energy = response_sq(sphere(gen, 40000, T, n), theta, scale=scale)
    h = h_of(theta)
    within(energy, n / h * (1 - (1 - h / n) ** T))


# ----- b. scalar decay --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,theta,T,rho", [(4, 1.5, 30, 0.9), (6, 0.6, 40, 0.97), (3, 1.0, 20, 0.5), (4, 1.2, 15, 1.0)])
def test_b_scalar_decay_energy_is_the_geometric_law(n, theta, T, rho):
    gen = torch.Generator().manual_seed(2)
    decay = torch.full((40000, T), rho, dtype=torch.float64)
    energy = response_sq(sphere(gen, 40000, T, n), theta, decay=decay)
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
    """The fixed-key scan is linear in the signs. Nonconstant Hadamard columns have zero mean and identity
    second moment, so the squared response integrates exactly at every theta, down to scan roundoff."""
    from scipy.linalg import hadamard
    T = 80
    signs = torch.as_tensor(hadamard(1 << T.bit_length())[:, 1:T + 1], dtype=torch.float64)
    keys = torch.ones(len(signs), T, 1, dtype=torch.float64)
    mean = response_sq(keys, theta, values=signs).mean().item()
    h = h_of(theta)
    exact = (1 - (1 - theta) ** (2 * T)) / h
    tol = roundoff(T, 1) * exact
    assert abs(mean - exact) <= tol
    assert (1 - theta) ** (2 * T) < 1e-3
    assert (mean > 1 / theta + tol) == (theta > 1)      # the executed scale 1 / h exceeds 1 / theta by 1 / (2 - theta)


# ----- f. per-channel decay does not follow the isotropic rank law -------------------------------------------------
def test_f_channel_decay_breaks_the_isotropic_rank_law():
    """The comparison is the law `DeltaRule.predict` reads for every channel (one E[alpha^2], gamma above)."""
    n, T, B, theta = 4, 60, 16000, 1.0
    gen = torch.Generator().manual_seed(4)
    rho = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    decay = rho.expand(B, T, n)
    energy = response_sq(sphere(gen, B, T, n), theta, decay=decay)
    gamma = (rho ** 2).mean().item() * (1 - h_of(theta) / n)
    isotropic = (1 - gamma ** T) / (1 - gamma)
    mean, tol = energy.mean().item(), bands.mean(energy)
    assert abs(mean - isotropic) > tol, (mean, isotropic, tol)
    assert mean > isotropic          # the retained channels hold the undamped law's growth


# ----- g, h. the init read scale ----------------------------------------------------------------------------------
N_KEY, BETA, SIGMAS = 4, 0.6, (1.3, 0.8, 1.7)      # key / query width, beta, sigma_q, sigma_k, sigma_v


def read_sq(directions, w, B, gen, chunk=25000):
    """Squared read u^T o_T of the shipped non-erasing scan, per draw: o_T = beta sum_s w_s (q_T.k_s) v_s with q, k, v
    Gaussian projections of the rows x_s of ``directions(n)`` (norm sqrt(d)); the decay a_t = w_{t-1} / w_t gives
    the weights w_s (w_T = 1)."""
    T = len(w)
    a = torch.ones(T, dtype=torch.float64)
    a[1:] = w[:-1] / w[1:]
    reads = []
    for _ in range(B // chunk):
        x = directions(chunk)
        d = x.shape[-1]
        wq, wk = (torch.randn(chunk, N_KEY, d, generator=gen, dtype=torch.float64) * s / math.sqrt(d)
                  for s in SIGMAS[:2])
        wv = torch.randn(chunk, 1, d, generator=gen, dtype=torch.float64) * SIGMAS[2] / math.sqrt(d)
        q, k, v = (torch.einsum("bmd,btd->btm", m, x).unsqueeze(2) for m in (wq, wk, wv))
        beta = torch.full((chunk, T, 1), BETA, dtype=torch.float64)
        decay = a.expand(chunk, T).unsqueeze(-1)
        reads.append(delta_rule(q, k, v, decay, beta, erase=False)[:, -1, 0, 0] ** 2)
    return torch.cat(reads)


def overlap_sq(x):
    """C_sr = x_s . x_r / d over the last two dims, squared (rows of norm sqrt(d))."""
    return (x @ x.transpose(-1, -2) / x.shape[-1]) ** 2


def read_scale(mu):
    """P52's averaged read: E (u^T o)^2 = beta^2 sigma_q^2 sigma_k^2 sigma_v^2 n mu."""
    return BETA ** 2 * math.prod(s ** 2 for s in SIGMAS) * N_KEY * mu


def test_g_vocabulary_model_mean_read_scale():
    """The shipped scan's mean square read, over table, ids and projections, is the vocabulary model's n mu."""
    d, V, B = 12, 20, 400000
    gen = torch.Generator().manual_seed(5)
    p = 1 / torch.arange(1, V + 1, dtype=torch.float64)
    p = p / p.sum()
    pi = (p ** 2).sum().item()
    w = torch.tensor([3, 1, 2, 3, 1, 2, 3, 1], dtype=torch.float64)
    H1, H2 = w.sum().item(), (w ** 2).sum().item()

    def directions(n):
        table = sphere(gen, n, V, d) * math.sqrt(d)
        ids = torch.multinomial(p, n * len(w), replacement=True, generator=gen).reshape(n, -1)
        return torch.gather(table, 1, ids[..., None].expand(n, len(w), d))

    f = pi + (1 - pi) / d
    within(read_sq(directions, w, B, gen), read_scale(H2 + f * (H1 ** 2 - H2)))


def test_h_crossover_bound_and_overlap_sandwich():
    """On the shipped scan: mu lies in P52's [1/5, 2] x max{H2, H1^2 (m + 1/d)} (d >= 9), the interval excludes both
    the CLT reading mu = H2 and the coherent reading H1^2 here, and mu = H2 + f (H1^2 - H2) at the measured f."""
    d, r, tau, T, B = 16, 3, 1.0, 40, 400000
    gen = torch.Generator().manual_seed(6)
    A = torch.linalg.qr(torch.randn(d, r, generator=gen, dtype=torch.float64))[0]

    def directions(*shape):
        x = torch.randn(*shape, r, generator=gen, dtype=torch.float64) @ A.T + tau * sphere(gen, *shape, d)
        return x / x.norm(dim=-1, keepdim=True) * math.sqrt(d)

    w = torch.tensor([2, 1] * (T // 2), dtype=torch.float64)
    H1, H2 = w.sum().item(), (w ** 2).sum().item()
    z, z2 = (torch.randn(B, r, generator=gen, dtype=torch.float64) for _ in range(2))
    m = ((z * z2).sum(-1) ** 2 / ((z.square().sum(-1) + tau ** 2) * (z2.square().sum(-1) + tau ** 2)))
    m_mean, m_tol = m.mean().item(), bands.mean(m, tests=3)
    scale = read_scale(1.0)
    reads = read_sq(lambda n: directions(n, T), w, B, gen)
    mu, mu_tol = reads.mean().item() / scale, bands.mean(reads, tests=3) / scale
    c = lambda mt: max(H2, H1 ** 2 * (mt + 1 / d))
    lo, hi = c(m_mean - m_tol) / 5, 2 * c(m_mean + m_tol)
    assert lo <= mu - mu_tol and mu + mu_tol <= hi, (lo, mu, hi)
    assert H2 < lo and hi < H1 ** 2, "the interval cannot tell the CLT or the coherent reading from the crossover"
    pair = overlap_sq(directions(B, 2))[:, 0, 1]
    f, f_tol = pair.mean().item(), bands.mean(pair, tests=3)
    assert abs(mu - (H2 + f * (H1 ** 2 - H2))) <= math.hypot(f_tol * (H1 ** 2 - H2), mu_tol)


# ----- i. keys of a fixed rank: the horizon is the rank's, not dk's ------------------------------------------------
RANK, T_RANK, DRAWS, CHUNK = 4, 128, 4500, 500
RANK_TOL = 0.04     # the least band of the mean over r / h at DRAWS (||R||^2 has relative std 0.4-0.5)


def span_energy(maps, theta, gen):
    """||R_T||^2 per draw for keys u_t = M z_t / |M z_t| (z_t ~ N(0, I_r) i.i.d., M (B, dk, r) fixed per draw), read
    by an orthonormal basis of M's columns, which holds R_T; and the lower bound sigma_min^2 / (r sigma_max^2) on the
    keys' second moment's smallest eigenvalue on that span."""
    B, _, r = maps.shape
    u = torch.einsum("bkr,btr->btk", maps, torch.randn(B, T_RANK, r, generator=gen, dtype=torch.float64))
    u = u / u.norm(dim=-1, keepdim=True)
    basis = torch.linalg.qr(maps)[0].transpose(1, 2)
    out = _basis_reads(u, basis, theta)
    s = torch.linalg.svdvals(maps)
    return (out / theta).square().sum(-1), s[:, -1] ** 2 / (r * s[:, 0] ** 2)


def drawn(dk, r, theta, gen, isotropic, draws=DRAWS):
    """`span_energy` over ``draws`` maps: Haar (isotropic on a random r-dim span) or Gaussian (a map of a fixed-size
    isotropic input)."""
    parts, chunk = [], min(CHUNK, draws)
    for _ in range(draws // chunk):
        maps = torch.randn(chunk, dk, r, generator=gen, dtype=torch.float64)
        parts.append(span_energy(torch.linalg.qr(maps)[0] if isotropic else maps, theta, gen))
    return (torch.cat(x) for x in zip(*parts))


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("theta", [1.0, 0.6])
@pytest.mark.parametrize("dk", [16, 64])
def test_i_fixed_rank_keys_hold_the_rank_law_at_every_dk(dk, theta, seed):
    """P54 Thm 10: centred i.i.d. keys of second-moment rank r hold E||R_T||^2 -> r / h whatever dk. Keys isotropic on
    a random r-dim span follow (26) exactly; keys mapped from a fixed-size Gaussian input by a Gaussian map (a key
    projection of a fixed-size input) lie in [(r / h)(1 - E(1 - h lam_-)^T), r / h] (25)."""
    gen = torch.Generator().manual_seed(100 * seed + dk)
    h = h_of(theta)
    for isotropic in (True, False):
        energy, floor = drawn(dk, RANK, theta, gen, isotropic)
        mean, tol = energy.mean().item(), bands.mean(energy, tests=2)
        assert tol <= RANK_TOL * RANK / h, "the sample is too small to test the law"
        if isotropic:
            exact = RANK / h * (1 - (1 - h / RANK) ** T_RANK)
            assert abs(mean - exact) <= tol, (mean, exact, tol)
        else:
            tail = RANK / h * ((1 - h * floor) ** T_RANK).mean().item()
            assert tail <= tol, "T is too short: the bound's slack exceeds the sampling error"
            assert RANK / h - tail - tol <= mean <= RANK / h + tol, (mean, RANK / h, tail, tol)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("dk", [16, 64])
def test_i_full_rank_keys_fail_the_rank_law(dk, seed):
    """Negative control: the same statistic on full-rank isotropic keys (r = dk, read over all of R^dk) rejects the
    rank-4 law at the same T."""
    gen = torch.Generator().manual_seed(200 * seed + dk)
    energy, _ = drawn(dk, dk, 1.0, gen, True, draws=100)
    mean, tol = energy.mean().item(), bands.mean(energy)
    assert abs(mean - RANK * (1 - (1 - 1 / RANK) ** T_RANK)) > tol, (mean, tol)

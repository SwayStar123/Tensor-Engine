"""`assumptions.HEAD_AVERAGED_SCORES` against P43 (external derivation P43): over H heads of a
fixed head dimension d the engine's exponents read scores and shares as head averages, which converge, while no bound
uniform over heads holds. Executed through the shipped ops (`torch_ops.contract` at the factor d^-1/2, `causal_softmax`,
`attend`) on the exact init law of the projected queries / keys / values given the tokens (iid N(0, 1) per head and
coordinate, independent across positions for orthogonal tokens, equal for identical ones). A maximum over H iid heads
is checked against its exact law: its CDF value (1 - p(max))^H, p the exact one-head tail, lies within the two tails its
test's family allots it (`_allotted`); the head mean square likewise against its exact law (`_mean_square_cdf`)."""
from __future__ import annotations

import functools
import math

import pytest
import torch
from scipy import integrate
from scipy.special import gamma, roots_genlaguerre

from tensor_engine import ADAM, derive_for, torch_ops
from tensor_engine.assumptions import HEAD_AVERAGED_SCORES
from tensor_engine.model_zoo.models import attention_block
from tensor_engine.primitives.attend import attend
from tensor_engine.primitives.softmax import causal_softmax
from tests import bands
from tests.slope_null import LEVEL

D64 = torch.float64
SEEDS = range(3)
GROWTH_SEEDS = range(16)     # the seed spread of ln(max / mean) is estimated from them (a t band needs several)
CF_NODES, INVERSION_NODES = 200, 8192     # Gauss-Laguerre nodes of the one-head law, midpoints of the inversion
CHANGE_ANGLES = 512     # midpoints over the polar angle of `_change_moment`
pytestmark = pytest.mark.usefixtures("one_thread")


def _feature(gen, H, d, identical=False):
    x = torch.randn(1, 1 if identical else 2, H, d, generator=gen, dtype=D64)
    return x.expand(1, 2, H, d).clone() if identical else x


def _scores(q, k):
    return torch_ops.contract(q, k, 1, q.shape[-1] ** -0.5)


def _head_scores(H, d, seed, identical=False):
    gen = torch.Generator().manual_seed(seed)
    return _scores(_feature(gen, H, d, identical), _feature(gen, H, d, identical))


@functools.cache
def _chi_grid(d):
    """The quadrature nodes and chi-law weights of |q| (built once per d)."""
    u = torch.linspace(1e-9, 40.0, 400001, dtype=D64)
    return u, u ** (d - 1) * torch.exp(-u ** 2 / 2) / (2 ** (d / 2 - 1) * math.gamma(d / 2))


def _tail(t, d, spread=1.0):
    """P(|c q.k| > t) for q, k iid N(0, I_d) and c = sqrt(spread / d): given |q| = u the product is N(0, spread u^2 / d);
    quadrature over the chi law of u."""
    u, chi = _chi_grid(d)
    return torch.trapezoid(torch.erfc(t * math.sqrt(d / spread) / (u * math.sqrt(2))) * chi, u).item()


def _allotted(tests):
    """One tail's probability of one of ``tests`` two-sided checks sharing LEVEL (`bands`)."""
    return (1 - LEVEL) / (2 * tests)


@functools.cache
def _mean_square_cf(H, d):
    """(t, H log E e^{i (t / H) s^2}, step) on the inversion's midpoints: given |q| the score is N(0, |q|^2 / d), so
    E e^{i tau s^2} = E (1 - 2 i tau |q|^2 / d)^-1/2 over |q|^2 ~ chi^2_d (generalised Gauss-Laguerre). The grid ends
    where the mean's |characteristic function| is below e^-50."""
    x, w = roots_genlaguerre(CF_NODES, d / 2 - 1)
    c, w = torch.tensor(2 * x / d, dtype=torch.complex128), torch.tensor(w / gamma(d / 2), dtype=torch.complex128)

    def log_cf(tau):
        return torch.log1p(((1 - 2j * torch.outer(tau.to(torch.complex128), c)) ** -0.5 - 1) @ w)
    tau = math.sqrt(100 / ((3 * (1 + 2 / d) - 1) * H))      # e^-50 for the Gaussian of the same variance
    while H * log_cf(torch.tensor([tau], dtype=D64)).real.item() > -50:
        tau *= 2
    step = tau * H / INVERSION_NODES
    t = (torch.arange(INVERSION_NODES, dtype=D64) + 0.5) * step
    return t, H * log_cf(t / H), step


def _mean_square_cdf(x, H, d):
    """P(mean of s^2 over H iid heads <= x), Gil-Pelaez: 1/2 - (1/pi) int_0^inf Im(e^{-itx} phi(t)) / t dt (midpoint
    rule; doubling the nodes moves it by < 1e-11 at the H and d used here)."""
    t, log_phi, step = _mean_square_cf(H, d)
    return 0.5 - (torch.exp(log_phi - 1j * t * x).imag / t).sum().item() * step / math.pi


def _max_cdf(top, H, d, spread=1.0):
    return (1 - _tail(top, d, spread)) ** H


def _max_median(H, d, spread=1.0):
    lo, hi = 0.0, 100.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _max_cdf(mid, H, d, spread) < 0.5 else (lo, mid)
    return lo


def test_growing_heads_state_the_head_average_reading():
    """The heads-growing block states the assumption; its scores' forward scale is the Mono "1" (width^0), the RMS
    over every head the attend rule reads; the executed head mean square stays at that Theta(1) while heads grow."""
    d = derive_for(attention_block(grow="heads"), ADAM)
    assert HEAD_AVERAGED_SCORES in d.stated
    assert d.forward["scores"].powers == ()
    heads = (10 ** 3, 10 ** 5)
    for H in heads:
        ms = _head_scores(H, 1, 0)[0, 1, 0].pow(2).mean().item()
        assert _allotted(len(heads)) <= _mean_square_cdf(ms, H, 1) <= 1 - _allotted(len(heads)), (H, ms)


@pytest.mark.parametrize("d", [1, 4])
def test_head_mean_square_converges_while_the_max_follows_the_product_law(d):
    """The quantity the rules read, the head mean square of s_10 = d^-1/2 q_1.k_0, is within its band of
    E s^2 = 1 (its exact law); its max over heads follows the exact product law (median diverging like ln H / sqrt(d))
    and is rejected by a Gaussian of the same mean square (sqrt(2 ln H)) at 10^6 heads."""
    assert _max_median(10 ** 3, d) < _max_median(10 ** 6, d) < _max_median(10 ** 9, d)
    heads = (10 ** 3, 10 ** 6)
    tail = _allotted(2 * len(heads) * len(SEEDS))       # the mean square's and the max's check per H and seed
    for H in heads:
        for seed in SEEDS:
            s = _head_scores(H, d, seed)[0, 1, 0]
            ms = s.pow(2).mean().item()
            assert tail <= _mean_square_cdf(ms, H, d) <= 1 - tail, (H, seed, ms)
            top = s.abs().max().item()
            assert tail <= _max_cdf(top, H, d) <= 1 - tail, (H, seed, top)
            assert H < 10 ** 6 or (1 - math.erfc(top / math.sqrt(2))) ** H > 1 - tail, (seed, top)


@pytest.mark.parametrize("d", [1, 4])
def test_smallest_weight_over_heads_is_a_power_of_heads(d):
    """min_{h, q} P_1q = sigmoid(-max_h |z|), z = s_11 - s_10 = d^-1/2 q_1.(k_1 - k_0): its max follows the exact law, whose
    median exponent -ln min P / ln H moves towards beta = sqrt(2 / d), not 0 (no (p + 1)^-1 H^-o(1) bound); two identical
    tokens give every head exactly uniform weights."""
    beta, H = math.sqrt(2 / d), 10 ** 6

    def exponent(h):
        return math.log1p(math.exp(_max_median(h, d, 2.0))) / math.log(h)
    assert abs(exponent(10 ** 9) - beta) < abs(exponent(10 ** 3) - beta)
    for seed in SEEDS:
        top = math.log(1 / causal_softmax(_head_scores(H, d, seed))[0, 1, :2].min().item() - 1)
        assert _allotted(len(SEEDS)) <= _max_cdf(top, H, d, 2.0) <= 1 - _allotted(len(SEEDS)), (seed, top)
        scores = _head_scores(H, d, seed, identical=True)
        assert torch.equal(causal_softmax(scores)[0, 1], torch.full((2, H), 0.5, dtype=D64))


def _changes(H, seed):
    """One SGD step on the queries only (keys and values frozen: the change is linear in the readout gradient b) of
    f = sum_h b_h . A^h_1 (S = 2, d = 1, canonical rate): the head score changes D^h."""
    gen = torch.Generator().manual_seed(seed)
    q, k, v = (_feature(gen, H, 1) for _ in range(3))
    b = torch.randn(H, 1, generator=gen, dtype=D64)
    q.requires_grad_(True)
    scores = _scores(q, k)
    (attend(causal_softmax(scores), v)[0, 1] * b).sum().backward()
    causal = torch.ones(2, 2, dtype=D64).tril()[:, :, None]
    return ((_scores(q.detach() - q.grad, k) - scores.detach())[0] * causal).pow(2).sum((0, 1))


@functools.cache
def _change_moment(k):
    """E (D^h)^k exactly. At d = 1 the step moves q_1 by -b P_0 P_1 (k_1 - k_0)(v_1 - v_0) and s_1j by that times
    k_j, so D = (b P_0 P_1 (k_1 - k_0)(v_1 - v_0))^2 (k_0^2 + k_1^2), P_0 P_1 = sigma'(q_1 (k_1 - k_0)). With u, w =
    (k_1 -+ k_0) / sqrt(2): E D^k = ((2k - 1)!!)^2 2^k E sigma'(sqrt(2) q u)^2k (2 u^2)^k E_w (u^2 + w^2)^k over q, u
    iid N(0, 1); in polar coordinates (q, u) = sqrt(rho) (sin, cos) of theta, quadrature over rho ~ Exp(1/2) and a
    midpoint rule over theta (halving its nodes moves E D^3 by < 1e-4 relative)."""
    def sigma_prime(x):
        e = math.exp(-abs(x))
        return e / (1 + e) ** 2

    def double_factorial(m):
        return math.prod(range(m, 0, -2))

    terms = [(math.comb(k, j), k - j, double_factorial(2 * j - 1)) for j in range(k + 1)]
    total = 0.0
    for theta in (torch.arange(CHANGE_ANGLES, dtype=D64) + 0.5) * 2 * math.pi / CHANGE_ANGLES:
        s, c2 = math.sin(2 * theta) / math.sqrt(2), math.cos(theta) ** 2

        def density(rho):
            u2 = rho * c2
            w_moment = sum(a * u2 ** power * b for a, power, b in terms)
            return math.exp(-rho / 2) / 2 * sigma_prime(rho * s) ** (2 * k) * (2 * u2) ** k * w_moment
        total += integrate.quad(density, 0, math.inf, epsabs=0, epsrel=1e-12, limit=400)[0]
    return double_factorial(2 * k - 1) ** 2 * 2 ** k * total / CHANGE_ANGLES


def test_changes_only_head_shares_grow_with_heads():
    """Removing the init part and keeping the change linear in the backward signal does not bound the max / mean share
    (Theta_P(ln^4 H) at S = 2: it grows with H), while the mean change converges to its positive limit mu_1 = E D
    (`_change_moment`): the means of blocks of 10^5 iid heads (a 10^6-head reference's ten, one per growth seed) are
    its replicates. D's skewness (~104) leaves the block means skewed, so their studentised mean is read against t's
    quantiles shifted by its one-term Edgeworth correction, from D's exact moments. The growth is tested on
    ln(max / mean) over seeds: the large-H mean exceeds the small-H one by the band of the difference."""
    block = 10 ** 5
    blocks = list(_changes(10 ** 6, 100).split(block))
    tests = 2
    logs = {H: [] for H in (10 ** 3, 10 ** 5)}
    for seed in GROWTH_SEEDS:
        small, large = _changes(10 ** 3, seed), _changes(block, seed)
        for H, c in ((10 ** 3, small), (block, large)):
            logs[H].append(math.log((c.max() / c.mean()).item()))
        blocks.append(large)
    means = torch.stack([c.mean() for c in blocks])
    m1, m2, m3 = (_change_moment(k) for k in (1, 2, 3))
    skew = (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / (m2 - m1 ** 2) ** 1.5 / math.sqrt(block)    # of one block mean
    n = len(means)
    t, quantile = (means.mean().item() - m1) / (means.std().item() / math.sqrt(n)), bands.t(n - 1, tests)
    # P(T <= x) = G(x) + skew (2 x^2 + 1) phi(x) / (6 sqrt(n)) + O(1 / n): both quantiles sit that shift below t's
    assert m1 > 0 and abs(t + skew * (2 * quantile ** 2 + 1) / (6 * math.sqrt(n))) <= quantile, (t, m1)
    low, high = (torch.tensor(logs[H]) for H in (10 ** 3, 10 ** 5))
    assert (high.mean() - low.mean()).item() > bands.mean((high - low).numpy(), tests)     # seeds are the replicates


def _raw_query_gram(n, seed):
    """(smallest eigenvalue, Rayleigh bound f^2 |y|^2 / (2 n)) of the readout's raw history Gram (1/n)[v0, v1]^T [v0, v1]
    after one SGD step on l(f) = f^2 / 2, f = <v, y> / n, y = n^-1/2 M0 a (P43's S = 2, d = 1 example, rate n)."""
    gen = torch.Generator().manual_seed(seed)
    v0, a = (torch.randn(n, generator=gen, dtype=D64) for _ in range(2))
    y = torch_ops.linear(a, torch.randn(n, n, generator=gen, dtype=D64), 1, 1, n ** -0.5)
    v = v0.clone().requires_grad_(True)
    f = torch.dot(v, y) / n
    (f.pow(2) / 2).backward()
    history = torch.stack((v0, v0 - n * v.grad), 1)
    return torch.linalg.eigvalsh(history.T @ history / n)[0].item(), (f.item() * y.norm().item()) ** 2 / (2 * n)


def test_stable_query_hypothesis_is_not_automatic():
    """SG (raw query Grams' nonzero eigenvalues bounded below) fails: the eigenvalue is positive, below the Rayleigh bound
    f^2 |y|^2 / (2 n) = O_P(1 / n), and falls with n."""
    medians = {}
    for n in (256, 4096):
        floors = [_raw_query_gram(n, seed) for seed in range(9)]
        assert all(0 < low <= bound * (1 + 1e-9) for low, bound in floors)
        medians[n] = sorted(low for low, _ in floors)[4]
    assert medians[4096] < medians[256]

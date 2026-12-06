"""The limit-readout gain and curvature of `tp.kappa` (`_classes`, `_Classes`) on toys whose particles are exact.

Each toy simulates the reduced program the engine runs (the particles' readout rows on the reduced class space, the
hidden backward from the step rows' seeds, one step, the first-order change F of the held-out logits on two particle
halves as `kappa._masks` builds them) and feeds F to the shipped assembly. The toy's limit is exact, so the replica
means are compared with closed forms (P115 (22)-(24), P84 §1, P86 (10)-(21)) within `bands` of their standard errors.
"""
import math
from functools import cache

import numpy as np
import pytest
import torch

from tensor_engine.tp import kappa
from tests import bands

# `_classes` draws a K-sized dot per replica: one thread is faster
pytestmark = [pytest.mark.torch_threads(1), pytest.mark.on_change("tensor_engine/tp/", "tensor_engine/onset.py")]

LAM = 1.0
DIMS = (2, 8, 512, 50304)      # vocabulary sizes K
WIDTHS = (2, 4, 64)            # particles V
REPLICAS = {2: 24000, 4: 12000, 64: 2400}
CHUNK = 2000


def within(values, reference: float, what: str, tests: int) -> None:
    """|mean - reference| inside the band of the replicas' mean, one of the ``tests`` banded asserts of the test."""
    mean, band = np.mean(values), bands.mean(values, tests)
    assert abs(mean - reference) <= band, f"{what}: {mean:.6g} +- {band:.2g} vs {reference:.6g}"


def mean_se(values) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1) / math.sqrt(len(values)))


# ----- the one-hidden-layer relu toy: h = relu(W x), W's rows w ~ N(0, I / d0) the particles -----------------------------

class Toy:
    """Training inputs ``xt`` (labels Zipf over K) and held-out inputs ``xh``. With g = w . x: the SGD step's kernel
    k_ai = <x_a, x_i> P(g_a > 0, g_i > 0) and the readout step's E[relu(g_a) relu(g_i)], both closed forms (arcsine)."""

    def __init__(self, k: int, n_t: int = 8, n_h: int = 8, d0: int = 6):
        rng = np.random.default_rng(1000 + k)
        x = rng.standard_normal((n_t + n_h, d0)) + 0.6
        self.k, self.n_t, self.n_h, self.d0 = k, n_t, n_h, d0
        self.xt, self.xh = x[:n_t], x[n_t:]
        self.pi = 1 / np.arange(1, k + 1)
        self.pi /= self.pi.sum()
        self.labels = rng.choice(k, n_t, p=self.pi)
        self.gram = self.xh @ self.xt.T
        norms = np.outer(np.linalg.norm(self.xh, axis=1), np.linalg.norm(self.xt, axis=1))
        theta = np.arccos(np.clip(self.gram / norms, -1, 1))
        self.k_sgd = self.gram * (0.25 + (math.pi / 2 - theta) / (2 * math.pi))
        self.k_relu = norms / d0 * (np.sin(theta) + (math.pi - theta) * np.cos(theta)) / (2 * math.pi)

    @property
    def law(self) -> torch.Tensor:
        return torch.tensor(self.pi)

    @property
    def targets(self) -> torch.Tensor:
        return torch.tensor(self.labels)

    def integrated(self) -> tuple[float, float]:
        """(A, B) with the step's targets i.i.d. from pi integrated (`kappa._classes` docstring)."""
        k, pi2, q = self.k, float(self.pi @ self.pi), 1 / self.n_t
        s1, s2 = q * self.k_sgd.sum(1), q * q * (self.k_sgd ** 2).sum(1)
        a = LAM * (pi2 - 1 / k) * s1.mean()
        b = LAM ** 2 / k * ((1 - pi2) * s2 + (pi2 - 1 / k) * s1 ** 2).mean()
        return float(a), float(b)

    def sampled(self, kernel: np.ndarray) -> tuple[float, float]:
        """(A, B) given the drawn step labels (P115 (23)-(24) with the held-out targets integrated over pi)."""
        k, q = self.k, 1 / self.n_t
        same = (self.labels[:, None] == self.labels[None]) - 1 / k
        a = LAM * (q * kernel * (self.pi[self.labels] - 1 / k)).sum(1).mean()
        b = LAM ** 2 / k * (q * q * np.einsum("ai,ij,aj->a", kernel, same, kernel)).mean()
        return float(a), float(b)


@cache
def toy(k: int) -> Toy:
    return Toy(k)


def particles(t: Toy, seeds: np.ndarray, scales: np.ndarray, v: int, rng, step: str = "sgd", readout: bool = False):
    """(F, beta) of replicas stepped once: F (replicas, half, held-out row, reduced class) the first-order change of the
    held-out logits per particle half (each keeping alternate particles at twice their weight, `kappa._masks`), beta
    the rest row's update part (`_Line.update_part`; the rest row is the last). The readout's rows u_p are Gaussian
    times ``scales``; hidden row p of the step rows' seeds (replicas, step row, class) reads u_p . seeds_i from
    the backward, an ``sgd`` or ``sign`` step on W (lam, relu piecewise linear so the tangent is exact), or, with
    ``readout``, the readout's own SGD step at the init hidden."""
    r, _, m = seeds.shape
    w = rng.standard_normal((r, v, t.d0)) / math.sqrt(t.d0)
    g_t, g_h = w @ t.xt.T, w @ t.xh.T
    u = rng.standard_normal((r, v, m)) * scales
    mask = 2.0 * (np.arange(v)[None] % 2 == np.arange(2)[:, None])
    if readout:
        d_r = -LAM * np.einsum("rim,rvi->rvm", seeds, np.maximum(g_t, 0))
        f = np.einsum("hv,rvm,rva->rham", mask, d_r, np.maximum(g_h, 0)) / v
        return f, f[..., -1]
    delta = np.einsum("rvm,rim->rvi", u, seeds) * (g_t > 0)
    if step == "sgd":
        d_g = -LAM * np.einsum("rvi,ai->rva", delta, t.gram)
    else:
        d_g = -LAM * np.sign(np.einsum("rvi,id->rvd", delta, t.xt)) @ t.xh.T
    return np.einsum("hv,rvm,rva->rham", mask, u, (g_h > 0) * d_g) / v, np.zeros((r, 2, t.n_h))


def run(t: Toy, v: int, replicas: int, rng, *, integrated: bool, step: str = "sgd", readout: bool = False):
    """The shipped assembly's per-replica (a, b)."""
    gen = torch.Generator().manual_seed(7)
    law, targets = t.law, t.targets
    a, b = np.empty(replicas), np.empty(replicas)
    for start in range(0, replicas, CHUNK):
        n = min(CHUNK, replicas - start)
        classes = [kappa._classes(law, targets, t.n_t, integrated, gen) for _ in range(n if integrated else 1)]
        seeds = np.stack([classes[i if integrated else 0].seeds.numpy() for i in range(n)])
        seeds = seeds.reshape(n, t.n_t, -1)
        f, beta = particles(t, seeds, classes[0].scales.numpy(), v, rng, step, readout and classes[0].rest)
        f, beta = torch.from_numpy(f), torch.from_numpy(beta)
        for i in range(n):
            c = classes[i if integrated else 0]
            a[start + i] = c.gain(f[i].mean(0), beta[i].mean(0))
            b[start + i] = c.curvature(f[i, 0], f[i, 1], beta[i, 0], beta[i, 1])
    return a, b


def test_toy_kernels():
    """The toy's closed-form kernels equal their particle averages (so the references below are the limit)."""
    t, rng = toy(2), np.random.default_rng(0)
    w = rng.standard_normal((200000, t.d0)) / math.sqrt(t.d0)
    g_t, g_h = w @ t.xt.T, w @ t.xh.T
    for kernel, weight in ((t.k_sgd, t.gram[None] * (g_h > 0)[:, :, None] * (g_t > 0)[:, None]),
                           (t.k_relu, np.maximum(g_h, 0)[:, :, None] * np.maximum(g_t, 0)[:, None])):
        mc = weight.mean(0)
        se = weight.std(0, ddof=1) / math.sqrt(len(w))
        assert (np.abs(mc - kernel) <= bands.z(2 * mc.size) * se).all()


# ----- 1-2: unbiased on the exact toy --------------------------------------------------------------------------------

@pytest.mark.parametrize("v", WIDTHS)
@pytest.mark.parametrize("k", DIMS)
def test_integrated_unbiased(k, v):
    """SGD's two reduced rows, step targets integrated: E a, E b = `kernel_step`'s A, B (= the closed form) at every V, K."""
    t = toy(k)
    a, b = run(t, v, REPLICAS[v], np.random.default_rng(10 * k + v), integrated=True)
    exact_a, exact_b = t.integrated()
    shipped = kappa.kernel_step(torch.from_numpy(t.k_sgd), LAM, torch.full((t.n_t,), 1 / t.n_t, dtype=torch.float64),
                                torch.full((t.n_h,), 1 / t.n_h, dtype=torch.float64), t.law)
    assert shipped == pytest.approx((exact_a, exact_b), rel=1e-12)
    within(a, shipped[0], f"a, K={k}, V={v}", 2)
    within(b, shipped[1], f"b, K={k}, V={v}", 2)


@pytest.mark.parametrize("v", WIDTHS)
@pytest.mark.parametrize("k", DIMS)
def test_sampled_unbiased(k, v):
    """One row per step class plus the rest row: E a, E b equal A, B of the drawn labels at every V and K."""
    t = toy(k)
    a, b = run(t, v, REPLICAS[v], np.random.default_rng(20 * k + v), integrated=False)
    exact_a, exact_b = t.sampled(t.k_sgd)
    within(a, exact_a, f"a, K={k}, V={v}", 2)
    within(b, exact_b, f"b, K={k}, V={v}", 2)


def test_sampled_readout_step():
    """The readout itself stepped: the rest row's own update (beta) enters, and E a, E b still equal A, B."""
    t = toy(8)
    assert kappa._classes(t.law, t.targets, t.n_t, False, torch.Generator()).rest
    a, b = run(t, 4, 12000, np.random.default_rng(31), integrated=False, readout=True)
    exact_a, exact_b = t.sampled(t.k_relu)
    within(a, exact_a, "a", 2)
    within(b, exact_b, "b", 2)


def full_readout(t: Toy, v: int, replicas: int, rng, step: str = "sgd") -> np.ndarray:
    """F (replicas, half, held-out row, class) of the K-row readout program: every class row, no reduction."""
    k, out = t.k, []
    seeds = (1 / k - np.eye(k)[t.labels]) / t.n_t
    mask = 2.0 * (np.arange(v)[None] % 2 == np.arange(2)[:, None])
    for _ in range(0, replicas, CHUNK):
        n = min(CHUNK, replicas - len(out) * CHUNK)
        w = rng.standard_normal((n, v, t.d0)) / math.sqrt(t.d0)
        g_t, g_h = w @ t.xt.T, w @ t.xh.T
        u = rng.standard_normal((n, v, k))
        delta = np.einsum("rvk,ik->rvi", u, seeds) * (g_t > 0)
        if step == "sgd":
            d_g = -LAM * np.einsum("rvi,ai->rva", delta, t.gram)
        else:
            d_g = -LAM * np.sign(np.einsum("rvi,id->rvd", delta, t.xt)) @ t.xh.T
        out.append(np.einsum("hv,rvk,rva->rhak", mask, u, (g_h > 0) * d_g) / v)
    return np.concatenate(out)


def curvature_full(f: np.ndarray, g: np.ndarray, k: int) -> np.ndarray:
    """b = fdot^T H0 fdot, H0 = I/K - 1 1^T/K^2, of f and g (replicas, held-out row, K), mean over held-out rows."""
    return ((f * g).sum(-1) / k - f.sum(-1) * g.sum(-1) / k ** 2).mean(-1)


def reduced_from_full(f: np.ndarray, classes: kappa._Classes) -> torch.Tensor:
    """The reduced logits' change of a K-class F: the step classes' columns and the rest's sum."""
    labels = classes.labels.numpy()
    reduced = [f[..., labels]]
    if classes.rest:
        reduced.append(f.sum(-1, keepdims=True) - reduced[0].sum(-1, keepdims=True))
    return torch.from_numpy(np.concatenate(reduced, -1))


def test_sign_step_matches_full_readout():
    """A sign step on W (labels sampled): the reduced run and the K = 8 K-row run, both with the halves' product,
    have equal mean a and b."""
    t, v, n = toy(8), 4, 16000
    a, b = run(t, v, n, np.random.default_rng(41), integrated=False, step="sign")
    f = full_readout(t, v, n, np.random.default_rng(42), "sign")
    a_full = ((t.pi - 1 / t.k) * f.mean(1)).sum(-1).mean(-1)
    b_full = curvature_full(f[:, 0], f[:, 1], t.k)
    for name, reduced, full in (("a", a, a_full), ("b", b, b_full)):
        (m1, s1), (m2, s2) = mean_se(reduced), mean_se(full)
        assert abs(m1 - m2) <= bands.z(2) * math.hypot(s1, s2), f"{name}: reduced {m1:.6g} +- {s1:.2g} vs full {m2:.6g} +- {s2:.2g}"
    assert not (np.abs(a) < 1e-12).all() and abs(mean_se(b)[0]) > 0     # the nonlinear step moves the logits


# ----- 3: the old sampled readout's K/V bias -------------------------------------------------------------------------

def test_plug_in_square_has_the_k_over_v_bias():
    """The K-row readout's plug-in square (one particle set) has E b_V = B + (F2 - B)/V + (K/V) F2, F2 = E||F||^2
    (kappa_estimator.md, Reconciliation); the halves' product, on the same draws, is unbiased."""
    k, v, n = 64, 8, 20000
    t = toy(k)
    f = full_readout(t, v, n, np.random.default_rng(51))
    plug = curvature_full(*(f.mean(1),) * 2, k)
    exact_a, exact_b = t.sampled(t.k_sgd)
    classes = kappa._classes(t.law, t.targets, t.n_t, False, torch.Generator())
    reduced = reduced_from_full(f, classes)
    zero = torch.zeros(n, 2, t.n_h, dtype=torch.float64)
    halves = np.array([classes.curvature(reduced[i, 0], reduced[i, 1], zero[i, 0], zero[i, 1]).item() for i in range(n)])
    gain = np.array([classes.gain(reduced[i].mean(0), zero[i].mean(0)).item() for i in range(n)])
    # E||F||^2 per particle: its features t_ac(Z) = sum_{i: c_i = c} q_i <x_a, x_i> 1_a 1_i on exact particles
    rng, classes_c = np.random.default_rng(52), np.unique(t.labels)
    w = rng.standard_normal((400000, t.d0)) / math.sqrt(t.d0)
    on_h, on_t = (w @ t.xh.T > 0), (w @ t.xt.T > 0)
    feat = np.einsum("pa,pi,ai,ic->pac", on_h, on_t, t.gram / t.n_t, t.labels[:, None] == classes_c[None])
    f2 = LAM ** 2 / k * ((feat ** 2).sum(-1) - feat.sum(-1) ** 2 / k).mean(-1)
    (m_plug, s_plug), (m_f2, s_f2) = mean_se(plug), mean_se(f2)
    predicted = exact_b + (m_f2 - exact_b) / v + k / v * m_f2
    assert m_plug - exact_b > 10 * s_plug                       # the bias is present
    assert abs(m_plug - predicted) <= bands.z(3) * math.hypot(s_plug, (1 + k) / v * s_f2)    # and is the identity's
    within(halves, exact_b, "halves b", 3)
    within(gain, exact_a, "halves a", 3)


# ----- 4: P84's matched-W_o model ------------------------------------------------------------------------------------

CX, BETA, ETA, QS = 1.0, 0.5, 1.5, np.array([0.4, 2.5])    # C_x, alpha^2 sigma_o^2, eta alpha^2, the two-point Q's law


def p84(k: int) -> dict:
    """a_inf, b_inf, and the coefficients u1, u2, v2 of E a / a_inf = 1 + u1/m + u2/m^2 + ..., E b / b_inf = 1 + K/m +
    v2/m^2 + ... (p84.txt §1.1-1.3: phi_s = E[Q C^s] / q1, psi_s = E[Q^2 C^s] / q2, C = C_x + beta Q)."""
    q1, q2 = QS.mean(), (QS ** 2).mean()
    phi = lambda s: (QS * (CX + BETA * QS) ** s).mean() / q1
    psi = lambda s: (QS ** 2 * (CX + BETA * QS) ** s).mean() / q2
    return dict(a=ETA * q1 * (k - 1) / k, b=ETA ** 2 * q2 * (k - 1) / k ** 2, kappa=ETA / k * q2 / q1,
                u1=phi(1) / k, u2=phi(1) + (k - 6) * phi(2) / (2 * k * k),
                v2=2 * (k - 2) * psi(1) / k + (2 * k - 7) * psi(2) / (k * k))


def matched_wo(k: int, m: int, n: int, rng, direct: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample (a, b) of the old sampled readout, target-averaged: h = x + alpha W_o y (given Q: x + sqrt(beta Q) xi),
    f = Z h / m, step df = -eta alpha^2 Q G r with G = Z Z^T / m. ``direct`` draws h and Z; otherwise f and G come from
    the rotation-invariant reduction f = sqrt(S/m) z, G = (z z^T + W) / m, W ~ Wishart(m-1) (K = 2, Bartlett)."""
    q = rng.choice(QS, n)
    if direct:
        h = np.sqrt(CX) + np.sqrt(BETA * q)[:, None] * rng.standard_normal((n, m))
        zm = rng.standard_normal((n, k, m))
        f, g = np.einsum("nkm,nm->nk", zm, h) / m, np.einsum("nkm,njm->nkj", zm, zm) / m
    else:
        s = BETA * q / m * rng.noncentral_chisquare(m, m * CX / (BETA * q), n)
        z = rng.standard_normal((n, 2))
        l11, l21, l22 = (np.sqrt(rng.chisquare(m - 1, n)), rng.standard_normal(n), np.sqrt(rng.chisquare(m - 2, n)))
        w = np.empty((n, 2, 2))
        w[:, 0, 0], w[:, 0, 1], w[:, 1, 1] = l11 ** 2, l11 * l21, l21 ** 2 + l22 ** 2
        w[:, 1, 0] = w[:, 0, 1]
        f, g = np.sqrt(s / m)[:, None] * z, (z[:, :, None] * z[:, None] + w) / m
    p = np.exp(f - f.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    a, b = np.zeros(n), np.zeros(n)
    for j in range(k):
        r = p.copy()
        r[:, j] -= 1
        gr = np.einsum("nkj,nj->nk", g, r)
        a += ETA * q * (r * gr).sum(1) / k
        b += (ETA * q) ** 2 * ((p * gr * gr).sum(1) - (p * gr).sum(1) ** 2) / k
    return a, b


def batched(sample, total: int, size: int = 1000000):
    parts = [sample(size) for _ in range(total // size)]
    return [np.concatenate(x) for x in zip(*parts)]


def test_p84_old_readout_series():
    """P84 §1.2-1.3: with V particles and the sampled readout, E a = a_inf [1 + phi_1/(K V) + ...] and E b = b_inf
    [1 + K/V + ...], to O(V^-2) (the V^-3 remainder is below the standard error at V = 64, 128); the reduction used
    there agrees with the direct model at V = 8."""
    k, rng = 2, np.random.default_rng(61)
    c = p84(k)
    direct = batched(lambda n: matched_wo(k, 8, n, rng, True), 3000000)
    reduced = batched(lambda n: matched_wo(k, 8, n, rng, False), 3000000)
    for x, y in zip(direct, reduced):
        (m1, s1), (m2, s2) = mean_se(x), mean_se(y)
        assert abs(m1 - m2) <= bands.z(6) * math.hypot(s1, s2)
    for m in (64, 128):
        a, b = batched(lambda n: matched_wo(k, m, n, rng, False), 10000000)
        within(a / c["a"], 1 + c["u1"] / m + c["u2"] / m ** 2, f"E a / a_inf, V={m}", 6)
        within(b / c["b"], 1 + k / m + c["v2"] / m ** 2, f"E b / b_inf, V={m}", 6)
        assert abs(np.mean(b) / c["b"] - 1) > 10 * mean_se(b / c["b"])[1]     # control: b_inf alone is rejected


@pytest.mark.parametrize("k", (2, 4))
@pytest.mark.parametrize("v", (2, 4))
def test_p84_limit_readout_has_no_k_over_v_term(k, v):
    """The same model with the readout in its limit (the shipped classes, step label = held-out label, sampled):
    E a = a_inf, E b = b_inf and kappa = (eta alpha^2 / K)(q2 / q1) at every V, with no K/V term. a and b are
    linear / quadratic in Q, so the run at Q = 1 carries them."""
    rng, gen = np.random.default_rng(70 + 10 * k + v), torch.Generator().manual_seed(3)
    onehot = torch.zeros(k, dtype=torch.float64)
    onehot[0] = 1.0
    classes = kappa._classes(onehot, torch.zeros(1, dtype=torch.long), 1, False, gen)
    assert classes.rest == (k > 1) and classes.labels.tolist() == [0]
    n = 60000
    u = rng.standard_normal((n, v, 2)) * classes.scales.numpy()
    mask = 2.0 * (np.arange(v)[None] % 2 == np.arange(2)[:, None])
    dh = -ETA * np.einsum("rvm,m->rv", u, classes.seeds.numpy()[0])      # step: -eta alpha^2 Q (u_p . r), Q = 1
    f = torch.from_numpy(np.einsum("hv,rvm,rv->rhm", mask, u, dh) / v)[:, :, None]
    zero = torch.zeros(2, 1, dtype=torch.float64)
    a = np.array([classes.gain(f[i].mean(0), zero.mean(0)).item() for i in range(n)])
    b = np.array([classes.curvature(f[i, 0], f[i, 1], zero[0], zero[1]).item() for i in range(n)])
    c = p84(k)
    q1, q2 = QS.mean(), (QS ** 2).mean()
    within(a, c["a"] / q1, f"a (Q = 1), K={k}, V={v}", 3)
    within(b, c["b"] / q2, f"b (Q = 1), K={k}, V={v}", 3)
    ratio, band = q2 / q1 * np.mean(b) / np.mean(a), q2 / q1 * bands.ratio(b, a, c["kappa"] * q1 / q2, tests=3)
    assert abs(ratio - c["kappa"]) <= band, f"kappa {ratio:.6g} +- {band:.2g} vs {c['kappa']:.6g}"


# ----- 5: P86 (20)-(21), the tanh-RMSNorm toy ------------------------------------------------------------------------

D0, EPS, ETA86 = 4, 0.1, 1.0
X_H, X_T = np.array([1, .5, -.3, .8]), np.array([.6, 1, .2, -.5])


def p86_tangent(w: torch.Tensor, rho: torch.Tensor, r0: torch.Tensor) -> torch.Tensor:
    """The held-out logits' change of one step of f_V(x) = (1/V) sum_i rho_i tanh(w_i . x) / sqrt(q(x)), q = eps + mean
    tanh^2, w_i -> w_i - eta V grad_{w_i} r0 . f_V(x_T) (P86 (1)), by central differences along the step."""
    x_h, x_t = torch.tensor(X_H), torch.tensor(X_T)
    v = w.shape[0]

    def f(w, x):
        h = torch.tanh(w @ x)
        return rho @ h / v / torch.sqrt(EPS + (h ** 2).mean())
    w = w.clone().requires_grad_()
    (grad,) = torch.autograd.grad(r0 @ f(w, x_t), w)
    step, h = -ETA86 * v * grad, 1e-5
    return (f(w + h * step, x_h) - f(w - h * step, x_h)) / (2 * h)


def p86_statistics(w: np.ndarray, k: int) -> dict:
    """P86 (3)-(5), (10)-(11): the particle matrix Q and the integrated conditional E_rho[a | w], E_rho[b | w] from its
    traces, and from the eleven statistics (12)-(19)."""
    v, lam, r = len(w), ETA86 * X_T @ X_H, (k - 1) / k
    u, vv = np.tanh(w @ X_H), np.tanh(w @ X_T)
    c = (1 - u ** 2) * (1 - vv ** 2)
    q, t = EPS + (u ** 2).mean(), EPS + (vv ** 2).mean()
    qm = (np.eye(v) - np.outer(u, u) / (v * q)) @ np.diag(c) @ (np.eye(v) - np.outer(vv, vv) / (v * t))
    tr1, tr2, tr3 = np.trace(qm), np.trace(qm @ qm), np.trace(qm @ qm.T)
    a = lam * r / np.sqrt(q * t) * tr1 / v
    b = lam ** 2 * r / (k * q * t) * ((tr1 / v) ** 2 + (tr2 + (k - 1) * tr3) / v ** 2)
    zh, zt, m, m2 = (u ** 2).mean(), (vv ** 2).mean(), c.mean(), (c ** 2).mean()
    aa, bb, s, d, a2, b2, e = ((c * u ** 2).mean(), (c * vv ** 2).mean(), (u * vv).mean(), (c * u * vv).mean(),
                               (c ** 2 * u ** 2).mean(), (c ** 2 * vv ** 2).mean(), (c ** 2 * u * vv).mean())
    qq, tt = EPS + zh, EPS + zt
    ell = -aa / qq - bb / tt + s * d / (qq * tt)
    j = -a2 / qq - b2 / tt + d ** 2 / (qq * tt)
    chi = 2 * j + ell ** 2 - 2 * (aa * bb - s * e) / (qq * tt)
    gh, gt = 2 / qq - zh / qq ** 2, 2 / tt - zt / tt ** 2
    omega = -gh * a2 - gt * b2 + gh * gt * d ** 2
    f0, f1 = m / np.sqrt(qq * tt), ell / np.sqrt(qq * tt)
    g0, g1, g2 = m ** 2 / (qq * tt), (2 * m * ell + k * m2) / (qq * tt), (ell ** 2 + chi + (k - 1) * omega) / (qq * tt)
    return dict(lam=lam, r=r, q=q, t=t, qm=qm, a=a, b=b, traces=(tr1, tr2, tr3), stats=(v * m + ell, v * m2 + chi, v * m2 + omega),
                a20=lam * r * (f0 + f1 / v), b21=lam ** 2 * r / k * (g0 + g1 / v + g2 / v ** 2), v=v)


@pytest.mark.parametrize("k", (2, 8))
def test_p86_rho_integrated_formulas(k):
    """P86 (6), (10)-(11), (17), (20)-(21): the tangent (6) equals the step's finite difference; the readout-integrated
    E_rho[a | w], E_rho[b | w] equal the Monte Carlo over rho of (6); the eleven statistics reproduce the traces and
    (20)-(21)'s integrands; dropping tr Q^2 from (11) is rejected."""
    rng = np.random.default_rng(80 + k)
    v = 4
    w = rng.standard_normal((v, D0)) / math.sqrt(D0)
    s = p86_statistics(w, k)
    r0 = torch.full((k,), 1 / k, dtype=torch.float64)
    r0[0] -= 1
    rho = torch.randn(k, v, dtype=torch.float64)
    c = -s["lam"] / (v * math.sqrt(s["q"] * s["t"]))
    tangent = c * rho @ torch.from_numpy(s["qm"]) @ rho.T @ r0
    fd = p86_tangent(torch.from_numpy(w), rho, r0)
    assert torch.allclose(fd, tangent, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(s["stats"], s["traces"], rtol=1e-12)
    assert s["a20"] == pytest.approx(s["a"], rel=1e-12) and s["b21"] == pytest.approx(s["b"], rel=1e-12)
    n = 1000000
    rhos = rng.standard_normal((n, k, v))
    t_vec = np.einsum("nkv,k->nv", rhos, r0.numpy()) @ s["qm"].T
    fdot = c * np.einsum("nkv,nv->nk", rhos, t_vec)
    a_hat = -fdot @ r0.numpy()
    hdot = fdot / k - fdot.sum(1, keepdims=True) / k ** 2
    b_hat = (fdot * hdot).sum(1)
    within(a_hat, s["a"], f"E_rho a, K={k}", 3)
    within(b_hat, s["b"], f"E_rho b, K={k}", 3)
    tr1, tr2, tr3 = s["traces"]
    wrong = s["lam"] ** 2 * s["r"] / (k * s["q"] * s["t"]) * ((tr1 / v) ** 2 + (k - 1) * tr3 / v ** 2)
    mean, se = mean_se(b_hat)
    assert abs(mean - wrong) > bands.z(3) * se

"""Numeric checks for formal/TensorEngine/Proofs/TrainingNoAtom/*.lean (no atom at the relu kink beyond step 0).

Network (Lean `Programs.Training`): x -> <v, relu(U x/sqrt(d))>/n, rows (U_i, v_i) ~ N(0, I_(d+1)), executed with
`torch_ops`, trained by T muP SGD steps (lr = eta n on U and v) on a fixed batch, squared loss.

  * `training_sgd_piecewise_linear`: the executed torch trajectory (autograd) of every row is, step by step, the
    linear map (I - eta K_w) z with K_w = [[0, w], [w^T, 0]], w = (1/(B sqrt d)) sum_b chi_b c_b xi_b, c_b = 1[<u, xi_b> > 0]
    at the realised loss gradients.
  * `training_noatom_sgd` / `training_batch_sgd_relu_limit`: in the limit row (u_0, v_0) ~ N(0, I) with the TP4 loss
    gradients, the pre-activation of every training input at steps 1..T has no mass at 0: P(|h| < delta)/delta stays
    bounded as delta -> 0 (the measured density at 0, same order as at step 0), the nondegeneracy condition
    eta |w_S| != 1 holds with a margin, and the hypothesis is sharp: at eta |w| = 1 an exact atom appears
    (d = 1, B = 1, xi = 1, eta theta_0 = 1, eta theta_1 = -1: P(h_2 = 0) = 3/8).
  * `training_batch_sgd_relu_limit`: the realised loss gradient chi_p at width n converges to the limit theta_p
    (error shrinking with n).
CPU, float64.
"""
import itertools
import math

import numpy as np
import pytest
import torch

from tensor_engine import torch_ops
from tests import bands

D = torch.float64
D_IN = 3
XIS = torch.tensor([[1.0, -0.5, 0.8], [0.9, -0.2, 1.1], [-0.4, 0.7, 0.3]], dtype=D)
YS = torch.tensor([1.0, -0.5, 0.25], dtype=D)
B = XIS.shape[0]
ETA = 0.5
T = 4


def _draw(n, seed):
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(n, D_IN + 1, generator=g, dtype=D)
    return E[:, :D_IN].contiguous(), E[:, D_IN].contiguous()


def _forward(U, v, x):
    n = v.shape[0]
    h = torch_ops.linear(x, U, 1, 1, factor=1 / math.sqrt(D_IN))
    return torch_ops.linear(torch_ops.act(h, "relu"), v.reshape(1, n), 1, 1, factor=1 / n)[0]


def _train(n, seed, eta=ETA, steps=T, xis=XIS, ys=YS):
    """The executed network: batch SGD by autograd, lr = eta n; returns the states and the realised chi."""
    U, v = _draw(n, seed)
    states, chis = [(U, v)], []
    for _ in range(steps):
        U = U.clone().requires_grad_(True)
        v = v.clone().requires_grad_(True)
        fs = torch.stack([_forward(U, v, xis[b]) for b in range(xis.shape[0])])
        loss = (0.5 * (fs - ys) ** 2).mean()
        gU, gv = torch.autograd.grad(loss, (U, v))
        chis.append((fs - ys).detach())
        with torch.no_grad():
            U, v = U - eta * n * gU, v - eta * n * gv
        states.append((U.detach(), v.detach()))
    return states, chis


def _pattern_matrix(u, theta, xis, eta):
    """(I - eta K_w) for the row u and the loss gradients theta (relu: c_b = 1[<u, xi_b> > 0])."""
    d = xis.shape[1]
    c = (u @ xis.T / math.sqrt(d) > 0).to(D)
    w = ((theta * c) @ xis) / (xis.shape[0] * math.sqrt(d))
    K = torch.zeros(d + 1, d + 1, dtype=D)
    K[:d, d] = w
    K[d, :d] = w
    return torch.eye(d + 1, dtype=D) - eta * K, w


def test_executed_step_is_piecewise_linear():
    """Every row of the executed torch run moves by the pattern matrix (I - eta K_w) (claim `training_sgd_piecewise_linear`)."""
    n = 48
    states, chis = _train(n, seed=1)
    worst = 0.0
    patterns = set()
    for t in range(T):
        U, v = states[t]
        U1, v1 = states[t + 1]
        for i in range(n):
            A, _ = _pattern_matrix(U[i], chis[t], XIS, ETA)
            z = torch.cat([U[i], v[i:i + 1]])
            z1 = torch.cat([U1[i], v1[i:i + 1]])
            worst = max(worst, float((A @ z - z1).abs().max()))
            patterns.add(tuple((U[i] @ XIS.T > 0).tolist()))
    assert worst < 1e-9
    assert len(patterns) >= 3                               # several pieces are exercised


# ----- the limit row, Monte Carlo ----------------------------------------------------------------------------

def _row_step(u, v, theta_slice, xis, eta):
    d = xis.shape[1]
    h = u @ xis.T / math.sqrt(d)                            # [N, B]
    c = (h > 0).to(D)
    w = ((theta_slice * c) @ xis) / (xis.shape[0] * math.sqrt(d))             # [N, d] = rows of w_S(z)
    v_new = v - eta * ((theta_slice * torch.relu(h)).sum(1) / xis.shape[0])
    u_new = u - eta * v[:, None] * w
    return u_new, v_new


def _limit_rows(u0, v0, thetas, xis, eta, steps):
    """The per-row states after 0..steps steps at the loss gradients `thetas` (index t B + b)."""
    nb = xis.shape[0]
    out = [(u0, v0)]
    u, v = u0, v0
    for t in range(steps):
        u, v = _row_step(u, v, thetas[t * nb:(t + 1) * nb], xis, eta)
        out.append((u, v))
    return out


def _limit_thetas(u0, v0, xis, ys, eta, steps):
    """theta*_p = l'_b(E f_p), f_p = E[v_t relu(h_t(xi_b))] (squared loss, l'_b(f) = f - y_b), by Monte Carlo."""
    nb = xis.shape[0]
    thetas = torch.zeros(steps * nb, dtype=D)
    for t in range(steps):
        rows = _limit_rows(u0, v0, thetas, xis, eta, t)
        u, v = rows[t]
        for b in range(nb):
            f = (v * torch.relu(u @ xis[b] / math.sqrt(xis.shape[1]))).mean()
            thetas[t * nb + b] = f - ys[b]
    return thetas


@pytest.fixture(scope="module")
def mc():
    g = torch.Generator().manual_seed(7)
    N = 1_000_000
    E = torch.randn(N, D_IN + 1, generator=g, dtype=D)
    u0, v0 = E[:, :D_IN].contiguous(), E[:, D_IN].contiguous()
    thetas = _limit_thetas(u0, v0, XIS, YS, ETA, T)
    return u0, v0, thetas


def test_no_mass_at_kink_every_step(mc):
    """P(|h_t(xi_b)| < delta)/delta is bounded as delta -> 0 for t = 0..T-1 and every training input."""
    u0, v0, thetas = mc
    rows = _limit_rows(u0, v0, thetas, XIS, ETA, T)
    for t in range(T):
        u, _ = rows[t]
        h = u @ XIS.T / math.sqrt(D_IN)
        for b in range(B):
            dens = [float((h[:, b].abs() < delta).to(D).mean()) / (2 * delta) for delta in (0.004, 0.002, 0.001)]
            # a density at 0: P(|h| < delta) = 2 delta rho(0) + o(delta), so the estimates agree as delta shrinks
            # (an atom of mass m would make them grow like m / (2 delta))
            assert abs(dens[2] - dens[0]) < 0.2 * dens[0] + 0.05, (t, b, dens)
            assert dens[2] < 2.0, (t, b, dens)
            exact = float((h[:, b].abs() < 1e-9).to(D).mean())
            assert exact < 1e-5, (t, b, exact)


def test_nondegeneracy_holds_with_margin(mc):
    """eta |w_S| for every pattern S at every step stays away from 1 (`NonDeg`) and below the bounded-loss threshold."""
    _, _, thetas = mc
    worst = 0.0
    for s in range(T):
        th = thetas[s * B:(s + 1) * B]
        for c in itertools.product((0.0, 1.0), repeat=B):
            cv = torch.tensor(c, dtype=D)
            lhs = ETA ** 2 * float((((th * cv) @ XIS) ** 2).sum())
            rhs = B ** 2 * D_IN
            assert abs(lhs - rhs) > 0.05 * rhs
            worst = max(worst, lhs / rhs)
    assert worst < 1.0
    # sufficient condition of `training_batch_sgd_relu_limit_bounded` with M = max |theta| (a posteriori bound)
    M = float(thetas.abs().max())
    assert ETA ** 2 * M ** 2 * float((XIS ** 2).sum()) / (B * D_IN) < 1.0


def test_sharpness_atom_when_degenerate():
    """d = 1, B = 1, xi = 1, relu: eta theta_0 = 1, eta theta_1 = -1 puts mass 3/8 exactly at h_2 = 0."""
    g = torch.Generator().manual_seed(3)
    N = 400_000
    E = torch.randn(N, 2, generator=g, dtype=D)
    u0, v0 = E[:, :1].contiguous(), E[:, 1].contiguous()
    xis = torch.ones(1, 1, dtype=D)
    eta = 0.7
    thetas = torch.tensor([1 / eta, -1 / eta, 0.3], dtype=D)
    rows = _limit_rows(u0, v0, thetas, xis, eta, 3)
    h2 = rows[2][0][:, 0]
    assert abs(float((h2.abs() < 1e-12).to(D).mean()) - 3 / 8) < bands.proportion(N, 3 / 8)
    h1 = rows[1][0][:, 0]
    assert float((h1.abs() < 1e-12).to(D).mean()) < 1e-5                # step 1 has no atom, as proved
    # nondegeneracy fails exactly there: eta^2 theta_0^2 xi^2 = 1 = B^2 d for the all-active pattern
    assert abs(eta ** 2 * float(thetas[0]) ** 2 - 1.0) < 1e-12


def test_chi_converges_with_width(mc):
    """chi_p of the executed run -> theta*_p (claim `training_batch_sgd_relu_limit`, conclusion (2))."""
    _, _, thetas = mc
    errs = []
    for n in (128, 1024, 8192):
        e = []
        for seed in range(4):
            _, chis = _train(n, seed=100 + seed)
            realised = torch.cat([c for c in chis])
            e.append(float((realised - thetas).abs().max()))
        errs.append(float(np.mean(e)))
    assert errs[2] < errs[0]
    assert errs[2] < 0.06


# ===== Adam: `training_adam_relu_limit_horizon` ===================================================================

from tensor_engine.torch_optim import EngineOptimizer  # noqa: E402
from tensor_engine import ADAM

pytestmark = pytest.mark.on_change("tensor_engine/claims/training_noatom.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

BETAS = (0.9, 0.99)
DENSITY_SHAPE_BUDGET = 0.25  # budget: the Adam limit density's jump and peak at 0, underived (findings 2026-11-25)


def _lip_seq(R, eta, b1, b2, eps, steps):
    """`Programs.TrainNoAtom.lipSeq`: (a_s, mu_s, nu_s), K = `momK`."""
    a = mu = nu = 0.0
    out = [(a, mu, nu)]
    K = 0.0
    for s in range(steps):
        K = b1 * K / math.sqrt(b2) + (1 - b1) / math.sqrt(1 - b2)
        g = R * (1 + a)
        mu = b1 * mu + (1 - b1) * g
        nu = math.sqrt(b2) * nu + math.sqrt(1 - b2) * g
        a = a + abs(eta) * (mu + K * nu) / ((1 - b1 ** (s + 1)) * eps)
        out.append((a, mu, nu))
    return out


def _w_bound(M, xis, gamma=1.0):
    """`Programs.TrainNoAtom.wBound`."""
    return M * gamma * float(xis.abs().sum()) / (xis.shape[0] * math.sqrt(xis.shape[1]))


def _adam_rows(u0, v0, thetas, xis, eta, eps, betas, steps):
    """`Programs.Training.rsA` for relu: per-row Adam with rescaled moments; returns the states after each step."""
    b1, b2 = betas
    d = xis.shape[1]
    nb = xis.shape[0]
    u, v = u0, v0
    m, N = torch.zeros_like(u0), torch.zeros_like(u0)
    mv, Nv = torch.zeros_like(v0), torch.zeros_like(v0)
    states = [(u, v, m, mv, N, Nv)]
    for t in range(steps):
        th = thetas[t * nb:(t + 1) * nb]
        h = u @ xis.T / math.sqrt(d)
        c = (h > 0).to(D)
        gu = v[:, None] * (((th * c) @ xis) / (nb * math.sqrt(d)))
        gv = (th * torch.relu(h)).sum(1) / nb
        m, mv = b1 * m + (1 - b1) * gu, b1 * mv + (1 - b1) * gv
        N, Nv = torch.sqrt(b2 * N ** 2 + (1 - b2) * gu ** 2), torch.sqrt(b2 * Nv ** 2 + (1 - b2) * gv ** 2)
        c1, c2 = 1 - b1 ** (t + 1), 1 - b2 ** (t + 1)
        u = u - eta * (m / c1) / (N / math.sqrt(c2) + eps)
        v = v - eta * (mv / c1) / (Nv / math.sqrt(c2) + eps)
        states.append((u, v, m, mv, N, Nv))
    return states


def _frozen(z0, thetas, patterns, xis, eta, eps, betas, steps):
    """`Programs.TrainNoAtom.fz`: the Adam row map with the activation patterns frozen (any boolean patterns[s, b]);
    z = (u, v) in R^(d+1), gradient K_w z = (v w, <w, u>); returns (z, m, N) after `steps` steps."""
    b1, b2 = betas
    d = xis.shape[1]
    nb = xis.shape[0]
    z = z0
    m, N = torch.zeros_like(z0), torch.zeros_like(z0)
    for s in range(steps):
        th = thetas[s * nb:(s + 1) * nb]
        w = ((th * patterns[s]) @ xis) / (nb * math.sqrt(d))                 # (d,)
        g = torch.cat([z[:, d:d + 1] * w[None, :], (z[:, :d] @ w)[:, None]], dim=1)
        m = b1 * m + (1 - b1) * g
        N = torch.sqrt(b2 * N ** 2 + (1 - b2) * g ** 2)
        c1, c2 = 1 - b1 ** (s + 1), 1 - b2 ** (s + 1)
        z = z - eta * (m / c1) / (N / math.sqrt(c2) + eps)
    return z, m, N


def _train_adam(n, seed, eta, eps, steps, xis=XIS, ys=YS):
    """The executed run: the shipped `EngineOptimizer` Adam (lr eta, eps/n on U and v), mean batch loss."""
    U0, v0 = _draw(n, seed)
    U = U0.clone().requires_grad_(True)
    v = v0.clone().requires_grad_(True)
    opt = EngineOptimizer([{"optimizer": ADAM, "betas": BETAS, "params": [U], "direction": "adam", "lr": eta, "eps": eps / n},
                           {"optimizer": ADAM, "betas": BETAS, "params": [v], "direction": "adam", "lr": eta, "eps": eps / n}])
    chis = []
    for _ in range(steps):
        fs = torch.stack([_forward(U, v, xis[b]) for b in range(xis.shape[0])])
        chis.append((fs - ys).detach())
        opt.zero_grad()
        (0.5 * (fs - ys) ** 2).mean().backward()
        opt.step()
    return U.detach(), v.detach(), chis, (U0, v0)


EPS_A, ETA_A = 0.3, 0.01


def test_executed_adam_is_the_frozen_row_map():
    """`rowFS_eq_fz`: the shipped Adam run of every row equals the frozen map `fz` along the row's own pattern
    history (and the rescaled moments of `rsA`)."""
    n, steps = 40, 3
    U, v, chis, (U0, v0) = _train_adam(n, 5, ETA_A, EPS_A, steps)
    thetas = torch.cat(chis)
    rows = _adam_rows(U0, v0, thetas, XIS, ETA_A, EPS_A, BETAS, steps)
    assert torch.allclose(rows[-1][0], U, rtol=1e-9, atol=1e-11)
    assert torch.allclose(rows[-1][1], v, rtol=1e-9, atol=1e-11)
    z0 = torch.cat([U0, v0[:, None]], dim=1)
    # the actual pattern history differs from row to row: freeze row by row
    for i in range(n):
        pats = torch.stack([(rows[s][0][i] @ XIS.T / math.sqrt(D_IN) > 0).to(D) for s in range(steps)])
        z, m, N = _frozen(z0[i:i + 1], thetas, pats, XIS, ETA_A, EPS_A, BETAS, steps)
        assert torch.allclose(z[0, :D_IN], rows[-1][0][i], rtol=1e-9, atol=1e-11)
        assert abs(float(z[0, D_IN]) - float(rows[-1][1][i])) < 1e-10
        assert torch.allclose(m[0, :D_IN], rows[-1][2][i], rtol=1e-9, atol=1e-12)
        assert abs(float(N[0, D_IN]) - float(rows[-1][5][i])) < 1e-10


@pytest.mark.parametrize("eta,eps", [(0.02, 0.3), (0.1, 0.3), (0.5, 0.3), (0.05, 1.0)])
def test_frozen_map_lipschitz_bounds(eta, eps):
    """`fz_lip`: for every (also unrealised) pattern history, z_T - z_0 is a_T-Lipschitz, m_T mu_T-, N_T nu_T-Lipschitz
    in the initial row (sup norm), with the explicit recursion `lipSeq`."""
    steps = 3
    g = torch.Generator().manual_seed(11)
    M = 1.2
    thetas = (2 * torch.rand(steps * B, generator=g, dtype=D) - 1) * M
    R = _w_bound(float(thetas.abs().max()), XIS)
    seq = _lip_seq(R, eta, BETAS[0], BETAS[1], eps, steps)
    worst = [0.0, 0.0, 0.0]
    for trial in range(30):
        pats = (torch.rand(steps, B, generator=g, dtype=D) > 0.5).to(D)
        x = torch.randn(1, D_IN + 1, generator=g, dtype=D) * 2
        for scale in (1e-3, 1e-1, 1.0):
            y = x + scale * torch.randn(1, D_IN + 1, generator=g, dtype=D)
            zx, mx, Nx = _frozen(x, thetas, pats, XIS, eta, eps, BETAS, steps)
            zy, my, Ny = _frozen(y, thetas, pats, XIS, eta, eps, BETAS, steps)
            dx = float((x - y).abs().max())
            worst[0] = max(worst[0], float(((zx - x) - (zy - y)).abs().max()) / dx)
            worst[1] = max(worst[1], float((mx - my).abs().max()) / dx)
            worst[2] = max(worst[2], float((Nx - Ny).abs().max()) / dx)
    a, mu, nu = seq[-1]
    assert worst[0] <= a * (1 + 1e-9) and worst[1] <= mu * (1 + 1e-9) and worst[2] <= nu * (1 + 1e-9), (worst, seq[-1])
    assert worst[0] > 1e-4 * a                                         # the bound is not vacuous: the dependence exists


def test_adam_noatom_regime():
    """In the regime a_T < 1 (here eta = 0.01, eps = 0.3, T = 3) the limit pre-activations of the relu network
    trained by Adam have no mass at 0 at steps 0..T-1 (bounded density near 0), the executed chi_p converge to the
    row-program limit, and the larger eta of `test_programs_training` violates the sufficient condition."""
    steps = 3
    g = torch.Generator().manual_seed(21)
    N_rows = 300_000
    E = torch.randn(N_rows, D_IN + 1, generator=g, dtype=D)
    u0, v0 = E[:, :D_IN].contiguous(), E[:, D_IN].contiguous()
    thetas = torch.zeros(steps * B, dtype=D)
    for t in range(steps):
        st = _adam_rows(u0, v0, thetas, XIS, ETA_A, EPS_A, BETAS, t)[t]
        u, v = st[0], st[1]
        for b in range(B):
            thetas[t * B + b] = (v * torch.relu(u @ XIS[b] / math.sqrt(D_IN))).mean() - YS[b]
    M = float(thetas.abs().max()) + 0.5               # |l'| <= M along the run (squared loss on the bounded range)
    R = _w_bound(M, XIS)
    assert _lip_seq(R, ETA_A, BETAS[0], BETAS[1], EPS_A, steps)[-1][0] < 1.0
    assert _lip_seq(R, 0.5, BETAS[0], BETAS[1], 0.3, steps)[-1][0] > 1.0
    states = _adam_rows(u0, v0, thetas, XIS, ETA_A, EPS_A, BETAS, steps)
    widest, narrowest = 0.004, 0.001
    for t in range(steps):
        u = states[t][0]
        h = u @ XIS.T / math.sqrt(D_IN)
        for b in range(B):
            dens = [float((h[:, b].abs() < dl).to(D).mean()) / (2 * dl) for dl in (widest, 0.002, narrowest)]
            # nested window counts of N iid rows: multinomial variance of the density difference from the two counts
            # (inner window, and the ring between); bounded density is all the theory gives (the mask switches the
            # update at 0), its shape at the windows' scale a budget
            p_in = dens[2] * 2 * narrowest
            p_ring = dens[0] * 2 * widest - p_in
            a, c = 1 / (2 * narrowest) - 1 / (2 * widest), -1 / (2 * widest)
            variance = (a * a * p_in + c * c * p_ring - (a * p_in + c * p_ring) ** 2) / N_rows
            shape = DENSITY_SHAPE_BUDGET * dens[0]
            assert abs(dens[2] - dens[0]) < bands.z(steps * B) * math.sqrt(variance) + shape, (t, b, dens)
            assert dens[2] < 2.0, (t, b, dens)
            assert float((h[:, b].abs() < 1e-9).to(D).mean()) < 1e-5
    errs = []
    for n in (128, 1024, 4096):
        e = []
        for seed in range(2):
            _, _, chis, _ = _train_adam(n, 200 + seed, ETA_A, EPS_A, steps)
            e.append(float((torch.cat(chis) - thetas).abs().max()))
        errs.append(float(np.mean(e)))
    assert errs[2] < errs[0] and errs[2] < 0.03, errs

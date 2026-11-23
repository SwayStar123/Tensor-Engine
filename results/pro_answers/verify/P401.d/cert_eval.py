"""The two error certificates evaluated: where they certify rho_t >= rho_1 (kappa = 1), and at the shipped build's
constants (PR #383's test: n = 256, L = 4, the engine's coherent end). numpy only; constants read off harness.py's
build (printed by transfer_exec.py)."""
import functools

import numpy as np

import ref

BETAS, SIGMA1 = (0.9, 0.99), 1.2
_h, _hw = np.polynomial.hermite_e.hermegauss(80)
R_NODES, R_W = _h, _hw / _hw.sum()


@functools.cache
def V(T, eta, eps_hat, s=1.0):
    F = ref.F_single(R_NODES, np.ones(T), [eta] * T, BETAS, SIGMA1, s, eps_hat)
    return float(R_W @ F ** 2)


def certified(a, L, H, eta, eps_hat, b1=0.0):
    """Do astra (5)-(6) give kappa = 1 on t = 2..H, and does sol's check rho*_t - rho*_1 >= L (e_t + e_1) / (L - 1)?"""
    args = dict(sigma1=SIGMA1, sigma2=1.0, s=1.0, R=1.0, M=1.0, Mp=0.0)
    hi1 = ref.astra_cert(a, L, 1, [eta] * H, BETAS, eps_hat, V=V(1, eta, eps_hat), b1=b1, **args)[2]
    astra = all(ref.astra_cert(a, L, t, [eta] * H, BETAS, eps_hat, V=V(t, eta, eps_hat), b1=b1, **args)[1] >= hi1
                for t in range(2, H + 1))
    w = [ref.sol_cert(a, L, t, [eta] * H, BETAS, eps_hat, SIGMA1, 1.0, 1.0, 1.0, 1.0, 0.0, b=b1)
         for t in range(1, H + 1)]
    rs = [ref.rho_ref(V(t, eta, eps_hat), SIGMA1, 1.0) for t in range(1, H + 1)]
    return astra, all(rs[t] - rs[0] >= w[t] + w[0] for t in range(1, H))


def a_max(which, **kw):
    lo, hi = 1e-40, 1.0
    if not certified(lo, **kw)[which]:
        return 0.0
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if certified(mid, **kw)[which] else (lo, mid)
    return lo


print("## largest branch strength a = c L at which each certificate gives rho_t >= rho_1 for t <= H (W_a frozen)")
print("L   H    eta  eps_hat   a_max astra   a_max sol")
for L, H, eta, eps_hat in ((4, 6, 0.5, 0.5), (4, 6, 0.5, 1e-3), (4, 6, 0.5, 1e-11), (4, 20, 0.5, 0.5),
                           (64, 6, 0.5, 0.5), (4, 100, 0.05, 0.5), (4, 20, 0.4, 1e-11)):
    kw = dict(L=L, H=H, eta=eta, eps_hat=eps_hat)
    print(f"{L:<3d} {H:<4d} {eta:<5g} {eps_hat:<8g}  {a_max(0, **kw):.3e}     {a_max(1, **kw):.3e}")

print("\n## W_a trained: first-map budget b_1 = sum eta_1 C_1 (astra a_x >= b_1); certificates at a -> 0, eps_hat = 0.5")
for eta1 in (1e-4, 1e-3, 1e-2, 0.5):
    H = 6
    b1 = sum(eta1 * ref.C(BETAS, t) for t in range(1, H + 1))
    print(f"eta_1 = {eta1:g}: b_1 = {b1:.4f}; kappa = 1 certified (astra, sol) at a = 1e-30: "
          f"{certified(1e-30, L=4, H=H, eta=0.5, eps_hat=0.5, b1=b1)}")

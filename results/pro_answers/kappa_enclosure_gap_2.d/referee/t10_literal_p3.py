"""Phase 2 check of literal.md Prop. P(iii): is sup_Delta |L_Delta Z^tau| <= rho^2 (1+rho)(c1 + c2/tau) Pi with Pi of
degree 4 in the inverse norms and at most the square of each?

Rows of 2, D = 16, H = 1, entry (1, 1): Z_11 has the single bracket gamma = <g_10, g_11> (literal.md 4.1).  At a zero
of gamma, L_Delta Z^tau contains (1/2) a_tau''(0) psi * 2 Delta_01 <grad_{k_0} gamma, grad_{k_1} gamma> = psi Delta_01 <.,.>/tau,
and grad_{k_0} gamma ~ r_0^2 r_1, grad_{k_1} gamma ~ r_0 r_1^2.  Scaling k_0, k_1 -> c k_0, c k_1 keeps the directions (so A,
psi and gamma = 0 are unchanged) and multiplies every degree-4 monomial with at most squares by at most c^-4.
"""
import importlib.util
import pathlib

import torch

torch.set_num_threads(1)
HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("zlit", HERE.parent / "literal" / "zlit.py")
zlit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zlit)
DT = torch.float64
r, D, H, T = 2, 16, 1, 4
gen = torch.Generator().manual_seed(5)
C = torch.eye(T, dtype=DT) * 0.5 + 0.5
rho = 0.02
e = rho * (1 - torch.eye(T, dtype=DT))
q = torch.randn(1, H, T, D, generator=gen, dtype=DT)
k = torch.randn(1, T, D, generator=gen, dtype=DT)


def gamma(kk):
    A, g, _, _ = zlit.row(q, kk, 1, r)
    return (g[0, 0, 0] * g[0, 0, 1]).sum()


# a zero of gamma: g_11 = P_{k_1} y / |k_1| with y = R_1^T q~_1; rotate the direction of k_1 in the plane spanned by
# g_10 and a random vector until <g_10, g_11> changes sign, then bisect on the angle
g10 = zlit.row(q, k, 1, r)[1][0, 0, 0]
b1 = g10 / g10.norm()
b2 = torch.randn(D, generator=gen, dtype=DT)
b2 = b2 - (b2 @ b1) * b1
b2 = b2 / b2.norm()
norm1 = k[0, 1].norm()


def k_at(phi):
    kk = k.clone()
    kk[0, 1] = norm1 * (torch.cos(torch.tensor(phi, dtype=DT)) * b1 + torch.sin(torch.tensor(phi, dtype=DT)) * b2)
    return kk


grid = [i * 3.141592653589793 / 200 for i in range(201)]
vals = [gamma(k_at(p)).item() for p in grid]
i0 = next(i for i in range(200) if vals[i] * vals[i + 1] < 0)
lo, hi = grid[i0], grid[i0 + 1]
for it in range(100):
    mid = (lo + hi) / 2
    if gamma(k_at(mid)).item() * vals[i0] > 0:
        lo = mid
    else:
        hi = mid
k0 = k_at(lo)
print(f"gamma at the base point: {gamma(k0).item():.3e}; norms^2 of k_0, k_1: {(k0[0, 0]**2).sum().item():.2f}, {(k0[0, 1]**2).sum().item():.2f}")


def LZ(kk, tau):
    """sum_i d^2 Z^tau / dk_{0,i} dk_{1,i}  (= L_Delta Z^tau for Delta = E_01 + E_10; Z_11 does not depend on q_0)."""
    f = lambda z: zlit.Z_entry(q, z.reshape(1, T, D), C, e, 1, 1, r, tau=tau)[0]
    Hs = torch.autograd.functional.hessian(f, kk.reshape(-1)).reshape(T, D, T, D)
    return torch.einsum('ii->', Hs[0, :, 1, :])


print(" c      tau     tau*|L Z^tau|     ratio to c=1    c^-4     c^-6     |gamma|/tau")
for tau in (1e-3, 1e-4):
    base = None
    for c in (1.0, 0.5, 0.25, 0.125):
        kc = k0.clone()
        kc[0, 0] *= c
        kc[0, 1] *= c
        v = abs(LZ(kc, tau).item()) * tau
        base = v if base is None else base
        print(f" {c:<6} {tau:<7} {v:.6e}     {v / base:10.2f}   {c**-4:7.0f}  {c**-6:8.0f}   {abs(gamma(kc).item()) / tau:.1e}")
print("If P(iii) held with a degree-4 Pi (at most squares), tau*|L Z^tau| could grow at most like c^-4.")

"""alpha=1 (c=c0/L, L=inf) limit of the T=1 sign step for units of ReLU-MLP and/or uniform-attention sub-blocks on S
positions, scalar readout (ATTN2.md C.1). Written independently of round 1's mixed.py. numpy only."""
import numpy as np
from math import sqrt, pi
import torch
torch.set_num_threads(2)
K2 = sqrt(2 / pi)
_erf = lambda x: torch.erf(torch.from_numpy(np.ascontiguousarray(x))).numpy()
Phi = lambda x: 0.5 * (1 + _erf(x / sqrt(2)))
phi = lambda x: np.exp(-0.5 * x * x) / sqrt(2 * pi)
G1 = lambda u: phi(u) + u * Phi(u)
G2 = lambda u: (1 + u * u) * Phi(u) + u * phi(u)

def limit(kind, c0, rho0, chi, par, q0=1.0, m=120, M=40_000, seed=0, full=False):
    rho0 = np.asarray(rho0, float); chi = np.asarray(chi, float); S = len(chi)
    s1, s2, e1, e2 = par.get('s1', 1), par.get('s2', 1), par.get('eta1', 0), par.get('eta2', 0)
    sV, sO, eV, eO = par.get('sV', 1), par.get('sO', 1), par.get('etaV', 0), par.get('etaO', 0)
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((M // 2, S)); g = np.concatenate([g, -g])
    zeta = s1 * g @ np.linalg.cholesky(rho0 + 1e-12 * np.eye(S)).T
    X = np.maximum(zeta, 0) @ chi
    sgn = np.sign(X)
    w = (zeta > 0) * chi
    wn = np.sqrt(np.maximum(np.einsum('ms,st,mt->m', w, rho0, w), 0))
    th = K2 * np.where(wn[:, None] > 0, (w @ rho0) / np.maximum(wn, 1e-300)[:, None], 0.0)     # Theta_j / omega_j
    rb = rho0.mean(); chibar = chi.mean()
    Mm = np.array([[1, K2], [K2, 1]])
    def rates(C):                       # C: (S,2) = (int al_j, int be_j)
        e = np.einsum('ja,ab,kb->jk', C, Mm, C)
        Sn = np.sqrt(q0 + c0 * c0 * np.diag(e)); om = sqrt(q0) / Sn
        A = np.zeros((S, 2)); noise = np.zeros(S)
        if 'm' in kind:
            sd = s1 * np.sqrt(np.maximum(1 - om * om, 1e-14))
            lo, hi = (om * zeta - e1 * om * th) / sd, (om * zeta + e1 * om * th) / sd
            glo, ghi = sd * G1(lo), sd * G1(hi)
            A[:, 1] += e2 * (sgn[:, None] * (glo + ghi)).mean(0) / 2
            A[:, 0] += s2 * K2 * (ghi - glo).mean(0) / 2
            noise += s2 * s2 * (sd * sd * (G2(lo) + G2(hi))).mean(0) / 2
        if 'a' in kind and chibar != 0:
            lam = (om[:, None] * rho0).mean()
            ww = np.sign(chibar) * lam / sqrt(rb)
            A[:, 0] += eV * sO * (2 / pi) * ww; A[:, 1] += eO * sV * K2 * ww
            r1 = (q0 * rho0 + c0 * c0 * e) / np.outer(Sn, Sn)
            noise += (sV * sO) ** 2 * r1.mean() + (2 / pi) * sO * sO * eV * eV * ww * ww
        elif 'a' in kind:
            r1 = (q0 * rho0 + c0 * c0 * e) / np.outer(Sn, Sn)
            noise += (sV * sO) ** 2 * r1.mean()
        return A, noise.sum() + np.einsum('ja,ab,jb->', A, Mm, A), om
    C = np.zeros((S, 2)); den = 0.0
    u = np.linspace(0, 1, m + 1); tau = u * u                       # fine steps near tau=0 (boundary layer at large c0)
    for i in range(m):
        h = tau[i + 1] - tau[i]
        A, _, _ = rates(C)
        A2, d, om = rates(C + 0.5 * h * A)
        C, den = C + h * A2, den + h * d
    rho = np.einsum('ja,ab,jb->', C, Mm, C) / den
    return (rho, C, om, sgn.mean()) if full else rho

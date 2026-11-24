"""Independent re-implementation of the S2 pair (b): SGD rate-additive modes, exact second-moment recursion."""
import numpy as np
from scipy.optimize import minimize_scalar
T = 128
t = np.arange(T); wu = max(1, round(0.02 * T))
S = np.where(t < wu, (t + 1) / wu, 0.1 + 0.45 * (1 + np.cos(np.pi * np.clip((t - wu) / (T - wu), 0, 1))))

def F(theta, lam, e0, s2):
    mu = (2.0 ** (np.asarray(theta) * np.ones(lam.shape[0]))) @ lam
    q = e0.copy()
    for s in S:
        m = s * mu
        q = q * (1 - m) ** 2 + m * m * s2
    return 0.5 * q.sum()

def sopt(lam, e0, s2, d):
    r = minimize_scalar(lambda s: F(s + d, lam, e0, s2), bounds=(-8, 2), method='bounded', options=dict(xatol=1e-12))
    return r.x

def report(name, lam, e0, s2):
    G = lam.shape[0]
    s0 = sopt(lam, e0, s2, np.zeros(G))
    h = 2e-3
    one = np.ones(G)
    Hrow = []
    for g in range(G):
        e = np.zeros(G); e[g] = h
        Hrow.append((F(s0 + h + e, lam, e0, s2) - F(s0 + h - e, lam, e0, s2) - F(s0 - h + e, lam, e0, s2) + F(s0 - h - e, lam, e0, s2)) / (4 * h * h))
    c = (F(s0 + h, lam, e0, s2) - 2 * F(s0 * one, lam, e0, s2) + F(s0 - h, lam, e0, s2)) / h ** 2
    w = np.array(Hrow) / c
    shifts = {}
    for d in (0.1, 0.02):
        e = np.zeros(G); e[0] = d
        sp = sopt(lam, e0, s2, e) - s0
        sm = sopt(lam, e0, s2, -e) - s0
        shifts[d] = (-sp / d, sm / d, -(sp - sm) / (2 * d))
    # lr-free step-1 statistics of group 0 (SGD, expectation): gain, own curvature, noise, shares
    gain = lam @ e0
    row = lam @ (lam.sum(0) * (e0 + s2))
    print(f"[{name}] s0={s0:+.4f} c={c:.5f} w={np.round(w,4)} sum={w.sum():.4f}")
    for d, v in shifts.items():
        print(f"    direct shift /delta at delta=+{d}: {v[0]:.4f}, at -{d}: {v[1]:.4f}, symmetric: {v[2]:.4f}")
    print(f"    g gain {gain[0]:.5f} own curv {(lam[0]**2*(e0+s2)).sum():.5f} noise {(lam[0]**2*s2).sum():.5f} gain share {gain[0]/gain.sum():.5f} row share {row[0]/row.sum():.5f} L0 {0.5*e0.sum():.5f}")
    print(f"    at the tuned lr eta*=2^s0: g gain {gain[0]*2**s0:.5f}, own curv {(lam[0]**2*(e0+s2)).sum()*4**s0:.5f}")
    return w

lamA = np.array([[0.3477, 0, 0], [0.0298, 0.1291, 1.9235]]); eA = np.array([4.2304, 0.1571, 1.51]); sA = np.array([0.5, 0.5, 0.5])
lamB = np.array([[0.3477, 0, 0, 0], [0.0298, 0.3018, 0.6672, 1.9953]]); eB = np.array([4.2304, 0.0348, 0.258, 1.3743])
sB = np.array([0.5, 0.4113, 0.4113, 0.4113])
print("matching (rest modes only): sum e", eA[1:].sum(), eB[1:].sum(), "| sum lam e", lamA[1,1:]@eA[1:], lamB[1,1:]@eB[1:],
      "| sum lam^2 e", lamA[1,1:]**2@eA[1:], lamB[1,1:]**2@eB[1:], "| sum lam^2 s2", lamA[1,1:]**2@sA[1:], lamB[1,1:]**2@sB[1:])
report("A", lamA, eA, sA)
report("B", lamB, eB, sB)

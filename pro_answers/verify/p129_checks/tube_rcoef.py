"""Coefficient-dependence part of the defect derivative (sec 8.3 limitation 3): f_ts = sum_uv R_uv(C) p_tu p_sv, so
D_R delta_ts [dR] = sum_uv dR_uv E[p_tu p_sv - P5(p_tu p_sv)] =: <G_ts, dR>. T = 8, centre C = c_0.  Then the F->F operator norm of
dC -> alpha^2 (<G_ts, DR[dC]>)_ts (exact, symmetric-isometric coordinates)."""
import math
import time
import sys
import numpy as np
from common import check, summary, A_of, R_of
from headlaw import D, EPS, cov_C, causal_a, closure
from tube_eta_lib import taylor_fn

T = 8; NP = int(sys.argv[1]); LAYER = int(sys.argv[2]) if len(sys.argv) > 2 else 0
K = 5
C = cov_C(T)
for _ in range(LAYER):
    C = C + 0.25 * closure(C, 1.0)
R, A = R_of(C, EPS), A_of(C, EPS)
mask = np.tril(np.ones((T, T), bool))
taylor = taylor_fn(T, mask)
rng = np.random.default_rng(99 + LAYER)
G = np.zeros((T, T, T, T)); G2 = np.zeros((T, T, T, T))
done = 0; t0 = time.time()
while done < NP:
    B = min(1000, NP - done)
    X = (A @ rng.standard_normal((B, T, D))) @ (A @ rng.standard_normal((B, T, D))).swapaxes(-1, -2) / D
    c = taylor(X)
    res = 0.0
    polys = {1: 0.0, -1: 0.0}
    for sg in (1.0, -1.0):
        Z = np.where(mask, sg * X, -np.inf)
        P = np.exp(Z - Z.max(-1, keepdims=True)); P /= P.sum(-1, keepdims=True)
        out = np.einsum("btu,bsv->btsuv", P, P)
        for i in range(K + 1):
            for j in range(K + 1 - i):
                out -= (sg ** (i + j)) * np.einsum("btu,bsv->btsuv", c[i], c[j])
        res = res + out / 2
    G += res.sum(0); G2 += (res ** 2).sum(0)
    done += B
G /= NP
se = np.sqrt(np.maximum(G2 / NP - G ** 2, 0) / NP)
print(f"G_ts(u,v) = E[p_tu p_sv - P5] over {NP} antithetic pairs, {time.time() - t0:.0f}s; max |G| {np.abs(G).max():.2e}, max se {se.max():.1e}, median |G|/se over nonzero entries {np.median(np.abs(G)[se > 0] / se[se > 0]):.1f}")
# noise floor: Frobenius of se tensor vs of G
print(f"  ||G||_F {np.linalg.norm(G):.3e}; ||se||_F (noise floor of ||G||) {np.linalg.norm(se):.3e}")
iu = np.triu_indices(T); NS = len(iu[0])
w = np.where(iu[0] == iu[1], 1.0, math.sqrt(2))
def vec(S): return S[iu] * w
def mat(v):
    S = np.zeros((T, T)); S[iu] = v / w
    return S + np.triu(S, 1).T
def DR(dC, h=1e-6): return (R_of(C + h * dC, EPS) - R_of(C - h * dC, EPS)) / (2 * h)
def defect_deriv(dC, Gt=G):
    dR = DR(dC)
    out = np.einsum("tsuv,uv->ts", Gt, dR)
    return out
al2 = 0.25
M = np.array([vec(al2 * defect_deriv(mat(e))) for e in np.eye(NS)]).T
sv = np.linalg.svd(M, compute_uv=False)
# the map is only defined for t,s with G_ts; Omega is symmetric: symmetrise output
Ms = np.array([vec(al2 * (lambda o: (o + o.T) / 2)(defect_deriv(mat(e)))) for e in np.eye(NS)]).T
svs = np.linalg.svd(Ms, compute_uv=False)
# noise-floor control: same operator built from G + noise of size se (what the measurement can not resolve)
noise = rng.standard_normal(G.shape) * se
Mn = np.array([vec(al2 * (lambda o: (o + o.T) / 2)(defect_deriv(mat(e), noise))) for e in np.eye(NS)]).T
print(f"alpha^2 ||D_R delta||_F->F (coefficient part, symmetrised output) = {svs[0]:.3e}   (unsymmetrised {sv[0]:.3e}); pure-noise control operator norm {np.linalg.norm(Mn, 2):.3e}")
print(f"  compare P127 measured ||D(F-F_closure)|| 1e-4..3e-4 (all parts), j = 1.2-1.3")

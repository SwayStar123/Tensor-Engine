"""P129 sec 8: per-entry residual h_ts = f_ts - P_{<=5}[f_ts] on the toy; mean delta_ts, eta_ts = sqrt(Var h), tails.
usage: tube_eta.py T NPAIRS [layer]   (layer l: centre = closure trajectory c_l, alpha^2 = 1/4). Antithetic pairs (X,-X)."""
import sys
import time
import numpy as np
from common import check, summary, A_of, R_of
from headlaw import D, EPS, cov_C, causal_a, closure

T = int(sys.argv[1]); NP = int(sys.argv[2]); LAYER = int(sys.argv[3]) if len(sys.argv) > 3 else 0
NC, K = 32, 5
TH = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
C = cov_C(T)
for _ in range(LAYER):
    C = C + 0.25 * closure(C, 1.0)
R, A = R_of(C, EPS), A_of(C, EPS)
a = causal_a(T)
mask = np.tril(np.ones((T, T), bool))
ang = np.exp(2j * np.pi * np.arange(NC) / NC)


def taylor(X):
    """c[k] = k-th pathwise Taylor coefficient in theta of softmax(theta X) (Cauchy contour radius 1/range), k <= K."""
    rg = np.where(mask, X, -np.inf).max(-1) - np.where(mask, X, np.inf).min(-1)
    rad = 1.0 / np.maximum(rg, 1e-2)
    th = rad[..., None] * ang
    m4 = mask[None, :, :, None]
    Z = np.where(m4, th[:, :, None, :] * X[..., None], 0)
    Z = Z - np.where(m4, Z.real, -np.inf).max(2, keepdims=True)
    P = np.where(m4, np.exp(Z), 0)
    P = P / P.sum(2, keepdims=True)
    return np.array([((P * ang ** (-k)).mean(-1) / rad[..., None] ** k).real for k in range(K + 1)])


def softmax(Z):
    Z = np.where(mask, Z, -np.inf)
    P = np.exp(Z - Z.max(-1, keepdims=True))
    return P / P.sum(-1, keepdims=True)


iu = np.tril_indices(T)
NE = len(iu[0])
acc = {k: np.zeros(NE) for k in ("m", "q", "m2", "q2", "h4", "hmax", "m_h0", "q_h0", "m_h1", "q_h1", "n_h0", "n_h1", "P4m", "P4m2")}
acc["hmax"] = np.zeros(NE)
rng = np.random.default_rng(1234 + T + 7 * LAYER)
batch = max(100, 40000 // T ** 2 * 8 // 8)
batch = {8: 5000, 16: 2000, 32: 500, 64: 100}.get(T, 200)
t0 = time.time(); done = 0; ib = 0
while done < NP:
    B = min(batch, NP - done)
    X = (A @ rng.standard_normal((B, T, D))) @ (A @ rng.standard_normal((B, T, D))).swapaxes(-1, -2) / D
    c = taylor(TH * X)       # coefficients of softmax(theta' X) in theta' with theta' scaled: c_k * (TH)^k
    c = c * (1.0) ** 0       # series in unit steps of the scaled score TH*X (theta=1)
    Rc = np.einsum("kbtu,uv->kbtv", c, R)
    S = np.zeros((K + 1, B, T, T))
    for i in range(K + 1):
        for j in range(K + 1 - i):
            S[i + j] += c[i] @ Rc[j].swapaxes(-1, -2)
    S4 = S[:5].sum(0)                                   # P_{<=4}[f]
    hs = []
    for sg in (1.0, -1.0):
        Pp = softmax(sg * TH * X)
        f = (Pp @ R) @ Pp.swapaxes(-1, -2)
        poly = sum((sg ** n) * S[n] for n in range(K + 1))
        hs.append(f - poly)
    hv = [h[:, iu[0], iu[1]] for h in hs]
    m = (hv[0] + hv[1]) / 2
    q = (hv[0] ** 2 + hv[1] ** 2) / 2
    acc["m"] += m.sum(0); acc["m2"] += (m * m).sum(0)
    acc["q"] += q.sum(0); acc["q2"] += (q * q).sum(0)
    acc["h4"] += ((hv[0] ** 4 + hv[1] ** 4) / 2).sum(0)
    acc["hmax"] = np.maximum(acc["hmax"], np.maximum(np.abs(hv[0]), np.abs(hv[1])).max(0))
    h_ = ib % 2
    acc[f"m_h{h_}"] += m.sum(0); acc[f"q_h{h_}"] += q.sum(0); acc[f"n_h{h_}"] += B
    p4 = ((S4 + (S[:5] * (-1.0) ** np.arange(5)[:, None, None, None]).sum(0)) / 2)[:, iu[0], iu[1]]
    acc["P4m"] += p4.sum(0); acc["P4m2"] += (p4 * p4).sum(0)
    done += B; ib += 1
    if ib % 20 == 0:
        print(f"  T={T} {done}/{NP} pairs {time.time() - t0:.0f}s", flush=True)
n = NP
mean = acc["m"] / n; se_m = np.sqrt(np.maximum(acc["m2"] / n - mean ** 2, 0) / n)
e2 = acc["q"] / n; se_e2 = np.sqrt(np.maximum(acc["q2"] / n - e2 ** 2, 0) / n)
eta2 = e2 - mean ** 2            # Var h = E h^2 - (E h)^2
eta = np.sqrt(np.maximum(eta2, 0))
nz = eta > 1e-12          # row 0 / (0,0) is deterministic
eta_E = np.sqrt(e2)
kurt = (acc["h4"] / n) / e2 ** 2
split = np.sqrt(acc["q_h0"] / acc["n_h0"]) / np.sqrt(acc["q_h1"] / acc["n_h1"])
rel_se = se_e2 / e2 / 2
np.savez(f"tube_eta_T{T}_L{LAYER}_th{TH:g}.npz", T=T, NP=n, iu=np.array(iu), mean=mean, se_mean=se_m, eta=eta, eta_E=eta_E, kurt=kurt, hmax=acc["hmax"], split=split, rel_se=rel_se, P4m=acc["P4m"] / n)
print(f"\nT={T} layer={LAYER} theta={TH}: {n} antithetic pairs ({2 * n} heads), {time.time() - t0:.0f}s")
eta, eta_E, mean, se_m, kurt, rel_se, split = eta[nz], eta_E[nz], mean[nz], se_m[nz], kurt[nz], rel_se[nz], split[nz]
hmx = acc["hmax"][nz]
print(f"  eta_ts = sqrt(Var h): max {eta.max():.3e}, median {np.median(eta):.3e}, mean {eta.mean():.3e}, rms {np.sqrt((eta ** 2).mean()):.3e}; sqrt(E h^2) max {eta_E.max():.3e}  ({nz.sum()} random entries of {NE})")
print(f"  mean delta_ts: max |mean| {np.abs(mean).max():.3e}, median |mean| {np.median(np.abs(mean)):.3e}; max se_mean {se_m.max():.1e}; median |mean|/se {np.median(np.abs(mean) / se_m):.1f}")
print(f"  tails: E h^4/(E h^2)^2 median {np.median(kurt):.0f}, max {kurt.max():.0f}; max|h|/eta median {np.median(hmx / eta):.0f}, max {np.max(hmx / eta):.0f}")
print(f"  MC se of eta (relative, from variance of h^2): median {np.median(rel_se):.3f}, max {rel_se.max():.3f}; split-half eta ratio: median {np.median(split):.3f}, min {split.min():.3f}, max {split.max():.3f}")
iw = np.flatnonzero(nz)[np.argmax(eta)]
print(f"  worst entry (t,s)=({iu[0][iw]},{iu[1][iw]}): eta {eta.max():.3e}")
if T <= 16:
    from w4_omega4 import omega4
    Om4 = omega4(R, D)
    exact = (closure(C, 1.0) + Om4)[iu]
    est = acc["P4m"] / n
    se4 = np.sqrt(np.maximum(acc["P4m2"] / n - est ** 2, 0) / n)
    ok4 = nz & (se4 > 1e-12)
    z4 = (est - exact)[ok4] / se4[ok4]
    print(f"  pipeline check: MC mean of P_<=4 pathwise poly vs closure+Omega4 exact: max |diff| {np.abs(est - exact)[nz].max():.2e}, max z {np.abs(z4).max():.1f}, rms z {np.sqrt((z4 ** 2).mean()):.2f}")
summary()

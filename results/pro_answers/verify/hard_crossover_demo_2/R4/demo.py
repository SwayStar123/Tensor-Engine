"""Leading-order (zero branch share) kernels of the joint row at a given batch on the real token law.

Stream at init = token embedding, so every token-determined group's coherent stream step is along the token-aggregated
cotangent  D_{x,i} = sum_{p: tok_p = x} d_{p,i},  d_p = U^T e_p,  e_p = softmax - onehot(y_p)  (uniform softmax at init):
D_{.,i} = -Nbar U_{.,i},  Nbar[x, v] = N[x, v] - c_x / V,  N the batch's (current token, next token) count table.
All kernels are sums over that sparse table (declared: the corpus windows, the unigram table for H).

    python demo.py B S NBATCH [MC]
"""
import sys, math, json
import numpy as np
import scipy.sparse as sp
B, S, NB = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
MC = int(sys.argv[4]) if len(sys.argv) > 4 else 64
D = "<scratch>/work/DATA/"
tok = np.load(D + "tokens.npy", mmap_mode="r")
pi = np.load(D + "unigram.npy").astype(np.float64); pi /= pi.sum()
V = len(pi); c = 2 / math.pi
pi2, pi3 = (pi**2).sum(), (pi**3).sum()
rows = []
for b in range(NB):
    rng = np.random.default_rng(4242 + b)
    offs = rng.integers(0, len(tok) - S - 2, size=B)
    w = np.stack([np.asarray(tok[o:o + S + 1], dtype=np.int64) for o in offs])
    x, y = w[:, :-1].ravel(), w[:, 1:].ravel()
    P = len(x)
    N = sp.coo_matrix((np.ones(P), (x, y)), shape=(V, V)).tocsr()
    N.sum_duplicates()
    cx = np.asarray(N.sum(1)).ravel(); a = cx / V
    N2 = N.multiply(N)
    row2 = np.asarray(N2.sum(1)).ravel() - cx**2 / V                   # |Nbar_x|^2
    T = row2.sum()
    Ps_roe = P * T / (cx * row2).sum()
    # H(unigram) forms per row x: Nbar_x H Nbar_x^T
    q1 = np.asarray(N2 @ pi).ravel() - 2 * a * np.asarray(N @ pi).ravel() + a**2
    m1 = np.asarray(N @ pi).ravel() - a
    rowH = q1 - m1**2
    chiH = (cx * rowH).sum() / (P * T)
    n2H = (1 - pi2) * (cx * row2).sum() / (P * T) / chiH               # fan-out fan of the coherent stream in H
    # column norms sigma_v (head rows, uniform softmax): sigma_v^2 = sum_x Nbar_xv^2
    col2 = np.asarray(N2.sum(0)).ravel() - 2 * np.asarray(N.T @ a).ravel() + (a**2).sum()
    sig = np.sqrt(col2)
    # head x stream cross kernels: X_M = sum_x c_x (Nbar_x / sigma)^T M Nbar_x / (P sqrt T)
    wF = 1 / sig
    xF = np.asarray(N2 @ wF).ravel() - 2 * a * np.asarray(N @ wF).ravel() + a**2 * wF.sum()
    wH = pi / sig
    xH1 = np.asarray(N2 @ wH).ravel() - 2 * a * np.asarray(N @ wH).ravel() + a**2 * wH.sum()
    xH2 = (np.asarray(N @ wH).ravel() - a * wH.sum()) * m1
    XF = (cx * xF).sum() / (P * math.sqrt(T))
    XH = (cx * (xH1 - xH2)).sum() / (P * math.sqrt(T))
    # head own counts: uniform rows (non-empty), pi-weighted rows:  1/P_v = sum_x c_x Nbar_xv^2 / (P sigma_v^2)
    cn2 = np.asarray(N2.T @ cx).ravel() - 2 * np.asarray(N.T @ (a * cx)).ravel() + (a**2 * cx).sum()
    invPv = cn2 / (P * col2)
    hit = np.asarray(N.sum(0)).ravel() > 0
    Ph_unif_all = 1 / invPv.mean(); Ph_hit = 1 / invPv[hit].mean(); Ph_pi = 1 / (pi * invPv).sum()
    # exact (expectation of the ratio) token count for a Gaussian readout row: D = Nbar u
    r = np.random.default_rng(99 + b)
    acc = []
    for _ in range(MC):
        u = r.standard_normal(V)
        Dv = N @ u - a * u.sum()
        acc.append((cx * Dv**2).sum() / (P * (Dv**2).sum()))
    Ps_exact = 1 / np.mean(acc); Ps_se = np.std(acc, ddof=1) / math.sqrt(MC) * Ps_exact**2
    rows.append(dict(P=P, tokens=int((cx > 0).sum()), Ps_roe=Ps_roe, Ps_exact=Ps_exact, Ps_se=Ps_se, chiH=chiH, n2H=n2H,
                     XF=XF, XH=XH, Ph_unif_all=Ph_unif_all, Ph_hit=Ph_hit, Ph_pi=Ph_pi, T=T,
                     coll=float((cx**2).sum() / P**2), empty=float(1 - hit.mean()), head_gain=float(sig.sum() / P), stream_gain=float(math.sqrt(T) / P)))
    print(json.dumps(rows[-1]), flush=True)
keys = [k for k in rows[0] if k not in ("P",)]
print("MEAN", json.dumps({k: float(np.mean([r_[k] for r_ in rows])) for k in keys}))
print("SE", json.dumps({k: float(np.std([r_[k] for r_ in rows], ddof=1) / math.sqrt(NB)) if NB > 1 else None for k in keys}))
print("V_eff^H formula (1-pi2)/(pi2-pi3) =", (1 - pi2) / (pi2 - pi3))

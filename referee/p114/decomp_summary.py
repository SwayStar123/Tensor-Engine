"""Summary of p83decomp sweeps: the exact-readout frozen gain A0 and frozen GGN B0 = P1 + P2 + P3 of (4.1)-(4.2)
against the width limit (resmlp.Setup.limit), and the (7.9) split of n (E B0 - b_inf) into
  bias      n [(1/K) sum w w r.r E trB_s E trB_t - b_inf]   (k_s beta_t + beta_s k_t),
  Sigma     n (1/K) sum w w r.r Cov(trB_s, trB_t)          (trace fluctuation),
  d, e      n E P2, n E P3                                  (readout Wishart terms tr(B_s B_t), (K-1) tr(B_s B_t^T)).
Compared with P83's realised coefficient of E b (2.04e-3 +- 0.15e-3) and its network-curvature term n E[r.W]."""
import glob
import json
import numpy as np
from resmlp import Setup

st = Setup(act="tanh", L=2, ell=0)
lim = st.limit()
K, B = st.K, st.B
w = np.full(B, 1 / B)
rr = st.r0[:, :B].T @ st.r0[:, :B]
Wt = np.outer(w, w) * rr / K
print(f"b_inf {lim['b']:.6e}, a_inf {lim['a']:.6e}")
rows = {}
for f in glob.glob("logs/decomp_*.json"):
    d = json.load(open(f))
    rows.setdefault(d["n"], []).extend(d["rows"])
out = []
for n in sorted(rows):
    x = np.array(rows[n])
    N = len(x)
    A0, P1, P2, P3, tr = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4:]
    B0 = P1 + P2 + P3
    se = lambda v: v.std() / np.sqrt(N)
    Etr = tr.mean(0)
    bias = n * ((Wt * np.outer(Etr, Etr)).sum() - lim["b"])
    sig = n * (Wt * np.cov(tr.T)).sum()
    out.append((n, n * (B0.mean() - lim["b"]), n * se(B0), n * (A0.mean() - lim["a"]), n * se(A0), bias, sig,
                n * P2.mean(), n * P3.mean()))
    print(f"n={n:5d} tapes={N:5d}: n(E B0 - b_inf) = {out[-1][1]:.3e} ± {out[-1][2]:.1e} "
          f"[{out[-1][1] / lim['b']:.2f} b_inf];  n(E A0 - a_inf) = {out[-1][3]:.3e} ± {out[-1][4]:.1e};  "
          f"split: bias {bias:.2e}, Sigma {sig:.2e}, d {out[-1][7]:.2e}, e {out[-1][8]:.2e}")

"""P83's network (resmlp): per draw, with antithetic readout pairs, the realised GGN T^T H(f) T, the frozen GGN
T0^T H0 T0, and the network-curvature term r.W; their difference has small variance, so the 1/n coefficient of the
realised-residual (logit) part of the GGN is measured directly. Usage: python p83real.py n pairs seed"""
import sys
import json
import numpy as np
from resmlp import Setup

n, pairs, seed = (int(a) for a in sys.argv[1:4])
st = Setup(act="tanh", L=2, ell=0)
rng = np.random.default_rng(31337 + 7 * n + seed)
K = st.K
H0 = np.eye(K) / K - 1 / K ** 2
S = max(1, min(64, int(3e8 / (n * n * 8 * 6))))
rows = []
while len(rows) < pairs:
    W0, U, D, R = st.draw(n, S, rng)
    acc = []
    for sg in (1, -1):
        o = st.jets((W0, U, D, sg * R))
        f, T, Wn, T0 = o["f"], o["T"], o["W"], o["T0"]
        p = np.exp(f - f.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        r = p.copy()
        r[:, st.y[st.B]] -= 1
        H = np.einsum("sa,ab->sab", p, np.eye(K)) - np.einsum("sa,sb->sab", p, p)
        acc.append(np.stack([np.einsum("sa,sab,sb->s", T, H, T), np.einsum("sa,ab,sb->s", T0, H0, T0),
                             (r * Wn).sum(1)], 1))
    rows.extend((0.5 * (acc[0] + acc[1])).tolist())
x = np.array(rows)
json.dump({"n": n, "rows": rows}, open(f"logs/real_{n}_{seed}.json", "w"))
d = x[:, 0] - x[:, 1]
print(n, len(x), f"n E[ggn - ggn0] = {n * d.mean():.3e} ± {n * d.std() / np.sqrt(len(d)):.1e};  n E[r.W] = "
      f"{n * x[:, 2].mean():.3e} ± {n * x[:, 2].std() / np.sqrt(len(d)):.1e}", flush=True)

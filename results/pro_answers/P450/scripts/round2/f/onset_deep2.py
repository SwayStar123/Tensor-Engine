"""Deep-linear onset (Thm 2.2) in the regime |f0| << eps: L = 2, all layers trained, implicit rank-one updates
(W_t x = W_0 x - sum_s c_s g_s (h_s . x)/n), float32 W_0, kappa* = r + 1 = 2.5, eps = 0.05.
Reports tau - ln(eps/|f0|)/ln r (should be O(1), n-stable) and the non-escapes."""
import numpy as np

rng = np.random.default_rng(5)
L, r, eps = 2, 1.5, 0.05
eta = (r + 1) / (L + 2)


class Mat:
    def __init__(self, n):
        self.n, self.W0, self.up = n, rng.standard_normal((n, n), dtype=np.float32) / np.float32(np.sqrt(n)), []

    def mul(self, x):
        y = (self.W0 @ x.astype(np.float32)).astype(np.float64)
        for c, g, h in self.up:
            y -= c * g * (h @ x) / self.n
        return y

    def tmul(self, x):
        y = (self.W0.T @ x.astype(np.float32)).astype(np.float64)
        for c, g, h in self.up:
            y -= c * h * (g @ x) / self.n
        return y


def run(n):
    Ws = [Mat(n) for _ in range(L)]
    h0, v = rng.standard_normal(n), rng.standard_normal(n)
    f0 = None
    for t in range(200):
        hs = [h0]
        for W in Ws:
            hs.append(W.mul(hs[-1]))
        f = v @ hs[-1] / n
        f0 = f if f0 is None else f0
        if abs(f) >= eps:
            return t, f0
        gs = [None] * (L + 1)
        gs[L] = v
        for l in range(L, 0, -1):
            gs[l - 1] = Ws[l - 1].tmul(gs[l])
        for l in range(1, L + 1):
            Ws[l - 1].up.append((eta * f, gs[l], hs[l - 1]))
        v, h0 = v - eta * f * hs[L], h0 - eta * f * gs[0]
    return None, f0


for n, reps in [(1024, 200), (4096, 60), (8192, 24)]:
    out = [run(n) for _ in range(reps)]
    ok = [(t, f) for t, f in out if t is not None]
    d = np.array([t - np.log(eps / abs(f)) / np.log(r) for t, f in ok])
    taus = np.array([t for t, _ in ok], float)
    print(f"n={n:5d} runs={reps} never={reps - len(ok)} mean tau={taus.mean():.2f} "
          f"tau-pred mean {d.mean():+.3f} sd {d.std():.3f}")

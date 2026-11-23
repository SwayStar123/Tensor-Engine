"""Part B: w2's sign law. Input coordinate of token v: x_v = s_v b_v, s = silu(a), a, b ~ N(0, sa2), iid per
(token, coordinate) (block 0, both inits at the proxy width: sa2 = 1/3). Given the scales s, G = sum_v D_v s_v b_v is
Gaussian in b, so  mu_w = E[x_w sign G] = sqrt(2/pi) sb D_w I_w,  I_w = E_s[ s_w^2 / sqrt(sum_v D_v^2 s_v^2) ]
  = pi^(-1/2) int_0^inf t^(-1/2) psi(t D_w^2)/phi(t D_w^2) prod_v phi(t D_v^2) dt,  phi(z) = E e^(-z s^2), psi = E s^2 e^(-z s^2),
and A^2 = n E x^2 (1 + (2/pi)(n-1)/P_eff),  1/P_eff = sum_w c_w D_w^2 I_w^2 / (P E s^2)   (mean over rows).
Check: direct sign step on the same batches. usage: python b_w2.py MODE nb n M seed [sa2]"""
import sys, math
import numpy as np
D = '<scratch>/work/DATA/'
import os
V, S, B = 50304, 1024, int(os.environ.get("BSEQ", 256))


class ScaleLaw:
    def __init__(self, sa2=1 / 3, nz=1200):
        a = np.linspace(-14, 14, 56001) * math.sqrt(sa2)
        w = np.exp(-a * a / (2 * sa2)); w /= w.sum()
        s2 = (a / (1 + np.exp(-a))) ** 2
        self.es2, self.es4, self.eabs = float(w @ s2), float(w @ s2 ** 2), float(w @ np.sqrt(s2))
        self.lz = np.linspace(math.log(1e-10), math.log(1e6), nz)    # beyond: phi ~ z^(-1/2), psi/phi = 1/(2z)
        z = np.exp(self.lz)
        phi = np.empty(nz); psi = np.empty(nz)
        for i in range(0, nz, 50):
            e = np.exp(-z[i:i + 50, None] * s2[None, :]) * w[None, :]
            phi[i:i + 50] = e.sum(1); psi[i:i + 50] = (e * s2[None, :]).sum(1)
        self.lphi, self.lratio = np.log(phi), np.log(psi / phi)

    def log_phi(self, z):
        lz = np.log(np.maximum(z, 1e-300))
        return np.interp(lz, self.lz, self.lphi, left=0.0) - 0.5 * np.maximum(lz - self.lz[-1], 0.0)

    def ratio(self, z):
        lz = np.log(np.maximum(z, 1e-300))
        return np.exp(np.interp(lz, self.lz, self.lratio, left=math.log(self.es2)) - np.maximum(lz - self.lz[-1], 0.0))


def inv_peff_row(law, c, Dv, nt=260):
    """sum_w c_w D_w^2 I_w^2 / (sum c * E s^2) for one row's token sums Dv (zeros dropped)."""
    k = Dv != 0
    c, d2 = c[k], Dv[k] ** 2
    tot = d2.sum() * law.es2
    lt = np.linspace(math.log(1e-7 / tot), math.log(1e9 / d2.min()), nt)
    t = np.exp(lt)
    I = np.zeros(len(d2))
    prev = None
    for i in range(nt):
        zz = t[i] * d2
        lp = law.log_phi(zz).sum()
        f = math.sqrt(t[i]) * law.ratio(zz) * math.exp(lp) if lp > -700 else np.zeros(len(d2))
        if prev is not None:
            I += (f + prev) / 2 * (lt[i] - lt[i - 1])
        prev = f
        if lp < -700:
            break
    I /= math.sqrt(math.pi)
    return float((c * d2 * I * I).sum() / law.es2), float((c * d2).sum() / d2.sum())


def batch(rng, mode, T, P):
    if mode == 'iid':
        i = np.sort(rng.integers(0, len(T) - 1, P))
        return np.asarray(T[i], dtype=np.int64), np.asarray(T[i + 1], dtype=np.int64)
    idx = rng.choice((len(T) - 1) // S, P // S, replace=False)   # first draw: the same windows as c_torch.py / c_kernel.py at this seed
    w = np.stack([np.asarray(T[j * S:j * S + S + 1], dtype=np.int64) for j in idx])
    return w[:, :-1].ravel(), w[:, 1:].ravel()


if __name__ == "__main__":
    mode, nb, n, M, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    sa2 = float(sys.argv[6]) if len(sys.argv) > 6 else 1 / 3
    law = ScaleLaw(sa2)
    print(f"scale law sa2={sa2:.4f}: E s^2 {law.es2:.5f}  kurtosis of x = 3 E s^4/(E s^2)^2 = {3*law.es4/law.es2**2:.3f}  "
          f"single-token factor (E|s|)^2/E s^2 = {law.eabs**2/law.es2:.4f}")
    T = np.load(D + 'tokens.npy', mmap_mode='r')
    rng = np.random.default_rng(seed)
    P = B * S
    res = []
    for b in range(nb):
        x, y = batch(rng, mode, T, P)
        ux, ix = np.unique(x, return_inverse=True)
        c = np.bincount(ix).astype(float)
        J = rng.standard_normal((V, M))
        Dv = np.zeros((len(ux), M))
        np.add.at(Dv, ix, J.mean(0)[None, :] - J[y])
        form = np.array([inv_peff_row(law, c, Dv[:, r]) for r in range(M)]) / P
        a = rng.standard_normal((len(ux), n)) * math.sqrt(sa2)
        E = (a / (1 + np.exp(-a)) * rng.standard_normal((len(ux), n)) * math.sqrt(sa2)).astype(np.float32)
        U = np.sign(Dv.T.astype(np.float32) @ E)
        UE = (U @ E.T).astype(np.float64)
        a2 = (UE ** 2 * c[None, :]).sum() / (M * P)
        sbar = float((c[:, None] * E.astype(np.float64) ** 2).sum() / (P * n))
        direct = (a2 / (n * sbar) - 1) / ((2 / math.pi) * (n - 1))
        res.append((form[:, 0].mean(), direct, form[:, 1].mean()))
        print(f"{mode} batch {b}: law {1/res[-1][0]:7.2f}  direct sign {1/direct:7.2f}  Gaussian-coordinate estimand {1/res[-1][2]:7.2f}", flush=True)
    r = np.array(res)
    m, se = r.mean(0), r.std(0, ddof=1) / math.sqrt(nb)
    dd = r[:, 0] - r[:, 1]
    print(f"SUMMARY {mode} n={n}: law 1/P_eff {m[0]:.6f}+-{se[0]:.6f} (P_eff {1/m[0]:.2f}); direct {m[1]:.6f}+-{se[1]:.6f} (P_eff {1/m[1]:.2f}); "
          f"paired law-direct {dd.mean():+.6f}+-{dd.std(ddof=1)/math.sqrt(nb):.6f}; Gaussian estimand P_eff {1/m[2]:.2f}; h(law) {math.pi/(2*m[0])-1:.1f}")

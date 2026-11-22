"""P1: B = 1 (one example, reused every step), exact sign, constant target y. Same stack / init streams as sim.py.
Sign steps are rank one, sign(g) = sgn(a) (x) sgn(b), so W_t = W_0 - lr sum_k a_k b_k^T is kept in factored form and
W_0 is shared by every c.  python p1.py OUT n seeds(a-b) T y nc clo chi [P]"""
import json, math, sys, time
import numpy as np, torch, sim
torch.set_num_threads(1)
out, n, seeds, T, y, nc, clo, chi_ = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8])
P = int(sys.argv[9]) if len(sys.argv) > 9 else 256
L, d0, eta, eta_out = 16, 32, 0.3, 0.05
lr = eta / n


class Fac:
    def __init__(self, W0):
        self.W0, self.a, self.b = W0, [], []

    def mv(self, u):      # rows of u [P,n] -> u W^T
        z = u @ self.W0.T
        for a, b in zip(self.a, self.b):
            z = z - lr * (u @ b)[:, None] * a[None, :]
        return z

    def tmv(self, d):     # d [n] -> d W
        z = d @ self.W0
        for a, b in zip(self.a, self.b):
            z = z - lr * (d @ a) * b
        return z


def fwd(E, W1, W2, w, c, x):
    h = x @ E.T / math.sqrt(d0)
    h1, D, cache = h, 0.0, []
    for l in range(L):
        r = sim.rms(h)
        u = h / r
        p = torch.relu(W1[l].mv(u))
        g = W2[l].mv(p)
        D += float(g.double().pow(2).sum())
        cache.append((r, u, p))
        h = h + c * g
    Q = float((h - h1).double().pow(2).sum()) / c ** 2
    r = sim.rms(h)
    u = h / r
    return (u @ w) / n, Q / D, u, r, cache


def run(E, W10, W20, w0, c, x, xp):
    W1, W2, w = [Fac(a) for a in W10], [Fac(a) for a in W20], w0.clone()
    fs = []
    for t in range(T):
        f, _, u, r, cache = fwd(E, W1, W2, w, c, x)
        chi = float(f[0]) - y
        fs.append(float(f[0]))
        du = chi * w / n
        dh = (du - u[0] * (du * u[0]).mean()) / r[0]
        steps = []
        for l in reversed(range(L)):
            rl, ul, pl = cache[l]
            dg = c * dh
            dz = W2[l].tmv(dg) * (pl[0] > 0)
            du = W1[l].tmv(dz)
            steps.append((l, torch.sign(dz), torch.sign(ul[0]), torch.sign(dg), (pl[0] > 0).float()))
            dh = dh + (du - ul[0] * (du * ul[0]).mean()) / rl[0]
        w = w - eta_out * math.copysign(1.0, chi) * torch.sign(u[0])
        for l, a1, b1, a2, b2 in steps:
            W1[l].a.append(a1)
            W1[l].b.append(b1)
            W2[l].a.append(a2)
            W2[l].b.append(b2)
    fT, Jtr, *_ = fwd(E, W1, W2, w, c, x)
    _, Jp, *_ = fwd(E, W1, W2, w, c, xp)
    return dict(c=c, f=fs + [float(fT[0])], Jtr=Jtr, Jp=Jp)


fh = open(out, "a")
a_, b_ = map(int, seeds.split("-"))
t0 = time.time()
for seed in range(a_, b_ + 1):
    E, W10, W20, w0 = sim.init(n, L, d0, seed)
    x = torch.randn(1, d0, generator=torch.Generator().manual_seed(10_000 + seed), dtype=sim.DT)
    xp = torch.randn(P, d0, generator=torch.Generator().manual_seed(88_000 + seed), dtype=sim.DT)
    rows = [run(E, W10, W20, w0, float(c), x, xp) for c in np.geomspace(clo, chi_, nc)]
    pat = lambda r: tuple(v > y for v in r["f"][:T])
    extra = []
    for r0, r1 in zip(rows[:-1], rows[1:]):     # bisect every change of the residual-sign pattern to 1e-5 relative
        if pat(r0) != pat(r1):
            lo, hi = r0, r1
            while hi["c"] / lo["c"] - 1 > 1e-5:
                m = run(E, W10, W20, w0, math.sqrt(lo["c"] * hi["c"]), x, xp)
                if pat(m) == pat(lo):
                    lo = m
                elif pat(m) == pat(hi):
                    hi = m
                else:
                    break       # a third pattern in between: keep the coarse bracket
            extra.append(dict(left=lo, right=hi, pl="".join("+-"[not v] for v in pat(lo)), pr="".join("+-"[not v] for v in pat(hi))))
    fh.write(json.dumps(dict(n=n, seed=seed, T=T, y=y, rows=rows, flips=extra)) + "\n")
    fh.flush()
    print(n, seed, T, len(extra), round(time.time() - t0), flush=True)

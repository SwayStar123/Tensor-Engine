"""Referee checks for F_rates Thms 2.2/2.3 (independent implementation).
(a) deep linear L=2, r=1.5, n=512: fraction of runs never reaching eps in {0.3, 0.1, 0.05} (author: 26/30, 5/30, 0/30).
(b) NTK: kappa_n(theta0) from the formula vs a finite-difference first-order coefficient of f(theta - chi D).
(c) two-layer with explicit input weights u_i in R^d (d=3, |xi| = 1.3) instead of the reduced a-dynamics; onset stats."""
import numpy as np
from scipy.integrate import quad

def dl_state(n, L, rng):
    return dict(h0=rng.standard_normal(n), v=rng.standard_normal(n),
                Ws=[rng.standard_normal((n, n)) / np.sqrt(n) for _ in range(L)])

def dl_f_D(st):
    n = st['v'].size
    hs = [st['h0']]
    for W in st['Ws']:
        hs.append(W @ hs[-1])
    f = st['v'] @ hs[-1] / n
    L = len(st['Ws'])
    gs = [None] * (L + 1)
    gs[L] = st['v']
    for l in range(L, 0, -1):
        gs[l - 1] = st['Ws'][l - 1].T @ gs[l]
    return f, hs, gs

def dl_step(st, eta, chi, hs, gs):
    n = st['v'].size
    L = len(st['Ws'])
    return dict(h0=st['h0'] - eta * chi * gs[0], v=st['v'] - eta * chi * hs[L],
                Ws=[st['Ws'][l - 1] - (eta * chi / n) * np.outer(gs[l], hs[l - 1]) for l in range(1, L + 1)])

def dl_run(n, L, eta, eps, rng, tmax=300):
    st = dl_state(n, L, rng)
    for t in range(tmax):
        f, hs, gs = dl_f_D(st)
        if abs(f) >= eps:
            return t
        st = dl_step(st, eta, f, hs, gs)
    return None

rng = np.random.default_rng(11)
L, r = 2, 1.5
eta = (r + 1) / (L + 2)
for eps in [0.3, 0.1, 0.05]:
    out = [dl_run(512, L, eta, eps, rng) for _ in range(30)]
    print(f"(a) n=512 eps={eps}: never reached in {sum(o is None for o in out)} of 30")

# (b) NTK formula vs finite difference
st = dl_state(1024, L, rng)
f, hs, gs = dl_f_D(st)
n = 1024
kap = eta * (np.mean(gs[0] ** 2) + sum(np.mean(gs[l] ** 2) * np.mean(hs[l - 1] ** 2) for l in range(1, L + 1)) + np.mean(hs[L] ** 2))
vals = []
for c in [1e-4, -1e-4]:
    f2, _, _ = dl_f_D(dl_step(st, eta, c, hs, gs))
    vals.append((f - f2) / c)
print(f"(b) kappa formula {kap:.6f}, finite-difference {np.mean(vals):.6f}, kappa* = {eta*(L+2):.3f}")

# (c) two-layer with explicit u in R^d
d, xi = 3, np.array([1.3, 0.0, 0.0])
e_s4 = quad(lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)/np.cosh(1.3*z)**4, -np.inf, np.inf)[0]
e_t2 = quad(lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)*np.tanh(1.3*z)**2, -np.inf, np.inf)[0]
r2 = 1.8
eta_u = 0.7
cu = eta_u * 1.69
cv = (r2 + 1 - cu * e_s4) / e_t2
print(f"(c) kappa* = {cu*e_s4 + cv*e_t2:.4f} (r = {r2}), cv = {cv:.4f}")
eps = 0.03
for n, reps in [(10**4, 600), (10**5, 300)]:
    dev, base = [], []
    for _ in range(reps):
        U = rng.standard_normal((n, d))
        v = rng.choice([-1.0, 1.0], n)          # Rademacher readout (E v = 0, E v^2 = 1)
        f0 = None
        for t in range(300):
            a = U @ xi
            f = np.mean(v * np.tanh(a))
            f0 = f if f0 is None else f0
            if abs(f) >= eps:
                break
            U = U - eta_u * f * (v / np.cosh(a) ** 2)[:, None] * xi[None, :]
            v = v - cv * f * np.tanh(a)
        dev.append(t - np.log(eps / abs(f0)) / np.log(r2))
        base.append(t - 0.5 * np.log(n) / np.log(r2))
    print(f"(c) n={n}: tau - ln(eps/|f0|)/ln r mean {np.mean(dev):+.3f} sd {np.std(dev):.3f}; "
          f"tau - 0.5 ln n/ln r mean {np.mean(base):+.3f} sd {np.std(base):.3f}")

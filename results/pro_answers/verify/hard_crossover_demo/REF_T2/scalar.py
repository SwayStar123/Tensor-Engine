"""Referee: scalar Adam constants, own code. Quadrature (scipy.quad in log t) and direct MC.

u_s = mhat/sqrt(vhat), z iid N(0,1) (+ r), bias-corrected, eps = 0.
E[m^2/v] = sum_l p_l^2 int_0^inf (1+2tb_l)^-1 prod_k (1+2tb_k)^-1/2 dt
g_l = E[z_l u] = p_l / sqrt(pi) int t^-1/2 (1+2tb_l)^-1 prod_k (1+2tb_k)^-1/2 dt
"""
import numpy as np
from scipy.integrate import quad

B1, B2 = 0.9, 0.95


def taps(s, b1=B1, b2=B2, L=900):
    l = np.arange(L if s is None else s)
    if s is None:
        return (1 - b1) * b1**l, (1 - b2) * b2**l
    return (1 - b1) * b1**l / (1 - b1**s), (1 - b2) * b2**l / (1 - b2**s)


def logprod(t, b):
    return 0.5 * np.sum(np.log1p(2 * t * b))


def eu2(p, b):
    f = lambda x: np.exp(x - logprod(np.exp(x), b)) * np.sum(p * p / (1 + 2 * np.exp(x) * b))
    return quad(f, -60, 60, limit=400, epsabs=0, epsrel=1e-11)[0]


def g_all(p, b, lags=None):
    lags = range(len(p)) if lags is None else lags
    out = []
    for l in lags:
        f = lambda x: np.exp(0.5 * x - logprod(np.exp(x), b)) / (1 + 2 * np.exp(x) * b[l])
        out.append(p[l] / np.sqrt(np.pi) * quad(f, -60, 60, limit=400, epsabs=0, epsrel=1e-11)[0])
    return np.array(out)


def sum_g(p, b):
    f = lambda x: np.exp(0.5 * x - logprod(np.exp(x), b)) * np.sum(p / (1 + 2 * np.exp(x) * b))
    return quad(f, -60, 60, limit=400, epsabs=0, epsrel=1e-11)[0] / np.sqrt(np.pi)


def mc_chain(T, n, seed, b1=B1, b2=B2, r=0.0):
    rng = np.random.default_rng(seed)
    m = np.zeros(n)
    v = np.zeros(n)
    U = np.empty((T, n), dtype=np.float32)
    Z = np.empty((T, n), dtype=np.float32)
    for t in range(1, T + 1):
        z = r + rng.standard_normal(n)
        m = b1 * m + (1 - b1) * z
        v = b2 * v + (1 - b2) * z * z
        U[t - 1] = (m / (1 - b1**t)) / np.sqrt(v / (1 - b2**t))
        Z[t - 1] = z - r
    return U, Z


if __name__ == "__main__":
    print("## quadrature: history factor (2/pi) E u_s^2 / kappa_s^2, kappa_s = g_0 at step s")
    for s in [1, 2, 3, 5, 10, 15, 20, 30, 50, 100, None]:
        p, b = taps(s)
        e = eu2(p, b)
        k = g_all(p, b, [0])[0]
        print(f"s={s}: Eu2={e:.6f} kappa={k:.6f} factor={(2/np.pi)*e/k**2:.5f}")
    p, b = taps(None)
    g = g_all(p, b, range(400))
    print(f"stationary: Eu2={eu2(p,b):.6f} kappa={g[0]:.6f} c=sum g={sum_g(p,b):.6f} (partial 400: {g.sum():.6f}) "
          f"sum g^2={np.sum(g*g):.6f} Eu2/sum g^2={eu2(p,b)/np.sum(g*g):.5f}")
    print(f"frozen-v (2/pi)/(1-b1^2) = {(2/np.pi)/(1-B1**2):.5f}")

    print("\n## MC (own chain), 4 x 100k replicas, T=320")
    T, n = 320, 100_000
    acc = {}
    for seed in range(4):
        U, Z = mc_chain(T, n, 1000 + seed)
        for s in [1, 2, 3, 5, 10, 20, 50, 320]:
            e = np.mean(U[s - 1].astype(float) ** 2)
            k = np.mean(U[s - 1].astype(float) * Z[s - 1])
            acc.setdefault(s, []).append((e, k, (2 / np.pi) * e / k**2))
        # stationary g_l from the last step
        gl = (Z[T - 1 - np.arange(120)].astype(float) * U[T - 1]).mean(1)
        acc.setdefault("g", []).append(gl)
        # long-run variance: Var(sum_{t=a}^{b} u)/(b-a), a=120
        S = U[120:].astype(float).sum(0)
        S2 = U[120:220].astype(float).sum(0)
        acc.setdefault("c2", []).append((np.var(S) / (T - 120), np.var(S2) / 100))
        del U, Z
    for s in [1, 2, 3, 5, 10, 20, 50, 320]:
        a = np.array(acc[s])
        mu, se = a.mean(0), a.std(0, ddof=1) / 2
        print(f"s={s}: Eu2={mu[0]:.5f}({se[0]:.5f}) kappa={mu[1]:.5f}({se[1]:.5f}) factor={mu[2]:.4f}({se[2]:.4f})")
    G = np.array(acc["g"])
    print(f"stationary MC: c~sum_{{l<120}} g_l={G.sum(1).mean():.4f}({G.sum(1).std(ddof=1)/2:.4f}) "
          f"sum g^2={np.sum(G.mean(0)**2):.5f}")
    c2 = np.array(acc["c2"])
    print(f"c2 (window 200 after burn-in 120): {c2[:,0].mean():.4f}({c2[:,0].std(ddof=1)/2:.4f}); window 100: "
          f"{c2[:,1].mean():.4f}({c2[:,1].std(ddof=1)/2:.4f}); note finite window biases down by edge terms")

"""Item 4: a training program realising T1a class (iv) (vector argument with zero limit, infinite-rank fluctuation).
Model f(x) = (1/n) sum_a v_a (x_a + psi(g_a)), g = V x, psi = leaky relu (slope lam, psi'(0) = lam as in torch),
V zero-init (n x n, lr eta_V/n), v ~ N(0,1) (lr eta_v), loss (f - y)^2/2, Lion (beta1, beta2), batch 1.
Data: rows (x1, x2, x3) iid N(0, S), S = [[1,g,0],[g,1,0],[0,0,1]] (frozen embedding of 3 inputs).
Steps: t=0 on x1, t=1 on x2, t=2 on x3; statistics theta = mean((v_2 psi'(g^2))^2) (step-2 V-gradient norm / chi_2^2 / rms(x3)^2)
and f3 = f(x1) after the three updates. g^2 = V_2 x3 has zero limit (sqrt(n) g^2 = O(1)).
Run: python3 lion_dead_vector.py train  |  python3 lion_dead_vector.py limit"""
import sys, numpy as np
gam, lam, eta_V, eta_v, y, b1, b2 = 0.5, 0.2, 1.0, 0.5, 1.0, 0.9, 0.99
psi = lambda z: np.where(z > 0, z, lam * z)
dpsi = lambda z: np.where(z > 0, 1.0, lam)

def data(n, rng):
    z = rng.standard_normal((3, n))
    return z[0], gam * z[0] + np.sqrt(1 - gam**2) * z[1], z[2]

def train(n, seed):
    rng = np.random.default_rng(seed)
    x1, x2, x3 = data(n, rng); v = rng.standard_normal(n)
    V = np.zeros((n, n)); mV = np.zeros((n, n)); mv = np.zeros(n)
    out = {}
    for t, x in enumerate([x1, x2, x3]):
        g = V @ x
        f = v @ (x + psi(g)) / n
        chi = f - y
        gv = chi * (x + psi(g)) / n
        gV = np.outer(chi * v * dpsi(g) / n, x)
        if t == 2:
            out['theta'] = np.mean((v * dpsi(g))**2)
            out['sqrt_n_g2_rms'] = np.sqrt(n) * np.sqrt(np.mean(g**2))
            out['frac_pos'] = np.mean(g > 0)
        cV = b1 * mV + (1 - b1) * gV; cv = b1 * mv + (1 - b1) * gv
        V -= eta_V / n * np.sign(cV); v -= eta_v * np.sign(cv)
        mV = b2 * mV + (1 - b2) * gV; mv = b2 * mv + (1 - b2) * gv
        del gV, cV
    g = V @ x1
    out['f3'] = v @ (x1 + psi(g)) / n
    return out

def limit_rows(N, rng):
    """Row-level limit objects: returns w (= v2^2 sign(dg0)), rho, v2, s = sign(dg0)."""
    x1, x2, _ = data(N, rng); v0 = rng.standard_normal(N)
    chi0 = -y                                     # f0 -> 0
    v1 = v0 - eta_v * np.sign(chi0) * np.sign(x1)
    c12 = gam * np.sqrt(2 / np.pi)                # E[sign(X1) X2]
    g1 = -eta_V * np.sign(chi0 * v0) * c12
    f1 = np.mean(v1 * (x2 + psi(g1)))             # LLN (N large)
    chi1 = f1 - y
    dg0 = chi0 * v0 * lam; dg1 = chi1 * v1 * dpsi(g1)
    rho = (1 - b1) * dg1 / (b1 * (1 - b2) * dg0)
    v2 = v1 - eta_v * np.sign(b1 * (1 - b2) * chi0 * x1 + (1 - b1) * chi1 * (x2 + psi(g1)))
    return dict(s=np.sign(dg0), rho=rho, v2=v2, chi1=chi1, f1=f1)

def sigma_rho(rho):
    # C(rho,rho) = 2 + 2 E[sgn X1 sgn(X1 + rho X2)], corr(X1, X1+rho X2) under S
    cov = 1 + rho * gam; var2 = 1 + 2 * rho * gam + rho**2
    return np.sqrt(2 + 2 * (2 / np.pi) * np.arcsin(cov / np.sqrt(var2)))

if sys.argv[1] == 'train':
    for n in [500, 1000, 2000, 4000]:
        res = [train(n, s) for s in range(24)]
        th = np.array([r['theta'] for r in res]); f3 = np.array([r['f3'] for r in res])
        print(f"n={n:5d}: theta mean {th.mean():.4f} sd {th.std(ddof=1):.4f} | f3 mean {f3.mean():.4f} sd {f3.std(ddof=1):.4f}"
              f" | sqrt(n) rms g2 {np.mean([r['sqrt_n_g2_rms'] for r in res]):.3f} | frac g2>0 sd "
              f"{np.std([r['frac_pos'] for r in res]):.3f}", flush=True)
else:
    rng = np.random.default_rng(7)
    L = limit_rows(400000, rng)
    print(f"limit scalars: f1 = {L['f1']:.4f}, chi1 = {L['chi1']:.4f}; rho range {np.percentile(L['rho'],[1,50,99])}")
    # (i) limit law of theta = E_R[v2^2 (lam^2 + (1-lam^2) 1[s H(rho) < 0])], H the limit Gaussian process (simulated
    # with m iid columns on an angle grid, independent of the rows)
    th_grid = np.linspace(-np.pi / 2 + 1e-6, np.pi / 2 - 1e-6, 1201); rho_grid = np.tan(th_grid)
    R = limit_rows(100000, np.random.default_rng(8)); idx = np.searchsorted(rho_grid, R['rho']).clip(1, len(rho_grid) - 1)
    m = 20000; draws = []
    for k in range(300):
        X1, X2, X3 = data(m, rng)
        H = np.array([((np.sign(X1) + np.sign(X1 + r * X2)) * X3).sum() / np.sqrt(m) for r in rho_grid])
        Hr = H[idx]
        pi = (R['s'] * Hr < 0)
        draws.append(np.mean(R['v2']**2 * (lam**2 + (1 - lam**2) * pi)))
    draws = np.array(draws)
    print(f"limit law of theta (300 draws of H): mean {draws.mean():.4f} sd {draws.std(ddof=1):.4f}")
    # (ii) arcsin m = 1 lower bound on Var theta
    R = limit_rows(40000, np.random.default_rng(9)); w = R['v2']**2 * R['s'] / sigma_rho(R['rho'])
    X1, X2, _ = data(20000, np.random.default_rng(10)); h = len(w) // 2
    prods = []
    for a, b in zip(X1, X2):
        k = w * (np.sign(a) + np.sign(a + R['rho'] * b))
        prods.append(k[:h].mean() * k[h:].mean())          # unbiased for (E_R[...])^2
    prods = np.array(prods)
    lb = ((1 - lam**2)**2 / 4) * (2 / np.pi) * prods.mean()
    se = ((1 - lam**2)**2 / 4) * (2 / np.pi) * prods.std() / np.sqrt(len(prods))
    print(f"Var lower bound (m=1 arcsin term, unbiased split estimate): {lb:.5f} +- {se:.5f} -> sd >= {np.sqrt(lb):.4f}")

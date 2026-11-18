"""Target 1: the stationary response F(r)=E[M/sqrt(V)] (same integral in both answers) vs Monte Carlo,
its slope c(p,q), Sol's large-r coefficient (4), the slow-v approximation, the eps kernels, and the step bound C_s."""
import numpy as np
from scipy import integrate, special

rng = np.random.default_rng(0)


def weights(p, q, tol=1e-13):
    K = int(np.ceil(np.log(tol) / np.log(max(p, q, 1e-3)))) + 1 if max(p, q) > 0 else 1
    k = np.arange(K)
    return (1 - p) * p ** k, (1 - q) * q ** k


def F_integral(r, p, q, delta=0.0):
    a, b = weights(p, q)

    def integrand(t):
        f = 1 + 2 * t * b
        logL = -0.5 * np.sum(np.log(f))
        A = np.sum(a / f)
        D = np.sum(t * b / f)
        if delta == 0:
            W = 1 / np.sqrt(np.pi * t)
        else:
            W = 1 / np.sqrt(np.pi * t) - delta * special.erfcx(delta * np.sqrt(t))
        return W * np.exp(logL - r * r * D) * A
    # substitute t = e^u
    val, _ = integrate.quad(lambda u: integrand(np.exp(u)) * np.exp(u), -40, 40, limit=400)
    return r * val if r != 0 else val  # r==0 returns slope c


def F_mc(r, p, q, n=200000, delta=0.0):
    a, b = weights(p, q, tol=1e-9)
    K = len(a)
    M = np.zeros(n)
    V = np.zeros(n)
    for k in range(K):  # stream over history
        X = r + rng.standard_normal(n)
        M += a[k] * X
        V += b[k] * X * X
    R = M / (np.sqrt(V) + delta)
    return R.mean(), R.std() / np.sqrt(n)


print("== F(r): integral (1) vs stationary Monte Carlo (2e5 replicas), slow-v r/sqrt(1+r^2), Sol (4) 1+coef/r^2 ==")
for p, q in [(0.9, 0.999), (0.9, 0.99), (0.5, 0.9), (0.0, 0.5), (0.9, 0.1)]:
    c = F_integral(0.0, p, q)
    kap = (1 - q) / (1 + q)
    tau = (1 - p) * (1 - q) / (1 - p * q)
    coef = -0.5 + 1.5 * kap - tau
    print(f"p={p} q={q}: slope c={c:.5f}  Sol coef(4)={coef:+.4f}")
    for r in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        Fi = F_integral(r, p, q)
        m, se = F_mc(r, p, q, n=100000 if q > 0.99 else 200000)
        print(f"   r={r:5.1f}  F_int={Fi:.5f}  F_mc={m:.5f}±{se:.5f}  z={(Fi-m)/se:+.2f}  slowv={r/np.sqrt(1+r*r):.5f}"
              f"  c*r={c*r:.5f}  1+coef/r^2={1+coef/r**2:.5f}")

print("== eps kernels: Sol W_delta closed form vs Astra K_e quadrature, and Laplace identity int e^{-tv}W dt = 1/(sqrt v+delta) ==")
for delta in [0.1, 1.0, 3.0]:
    for t in [0.01, 1.0, 10.0]:
        Wsol = 1 / np.sqrt(np.pi * t) - delta * special.erfcx(delta * np.sqrt(t))
        Kast, _ = integrate.quad(lambda y: np.exp(-delta * y) * y / (2 * np.sqrt(np.pi) * t ** 1.5) * np.exp(-y * y / (4 * t)), 0, np.inf)
        print(f"   delta={delta} t={t}: W_sol={Wsol:.6f} K_astra={Kast:.6f}")
    for v in [0.3, 2.0]:
        lap, _ = integrate.quad(lambda u: np.exp(-np.exp(u) * v) * (1 / np.sqrt(np.pi * np.exp(u)) - delta * special.erfcx(delta * np.sqrt(np.exp(u)))) * np.exp(u), -40, 10, limit=300)
        print(f"   delta={delta} v={v}: Laplace={lap:.6f}  1/(sqrt v+delta)={1/(np.sqrt(v)+delta):.6f}")
for p, q, r, delta in [(0.9, 0.99, 1.0, 0.5), (0.9, 0.999, 0.3, 2.0)]:
    Fi = F_integral(r, p, q, delta)
    m, se = F_mc(r, p, q, n=100000, delta=delta)
    print(f"   eps>0: p={p} q={q} r={r} delta={delta}: F_int={Fi:.5f} F_mc={m:.5f}±{se:.5f}")

print("== step bound C_s (8)/(both): formula vs attained by history a/b, and C_s<=C_inf when p^2<q ==")
for p, q in [(0.9, 0.999), (0.9, 0.95), (0.95, 0.9), (0.0, 0.5)]:
    for s in [1, 5, 50, 500]:
        j = np.arange(s)
        a = (1 - p) * p ** j / (1 - p ** s)
        b = (1 - q) * q ** j / (1 - q ** s)
        Cs = np.sqrt(np.sum(a * a / b))
        g = a / b
        att = np.sum(a * g) / np.sqrt(np.sum(b * g * g))
        rand = max(abs(np.sum(a * h)) / np.sqrt(np.sum(b * h * h)) for h in rng.standard_normal((2000, s)))
        Cinf = (1 - p) / np.sqrt((1 - q) * (1 - p * p / q)) if p * p < q else np.inf
        print(f"   p={p} q={q} s={s}: C_s={Cs:.4f} attained={att:.4f} max_random={rand:.4f} C_inf={Cinf:.4f}")

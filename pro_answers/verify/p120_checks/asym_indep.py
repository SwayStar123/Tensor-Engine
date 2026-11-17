# Independent float64 evaluation of Q_n = n * int G_2(u) G_0(u)^(n-1) du  (Laplace reduction, own trapezoid), vs evaluator, at huge n.
from asym_common import *
from math import sqrt, pi, log
def Qn_indep(n, sig, hz=0.004, hu=0.02):
    z = np.arange(-16, 16 + hz, hz); w = np.exp(-z * z / 2) / sqrt(2 * pi) * hz
    lo = -log(n) - 12 * sig - 10; hi = 4 * sig + 10
    u = np.arange(lo, hi, hu)
    tot = 0.0
    for chunk in np.array_split(u, max(1, len(u) // 200)):
        x = chunk[:, None] + sig * z[None, :]
        ex = np.exp(np.minimum(x, 700))
        H = (w[None, :] * -np.expm1(-ex)).sum(1)
        G2 = (w[None, :] * np.exp(np.minimum(2 * x - ex, 700))).sum(1)
        tot += (G2 * np.exp((n - 1) * np.log1p(-H))).sum() * hu
    return n * tot
for (n, b2) in [(10**6, 0.45), (10**15, 0.457), (10**40, 0.457), (10**80, 0.457)]:
    L = log(n); sig = sqrt(b2) * sqrt(2 * L)
    q = Qn_indep(n, sig)
    try:
        r = sum_p2(n, sig); ev = f"{r.value:.6e} (bound/val {r.bound/r.value:.0e})"
    except Exception as ex:
        ev = "evaluator refuses"
    print(f"n=1e{round(log(n,10))} beta^2={b2} sigma={sig:.4f}: independent={q:.6e}  evaluator={ev}")
print("beta_n point of (93):")
for n in [10**6, 10**12, 10**40, 10**80]:
    L = log(n); bn = 1 - L ** -0.25; sig = bn * sqrt(2 * L)
    q = Qn_indep(n, sig)
    try:
        r = sum_p2(n, sig); ev = f"{r.value:.6e} (bound/val {r.bound/r.value:.0e})"
    except Exception as ex:
        ev = "evaluator refuses"
    print(f"n=1e{round(log(n,10))}: sigma={sig:.4f} independent={q:.6e} logQ/sqrt(ln n)={log(q)/sqrt(L):.4f}  evaluator={ev}")

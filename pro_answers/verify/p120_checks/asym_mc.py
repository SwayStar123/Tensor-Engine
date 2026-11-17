# MC sanity check of evaluator (row_moments, overlap) at small sigma, >=1e6 draws
from asym_common import *
rng = np.random.default_rng(1)
N = 4_000_000
def mc_row(n, C, B, sig, parts, e):
    s = rng.normal(0, sig, (N, n))
    Z = np.exp(s).sum(1) + C + B
    q = np.exp(s) / Z[:, None]
    f = (1 / Z) ** e
    for i, a in enumerate(parts): f = f * q[:, i] ** a
    return f.mean(), f.std() / math.sqrt(N)
print("row moments: eval vs MC (N=%d)" % N)
for (n, C, B, sig, parts, e) in [(3, 0, 0, 0.5, (2,), 0), (4, 1, 0, 0.7, (2, 1), 1), (3, 2, 0.5, 0.6, (1, 1), 2), (5, 0, 1.0, 0.8, (3,), 0), (2, 1, 0, 1.0, (1,), 3)]:
    c = momc(n, C, B, sig, parts, e)
    m, se = mc_row(n, C, B, sig, parts, e)
    print(f"n={n} C={C} B={B} s={sig} {parts} e={e}: eval={c.value:.10f} bound/val={c.bound/c.value:.1e} MC={m:.10f} se={se:.1e} z={(m-c.value)/se:+.2f}")
print("overlap: eval vs MC")
for (n, sig, rho) in [(3, 0.5, 0.3), (4, 0.8, 0.9), (3, 0.7, -0.5), (6, 0.6, 0.0)]:
    c = overlap(n, float(sig), float(rho))
    x = rng.normal(0, sig, (N, n)); y = rng.normal(0, sig, (N, n))
    x2 = rho * x + math.sqrt(1 - rho ** 2) * y
    p = np.exp(x); p /= p.sum(1, keepdims=True)
    p2 = np.exp(x2); p2 /= p2.sum(1, keepdims=True)
    f = (p * p2).sum(1)
    print(f"n={n} s={sig} rho={rho}: eval={c.value:.10f} bound/val={c.bound/c.value:.1e} MC={f.mean():.10f} se={f.std()/math.sqrt(N):.1e} z={(f.mean()-c.value)/(f.std()/math.sqrt(N)):+.2f}")

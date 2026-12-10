"""Referee checks for P452 T1: Lemma E identities, Prop 3.1 sign rule, NS positivity, label-smoothing crossing,
E|cos Z|. Seed 0."""
import numpy as np
import mpmath as mp
import sympy as sp

rng = np.random.default_rng(0)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# (E1) <softmax(z) - e_l, z> = E_p z - z_l = CE - entropy = (CE - log V) + KL(p||U)
worst = [0, 0, 0, 0]
for _ in range(20000):
    V = rng.integers(2, 40)
    z = rng.standard_normal(V) * rng.uniform(0.01, 6)
    l = rng.integers(V)
    p = softmax(z)
    chi = p - np.eye(V)[l]
    phi = chi @ z
    ce = -np.log(p[l])
    H = -(p * np.log(p)).sum()
    KL = (p * np.log(p * V)).sum()
    worst[0] = max(worst[0], abs(phi - (p @ z - z[l])))
    worst[1] = max(worst[1], abs(phi - (ce - H)))
    worst[2] = max(worst[2], abs(phi - (ce - np.log(V) + KL)))
    # S >= L - log V always (KL >= 0)
    worst[3] = min(worst[3], phi - (ce - np.log(V)))
print("E1 max errs: E_p z - z_l %.1e, CE-H %.1e, (CE-logV)+KL %.1e; min(S-(L-logV)) %.3e (>=0)" % tuple(worst))

# symbolic: CE - H = E_p z - z_l
zs = sp.symbols("z0:4")
Z = sum(sp.exp(s) for s in zs)
ps = [sp.exp(s) / Z for s in zs]
ce = -sp.log(ps[0])
negH = sum(p * sp.log(p) for p in ps)
lhs = sum(p * s for p, s in zip(ps, zs)) - zs[0]
diff = sp.simplify(sp.expand_log(ce + negH - lhs, force=True))
print("sympy (CE - H) - (E_p z - z_l), V=4:", diff)

# (E4), (E5) bounds
m4 = m5 = 0
for _ in range(20000):
    V = rng.integers(2, 30)
    z = rng.standard_normal(V) * rng.uniform(0, 3)
    dz = rng.standard_normal(V) * rng.uniform(0, 3)
    l = rng.integers(V)
    f = lambda w: (softmax(w) - np.eye(V)[l]) @ w
    L = lambda w: -np.log(softmax(w)[l])
    zp = z + dz
    bnd = np.linalg.norm(z) * np.linalg.norm(dz) + 1.5 * np.linalg.norm(dz) ** 2
    m4 = max(m4, abs(f(zp) - f(z) - (L(zp) - L(z))) / max(bnd, 1e-300))
    chir = np.full(V, 1 / V) - np.eye(V)[l]
    m5 = max(m5, abs(f(z) - chir @ z) / max(2 * np.linalg.norm(z) ** 2, 1e-300))
print("E4 max ratio (<=1): %.3f   E5 max ratio (<=1): %.3f" % (m4, m5))

# (E6) and Prop 3.1 sign rule on z = a e_l + b 1
bad = 0
for _ in range(5000):
    V = rng.integers(2, 50)
    a, b = rng.standard_normal(2) * 3
    z = b * np.ones(V)
    z[0] += a
    p = softmax(z)
    S = (p - np.eye(V)[0]) @ z
    L = -np.log(p[0])
    bad += (np.sign(S) != np.sign(L - np.log(V))) and abs(a) > 1e-9
    assert abs(S + a * (1 - p[0])) < 1e-9 and abs(L - np.log1p((V - 1) * np.exp(-a))) < 1e-9
print("Prop 3.1 sign(S) = sign(L - log V) on the symmetric family: mismatches =", bad)
# without the symmetric form the converse fails: find S > 0 with L < log V
for _ in range(100000):
    V = 3
    z = rng.standard_normal(V) * 2
    p = softmax(z)
    S = (p - np.eye(V)[0]) @ z
    L = -np.log(p[0])
    if S > 0 and L < np.log(V):
        print("  general z: S>0 while L<log V, e.g. z =", np.round(z, 3), "S=%.4f L-logV=%.4f" % (S, L - np.log(V)))
        break

# Muon NS quintic positivity
a, b, c = 3.4445, -4.7750, 2.0315
print("NS: q(u)=a+bu+cu^2 discriminant %.4f, min q %.4f at u=%.4f" % (b * b - 4 * a * c, a - b * b / (4 * c), -b / (2 * c)))
s = np.linspace(1e-6, 1, 200001)
x = s.copy()
for K in range(1, 6):
    x = a * x + b * x ** 3 + c * x ** 5
    print("  K=%d: min_{(0,1]} p^K(s)/s = %.4f, max_{(0,1]} p^K = %.4f, min p^K = %.3e" % (K, (x / s).min(), x.max(), x.min()))
# sum_i s_i p(s_i) >= min(p/s) * sum s_i^2 = min(p/s) for Frobenius-normalised singular values
w = np.linspace(1e-6, 3, 300001)
print("  p(s)/s > 0 on (0,3]:", bool(((a + b * w ** 2 + c * w ** 4) > 0).all()))

# label smoothing crossing c* = 0.5 log((V-1) q/(1-q))
for V, eps in [(5, 0.1), (50, 0.1), (2, 0.2)]:
    q = 1 - eps + eps / V
    cs = 0.5 * np.log((V - 1) * q / (1 - q))
    z = -cs * np.ones(V)
    z[0] = cs
    p = softmax(z)
    print("LS V=%d eps=%.1f: c*=%.6f, p_l - q_l at c* = %.2e" % (V, eps, cs, p[0] - q))

mp.mp.dps = 30
Ecos = mp.quad(lambda t: abs(mp.cos(t)) * mp.npdf(t), mp.linspace(-40, 40, 81))
print("E|cos Z| =", mp.nstr(Ecos, 12))

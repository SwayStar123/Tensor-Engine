from sec7_11_common import *
rng = np.random.default_rng(1)

# (48)
for v in [[1.0], [1, 1], [1, 1, 1, 1, 1], [9, .01, .01], [3, .2], [5, 1, .1, .1, 0.0], list(np.ones(30))]:
    v = np.array(v, float)
    Q = (rng.standard_normal((2_000_000, len(v))) ** 2 * v).sum(1)
    s = np.sqrt(Q)
    zcheck(f'(48) M1 v={np.round(v[:5],2)}.. len{len(v)}', s.mean(), s.std() / np.sqrt(len(s)), m1_quad(v))
v = np.array([1, 1.])
Q = np.sqrt((rng.standard_normal((2_000_000, 2)) ** 2 * v).sum(1))
control('(48) M1 vs sqrt(sum v) flat K=2', Q.mean(), Q.std() / np.sqrt(len(Q)), np.sqrt(2))

# (49)-(51), sizes
profiles = [
    dict(r=[1, 1, 1, 1, 1, 1], c=[1] * 5, lam=[1, 1]),
    dict(r=[2.5, 1, .5, 1.5, 0.5, 0.0], c=[3, .5, .5, 0.2, 0.8], lam=[3, .2]),
    dict(r=[2, 2, .1, .1, 1, 0.8], c=[1, 1, 1, 1, 1], lam=[9, .01, .01]),
    dict(r=[1, 2, 3], c=[.1, 4, .5, 1.0], lam=[1, 2, 0.5]),
    dict(r=[0.5, 1.5, 1, 0, 2, 1], c=[1, 0, 2, 1], lam=[1.0]),
]
for pi, pr in enumerate(profiles):
    r, c, lam = map(np.array, (pr['r'], pr['c'], pr['lam']), [float] * 3)
    m, n = len(r), len(c)
    N = 400_000
    G, _ = sample_G(rng, N, r, c, lam)
    rn = np.linalg.norm(G, axis=2)  # (N,m)
    cn = np.linalg.norm(G, axis=1)  # (N,n)
    grow = np.sqrt(n) * rn.sum(1)
    gcol = np.sqrt(m) * cn.sum(1)
    fr = np.sqrt(n) * np.sqrt(r).sum() * m1_quad(lam) * m1_quad(c)
    fc = np.sqrt(m) * np.sqrt(c).sum() * m1_quad(lam) * m1_quad(r)
    zcheck(f'(50) gain_row profile{pi}', *mean_se(grow), fr)
    zcheck(f'(51) gain_col profile{pi}', *mean_se(gcol), fc)
    # sizes
    with np.errstate(invalid='ignore', divide='ignore'):
        Ur = np.where(rn[:, :, None] > 0, G * np.sqrt(n) / rn[:, :, None], 0.0)
        Uc = np.where(cn[:, None, :] > 0, G * np.sqrt(m) / cn[:, None, :], 0.0)
    mp, npl = (r > 0).sum(), (c > 0).sum()
    sr = (Ur ** 2).sum((1, 2))
    sc = (Uc ** 2).sum((1, 2))
    report(f'size_row = n m_+ exactly profile{pi}', np.allclose(sr, n * mp), f'{sr.mean():.6f} vs {n*mp}')
    report(f'size_col = m n_+ exactly profile{pi}', np.allclose(sc, m * npl), f'{sc.mean():.6f} vs {m*npl}')
    # (49) law of a row norm: compare E||G_i|| and E||G_i||^2
    i = int(np.argmax(r))
    zcheck(f'(49) E||G_i|| profile{pi}', *mean_se(rn[:, i]), np.sqrt(r[i]) * m1_quad(lam) * m1_quad(c))
    if pi in (0, 2):
        wrong = np.sqrt(n) * np.sqrt(r).sum() * np.sqrt(lam.sum() * c.sum())
        control(f'(50) with sqrt(E||row||^2) profile{pi}', *mean_se(grow), wrong)
        wrong2 = np.sqrt(m) * np.sqrt(c).sum() * np.sqrt(lam.sum() * r.sum())
        control(f'(51) with sqrt(E||col||^2) profile{pi}', *mean_se(gcol), wrong2)
    # swap m,n control (only when m != n)
    if m != n and pi == 1:
        control('(50) with n<->m swapped sqrt factor', *mean_se(grow), np.sqrt(m) * np.sqrt(r).sum() * m1_quad(lam) * m1_quad(c))

# (52) bounds on many random v
worst1, worst2, worst_ratio = 1, 1, 0
viol = 0
vs = []
for _ in range(2500):
    k = int(rng.integers(1, 40))
    kind = rng.integers(0, 6)
    if kind == 0:
        v = np.zeros(k); v[rng.integers(k)] = 1.0
    elif kind == 1:
        v = np.array([1.0, 10 ** rng.uniform(-6, 0)])
    elif kind == 2:
        v = rng.dirichlet(np.full(k, 10 ** rng.uniform(-2, 1)))
    elif kind == 3:
        v = np.exp(rng.normal(0, 3, k))
    elif kind == 4:
        v = np.ones(k)
    else:
        v = np.array([1.0, 1.0 * 10 ** rng.uniform(-3, 0), 1.0 * 10 ** rng.uniform(-3, 0)])
    v = v / v.sum()
    vs.append(v)
    M1 = m1_quad(v)
    lhs = 1 - M1
    rhs = (v ** 2).sum()
    worst1 = min(worst1, M1 / 1.0 - np.sqrt(2 / np.pi))   # lower bound slack
    worst2 = min(worst2, M1 and (1 - M1 + 0) * -1 + rhs)   # slack of second bound: rhs - lhs
    viol += (lhs > rhs + 1e-9) or (M1 < np.sqrt(2 / np.pi) - 1e-9) or (M1 > 1 + 1e-9)
    if rhs > 0:
        worst_ratio = max(worst_ratio, lhs / rhs)
report('(52) both bounds hold on 2500 random v (one-hot, two-point, dirichlet, lognormal, flat)', viol == 0,
       f'violations={viol}, min slack lower={worst1:.3e}, min slack(rhs-lhs)={worst2:.3e}, max (1-M1/sqrt)/(sum v^2/(sum v)^2)={worst_ratio:.4f}')
# exact-ish dense two-point scan
viol2 = 0
mr = 0
for x in np.logspace(-8, 0, 200):
    v = np.array([1.0, x]); v /= v.sum()
    M1 = m1_quad(v)
    viol2 += (1 - M1 > (v ** 2).sum() + 1e-9)
    mr = max(mr, (1 - M1) / (v ** 2).sum())
report('(52) two-point scan', viol2 == 0, f'max ratio lhs/rhs={mr:.4f}')
# flat K: tightness
for K in (1, 2, 5, 50):
    v = np.ones(K) / K
    print(f'  flat K={K}: 1-M1/sqrt={1-m1_quad(v):.5f}  bound={1/K:.5f}')

# (53) truncation bound and sup|I''|
def Ifun_parts(t, v):
    a = 1 + 2 * t[:, None] * v[None, :]
    P = np.exp(-0.5 * np.log(a).sum(1))
    s1 = (v / a).sum(1)
    s2 = ((v / a) ** 2).sum(1)
    f = 1 - P
    f1 = P * s1
    f2 = -P * (s1 ** 2 + 2 * s2)
    return f, f1, f2

def I2(t, v):
    f, f1, f2 = Ifun_parts(t, v)
    return (f2 * t ** -1.5 - 3 * f1 * t ** -2.5 + 3.75 * f * t ** -3.5) / (2 * np.sqrt(np.pi))

v0 = np.array([1.0, 0.3, 0.05]); t0 = np.array([0.7]); h = 1e-4
I = lambda t: (Ifun_parts(t, v0)[0] * t ** -1.5 / (2 * np.sqrt(np.pi)))
fd = (I(t0 + h) - 2 * I(t0) + I(t0 - h)) / h ** 2
report('(53) analytic I\'\' matches finite difference', abs(fd[0] - I2(t0, v0)[0]) < 1e-5, f'{fd[0]:.6f} vs {I2(t0,v0)[0]:.6f}')
bad = 0
bad_tr = 0
for _ in range(300):
    k = int(rng.integers(1, 12))
    v = np.exp(rng.normal(0, 2, k))
    u = 10 ** rng.uniform(-5, 0)
    V = 10 ** rng.uniform(0, 5)
    S = v.sum()
    # omitted mass
    xs = np.linspace(np.log(1e-30), np.log(u), 20001)
    ts = np.exp(xs)
    a = np.log1p(2 * ts[:, None] * v[None, :]).sum(1)
    low = np.trapezoid(-np.expm1(-0.5 * a) * np.exp(-0.5 * xs), xs) / (2 * np.sqrt(np.pi))
    high = 1 / np.sqrt(np.pi * V) * 0.5 * 2  # exact int_V^inf t^{-3/2}/(2 sqrt pi) dt = 1/sqrt(pi V) upper (P>=0)
    # actual tail <= that; compute actual tail
    xs2 = np.linspace(np.log(V), np.log(1e30), 20001)
    ts2 = np.exp(xs2)
    a2 = np.log1p(2 * ts2[:, None] * v[None, :]).sum(1)
    tail = np.trapezoid(-np.expm1(-0.5 * a2) * np.exp(-0.5 * xs2), xs2) / (2 * np.sqrt(np.pi))
    bound = S * np.sqrt(u) / np.sqrt(np.pi) + 1 / np.sqrt(np.pi * V)
    bad_tr += (low + tail > bound + 1e-12)
    tt = np.exp(np.linspace(np.log(u), np.log(V), 4000))
    supI = np.abs(I2(tt, v)).max()
    b2 = ((S ** 2 + 2 * (v ** 2).sum()) * u ** -1.5 + 3 * S * u ** -2.5 + 3.75 * u ** -3.5) / (2 * np.sqrt(np.pi))
    bad += (supI > b2 * (1 + 1e-9))
report('(53) truncation bound on 300 random (v,u,V)', bad_tr == 0, f'violations={bad_tr}')
report('(53) stated sup|I\'\'| is an upper bound (dense grid, 300 cases)', bad == 0, f'violations={bad}')
finish()

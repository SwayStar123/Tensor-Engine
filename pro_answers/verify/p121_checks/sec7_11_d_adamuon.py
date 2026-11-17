from sec7_11_common import *
from scipy.special import gammaln, eval_gegenbauer, eval_chebyt, eval_legendre
from scipy import integrate
rng = np.random.default_rng(4)

# (66)
for (r, c, lam) in [([1, 1, 1], [1, 1], [1.0]), ([1, 2, .5], [.3, 1.7, 1], [3, .2, 1]), ([1.0], [1.0], [9, .01, .01])]:
    r, c, lam = map(lambda a: np.array(a, float), (r, c, lam))
    G, _ = sample_G(rng, 1_000_000, r, c, lam)
    i, j = int(np.argmax(r)), int(np.argmax(c))
    g = G[:, i, j]
    ab = np.abs(g)
    # ratio E|g|/std with std exact sqrt(r c L1)
    sd = np.sqrt(r[i] * c[j] * lam.sum())
    al = np.sqrt(2 / np.pi) * m1_quad(lam) / np.sqrt(lam.sum())
    zcheck(f'(66) alpha lam={lam}', ab.mean() / sd, ab.std() / sd / np.sqrt(len(ab)), al)
    wrong = np.sqrt(2 / np.pi)
    if len(lam) > 1 and lam.max() / lam.min() > 10:
        control('(66) alpha=sqrt(2/pi) (Gaussian entry) when lam spiky', ab.mean() / sd, ab.std() / sd / np.sqrt(len(ab)), wrong)
    report(f'(66) bounds 2/pi<=alpha<=sqrt(2/pi) lam={lam}', 2 / np.pi - 1e-12 <= al <= np.sqrt(2 / np.pi) + 1e-12, f'{al:.5f}')

# (67) arcsine conditional
K, n = 3, 5
lam = np.array([1.0, 2.0, 0.5])
Z2 = rng.standard_normal((n, K))
H = (Z2 * lam) @ Z2.T
Af = Z2 * np.sqrt(lam)
N = 2_000_000
rows = rng.standard_normal((N, K)) @ Af.T
sg = np.sign(rows)
for (j, l) in [(0, 1), (2, 3), (1, 4)]:
    rho = H[j, l] / np.sqrt(H[j, j] * H[l, l])
    pred = 2 / np.pi * np.arcsin(rho)
    prod = sg[:, j] * sg[:, l]
    zcheck(f'(67) E[sign sign|X] pair {(j,l)} rho={rho:.3f}', prod.mean(), prod.std() / np.sqrt(N), pred)
    if abs(rho) > 0.4:
        control(f'(67) linear 2/pi*rho instead of arcsin pair {(j,l)}', prod.mean(), prod.std() / np.sqrt(N), 2 / np.pi * rho)

# (72) eigenvalues, multiplicities
def comb(nn, k):
    from scipy.special import comb as C
    return 0 if k < 0 or nn < 0 else int(round(C(nn, k, exact=True)))
def h_mult(d, l):
    if d == 2:
        return 2
    if d == 1:
        return 1 if l == 1 else 0
    return comb(d + l - 1, l) - comb(d + l - 3, l - 2)
def lam_formula(d, j):
    return (-1) ** j * np.exp(gammaln(d / 2) + gammaln(j + 0.5) - gammaln(j + (d + 1) / 2)) / np.pi
def lam_quad(d, l):
    if d == 2:
        # Chebyshev: w=(1-t^2)^(-1/2); P_l = T_l(t)
        f = lambda th: np.cos(l * th) * 1.0  # t=cos th, sign(cos th)
        val, _ = integrate.quad(lambda th: np.sign(np.cos(th)) * np.cos(l * th), 0, np.pi, points=[np.pi / 2], limit=400)
        return val / np.pi
    a = (d - 2) / 2
    w = lambda t: (1 - t * t) ** ((d - 3) / 2)
    num, _ = integrate.quad(lambda t: eval_gegenbauer(l, a, t) / eval_gegenbauer(l, a, 1.0) * w(t), 0, 1, limit=400)
    den, _ = integrate.quad(w, 0, 1)
    return num / den
ok = True
for d in (2, 3, 4, 5):
    for j in range(0, 4):
        l = 2 * j + 1
        a, b = lam_formula(d, j), lam_quad(d, l)
        ok &= abs(a - b) < 1e-7
        print(f'  d={d} l={l}: formula {a:+.8f} quadrature {b:+.8f} h={h_mult(d,l)}')
report('(72) eigenvalues (with signs) match Funk-Hecke quadrature for d=2..5, l=1,3,5,7', ok)
# multiplicity: dimension of harmonic polynomials: check d=3: 2l+1, d=4: (l+1)^2
report('(72) multiplicity h_{d,l}', all(h_mult(3, l) == 2 * l + 1 and h_mult(4, l) == (l + 1) ** 2 for l in range(1, 12)), 'd=3: 2l+1, d=4: (l+1)^2')
# Sum h lam^2 = 1
for d in (1, 2, 3, 4, 5):
    if d == 1:
        print('  d=1: lam=1 trivially'); continue
    J = 2_000_000
    js = np.arange(J)
    ls = 2 * js + 1
    if d == 2:
        hm = np.full(J, 2.0)
    else:
        from scipy.special import gammaln as gl
        # h = C(d+l-1,l) - C(d+l-3,l-2) via lgamma
        hm = np.exp(gl(d + ls) - gl(ls + 1) - gl(d)) - np.where(ls >= 2, np.exp(gl(d + ls - 2) - gl(ls - 1) - gl(d)), 0)
    lm = np.exp(gammaln(d / 2) + gammaln(js + 0.5) - gammaln(js + (d + 1) / 2)) / np.pi
    s = (hm * lm ** 2).sum()
    tail_scale = (hm * lm ** 2)[-1] * J  # ~ c / J^2
    report(f'(72) sum_j h lam^2 = 1 for d={d}', abs(1 - s) < 3 * (hm * lm ** 2)[-1] * J + 1e-9, f'partial sum={s:.12f}, 1-s={1-s:.2e} (tail est {(hm*lm**2)[-1]*J/2:.2e})')

def size2_formula(d, J=400000):
    if d == 1:
        return float(p(np.array(1.0)) ** 2)
    js = np.arange(J); ls = 2 * js + 1
    from scipy.special import gammaln as gl
    hm = np.full(J, 2.0) if d == 2 else np.exp(gl(d + ls) - gl(ls + 1) - gl(d)) - np.where(ls >= 2, np.exp(gl(d + ls - 2) - gl(ls - 1) - gl(d)), 0)
    lm = np.exp(gammaln(d / 2) + gammaln(js + 0.5) - gammaln(js + (d + 1) / 2)) / np.pi
    return float((hm * p(lm) ** 2).sum())
def gain_formula(d):
    l1 = np.exp(gammaln(d / 2) - 0.5 * np.log(np.pi) - gammaln((d + 1) / 2))
    return chi_mean(d) ** 2 / np.sqrt(d) * float(p(np.array(l1)))
for d in (1, 2, 3, 4):
    print(f'  formula d={d}: size^2={size2_formula(d):.5f}  gain/F*={gain_formula(d):.5f}')

# MC of executed NS5(sign G)
table = {}
cfg = {256: 30, 1024: 8, 2048: 3}
for d in (1, 2, 3, 4):
    for m in (256, 1024, 2048):
        if d == 1 and m > 256:
            continue
        sz, gn = [], []
        for _ in range(cfg[m]):
            Z1 = rng.standard_normal((m, d)); Z2 = rng.standard_normal((m, d))
            G = Z1 @ Z2.T
            Q = ns_matrix(np.sign(G))
            sz.append((Q ** 2).sum())
            gn.append((G * Q).sum() / np.linalg.norm(G))
        table[(d, m)] = (mean_se(sz), mean_se(gn))
        (s_, ss_), (g_, gs_) = table[(d, m)]
        print(f'  d={d} m=n={m}: size^2 MC {s_:.4f}+-{ss_:.4f} (formula {size2_formula(d):.4f}); gain/F* MC {g_:.5f}+-{gs_:.5f} (formula {gain_formula(d):.5f})', flush=True)
for d in (1, 2, 3, 4):
    ms = [m for m in (256, 1024, 2048) if (d, m) in table]
    ds_ = [abs(table[(d, m)][1][0] - gain_formula(d)) for m in ms]
    dz_ = [abs(table[(d, m)][0][0] - size2_formula(d)) for m in ms]
    mlast = ms[-1]
    (s_, ss_), (g_, gs_) = table[(d, mlast)]
    report(f'(75) gain/F* d={d}: |MC-formula| shrinks with m and rel err at m={mlast} < 2%', (ds_[-1] <= ds_[0] + 1e-9 or d == 1) and abs(g_ / gain_formula(d) - 1) < 0.02,
           f'abs devs {np.round(ds_,5)}; rel {g_/gain_formula(d)-1:+.4f}; z={(g_-gain_formula(d))/gs_:+.1f}')
    report(f'(73) size^2 d={d} [limit formula; finite-m MC]: dev shrinks with m and rel err at m={mlast} < 10%', (dz_[-1] <= dz_[0] + 1e-9 or d == 1) and abs(s_ / size2_formula(d) - 1) < 0.10,
           f'abs devs {np.round(dz_,4)}; rel {s_/size2_formula(d)-1:+.4f}')

# negative control: Gaussian equivalence
print('  --- Gaussian-equivalence control')
for d in (1, 2, 3, 4):
    for m in (256, 1024):
        al = np.sqrt(2 / np.pi) * chi_mean(d) / np.sqrt(d)
        sz, gn = [], []
        for _ in range(cfg[m] // (1 if m == 256 else 2) + 1):
            Z1 = rng.standard_normal((m, d)); Z2 = rng.standard_normal((m, d))
            G = Z1 @ Z2.T
            Sg = al * G / np.sqrt(d) + np.sqrt(1 - al ** 2) * rng.standard_normal((m, m))
            Q = ns_matrix(Sg)
            sz.append((Q ** 2).sum()); gn.append((G * Q).sum() / np.linalg.norm(G))
        (s_, ss_), (g_, gs_) = mean_se(sz), mean_se(gn)
        ex = table.get((d, m))
        if ex:
            print(f'  d={d} m={m}: Gauss-equiv size^2 {s_:.3f}+-{ss_:.3f} gain/F* {g_:.4f}+-{gs_:.4f}  | exact sign: size^2 {ex[0][0]:.3f} gain/F* {ex[1][0]:.4f}')
            zs = (s_ - ex[0][0]) / np.hypot(ss_, ex[0][1]); zg = (g_ - ex[1][0]) / np.hypot(gs_, ex[1][1])
            if d in (1, 2):
                report(f'CONTROL(fires) Gaussian-equivalence NS5 differs from exact sign MC (d={d}, m={m}): size z={zs:+.1f}, gain z={zg:+.1f}', abs(zs) > 4 or abs(zg) > 4)

# positive profiles cancel; gain acquires (1/m sum sqrt r)(1/n sum sqrt c)
m = n = 512; d = 2
def prof(k, s):
    x = np.exp(rng.normal(0, s, k)); return x / x.mean()
r, c = prof(m, 1.2), prof(n, 1.2)
fac = np.sqrt(r).mean() * np.sqrt(c).mean()
diffs, flats, nonflats = [], [], []
for _ in range(40):
    Z1 = rng.standard_normal((m, d)); Z2 = rng.standard_normal((n, d))
    g = Z1 @ Z2.T
    G = np.sqrt(r)[:, None] * g * np.sqrt(c)[None, :]
    assert np.array_equal(np.sign(G), np.sign(g))
    Q = ns_matrix(np.sign(g))
    Fexp = np.sqrt(m * n * d)
    a = (g * Q).sum() / Fexp
    b = (G * Q).sum() / Fexp
    flats.append(a); nonflats.append(b); diffs.append(b - fac * a)
mu, se = mean_se(diffs)
zcheck(f'(sign cancel) E gain(r,c) = factor*E gain(flat), factor={fac:.4f}', mu, se, 0.0)
mu1, se1 = mean_se(np.array(nonflats) - np.array(flats))
control('factor = 1 (profiles ignored)', mu1, se1, 0.0)
mu2, se2 = mean_se(np.array(nonflats) - np.mean(r) * np.mean(c) * np.array(flats) * 1.0)
control('factor = (1/m sum r^{1/2})(1/n sum c^{1/2}) replaced by sqrt of mean r times mean c... = 1', mu2, se2, 0.0)
mu3, se3 = mean_se(np.array(nonflats) - (np.sqrt(r).mean() * np.sqrt(c).mean()) ** 2 * np.array(flats))
control('factor squared', mu3, se3, 0.0)
finish()

"""Claims (6.13), (6.14), the f'' bound and midpoint error bound, delta_L."""
import sys
sys.path.insert(0, '.')
import routing_common as rc
from routing_common import *
from scipy import integrate, special

fails = 0
def rep(ok, msg):
    global fails
    fails += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'} {msg}")

# ---- (6.13): identity with incomplete gamma, numeric Laplace tail, and <= 2^q e^{-x/2}
worst_id, worst_num, worst_ratio, worst_bound = 0, 0, 0, 1e9
for q in range(1, 13):
    for x in np.concatenate([np.linspace(0.01, 5, 40), np.linspace(5, 200, 80)]):
        lhs = math.exp(-x) * sum(x ** j / math.factorial(j) for j in range(q))
        worst_id = max(worst_id, abs(lhs - special.gammaincc(q, x)))
        bound = 2.0 ** q * math.exp(-x / 2)
        worst_ratio = max(worst_ratio, lhs / bound)
        worst_bound = min(worst_bound, bound - lhs)
    for (V, W) in [(0.3, 2.0), (1.0, 5.0), (0.05, 40.0)]:
        num, _ = integrate.quad(lambda s_: (V + s_) ** (q - 1) * math.exp(-(V + s_) * W) / math.gamma(q), 0, 200.0 / W, epsabs=0, epsrel=1e-13, limit=800)
        lhs = math.exp(-V * W) * sum((V * W) ** j / math.factorial(j) for j in range(q))
        worst_num = max(worst_num, abs(num * W ** q - lhs) / lhs)
rep(worst_id < 1e-13, f"6.13 first inequality is the identity Q(q,x)=e^-x sum_(j<q) x^j/j!: max |lhs - gammaincc| = {worst_id:.2e} (q=1..12, x in [0.01,200])")
rep(worst_num < 1e-8, f"6.13 W^q * Laplace tail W^q int_V^inf t^(q-1)e^(-tW)/Gamma(q) dt (the normalised-by-W^-q moment tail) equals it: max REL diff {worst_num:.2e}")
rep(worst_ratio <= 1.0, f"6.13 <= 2^q e^(-x/2): max ratio lhs/bound = {worst_ratio:.4f} (q<=12); min slack {worst_bound:.3e}")
# tail is decreasing in x and W>=N e^-L monotonic -> evaluate at x0: check monotone
xs = np.linspace(0.01, 50, 2000)
for q in (1, 3, 7):
    v = special.gammaincc(q, xs)
    rep(bool(np.all(np.diff(v) <= 0)), f"6.13 tail monotone decreasing in x (q={q}) so W>=N e^-L can be used")

# ---- delta_L
for (N, sg, L) in [(8, 1.0, 3.0), (64, 1.5, 4.0), (5, 1.0, 2.0), (32, 3.0, 9.0)]:
    exact = 1 - (1 - 2 * special.ndtr(-L / sg)) ** N
    bnd = 2 * N * math.exp(-L ** 2 / (2 * sg ** 2))
    rep(exact <= bnd, f"delta_L: exact P(any |z|>L)={exact:.4e} <= 2N e^(-L^2/2s^2)={bnd:.4e} (N={N},sigma={sg},L={L})")

# ---- (6.14) pieces, per draw
def small_u(A, u0):   # int_0^{u0}(1-e^{-uA})u^{-3/2}du, closed form
    return -2 * (1 - np.exp(-u0 * A)) / math.sqrt(u0) + 2 * np.sqrt(np.pi * A) * special.erf(np.sqrt(A * u0))
A_, u0_ = 3.7, 0.05
qv, _ = integrate.quad(lambda u: (1 - math.exp(-u * A_)) * u ** -1.5, 0, u0_, epsabs=1e-13)
rep(abs(qv - small_u(A_, u0_)) < 1e-10, f"closed form of small-u integral matches quad ({qv:.10f} vs {small_u(A_, u0_):.10f})")
rng = np.random.default_rng(0)
for (N, k, L) in [(8, 2, 3.0), (16, 4, 2.0), (64, 2, 4.0), (5, 5, 1.0), (30, 3, 6.0)]:
    V, u0, U = 3.0 / (N * math.exp(-L)), 1e-6 * math.exp(-2 * L), 1e6 * math.exp(2 * L)
    # draws in [-L,L]: uniform, extremes, one-hot extremes
    z = rng.uniform(-L, L, (200000, N))
    z = np.concatenate([z, rng.choice([-L, L], size=(50000, N)), np.full((1, N), L), np.full((1, N), -L)])
    e = np.exp(z); W = e.sum(1)
    mask = topk_mask(z + 1e-9 * rng.standard_normal(z.shape), k)
    A = np.sum(np.where(mask, e ** 2, 0), 1)
    sq = np.sqrt(A) / W
    t_tail = sq * np.exp(-V * W)                                         # t>V part of E sqrtQ2's integrand
    t_bound = math.exp(-V * N * math.exp(-L))
    s_part = small_u(A, u0) / (2 * math.sqrt(math.pi)) / W
    s_bound = math.exp(L) * math.sqrt(u0) / math.sqrt(math.pi)
    # large-u part: (1/(2 sqrt(pi)))int_U^inf (1-e^{-uA}) u^{-3/2} = (1/(2 sqrt(pi)))(2/sqrt(U) - int_U^inf e^{-uA}u^{-3/2}) ; use total - small_to_U
    total = np.sqrt(A)
    big = (total - small_u(A, U) / (2 * math.sqrt(math.pi))) / W
    b_bound = math.exp(L) / (N * math.sqrt(math.pi * U))
    rep(bool(np.all(t_tail <= t_bound)), f"6.14 t-tail: max {t_tail.max():.3e} <= {t_bound:.3e} (N={N},k={k},L={L})")
    rep(bool(np.all(s_part <= s_bound * (1 + 1e-12))), f"6.14 small-u: max {s_part.max():.3e} <= e^L sqrt(u0/pi)={s_bound:.3e}  (ratio max {np.max(s_part) / s_bound:.3f})")
    rep(bool(np.all(big <= b_bound * (1 + 1e-9))), f"6.14 large-u: max {big.max():.3e} <= e^L/(N sqrt(pi U))={b_bound:.3e} (ratio max {np.max(big) / b_bound:.3f})")

# ---- f'' bound and midpoint error
def fval(z, r, t, u, sg):
    return np.exp(r * z - t * np.exp(z) - u * np.exp(2 * z)) * np.exp(-z ** 2 / (2 * sg ** 2)) / (sg * math.sqrt(2 * math.pi))
bad = 0
for (r, L, V, U, sg) in [(0, 3.0, 2.0, 1.0, 1.0), (2, 4.0, 5.0, 0.5, 2.0), (4, 5.0, 0.1, 0.01, 1.5), (1, 2.0, 10.0, 3.0, 0.5), (3, 6.0, 1.0, 1.0, 3.0)]:
    zs = np.linspace(-L, L, 20001)
    sup = 0.0
    for t in np.linspace(0, V, 9):
        for u in np.linspace(0, U, 9):
            f = fval(zs, r, t, u, sg)
            fpp = np.gradient(np.gradient(f, zs), zs)[5:-5]
            sup = max(sup, float(np.max(np.abs(fpp))))
    bound = math.exp(r * L) / (sg * math.sqrt(2 * math.pi)) * ((r + V * math.exp(L) + 2 * U * math.exp(2 * L) + L / sg ** 2) ** 2
                                                                + V * math.exp(L) + 4 * U * math.exp(2 * L) + 1 / sg ** 2)
    ok = sup <= bound
    bad += 0 if ok else 1
    rep(ok, f"f'' bound: sup|f''| on box (grid)={sup:.4e} <= stated {bound:.4e} (r={r},L={L},V={V},U={U},sigma={sg})")
# midpoint error
for (r, t, u, sg, a, b, M_) in [(0, 1.0, 0.1, 1.0, -2.0, 2.0, 40), (2, 0.5, 0.2, 1.5, -3.0, 3.0, 60)]:
    exact, _ = integrate.quad(lambda z: fval(z, r, t, u, sg), a, b, epsabs=1e-14, epsrel=1e-13, limit=500)
    h = (b - a) / M_
    mids = a + h * (np.arange(M_) + 0.5)
    mid = float(np.sum(fval(mids, r, t, u, sg)) * h)
    L = max(abs(a), abs(b))
    bound_f2 = math.exp(r * L) / (sg * math.sqrt(2 * math.pi)) * ((r + t * math.exp(L) + 2 * u * math.exp(2 * L) + L / sg ** 2) ** 2 + t * math.exp(L) + 4 * u * math.exp(2 * L) + 1 / sg ** 2)
    errb = (b - a) ** 3 / (24 * M_ ** 2) * bound_f2
    rep(abs(mid - exact) <= errb, f"midpoint error {abs(mid - exact):.3e} <= (b-a)^3/(24M^2) sup|f''| = {errb:.3e}")
print(f"FAILS: {fails}")

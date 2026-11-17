"""Answer §5 (real double-Wishart negative powers) and claim 1 (E sum s^-2 = inf at a square; 4/35 belongs to a
rectangular law). Also which law the P121 referee sampled. Optional argv[1]: PR #297 checkout for the engine's
`inverse_power_limit` and `spectral_response`."""
import sys
import math
import numpy as np
from scipy.special import gamma, gammaln, beta as B

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def hill(v, k=500):
    s = np.sort(v)[::-1]
    return 1.0 / np.mean(np.log(s[:k] / s[k]))


def svals(m, n, k, reps, rng, chunk=20000):
    out = []
    for i in range(0, reps, chunk):
        c = min(chunk, reps - i)
        g = rng.standard_normal((c, m, k)) @ rng.standard_normal((c, k, n))
        out.append(np.linalg.svd(g, compute_uv=False)[:, :min(m, n, k)])
    return np.concatenate(out)


rng = np.random.default_rng(123)
print("== claim 1: the P121 referee's 4/35 was sampled at (m,n,K) = (10,12,4) and permutations (hard_edge.py of "
      "cl-verify-p121), a rectangular law: r=4, others 10,12 -> 4/((10-4-1)(12-4-1)) = 4/35")
check("(5.9) arithmetic 4/35", abs(4 / ((10 - 4 - 1) * (12 - 4 - 1)) - 4 / 35) < 1e-15)

# square: E sum s^-2 infinite (tail index 1/2), finite iff -2p < nu = 1
for N in (4, 8):
    s = svals(N, N, N, 400_000, rng)
    for a, pred in ((2.0, 0.5), (1.0, 1.0), (0.6, 1 / 0.6)):
        v = (s ** -a).sum(1)
        h = hill(v)
        check(f"(5.1) square {N}^3: tail index of sum s^-{a} = nu/a = {pred:.2f} (mean finite iff a < 1)",
              abs(h - pred) < 0.2 * pred, f"Hill {h:.3f}; running means at 1e5/2e5/4e5: "
              f"{v[:100000].mean():.4g} {v[:200000].mean():.4g} {v.mean():.4g}")

# rectangular exact inverse moment (5.9) and the relative correction (5.10)
for (m, n, k) in [(10, 12, 4), (48, 48, 24), (16, 48, 8), (30, 20, 25)]:
    r, (a, b) = min(m, n, k), sorted([m, n, k])[1:]
    pred = r / ((a - r - 1) * (b - r - 1))
    s = svals(m, n, k, 200_000, rng)
    v = (s ** -2.0).sum(1)
    se = v.std() / math.sqrt(v.size)
    check(f"(5.9) E sum s^-2 = r/((a-r-1)(b-r-1)) at {m},{n},{k}", abs(v.mean() - pred) < 4 * se,
          f"MC {v.mean():.6g} ± {se:.2g} vs {pred:.6g} (z {(v.mean() - pred) / se:+.2f})")
    free = r / ((a - r) * (b - r))
    print(f"     free equivalent {free:.6g}; exact/free = {pred / free:.5f} = 1/((1-1/ga)(1-1/gb)) = "
          f"{1 / ((1 - 1 / (a - r)) * (1 - 1 / (b - r))):.5f}; control free vs MC z = {(v.mean() - free) / se:+.1f}")

# P121 referee's engine numbers (hard_edge.log of cl-verify-p121): engine (free) p=-1 vs MC
for (shape, eng, mc, se, r, a, b) in [((48, 48, 24), 4.1667, 4.5366, 0.00453, 24, 48, 48),
                                     ((16, 48, 8), 2.5, 2.9388, 0.00695, 8, 16, 48)]:
    corr = eng / ((1 - 1 / (a - r)) * (1 - 1 / (b - r)))
    check(f"(5.10) the exact correction carries #297's p=-1 value at {shape} onto the referee's MC",
          abs(corr - mc) < 4 * se + 0.01 * mc, f"engine {eng} x correction = {corr:.4f} vs MC {mc} ± {se}"
          " (MC there normalised by the executed norm; agreement to the norm-fluctuation level)")

# (5.3) explicit bound E s_min^-t <= C_a C_b
def C(nu_a, r, t):
    return r ** max(1, t / 2) * 2 ** (-t / 2) * gamma((nu_a - t) / 2) / gamma(nu_a / 2)


for (m, n, k, t) in [(6, 6, 6, 0.8), (6, 9, 6, 0.8), (5, 12, 8, 3.0), (10, 12, 4, 4.0)]:
    r, (a, b) = min(m, n, k), sorted([m, n, k])[1:]
    s = svals(m, n, k, 200_000, rng)
    v = s[:, -1] ** -t
    bound = C(a - r + 1, r, t) * C(b - r + 1, r, t)
    check(f"(5.3) E s_min^-{t} <= C_a C_b at {m},{n},{k}", v.mean() <= bound, f"MC {v.mean():.4g} vs bound {bound:.4g}"
          f" (slack x{bound / v.mean():.1f})")
    q, eps = t / 2, np.quantile(s[:, -1], 0.05)
    lhs = ((s ** -q).sum(1) * (s[:, -1] < eps)).mean()
    check(f"(5.4) truncation bound q={q}, eps=q05", lhs <= r * eps ** (t - q) * bound,
          f"MC {lhs:.4g} vs {r * eps ** (t - q) * bound:.4g}")

# (5.5) radial factorisation: E sum y^-alpha = L_alpha E tr Z^-alpha with T_a, T_b independent of Z
for (N, alpha) in ((4, 0.3), (6, 0.2)):
    r = a = b = N
    reps = 400_000
    za, zb = rng.standard_normal((reps, a, r)), rng.standard_normal((reps, b, r))
    wa, wb = np.einsum("rai,raj->rij", za, za), np.einsum("rai,raj->rij", zb, zb)
    ta, tb = np.trace(wa, axis1=1, axis2=2), np.trace(wb, axis1=1, axis2=2)
    y = np.linalg.eigvals(wa @ wb).real
    z = y / (ta * tb)[:, None]
    lhs = (y ** -alpha).sum(1)
    L = 4 ** -alpha * math.exp(gammaln(a * r / 2 - alpha) + gammaln(b * r / 2 - alpha) - gammaln(a * r / 2)
                               - gammaln(b * r / 2))
    rhs = L * (z ** -alpha).sum(1)
    se = math.hypot(lhs.std(), rhs.std()) / math.sqrt(reps)
    check(f"(5.5) E sum y^-a = L_a E tr Z^-a at {N}^3, a={alpha}", abs(lhs.mean() - rhs.mean()) < 4 * se,
          f"{lhs.mean():.5f} vs {rhs.mean():.5f} ± {se:.1g}; max eig Z {z.max():.3f} <= 1; corr(T_aT_b, trZ^-a) "
          f"{np.corrcoef(ta * tb, (z ** -alpha).sum(1))[0, 1]:+.4f}")
    # how slowly the series converges at the square hard edge: b_j = E tr (I - Z)^j
    for J in (10, 100, 1000, 10000):
        coef = np.exp(gammaln(alpha + np.arange(J + 1)) - gammaln(alpha) - gammaln(np.arange(J + 1) + 1))
        part = sum(c * ((1 - z) ** j).sum(1).mean() for j, c in enumerate(coef[: min(J + 1, 2001)]))
        if J > 2000:
            break
        print(f"     series partial sum J={J}: L*sum = {L * part:.5f} (target {lhs.mean():.5f})")
    beta_ = 0.49
    for J in (6, 10):
        rem = (math.exp(gammaln(alpha + J + 1) - gammaln(alpha) - gammaln(beta_ + J + 1) + gammaln(beta_))
               * L * r * C(1, r, 2 * beta_) ** 2 / (4 ** -beta_ * math.exp(gammaln(a * r / 2 - beta_)
                                                    + gammaln(b * r / 2 - beta_) - gammaln(a * r / 2) - gammaln(b * r / 2))))
        print(f"     (5.6) remainder bound after J={J} Wick moments (beta={beta_}): {rem:.3g} vs value {lhs.mean():.3g}"
              f"; Wick pairings ((2J-1)!!)^2 = {float(np.prod(np.arange(1, 2 * J, 2))) ** 2:.2g}")

# (5.8) Fuss-Catalan Mellin transform and beta representation
U = rng.beta(1 / 3, 2 / 3, 4_000_000)
V = rng.beta(2 / 3, 5 / 6, 4_000_000)
X = 27 / 4 * U * V
for p in (1, 2, 3, -0.2, -0.3):
    mell = gamma(3 * p + 1) / (gamma(p + 1) * gamma(2 * p + 2))
    ex = (27 / 4) ** p * (gamma(1 / 3 + p) / gamma(1 / 3) * gamma(1) / gamma(1 + p)) * (
        gamma(2 / 3 + p) / gamma(2 / 3) * gamma(3 / 2) / gamma(3 / 2 + p))
    mc = (X ** p).mean()
    # MC only where X^p has a finite variance (p > -1/6): the density is ~ x^-2/3 at 0
    check(f"(5.8) Mellin p={p}: Gamma(3p+1)/(Gamma(p+1)Gamma(2p+2)) = beta product", abs(mell - ex) < 1e-12 * abs(mell)
          and (p < -1 / 6 or abs(mc - mell) < 0.01 * mell), f"{mell:.6f} beta-exact {ex:.6f} MC {mc:.5f}")
N = 300
s = svals(N, N, N, 40, rng)
x = (s ** 2 / N ** 2).ravel()
for j, fc in ((1, 1), (2, 3), (3, 12)):
    check(f"(5.8) FC_2 moment {j} at N=300", abs((x ** j).mean() - fc) < 0.03 * fc, f"{(x ** j).mean():.4f} vs {fc}")

# normalised rank-one exception and the normalised threshold (r >= 2)
s = svals(5, 7, 1, 1000, rng)
check("rank one: normalised singular value is exactly 1", np.allclose(s[:, 0] / np.linalg.norm(s, axis=1), 1))
s = svals(6, 6, 6, 400_000, rng)
t = s / np.linalg.norm(s, axis=1, keepdims=True)
for a, pred in ((2.0, 0.5), (0.8, 1.25)):
    h = hill((t ** -a).sum(1))
    check(f"normalised square 6^3: tail index of sum t^-{a} = 1/a", abs(h - pred) < 0.2 * pred, f"Hill {h:.3f}")

# (5.4 heuristic) growth of the per-rank normalised expectation below -1/3: d^(-1-3p)
for p in (-0.4,):
    vals = []
    for N in (8, 16, 32, 64):
        s = svals(N, N, N, 20000 if N < 64 else 4000, rng)
        vals.append(((s ** 2 / N ** 2) ** p).sum(1).mean() / N)
    sl = np.polyfit(np.log([8, 16, 32, 64]), np.log(vals), 1)[0]
    print(f"heuristic §5.4: per-rank E tr (s^2/d^2)^{p} at d=8..64: {np.round(vals, 3)}; log-slope {sl:.3f} vs "
          f"predicted -1-3p = {-1 - 3 * p:.2f} (heavy tail: MC means are noisy)")

if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
    from tensor_engine.equivalents import inverse_power_limit, Separable, Profile
    print("== engine inverse_power_limit (refuses 2|p| >= limit) vs exact finiteness -2p < nu (answer 5.1):")
    for (m, n, k) in [(8, 8, 8), (8, 9, 100), (16, 48, 8), (48, 48, 24), (10, 12, 4), (32, 32, 33)]:
        sep = Separable(Profile.of(np.ones(m)), Profile.of(np.ones(n)), Profile.of(np.ones(k)))
        lim = inverse_power_limit(sep)
        r, (a, b) = min(m, n, k), sorted([m, n, k])[1:]
        nu = min(a - r + 1, b - r + 1)
        print(f"   {m},{n},{k}: engine admits 2|p| < {lim:.4g}; expectation finite for 2|p| < {nu}; "
              f"refused-but-finite band 2|p| in [{lim:.4g}, {nu})")
print("FAILS:", fails)

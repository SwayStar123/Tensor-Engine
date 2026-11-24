"""P410 claim 3: the complete-pair (U-statistic) Fieller bound under kurtosis <= 9 against the shipped `tp.kappa.fieller`;
its replica floor, the Laplace bound it rests on, its coverage at the floor under premise-satisfying laws (the
two-point extremal one included), a premise-violating negative control, and the rare-spike obstruction at R = 12."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from tensor_engine.tp.kappa import KURTOSIS, MISS, fieller

DELTA = MISS                      # 0.0027 per event, as shipped
B = (KURTOSIS + 3) / 2            # E Y^2 bound for Y = (Q - Q')^2 / (2 sigma^2)


def kl(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def d_of(n0):
    """The d in (0, 1) with n0 KL(d/b || 1/b) = log(1/delta), or None."""
    f = lambda d: n0 * kl(d / B, 1 / B) - math.log(1 / DELTA)
    return optimize.brentq(f, 1e-300, 1 - 1e-12) if f(1e-300) > 0 else None


def k_new(R):
    m0 = R // 2
    d = d_of(m0 // 2)
    return None if d is None else math.sqrt((KURTOSIS + 3 * (m0 - 1)) / (m0 ** 3 * DELTA)) / d


def k_old(R):
    m = R // 2
    n = m // 2
    c = math.sqrt((KURTOSIS + 3) * math.log(1 / MISS) / n) if n else math.inf
    return None if c >= 1 else math.sqrt((KURTOSIS + 3 * (m - 1)) / (m ** 3 * MISS)) / (1 - c)


def floors():
    old = next(R for R in range(4, 2000) if k_old(R) is not None)
    new = next(R for R in range(4, 2000) if k_new(R) is not None)
    probe = [(1.0, 1.0, 1e-6, 0.0, 1e-6)]     # a sure-finite moment set: fieller's own floor
    shipped = next(R for R in range(4, 2000) if fieller(probe[0], R) is not None)
    print(f"floors: shipped fieller finite from R = {shipped}; old formula {old}; new (KL) {new}; "
          f"d at the new floor {d_of(new // 4):.5f}")
    for R in (132, 144, 160, 192, 224, 256, 284):
        kn, ko = k_new(R), k_old(R)
        print(f"  R={R}: sqrt K new {math.sqrt(kn):.3f}" + (f", old {math.sqrt(ko):.3f}" if ko else ", old none"))


def laplace_bound():
    """max E e^{-tY} over laws on a grid of [0, Ymax] with E Y = 1, E Y^2 <= b (an LP) vs 1 - 1/b + e^{-bt}/b."""
    ys = np.concatenate([np.linspace(0, 3 * B, 3001), [B]])
    worst = 0.0
    for t in (0.01, 0.1, 0.5, 1, 2, 5):
        res = optimize.linprog(-np.exp(-t * ys), A_ub=[ys ** 2], b_ub=[B], A_eq=[np.ones_like(ys), ys],
                               b_eq=[1, 1], bounds=(0, None), method="highs")
        bound = 1 - 1 / B + math.exp(-B * t) / B
        worst = max(worst, -res.fun - bound)
    print(f"Laplace bound: LP max minus the bound over t (<= 0 means it holds): {worst:.3g}")


def complete_moments(u, w):
    """Complete ordered-pair means of U, W and the S*(r) coefficients (astra's formula, O(R^2))."""
    R = len(u)
    out = []
    for x, y in ((u, u), (u, w), (w, w)):
        # kernels X_ij = x_ij, Y_ij = y_ij over ordered i != j (x, y: R x R with zero diagonals)
        off = ~np.eye(R, dtype=bool)
        sq = (x * y)[off].sum() / (R * (R - 1))
        tx, ty = x[off].sum(), y[off].sum()
        hx, hy = x.sum(1) + x.sum(0), y.sum(1) + y.sum(0)       # edges incident to each index (diagonal is 0)
        # sum over i != j of x_ij * (sum of y over edges disjoint from {i, j})
        disjoint = ty - hy[:, None] - hy[None, :] + y + y.T
        cross = (x * disjoint)[off].sum() / (R * (R - 1) * (R - 2) * (R - 3))
        out.append(sq - cross)
    off = ~np.eye(R, dtype=bool)
    return u[off].mean(), w[off].mean(), *out


def brute_moments(u, w, rng, draws=20000):
    """The same by averaging the disjoint statistic over random permutations (a check of the closed form)."""
    R = len(u)
    acc = np.zeros(5)
    for _ in range(draws):
        p = rng.permutation(R)
        i, j = p[0:R // 2 * 2:2], p[1:R // 2 * 2:2]
        U, W = u[i, j], w[i, j]
        h = len(U) // 2 * 2
        du, dw = U[:h:2] - U[1:h:2], W[:h:2] - W[1:h:2]
        acc += [U.mean(), W.mean(), (du * du).mean() / 2, (du * dw).mean() / 2, (dw * dw).mean() / 2]
    return acc / draws


def interval(moments, K):
    u, w, suu, suw, sww = moments
    sq, lin, con = w * w - K * sww, u * w - K * suw, u * u - K * suu
    if sq <= 0:
        return None
    root = math.sqrt(max(lin * lin - sq * con, 0.0))
    lo, hi = (lin - root) / sq, (lin + root) / sq
    return (lo, hi) if lo > 0 else None


def kernels(rows):
    """rows: R x 4 (a_g, b_g, a_h, b_h); U_ij = B_g,i A_h,j, W_ij = B_h,i A_g,j (zero diagonal)."""
    a_g, b_g, a_h, b_h = rows.T
    u, w = np.outer(b_g, a_h), np.outer(b_h, a_g)
    np.fill_diagonal(u, 0)
    np.fill_diagonal(w, 0)
    return u, w


def coverage(name, draw, rho, R, trials, rng, disjoint=False):
    K = k_new(R)
    miss = finite = narrow = 0
    for _ in range(trials):
        u, w = kernels(draw(rng, R))
        if disjoint:
            i = np.arange(0, R // 2 * 2, 2)
            U, W = u[i, i + 1], w[i, i + 1]
            h = len(U) // 2 * 2
            du, dw = U[:h:2] - U[1:h:2], W[:h:2] - W[1:h:2]
            m = (U.mean(), W.mean(), (du * du).mean() / 2, (du * dw).mean() / 2, (dw * dw).mean() / 2)
        else:
            m = complete_moments(u, w)
        iv = interval(m, K)
        if iv is not None:
            finite += 1
            miss += not iv[0] <= rho <= iv[1]
            narrow += 0.5 * math.log2(iv[1] / iv[0]) <= 0.25
    print(f"  {name} R={R} ({'disjoint' if disjoint else 'complete'}): miss {miss}/{trials} "
          f"(budget {2 * DELTA:.4f}), finite {finite}, quarter-octave {narrow}")


def laws():
    p9 = (1 - math.sqrt(2 / 3)) / 2              # Bernoulli with centred kurtosis exactly 9

    def spike(p, J):
        def draw(rng, R):
            rows = np.ones((R, 4))
            rows[:, 1] += J * (rng.random(R) < p)
            return rows
        return draw, 1 + p * J

    def gauss(rng, R, cv=0.05, rho=1.3):
        rows = 1 + cv * rng.standard_normal((R, 4))
        rows[:, 1] *= rho
        return rows
    return p9, spike, gauss


def main():
    floors()
    laplace_bound()
    rng = np.random.default_rng(0)
    u, w = kernels(1 + 0.3 * rng.standard_normal((8, 4)))
    print("closed form vs permutation average (R=8):",
          np.round(complete_moments(u, w), 5), np.round(brute_moments(u, w, rng), 5))
    p9, spike, gauss = laws()
    print(f"kurtosis-9 Bernoulli p = {p9:.6f}: centred kurtosis {1 / (p9 * (1 - p9)) - 3:.6f}")
    print("coverage (premise holds):")
    draw, rho = spike(p9, 3.0)
    coverage("two-point kurtosis 9, J=3", draw, rho, 132, 4000, rng)
    coverage("two-point kurtosis 9, J=3", draw, rho, 160, 4000, rng)
    coverage("gaussian rows cv 5%, rho 1.3", gauss, 1.3, 132, 2000, rng)
    coverage("gaussian rows cv 5%, rho 1.3", gauss, 1.3, 132, 2000, rng, disjoint=True)
    print("negative control (premise violated, Bernoulli p = 0.01: kurtosis "
          f"{1 / (0.01 * 0.99) - 3:.1f}):")
    draw, rho = spike(0.01, 50.0)
    coverage("rare spike J=50", draw, rho, 132, 2000, rng)
    print("obstruction: P(all rows ones) = (1 - p9)^R:",
          {R: round((1 - p9) ** R, 4) for R in (12, 54, 55, 132)},
          "; smallest R below 2*MISS:", math.ceil(math.log(2 * DELTA) / math.log(1 - p9)))
    p = 0.1
    print(f"mixture form (any law F, spike weight p = {p}, Bernoulli kurtosis {1 / (p * (1 - p)) - 3:.2f} < 9): a "
          f"valid procedure is finite under F with chance <= 2*MISS / (1-p)^R = {2 * DELTA / (1 - p) ** 12:.4f} at R=12")


if __name__ == "__main__":
    main()


def power(cvs=(0.01, 0.02, 0.05), Rs=(132, 160, 192, 256, 384), trials=400):
    """The quarter-octave pass rate of the complete-pair interval on Gaussian rows (each factor's CV ``cv``)."""
    rng = np.random.default_rng(1)
    for cv in cvs:
        rates = {}
        for R in Rs:
            K, ok = k_new(R), 0
            for _ in range(trials):
                rows = 1 + cv * rng.standard_normal((R, 4))
                iv = interval(complete_moments(*kernels(rows)), K)
                ok += iv is not None and 0.5 * math.log2(iv[1] / iv[0]) <= 0.25
            rates[R] = ok / trials
        print(f"  quarter-octave pass rate, factor CV {cv:.0%}: {rates}")


def mixture_kurtosis(p=0.1, J=1e4, cv=0.05, draws=400000):
    """Kurtosis of the centred kernel Q at the true ratio for F (Gaussian rows) mixed with a per-replica spike."""
    rng = np.random.default_rng(2)
    r1, r2 = 1 + cv * rng.standard_normal((draws, 4)), 1 + cv * rng.standard_normal((draws, 4))
    r1[:, 1] += J * (rng.random(draws) < p)
    r2[:, 1] += J * (rng.random(draws) < p)
    rho = (1 + p * J) / 1.0
    q = r1[:, 1] * r2[:, 2] - rho * r1[:, 3] * r2[:, 0]
    q -= q.mean()
    print(f"  mixture kernel (p={p}, J={J:g}, F: CV {cv:.0%}): kurtosis {np.mean(q ** 4) / np.mean(q ** 2) ** 2:.3f}")


if __name__ == "__main__" and len(sys.argv) > 1:
    power()
    mixture_kurtosis()

"""P129 section 1.2: finite floor remainder identity, constant K_{n,p}, sharpness, controls (mpmath 50 digits)."""
import random
import mpmath as mp
from math import comb
from common import check, summary

mp.mp.dps = 50
rnd = random.Random(0)


def P(n, p, m, Z):
    u = 1 - Z / m
    return m ** -p * mp.fsum(comb(p + j - 1, j) * u ** j for j in range(n))


def B(n, p, w):
    return mp.fsum(comb(n + j - 1, j) * w ** j for j in range(p))


def K(n, p, m):
    return mp.fsum(comb(n + j - 1, j) * m ** -j for j in range(p))


# --- identity 1 - Z^p P = u^n B(Z/m), Z/m anywhere incl. > 2 (and Z < 1, identity is for all Z > 0)
worst, cnt, big = 0, 0, 0
for p in range(1, 5):
    for n in range(1, 9):
        for _ in range(40):
            m = mp.mpf(rnd.uniform(0.2, 5))
            Z = m * mp.mpf(rnd.uniform(0.05, 10))
            lhs, rhs = 1 - Z ** p * P(n, p, m, Z), (1 - Z / m) ** n * B(n, p, Z / m)
            worst = max(worst, abs(lhs - rhs) / max(abs(lhs), mp.mpf(10) ** -30))
            cnt += 1
            big += Z / m > 2
check("identity", worst < 1e-35, f"{cnt} cases ({big} with Z/m>2) p=1..4 n=1..8, max rel err {mp.nstr(worst, 3)}")

# --- bound |Z^-p - P| <= K |1-Z/m|^n on Z >= 1; sup ratio / K; Z/m in (2, 10) explicitly
for p in (1, 2, 3, 4):
    wr, wsup, viol, nb = 0, 0, 0, 0
    for n in range(1, 9):
        for _ in range(8):
            m = mp.mpf(rnd.uniform(0.2, 5))
            Zs = [mp.mpf(1)] + [mp.mpf(1) + mp.mpf(rnd.random()) ** 2 * 30 for _ in range(300)] + [m * mp.mpf(rnd.uniform(2, 10)) for _ in range(100)]
            Zs = [z for z in Zs if z >= 1]
            ratios = [abs(z ** -p - P(n, p, m, z)) / abs(1 - z / m) ** n for z in Zs if z != m]
            k = K(n, p, m)
            viol += sum(r > k * (1 + mp.mpf(10) ** -30) for r in ratios)
            wr = max(wr, max(ratios) / k)
            nb += sum(z / m > 2 for z in Zs)
    check(f"bound_p{p}", viol == 0 and abs(wr - 1) < 1e-25, f"violations {viol}, sup ratio/K = {mp.nstr(wr, 15)} (Z/m>2 samples {nb})")
# sharpness at Z = 1 exactly (m != 1)
worst = 0
for p in (1, 2, 3, 4):
    for n in range(1, 9):
        m = mp.mpf(rnd.uniform(0.2, 5))
        worst = max(worst, abs(abs(1 - P(n, p, m, 1)) / abs(1 - 1 / m) ** n - K(n, p, m)) / K(n, p, m)) if abs(m - 1) > 0.05 else worst
check("sharp_Z1", worst < 1e-30, f"ratio at Z=1 equals K, max rel dev {mp.nstr(worst, 3)}")

# --- closed forms
dev2 = max(abs(K(n, 2, m) - (1 + n / m)) for n in range(1, 9) for m in (mp.mpf("0.3"), mp.mpf(2), mp.mpf("4.7")))
dev4 = max(abs(K(n, 4, m) - (1 + n / m + mp.mpf(n * (n + 1)) / (2 * m ** 2) + mp.mpf(n * (n + 1) * (n + 2)) / (6 * m ** 3)))
           for n in range(1, 9) for m in (mp.mpf("0.3"), mp.mpf(2), mp.mpf("4.7")))
check("K2_K4_formula", dev2 < 1e-40 and dev4 < 1e-40, f"K_n2=1+n/m dev {mp.nstr(dev2, 3)}, K_n4 formula dev {mp.nstr(dev4, 3)}")

# --- controls
ctl = {}
for name, kf in (("K=1", lambda n, p, m: 1), ("K=K_{n,p-1}", lambda n, p, m: K(n, p - 1, m) if p > 1 else 1)):
    v = tot = 0
    for p in (2, 3, 4):
        for n in range(1, 7):
            m = mp.mpf(rnd.uniform(0.2, 5))
            for z in [mp.mpf(1)] + [1 + mp.mpf(rnd.random()) * 5 for _ in range(30)]:
                if z == m:
                    continue
                tot += 1
                v += abs(z ** -p - P(n, p, m, z)) > kf(n, p, m) * abs(1 - z / m) ** n * (1 + mp.mpf(10) ** -30)
    ctl[name] = (v, tot)
    check(f"control_{name}", v > 0, f"wrong constant violated in {v}/{tot} points")
# Z < 1 breaks the bound (Z^-p B(Z/m) unbounded as Z -> 0)
v = tot = 0
for p in (1, 2, 3, 4):
    for n in range(1, 7):
        m = mp.mpf(rnd.uniform(0.5, 3))
        for z in (mp.mpf("0.5"), mp.mpf("0.1"), mp.mpf("0.01")):
            tot += 1
            v += abs(z ** -p - P(n, p, m, z)) > K(n, p, m) * abs(1 - z / m) ** n * (1 + mp.mpf(10) ** -30)
check("control_Z<1", v > 0, f"bound violated for Z<1 in {v}/{tot} points")
# infinite-series remainder coefficient c*(x)=sum_{j>=n} C(j+p-1,j)x^{j-n} is for |x|<1: at Z/m>2 (x=1-Z/m<-1) it diverges
p, n, m, Z = 2, 3, mp.mpf(1), mp.mpf(3)
x = 1 - Z / m
partial = [mp.fsum(comb(j + p - 1, j) * x ** (j - n) for j in range(n, n + L)) for L in (20, 21, 40)]
check("control_series_diverges", abs(partial[2]) > 1e3 * abs(partial[0]) or abs(partial[1] - partial[0]) > 1e3,
      f"Z/m=3: tail series partial sums {[mp.nstr(q, 4) for q in partial]} (finite identity gives {mp.nstr((Z ** -p - P(n, p, m, Z)) / x ** n, 8)})")
summary()

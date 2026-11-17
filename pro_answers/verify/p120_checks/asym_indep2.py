# Independent float64 Laplace-reduction evaluator for huge n (evaluator returns a NEGATIVE bound / wrong value at n>=1e40),
# used to extend the REM trends: (86) q>lambda, (89)-(92) critical, (103)/(104) glassy.  Validated against evaluator at n<=1e12.
from asym_common import *
from math import sqrt, pi, log, lgamma, exp
from scipy.special import beta as Beta, lambertw

def moment_indep(n, C, sig, parts, e, hz=0.004, hu=0.02):
    n = int(n)
    D = float(C); m = sum(parts) + e; s = len(parts)
    zm = sqrt(2 * log(n)) + 12; z = np.arange(-zm, zm + hz, hz); w = np.exp(-z * z / 2) / sqrt(2 * pi) * hz
    lo = -log(n) - 12 * sig - 10; hi = 5 * sig + 10
    u = np.arange(lo, hi, hu); tot = 0.0
    for chunk in np.array_split(u, max(1, len(u) // 200)):
        x = chunk[:, None] + sig * z[None, :]
        ex = np.exp(np.minimum(x, 700))
        H = np.minimum((w[None, :] * -np.expm1(-ex)).sum(1), 1 - 1e-16)
        val = np.exp(e * chunk - np.exp(np.minimum(chunk, 700)) * D + float(n - s) * np.log1p(-H))
        for a in parts:
            val = val * (w[None, :] * np.exp(np.minimum(a * x - ex, 700))).sum(1)
        tot += val.sum() * hu
    return tot / np.exp(lgamma(m))

def bn_of(n): return sqrt(float(lambertw(n * n / (2 * pi)).real))
def main():
    print("validation vs evaluator (n<=1e12):")
    for (n, sig, C, parts, e) in [(10**6, 3.5, 0, (2,), 0), (10**12, 4.0, 0, (4,), 0), (10**9, 4.5, 1, (), 1), (10**6, 5.0, 0, (2, 2), 0)]:
        r = row_moments(n, C, float(sig), 4, None)[(parts, e)]
        q = moment_indep(n, C, sig, parts, e)
        print(f"  n={n:.0e} s={sig} C={C} {parts} e={e}: indep={q:.8e} evaluator={r.value:.8e} rel diff={abs(q/r.value-1):.1e} (evaluator cert {r.bound/r.value:.0e})")
    print("== (86) q=2 > lambda, beta^2=0.45 and 0.6: Q_n / [B(2-lam,lam)/(sigma sqrt(2pi)) n^{-(1-b2)^2/(4 b2)}]")
    for b2 in [0.45, 0.6, 0.8]:
        lam = (1 + b2) / (2 * b2); row = []
        for n in [10**6, 10**12, 10**20, 10**40, 10**80, 10**160]:
            L = log(n); sig = sqrt(b2 * 2 * L)
            q = float(n) * moment_indep(n, 0, sig, (2,), 0)
            pred = Beta(2 - lam, lam) / (sig * sqrt(2 * pi)) * exp(-(1 - b2) ** 2 / (4 * b2) * L)
            row.append(f"1e{round(log(n,10))}:{q/pred:.4f}")
        print(f" beta^2={b2}: " + " ".join(row))
    print("== (92) critical: Q_n sqrt(pi ln n)")
    row = []
    for n in [10**6, 10**12, 10**20, 10**40, 10**80, 10**160]:
        L = log(n); sig = sqrt(2 * L)
        q = float(n) * moment_indep(n, 0, sig, (2,), 0)
        row.append(f"1e{round(log(n,10))}:{q*sqrt(pi*L):.4f}")
    print("  " + " ".join(row))
    print("== (89) critical ratios M/RHS at huge n")
    def rhs89(n, sig, l, e):
        s = len(l); m = sum(l) + e; h = sum(1 for x in l if x > 1)
        c = 2.0 ** (e + h) * exp(lgamma(e + s))
        for x in l:
            if x > 1: c *= exp(lgamma(x - 1))
        return c / (exp(lgamma(m)) * (2 * pi) ** (h / 2)) * exp((-s - 2 * e) * log(n)) * sig ** (-h)
    for (l, e, C) in [((4,), 0, 0), ((2, 2), 0, 0), ((2, 1), 0, 0), ((1, 1), 0, 0), ((1,), 1, 1), ((), 1, 1)]:
        row = []
        for n in [10**6, 10**12, 10**20, 10**40, 10**80]:
            L = log(n); sig = sqrt(2 * L)
            if e and n > 10**70: continue
            q = moment_indep(n, C, sig, l, e) * 1.0
            # for s>=2 etc use falling factorial-free: M itself vs RHS (RHS already per M)
            row.append(f"1e{round(log(n,10))}:{q/rhs89(n,sig,l,e):.4f}")
        print(f"  l={l} e={e}: " + " ".join(row))
    print("== (103) glassy Q_n at huge n: Q vs 1-b_n/sigma vs 1-1/beta")
    for beta in [1.2, 2.0]:
        for n in [10**6, 10**20, 10**40, 10**80, 10**160]:
            L = log(n); sig = beta * sqrt(2 * L); b = bn_of(n)
            q = float(n) * moment_indep(n, 0, sig, (2,), 0)
            print(f"  beta={beta} n=1e{round(log(n,10))}: Q={q:.5f}  1-b_n/s={1-b/sig:.5f}  1-1/beta={1-1/beta:.5f}  diff to (1-bn/s)={q-(1-b/sig):+.2e}")

if __name__ == "__main__":
    main()

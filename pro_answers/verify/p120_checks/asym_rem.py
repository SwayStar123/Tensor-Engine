# Item 5: REM regimes (86)-(92), (93), (94)-(108), finite-size bounds (100)-(102).
from asym_common import *
import mpmath as mp
from math import sqrt, pi, log, exp, lgamma, gamma, comb, factorial
from scipy.special import lambertw, beta as Beta, gammaln
import sys, time
mp.mp.dps = 30
NS = [10**2, 10**3, 10**4, 10**5, 10**6]

def Qq(n, sig, q):
    r = row_moments(n, 0, float(sig), 4, None)[((q,), 0)]
    return n * r.value, n * r.bound

print("== (86) below freezing: Q_{n,q} / prediction -> 1 (sigma = beta sqrt(2 ln n))")
for q in [2, 3, 4]:
    for b2 in [0.04, 0.1, 0.16, 0.3, 0.45, 0.6, 0.8]:
        beta = sqrt(b2); lam = (1 + b2) / (2 * b2)
        regime = 'q<lam' if q < lam else ('q=lam' if abs(q - lam) < 1e-12 else 'q>lam')
        row = []
        for n in NS:
            sig = beta * sqrt(2 * log(n))
            try:
                v, bd = Qq(n, sig, q)
            except Exception as ex:
                row.append("refused"); continue
            cert = bd / v < 1e-9
            if q < lam: pred = n ** (1 - q + b2 * (q * q - q))
            else: pred = Beta(q - lam, lam) / (sig * sqrt(2 * pi)) * n ** (-(1 - b2) ** 2 / (4 * b2))
            row.append(f"{v/pred:.4f}" + ("" if cert else "*"))
        print(f" q={q} beta^2={b2} (lambda={lam:.3f}, {regime}): ratio at n=1e2..1e6: " + " ".join(row))
print(" (*: bound/val>=1e-9, not certified.) control for q>lam: using bulk formula instead:")
for q, b2 in [(2, 0.6), (2, 0.8), (4, 0.3)]:
    row = []
    for n in NS:
        sig = sqrt(b2) * sqrt(2 * log(n)); v, bd = Qq(n, sig, q)
        row.append(f"{v/n**(1-q+b2*(q*q-q)):.3e}")
    print(f"   q={q} beta^2={b2}: ratio to BULK formula: " + " ".join(row))
print(" q=lambda exact cases (factor 1/2): beta^2=1/(2q-1)")
for q in [2, 3, 4]:
    b2 = 1 / (2 * q - 1); row = []
    for n in NS:
        sig = sqrt(b2) * sqrt(2 * log(n)); v, bd = Qq(n, sig, q)
        row.append(f"{v/(0.5*n**(1-q+b2*(q*q-q))):.4f}|{v/(n**(1-q+b2*(q*q-q))):.4f}")
    print(f"   q={q} beta^2={b2:.4f}: ratio to (1/2)bulk | to bulk(control): " + " ".join(row))

print("== (88) E c^e * n^{e(1+beta^2)} -> 1   (C=1; only n,e points with bound/val<1e-9 shown; * otherwise)")
for e in [1, 2, 4]:
    for b2 in [0.04, 0.16, 0.3, 0.5, 0.8]:
        row = []
        for n in NS:
            sig = sqrt(b2) * sqrt(2 * log(n))
            r = row_moments(n, 1, float(sig), 4, None)[((), e)]
            ok = r.bound <= 1e-9 * r.value
            row.append(f"{r.value*n**(e*(1+b2)):.4f}" + ("" if ok else "*"))
        print(f" e={e} beta^2={b2}: " + " ".join(row))

print("== (89)-(92) critical sigma = sqrt(2 ln n): M / [(89) RHS]")
def rhs89(n, sig, l, e):
    s = len(l); m = sum(l) + e; h = sum(1 for x in l if x > 1)
    c = 2.0 ** (e + h) * gamma(e + s)
    for x in l:
        if x > 1: c *= gamma(x - 1)
    return c / (gamma(m) * (2 * pi) ** (h / 2)) * n ** (-s - 2 * e) * sig ** (-h)
tests = [((2,), 0), ((3,), 0), ((4,), 0), ((1,), 0), ((1, 1), 0), ((2, 1), 0), ((2, 2), 0), ((1,), 1), ((1,), 2), ((2,), 1), ((2,), 2), ((1, 1), 1), ((2, 1), 1), ((), 1), ((), 2), ((), 4)]
NSC = [10**2, 10**3, 10**4, 10**5, 10**6, 10**8, 10**10]
for (l, e) in tests:
    row = []
    for n in NSC:
        sig = sqrt(2 * log(n)); C = 1 if e else 0
        try:
            r = row_moments(n, C, float(sig), 4, None)[(l, e)]
        except Exception as ex:
            row.append("refused"); continue
        ok = r.bound <= 1e-9 * r.value
        row.append(f"{r.value/rhs89(n,sig,l,e):.4f}" + ("" if ok else "*"))
    print(f" l={l} e={e}: n=1e2,1e3,1e4,1e5,1e6,1e8,1e10: " + " ".join(row))
print(" (92) Q_n sqrt(pi ln n) -> 1:")
for n in NSC:
    v = sum_p2(n, sqrt(2 * log(n))).value
    print(f"   n={n:.0e}: Q_n={v:.6f} 1/sqrt(pi ln n)={1/sqrt(pi*log(n)):.6f} ratio={v*sqrt(pi*log(n)):.4f}")
print(" control: (91) with factor 1 instead of 2 -> ratio would be ~2x; (92) with sqrt(pi) -> sqrt(2 pi) etc. shown by ratio above")
print("== (93) log Q_n(sigma_n)/sqrt(ln n) -> -1, beta_n = 1-(ln n)^(-1/4); also the (86) q>lambda prediction for the same point")
for n in [10**2, 10**4, 10**6, 10**8, 10**12, 10**15, 10**16, 10**20, 10**40, 10**80]:
    L = log(n); bn = 1 - L ** -0.25; sig = bn * sqrt(2 * L); lam = (1 + bn**2) / (2 * bn**2)
    pred = log(Beta(2 - lam, lam) / (sig * sqrt(2 * pi))) - (1 - bn**2) ** 2 / (4 * bn**2) * L if lam < 2 else float('nan')
    try:
        v = sum_p2(n, sig).value; txt = f"Q={v:.4e} logQ/sqrt(ln n)={log(v)/sqrt(L):.4f}"
    except Exception:
        txt = "evaluator refuses (abs. tolerance 1e-30)"
    print(f"   n=1e{round(log(n,10))}: {txt}; (86)-formula logQ/sqrt(ln n)={pred/sqrt(L):.4f}; leading -(1+L^-1/4)={-(1+L**-0.25):.4f}")

print("== glassy: b_n from n phi(b)/b = 1")
def bn_of(n): return sqrt(float(lambertw(n * n / (2 * pi)).real))
for n in [10, 10**3, 10**6]:
    b = bn_of(n); print(f"   n={n}: b_n={b:.8f}  n phi(b)/b={n*exp(-b*b/2)/sqrt(2*pi)/b:.12f}  sqrt(2 ln n)={sqrt(2*log(n)):.6f}  identity sqrt(2ln n)-b_n = {sqrt(2*log(n))-b:.6f} vs 2ln(b sqrt(2pi))/(sqrt(2 ln n)+b)={2*log(b*sqrt(2*pi))/(sqrt(2*log(n))+b):.6f}")
def Pal(al, l, e):
    s = len(l); m = sum(l) + e
    lg = (s - 1) * log(al) + lgamma(s + e / al) + sum(lgamma(x - al) for x in l) - lgamma(m) - (s + e / al) * lgamma(1 - al)
    return exp(lg)
print("== (96)/(101) limit: (n)_s d_n^e M / P_{alpha,l,e} with alpha = b_n/sigma (exact finite-n alpha); also (103),(106)-(108)")
tests2 = [((2,), 0), ((3,), 0), ((4,), 0), ((2, 2), 0), ((2, 1), 0), ((1, 1), 0), ((1,), 1), ((2,), 1), ((1,), 2), ((1, 1), 1), ((), 1), ((), 2), ((), 4)]
for alpha_target in [0.8, 0.5, 0.3]:
    print(f" alpha_target={alpha_target}  (sigma = b_n/alpha)")
    for (l, e) in tests2:
        s = len(l); row = []
        for n in [10**2, 10**3, 10**4, 10**5, 10**6]:
            b = bn_of(n); sig = b / alpha_target; al = b / sig; d = exp(sig * b)
            C = 1 if e else 0
            r = row_moments(n, C, float(sig), 4, None)[(l, e)]
            ok = r.bound <= 1e-9 * r.value if r.value > 0 else False
            ff = 1.0
            for i in range(s): ff *= (n - i)
            row.append(f"{ff*d**e*r.value/Pal(al,l,e):.5f}" + ("" if ok else "*"))
        print(f"   l={l} e={e}: n=1e2..1e6: " + " ".join(row))
print("== (103)/(105): Q_n vs 1-1/beta (beta=sigma/sqrt(2 ln n)), vs 1-b_n/sigma")
for beta in [1.2, 1.5, 2.0, 3.0]:
    row = []
    for n in [10**2, 10**4, 10**6, 10**10, 10**20, 10**40]:
        sig = beta * sqrt(2 * log(n)); b = bn_of(n)
        try:
            Q = sum_p2(n, sig).value
        except Exception:
            Q = float('nan')
        row.append(f"n={n:.0e}: Q={Q:.5f} (1-1/beta)={1-1/beta:.5f} (1-bn/s)={1-b/sig:.5f}")
    print(f" beta={beta}: n=1e2,1e4,1e6,1e10,1e20,1e40:\n    " + "\n    ".join(row))
print("== (106),(107): n E q1^4 -> (1-a)(2-a)(3-a)/6 ; n(n-1)E q1^2q2^2 -> a(1-a)^2/6 (a=b_n/sigma); controls: wrong (1-a)(2-a)(3-a)/3; a(1-a)/6")
for alpha_target in [0.7, 0.4]:
    for n in [10**3, 10**6, 10**10]:
        b = bn_of(n); sig = b / alpha_target; a = alpha_target
        r = row_moments(n, 0, float(sig), 4, None)
        v1 = n * r[((4,), 0)].value; v2 = n * (n - 1) * r[((2, 2), 0)].value
        print(f"   alpha={a} n={n:.0e}: n Eq^4={v1:.6f} vs {(1-a)*(2-a)*(3-a)/6:.6f} (control /3: {(1-a)*(2-a)*(3-a)/3:.6f}); n(n-1)Eq1^2q2^2={v2:.6f} vs {a*(1-a)**2/6:.6f} (control a(1-a)/6: {a*(1-a)/6:.6f}) certs {r[((4,),0)].bound/r[((4,),0)].value:.0e},{r[((2,2),0)].bound/r[((2,2),0)].value:.0e}")
print("== (108): d_n^e E c^e -> Gamma(e/a)/(a Gamma(e) Gamma(1-a)^{e/a}) vs fixed-n-limit control 2^-n")
for alpha_target in [0.7, 0.4]:
    for e in [1, 2, 4]:
        row = []
        for n in [10**2, 10**4, 10**6, 10**10]:
            b = bn_of(n); sig = b / alpha_target; d = exp(sig * b)
            r = row_moments(n, 1, float(sig), 4, None)[((), e)]
            ok = r.bound <= 1e-9 * r.value
            pred = float(mp.gamma(e / alpha_target) / (alpha_target * mp.gamma(e) * mp.gamma(1 - alpha_target) ** (e / alpha_target)))
            row.append(f"{d**e*r.value:.5f}" + ("" if ok else "*") + f"/{pred:.5f}")
        print(f"   alpha={alpha_target} e={e} (value/limit) n=1e2,1e4,1e6,1e10: " + " ".join(row))

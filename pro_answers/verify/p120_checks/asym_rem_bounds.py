# Item 5 (cont.): finite-size glassy bound (97)-(102) at specific points: informative or vacuous?
from asym_common import *
import mpmath as mp
from math import sqrt, pi, log, exp, lgamma
from scipy.special import lambertw
from scipy import integrate
mp.mp.dps = 40
def bn_of(n): return sqrt(float(lambertw(n * n / (2 * pi)).real))
def Pal(al, l, e):
    s = len(l); m = sum(l) + e
    return exp((s - 1) * log(al) + lgamma(s + e / al) + sum(lgamma(x - al) for x in l) - lgamma(m) - (s + e / al) * lgamma(1 - al))
def Phibar(x): return float(mp.erfc(mp.mpf(x) / mp.sqrt(2)) / 2)

print("(95) density check: mu_n([xi,inf)) = n Phibar((ln xi + sigma b)/sigma) vs int alpha x^{-1-alpha} exp(-ln^2 x/(2 sigma^2))")
for n, al in [(10**3, 0.5), (10**6, 0.8)]:
    b = bn_of(n); sig = b / al; xi = 0.3
    lhs = n * Phibar((log(xi) + sig * b) / sig)
    rhs = integrate.quad(lambda t: al * exp(-al * t - t * t / (2 * sig * sig)), log(xi), 60, epsabs=0, epsrel=1e-12)[0]   # x=e^t
    print(f"  n={n} alpha={al}: {lhs:.12e} vs {rhs:.12e}")

def Delta(n, sig, l, e, C=0, B=0, xi=None, r=None, detail=False):
    b = bn_of(n); al = b / sig; d = exp(sig * b); D = C + B; L = sum(l); m = L + e
    if xi is None: xi = (1 + sig) ** (-1 / al)
    if r is None: r = max(1 / d, log(exp(1) + sig) ** (-4 / al))
    v = xi ** (-2 * al) / n + xi ** (-al) / (2 * sig ** 2) * ((log(xi) + 1 / al) ** 2 + 1 / al ** 2)
    if e == 0:
        Tn = exp(2 - 2 * r ** (-al / 2)); Ti = exp(-r ** (-al))
    else:
        a = al / 2
        gi = lambda s, x: float(mp.gammainc(s, x, mp.inf))
        Tn = (exp(2) * (r ** -e * exp(-2 * r ** -a) + e / a * 2 ** (-e / a) * gi(e / a, 2 * r ** -a))
              + e * sig * 2.0 ** -n * d ** e * exp(e * e * sig * sig / (2 * n)) * sqrt(2 * pi / n))
        Ti = r ** -e * exp(-r ** (-al)) + e / al * gi(e / al, r ** (-al))
    t1 = r ** -e * min(1, v)
    t2 = 2 * (L + m) * al / (1 - al) * xi ** (1 - al) * r ** (-e - 1)
    t3 = m * D / d * r ** (-e - 1)
    tot = t1 + t2 + t3 + Tn + Ti
    return (tot, dict(al=al, xi=xi, r=r, v=v, t1=t1, t2=t2, t3=t3, Tn=Tn, Ti=Ti)) if detail else tot

print("== (101): |(n)_s d_n^e M - P| <= Delta  with choice (102) (ln(e+sigma) read with Euler's e)")
pts = [(10**3, 0.5, (2,), 0, 0, 0), (10**6, 0.5, (2,), 0, 0, 0), (10**6, 0.8, (2,), 0, 0, 0), (10**6, 0.3, (2,), 0, 0, 0), (10**6, 0.5, (4,), 0, 0, 0),
       (10**6, 0.5, (2, 2), 0, 0, 0), (10**6, 0.5, (1,), 1, 1, 0), (10**6, 0.5, (), 1, 1, 0), (10**4, 0.5, (), 2, 1, 0), (10**6, 0.5, (2,), 0, 0, 1.0)]
for (n, al_t, l, e, C, B) in pts:
    b = bn_of(n); sig = b / al_t; d = exp(sig * b); s = len(l)
    try:
        r_ = momc(n, C, B, sig, l, e)
    except Exception as ex:
        print(f" n={n} alpha={al_t} l={l} e={e}: evaluator refused"); continue
    ff = 1.0
    for i in range(s): ff *= (n - i)
    val = ff * d ** e * r_.value; P = Pal(al_t, l, e)
    # note: with sink B the row has D=C+B; P does not depend on D
    err = abs(val - P); tot, det = Delta(n, sig, l, e, C, B, detail=True)
    cert = r_.bound / r_.value if r_.value else float('nan')
    print(f" n={n:.0e} alpha={al_t} sigma={sig:.3f} l={l} e={e} C={C} B={B}: value={val:.6f} P={P:.6f} |err|={err:.3e} Delta={tot:.3e} holds={err<=tot} (cert {cert:.0e})")
    print(f"      terms: r^-e min(1,v)={det['t1']:.2e} [v_xi={det['v']:.2e}], clip-large {det['t2']:.2e}, sink {det['t3']:.2e}, T_n={det['Tn']:.2e}, T_inf={det['Ti']:.2e}; r={det['r']:.3e}, xi={det['xi']:.3e}")
print("== other xi, r choices at n=1e6 alpha=0.5 l=(2,): scan to see best achievable Delta")
n = 10**6; b = bn_of(n); sig = b / 0.5
best = None
for lx in [-3, -6, -10, -20, -40, -80]:
    for lr in [-0.3, -0.5, -1, -2, -3, -4, -6]:
        xi = exp(lx); r = exp(lr)
        if r < 1 / exp(sig * b): continue
        Dl = Delta(n, sig, (2,), 0, xi=xi, r=r)
        if best is None or Dl < best[0]: best = (Dl, xi, r)
print(f"   best Delta over scan: {best[0]:.3e} at xi={best[1]:.2e}, r={best[2]:.2e}")
print("== large-sigma behaviour of the 'clip-large' term t2 = 2(L+m) a/(1-a) xi^(1-a) r^(-e-1) under (102), l=(2,), e=0 (L=m=2)")
from math import e as E
for al in [0.8, 0.5, 0.3]:
    for sg in [10, 1e2, 1e3, 1e4, 1e6, 1e9, 1e12, 1e15, 1e20]:
        xi = (1 + sg) ** (-1 / al); r = log(E + sg) ** (-4 / al)
        r = r  # r = max(1/d, ...), 1/d negligible
        rr = max(1e-300, r) if False else log(E + sg) ** (-4 / al)
        t2 = 2 * 4 * al / (1 - al) * xi ** (1 - al) / rr
        print(f"   alpha={al} sigma={sg:.0e}: t2={t2:.3e}  (n needed ~ exp(sigma^2 alpha^2/2) = e^{sg**2*al**2/2:.1e})")

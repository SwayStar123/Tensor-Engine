# Item 4: fixed n, large sigma (73)-(75).
from asym_common import *
from math import sqrt, pi

def Minf(n, D, l, e):
    s = len(l)
    if D == 0:
        return 1 / n if s == 1 else 0.0
    if s == 0 and e >= 1: return 2.0 ** -n * D ** -e
    if s == 1 and e == 0: return (1 - 2.0 ** -n) / n
    return 0.0
def bnd(n, D, l, e, sig, wrong=False):
    m = sum(l) + e
    if D == 0: return m * n * (n - 1) / (2 * sqrt(pi) * sig)
    KD = n * (n - 1) / (2 * sqrt(pi)) + n * (D + 1 / D) / sqrt(2 * pi)
    return m * D ** -e * KD / sig

cases = [(2, 1, 0, (), 1), (2, 1, 0, (), 3), (3, 2, 0.5, (), 2), (5, 1, 0, (), 4), (1, 1, 0, (), 2),
         (3, 0, 1.0, (1,), 0), (4, 1, 0, (1,), 0), (4, 0, 2.0, (2,), 0), (3, 1, 0, (1,), 2), (2, 0, 0, (2,), 0), (4, 0, 0, (1,), 0),
         (4, 0, 0, (2,), 0), (3, 1, 0, (1, 1), 0), (4, 2, 0.5, (1, 1), 1), (3, 0, 0, (1, 1), 0), (5, 0, 0, (2, 1, 1), 0)]
# note: row_moments with C=0 and sink=None is D=0; (n,0,B,..) uses sink
print("columns: n C B l e | sigma: M, Minf, |M-Minf|, bound(73/75), |M-Minf|/bound, cert(bound/val)")
allok = True
for (n, C, B, l, e) in cases:
    D = C + B
    if e and C == 0 and B: continue
    for sig in ([3.0, 10.0, 30.0, 100.0] if len(l) <= 1 else [3.0, 10.0, 30.0]):
        try:
            r = momc(n, C, B, sig, l, e)
        except Exception as ex:
            print(f" n={n} C={C} B={B} l={l} e={e} s={sig}: evaluator refused: {str(ex)[:100]}"); continue
        M0 = Minf(n, D, l, e)
        err = abs(r.value - M0); b = bnd(n, D, l, e, sig)
        cert = r.bound / r.value if r.value > 0 else float('nan')
        ok = err <= b
        if sig >= 10: allok &= ok
        flag = "" if (cert < 1e-9 or r.value == 0) else " [NOT certified to 1e-9]"
        print(f" n={n} C={C} B={B} l={l} e={e} s={sig:>5}: M={r.value:.6e} Minf={M0:.6e} err={err:.2e} bound={b:.2e} ratio={err/b:.2e} holds={ok} cert={cert:.0e}{flag}")
print("bound (73)/(75) holds at sigma=10,30,100 for all cases:", allok)

print("== control: s=0,e>=1 limit 2^-n D^-e vs control 2^-n (no D^-e factor), sigma=100")
for (n, C, B, e) in [(2, 1, 0, 1), (2, 1, 0, 3), (3, 2, 0.5, 2), (5, 1, 0, 4), (3, 3, 1.0, 2)]:
    D = C + B
    v = momc(n, C, B, 100.0, (), e).value
    print(f" n={n} D={D} e={e}: M={v:.6e}  2^-n D^-e={2.0**-n*D**-e:.6e} (relerr {abs(v/(2.0**-n*D**-e)-1):.1e})  control 2^-n={2.0**-n:.6e} (relerr {abs(v/2.0**-n-1):.2e})")
print("== control: s=1,e=0 limit (1-2^-n)/n vs 1/n, sigma=100")
for n in [2, 3, 5]:
    v = momc(n, 1, 0, 100.0, (1,), 0).value
    print(f" n={n}: M={v:.8f} (1-2^-n)/n={(1-2.0**-n)/n:.8f} control 1/n={1/n:.8f}")
print("== convergence rate: sigma*|M-Minf| (should stay bounded by m D^-e K_D) for (n=3,C=1,l=(1,),e=0), (n=2,C=1,(),e=2)")
for (n, C, B, l, e) in [(3, 1, 0, (1,), 0), (2, 1, 0, (), 2), (3, 0, 0, (2,), 0)]:
    print(" ", (n, C, B, l, e), [f"s={s}: {s*abs(momc(n,C,B,s,l,e).value-Minf(n,C+B,l,e)):.4f}" for s in [3, 10, 30, 100]])

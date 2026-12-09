"""Referee check of F_rates Prop 1.3: extend the author's verbatim port of rTest (RatesGeneral/Defs.lean) to large K
and vary (sigma, Theta, lam) to see whether log10 A_K >= 13 K^2 holds, and the asymptotic coefficient."""
import sys
sys.path.insert(0, '../f')
import repo_rate_growth as g
from mpmath import mpf, log10

def run(K, cm, sig=1, Th=1, lam=0.5, Lphi=1):
    # same as g.run but sigma, Lphi exposed
    import repo_rate_growth as G
    saved = G.run.__code__
    return None

# re-implement run with parameters by monkeypatching constants inside a copy
import types, inspect
src = inspect.getsource(g.run)
src = src.replace("def run(K, cm_of, Th=mpf(1), lam=mpf(1) / 2):", "def run2(K, cm_of, Th=mpf(1), lam=mpf(1) / 2, sig=1, Lphi=mpf(1)):")
src = src.replace("sig, cphi, cpsi = 1, (mpf(1), 0, 1), (mpf(1), 0, 1)", "cphi, cpsi = (Lphi, 0, 1), (mpf(1), 0, 1)")
ns = dict(vars(g))
exec(src, ns)
run2 = ns['run2']
for (sig, Th, lam, Lphi, cm) in [(1, 1, 0.5, 1, 2), (1, 2, 0.5, 1, 2), (mpf('0.01'), 1, 0.5, 1, 2), (1, 1, 1, 1, 1), (1, 0, 1, 1, 2)]:
    out = []
    prev = None
    for K in [5, 10, 20, 30, 40]:
        _, A = run2(K, lambda K: cm, Th=mpf(Th), lam=mpf(lam), sig=sig, Lphi=mpf(Lphi))
        la = float(log10(A))
        out.append(f"K={K}: {la/K**2:.3f}")
    print(f"sig={sig} Th={Th} lam={lam} cm={cm}: log10A_K/K^2 ->", ", ".join(out))

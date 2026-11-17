"""Check 1: eq (86), N=k=2 identity normalised scores has E y^2 = infinity; generalisation to other (N,k)."""
import numpy as np
from routing_common import *

rng = np.random.default_rng(1)
sig = 1.0
M = 10_000_000
z = sig * rng.standard_normal((M, 2))
D, V = z.sum(1), z[:, 0] - z[:, 1]
S = (z ** 2).sum(1) / D ** 2
print("corr(D,V) =", np.corrcoef(D, V)[0, 1], " (independent Gaussians, var 2 sig^2 each:", D.var(), V.var(), ")")
check("sum w^2 = 1/2 + V^2/(2D^2) identity", np.allclose(S, 0.5 + V ** 2 / (2 * D ** 2), rtol=1e-9))
# exact law: V/D ~ Cauchy => P(S>x) = 1 - (2/pi) arctan(sqrt(2x-1))
for x in [2, 10, 100, 1000, 10000]:
    ex = 1 - 2 / np.pi * np.arctan(np.sqrt(2 * x - 1))
    p = (S > x).mean()
    se = np.sqrt(p * (1 - p) / M)
    report(f"P(sum w^2 > {x}) exact Cauchy law", ex, p, se, controls=[("tail index 1: 1/x-type", 1 / (np.pi * np.sqrt(0.5) ) * 0 + ex * np.sqrt(x))] if x >= 100 else None)
# Hill estimator
for m in [2000, 10000, 50000]:
    xs = np.sort(S)[::-1]
    hill = 1 / np.mean(np.log(xs[:m] / xs[m]))
    check(f"Hill tail index (m={m}) ~ 1/2", abs(hill - 0.5) < 4 * 0.5 / np.sqrt(m) + 0.01, f"alpha_hat={hill:.4f} (se~{0.5/np.sqrt(m):.4f})")
# truncated-mean growth: E[S 1{S<T}] ~ T^{1/2} (log-growth for E sqrt S, E S^2 even faster)
print("truncated moments over decades of T (heavy tail => growth, not convergence):")
for T in [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]:
    print(f"   T={T:8.0e}  E[S;S<T]={np.mean(np.where(S < T, S, 0)):9.3f}  E[sqrt(S);S<T]={np.mean(np.where(S < T, np.sqrt(S), 0)):7.4f}  E[S^2;S<T]={np.mean(np.where(S < T, S ** 2, 0)):12.1f}")
g1 = np.mean(np.where(S < 1e6, S, 0)) / np.mean(np.where(S < 1e4, S, 0))
check("E[S;S<T] grows ~ sqrt(T) (ratio over 2 decades ~10, exact (2/pi)*...)", 6 < g1 < 14, f"ratio={g1:.2f}")
# exact argument: E[V^2/D^2]=E V^2 * E D^-2 = inf since density of D at 0 is 1/(2 sqrt(pi) sig)>0
f0 = 1 / np.sqrt(2 * np.pi * 2 * sig ** 2)
print(f"density of D at 0 = {f0:.5f} > 0  => int D^-2 f_D = inf (and int |D|^-1 f_D = inf, log), so E y^2=E|y|=E y^4=inf. [exact]")
# generalisation: other (N,k), identity normalised
print("\nGeneralisation, signed identity normalised, S=sum_S z^2/(sum_S z)^2 (=Q):")
for (N, k) in [(4, 1), (4, 2), (8, 2), (16, 4), (12, 3), (6, 6), (3, 3), (5, 3)]:
    Mg = 12_000_000
    Ss = []
    Ds = []
    for m in chunks(Mg, N, rng):
        zz = sig * rng.standard_normal((m, N))
        mk = topk_mask(zz, k)
        D_ = (zz * mk).sum(1)
        Ss.append(((zz * mk) ** 2).sum(1) / D_ ** 2)
        Ds.append(D_)
    Ss, Ds = np.concatenate(Ss), np.concatenate(Ds)
    x0 = 1e3
    ab = Ss[Ss > x0]
    nab = len(ab)
    hill = 1 / np.mean(np.log(ab / x0))
    dens = [(np.abs(Ds) < e).mean() / (2 * e) for e in (0.4, 0.2, 0.1)]
    trunc = [np.mean(np.where(Ss < T, Ss, 0)) for T in (1e2, 1e4)]
    if k == 1:
        check(f"(N,k)=({N},{k}): Q==1 identically so E y^2=c^2 finite", np.allclose(Ss, 1), f"max Q={Ss.max():.6f}")
    else:
        check(f"(N,k)=({N},{k}): Q tail index 1/2 above 1e3 => E y^2=E|y|=E y^4=inf", abs(hill - 0.5) < 4 * 0.5 / np.sqrt(nab),
              f"Hill={hill:.3f} (n_above={nab}, se={0.5/np.sqrt(nab):.3f}); density of D=sum_S z at 0 (eps=.4,.2,.1)={dens[0]:.4f},{dens[1]:.4f},{dens[2]:.4f}; E[Q;Q<1e2]={trunc[0]:.2f}, E[Q;Q<1e4]={trunc[1]:.2f}")
print("Reason: for k>=2 the selected sum D has positive density at 0 (e.g. z=(1,-1,<=-1,...)); numerator sum_S z^2 stays bounded away from 0 there, so Q~1/D^2 and E 1/D^2=inf; k=1 gives w=1.")
finish()

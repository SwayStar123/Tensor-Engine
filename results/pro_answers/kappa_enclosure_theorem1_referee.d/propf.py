from pathlib import Path
# Prop F on pattern (15,0): exact target integration (Prop T: m<=3 enumerated, m>=4 uniform subsets), corrected vs
# written form, per independent recursion; Adam-eps widening bound; kappa_a.
import sys, glob, itertools, math, numpy as np, mpmath as mp, torch
mp.mp.dps = 30
K, R = 50304, 32
H = mp.fsum(mp.mpf(1)/c for c in range(1, K+1))
pis = [mp.mpf(1)/(c*H) for c in range(1, K+1)]
om = [float(mp.fsum((p-mp.mpf(1)/K)*p**m*(1-p)**(32-m) for p in pis)) for m in range(33)]
oma = [float(mp.fsum(abs(p-mp.mpf(1)/K)*p**m*(1-p)**(32-m) for p in pis)) for m in range(33)]
rng = np.random.default_rng(11)
subsets = {}
for m in range(1, 33):
    if math.comb(32, m) <= 5000:
        subsets[m] = (np.array([[1.0 if i in c else 0.0 for i in range(R)] for c in itertools.combinations(range(R), m)]), True)
    else:
        S = np.zeros((20000, R))
        for j in range(20000):
            S[j, rng.choice(R, m, replace=False)] = 1
        subsets[m] = (S, False)

def rho(Kt, L):                       # L: (n, 32) rows l; returns (n, 32 held a)
    return (L @ Kt[R:, :R].T) / np.sqrt(np.einsum("ni,ij,nj->n", L, Kt[:R, :R], L))[:, None]

def a_out(Kt, written=False):
    one = np.ones((1, R))
    r1 = rho(Kt, one)[0]
    tot, var = 0.0, 0.0
    for m, (S, exact) in subsets.items():
        L = S if written else one/K - S
        f = math.sqrt(2/math.pi)*(r1[None, :] - rho(Kt, L)).mean(1)
        w = om[m]*math.comb(32, m)
        tot += w*f.mean()
        if not exact:
            var += (w*f.std()/math.sqrt(len(f)))**2
    return tot, math.sqrt(var)

def eps_bound(Kt, eps):
    one = np.ones((1, R))
    r1 = np.abs(rho(Kt, one)[0])
    rR = math.sqrt(math.pi/2)*eps*32*K/math.sqrt(Kt[:R, :R].sum())
    rc = math.sqrt(math.pi/2)*32*eps/math.sqrt(1-64/K)
    tot = 0.0
    for m, (S, exact) in subsets.items():
        h = math.sqrt(2/math.pi)*(rR*r1[None, :] + rc*np.abs(rho(Kt, one/K - S))).mean(1)
        tot += oma[m]*math.comb(32, m)*h.mean()
    return tot, rR

files = sorted(glob.glob(str(Path(__file__).parent / "Kt_*.pt")))
Ks = [torch.load(f).numpy() for f in files]
vals, wvals = [], []
for f, Kt in zip(files, Ks):
    a, se = a_out(Kt)
    w, _ = a_out(Kt, written=True)
    vals.append(a)
    wvals.append(w)
    print("%s: corrected %.5e (subset-sampling se %.1e), written %.5e, 1^T K_SS 1 = %.3f" % (f[-8:], a, se, w, Kt[:R, :R].sum()))
v, w = np.array(vals), np.array(wvals)
print("corrected: mean %.5e, se over recursions %.1e;  written: mean %.4e se %.1e" % (v.mean(), v.std(ddof=1)/np.sqrt(len(v)), w.mean(), w.std(ddof=1)/np.sqrt(len(w))))
Km = np.mean(Ks, 0)
print("at the averaged K~: corrected %.5e  written %.5e" % (a_out(Km)[0], a_out(Km, True)[0]))
KSS, KHS = Km[:R, :R], Km[R:, :R]
kap = np.sqrt(np.einsum("ai,ij,aj->a", KHS, np.linalg.inv(KSS), KHS))
print("kappa_a: mean %.4f max %.4f (claim mean 0.0292); lambda_min K_SS %.4f; rho_a(1_S) mean %.4f" % (kap.mean(), kap.max(), np.linalg.eigvalsh(KSS).min(), rho(Km, np.ones((1, R)))[0].mean()))
for eps in (1e-8, 1e-12):
    b, rR = eps_bound(Km, eps)
    print("eps=%g: r_R(15,0)=%.4e, |Delta a_out| <= %.3e (%.3f%% of centre) (claim 2.08e-6 / 2.1e-10)" % (eps, rR, b, 100*b/v.mean()))
# cross-check Prop T against direct Zipf target sampling on one K~
zr = np.random.default_rng(3)
p = np.array([float(x) for x in pis])
one = np.ones((1, R))
r1 = rho(Km, one)[0]
acc = []
for _ in range(3000):
    y = zr.choice(K, R, p=p)
    t = 0.0
    for c in np.unique(y):
        l = one/K - (y == c)[None, :]
        t += (p[c] - 1/K)*math.sqrt(2/math.pi)*(r1 - rho(Km, l)[0]).mean()
    acc.append(t)
acc = np.array(acc)
print("direct target MC on averaged K~: %.5e +- %.1e" % (acc.mean(), acc.std()/np.sqrt(len(acc))))

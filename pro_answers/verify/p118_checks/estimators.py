"""Th 11 (8.1)-(8.4), (8.5)-(8.7), Th 12 (9.1) remark, Th 13 (9.2)-(9.4), (9.5), (9.6), Th 15 (10.3), (10.5), Th 16-18, Sec 13 arithmetic."""
import numpy as np
from scipy import special, stats
from common import check, summary

rng = np.random.default_rng(6)


def ustat(Z):
    s = Z.sum(1)
    V = Z.shape[1]
    return ((s * s).sum(-1) - (Z * Z).sum((1, 2))) / (V * (V - 1))


# Th 11: heavy-tailed Z with finite second moment only (t-distribution, df=3 -> E Z^2 finite, E Z^4 infinite)
dim, V, reps = 3, 6, 400000
mu = np.array([0.7, -0.2, 0.4])
scale = np.array([1.0, 0.5, 2.0])
dfree = 5
Z = mu + scale * rng.standard_t(dfree, size=(reps, V, dim))
Sig = np.diag(scale ** 2 * dfree / (dfree - 2))
U = ustat(Z)
pred_var = 4 / V * mu @ Sig @ mu + 2 / (V * (V - 1)) * np.trace(Sig @ Sig)
z = (U.mean() - mu @ mu) / (U.std() / np.sqrt(reps))
check("Th11 (8.1) unbiased (t5 heads)", abs(z) < 4, f"mean {U.mean():.5f} target {mu@mu:.5f} z={z:.2f}")
check("Th11 (8.2) variance (t5 heads)", abs(U.var() / pred_var - 1) < 0.03, f"empirical {U.var():.5f} formula {pred_var:.5f} ratio {U.var()/pred_var:.4f}")
wrong = 2 / V * mu @ Sig @ mu + 2 / (V * (V - 1)) * np.trace(Sig @ Sig)
check("control: (8.2) with 2/V fires", abs(U.var() / wrong - 1) > 0.1, f"ratio {U.var()/wrong:.3f}")
plug = ((Z.mean(1)) ** 2).sum(1)
z = (plug.mean() - mu @ mu - np.trace(Sig) / V) / (plug.std() / np.sqrt(reps))
check("(8.4) plug-in bias tr(Sigma)/V", abs(z) < 4, f"z={z:.2f}")
# t3 heads: E||Z||^2 finite, E||Z||^4 infinite -- the case the answer's "only E||Z||^2" claim is about
Z3 = mu + scale * rng.standard_t(3, size=(reps, V, dim))
Sig3 = np.diag(scale ** 2 * 3.0)
U3 = ustat(Z3)
pv3 = 4 / V * mu @ Sig3 @ mu + 2 / (V * (V - 1)) * np.trace(Sig3 @ Sig3)
z = (U3.mean() - mu @ mu) / np.sqrt(pv3 / reps)
check("Th11 (8.1)-(8.2) t3 heads (infinite 4th moment)", abs(z) < 4 and abs(U3.var() / pv3 - 1) < 0.15,
      f"mean z={z:.2f} (using formula sd); empirical var/formula={U3.var()/pv3:.3f} (sample var converges slowly: U has infinite 4th moment)")
# (8.3) bounded case
Zb = mu + rng.uniform(-1, 1, size=(reps, V, dim))
Mz = np.sqrt(((np.abs(mu) + 1) ** 2).sum())
Bv = mu @ mu
b83 = 4 * Bv * (Mz ** 2 - Bv) / V + 2 * (Mz ** 2 - Bv) ** 2 / (V * (V - 1))
check("(8.3) bounded-Z variance bound", ustat(Zb).var() <= b83, f"{ustat(Zb).var():.4f} <= {b83:.4f}")

# (8.5) inverse moments of a chi
d, sig = 8, 1.3
r = sig * np.linalg.norm(rng.normal(size=(2_000_000, d)), axis=1)
for s_ in [2, 4, 6]:
    pred = sig ** -s_ * 2 ** (-s_ / 2) * special.gamma((d - s_) / 2) / special.gamma(d / 2)
    val = r ** -s_
    zz = (val.mean() - pred) / (val.std() / np.sqrt(val.size))
    check(f"(8.5) E r^-{s_} at d=8", abs(zz) < 5, f"pred {pred:.5f} MC {val.mean():.5f} z={zz:.2f}")
# (8.6) CV^2 = 2/(d-4) for Z=(d-1)/r^2 and relative U-stat variance; (8.7) numbers
for d in [6, 8, 12]:
    cv2 = (1 / ((d - 2) * (d - 4))) / (1 / (d - 2)) ** 2 - 1
    check(f"(8.6) CV^2 d={d}", abs(cv2 - 2 / (d - 4)) < 1e-14, f"{cv2:.6f}")
d, V = 8, 64
rel = 2 / V + 1 / (2 * V * (V - 1))
check("(8.6)-(8.7) numbers", abs(rel / 32 - 0.000980437748) < 1e-12 and abs(np.sqrt(rel / 32) / np.sqrt(0.05) - 0.14004) < 1e-5,
      f"Var/B^2={rel/32:.12f}, rel sd={np.sqrt(rel/32):.4f}, Chebyshev 95% half-width={np.sqrt(rel/32)/np.sqrt(0.05):.5f}")
Zs = (d - 1) / np.sum(rng.normal(size=(20000, 16, d)) ** 2, axis=2)  # V=16 heads, sigma=1
Us = ustat(Zs[:, :, None])
EZ = (d - 1) / (d - 2)
pred_rel = 2 / 16 + 1 / (2 * 16 * 15)
check("(8.6) relative U-stat variance by MC (d=8,V=16)", abs(Us.var() / EZ ** 4 / pred_rel - 1) < 0.1 and abs(Us.mean() / EZ ** 2 - 1) < 0.01,
      f"MC rel var {Us.var()/EZ**4:.4f} vs {pred_rel:.4f}; mean/B={Us.mean()/EZ**2:.4f}")


# Th 13 randomised multilevel: F(z) = log(1+z^2), H_F = 2, Z ~ mu + Exp-ish noise with finite 4th moment
F = lambda x: np.log1p(x * x)
mu_ = 0.6
draw = lambda m: mu_ + rng.exponential(1.0, size=m) - 1.0
s4 = 9.0      # E (Exp-1)^4 = 9
r_, m0 = 1.5, 1
pl = lambda l: (1 - 2 ** -r_) * 2 ** (-r_ * l)
Js = rng.geometric(1 - 2 ** -r_, size=600000) - 1     # P(J=l) = (1-2^-r) 2^-r l
assert abs((Js == 0).mean() - pl(0)) < 0.01
Us, cost = [], 0
for J in Js:
    if J == 0:
        x = draw(1)
        D = F(x[0])
        cost += 1
    else:
        m = 2 ** (J - 1)
        x = draw(2 * m)
        A, B = x[:m].mean(), x[m:].mean()
        D = F((A + B) / 2) - (F(A) + F(B)) / 2
        cost += 2 * m
    Us.append(D / pl(J))
Us = np.array(Us)
z = (Us.mean() - F(mu_)) / (Us.std() / np.sqrt(Us.size))
D0 = np.mean(F(draw(2_000_000)) ** 2)
b93 = (D0 + 3 * 4 * s4 / (4 * (2 ** (2 - r_) - 1))) / (1 - 2 ** -r_)
ecost = (1 - 2 ** -r_) / (1 - 2 ** (1 - r_))
check("Th13 (9.3) unbiased F(mu)", abs(z) < 4, f"mean {Us.mean():.5f} F(mu) {F(mu_):.5f} z={z:.2f}")
check("Th13 (9.3) second-moment bound", (Us ** 2).mean() <= b93, f"E U^2 {(Us**2).mean():.3f} <= {b93:.3f}")
check("Th13 (9.4) expected draws", abs(cost / Js.size / ecost - 1) < 0.05, f"{cost/Js.size:.3f} vs {ecost:.3f} (16x = {16*ecost:.1f})")
for l in [1, 3, 5]:
    m = 2 ** (l - 1)
    x = mu_ + rng.exponential(1.0, size=(200000, 2 * m)) - 1.0
    A, B = x[:, :m].mean(1), x[:, m:].mean(1)
    D = F((A + B) / 2) - (F(A) + F(B)) / 2
    b = 3 * 4 * s4 / 4 * 2 ** (-2 * l)
    check(f"Th13 (9.2) level {l} bound", (D ** 2).mean() <= b, f"E D^2 {(D**2).mean():.2e} <= {b:.2e}")
# (9.5) bias bound
for Vv in [2, 8]:
    x = mu_ + rng.exponential(1.0, size=(400000, Vv)) - 1.0
    bias = F(x.mean(1)).mean() - F(mu_)
    check(f"(9.5) bias bound V={Vv}", abs(bias) <= 2 / (2 * Vv) * 1.0, f"|bias| {abs(bias):.4f} <= {1/Vv:.4f}")
# (9.6) coupling bound for f = |x1| + sin(x2) (Lipschitz 1 in l2? |x1|+sin x2 has Lipschitz sqrt2)
C = np.array([[1.0, 0.3], [0.3, 0.5]]); Ct = np.array([[1.2, 0.1], [0.1, 0.4]])
sq = lambda M: (lambda l, Q: Q @ np.diag(np.sqrt(l)) @ Q.T)(*np.linalg.eigh(M))
G = rng.normal(size=(4_000_000, 2))
f = lambda X: np.abs(X[:, 0]) + np.sin(X[:, 1])
diff = abs(f(G @ sq(C)).mean() - f(G @ sq(Ct)).mean())
check("(9.6) Gaussian coupling bound", diff <= np.sqrt(2) * np.linalg.norm(sq(C) - sq(Ct)), f"{diff:.4f} <= {np.sqrt(2)*np.linalg.norm(sq(C)-sq(Ct)):.4f}")

# Th 15 coverage with exact per-replica covariance, skewed replicas, R=32, delta=0.05
R, delta, A_, B_ = 32, 0.05, 1.0, 2.5
miss = 0
for _ in range(20000):
    e = rng.exponential(1.0, size=(R, 2)) - 1.0
    a = A_ + 3.0 * e[:, 0]
    b = B_ + 4.0 * e[:, 0] + 2.0 * e[:, 1]
    sA2, sB2, sAB = 9.0, 20.0, 12.0
    k = B_ / A_
    if (b.mean() - k * a.mean()) ** 2 > (sB2 - 2 * k * sAB + k * k * sA2) / (R * delta):
        miss += 1
check("Th15 (10.3) coverage >= 1-delta", miss / 20000 <= delta, f"miss rate {miss/20000:.4f} <= {delta}")

# (10.5) tail bound check for F = exp(|g|_1/4) in D=3
D_, Lt = 3, 2.5
g = rng.normal(size=(4_000_000, D_))
Fv = np.exp(np.abs(g).sum(1) / 4)
tail = np.abs(Fv * (np.abs(g) > Lt).any(1)).mean()
M2 = (Fv ** 2).mean()
check("(10.5) cube tail bound", tail <= np.sqrt(2 * D_ * M2) * np.exp(-Lt ** 2 / 4), f"{tail:.3e} <= {np.sqrt(2*D_*M2)*np.exp(-Lt**2/4):.3e}")

# Th 16 / Th 17 exact finite-H identities
dh, H = 8, 5
n = dh * H
Qm = np.array([[2.0, -0.5], [-0.5, 1.0]])
Zh = rng.gamma(2.0, 1.0, size=(400000, H, 2)) * np.array([1.0, 0.3])
mu = np.array([2.0, 0.6]); Sig = np.diag([2.0, 2.0 * 0.09])
Zb = Zh.mean(1)
val = np.einsum("ni,ij,nj->n", Zb, Qm, Zb)
pred = mu @ Qm @ mu + dh / n * np.trace(Qm @ Sig)
z = (val.mean() - pred) / (val.std() / np.sqrt(val.size))
check("Th16 (11.1) exact quadratic head correction", abs(z) < 4, f"MC {val.mean():.5f} pred {pred:.5f} z={z:.2f}")
# Th 17: Z_h = per-head 2x2 PSD Gram (o_a.o_b/dh from Gaussian o with random scale), Y_j|heads ~ N(0,C_H)
reps, nn = 100000, n
sc = rng.gamma(3.0, 1 / 3.0, size=(reps, H, 1, 1))
o = rng.normal(size=(reps, H, 2, dh)) * np.sqrt(sc)
Zg = np.einsum("rhak,rhbk->rhab", o, o) / dh
CH = Zg.mean(1)
Lc = np.linalg.cholesky(CH + 1e-12 * np.eye(2))
Y = np.einsum("rab,rjb->rja", Lc, rng.normal(size=(reps, nn, 2)))
Gn = np.einsum("rja,rjb->rab", Y, Y) / nn
# Var of G_01: E[C00 C11 + C01^2] + dh Var(Z_01)
Zflat = Zg.reshape(-1, 2, 2)
pred = (np.mean(CH[:, 0, 0] * CH[:, 1, 1] + CH[:, 0, 1] ** 2) + dh * Zflat[:, 0, 1].var()) / nn
check("Th17 (11.2) n Cov(G) = E[CC+CC] + d_h Cov(Z)", abs(Gn[:, 0, 1].var() / pred - 1) < 0.03, f"Var G01 {Gn[:,0,1].var():.5e} pred {pred:.5e} ratio {Gn[:,0,1].var()/pred:.4f}")
# Th 18 remainder bound, F = sin on scalar means of Exp
Hh = 16
x = rng.exponential(1.0, size=(1_000_000, Hh)).mean(1)
lhs = abs(np.sin(x).mean() - np.sin(1.0) + np.sin(1.0) / (2 * Hh) * 1.0)
rhs = 1 * 3 ** 0.75 * 9 ** 0.75 / (6 * Hh ** 1.5)
check("Th18 (11.5) remainder bound", lhs <= rhs, f"{lhs:.2e} <= {rhs:.2e}")

# Sec 13 arithmetic
B, T, dk = 2, 256, 8
Mpos = 2 * B * T
check("Sec13 dimensions", 2 * Mpos * dk == 16384 and Mpos * (2 * dk + 2 * dk + 2) == 34816, "16384, 34816")
check("Sec13 pairs and MACs", B * T * (T + 1) // 2 == 65792 and B * T * (T + 1) // 2 * 2 * dk == 1052672 and 64 * 1052672 == 67371008
      and 3 * B * T * dk * dk == 98304 and 64 * 98304 == 6291456, "65792, 1052672, 67371008, 98304, 6291456")
mib = lambda x: x * 4 / 2 ** 20
check("Sec13 storage", mib(64 * 512 * 256) == 32 and mib(64 * 512 * 3 * 8) == 3 and mib(64 * 512 * 34) == 4.25 and mib(64 * 512 * 64) == 8 and mib(1024 ** 2 * 64) == 256,
      "scores 32 MiB, qkv 3 MiB, GDN sources 4.25 MiB, states 8 MiB, M^2 d_h^2 = 256 MiB (x64 = 16 GiB)")
summary()

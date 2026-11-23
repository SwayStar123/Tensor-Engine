"""Checks and counterexamples that back REPORT.md (each line is quoted there)."""
import math
import numpy as np
import peff

V = 50304
print("1. diagnosis checks (uniform ids)")
print("   V=256, P=128: roe", round(peff.collision(np.full(256, 1 / 256), 8, 16, exact=False).p_eff, 2),
      "exact", round(peff.collision(np.full(256, 1 / 256), 8, 16).p_eff, 2), "| 1/(1/128 + 1/256) =", round(1 / (1 / 128 + 1 / 256), 2))
u = np.full(V, 1 / V)
for B in (1, 2, 4, 256):
    print(f"   V=50304, B={B}, S=1024: 1/(1/P + 1/V) = {1/(1/(B*1024) + 1/V):.1f}; exact {peff.collision(u, B, 1024).p_eff:.1f}; "
          f"secant {peff.collision(u, B, 1024).secant:+.3f}; transfer {peff.collision(u, B, 1024).transfer:.3f}")

print("2. P_eff against the number of positions, Zipf(1.0), V=50304, S=1024 x B (exact): more sequences lower it")
z = peff.zipf(1.0, V)
pi2 = float((z ** 2).sum())
for P in (32, 128, 512, 1024, 4096, 16384, 65536, 262144, 1048576):
    c = peff.Counts.of(z, P)
    distinct = float(-np.expm1(P * np.log1p(-z)).sum())
    ind = peff.collision(z, 1, P)
    gauss = peff.collision(z, 1, P, beta=pi2)
    w1 = peff.collision(z, 1, P, beta=pi2, f2=peff.modulation("w1"))
    print(f"   P={P:8d} distinct tokens {distinct:9.1f} | independent {ind.p_eff:7.2f} | unigram targets: Gaussian rows {gauss.p_eff:7.2f} (h {gauss.h:6.1f}), "
          f"w1 rows {w1.p_eff:7.2f} (h {w1.h:6.1f}) | shared limit {peff.shared_limit(z, 1, P).p_eff:6.2f} | 1/pi2 {1/pi2:.1f} pi2/pi3 {c.pi2/c.pi3:.2f}", flush=True)

print("3. expected ratio against ratio of expectations, large-P limit (P = 2^24), independent cotangents")
for s in (0.0, 0.8, 1.0, 1.1, 1.2):
    p = peff.zipf(s, V)
    e, r = peff.collision(p, 1, 2 ** 24), peff.collision(p, 1, 2 ** 24, exact=False)
    m = peff.collision(p, 1, 2 ** 24, f2=peff.modulation("w1"))
    print(f"   zipf {s}: 1/pi2 = {1/float((p**2).sum()):9.2f} roe {r.p_eff:9.2f} exact {e.p_eff:9.2f} (x{e.p_eff/r.p_eff:.3f}) w1-modulated rows {m.p_eff:9.2f} (x{m.p_eff/r.p_eff:.3f})", flush=True)

print("4. non-Gaussian input of w2: x = silu(a) b, a, b ~ N(0, 1/3)")
x, w = np.polynomial.hermite_e.hermegauss(200)
a, w = x / math.sqrt(3), w / w.sum()
silu = a / (1 + np.exp(-a))
gamma = float((w * np.abs(silu)).sum()) ** 2 / float((w * silu ** 2).sum())
print(f"   gamma_x = (pi/2)(E|x|)^2 / E x^2 = (E|silu(a)|)^2 / E silu(a)^2 = {gamma:.4f}: a row whose gradient is one token's input has its coherent term "
      f"scaled by gamma_x, P_eff by 1/gamma_x = {1/gamma:.3f}; Rademacher inputs: pi/2 = {math.pi/2:.3f}")

print("5. wo: P_eff per sequence against S (uniform ids, independent cotangents), exact and roe")
for S in (16, 128, 1024, 2048):
    K0 = peff.attention_kernel(S)
    print(f"   S={S:5d}: exact {peff.wo(u, 1, S).p_eff:6.2f} roe {peff.wo(u, 1, S, exact=False).p_eff:6.2f} | tr K0 {np.trace(K0):.3f} tr K0^2 {(K0**2).sum():.3f} "
          f"spread(4 patterns) {peff.attention_kernel_spread(S, 4).sum():.3f} | ln S {math.log(S):.2f}")

print("6. head rows absent from the batch share one cotangent: Zipf(1.0), fraction absent and their P_eff")
for B, S in ((1, 128), (1, 1024), (4, 1024), (256, 1024)):
    uni, tgt, absent, frac = peff.head(z, B, S)
    print(f"   B={B} S={S}: absent fraction {frac:.3f} absent rows {absent.p_eff:.2f} uniform rows {uni.p_eff:.2f} target-weighted {tgt.p_eff:.2f}")

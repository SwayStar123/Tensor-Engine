"""Fan-out count in the curvature metric H = diag(pi) - pi pi^T (pi = model softmax = unigram, targets ~ unigram),
isotropic head columns (Lambda = sigma^2 I), at V = 50304, declared Zipf(s) unigram. Then the writer's
curvature-weighted logits change at the demo widths with V_eff^H in place of V (T2's count law)."""
import math
import numpy as np
C = 2/math.pi
V = 50304
rng = np.random.default_rng(5)
res = {}
for s in (0.9, 1.0, 1.1):
    k = np.arange(1, V+1); pi = k**-s; pi /= pi.sum()
    s2, s3 = np.sum(pi**2), np.sum(pi**3)
    for P in (256, 4096):
        vals = []
        for _ in range(400):
            y = rng.choice(V, P, p=pi)
            xi = rng.standard_normal(P)
            t = pi*xi.sum()
            np.add.at(t, y, -xi)
            tHt = np.sum(pi*t*t) - np.sum(pi*t)**2
            vals.append(np.sum(xi**2)*tHt/np.sum(t*t))
        vals = np.array(vals)
        inv = vals.mean()/((1 - s2)*P)
        se = vals.std(ddof=1)/math.sqrt(len(vals))/((1 - s2)*P)
        res[(s, P)] = 1/inv
        print(f"Zipf s={s}: 1/sum pi^2 = {1/s2:.1f}; P={P}: V_eff^H = {1/inv:.1f} (1/V_eff^H = {inv:.5f} ± {se:.5f}); V_eff (Frobenius) = V = {V}")

def slopes(P, Ve, ws=(256, 512, 1024, 2048)):
    f = lambda n: math.sqrt(1 + C*(n-1)/P + C*(n-1)/Ve + C*(n-1)**2/(P*Ve))/n
    v = [f(n) for n in ws]
    return [math.log2(v[i+1]/v[i]) for i in range(3)], v[-1]/v[0]
print("\nwriter (m = n), RMS slopes per doubling 256->2048 and ratio 2048/256: Frobenius (V_eff = V) vs curvature metric")
for P in (30, 100, 300, 1000, 3000):
    for lab, Ve in (("V", V), ("H, s=1.0", res[(1.0, 4096)]), ("H, s=1.1", res[(1.1, 4096)])):
        sl, r = slopes(P, Ve)
        n1 = (math.pi/2)/(1/P + 1/Ve); n2 = P + Ve
        print(f"P^J {P:5d} {lab:9s} (V_eff {Ve:7.0f}): " + " ".join(f"{x:+.3f}" for x in sl) + f" mean {np.mean(sl):+.3f} ratio {r:.3f} | n1 {n1:.0f} n2 {n2:.0f}")

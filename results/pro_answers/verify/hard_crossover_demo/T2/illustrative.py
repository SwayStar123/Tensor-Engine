"""Illustrative declared unigram laws (NOT the real tokenizer's): collision count P_x = 1/sum p^2 and the
population-gradient count under a uniform signal fraction, P_G = sum p^2 / sum p^3. Demo P = 262144."""
import numpy as np
from horizon import h_acc, h_step1
P = 256 * 1024
print("law | sum p^2 | P_x | P_G=sum p^2/sum p^3 | P sum p^2 | rho2 per unit signal fraction gamma (=gamma P sum p^2) | gamma giving T_mix=1")
for a, q in [(1.0, 0.0), (1.0, 2.7), (1.0, 10.0), (1.1, 2.7), (0.9, 2.7)]:
    p = 1.0 / (np.arange(50304) + 1 + q) ** a
    p /= p.sum()
    s2, s3 = np.sum(p * p), np.sum(p**3)
    px, pg = 1 / s2, s2 / s3
    print(f"Zipf-Mandelbrot a={a} q={q} V=50304 | {s2:.5f} | {px:.1f} | {pg:.1f} | {P*s2:.0f} | {P*s2:.0f}*gamma | {pg/(px*P*s2):.2e}"
          f" | top p={p[0]:.4f}")
    for g in [0.0, 1e-4, 1e-3, 1e-2, 1e-1]:
        r2 = g * P * s2
        hs = [h_step1(r2, px, pg)] + [h_acc(t, r2, px, pg) for t in (20, 100, 372, 1e12)]
        d = [0.5 * np.log2((1 + h / 256) / (1 + h / 2048)) / 3 for h in hs]
        print(f"    gamma={g:g} rho2={r2:.3g}: h(T_eff=1,20,100,372,inf) = " + " ".join(f"{h:.1f}" for h in hs)
              + " | secant drift oct/doubling 256-2048 [premise F]: " + " ".join(f"{x:.3f}" for x in d))

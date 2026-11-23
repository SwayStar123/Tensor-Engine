"""Single-step Adam constants by quadrature; P161 history factors and their s -> infinity limit."""
import numpy as np
from adamlaw import moments, mean_readout, chain

print("## history factor (2/pi) E u^2 / kappa^2  [P161 row 23: 1, 1.47, 1.86, 2.43-2.47 at s=1,2,3,5]")
for b1, b2 in [(0.9, 0.95), (0.9, 0.99), (0.95, 0.95), (0.8, 0.95), (0.0, 0.95)]:
    row = []
    for s in [1, 2, 3, 5, 10, 20, 50, 100, None]:
        mo = moments(b1, b2, s)
        row.append((2 / np.pi) * mo["eu2"] / mo["kappa"] ** 2)
    print(f"b=({b1},{b2}) s=1,2,3,5,10,20,50,100,inf:", " ".join(f"{x:.4f}" for x in row),
          f"| frozen-v limit (2/pi)/(1-b1^2)={(2/np.pi)/(1-b1**2):.4f}")

print("\n## stationary constants at r=0")
print("b1 b2 | E u^2 | kappa=g_0 | c=sum g_l=F'(0) | sum g_l^2 | E u^2/sum g_l^2 | (1-b1)/(1+b1)")
for b1, b2 in [(0.9, 0.95), (0.9, 0.99), (0.95, 0.95), (0.8, 0.95), (0.0, 0.95)]:
    mo = moments(b1, b2, None)
    print(f"{b1} {b2} | {mo['eu2']:.5f} | {mo['kappa']:.5f} | {mo['c']:.5f} | {mo['sumg2']:.6f} | "
          f"{mo['eu2']/mo['sumg2']:.4f} | {(1-b1)/(1+b1):.5f}")

print("\n## F(r) stationary (quadrature) vs frozen-v r/sqrt(1+r^2); F'(0) by difference vs c")
for r in [0.01, 0.1, 0.3, 1.0, 3.0, 10.0]:
    print(f"r={r}: F={mean_readout(r, .9, .95):.5f} frozen={r/np.sqrt(1+r*r):.5f}  step1 sign 2Phi(r)-1 -> F_1={mean_readout(r,.9,.95,1):.5f}")
print("F(0.001)/0.001 =", mean_readout(1e-3, .9, .95) / 1e-3, " c =", moments(.9, .95)["c"])

print("\n## scalar chain check of the quadrature (stationary = step 400) and long-run variance c2")
T = 600
o = chain(0.0, T, n=200_000, chunks=4, seed=1, checkpoints=[1, 5, 20, 100, 400, 600])
mo = moments(.9, .95)
print(f"step 400: E u^2 chain {o[400]['eu2']:.5f} quad {mo['eu2']:.5f}; kappa chain {o[400]['gs'][-1]:.5f} quad {mo['kappa']:.5f}; "
      f"g_5 chain {o[400]['gs'][-6]:.5f} quad {mo['g'][5]:.5f}")
for s in [1, 5, 20]:
    ms = moments(.9, .95, s)
    print(f"step {s}: E u^2 chain {o[s]['eu2']:.5f} quad {ms['eu2']:.5f}; kappa chain {o[s]['gs'][-1]:.5f} quad {ms['kappa']:.5f}")
for a, b in [(100, 400), (400, 600)]:
    print(f"c2 from Var(f_{b}) - Var(f_{a}) per step: {(o[b]['ef2']-o[a]['ef2'])/(b-a):.4f}")
for Tc in [1, 5, 20, 100, 400, 600]:
    g = o[Tc]["g"]
    print(f"T={Tc}: D_T=E f^2={o[Tc]['ef2']:.4f}  sum_t g_t={g.sum():.4f}  sum_t g_t^2={np.sum(g*g):.4f}  "
          f"D_T/sum g^2={o[Tc]['ef2']/np.sum(g*g):.4f}  interior g={g[len(g)//3]:.4f}")

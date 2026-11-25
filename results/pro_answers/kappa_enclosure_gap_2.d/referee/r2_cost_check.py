"""Re-review: sample count for a certified E Z2 by Maurer-Pontil with the proved range on G.
7 B L / (3 (N - 1)) <= 0.1 E Z1,  L = ln(2/delta), delta = 5e-8,  B = 1678 rho^2 + 4251.25 rho^3 (L6.total_on_G).
rho and block-mean E Z1 from refnum/refnum.md (rope states, tables 1 and 2).  'half': Z2 enters z with weight 1/2."""
import math

L = math.log(2 / 5e-8)
rho = {1: 7.3413e-4, 2: 1.1011e-3, 3: 1.6994e-3}
ez1 = {"within (SS)": {1: 2.756e-4, 2: 6.582e-4, 3: 1.264e-3}, "cross (HS)": {1: 2.442e-5, 2: 3.718e-5, 3: 4.892e-5}}
print(f"L = {L:.4f}")
for b_name, b in (("proved range 1678 rho^2 + 4251.25 rho^3", lambda r: 1678 * r**2 + 4251.25 * r**3),
                  ("refnum's assumption 300 rho^2", lambda r: 300 * r**2)):
    print(b_name)
    for blk, d in ez1.items():
        full = [1 + 7 * b(rho[l]) * L / (0.3 * d[l]) for l in (1, 2, 3)]
        print(f"  {blk}: N >= " + ", ".join(f"{n:.3g}" for n in full) + "   (layers 1-3);  with the 1/2 of z: "
              + ", ".join(f"{1 + (n - 1) / 2:.3g}" for n in full)
              + f";  hours per layer at 8-12 s/sample (layer 3, with the 1/2): {(1 + (full[2] - 1) / 2) * 8 / 3600:.1f}-{(1 + (full[2] - 1) / 2) * 12 / 3600:.1f}")
print("V1* = 300.32 rho^2 + 759.82 rho^3 and the excess V1*/(2 E Z1):")
for l in (1, 2, 3):
    v = 300.32 * rho[l]**2 + 759.82 * rho[l]**3
    print(f"  layer {l}: V1* = {v:.4e};  within {v / 2 / ez1['within (SS)'][l]:.3f}, cross {v / 2 / ez1['cross (HS)'][l]:.2f}")
print(f"alpha* = {math.sqrt(math.log(1.01) / (160 + math.log(1.01))):.4e};  4e5 (0.0846/alpha*)^2 = {4e5 * (0.0846 / math.sqrt(math.log(1.01) / (160 + math.log(1.01))))**2:.3g}")
print(f"gap 1(e): 21240 x 0.74 s = {21240 * 0.74 / 3600:.2f} h;  0.05 rho / E Z1 (cross): " + ", ".join(f"{0.05 * rho[l] / ez1['cross (HS)'][l]:.2f}" for l in (1, 2, 3)))
print(f"26 rho = 150.16 rho^2 + 379.91 rho^3 at rho = {(-150.16 + math.sqrt(150.16**2 + 4 * 379.91 * 26)) / (2 * 379.91):.3f}")

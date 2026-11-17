"""Size of the P122 certificates at the engine's scales: §3's level-second-moment constant D* (3.7) for the forward
attention covariance chain (constants (2.2)-(2.8), (3.3), (3.4), (3.8), terminal L_G = H_G = 1) at the tiny models
(B = 4, T = 32, M = 128, 4 attention blocks) and the demo (B = 2, T = 256, M = 512; 3 attention blocks, or 12 as an
all-attention proxy), d_h = 8, tau = 1/8; and §6.2's small-score reach. Pure arithmetic of the answer's formulas."""
import math
from common import G_consts


def chain(M, T, L_blocks, c0, eps, al2, d=8):
    tau = 1 / d
    G0, G1, G2 = G_consts(2, M, T, d, c0, eps, tau)
    G04 = G_consts(4, M, T, d, c0, eps, tau)[0]
    Lc, Hc, m, v = 1 + al2 * G1, al2 * G2, 2 * al2 * G04, 2 * al2 * G1
    a = b = 0.0
    for _ in range(L_blocks):
        a, b = Lc * a + 3 ** 0.25 * m, Lc * b + Hc / 2 * a * a + (1 + 1 / math.sqrt(2)) * v * a
    return Lc, a, b + a * a / 2


q = 2 ** -1.5
print("D* = L_G b_J + H_G a_J^2 / 2 with L_G = H_G = 1; N0 for the level term of (3.10) to be <= 1: N0 >= D* sqrt(14.94)")
for lab, B, T, Ls in (("tiny", 4, 32, (4,)), ("demo", 2, 256, (3, 12))):
    M = B * T
    for L in Ls:
        for c0 in (1.0, 0.1):
            for al2_lab, al2 in (("1/L", 1 / L), ("1/L^2", 1 / L ** 2)):
                Lc, a, D = chain(M, T, L, c0, 1e-5, al2)
                N0 = D * math.sqrt(4 / ((1 - q) * (4 * q - 1)))
                print(f"   {lab} M={M} blocks={L} c0={c0} alpha^2={al2_lab}: per-block Lipschitz {Lc:.2e}, a_J {a:.2e}, "
                      f"D* {D:.2e}, N0 needed {N0:.1e}")
print("measured on the M = 2 toy (attention_mlmc.log): sqrt(N^2 E Delta^2) ~ 3.6e-2 against D* = 1.15e7")
print("\n§6.2 small-score reach: largest theta with alpha^2 delta_theta sum_j (1 + 2 alpha^2/(v0 + eps))^j <= tol, r = v0 = 1")
for lab, T, L in (("tiny", 32, 4), ("demo", 256, 12), ("demo, 3 attention blocks", 256, 3)):
    for al2 in (1 / L, 1.0):
        amp = al2 * sum((1 + 2 * al2 / (1 + 1e-5)) ** j for j in range(L))
        coef = 3 / 8 * (2 * math.log(2 * T) + 2)
        out = [f"tol {tol:g}: theta <= {math.sqrt(tol / (amp * coef)):.3g}" for tol in (1e-2, 1e-3, 1e-4)]
        print(f"   {lab}, alpha^2 = {al2:.3g}: amplification {amp:.3g}; " + "; ".join(out) + "  (the model runs at theta = 1)")

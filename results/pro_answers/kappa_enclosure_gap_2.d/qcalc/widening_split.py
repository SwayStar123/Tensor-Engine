# The widening (degree-3) part of Z2^Q split by which C-linear factor is widened, in the setting of typical.py
# (e = rho (1 - I)); 40 draws.
import os, sys, math, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qcalc
torch.set_num_threads(1)
DT = torch.float64
r, D, H, N = 8, 64, 4, 40
T = 2 * r
i = torch.arange(T, dtype=DT)
C = 0.7 * torch.exp(-(i[:, None] - i[None, :]).abs() / 6.0) + 0.3 * torch.eye(T, dtype=DT)
L = torch.linalg.cholesky(C)
gen = torch.Generator().manual_seed(2027)
ones = 1 - torch.eye(T, dtype=DT)
off = ~torch.eye(T, dtype=torch.bool)
names = ["C_ce of QQ", "Q", "nu", "m"]
b = torch.zeros(5, T, T, dtype=DT)
b_gg = torch.zeros(T, T, dtype=DT)
for n in range(N):
    q = L @ torch.randn(H, T, D, generator=gen, dtype=DT)
    k = L @ torch.randn(T, D, generator=gen, dtype=DT)
    z0 = qcalc.Z2_Q(q, k, C, ones, r, widen=(0, 0, 0, 0))         # e = 1 - I: Z2 = a + b exactly
    b[4] += qcalc.Z2_Q(q, k, C, ones, r) - z0
    for j in range(4):
        b[j] += qcalc.Z2_Q(q, k, C, ones, r, widen=tuple(float(i == j) for i in range(4))) - z0
    geo = qcalc.geometry(q, k, r, second=False)
    for h in range(H):
        A, s = geo['A'][h], geo['s'][h]
        phi = math.sqrt(D) * (D - 2 + s**2 / D).sqrt() / (geo['qn'][h][:, None] * geo['kn'][None, :])
        v = A * (1 - A) * phi
        b_gg += 2 * 4 * (v @ ones @ v.T) * ones / H           # 2 X: sum_{a != b} 4 (1-A_ua)(1-A_vb) A_ua A_vb phi phi
b, b_gg = b / N, b_gg / N
print("widening part b of Z2^Q/rho^3 (fast), mean over entries | max over entries:")
print("  total                         %7.3f | %7.3f" % (b[4][off].mean(), b[4][off].max()))
for j in range(4):
    print("  from the widening of %-9s %7.3f | %7.3f" % (names[j], b[j][off].mean(), b[j][off].max()))
print("  of the m part, the phi_ua phi_vb term: %7.3f | %7.3f" % (b_gg[off].mean(), b_gg[off].max()))
print("  additivity check, max |total - sum of the four|: %.1e" % (b[4] - b[:4].sum(0)).abs().max())

"""Why does t6_assembled_const.log print 'all entries ... False'?  Same case (seed 14), fewer samples, per-entry output."""
import torch

import t6_assembled as t6
from t6_assembled import DT, T, H, D, F_b, j_b, Z1_b, sqrt_psd, rc, kcalc, qcalc, r

gen = torch.Generator().manual_seed(14)
Ch = rc.rand_corr(T, gen, mix=0.6)
C1 = 0.8 * Ch + 0.2 * rc.rand_corr(T, gen, mix=0.6)
rho = (C1 - Ch).abs().max()
e = rho * (1 - torch.eye(T, dtype=DT))
Dl = C1 - Ch
L0, L1 = sqrt_psd(Ch), sqrt_psd(C1)
n, batch = 400000, 20000
s = torch.zeros(4, T, T, dtype=DT)
for i in range(0, n, batch):
    z = torch.randn(batch, H + 1, T, D, generator=gen, dtype=DT)
    x0, x1 = torch.einsum('ab,nhbd->nhad', L0, z), torch.einsum('ab,nhbd->nhad', L1, z)
    inc = F_b(x1, C1) - F_b(x0, Ch)
    rem = inc - j_b(x0, Ch, Dl)
    s += torch.stack([rem.sum(0), inc.sum(0), (rem * rem).sum(0), Z1_b(x0, Ch, e).sum(0)])
Rm, Im, EZ1 = s[0] / n, s[1] / n, s[3] / n
var = s[2] / n - Rm**2
Rse = (var / n).sqrt()
S = torch.zeros(T, T, dtype=DT)
NZ = 300
for i in range(NZ):
    x = torch.einsum('ab,hbd->had', L0, torch.randn(H + 1, T, D, generator=gen, dtype=DT))
    S += (kcalc.Z2_K(x[:H], x[H], Ch, e, r) + qcalc.Z2_Q(x[:H], x[H], Ch, e, r)) / NZ
torch.set_printoptions(precision=3, linewidth=200, sci_mode=True)
print("variance estimate of the remainder (s2/n - mean^2):\n", var)
print("Rse (NaN where the estimate is negative):\n", Rse)
print("|R|:\n", Rm.abs())
print("S/2 at s = 0 (300 samples):\n", S / 2)
print("|I|:\n", Im.abs())
print("E Z1:\n", EZ1)
ok_plain = (Rm.abs() <= S / 2 + 1e-12) & (Im.abs() <= EZ1 + S / 2 + 1e-12)
print("entries failing |R| <= S/2 or |I| <= EZ1 + S/2 without any Monte Carlo allowance:", (~ok_plain).nonzero().tolist())
print("entries where the script's comparison is False because Rse is NaN:", torch.isnan(Rse).nonzero().tolist())

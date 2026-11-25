"""The candidate saved by an early run of t3_majorant.py (seed 1, run 94, test Q, entry (3, 2), r = 3): is it a violation
of Z2_Q >= |h_Q|?  u = 3 is the first position of row 1, so A_u = e_u for every X and h_Q[u, v] = 0 identically."""
import sys

import torch

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from t3_majorant import qcalc, rc  # noqa: E402

d = torch.load(__file__.rsplit('/', 1)[0] + '/t3_counter_Q_s1_n94.pt', weights_only=False)
b, case, r, H, u, v = d['best'], d['case'], d['r'], d['H'], d['u'], d['v']
x, Dl, E, Ch, e = b['x'], b['Dl'], b['E'], case['Ch'], case['e']
q, k = x[:H], x[H]
hq, zq = qcalc.h_Q(q, k, Ch + E, Dl, r), qcalc.Z2_Q(q, k, Ch, e, r, tight=True)
A = qcalc.geometry(q, k, r)['A']
R, mask = rc.rope_mats(r, x.shape[-1]), rc.causal(r)
qr, kr = list(range(H)), [H]
fd = lambda y: rc.F(y, Dl, R, mask, H)
oracle = (rc.oracle_h(x, Ch + E, Dl, R, mask, H, chunk=64, roles1=qr, roles2=qr)
          + 2 * rc.oracle_h(x, Ch + E, Dl, R, mask, H, chunk=64, roles1=qr, roles2=kr) + 2 * rc.L_apply(fd, Dl, H, x.shape[-1], qr)(x))
print(f"case {case['tag']}, entry ({u},{v}), r = {r}: A_u (both heads) = {A[:, u].tolist()}")
print(f"h_Q[u,v] = {hq[u, v].item():.3e} (referee oracle {oracle[u, v].item():.3e}), Z2_Q[u,v] = {zq[u, v].item():.3e}; "
      f"max |h_Q| = {hq.abs().max().item():.3f}, max Z2_Q = {zq.max().item():.3f}")
print(f"relative to the scale of h_Q: |h_Q[u,v]| / max|h_Q| = {hq[u, v].abs().item() / hq.abs().max().item():.1e}  -> rounding artefact, "
      f"both sides vanish identically; max (|h_Q| - Z2_Q) over all entries = {(hq.abs() - zq).max().item():.3e}")

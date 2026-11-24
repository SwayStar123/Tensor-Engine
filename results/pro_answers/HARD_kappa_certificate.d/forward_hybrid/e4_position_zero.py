"""E4: (a) the output RMSNorm's derivative inflation Lambda_{t,j} = E[(E ms_t / (ms_t + eps))^(j/2)] per position t
(1 for a constant statistic; chi^2_64: 1.215 at j = 6), with eps = 1e-6 and eps -> 0; (b) the law of x = beta c rho
at position 0 (ms(o_0) = x^2); (c) the cross-sequence block of the mean kernel at a block-diagonal Sigma = I (two
sequences of 16): nonzero through the per-head taps shared by the sequences; control: sequence 2 of the next head."""
import sys
import numpy as np
from mixer import heads, C

mixer, total, batch, P = sys.argv[1], int(sys.argv[2]), 1000, 16
T, seqs = 2 * P, [(0, P), (P, 2 * P)]
rng = np.random.default_rng(2026)
mss, cross, ctrl, same, xs = [], [], [], [], []
for _ in range(total // batch):
    phi, ms, c0, beta, msv = heads(batch, np.eye(T), seqs, rng, mixer, detail=True)
    mss.append(ms)
    a, b = phi[:, :, :P], phi[:, :, P:]
    k = np.einsum("hcs,hct->hst", a, b) / C
    cross.append(k.mean((1, 2)))
    same.append(np.einsum("hss->hs", k))
    ctrl.append((np.einsum("hcs,hct->hst", a, np.roll(b, 1, 0)) / C).mean((1, 2)))
    xs.append((beta[:, [0, P]] * c0 * np.sqrt(msv[:, [0, P]])).ravel())
ms, cross, ctrl, same, x = (np.concatenate(v) for v in (mss, cross, ctrl, same, xs))
n = len(cross)
print(f"{mixer}: heads {n}")
print(f"  cross-sequence kernel, mean over the {P}x{P} block: {cross.mean():+.3e} +- {cross.std() / n ** 0.5:.1e}"
      f"   control (other head's taps): {ctrl.mean():+.3e} +- {ctrl.std() / n ** 0.5:.1e}")
print("  same position index (s, s'), s = 0, 1, 2, 3, 8, 15: " +
      " ".join(f"{same[:, s].mean():+.2e}+-{same[:, s].std() / n ** 0.5:.0e}" for s in (0, 1, 2, 3, 8, 15)))
print(f"  x = beta c rho at position 0: sd {x.std():.4e}  median |x| {np.median(np.abs(x)):.4e}  P(|x| <= 1e-3) "
      f"{np.mean(np.abs(x) <= 1e-3):.4f}  density at 0 {np.mean(np.abs(x) <= 5e-4) / 1e-3:.1f}  "
      f"sqrt(eps)/sd {1e-3 / x.std():.4f}  E sign(x) {np.sign(x).mean():+.4f}")
for eps in (1e-6, 1e-12):
    print(f"  Lambda_(t,j), eps = {eps:g} (rows t, columns j = 1..6; E ms_t; P(ms_t <= eps)):")
    for t in (0, 1, 2, 3, 4, 6, 8, 12, 15):
        m = np.concatenate([ms[:, t], ms[:, P + t]])
        lam = [np.mean((m.mean() / (m + eps)) ** (j / 2)) for j in range(1, 7)]
        print(f"    t={t:2d}: " + " ".join(f"{v:9.3e}" for v in lam) + f"   E ms {m.mean():.3e}  P {np.mean(m <= eps):.2e}")

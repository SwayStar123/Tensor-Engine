"""E1: at Sigma = I (block 0, distinct tokens), two sequences of 32 positions: the mean kernel Gamma, the centred moments
m_j of a head's Gram contribution Psi = Phi^T Phi / 64 in the Frobenius and max-entry norms, and the law of ms(o_t)."""
import sys
import numpy as np
from mixer import heads, C

mixer, total, batch = sys.argv[1], int(sys.argv[2]), 1000
P, T = 32, 64
seqs = [(0, P), (P, T)]
chol = np.eye(T)
rng = np.random.default_rng(411)
psis, mss, c0s = [], [], []
for _ in range(total // batch):
    phi, ms, c0, beta, msv = heads(batch, chol, seqs, rng, mixer, detail=True)
    psis.append(np.einsum("hcs,hct->hst", phi, phi) / C)
    mss.append(ms)
    c0s.append(c0)
psi, ms, c0 = np.concatenate(psis), np.concatenate(mss), np.concatenate(c0s)
half = len(psi) // 2
gamma = psi[:half].mean(0)                    # the centre from one half, the moments on the other
xi = psi[half:] - gamma
fro, mx = np.sqrt((xi ** 2).sum((1, 2))), np.abs(xi).max((1, 2))
print(f"{mixer}: heads {len(psi)}  Gamma diag mean {np.diag(gamma).mean():.4f} (pos0 {gamma[0,0]:.4f}, pos1 {gamma[1,1]:.4f},"
      f" pos31 {gamma[31,31]:.4f})  ||Gamma||_F {np.linalg.norm(gamma):.3f}  offdiag rms {np.sqrt((gamma**2).sum()-(np.diag(gamma)**2).sum())/np.sqrt(T*T-T):.4f}")
print("  Gamma[0,1], [1,2], [10,11], [30,31], [0,32]:", " ".join(f"{gamma[i,j]:+.4f}" for i, j in ((0,1),(1,2),(10,11),(30,31),(0,32))))
print("  sd of Psi entries: diag", f"{psi[half:].std(0).diagonal().mean():.4f}", "offdiag", f"{np.sqrt((xi**2).mean(0)[~np.eye(T, dtype=bool)].mean()):.4f}")
for name, norm in (("Frobenius", fro), ("max-entry", mx)):
    m = {j: (norm ** j).mean() for j in range(2, 7)}
    bracket = (m[4] + 3 * m[2] ** 2, m[5] + 10 * m[3] * m[2], m[6] + 15 * m[4] * m[2] + 10 * m[3] ** 2 + 15 * m[2] ** 3)
    print(f"  {name}: m2..m6 = " + " ".join(f"{m[j]:.4g}" for j in range(2, 7)) + f"  sup {norm.max():.3f}")
    print(f"    sol's bracket coefficients of (L4, L5, L6): {bracket[0]/24:.4g} {bracket[1]/120:.4g} {bracket[2]/720:.4g};"
          f" times m^-3 = 1/64: {bracket[0]/24/64:.4g} {bracket[1]/120/64:.4g} {bracket[2]/720/64:.4g}")
print("  ms(o_t) median, t = 0, 1, 2, 3, 8, 31:", " ".join(f"{np.median(ms[:, t]):.3e}" for t in (0, 1, 2, 3, 8, 31)))
print("  P(ms(o_t) <= x):")
for x in (1e-6, 1e-5, 1e-4, 1e-3):
    print(f"    x={x:g}: " + " ".join(f"t={t}: {np.mean(np.concatenate([ms[:, t], ms[:, P + t]]) <= x):.2e}" for t in (0, 1, 2, 3, 5)))
m0 = np.concatenate([ms[:, 0], ms[:, P]])
print("  position 0: E[eps/(ms+eps)] =", f"{np.mean(1e-6 / (m0 + 1e-6)):.4e}", " E[(ms+eps)^-p], p = 1/2, 1, 2, 3:",
      " ".join(f"{np.mean((m0 + 1e-6) ** -p):.3e}" for p in (0.5, 1, 2, 3)))
for t in (1, 3, 7, 12):
    mt = np.concatenate([ms[:, t], ms[:, P + t]])
    print(f"  position {t}: E[(ms+eps)^-p], p = 1/2, 1, 2, 3, 6:", " ".join(f"{np.mean((mt + 1e-6) ** -p):.3e}" for p in (0.5, 1, 2, 3, 6)))
cc = c0.ravel()
print(f"  c0 = q0.k0: mean {cc.mean():+.4f} sd {cc.std():.4f}  density at 0 ~ {np.mean(np.abs(cc) < 0.01) / 0.02:.3f}")

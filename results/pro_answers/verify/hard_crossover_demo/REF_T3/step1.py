"""Step-1 quantities in the toy: batch gain identity (T0), population gain, RMS of the logits' change over all inputs,
curvature with H = diag(pi_model) - pi pi^T (pi_model uniform at init), the coherent part sqrt(c) JVP(G/r)."""
import math, sys
import numpy as np
from toy import Toy, C
V = int(sys.argv[1]); zipf = sys.argv[2] == "zipf"
widths = (32, 64, 128, 256, 512, 1024)
seeds = 4
print(f"V={V} zipf={zipf}")
rows = {}
for n in widths:
    acc = []
    for s in range(seeds):
        t = Toy(n, V, zipf=zipf, seed=s)
        x, y = t.batch()
        GW, GU, X, A, Hh, dZ = t.grads(x, y)
        eta = 1.0/n
        Sg = np.sign(GW)
        # first-order logits change on all inputs: dZ_all = sqrt2 * ((E dW^T) * 1[A>0]) U^T
        Aall = t.E @ t.W.T
        mask = math.sqrt(2)*(Aall > 0)
        dZall = -eta*((t.E @ Sg.T)*mask) @ t.U.T
        r = np.sqrt((GW**2).mean(1, keepdims=True))     # row RMS
        coh = -eta*math.sqrt(C)*((t.E @ (GW/r).T)*mask) @ t.U.T
        # batch-gain identity: -<dZ_batch, dL/dZ_batch> = eta |G|_1
        dZb = -eta*((X @ Sg.T)*math.sqrt(2)*(A > 0)) @ t.U.T
        gb = -np.sum(dZ*dZb); g1 = eta*np.abs(GW).sum()
        # population gradient wrt logits at init
        Z = Aall.clip(0)*math.sqrt(2) @ t.U.T
        sm = np.exp(Z - Z.max(1, keepdims=True)); sm /= sm.sum(1, keepdims=True)
        gpop = -np.sum((t.pin[:, None]*(sm - t.q))*dZall)
        def curv(D, P_):  # sum_x pin_x D_x^T (diag P_x - P_x P_x^T) D_x
            return float(np.sum(t.pin[:, None]*(P_*D*D)) - np.sum(t.pin*np.sum(P_*D, 1)**2))
        Pu = np.full_like(sm, 1/V)
        Puni = np.tile(t.pi, (t.Vin, 1))
        acc.append([gb, g1, gpop, math.sqrt(np.mean(dZall**2)), math.sqrt(np.mean(coh**2)),
                    curv(dZall, sm), curv(coh, sm), curv(dZall, Puni), curv(coh, Puni)])
    a = np.array(acc).mean(0)
    rows[n] = a
    print(f"n {n:5d}: batch gain {a[0]:.5f} = eta|G|1 {a[1]:.5f} | pop gain {a[2]:.5f} | RMS {a[3]:.4f} coh RMS {a[4]:.4f} |"
          f" curv(init pi) {a[5]:.4e} coh {a[6]:.4e} | curv(unigram) {a[7]:.4e} coh {a[8]:.4e}")
def sl(i):
    v = np.array([rows[n][i] for n in widths]); return np.diff(np.log2(v))
names = ["batch gain", "eta|G|1", "pop gain", "RMS", "coh RMS", "curv init", "coh curv init", "curv unigram", "coh curv unigram"]
for i, nm in enumerate(names):
    print(f"slope per doubling {nm:18s}: " + " ".join(f"{v:+.3f}" for v in sl(i)))
g = np.array([rows[n][2] for n in widths])
for i, nm in ((5, "1-step greedy opt eta0* = popgain/curv(init)"), (6, "coherent-only opt (gain/coh curv init)"),
              (7, "opt under unigram H"), (8, "coherent-only, unigram H")):
    c = np.array([rows[n][i] for n in widths])
    print(f"{nm}: eta0* " + " ".join(f"{v:.3g}" for v in g/c) + " | drift oct/doubling " + " ".join(f"{v:+.2f}" for v in np.diff(np.log2(g/c))))

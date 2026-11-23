"""Joint law check in the toy: groups W (hidden) and U (readout) both sign-stepped with lr 1/n (eta0 = 1), first-order
in-batch logits change. Law: c||sum_g t_g||^2 + sum_g (trK_g - c self_g), t_g = JVP_g(G_g / r_g).
Exact decomposition of the error: sign = sqrt(c) G/r + res; ||dZ||^2 = c||t||^2 + 2 sqrt(c)<t, N> + ||N||^2,
N = sum psi res; law's noise = sum ||psi||^2 (1 - c (G/r)^2)."""
import math, sys
import numpy as np
from toy import Toy, C
V = int(sys.argv[1]); headnorm = sys.argv[2]          # 'col' or 'row' normalisation for the head
widths = (32, 64, 128, 256, 512)
seeds = 6
print(f"V={V} head normalised by {headnorm} RMS; columns: measured, law, log ratio, then error parts / measured: "
      "diag mismatch, cross 2sqrt(c)<t,N>, off-diagonal noise")
for n in widths:
    acc = []
    for s in range(seeds):
        t = Toy(n, V, seed=s)
        x, y = t.batch()
        GW, GU, X, A, Hh, dZ = t.grads(x, y)
        M = math.sqrt(2)*(A > 0)                                  # P x n
        def jvp_W(D):                                             # D: n x n parameter direction -> P x V
            return ((X @ D.T)*M) @ t.U.T
        def jvp_U(D):                                             # D: V x n
            return Hh @ D.T
        rW = np.sqrt((GW**2).mean(1, keepdims=True))
        rU = np.sqrt((GU**2).mean(0, keepdims=True)) if headnorm == "col" else np.sqrt((GU**2).mean(1, keepdims=True))
        zW, zU = GW/rW, GU/rU
        dZW, dZU = jvp_W(np.sign(GW)), jvp_U(np.sign(GU))
        meas = np.sum((dZW + dZU)**2)
        tW, tU = jvp_W(zW), jvp_U(zU)
        # ||psi_ij||^2 for W: sum_p ||U_i||^2 M_pi^2 x_pj^2 ; for U: sum_p h_pi^2 (each (v,i))
        u2 = (t.U**2).sum(0)                                       # n
        psiW = ((M**2)*u2[None, :]).T @ (X**2)                     # n x n
        psiU = np.tile((Hh**2).sum(0)[None, :], (V, 1))            # V x n
        noise_law = np.sum(psiW*(1 - C*zW**2)) + np.sum(psiU*(1 - C*zU**2))
        law = C*np.sum((tW + tU)**2) + noise_law
        resW, resU = np.sign(GW) - math.sqrt(C)*zW, np.sign(GU) - math.sqrt(C)*zU
        N = jvp_W(resW) + jvp_U(resU)
        diag_act = np.sum(psiW*resW**2) + np.sum(psiU*resU**2)
        cross = 2*math.sqrt(C)*np.sum((tW + tU)*N)
        offd = np.sum(N**2) - diag_act
        # per-group own law
        own = []
        for dz, tt, ps, z in ((dZW, tW, psiW, zW), (dZU, tU, psiU, zU)):
            own.append((np.sum(dz**2), C*np.sum(tt**2) + np.sum(ps*(1 - C*z**2))))
        acc.append([meas, law, (diag_act - noise_law)/meas, cross/meas, offd/meas, own[0][0], own[0][1], own[1][0], own[1][1],
                    np.sum(dZW**2) + np.sum(dZU**2), np.sum(dZW*dZU)])
    a = np.array(acc)
    m = a.mean(0)
    lr = np.log(a[:, 0]/a[:, 1])
    print(f"n {n:4d}: meas {m[0]:.4g} law {m[1]:.4g} log {lr.mean():+.4f}±{lr.std(ddof=1)/math.sqrt(seeds):.4f} | parts: diag {m[2]:+.4f} "
          f"cross {m[3]:+.4f} offdiag {m[4]:+.4f} | W own log {np.mean(np.log(a[:,5]/a[:,6])):+.4f} U own log {np.mean(np.log(a[:,7]/a[:,8])):+.4f}"
          f" | 2<dZW,dZU>/meas {2*m[10]/m[0]:+.3f}")

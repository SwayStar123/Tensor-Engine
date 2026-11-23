"""Referee's toy (REF_T3/joint.py: relu features, so the head's input is NOT centred; round 1's joint law failed
there by 1.4-3.3x).  The mean-inclusive law:  |dZ|^2 = |sum_g t_g|^2 + sum_g (V_g - Vhat_g),
t_g = JVP_g(Uhat), Uhat_ij = erf(z_i/sqrt2) + sqrt(c) exp(-z_i^2/2) (G_ij - gbar_i)/sigma_i  (row mean / std over the
fan-in), V_g - Vhat_g by K virtual Gaussian columns.  Also printed: round 1's centred law (t = sqrt(c) G/r)."""
import math, sys
import numpy as np
from scipy.special import erf
from reftoy import Toy, C
V = int(sys.argv[1]); K = 64; seeds = 6
print(f"V={V}: n | log(meas/new law) ± se | log(meas/round-1 centred law) | per group new: W, U | mean-term share of |t_U|^2")
for n in (32, 64, 128, 256, 512):
    acc = []
    for s in range(seeds):
        t = Toy(n, V, seed=s)
        x, y = t.batch()
        GW, GU, X, A, Hh, dZ = t.grads(x, y)
        M = math.sqrt(2)*(A > 0)
        jW = lambda D: ((X @ D.T)*M) @ t.U.T
        jU = lambda D: Hh @ D.T
        rg = np.random.default_rng(99 + s)
        def parts(G, j):
            gbar = G.mean(1, keepdims=True); sig = G.std(1, keepdims=True, ddof=1); z = gbar/sig
            uh = erf(z/math.sqrt(2)) + math.sqrt(C)*np.exp(-z*z/2)*(G - gbar)/sig
            tt = j(uh); corr = 0.0
            nn = G.shape[1]
            for k in range(K):
                g = rg.standard_normal(nn); gc = g - g.mean(); w = gc + 1/math.sqrt(nn)
                sg = np.sign(G @ w)
                sl = erf(z[:, 0]/math.sqrt(2)) + math.sqrt(C)*np.exp(-z[:, 0]**2/2)*(G @ gc)/(math.sqrt(nn)*sig[:, 0])
                corr += (np.sum(j(np.outer(sg, w))**2) - np.sum(j(np.outer(sl, w))**2))/K
            mean_only = j(erf(z/math.sqrt(2))*np.ones_like(G))
            return j(np.sign(G)), tt, corr, np.sum(mean_only**2)/np.sum(tt**2)
        fW, tW, cW, _ = parts(GW, jW)
        fU, tU, cU, ms = parts(GU, jU)
        meas = np.sum((fW + fU)**2)
        new = np.sum((tW + tU)**2) + cW + cU
        # round 1: t = sqrt(c) G / row rms, noise = sum |psi|^2 (1 - c z^2)
        zW, zU = GW/np.sqrt((GW**2).mean(1, keepdims=True)), GU/np.sqrt((GU**2).mean(1, keepdims=True))
        u2 = (t.U**2).sum(0)
        psiW = ((M**2)*u2[None, :]).T @ (X**2); psiU = np.tile((Hh**2).sum(0)[None, :], (V, 1))
        old = C*np.sum((jW(zW) + jU(zU))**2) + np.sum(psiW*(1 - C*zW**2)) + np.sum(psiU*(1 - C*zU**2))
        acc.append([math.log(meas/new), math.log(meas/old), math.log(np.sum(fW**2)/(np.sum(tW**2) + cW)),
                    math.log(np.sum(fU**2)/(np.sum(tU**2) + cU)), ms,
                    2*np.sum(fW*fU)/meas, 2*np.sum(tW*tU)/meas])
    a = np.array(acc); m = a.mean(0); se = a.std(0, ddof=1)/math.sqrt(seeds)
    print(f"n {n:4d}: {m[0]:+.4f} ± {se[0]:.4f} | {m[1]:+.4f} ± {se[1]:.4f} | W {m[2]:+.4f} ± {se[2]:.4f}  U {m[3]:+.4f} ± {se[3]:.4f} | {m[4]:.3f} "
          f"| cross 2<fW,fU>/meas {m[5]:+.4f} pred 2<tW,tU>/meas {m[6]:+.4f}", flush=True)

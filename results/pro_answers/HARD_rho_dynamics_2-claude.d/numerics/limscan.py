"""(e) T = 1 limit recursion (mlp.recursion: B = 1, probe = train, frozen readout): the law-E fixed points are the
solutions of M(c) := c^2 L J(c) = c_hat^2, so they are unique for EVERY c_hat iff M is strictly increasing in c,
i.e. iff dlnJ/dlnc > -2 everywhere. Scan the log-slope."""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from mlp import recursion
t0 = time.time()
cs = np.logspace(-3, 2, 41)
print("s1 s2 e1 e2 L | rho(c->0) rho(c->inf) | min dlnJ/dlnc (at c) | max | min dlnM/dlnc | #sign changes of dlnM | rho non-monotone?")
for (s1, s2) in ((2 ** .5, 1.0), (1.2, 1.3)):
    for (e1, e2) in ((.05, .05), (.1, .1), (.3, .3), (.5, .7), (1, 1), (3, 3), (10, 10), (3, .1), (.1, 3), (0.0, 1.0)):
        for L in (4, 16, 64):
            rho = np.array([recursion(L, c, s1, s2, e1, e2, 1.0)["rho"] for c in cs])
            J = 1 + (L - 1) * rho
            sl = np.diff(np.log(J)) / np.diff(np.log(cs))
            i = int(np.argmin(sl))
            dM = 2 + sl
            nm = int(np.sum(np.diff(np.sign(np.diff(rho))) != 0))
            print(f"{s1:.2f} {s2:.2f} {e1} {e2} {L} | {rho[0]:.4f} {rho[-1]:.4f} | {sl[i]:+.3f} (c={cs[i]:.3g}) | {sl.max():+.3f} | {dM.min():+.3f} | {int(np.sum(dM <= 0))} | turns={nm}", flush=True)
print("time", round(time.time() - t0))

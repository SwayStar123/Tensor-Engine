"""Where the Stein ratio's missing fluctuation lives: V = E tr H^2 - tr (E H)^2 split into the inputs' part
V_X = E tr (E[H|X])^2 - tr (E H)^2 and the signals' part V_D = E tr H^2 - E tr (E[H|X])^2 (nested MC, split-half
unbiased estimator of E tr (E[H|X])^2), on flat and on PR #297's correlated laws (argv[1]: checkout; Gamma = M = the
signals' block, S the inputs'). Also checks the exact conditional Stein identity E[D | X] = E[F^T G | X] A^+ on range(A)
(rows of G ~ N(0, A), A = X Gamma X^T; isotropic rows), which makes E[H | X] a function of X alone."""
import sys
import math
import numpy as np
import ns
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/tests")
from tests.test_equivalents import _law      # noqa: E402
from tensor_engine.use_kernels import dense  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def root(a):
    w, v = np.linalg.eigh(a)
    return v @ np.diag(np.sqrt(np.clip(w, 0, None))) @ v.T


rng = np.random.default_rng(61)
cases = [((16, 16, 16, None, 0, 0), 300, 200), ((8, 8, 8, None, 0, 0), 400, 200),
         ((16, 16, 16, 2, .5, .3), 300, 200), ((8, 8, 8, 2, .5, .3), 400, 200), ((16, 8, 32, 4, .5, .3), 200, 150),
         ((24, 24, 8, 2, .95, .9), 300, 200), ((48, 48, 48, 6, .5, .3), 80, 60)]
for (m, n, k, b, rho, ac), nx, nd in cases:
    if b is None:
        gam = s = np.eye(k)
    else:
        coh = _law(m, n, k, b, rho, ac).coherence
        s, gam = dense(coh.inputs, coh.batch), dense(coh.signals, coh.batch)
    lg, ls, mh = root(gam), root(s), root(gam)
    eh_all, tr2_all, cond_sq, tr_all, stein_err = np.zeros((k, k)), [], [], [], []
    for ix in range(nx):
        x = rng.standard_normal((n, k)) @ ls
        a = x @ gam @ x.T
        halves = [np.zeros((k, k)), np.zeros((k, k))]
        st = np.zeros((k, k))
        for j in range(nd):
            dl = rng.standard_normal((m, k)) @ lg
            g = dl @ x.T
            h = mh @ x.T @ ns.divergence(g) @ x @ mh
            halves[j % 2] += h / (nd / 2)
            tr2_all.append(np.trace(h @ h))
            tr_all.append(np.trace(h))
            if ix < 3:
                f = ns.ns_matrix(g, eps=0.0)
                st += mh @ x.T @ (f.T @ g) @ np.linalg.pinv(a) @ x @ mh / nd
        eh_all += (halves[0] + halves[1]) / 2 / nx
        cond_sq.append(np.trace(halves[0] @ halves[1]))
        if ix < 3:
            ehx = (halves[0] + halves[1]) / 2
            stein_err.append(abs(np.trace(st) - np.trace(ehx)) / np.trace(ehx))
    mu = np.trace(eh_all)
    nu = np.mean(tr2_all)
    t0 = np.trace(eh_all @ eh_all)
    cx = np.mean(cond_sq)
    v, vx, vd = nu - t0, cx - t0, nu - cx
    print(f"{(m, n, k, b, rho, ac)}: RoE {k * nu / mu ** 2:.3f}, mean-only {k * t0 / mu ** 2:.3f}, "
          f"with E[H|X] fluctuation {k * cx / mu ** 2:.3f}; V_X/V = {vx / v:.3f}, V_D/V = {vd / v:.3f} "
          f"(se of cx ~ {np.std(cond_sq) / math.sqrt(nx) / v:.3f} V)", flush=True)
    check(f"conditional Stein E[tr H | X] = E[tr(X^T F^T G A^-1 X) | X] at {(m, n, k, b, rho, ac)} (3 X, {nd} Delta)",
          max(stein_err) < 0.06, f"max rel diff {max(stein_err):.3f} (MC noise ~ 1/sqrt({nd}))")
print("FAILS:", fails)

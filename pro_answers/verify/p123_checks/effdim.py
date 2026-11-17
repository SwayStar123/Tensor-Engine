"""Answer (8.1)-(8.2): Var ||G||_F^2 / (E ||G||_F^2)^2 with non-flat R, C and block-form Gamma, S; control drops the
1/(r_R r_C r_L) term."""
import math
import numpy as np

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def sqrtm(a):
    w, v = np.linalg.eigh(a)
    return v @ np.diag(np.sqrt(np.clip(w, 0, None))) @ v.T


def r_(a):
    return np.trace(a) ** 2 / np.trace(a @ a)


def block(bsz, e, f):
    return np.kron(np.eye(bsz), e) + np.kron(np.ones((bsz, bsz)), f)


rng = np.random.default_rng(81)
for (m, n, bsz, t, rho_in, across) in [(6, 5, 3, 2, 0.5, 0.3), (4, 7, 4, 3, 0.8, 0.9), (10, 10, 2, 5, 0.2, 0.0)]:
    k = bsz * t
    R = np.diag(rng.uniform(0.1, 3, m))
    C = np.diag(rng.uniform(0.1, 3, n)) + 0.3
    eg = rho_in + (1 - rho_in) * np.eye(t)
    Gam = block(bsz, eg, across * 0.5 * np.ones((t, t)))
    es = 0.5 * eg + 0.5 * np.eye(t)
    S = block(bsz, es, across * np.ones((t, t)))
    rh, ch, gh, sh = sqrtm(R), sqrtm(C), sqrtm(Gam), sqrtm(S)
    L = gh @ S @ gh
    pred = 2 * (1 / (r_(R) * r_(C)) + 1 / (r_(R) * r_(L)) + 1 / (r_(C) * r_(L)) + 1 / (r_(R) * r_(C) * r_(L)))
    ctrl = pred - 2 / (r_(R) * r_(C) * r_(L))
    reps, f2 = 400_000, []
    for i in range(0, reps, 20000):
        z1 = rng.standard_normal((20000, m, k))
        z2 = rng.standard_normal((20000, n, k))
        g = rh @ z1 @ gh @ (ch @ z2 @ sh).transpose(0, 2, 1)
        f2.append((g ** 2).sum((1, 2)))
    f2 = np.concatenate(f2)
    mean = np.trace(R) * np.trace(C) * np.trace(L)
    v = f2.var() / f2.mean() ** 2
    batches = [b.var() / b.mean() ** 2 for b in np.split(f2, 40)]
    se = np.std(batches) / math.sqrt(40)
    check(f"(8.1) relative Var ||G||^2 at m={m}, n={n}, B={bsz}, T={t}", abs(v - pred) < 4 * se and
          abs(f2.mean() / mean - 1) < 0.01, f"MC {v:.5f} ± {se:.5f} (40 batch means) vs {pred:.5f}; control {ctrl:.5f}; "
          f"E||G||^2 {f2.mean():.3f} vs {mean:.3f}")
    # (8.2) block reduction of r_L
    p1 = np.ones((bsz, bsz)) / bsz
    l0 = sqrtm(eg) @ es @ sqrtm(eg)
    ge1, se1 = eg + bsz * across * 0.5 * np.ones((t, t)), es + bsz * across * np.ones((t, t))
    l1 = sqrtm(ge1) @ se1 @ sqrtm(ge1)
    rl = ((bsz - 1) * np.trace(l0) + np.trace(l1)) ** 2 / ((bsz - 1) * np.trace(l0 @ l0) + np.trace(l1 @ l1))
    check("(8.2) r_L block formula", abs(rl - r_(L)) < 1e-9 * r_(L), f"{rl:.6f} vs {r_(L):.6f}")
print("FAILS:", fails)

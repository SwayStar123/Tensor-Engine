"""Part A at the demo shape (B*S = 262,144) from declared tables only: unigram p, per-token beta, and the cross-token
target-collision block K_uv (u, v among the m most frequent inputs); tokens beyond m are independent Poissonised
diagonal coordinates (own signal c^2 (beta - 1/V) kept, cross-token signal dropped).
usage: python a_real.py m [ndraw]   (ndraw > 0: head counts sampled Poisson instead of c = P p)"""
import sys, math, time
import numpy as np
from lap import integrate, poisson_tail, default_grid
D = '<scratch>/work/DATA/'
V, P = 50304, 262144
p = np.load(D + 'unigram.npy'); beta = np.load(D + 'beta.npy')
z = np.load('K_head.npz'); order = z['order']
m = int(sys.argv[1]); ndraw = int(sys.argv[2]) if len(sys.argv) > 2 else 0
t0 = time.time()

def evaluate(m, c_head, label, kt_scale=1.0, drop_global=False):
    head = order[:m]
    tail = np.setdiff1d(np.nonzero(p > 0)[0], head)
    bt = np.nan_to_num(beta[tail], nan=1.0)
    sig = lambda cs, idx: cs ** 2 * np.maximum(bt[idx][:, None] - 1 / V, 0) + cs * (1 - bt[idx][:, None])
    if m:
        Kt = z['K'][:m, :m].astype(np.float64) - 1 / V
        Sig = c_head[:, None] * Kt * c_head[None, :]
        Sig[np.diag_indices(m)] += c_head * (1 - beta[head])
        lam, U = np.linalg.eigh(Sig)
        lam = np.maximum(lam, 0)
        a = lam * ((U * U).T @ c_head)
        EN, ED = float((c_head * np.diag(Sig)).sum()), float(np.trace(Sig))
        END = EN * ED + 2 * float((c_head[:, None] * Sig ** 2).sum())
        del U, Sig
    else:
        lam, a = np.array([1e-30]), np.array([0.0])
        EN = ED = END = float('nan')
    tr = lam.sum() + P * P * 2.5e-4
    t = default_grid(tr, 1.0, 700)
    t = t[t < 50.0]
    logF, T = poisson_tail(t, P * p[tail], sig)
    val = integrate(lam, a, logF, T, grid=t) / P
    print(f"{label:34s} m={m:5d}: 1/P_eff {val:.6f}  P_eff {1/val:8.3f}  h {math.pi/(2*val)-1:7.2f}   [{time.time()-t0:.0f}s]", flush=True)
    return val, EN, ED, END, lam

if ndraw == 0:
    if m == 0:
        evaluate(0, None, "diagonal only (T1's closure)")
    else:
        val, EN, ED, END, lam = evaluate(m, P * p[order[:m]], "table form, c = P p head")
        print(f"   head-block scalars: roe {EN/(P*ED):.6f} (P_eff {P*ED/EN:.2f});  C-S bound 1/P_eff >= {EN**2/(P*END):.6f} (P_eff <= {P*END/EN**2:.2f});"
              f"  1/P_eff <= p_max = {p.max():.5f} (P_eff >= {1/p.max():.2f})")
        print(f"   top eigenvalues of Sig / trace: {np.sort(lam)[::-1][:6] / lam.sum()}")
        # P -> inf limit on the head block (+ tail own-signal diagonal)
        Kt = z['K'][:m, :m].astype(np.float64) - 1 / V
        ph = p[order[:m]]
        Sg = ph[:, None] * Kt * ph[None, :]
        l2, U2 = np.linalg.eigh(Sg)
        l2 = np.maximum(l2, 0)
        a2 = l2 * ((U2 * U2).T @ ph)
        tail = np.setdiff1d(np.nonzero(p > 0)[0], order[:m])
        lt = p[tail] ** 2 * np.maximum(np.nan_to_num(beta[tail], nan=1.0) - 1 / V, 0)
        lim = integrate(np.concatenate([l2, lt]), np.concatenate([a2, lt * p[tail]]), points=1200)
        g = np.maximum(np.nan_to_num(beta, nan=1.0) - 1 / V, 0)
        print(f"   P -> inf limit: 1/P_eff {lim:.6f}  P_eff {1/lim:.3f};  roe b3c/b2c: P_eff {(p**2*g).sum()/(p**3*g).sum():.3f}")
else:
    rng = np.random.default_rng(100 + m)
    vals = [evaluate(m, np.maximum(rng.poisson(P * p[order[:m]]).astype(float), 1e-9), f"table form, sampled head counts #{i}")[0] for i in range(ndraw)]
    print(f"   mean {np.mean(vals):.6f} +- {np.std(vals, ddof=1)/math.sqrt(ndraw):.6f}  P_eff {1/np.mean(vals):.3f}")

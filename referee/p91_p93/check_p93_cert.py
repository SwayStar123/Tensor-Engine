"""P93's certificate at m = n in {64, 256}: a positive case (random Gaussian F, k = 31; and Theorem 15's rank-one row
family), the rank-2 counterexample of Theorem 14 and the quaternion subspace, both embedded in the corner. Zero damping,
exact ray estimator Y = c_k1 H_0(F w) (16). Reports the non-certified estimate, the certified error delta at the run's N
under each variance option, the N each option needs, the Lanczos steps (44), and the certificate's verdict."""
import sys
import time
import numpy as np
from math import sqrt
from cert93 import Sample, spectrum, ck1, bernstein_rho, bernstein_N, lanczos_steps, lanczos_min, L93

n = int(sys.argv[1])
N = int(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 120
rng = np.random.default_rng(931 + n)
d = n * n
eta_m = eta_v = eta_L = 1e-6


def embed(mats):
    out = []
    for M in mats:
        Z = np.zeros((n, n))
        Z[: M.shape[0], : M.shape[1]] = M
        out.append(Z.ravel())
    return np.stack(out, axis=1)


def qmat(x):
    a, b, c, e = x
    return np.array([[a, -b, -c, -e], [b, a, -e, c], [c, e, a, -b], [e, -c, b, a]])


R2 = np.array([[0., -1], [1, 0]])
Jm = np.kron(np.eye(2), R2)
cases = {"positive: Gaussian F, k=31": rng.standard_normal((d, 31)),
         "positive: rows E_1j, k=31": embed([np.eye(1, 31, j) for j in range(31)]),
         "rank-2 (Thm 14)": embed([np.eye(4) / 2, Jm / 2]),
         "quaternion k=4": embed([qmat(x) / 2 for x in np.eye(4)])}
only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
for name, F in cases.items():
    if only and not any(o in name for o in only):
        continue
    t0 = time.time()
    k = F.shape[1]
    Qb = np.linalg.qr(F)[0]
    sig = np.linalg.svd(F, compute_uv=False)[-1]
    rms = np.sqrt((F ** 2).sum())
    w = rng.standard_normal((N + 50, k))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    smps = [Sample((F @ x).reshape(n, n)) for x in w[:N]]
    pil = [Sample((F @ x).reshape(n, n)) for x in w[N:]]
    c = ck1(k)
    Mhat = lambda x: c * sum(s(x.reshape(n, n)) for s in smps).ravel() / N
    # blocks
    MQ = np.stack([Mhat(Qb[:, j]) for j in range(k)], axis=1)
    Ah = Qb.T @ MQ
    Ah = (Ah + Ah.T) / 2
    Ch = MQ - Qb @ (Qb.T @ MQ)
    lam_est, h = lanczos_min(Mhat, d, steps, rng)                          # non-certified estimate of lambda_min(M)
    # certified ingredients
    B = L93 * c / sig                                                   # (17)
    norms = [np.abs(spectrum(s)).max() * c for s in smps]
    sp = [spectrum(s) * c for s in pil[:10]]
    cc = np.median([(x.max() + x.min()) / 2 for x in sp])               # pilot centre, chosen on separate samples
    Wbar = np.mean([np.abs(spectrum(s) * c - cc).max() ** 2 for s in pil[10:]])
    D = (B + abs(cc)) ** 2
    bv = D * np.log(1 / eta_v) / 40
    v_pilot = (sqrt(bv / 2) + sqrt(Wbar + 5 * bv / 6)) ** 2            # (37), 40 pilot draws
    v_oracle = Wbar                                                     # what (37) tends to with infinite pilots
    v_det = B ** 2
    out = [f"{name} at {n}x{n} (d={d}), N={N}: sigma_min(F)={sig:.3g}, rms={rms:.3g}",
           f"  estimate lambda_min(sym J)*rms = {lam_est * rms:+.3f};  lambda_min(A_hat)*rms = {np.linalg.eigvalsh(Ah)[0] * rms:+.3f}",
           f"  B_ray*rms = {B * rms:.3g} (observed max ||Y|| * rms = {max(norms) * rms:.3g})"]
    margin = max(lam_est, 0)
    for lab, v in (("v_det=B^2", v_det), ("v_pilot (37)", v_pilot), ("E||Y-cI||^2 (oracle)", v_oracle)):
        rho = bernstein_rho(v, B, N, d, eta_m)
        need = bernstein_N(v, B, margin / 2, d, eta_m) if margin > 0 else float("inf")
        out.append(f"  {lab:>22}: v*rms^2={v * rms * rms:.3g}; delta=rho at N: {rho * rms:.3g} (rms units); "
                   f"N for rho <= margin/2: {need:.3g}")
    rho = bernstein_rho(v_pilot, B, N, d, eta_m)
    ok_A = np.linalg.eigvalsh(Ah - rho * np.eye(k))[0] > 0
    out.append(f"  certificate at this N: A_delta > 0? {ok_A}  -> {'continue to Schur' if ok_A else 'INCONCLUSIVE'}")
    if margin > 0:
        M0 = np.mean(norms) + rho + 0                                   # (49) lower part, optimistic
        e = margin / 2
        out.append(f"  Lanczos steps (44) for e = margin/2 with M0 >= {M0 * rms:.3g}: {lanczos_steps(M0, e, d - k, eta_L)}")
    # negative witness (step 6): <h, M_hat h> + delta < 0 with the estimated eigenvector
    out.append(f"  negative witness <h,M h>+delta = {(lam_est + rho) * rms:+.3g} (fires iff < 0)")
    out.append(f"  ({time.time() - t0:.0f} s)")
    print("\n".join(out), flush=True)

"""Convert per-entry eta_ts into the tube norm and test the recurrence e_{l+1} = d + (j+z) e + h e^2/2.
Needs tube_eta_T{8,16,32}_L0_th1.npz (tube_eta.py)."""
import math
import numpy as np
from common import check, summary
from headlaw import cov_C, closure

d, r, rho = 8, 0.01, 0.01
COEF = math.sqrt(d * (1 + d * rho ** 2)) / (1 - r ** 2) * math.exp(d * rho ** 2 / (2 * (1 - r ** 2)))     # 2.831
print(f"8.3 derivative coefficient (small radius) {COEF:.4f}")
print("\n=== lambda_min of the centre C (layer 0) and along the closure trajectory ===")
for T in (8, 32, 256):
    print(f"  T={T}: lambda_min(C_0) = {np.linalg.eigvalsh(cov_C(T))[0]:.4f}")
Cl = cov_C(8)
lam_l = []
for l in range(4):
    lam_l.append(np.linalg.eigvalsh(Cl)[0])
    Cl = Cl + 0.25 * closure(Cl, 1.0)
print(f"  T=8 along closure trajectory l=0..3: {[f'{x:.4f}' for x in lam_l]}")

data = {}
for T in (8, 16, 32, 64):
    try:
        z = np.load(f"tube_eta_T{T}_L0_th1.npz"); data[T] = z
    except Exception as e:
        print(f"  (missing T={T}: {e})")
print("\n=== eta growth with T (entries with eta>0) ===")
rms = {}
for T, z in data.items():
    eta = z["eta"]; eta = eta[eta > 1e-12]
    rms[T] = float(np.sqrt((eta ** 2).mean()))
    iu = z["iu"]
    nzm = z["eta"] > 1e-12
    off = nzm & (iu[0] != iu[1])
    print(f"  T={T}: N={int(z['NP'])} pairs; eta max {eta.max():.3e}, median {np.median(eta):.3e}, rms {rms[T]:.3e}; "
          f"sqrt(sum_{{t>=s}} eta^2) {np.sqrt((eta ** 2).sum()):.3e}; sqrt(sum_full eta^2) {np.sqrt(2 * (z['eta'][off] ** 2).sum() + (z['eta'][nzm & ~off] ** 2).sum()):.3e}; "
          f"max se_rel {z['rel_se'][nzm].max():.3f}; diag-rms {np.sqrt((z['eta'][nzm & ~off] ** 2).mean()):.2e}, offdiag-rms {np.sqrt((z['eta'][off] ** 2).mean()):.2e}")
Ts = sorted(rms)
if len(Ts) >= 2:
    p = np.polyfit(np.log(Ts), np.log([rms[t] for t in Ts]), 1)
    print(f"  fit eta_rms ~ T^{p[0]:.2f} (log-log over T={Ts}); eta_rms(T) = {math.exp(p[1]):.2e} T^{p[0]:.2f}")
else:
    p = None

al2 = 0.25
print("\n=== aggregated entrywise-derivative bound z_l (F->F, relative-to-absolute via 1/lambda_min) ===")
z8 = None
if 8 in data:
    z = data[8]; eta = z["eta"]; iu = z["iu"]
    full2 = 2 * (eta[iu[0] != iu[1]] ** 2).sum() + (eta[iu[0] == iu[1]] ** 2).sum()
    for lam, lab in ((np.linalg.eigvalsh(cov_C(8))[0], "layer-0 centre"),):
        z8 = al2 * COEF * math.sqrt(full2) / lam
        print(f"  T=8 ({lab}): z <= alpha^2 * {COEF:.3f} * sqrt(sum_full eta^2) / lambda_min = {z8:.4e}   (lambda_min {lam:.3f})")
    try:
        z3 = np.load("tube_eta_T8_L3_th1.npz"); eta3 = z3["eta"]; i3 = z3["iu"]
        f2 = 2 * (eta3[i3[0] != i3[1]] ** 2).sum() + (eta3[i3[0] == i3[1]] ** 2).sum()
        zl3 = al2 * COEF * math.sqrt(f2) / lam_l[3]
        print(f"  T=8 layer-3 centre: eta max {eta3.max():.3e}, rms(nonzero) {np.sqrt((eta3[eta3 > 1e-12] ** 2).mean()):.3e}; z <= {zl3:.4e}")
    except Exception as e:
        print("  (no layer-3 file)", e)
    print(f"  measured ||D(F-F_closure)|| (P127 referee, finite differences) 1.0e-4..3.1e-4; j = 1.20..1.30; d_l = 1.8e-4..4.4e-4; tube r_L = 1.73e-3")
    # recurrence at toy with and without z
    j = [1.3016, 1.2587, 1.2271, 1.2027]; H = [0.071, 0.046, 0.037, 0.033]; dl = [4.378e-4, 3.1e-4, 2.311e-4, 1.788e-4]
    for lab, zz in (("z=0 (defect-only)", 0.0), ("z = measured 3e-4", 3e-4), ("z = certified-by-eta bound", z8)):
        e = 0.0
        for l in range(4):
            e = dl[l] + (j[l] + zz) * e + 0.5 * H[l] * e * e
        print(f"   toy recurrence with {lab}: r_L = {e:.4e}")
HSW, HSX = {}, {}
for T, z in data.items():
    eta, iu = z["eta"], z["iu"]
    HSW[T] = math.sqrt(2 * (eta[iu[0] != iu[1]] ** 2).sum() + (eta[iu[0] == iu[1]] ** 2).sum())
for T in (8, 16, 32, 64):
    try:
        zc = np.load(f"tube_cross_T{T}.npz"); HSX[T] = float(np.sqrt((zc["eta"] ** 2).sum()))
    except Exception:
        pass
print("\n=== Hilbert-Schmidt aggregates HS_W(T) = sqrt(sum_full eta^2) (within sequence) and HS_X(T) (one cross-sequence block, independent heads) ===")
for T in sorted(HSW):
    print(f"  T={T}: HS_W {HSW[T]:.3e}" + (f", HS_X {HSX[T]:.3e}" if T in HSX else ""))
Tw = sorted(HSW)
pw = np.polyfit(np.log(Tw), np.log([HSW[t] for t in Tw]), 1)
print(f"  fit HS_W ~ T^{pw[0]:.2f}")
if len(HSX) >= 2:
    Tx = sorted(HSX); px = np.polyfit(np.log(Tx), np.log([HSX[t] for t in Tx]), 1); print(f"  fit HS_X ~ T^{px[0]:.2f}")
print("\n=== extrapolation: z = alpha^2 * COEF * sqrt(B HS_W^2 + B(B-1) HS_X^2) / lambda_min (lambda_min >= 0.5) ===")
for lab, B, T, nblk, al2_ in (("toy", 1, 8, 4, 0.25), ("tiny", 4, 32, 4, 0.25), ("demo", 2, 256, 12, 1 / 12)):
    hw = HSW[T] if T in HSW else math.exp(pw[1]) * T ** pw[0]
    hx = HSX[T] if T in HSX else math.exp(px[1]) * T ** px[0]
    HS = math.sqrt(B * hw ** 2 + B * (B - 1) * hx ** 2)
    zz = al2_ * COEF * HS / 0.5
    meas = "measured" if T in HSW else "extrapolated by power law"
    print(f"  {lab}: B={B}, T={T}, M={B * T}, alpha^2={al2_:.3f}: HS_W {hw:.2e} ({meas}), HS_X {hx:.2e} -> z ~ {zz:.4f}; z/j(1.3) = {zz / 1.3:.4f}; amplification (1.3+z)/1.3 per block, ^{nblk} blocks = {((1.3 + zz) / 1.3) ** nblk:.4f}")
summary()

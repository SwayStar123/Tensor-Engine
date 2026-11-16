"""Refit of the §9 coefficients over m >= 32 (minimal_sign.log and minimal_sign_ext.log): c + d/m, weighted."""
import re
import numpy as np

GAM, C0 = np.sqrt(2 / np.pi), 2.0
pts = {}
for line in open("logs/minimal_sign.log"):
    m = re.match(r"\s+K=(\d+) m=\s*(\d+) N=\d+: m\(A/Ainf-1\) = (\S+) ± (\S+) .*m\(B/Binf-1\) = (\S+) ± (\S+)", line)
    if m:
        pts.setdefault(int(m[1]), []).append([float(x) for x in m.groups()[1:]])
for line in open("logs/minimal_sign_ext.log"):
    m = re.match(r"K=(\d+) m=(\d+) N=\d+ seed=\d+: mA (\S+) (\S+) mB (\S+) (\S+)", line)
    if m:
        pts.setdefault(int(m[1]), []).append([float(x) for x in m.groups()[1:]])
nf = 0
for K, rows in sorted(pts.items()):
    R = np.array([r for r in rows if r[0] >= 32])
    for col, tag, pred in ((1, "A", C0 * (K - 2) / (2 * K * (K - 1))),
                           (3, "B", np.pi / 2 * (K - 1) - 1 + C0 * (K - 3) / (K * (K - 1)))):
        X = np.stack([np.ones(len(R)), 1 / R[:, 0]], 1)
        wt = 1 / R[:, col + 1] ** 2
        cov = np.linalg.inv(X.T @ (X * wt[:, None]))
        beta = cov @ X.T @ (wt * R[:, col])
        chi2 = (wt * (R[:, col] - X @ beta) ** 2).sum()
        z = (beta[0] - pred) / np.sqrt(cov[0, 0])
        ok = abs(z) < 3 and chi2 < 3 * max(1, len(R) - 2) + 3
        nf += not ok
        print(f"{'PASS' if ok else 'FAIL'}  (9.{1 if tag == 'A' else 2}) K={K}, m in {R[:, 0].astype(int).tolist()}: "
              f"c = {beta[0]:.4f} ± {np.sqrt(cov[0, 0]):.4f} vs {pred:.4f} (z {z:.2f}), chi2 {chi2:.1f}/{len(R) - 2}")
        if tag == "B" and K != 3:
            zz = (beta[0] - (np.pi / 2 * (K - 1) - 1)) / np.sqrt(cov[0, 0])
            ok = abs(zz) > 3
            nf += not ok
            print(f"{'PASS' if ok else 'FAIL'}  control K={K}: zero-logit-only coefficient rejected (z {zz:.1f})")
print(f"minimal_sign_fit.py: {nf} FAIL")

"""Answer (9)-(13): anisotropic deterministic equivalents of Phi = E[F^T G | X] and of D-bar = E[D | X] (= E[F^T R^-1 G] A^-1
by (2)) for NS5 on G = R^1/2 Z A^1/2 (m x n, fixed diagonal A and R), by real-axis Stieltjes inversion of (9)-(10) at
eta = 1e-4 lam_max (an eta ladder). Compared per A-eigendirection with MC. Control: (13) without b (D-bar read as Phi A^-1, the R = I form)."""
import math
import sys
import numpy as np
import ns

rng = np.random.default_rng(1244)
FAILS = 0


def check(name, ok, msg):
    global FAILS
    FAILS += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name + ": " + msg)


def h(x):
    r = np.sqrt(x)
    return ns.p(r) / r


def solve(a, r, m, lam, eta_final):
    """(9) on the real grid lam + i eta, by an eta ladder (each level warm-started, damped fixed point); Pi and b (10)."""
    d = np.full(lam.shape, 0.0 + 1j)
    dt = np.full(lam.shape, 0.0 + 1j)
    for eta in np.geomspace(lam.max(), eta_final, 12):
        z = lam + 1j * eta
        for it in range(4000):
            Pi = -1.0 / (z[:, None] * (1 + dt[:, None] * a[None, :]))
            Pt = -1.0 / (z[:, None] * (1 + d[:, None] * r[None, :]))
            dn = (Pi * a).sum(1) / m
            dtn = (Pt * r).sum(1) / m
            err = max(np.abs(dn - d).max(), np.abs(dtn - dt).max())
            d, dt = 0.5 * d + 0.5 * dn, 0.5 * dt + 0.5 * dtn
            if err < 1e-12:
                break
    b = (1.0 / (1 + d[:, None] * r[None, :])).sum(1) / m
    return Pi, b, err


def de(a, r, m):
    tau = r.sum() * a.sum() / m
    g = np.sqrt(r)[:, None] * rng.standard_normal((m, a.size)) * np.sqrt(a)[None, :]
    lam_max = 2.5 * np.linalg.eigvalsh(g.T @ g / m).max()      # a sample's top eigenvalue, with margin (the outlier fluctuates)
    lam = np.linspace(1e-6 * lam_max, lam_max, 30001)
    Pi, b, err = solve(a, r, m, lam, 1.5e-4 * lam_max)       # grid step ~ eta / 4.5
    dl = lam[1] - lam[0]
    x = lam / tau
    keep = x < 1.25                                          # p = q^5 is the executed map only on its range
    w = np.where(keep, math.sqrt(m / tau) * h(np.where(keep, x, 0.5)), 0.0)
    dens = Pi.imag / math.pi
    mass = dens.sum(0) * dl
    beyond = (dens[~keep].sum(0) * dl).max() if (~keep).any() else 0.0
    print(f"     solve residual {err:.1e}; lam_max / tau = {lam_max / tau:.3f}; max mass beyond x = 1.25: {beyond:.1e}")
    phi = (w * lam)[:, None] * dens
    dbar = w[:, None] * (b[:, None] * Pi).imag / math.pi
    return phi.sum(0) * dl, dbar.sum(0) * dl, mass


def mc(a, r, m, N, chunk=2000):
    n = a.size
    phi = np.zeros(n)
    phi2 = np.zeros(n)
    dr = np.zeros(n)
    for _ in range(N // chunk):
        G = np.sqrt(r)[None, :, None] * rng.standard_normal((chunk, m, n)) * np.sqrt(a)[None, None, :]
        u, s, vt = np.linalg.svd(G, full_matrices=False)
        t = s / np.linalg.norm(s, axis=1, keepdims=True)
        F = u @ (ns.p(t)[:, :, None] * vt)
        x = np.einsum("bki,bki->bi", F, G)                       # diag of F^T G
        y = np.einsum("bki,k,bki->bi", F, 1 / r, G)              # diag of F^T R^-1 G
        phi += x.sum(0)
        phi2 += (x ** 2).sum(0)
        dr += y.sum(0)
    phi, dr = phi / N, dr / N
    se = np.sqrt(phi2 / N - phi ** 2) / math.sqrt(N)
    return phi, dr / a, se


CASES = [("64x48 R spike .5", 64, 48, 0.5), ("128x96 R spike .5", 128, 96, 0.5), ("128x96 R flat", 128, 96, 0.0)]
# argv: indices of CASES to run (default all); each case is minutes (the eta ladder on 30001 nodes)
for name, m, n, spike in [CASES[int(i)] for i in sys.argv[1:]] or CASES:
    a = np.sort(np.exp(rng.uniform(-1.5, 1.5, n)))[::-1]
    a *= n / a.sum()
    r = np.ones(m) if spike == 0 else np.full(m, (1 - spike) * m / (m - 1))
    if spike:
        r[0] = spike * m
    assert np.isclose(r.sum(), m)
    phi_de, dbar_de, mass = de(a, r, m)
    phi_mc, dbar_mc, se = mc(a, r, m, 20000 if m <= 128 else 6000)
    e_phi = np.abs(phi_de / phi_mc - 1)
    e_d = np.abs(dbar_de / dbar_mc - 1)
    ctrl = np.abs((phi_de / a) / dbar_mc - 1)
    print(f"  {name}: mass on [0, lam_max] min {mass.min():.4f}; Phi rel err max {e_phi.max():.4f} median {np.median(e_phi):.4f}"
          f" (MC rel SE {np.max(se / phi_mc):.4f}); D-bar rel err max {e_d.max():.4f} median {np.median(e_d):.4f};"
          f" control Phi A^-1 for D-bar: max {ctrl.max():.4f}")
    print(f"     tr: Phi DE {phi_de.sum():.3f} MC {phi_mc.sum():.3f}; D-bar DE {dbar_de.sum():.3f} MC {dbar_mc.sum():.3f}")
    check(f"(12) {name}", e_phi.max() < 0.03, f"max rel err {e_phi.max():.4f}")
    check(f"(13) {name}", e_d.max() < 0.03, f"max rel err {e_d.max():.4f}")
    if spike:
        check(f"control fires {name}", ctrl.max() > 3 * e_d.max(), f"{ctrl.max():.4f} vs {e_d.max():.4f}")
print(f"FAILS: {FAILS}")

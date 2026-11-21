"""S3/S4: finite-n runs, B = 1, probe = train, sign steps. Measured on whole writes only (no noise/drift split):
J, makeup^2 = Q/q0 at every time, read efficiency e_out, premises M1 (makeup after step 1), M2 (output at T),
and the init-map cross term xa/aa (2 off(xi, a) / off(a, a))."""
import sys, numpy as np
from sim import simulate, gram_stats, off, tr
def measures(o):
    L, n, c = o["L"], o["n"], o["c"]
    r = o["r"].astype(np.float64); h1 = o["h1"]
    Rh = (r @ r) / n; s1 = np.sqrt((h1 @ h1) / n)
    U = o["U"]                      # U_l / c at the terminal time
    D = c * c * tr(U); Q = c * c * (tr(U) + off(U)); J = Q / D
    F, S = o["fin"]["F"], o["fin"]["S"]
    Fabl = (r @ h1) / (n * s1)
    proj = F * S - Fabl * s1                       # <r, sum_l U_l> / n  (exact identity)
    proj_direct = c * (U @ r).sum() / n
    dbar = np.sqrt(tr(U) / L)
    e_out = abs(proj) / (np.sqrt(Rh) * c * L * dbar)
    mk = [c * c * (lambda G: (G.sum(0) ** 2).sum() / n)(np.array(h["g"], dtype=np.float64)) / s1 ** 2 for h in o["hist"]] + [Q / s1 ** 2]
    xi = o["xi"]; a = U - xi
    phi = abs(F - Fabl) / np.sqrt(Rh)
    return dict(J=J, rho=(J - 1) / (L - 1), mk2=mk, e_out=e_out, LB=L * e_out ** 2, F=[h["F"] for h in o["hist"]] + [F],
                chi=[float(np.sign(h["chi"][0])) for h in o["hist"]], ident=abs(proj - proj_direct), dbar=dbar,
                xa_aa=2 * off(xi, a) / off(a), S=S, phi=phi, floorQ=s1 ** 2 * (phi / (1 + phi)) ** 2, Q=Q)
if __name__ == "__main__":
    n = int(sys.argv[1]); mode = sys.argv[2]
    Ls = [int(x) for x in sys.argv[3].split(",")]
    for y in (1.0, 0.1):
        for T in (1, 2, 5):
            for L in Ls:
                c = (1.0 * L ** -0.5) if mode == "half" else 2.0 / L
                ms = [measures(simulate(n, L, c, .5, .7, T, np.full((T, 1), y), seed=sd, rec=False)) for sd in range(3)]
                f = lambda k, fm="{:.3f}": " ".join(fm.format(m[k]) for m in ms)
                print(f"{mode} y={y} T={T} L={L}: J {f('J')} | rho {f('rho','{:.4f}')} | L*e_out^2 {f('LB')} | e_out {f('e_out')} | makeup2_T {' '.join('%.2f'%m['mk2'][-1] for m in ms)} "
                      f"| makeup2_1 {' '.join('%.2f'%m['mk2'][min(1,T)] for m in ms)} | F_t(seed0) {' '.join('%+.2f'%x for x in ms[0]['F'])} chi {''.join('+' if x>0 else '-' for x in ms[0]['chi'])} "
                      f"| xa/aa {f('xa_aa','{:+.3f}')} | Q {f('Q')} >= floor {f('floorQ')} | dbar {f('dbar')} | id {max(m['ident'] for m in ms):.1e}", flush=True)

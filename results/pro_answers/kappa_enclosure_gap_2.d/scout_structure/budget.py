"""Error budget of the a_out radius of pattern (15, 0) by source, as a function of the kernel sample count N, on the
trajectory of traj_grad.py (traj.pt). Propagation = run_pattern.py's interval recursion (normaliser box, Z of
Lemma A3 at the mean, SwiGLU slope, final quotient interval), with common random numbers in Z (fixed rho per layer)
so that per-source runs add up. Compares with the scalar (mean-value-form) confidence radius of g_l . Y.
Run from the repo root: python3 results/pro_answers/kappa_enclosure_gap_2.d/scout_structure/budget.py"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../..")))
import ld
from traj_grad import targets  # noqa: E402  (module guard below)

torch.set_num_threads(1)
P, T = ld.P, ld.T
NJ = 10
LOG = math.log(2 * 20000 / 1e-3)          # run_pattern.py: entrywise union over <= 2e4 two-sided intervals
LOG1 = math.log(2 * 8 / 1e-3)             # one scalar per layer, two sides, 4 layers, total 1e-3
N_REF = 400000
S = torch.load(os.path.join(HERE, "traj.pt"), weights_only=False)
traj, k8 = S["traj"], S["k8"]
TG = targets(torch.Generator().manual_seed(7), 200)
WITHIN = torch.zeros(T, T, dtype=torch.bool)
WITHIN[:P, :P] = WITHIN[P:, P:] = True


def radius_parts(l, n):
    """(variance term, range term) of the Maurer-Pontil radius at layer l with n groups (entrywise, clipped at W)."""
    v, w = traj[l]["var"], traj[l]["W"]
    rv = (2 * v * LOG / n).sqrt()
    rr = 7 * w * LOG / (3 * (n - 1))
    return rv, rr


def final_radius(e8):
    kt_r = ld.normalise_radii(k8, e8)
    kt = ld.normalise(k8)
    ss, hs, e_ss, e_hs = kt[:P, :P], kt[P:, :P], kt_r[:P, :P], kt_r[P:, :P]
    c0, tot = math.sqrt(2 / math.pi), 0.0
    for ell, wts in TG:
        num, num_r = hs @ ell, e_hs @ ell.abs()
        var_ = (ell * (ss @ ell)).sum(0)
        dv = (ell.abs() * (e_ss @ ell.abs())).sum(0)
        lo, hi = num - num_r, num + num_r
        y_lo, y_hi = (var_ + dv).rsqrt(), (var_ - dv).rsqrt()
        rho = num / var_.sqrt()
        r = torch.maximum(torch.maximum(hi * y_lo, hi * y_hi) - rho, rho - torch.minimum(lo * y_lo, lo * y_hi))
        tot += (c0 * (r[:, :-1] + r[:, -1:]) @ wts.abs()).mean().item()
    return tot / len(TG)


def propagate(src, rhos=None, cover=False):
    """Final a_out radius when the radius sources src[l] (64 x 64) are added at attention layer l."""
    e_acc = torch.zeros(T, T, dtype=torch.float64)
    used, thetas = [], []
    for l in range(4):
        st = traj[l]
        if l and e_acc.abs().max() > 0:
            e = ld.normalise_radii(st["kpre"], e_acc)
            rho = rhos[l] if rhos else e.max().item()
            z = ld.lipschitz_bound(st["c"], e, rho, NJ, torch.Generator().manual_seed(100 + l))[0]
            if cover:
                a = e.norm().item() / torch.linalg.eigvalsh(st["c"])[0].item()
                th = math.sqrt(math.expm1(160 * a * a / (1 - a * a))) if a < 1 else math.inf
                thetas.append(th)
                z = z * (1 + th)          # sqrt(E Z^2) / E Z = 1.005-1.008 in the reference log: E Z stands in
            used.append(rho)
            e_acc = e_acc + z
        else:
            used.append(0.0)
        if l in src:
            e_acc = e_acc + src[l]
        ec = ld.normalise_radii(st["kmid"], e_acc)
        e_acc = e_acc + ld.gprime_majorant((ld.normalise(st["kmid"]).abs() + ec).clamp_max(1)) * ec
    return final_radius(e_acc), used, thetas


def main():
    t0 = time.time()
    full = {l: sum(radius_parts(l, N_REF)) for l in range(4)}
    for l in full:
        full[l] = torch.minimum(full[l], traj[l]["W"])
    tot, rhos, _ = propagate(full)
    print(f"all sources, N = {N_REF}, no coverage: a_out radius {tot:.4e}  (reference log, z + 3 se: 5.77e-5);"
          f" rho per layer {['%.2e' % r for r in rhos]}  [{time.time() - t0:.0f} s]")
    parts = {}
    for l in range(4):
        rv, rr = radius_parts(l, N_REF)
        for kind, r in (("var", rv), ("range", rr)):
            for blk, m in (("within", WITHIN), ("cross", ~WITHIN)):
                parts[(l, kind, blk)] = propagate({l: r * m}, rhos)[0]
    s = sum(parts.values())
    print(f"sum of the 16 single-source runs {s:.4e} (additivity check against {tot:.4e})  [{time.time() - t0:.0f} s]")
    print("contribution to the a_out radius at N = 4e5 (layer, term, block): value, share")
    for key, v in parts.items():
        print(f"  {key}: {v:.3e}  {100 * v / s:.1f}%")
    by = lambda f: sum(v for k, v in parts.items() if f(k))
    print(f"  by term: variance {by(lambda k: k[1] == 'var'):.3e}, range {by(lambda k: k[1] == 'range'):.3e};"
          f" by block: within {by(lambda k: k[2] == 'within'):.3e}, cross {by(lambda k: k[2] == 'cross'):.3e}")
    print("radius vs N (no coverage, linear scaling of the parts: variance N^-1/2, range N^-1):")
    for n in (1e5, 4e5, 1.6e6, 6.4e6, 2.56e7, 1e8):
        var_ = by(lambda k: k[1] == "var") * math.sqrt(N_REF / n)
        rng = by(lambda k: k[1] == "range") * (N_REF - 1) / (n - 1)
        print(f"  N = {n:.1e}: variance {var_:.3e} + range {rng:.3e} = {var_ + rng:.3e}")
    print("with the chi-square coverage of A3(b) (z * (1 + theta)), full interval run:")
    for n in (4e5, 6.4e6, 1e8):
        src = {l: torch.minimum(sum(radius_parts(l, n)), traj[l]["W"]) for l in range(4)}
        r0 = propagate(src)[0]
        r1, _, th = propagate(src, cover=True)
        print(f"  N = {n:.1e}: no coverage {r0:.3e}, coverage {r1:.3e} (x{r1 / r0:.2f}), theta = {['%.2f' % t for t in th]}"
              f"  [{time.time() - t0:.0f} s]")
    print("sensitivity of the a_out radius to a uniform radius 1 added to every off-diagonal entry at layer l:")
    off = 1 - torch.eye(T, dtype=torch.float64)
    sens = [propagate({l: 1e-6 * off}, rhos)[0] / 1e-6 for l in range(4)]
    print("  " + ", ".join(f"layer {l}: {v:.3f}" for l, v in enumerate(sens)))
    print("Z concentration (gap 1(d) range term 7 B L / (3 (N_J - 1)), B = 26 rho + 56 rho^2, L = ln(2 * 12480 / 1e-3))"
          " added uniformly at layers 1..3:")
    lz = math.log(2 * 12480 / 1e-3)
    for nj in (100, 1000, 21240, 1e5, 1e6):
        add = sum(sens[l] * 7 * (26 * rhos[l] + 56 * rhos[l] ** 2) * lz / (3 * (nj - 1)) for l in (1, 2, 3))
        print(f"  N_J = {nj:.0f}: {add:.3e}")
    print("mean-value form, first order: entrywise radii with exact linear propagation (sum |g| r) vs one scalar"
          " Maurer-Pontil radius per layer for g . Y (L1 = ln(16/1e-3)):")
    for n in (4e5, 4e6, 4e7):
        ent = sca = sca_x = 0.0
        for l in range(4):
            st = traj[l]
            ent += (st["grad"].abs() * sum(radius_parts(l, n))).sum().item()
            sca += math.sqrt(2 * st["var_s"] * LOG1 / n) + 7 * st["range_s"] * LOG1 / (3 * (n - 1))
            sca_x += math.sqrt(2 * st["var_sx"] * LOG1 / n) + 7 * st["range_sx"] * LOG1 / (3 * (n - 1))
        print(f"  N = {n:.0e}: sum|g| r = {ent:.3e}; scalar = {sca:.3e}; scalar, cross block only"
              f" (within block exact) = {sca_x:.3e}")
    print(f"done [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()

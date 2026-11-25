"""Phase 2: second-order functionals Z2 = Z2_K (kcalc, widen rho | entry) + Z2_Q (qcalc, default) at the rope states,
next to Z1 and Z (zsampler) on the same samples. Usage: python3 .../phase2.py <layer> <n> -> phase2_l<layer>.pt;
python3 .../phase2.py report: tables and the tube increments (point estimates, not certified bounds)."""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "kcalc"), os.path.join(ROOT, "qcalc")]
import kcalc  # noqa: E402
import qcalc  # noqa: E402
import zsampler as zs  # noqa: E402

torch.set_num_threads(1)
P = 32
NAMES = ("Z1", "Z", "Z2K_rho", "Z2K_entry", "Z2Q", "Z2_rho", "Z2_entry")
BL = {"SS": (slice(0, P), slice(0, P)), "HH": (slice(P, 64), slice(P, 64)), "HS": (slice(P, 64), slice(0, P))}


def run(layer, n):
    st = torch.load(os.path.join(HERE, f"state_rope_l{layer}.pt"))
    C, e = st["C"], st["e"]
    gen = torch.Generator().manual_seed(500 + layer)
    acc = {f"{x}{p}": torch.zeros(64, 64, dtype=torch.float64) for x in ("s1_", "s2_") for p in NAMES}
    t0 = time.time()
    for _ in range(n):
        q, k = zs.sample_X(C, 1, gen)
        parts = zs.Z_parts(q, k, C, e)
        v = dict(Z1=zs.Z1(parts)[0], Z=zs.Z(parts)[0], Z2K_rho=kcalc.Z2_K(q[0], k[0], C, e, P, widen="rho"),
                 Z2K_entry=kcalc.Z2_K(q[0], k[0], C, e, P, widen="entry"), Z2Q=qcalc.Z2_Q(q[0], k[0], C, e, P))
        v["Z2_rho"], v["Z2_entry"] = v["Z2K_rho"] + v["Z2Q"], v["Z2K_entry"] + v["Z2Q"]
        for name, val in v.items():
            acc[f"s1_{name}"] += val
            acc[f"s2_{name}"] += val ** 2
    acc["n"] = n
    torch.save(acc, os.path.join(HERE, f"phase2_l{layer}.pt"))
    print(f"layer {layer}: {n} groups, {(time.time() - t0) / n:.2f} s per group", flush=True)


def vstar(rho):
    return 242.84 * rho ** 2 + 654.11 * rho ** 3 + rho ** 2 * (57.48 + 105.71 * rho)


def report():
    for layer in (1, 2, 3):
        st = torch.load(os.path.join(HERE, f"state_rope_l{layer}.pt"))
        acc = torch.load(os.path.join(HERE, f"phase2_l{layer}.pt"))
        zm = torch.load(os.path.join(HERE, f"zmoments_state_rope_l{layer}.pt"))
        rem = torch.load(os.path.join(HERE, f"remainder_state_rope_l{layer}.pt"))
        rmax = torch.stack([v["R"].abs() for key, v in rem.items() if key != "S2"]).amax(0)
        n, rho, th = acc["n"], st["rho"], st["theta"]
        m = {p: acc[f"s1_{p}"] / n for p in NAMES}
        m2 = {p: acc[f"s2_{p}"] / n for p in NAMES}
        se = {p: ((m2[p] - m[p] ** 2).clamp_min(0) / (n - 1)).sqrt() for p in NAMES}
        ez1, ez, ez2sq = zm["mean"]["Z1"], zm["mean"]["Z"], zm["m2"]["Z"].sqrt()
        print(f"== layer {layer}: n = {n} (Z2), 400 (Z1, Z: zmoments); rho = {rho:.4e}, theta = {th:.4f}, "
              f"V1* = {vstar(rho):.4e} (= {vstar(rho) / rho ** 2:.2f} rho^2)")
        for b, sl in BL.items():
            def mm(x):
                return f"{x[sl].mean():.3e}/{x[sl].max():.3e}"
            print(f"  {b}: E Z1 {mm(ez1)}; E Z {mm(ez)} (this n: E Z1 {mm(m['Z1'])})")
            for p in ("Z2K_rho", "Z2K_entry", "Z2Q", "Z2_rho", "Z2_entry"):
                rel = (se[p] / m[p].clamp_min(1e-300))[sl]
                print(f"      E {p:9s} mean/max {mm(m[p])} (rel se max {rel.max():.3f}); /rho^2 mean/max "
                      f"{m[p][sl].mean() / rho ** 2:.2f}/{m[p][sl].max() / rho ** 2:.2f}; sqrt(E Z2^2)/E Z2 mean "
                      f"{(m2[p].sqrt() / m[p].clamp_min(1e-300))[sl].mean():.3f}")
            for p in ("Z2_rho", "Z2_entry"):
                z_old = ez + th * ez2sq
                z_s = ez1 + 0.5 * (m[p] + th * m2[p].sqrt())
                z_a = ez1 + 0.5 * vstar(rho)
                pos = (rmax > 0)[sl]
                ok = (0.5 * m[p] / rmax.clamp_min(1e-300))[sl][pos].min()
                sh = lambda z: (z[sl].mean() - ez1[sl].mean()) / ez1[sl].mean()  # noqa: E731
                print(f"      [{p}] z_old {mm(z_old)}; z_sampled {mm(z_s)}; z_analytic {mm(z_a)}; excess over E Z1 "
                      f"(block means): old {sh(z_old):.4f}, sampled {sh(z_s):.4f}, analytic {sh(z_a):.4f}; "
                      f"min over entries of (1/2)E Z2 / max|R| = {ok:.1f}")


if sys.argv[1] == "report":
    report()
else:
    run(int(sys.argv[1]), int(sys.argv[2]))

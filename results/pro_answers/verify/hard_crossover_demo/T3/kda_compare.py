"""The KDA decay gate's logit a = f_up(f_down(z)) under the first sign step, graph path, CPU sizes: closed forms
against the diagnosis' rows.  Inputs: each matrix' (n, m, s, P_eff, lr) from `first_step_kda_T128.json`, the engine's
exponents, unit init constants (std fan_in^-1/2 at the base width 32).  Nothing fitted.

    python kda_compare.py DATA_DIR
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

C2 = 2 / math.pi
N0, MD = 32, 8
data = sys.argv[1]
fs = defaultdict(lambda: defaultdict(list))
for r in json.load(open(f"{data}/first_step_kda_T128.json")):
    fs[r["name"]][r["ratio"]].append(r)
watch = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in json.load(open(f"{data}/watch_kda_default.json")):
    for t, v in r["changes"].items():
        watch[t][r["group"]][r["ratio"]].append(v)


def inv_p(r):
    return max((r["inv_p"] - 1 / r["n"]) / (1 + 1 / r["n"]), 0.0)


def own(name, q):
    rs = fs[name][q]
    ip = float(np.mean([inv_p(r) for r in rs]))
    r = rs[0]
    s = float(np.mean([x["s"] for x in rs]))
    return r["lr"] * math.sqrt(r["n"] * s * (1 + C2 * (r["n"] - 1) * ip)), ip


def slope(vals, qs):
    x = np.log(np.array(qs, dtype=float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return float((w * np.log(vals)).sum())


QS = (1, 4, 16)
for l in range(3):
    t = f"blocks.{l}.mixer.f_up.weight"
    fd, fu = f"blocks.{l}.mixer.f_down.weight", f"blocks.{l}.mixer.f_up.weight"
    print(f"\n## block {l}: gate logit, widths 32 / 128 / 512")
    ser = defaultdict(list)
    for q in QS:
        n = N0 * q
        a_d, ip = own(fd, q)
        phi = C2 * (MD - 1) / n * (1 + (n - 1) * ip) / (1 + C2 * (n - 1) * ip)
        d_law = a_d * math.sqrt(1 + phi)                 # sigma_up sqrt(m_d) = 1 at unit constants
        u_law, ipu = own(fu, q)
        m = {g: float(np.mean(v[q])) for g, v in watch[t].items()}
        ups = {g: v for g, v in m.items() if g not in (fd, fu, "all")}
        r_meas = math.sqrt(sum(v * v for v in ups.values()))
        ser["d"].append(m[fd]), ser["d_law"].append(d_law)
        ser["u"].append(m[fu]), ser["u_law"].append(u_law)
        ser["r"].append(r_meas), ser["all"].append(m["all"])
        ser["pd"].append(1 / ip), ser["pu"].append(1 / ipu if ipu else math.inf)
        if l == 0:                                        # upstream is the embedding and the block's norm gain alone
            r_law = math.sqrt(2 * N0 / n)                 # each: a unit-RMS change of z read by f_down's n^-1 entries
            ser["r_law"].append(r_law)
            ser["all_law"].append(math.sqrt(d_law ** 2 + u_law ** 2 + r_law ** 2))
    for k, label in (("d", "f_down's own step"), ("u", "f_up's own step")):
        print(f"{label}: measured " + " ".join(f"{v:.3f}" for v in ser[k]) + " | closed " + " ".join(f"{v:.3f}" for v in ser[k + '_law'])
              + f" | slope {slope(ser[k], QS):+.3f} vs {slope(ser[k + '_law'], QS):+.3f}")
    print("upstream groups, quadrature: measured " + " ".join(f"{v:.3f}" for v in ser["r"]) + f" | slope {slope(ser['r'], QS):+.3f}"
          + (" | closed " + " ".join(f"{v:.3f}" for v in ser["r_law"]) + f" slope {slope(ser['r_law'], QS):+.3f}" if l == 0 else ""))
    print("all groups: measured " + " ".join(f"{v:.3f}" for v in ser["all"]) + f" | slope {slope(ser['all'], QS):+.3f}"
          + (" | closed " + " ".join(f"{v:.3f}" for v in ser["all_law"]) + f" slope {slope(ser['all_law'], QS):+.3f}" if l == 0 else ""))
    print(f"P_d {ser['pd'][-1]:.0f} (h_d {math.pi * ser['pd'][-1] / 2 - 1:.0f}), P_u {ser['pu'][-1]:.0f}")
    # where the n^-1/2 parts stop leading: D's flat part against (U^2 + R^2), both read at width 512
    h = math.pi * ser["pd"][-1] / 2 - 1
    n = 512
    d_flat2 = ser["d_law"][-1] ** 2 / (1 + h / n)
    rest2 = ser["all"][-1] ** 2 - ser["d"][-1] ** 2
    print(f"at 512: (all^2 - D^2) / D_flat^2 = {rest2 / d_flat2:.3g}; if the rest keeps falling like n^-1 it meets D's flat part at "
          f"width {n * rest2 / d_flat2:.3g}; gate crossover n_gate = h_d + that = {h + n * rest2 / d_flat2:.3g}")
    if l == 0:
        rho_u = (MD / N0) * (1 + C2 * (MD - 1) / ser["pu"][-1])
        rho_r = 2 / N0
        ng = (h + 1) * (1 + rho_u + rho_r)
        f = lambda n: (1 + rho_u + rho_r + C2 * n / ser["pd"][-1]) / n                # noqa: E731
        print(f"closed: rho_U = (m_d/n0)(1 + c(m_d-1)/P_u) = {rho_u:.3f}, rho_R = 2/n0 = {rho_r:.3f}, n_gate = (pi P_d/2)(1 + rho_U + rho_R) = {ng:.0f}")
        for a, b in ((32, 512), (128, 1024), (128, 512), (512, 1024)):
            print(f"   closed slope {a}-{b}: {0.5 * math.log(f(b) / f(a)) / math.log(b / a):+.3f}")

print("\n## inversion of a measured window slope into a crossover width, slope = -1/(2 (1 + n/n_gate)) at the window's "
      "geometric mean (valid when the n^-1/2 parts fall exactly like n^-1/2)")
for s, lab in ((-0.15, "block 0, module path 128-1024"), (-0.33, "block 1"), (-0.44, "block 2")):
    n = math.sqrt(128 * 1024)
    print(f"{lab}: slope {s} -> n_gate = {n / (-1 / (2 * s) - 1):.0f}")

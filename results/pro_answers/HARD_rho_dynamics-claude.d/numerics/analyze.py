"""Turn out/*.json into markdown tables (stdout). Usage: python analyze.py e1 e2 ..."""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def load(name):
    with open(os.path.join(OUT, name + ".json")) as fh:
        return json.load(fh)


def ms(v, sig=3):
    v = np.array([x for x in v if x is not None and not math.isnan(x)], float)
    if len(v) == 0:
        return "nan"
    return f"{v.mean():.{sig}g}±{v.std(ddof=1) if len(v) > 1 else 0:.2g}"


def group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def table(header, lines):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for ln in lines:
        print("| " + " | ".join(str(x) for x in ln) + " |")
    print()


def slope_stats(rows, xkey, ykey, min_x=None):
    """Per-seed log-log slope of ykey vs xkey; returns 'mean±sd' or a note when a value is <= 0."""
    sl = []
    for (s,), rs in group(rows, ["seed"]).items():
        rs = [r for r in rs if min_x is None or r[xkey] >= min_x]
        x = np.array([r[xkey] for r in rs], float)
        y = np.array([r[ykey] for r in rs], float)
        if np.any(~(y > 0)):
            return f"n/a ({ykey}<=0 in seed {s})"
        sl.append(np.polyfit(np.log(x), np.log(y), 1)[0])
    return ms(sl)


def e1():
    rows = load("e1")
    cols = ["rho", "r_xx", "r_xa", "r_aa", "coh_xx", "coh_xa", "kappa", "f", "f_cross", "theta"]
    for (opt, tk), rs in group(rows, ["opt", "teacher"]).items():
        print(f"**E1 opt={opt} teacher={tk}, L=16, c=L^-1/2, eta=L^-1/2** (mean±sd over seeds)\n")
        lines = []
        for (n, T), q in sorted(group(rs, ["n", "T"]).items()):
            lines.append([n, T] + [ms([r[c] for r in q]) for c in cols])
        table(["n", "T"] + cols, lines)
    print("max |identity residual| over all E1 rows:", max(abs(r["ident_resid"]) for r in rows),
          "; max |Q_direct/Q-1|:", max(abs(r["Q_resid"]) for r in rows), "\n")
    print("**E1 width scaling of coh_xx (xi-xi mean pair cosine)**: rms over seeds, and seed-mean\n")
    lines = []
    for (opt, tk, T), rs in sorted(group(rows, ["opt", "teacher", "T"]).items()):
        ln = [opt, tk, T]
        for n in [128, 512, 2048, 4096]:
            v = [r["coh_xx"] for r in rs if r["n"] == n]
            ln.append(f"{np.mean(v):.2e} (rms {np.sqrt(np.mean(np.square(v))):.1e})" if v else "-")
        lines.append(ln)
    table(["opt", "teacher", "T", "n=128", "n=512", "n=2048", "n=4096"], lines)


def e2():
    rows = load("e2")
    main = [r for r in rows if r["tag"] == "e2"]
    print("**E2 slopes d log(.)/d log L over L=4..64 (per-seed fit, mean±sd); n=512, c=L^-alpha, eta=L^(alpha-1)**\n")
    lines = []
    for (opt, tk, alpha, T), rs in sorted(group(main, ["opt", "teacher", "alpha", "T"]).items()):
        if T == 0:
            continue
        lines.append([opt, tk, alpha, T, f"{-(2 - 2 * alpha):.2f}"] + [slope_stats(rs, "L", k) for k in ["rho", "r_aa", "f"]]
                     + [slope_stats(rs, "L", "rho", 16)]
                     + [f"{alpha - 1:.2f}", slope_stats(rs, "L", "theta"), slope_stats(rs, "L", "kappa")])
    table(["opt", "teacher", "alpha", "T", "pred rho,f", "rho", "r_aa", "f", "rho (L>=16)", "pred theta", "theta", "kappa"], lines)
    print("**E2 raw values (sign, lin)**: rho / r_xx / r_xa / r_aa / kappa / f / theta / phi-check\n")
    lines = []
    for (opt, tk, alpha, T, L), rs in sorted(group(main, ["opt", "teacher", "alpha", "T", "L"]).items()):
        if T not in (1, 5, 20) or tk != "lin":
            continue
        phi1 = [L * r["rho"] / (1 + (L - 1) * r["rho"]) for r in rs]
        phi2 = [1 - r["f_x"] * r["D"] / r["Q"] for r in rs]
        lines.append([opt, alpha, T, L] + [ms([r[c] for r in rs]) for c in ["rho", "r_xx", "r_xa", "r_aa", "kappa", "f", "theta", "hgrow", "loss"]]
                     + [ms(phi1), ms(phi2)])
    table(["opt", "alpha", "T", "L", "rho", "r_xx", "r_xa", "r_aa", "kappa", "f", "theta", "hgrow", "loss", "phi=L rho/(1+(L-1)rho)", "phi=1-D_init/Q"], lines)
    print("**E2c: vary c0 at fixed eta (L=16, c=c0/4, eta=1/4)**\n")
    lines = []
    for (opt, T, c0), rs in sorted(group([r for r in rows if r["tag"] == "e2c"], ["opt", "T", "c0"]).items()):
        if T in (1, 5, 20):
            lines.append([opt, T, c0] + [ms([r[c] for r in rs]) for c in ["theta", "rms_a", "rms_xi", "kappa", "f", "rho", "r_xa", "hgrow"]])
    table(["opt", "T", "c0", "theta", "rms_a", "rms_xi", "kappa", "f", "rho", "r_xa", "hgrow"], lines)
    print("**E2eta: vary eta0 at fixed c (L=16, sign)**\n")
    lines = []
    for (T, e), rs in sorted(group([r for r in rows if r["tag"] == "e2eta"], ["T", "eta0"]).items()):
        if T in (1, 5, 20):
            lines.append([T, e] + [ms([r[c] for r in rs]) for c in ["theta", "kappa", "f", "rho", "r_xa"]]
                         + [ms([r["theta"] / (e * T) for r in rs])])
    table(["T", "eta0", "theta", "kappa", "f", "rho", "r_xa", "theta/(eta0 T)"], lines)


def c5_root(kappa, th2, L):
    a = th2 * (L - 1) / L
    b = 1 + th2 / L - kappa * th2 * (L - 1) / L
    cc = -kappa * th2 / L
    return (-b + math.sqrt(b * b - 4 * a * cc)) / (2 * a)


def e3():
    rows = load("e3")
    print("**E3 closed loop (n=256, T=5, B=128, sign, lin teacher)**; fixed point = last iterate; mean±sd over 3 seeds\n")
    lines = []
    base = {}
    for (eta0, L), rs in sorted(group(rows, ["eta0", "L"]).items()):
        s0 = {r["seed"]: r for r in rs if r["start"] == 0.0}
        s1 = {r["seed"]: r for r in rs if r["start"] == 1.0}
        fp = [s0[s]["hist"][-1] for s in sorted(s0)]
        gap = max(abs(s0[s]["hist"][-1]["rho"] - s1[s]["hist"][-1]["rho"]) for s in s0)
        conv = sum(r["converged"] for r in rs)
        rho = [m["rho"] for m in fp]
        th02 = [m["theta"] ** 2 * L / (1 + (L - 1) * m["rho"]) for m in fp]
        kap = [m["kappa"] for m in fp]
        if L == 4:
            base[eta0] = (np.mean(kap), np.mean(th02))
        pred_own = [c5_root(k, t, L) if k > 0 else float("nan") for k, t in zip(kap, th02)]
        pred_base = c5_root(*base[eta0], L) if base[eta0][0] > 0 else float("nan")
        lines.append([eta0, L, f"{conv}/{len(rs)}", ms([r["iters"] for r in rs], 2), f"{gap:.1e}", ms(rho), ms([L * x for x in rho]),
                      ms(kap), ms([m["theta"] for m in fp]), ms(th02), ms([k * t for k, t in zip(kap, th02)]),
                      ms(pred_own), f"{pred_base:.3g}", ms([m["kappa"] * m["f"] for m in fp]),
                      ms([m["r_xa"] for m in fp]), ms([m["loss"] for m in fp])])
    table(["eta0", "L", "conv", "iters", "max gap(start0,start1)", "rho*", "L rho*", "kappa", "theta", "theta0^2", "kappa theta0^2",
           "C5 pred (own kappa,theta0)", "C5 pred (L=4 consts)", "kappa*f", "r_xa", "loss"], lines)
    print("**E3 slope of rho* vs L** (per-seed, start 0; all L, and L>=16)\n")
    lines = []
    for (eta0,), rs in sorted(group(rows, ["eta0"]).items()):
        flat = [dict(seed=r["seed"], L=r["L"], rho=r["hist"][-1]["rho"]) for r in rs if r["start"] == 0.0]
        lines.append([eta0, slope_stats(flat, "L", "rho"), slope_stats(flat, "L", "rho", 16)])
    table(["eta0", "slope all L", "slope L>=16"], lines)
    bad = [r for r in rows if not r["converged"]]
    print("non-converged runs:", [(r["eta0"], r["L"], r["seed"], r["start"], [round(h["rho"], 4) for h in r["hist"][-4:]]) for r in bad], "\n")


def e4():
    rows = load("e4")
    print("**E4 zero-init W2 (n=256)**: rho (= kappa); max |rho-kappa| =",
          max(abs(r["rho"] - r["kappa"]) for r in rows if r["T"] > 0), "\n")
    lines = []
    for (opt, tk, alpha, T), rs in sorted(group(rows, ["opt", "teacher", "alpha", "T"]).items()):
        if T == 0:
            continue
        ln = [opt, tk, alpha, T]
        for L in [4, 8, 16, 32, 64]:
            ln.append(ms([r["rho"] for r in rs if r["L"] == L]))
        ln.append(slope_stats(rs, "L", "rho"))
        ln.append(ms([r["share_own"] for r in rs if r["L"] == 64]))
        lines.append(ln)
    table(["opt", "teacher", "alpha", "T", "L=4", "L=8", "L=16", "L=32", "L=64", "slope vs L", "own share (L=64)"], lines)


def e5():
    rows = load("e5")
    print("**E5 kappa and component coherences (n=256, sign)**\n")
    lines = []
    for (L, alpha, tk, B, T), rs in sorted(group(rows, ["L", "alpha", "teacher", "B", "T"]).items()):
        if T == 0:
            continue
        lines.append([L, alpha, tk, B, T] + [ms([r[c] for r in rs]) for c in
                                             ["kappa", "coh_own", "coh_loc", "coh_sec", "share_own", "share_loc", "rho", "theta"]])
    table(["L", "alpha", "teacher", "B", "T", "kappa", "coh_own", "coh_loc", "coh_sec", "share_own", "share_loc", "rho", "theta"], lines)
    print("**E5 mean cosine of a_l, a_l' by lag |l-l'|/L (seed-mean ± sd of the lag-mean)**\n")
    fr = [1 / 32, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 31 / 32]
    lines = []
    for (L, alpha, tk, B, T), rs in sorted(group(rows, ["L", "alpha", "teacher", "B", "T"]).items()):
        if T not in (1, 5, 20):
            continue
        ln = [L, alpha, tk, B, T]
        for f in fr:
            d = max(1, round(f * L))
            ln.append(ms([float(np.mean(np.diagonal(np.array(r["cos_aa"]), d))) for r in rs], 2))
        # early-vs-late: mean cos within first half vs within second half at lag L/4
        d = L // 4
        ln.append(ms([float(np.mean(np.diagonal(np.array(r["cos_aa"]), d)[: L // 4])) for r in rs], 2))
        ln.append(ms([float(np.mean(np.diagonal(np.array(r["cos_aa"]), d)[-L // 4:])) for r in rs], 2))
        lines.append(ln)
    table(["L", "alpha", "teacher", "B", "T"] + [f"lag {f:.3f}L" for f in fr] + ["lag L/4, early l", "lag L/4, late l"], lines)


def e9():
    rows = load("e9")
    print("**E9 joint width/depth: L=64 at several n (sign, lin)**\n")
    lines = []
    for (alpha, T, n), rs in sorted(group(rows, ["alpha", "T", "n"]).items()):
        lines.append([alpha, T, n] + [ms([r[c] for r in rs]) for c in ["rho", "r_xx", "r_xa", "r_aa", "kappa", "f", "theta", "coh_xx"]])
    table(["alpha", "T", "n", "rho", "r_xx", "r_xa", "r_aa", "kappa", "f", "theta", "coh_xx"], lines)


def e3b(name="e3b", keys=("T", "eta", "L")):
    rows = load(name)
    keys = list(keys)
    print("**E3b PRIMARY closed loop: eta depth-free, c* = [L(1+(L-1)rho*)]^-1/2 (n=256, B=128, sign, lin)**; start-0 fixed points, mean±sd over 3 seeds\n")
    lines = []
    for (T, eta, L), rs in sorted(group(rows, keys).items()):
        s0 = {r["seed"]: r for r in rs if r["start"] == 0.0}
        s1 = {r["seed"]: r for r in rs if r["start"] == 1.0}
        fp = [s0[s]["hist"][-1] for s in sorted(s0)]
        gap = max(abs(s0[s]["hist"][-1]["rho"] - s1[s]["hist"][-1]["rho"]) for s in s0)
        lines.append([T, eta, L, f"{sum(r['converged'] for r in rs)}/{len(rs)}", ms([r["iters"] for r in rs], 2), f"{gap:.1e}",
                      ms([m["rho"] for m in fp]), ms([1 + (L - 1) * m["rho"] for m in fp]), ms([m["c"] for m in fp])]
                     + [ms([m[k] for m in fp]) for k in ["kappa", "f", "theta", "s", "dtil", "r_xa", "loss"]]
                     + [ms([m["kappa"] * m["f"] for m in fp])])
    table(["T", "eta", "L", "conv", "iters", "gap(start0,1)", "rho*", "J", "c*", "kappa", "f", "theta", "s", "dtil", "r_xa", "loss", "kappa*f"], lines)
    if name != "e3b":
        return
    print("**E3b log-log slopes vs L (per-seed, start 0)**\n")
    lines = []
    for (T, eta), rs in sorted(group(rows, ["T", "eta"]).items()):
        flat = [dict(seed=r["seed"], L=r["L"], **r["hist"][-1]) for r in rs if r["start"] == 0.0]
        lines.append([T, eta] + [slope_stats(flat, "L", k) for k in ["c", "rho", "theta", "f", "kappa", "s"]]
                     + [slope_stats(flat, "L", "c", 16), slope_stats(flat, "L", "rho", 16)])
    table(["T", "eta", "c*", "rho*", "theta", "f", "kappa", "s", "c* (L>=16)", "rho* (L>=16)"], lines)
    bad = [r for r in rows if not r["converged"]]
    print("non-converged:", [(r["T"], r["eta"], r["L"], r["seed"], r["start"], [round(h["rho"], 4) for h in r["hist"][-4:]]) for r in bad], "\n")


def e3c():
    print("(first column is n here)")
    e3b("e3c", ("n", "eta", "L"))


def e2f():
    rows = load("e2f")
    print("**E2f open loop with eta depth-free, c = L^-alpha (n=256, sign, lin)**\n")
    lines = []
    for (eta, alpha, T, L), rs in sorted(group(rows, ["eta", "alpha", "T", "L"]).items()):
        if T in (1, 5, 20):
            lines.append([eta, alpha, T, L] + [ms([r[k] for r in rs]) for k in ["rho", "kappa", "f", "theta", "r_xa", "s", "dtil", "hgrow", "loss"]])
    table(["eta", "alpha", "T", "L", "rho", "kappa", "f", "theta", "r_xa", "s", "dtil", "hgrow", "loss"], lines)
    lines = []
    for (eta, alpha, T), rs in sorted(group(rows, ["eta", "alpha", "T"]).items()):
        if T > 0:
            lines.append([eta, alpha, T] + [slope_stats(rs, "L", k) for k in ["rho", "f", "theta", "kappa", "s"]])
    print("slopes vs L\n")
    table(["eta", "alpha", "T", "rho", "f", "theta", "kappa", "s"], lines)


def ehist():
    rows = load("ehist")
    print("**Realized vs pooled (n=256, L=32, sign, lin)**: mean±sd of rho over 6 data histories (fixed init) vs 6 inits (fixed history)\n")
    lines = []
    for (alpha, B, T, vary), rs in sorted(group(rows, ["alpha", "B", "T", "vary"]).items()):
        lines.append([alpha, B, T, vary] + [ms([r[k] for r in rs]) for k in ["rho", "kappa", "f", "theta", "r_xa"]]
                     + [f"{min(r['rho'] for r in rs):.3g}..{max(r['rho'] for r in rs):.3g}"])
    table(["alpha", "B", "T", "varied", "rho", "kappa", "f", "theta", "r_xa", "rho range"], lines)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()

"""F200-V15: the preregistered criteria P1-P4 and the curves, from run.py's JSON. Usage: analyze.py RESULTS.json OUTDIR"""
import json
import math
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = json.load(open(sys.argv[1]))
out = sys.argv[2]
grid = np.array(res["grid"])
MAPS = ("quintic", "polar")
lines = []


def say(text):
    lines.append(text)
    print(text)


def curve(key, name):
    rows = res["runs"][key]
    return np.array([r[name]["mean"] for r in rows]), np.array([r[name]["se"] for r in rows])


def slope(mean, lo, hi):
    pick = (grid >= lo * 0.999) & (grid <= hi * 1.001)
    return float(np.polyfit(np.log(grid[pick]), np.log(mean[pick]), 1)[0])


def key_of(prefix):
    return next(k for k in res["runs"] if k.startswith(prefix))


IID, MOM = key_of("flat/n64/iid"), key_of(f"flat/n64/momentum/x{res['ratio']:.4f}")
say(f"S1 = {res['S1']:.6g}, S2 = {res['S2']:.6g}, S1/sqrt(S2) = {res['ratio']:.5g}, draws per point = {res['draws']}")
verdict = {}
for name in MAPS:
    for label, key in (("mu=0", IID), ("mu=0.95", MOM)):
        mean, _ = curve(key, name)
        low, high = slope(mean, 0.01, 0.1), slope(mean, 10, 100)
        cross = mean[-1] / (mean[0] / grid[0])
        verdict[f"P1 {name} {label}"] = 0.95 <= low <= 1.05
        verdict[f"P2 {name} {label}"] = abs(high) < 0.05
        verdict[f"P3 {name} {label}"] = 1 / 3 <= cross <= 3
        say(f"{name} {label}: slope[0.01,0.1] = {low:.4f}, slope[10,100] = {high:.4f}, r(100) = {mean[-1]:.4f}, "
            f"max r = {mean.max():.4f} at theta_eff = {grid[mean.argmax()]:.3g}, crossover theta_eff = {cross:.3f}")
band = res["band"]
verdict["P2 polar plateau > 0.97"] = curve(IID, "polar")[0][-1] > 0.97
verdict["P2 quintic plateau in band"] = band["lo"] <= curve(IID, "quintic")[0][-1] <= band["hi"]
say(f"band [lo, hi] = [{band['lo']}, {band['hi']}]")

for name in MAPS:
    crosses = {}
    for n in (16, 64, 128):
        mean, _ = curve(key_of(f"flat/n{n}/iid"), name)
        crosses[n] = mean[-1] / (mean[0] / grid[0])
    spread = max(crosses.values()) / min(crosses.values())
    verdict[f"P3 {name} n-spread"] = spread <= 1.5
    say(f"{name} crossover by n: " + ", ".join(f"n={n}: {c:.3f}" for n, c in crosses.items()) + f" (spread {spread:.3f})")

base = {name: curve(IID, name) for name in MAPS}
for key in (k for k in res["runs"] if k.startswith("flat/n64/momentum")):
    scale = float(key.rsplit("x", 1)[1])
    for name in MAPS:
        mean, se = curve(key, name)
        gap = np.abs(mean - base[name][0])
        tol = np.maximum(4 * np.hypot(se, base[name][1]), 0.01 * base[name][0])
        worst = int(np.argmax(gap / tol))
        ok = bool((gap <= tol).all())
        if abs(scale - res["ratio"]) < 1e-3:
            verdict[f"P4 {name} collapse at S1/sqrt(S2)"] = ok
        else:
            verdict[f"P4 {name} alternative x{scale:.3f} rejected"] = not ok
        say(f"collapse x{scale:.4f} {name}: {'within' if ok else 'OUTSIDE'} tolerance; worst at theta_eff = "
            f"{grid[worst]:.3g}: momentum {mean[worst]:.5g} vs iid {base[name][0][worst]:.5g} "
            f"(rel {mean[worst] / base[name][0][worst] - 1:+.3%}, {gap[worst] / tol[worst]:.2f} tol)")

mid = np.sqrt(grid[1:] * grid[:-1])
say("local lr exponent e = 1 - (1/2) dlog r/dlog theta (flat, n = 64, mu = 0), theta_eff: quintic, polar")
exps = {name: 1 - 0.5 * np.diff(np.log(base[name][0])) / np.diff(np.log(grid)) for name in MAPS}
for i, t in enumerate(mid):
    say(f"  {t:8.3g}: {exps['quintic'][i]:.3f}, {exps['polar'][i]:.3f}")
for kind in ("iid", "momentum"):
    key = key_of(f"rank1/n64/{kind}")
    for name in MAPS:
        mean, _ = curve(key, name)
        say(f"exploratory rank1 {kind} {name}: slope[0.01,0.1] = {slope(mean, 0.01, 0.1):.3f}, r(100) = {mean[-1]:.4f}, "
            f"crossover theta_eff = {mean[-1] / (mean[0] / grid[0]):.4f}; r = " + " ".join(f"{m:.3g}" for m in mean))

say("")
for k, v in verdict.items():
    say(f"{'PASS' if v else 'FAIL'}  {k}")
say(f"ALL PASS: {all(verdict.values())}")
open(f"{out}/summary.txt", "w").write("\n".join(lines) + "\n")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
colours = {"quintic": "#1f77b4", "polar": "#d62728"}
for name in MAPS:
    axes[0].errorbar(grid, *curve(IID, name), color=colours[name], marker="o", ls="-", label=f"{name}, mu=0")
    axes[0].errorbar(grid, *curve(MOM, name), color=colours[name], marker="x", ls="--", ms=9,
                     label=f"{name}, mu=0.95 (theta S1/sqrt(S2))")
    axes[1].plot(mid, exps[name], color=colours[name], marker="o", label=name)
    for n, ls in ((16, ":"), (64, "-"), (128, "--")):
        axes[2].plot(grid, curve(key_of(f"flat/n{n}/iid"), name)[0], color=colours[name], ls=ls, label=f"{name} flat n={n}")
    axes[2].plot(grid, curve(key_of("rank1/n64/iid"), name)[0], color=colours[name], ls="-.", lw=2.5, alpha=0.5,
                 label=f"{name} rank-1 n=64")
axes[0].plot(grid[:7], base["polar"][0][0] / grid[0] * grid[:7], "k:", label="slope 1")
axes[0].set(xscale="log", yscale="log", xlabel="theta_eff", ylabel="r = E<A, O(Y)> / ||A||_*",
            title="Stationary response, flat signal, n = 64")
axes[1].axhline(0.5, color="grey", ls=":")
axes[1].axhline(1.0, color="grey", ls=":")
axes[1].set(xscale="log", xlabel="theta_eff (theta^2 ~ B)", ylabel="local exponent of lr in B",
            title="e = 1 - (1/2) dlog r / dlog theta  (AutoP: e = 1)")
axes[2].set(xscale="log", yscale="log", xlabel="theta (per-entry SNR)", ylabel="r", title="mu = 0: size and signal rank")
for ax in axes:
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{out}/curves.png", dpi=130)

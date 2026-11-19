"""Applies the PREREG.md predictions and pass/fail rules to the runs in OUT and prints the report tables.

    python research/rho_width_batch/analyze.py OUT
"""
import json
import math
import sys
from statistics import mean, stdev

import numpy as np

FRACS = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
LATE = (0.5, 0.75, 1.0)
WIDTHS, DEPTHS, BATCHES = (32, 64, 128), (4, 16), (8, 32)
HELD = ("adam", 64, 4, 32)          # (opt, width, depth, batch): the one cell r_g is fixed on
BOOT = 4000


def at(run, f):
    return next(p for p in run["probes"] if p["frac"] == f)


def per_step(run, f):
    return mean(at(run, f)["step_rho"])


def late(fn, run):
    return mean(fn(run, f) for f in LATE)


def spearman_brown(run, f):
    half = mean(at(run, f)["half_cos"])
    return 2 * half / (1 + half)


STATS = {   # per-run statistic at a fraction
    "step": per_step,
    "cum": lambda r, f: at(r, f)["cum"]["rho"] if f > 0 else float("nan"),
    "rand": lambda r, f: at(r, f)["rand"]["rho"],
    "plant": lambda r, f: at(r, f)["plant"]["rho"],
    "shuffled": lambda r, f: at(r, f)["shuffled"],
    "branch_out": lambda r, f: at(r, f)["branch_out"]["rho"],
    "sb": spearman_brown,
}


def mean_se(values):
    if any(math.isnan(v) for v in values):
        return float("nan"), float("nan")
    return mean(values), stdev(values) / math.sqrt(len(values))


def predict(rho_held, n, batch, scale_batch=True):
    """rho = n / (n - 1 + x), x = (pi/2) r_g fixed on the held-out cell; r_g x batch / B_held (white floor) or fixed."""
    x = HELD[1] * (1 / rho_held - 1) + 1
    return n / (n - 1 + x * (batch / HELD[3] if scale_batch else 1))


def beta_two_point(rho4, rho16):
    s = [L * (1 + (L - 1) * r) for L, r in ((4, rho4), (16, rho16))]
    return 0.5 * math.log(s[1] / s[0]) / math.log(4)


def boot(cells, fn, rng):
    """SE of fn(seed means of cells) by resampling seeds within each cell."""
    draws = [fn(*(mean(rng.choice(v, len(v))) for v in cells)) for _ in range(BOOT)]
    return float(np.std(draws, ddof=1))


def verdict(z, threshold=2.0):
    return "pass" if z >= threshold else "fail"


def main():
    runs = [json.loads(line) for line in open(sys.argv[1])]
    runs = [r for r in runs if r["status"] == "complete"]
    rng = np.random.default_rng(0)
    cells = {}
    for r in runs:
        cells.setdefault((r["opt"], r["width"], r["depth"], r["batch"]), []).append(r)

    def values(cell, stat, f=None):
        fn = STATS[stat]
        return [fn(r, f) if f is not None else late(fn, r) for r in cells[cell]]

    adam = [("adam", n, L, b) for n in WIDTHS for L in DEPTHS for b in BATCHES]
    print("## Runs\n")
    print("| opt | n | L | B | steps | seeds | train secs (mean) | probe secs (mean) | val (mean) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in sorted(cells):
        rs = cells[c]
        print(f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | {rs[0]['steps']} | {len(rs)} | "
              f"{mean(r['secs'] - r['probe_secs'] for r in rs):.0f} | {mean(r['probe_secs'] for r in rs):.0f} | "
              f"{mean(r['val'] for r in rs):.4f} |")
    print(f"\nTotal CPU time {sum(r['secs'] for r in runs) / 3600:.2f} h over {len(runs)} runs.\n")

    for stat in ("step", "cum", "rand", "shuffled", "plant", "branch_out", "sb"):
        print(f"## {stat}: seed mean ± SE per fraction\n")
        print("| cell | " + " | ".join(str(f) for f in FRACS) + " | late |")
        print("|---|" + "---|" * (len(FRACS) + 1))
        for c in sorted(cells):
            row = [mean_se(values(c, stat, f)) for f in FRACS] + [mean_se(values(c, stat))]
            print(f"| {c} | " + " | ".join("–" if math.isnan(m) else f"{m:.3f}±{s:.3f}" for m, s in row) + " |")
        print()

    print("## Detector calibration (every cell, every fraction): plant − rand in SE units, min over cells\n")
    for f in FRACS:
        zs = []
        for c in cells:
            d = [p - q for p, q in zip(values(c, "plant", f), values(c, "rand", f))]
            m, s = mean_se(d)
            zs.append(m / s)
        print(f"- f = {f}: min z = {min(zs):.1f} → {verdict(min(zs), 5)}")
    print("\nLate per-step rho above its random-direction null (z = (step − rand) / SE):\n")
    for c in sorted(cells):
        d = [p - q for p, q in zip(values(c, "step"), values(c, "rand"))]
        m, s = mean_se(d)
        print(f"- {c}: {m:.3f} ± {s:.3f} (z = {m / s:.1f})")

    for stat in ("step", "branch_out"):
        tag = "primary" if stat == "step" else "secondary"
        print(f"\n## Predictions on late {stat} rho ({tag})\n")
        print("P1 width (rho(128) − rho(32), per (L, B)):\n")
        oks = []
        for L in DEPTHS:
            for b in BATCHES:
                (m1, s1), (m0, s0) = (mean_se(values(("adam", n, L, b), stat)) for n in (128, 32))
                z = (m1 - m0) / math.hypot(s1, s0)
                oks.append(z)
                print(f"- L={L} B={b}: {m1 - m0:+.4f} ± {math.hypot(s1, s0):.4f} (z = {z:.1f}) {verdict(z)}")
        p1 = sum(z >= 2 for z in oks) >= 3 and min(oks) > -2
        print(f"\n**P1 {'PASS' if p1 else 'FAIL'}** ({sum(z >= 2 for z in oks)}/4 pass)\n")
        print("P2 batch (rho(B=8) − rho(B=32), per (n, L)):\n")
        oks = []
        for n in WIDTHS:
            for L in DEPTHS:
                (m1, s1), (m0, s0) = (mean_se(values(("adam", n, L, b), stat)) for b in (8, 32))
                z = (m1 - m0) / math.hypot(s1, s0)
                oks.append(z)
                print(f"- n={n} L={L}: {m1 - m0:+.4f} ± {math.hypot(s1, s0):.4f} (z = {z:.1f}) {verdict(z)}")
        p2 = sum(z >= 2 for z in oks) >= 5 and min(oks) > -2
        print(f"\n**P2 {'PASS' if p2 else 'FAIL'}** ({sum(z >= 2 for z in oks)}/6 pass)\n")
        held = values(HELD, stat)
        mh, sh = mean_se(held)
        x = HELD[1] * (1 / mh - 1) + 1
        print(f"P3 held-out cell {HELD}: rho = {mh:.4f} ± {sh:.4f} → x = (pi/2) r_g = {x:.0f} "
              f"(r_g = {x * 2 / math.pi:.0f}, {x * 2 / math.pi / (HELD[3] * 64):.1%} of batch tokens)\n")
        print("| cell | measured | predicted (r_g ∝ B) | z | predicted (r_g fixed) | z |")
        print("|---|---|---|---|---|---|")
        zs = {}
        for c in adam:
            if c == HELD:
                continue
            m, s = mean_se(values(c, stat))
            row = [f"{m:.4f} ± {s:.4f}"]
            for scale in (True, False):
                pred = predict(mh, c[1], c[3], scale)
                sp = abs(predict(mh + sh, c[1], c[3], scale) - predict(mh - sh, c[1], c[3], scale)) / 2
                z = (m - pred) / math.hypot(s, sp)
                row += [f"{pred:.4f} ± {sp:.4f}", f"{z:+.1f}"]
                if scale:
                    zs[c] = z
            print(f"| {c[1:]} | " + " | ".join(row) + " |")
        within = sum(abs(z) <= 2 for z in zs.values())
        p3 = within >= 9 and max(abs(z) for z in zs.values()) <= 3
        for L in DEPTHS:
            sub = [z for c, z in zs.items() if c[2] == L]
            print(f"\n- L = {L}: {sum(abs(z) <= 2 for z in sub)}/{len(sub)} within 2 SE, max |z| {max(map(abs, sub)):.1f}")
        print(f"\n**P3 {'PASS' if p3 else 'FAIL'}** ({within}/11 within 2 SE, max |z| "
              f"{max(abs(z) for z in zs.values()):.1f})")

    print("\n## P4 Spearman–Brown: R = rho_branch_out / rho_SB (late, first window step)\n")
    passes = 0
    for c in adam:
        ratio = lambda bo, sb: bo / sb
        m = ratio(mean(values(c, "branch_out")), mean(values(c, "sb")))
        s = boot([values(c, "branch_out"), values(c, "sb")], ratio, rng)
        ok = abs(m - 1) <= 2 * s
        passes += ok
        print(f"- {c[1:]}: R = {m:.3f} ± {s:.3f} ({'pass' if ok else 'fail'})")
    print(f"\n**P4 {'PASS' if passes >= 10 else 'FAIL'}** ({passes}/12)")

    print("\n## P5 depth: rho(L=16) − rho(L=4), late per-step (model: 0)\n")
    passes = 0
    for n in WIDTHS:
        for b in BATCHES:
            (m1, s1), (m0, s0) = (mean_se(values(("adam", n, L, b), "step")) for L in (16, 4))
            z = (m1 - m0) / math.hypot(s1, s0)
            passes += abs(z) <= 2
            print(f"- n={n} B={b}: {m1 - m0:+.4f} ± {math.hypot(s1, s0):.4f} (z = {z:.1f}); "
                  f"log-slope per doubling {math.log(m1 / m0) / 2 if m1 > 0 < m0 else float('nan'):+.2f}")
    print(f"\n**P5 {'PASS' if passes >= 5 else 'FAIL'}** ({passes}/6 within 2 SE)")

    print("\n## P6 implied beta_eff (late per-step rho)\n")
    print("| n | B | beta_eff(4) | beta_eff(16) | two-point 4→16 |")
    print("|---|---|---|---|---|")
    two = {}
    for b in BATCHES:
        for n in WIDTHS:
            r4, r16 = (values(("adam", n, L, b), "step") for L in DEPTHS)
            point = [0.5 + 0.5 * L * mean(v) / (1 + (L - 1) * mean(v)) for L, v in ((4, r4), (16, r16))]
            m = beta_two_point(mean(r4), mean(r16))
            s = boot([r4, r16], beta_two_point, rng)
            two[n, b] = (m, s, r4, r16)
            print(f"| {n} | {b} | {point[0]:.3f} | {point[1]:.3f} | {m:.3f} ± {s:.3f} |")
    for b in BATCHES:
        d = lambda a4, a16, c4, c16: beta_two_point(a4, a16) - beta_two_point(c4, c16)
        hi, lo = two[128, b], two[32, b]
        m = hi[0] - lo[0]
        s = boot([hi[2], hi[3], lo[2], lo[3]], d, rng)
        print(f"\n- B={b}: beta(128) − beta(32) = {m:+.3f} ± {s:.3f} (z = {m / s:.1f}) {verdict(m / s)}")

    sgd = ("sgd", 64, 4, 32)
    if sgd in cells:
        print("\n## P7 SGD against Adam at (n, L, B) = (64, 4, 32), late per-step\n")
        (m1, s1), (m0, s0) = mean_se(values(sgd, "step")), mean_se(values(HELD, "step"))
        z = (m1 - m0) / math.hypot(s1, s0)
        x = 64 * (1 / m0 - 1) + 1
        pred = 64 / (65 + x * 2 / math.pi)
        print(f"- SGD {m1:.4f} ± {s1:.4f}, Adam {m0:.4f} ± {s0:.4f}: difference z = {z:.1f} {verdict(z)}; "
              f"SGD formula at Adam's r_g: {pred:.4f} (z = {(m1 - pred) / s1:+.1f})")

    print("\n## Init against trained (per-step, seed mean)\n")
    for c in sorted(cells):
        m0, ml = mean(values(c, "step", 0.0)), mean(values(c, "step"))
        print(f"- {c}: init {m0:.3f}, late {ml:.3f}, ratio {m0 / ml:.1f}")


if __name__ == "__main__":
    main()

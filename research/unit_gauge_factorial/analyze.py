"""Shifts, contrasts and verdicts (PREREG §6-§9) with #356's estimator (`structural_unit_gauge/analyze.py`: vertex,
optimum, shift, verdict), unchanged. UUUU is #356's U.jsonl (h = log2 c - 3.5) once control (ii) passed.
Usage: python analyze.py           (the report)
       python analyze.py --edges   ((cell, variant, side, extension points) the edge rule asks for)"""
import collections
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("a356", os.path.join(HERE, "..", "structural_unit_gauge", "analyze.py"))
a356 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a356)

FACTORS = "FRED"
CELLS = ("MMMM", "UUUU", "UUMM", "MMUU", "UMUM", "MUMU", "UMMU", "MUUM")
PAIRS = ("FR", "FE", "FD")               # aliased with ED, RD, RE (I = FRED)
ALIAS = {"FR": "ED", "FE": "RD", "FD": "RE"}
K = 1.177
T = a356.T_CRIT
SEEDS = (1, 2, 3)
PLANT = ("dense_plant", (4, 5, 6), -0.375)
WINDOW = {"dense": (-10.0, -6.5), "dense_out8": (-9.0, -5.5), "dense_plant": (-10.0, -6.5)}
HIST = {"M": 2.09, "U": 0.15}
ABSENT_BOUND = 0.375
F_JSONL = os.path.join(HERE, "results", "F.jsonl")
U_JSONL = os.path.join(HERE, "..", "structural_unit_gauge", "results", "U.jsonl")


def load():
    """cell -> variant -> half-octave index round(2h) -> seed -> val (inf if diverged); plus the raw records."""
    d = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    recs = [json.loads(line) for line in open(F_JSONL)] if os.path.exists(F_JSONL) else []
    for r in map(json.loads, open(U_JSONL)):
        if r["arch"] in ("dense", "dense_out8"):
            recs.append(dict(r, cell="UUUU", h=math.log2(r["lr"]) - 3.5, reused=True))
    for r in recs:
        if "error" in r:
            raise RuntimeError(f"crashed run: {r}")
        ok = math.isfinite(r["val"]) and not r.get("diverged")
        d[r["cell"]][r["arch"]][round(2 * r["h"])][r["seed"]] = r["val"] if ok else float("inf")
    return d, recs


def x(cell, factor):
    return 1 if cell[FACTORS.index(factor)] == "M" else -1


def edges(d):
    """Edge rule (#356 §3) per (cell, variant): a grid end that is the seed-mean or any seed's best point gets 2 more
    half-octave points, at most twice beyond the registered window; past that the (cell, variant) is 'edge'."""
    out = []
    for cell, variants in d.items():
        for v, curve in variants.items():
            seeds = PLANT[1] if v == PLANT[0] else SEEDS
            hs = sorted(h for h in curve if all(s in curve[h] for s in seeds))
            if not hs:
                continue
            bests = [min(hs, key=lambda h: np.mean([curve[h][s] for s in seeds]))]
            bests += [min(hs, key=lambda h: curve[h][s]) for s in seeds]
            lo, hi = (round(2 * w) for w in WINDOW[v])
            for side, end, step, limit in (("low", hs[0], -1, lo - 4), ("high", hs[-1], 1, hi + 4)):
                if end in bests:
                    more = [(end + step * i) / 2 for i in (1, 2)]
                    out.append((cell, v, side, "edge" if (end - limit) * step >= 0 else more))
    return out


def cell_shift(d, cell):
    """(shift, se) of out8 vs dense in ``cell``, or None if either is unresolved."""
    if cell not in d or not {"dense", "dense_out8"} <= set(d[cell]):
        return None
    a, b = a356.optimum(d[cell]["dense_out8"], SEEDS), a356.optimum(d[cell]["dense"], SEEDS)
    return None if a["vertex"] is None or b["vertex"] is None else a356.shift(a, b)


def test(delta, se, p):
    return a356.verdict(delta, se, p, K)


def fmt(delta, se):
    return f"{delta:+.2f} ± {se:.2f}"


def report():
    d, recs = load()
    shifts = {c: cell_shift(d, c) for c in CELLS}
    print(f"k = {K}, pass iff |Δ − p| ≤ {T}·k·SE")
    for c in CELLS:
        for v in ("dense", "dense_out8"):
            if v in d.get(c, {}):
                o = a356.optimum(d[c][v], SEEDS)
                ps = " ".join("edge" if p is None else f"{p:+.2f}" for p in o["per_seed"])
                vx = "edge" if o["vertex"] is None else fmt(o["vertex"], o["se"])
                print(f"{c} {v:10s} vertex {vx} best {o['best']:+.1f} [{ps}] curve {o.get('curve')}")
    # plant
    mm = d.get("MMMM", {})
    plant_valid = False
    if PLANT[0] in mm and "dense" in mm:
        p, ref = a356.optimum(mm[PLANT[0]], PLANT[1]), a356.optimum(mm["dense"], SEEDS)
        if p["vertex"] is not None and ref["vertex"] is not None:
            dl, se = a356.shift(p, ref)
            ok, z = test(dl, se, PLANT[2])
            fire, z0 = test(dl, se, 0.0)
            plant_valid = ok == "pass" and fire == "FAIL"
            print(f"plant (MMMM dense lr ×2^0.375, seeds 4-6 vs 1-3): {fmt(dl, se)}; vs {PLANT[2]}: {ok} (z {z:+.2f}); "
                  f"vs 0: {fire} (z {z0:+.2f}); {'valid' if plant_valid else 'INVALID'}")
    cpu = sum(r.get("cpu", 0.0) for r in recs if not r.get("reused"))
    ctl = os.path.join(HERE, "results", "controls.json")
    cpu += json.load(open(ctl))["cpu"] if os.path.exists(ctl) else 0.0
    print(f"cost: {sum(1 for r in recs if not r.get('reused'))} fresh runs, {cpu / 3600:.3f} worker CPU-h "
          f"(controls included)")
    print()
    print("| cell | Δ ± SE | H_F | H_R | H_E | H_D | relative form: z per H_F, H_R, H_E, H_D |")
    print("|---|---|---|---|---|---|---|")
    for c in CELLS:
        s = shifts[c]
        if s is None:
            print(f"| {c} | unresolved | | | | | |")
            continue
        cols = []
        for f in FACTORS:
            ok, z = test(*s, HIST[c[FACTORS.index(f)]])
            cols.append(f"{HIST[c[FACTORS.index(f)]]:+.2f} {ok} ({z:+.1f})")
        rel = []
        for f in FACTORS:
            anchor = shifts["MMMM" if c[FACTORS.index(f)] == "M" else "UUUU"]
            if anchor is None:
                rel.append("–")
                continue
            ok, z = test(s[0] - anchor[0], math.hypot(s[1], anchor[1]) if c not in ("MMMM", "UUUU") else s[1], 0.0)
            rel.append("–" if c in ("MMMM", "UUUU") else f"{ok} ({z:+.1f})")
        print(f"| {c} | {fmt(*s)} | " + " | ".join(cols) + " | " + ", ".join(rel) + " |")
    print()
    if shifts["MMMM"] is None or shifts["UUUU"] is None:
        print("V0: unresolved (MMMM or UUUU missing)")
        return
    g = shifts["MMMM"][0] - shifts["UUUU"][0]
    se_g = math.hypot(shifts["MMMM"][1], shifts["UUUU"][1])
    ok, z = test(g, se_g, 0.0)
    print(f"V0: G = Δ_MMMM − Δ_UUUU = {fmt(g, se_g)}, vs 0: {ok} (z {z:+.2f}) -> "
          + ("reproduces" if ok == "FAIL" else "the μP out8 shift does not reproduce like-for-like; nothing to attribute"))
    if ok != "FAIL":
        return
    done = [c for c in CELLS if shifts[c] is not None]
    if len(done) < len(CELLS):
        A = np.array([[1] + [x(c, f) for f in FACTORS] for c in done], float)
        y = np.array([shifts[c][0] for c in done])
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        print(f"incomplete ({len(done)}/8 cells): additive LSQ rank {np.linalg.matrix_rank(A)} of 5, "
              + ", ".join(f"C_{f} = 2β = {2 * b:+.2f}" for f, b in zip(FACTORS, beta[1:])) + "; V1-V3 unresolved")
        return
    se_c = 0.25 * math.sqrt(sum(shifts[c][1] ** 2 for c in CELLS))
    con = {}
    for f in FACTORS:
        con[f] = sum(x(c, f) * shifts[c][0] for c in CELLS) / 4
    for p in PAIRS:
        con[p] = sum(x(c, p[0]) * x(c, p[1]) * shifts[c][0] for c in CELLS) / 4
    print(f"Σ_X C_X = {sum(con[f] for f in FACTORS):+.4f} (≡ G {g:+.4f}); SE_C = {se_c:.3f}; "
          f"{T}·k·SE_C = {T * K * se_c:.3f} (absent bound {ABSENT_BOUND})")
    passes = {}
    for f in FACTORS:
        ok, z = test(con[f], se_c, 0.0)
        passes[f] = ok == "pass"
        if ok == "FAIL":
            cls = "contributes" if np.sign(con[f]) == np.sign(g) else "opposes"
        elif plant_valid and T * K * se_c <= ABSENT_BOUND:
            cls = "absent"
        else:
            cls = "unresolved"
        print(f"V1 {f}: C_{f} = {fmt(con[f], se_c)}, vs 0: {ok} (z {z:+.2f}) -> {cls}")
        con[f + "_class"] = cls
    for p in PAIRS:
        ok, z = test(con[p], se_c, 0.0)
        passes[p] = ok == "pass"
        print(f"V3 I_{p}={ALIAS[p]}: {fmt(con[p], se_c)}, vs 0: {ok} (z {z:+.2f})"
              + ("" if ok == "pass" else f" -> interaction, aliased pair {p} = {ALIAS[p]}"))
    for f in FACTORS:
        sole = (con[f + "_class"] == "contributes" and all(passes[o] for o in FACTORS if o != f)
                and all(passes[p] for p in PAIRS))
        print(f"V2 H_{f} sole cause: {'yes' if sole else 'no'}")
    print()
    print("diagnostics at each (cell, variant)'s best seed-mean point, mean over seeds 1-3 "
          "(norm.weight mean, head W_eff RMS, eps share at steps 1/40/400: tok, out, layer-0 wq, w2, max group)")
    for c in CELLS:
        for v in ("dense", "dense_out8"):
            if c == "UUUU" or v not in d.get(c, {}):
                continue
            best = a356.optimum(d[c][v], SEEDS)["best"]
            rs = [r for r in recs if r.get("cell") == c and r["arch"] == v and r["h"] == best and "diag" in r]
            dg = [r["diag"] for r in rs if "eps_share@400" in r["diag"]]
            if not dg:
                continue
            line = f"{c} {v:10s} h={best:+.1f} norm {np.mean([q['norm_mean'] for q in dg]):.3f} " \
                   f"W_eff {np.mean([q['head_w_eff_rms'] for q in dg]):.4f}"
            for t in (1, 40, 400):
                e = [q[f"eps_share@{t}"] for q in dg]
                pick = [np.mean([q[n] for q in e]) for n in ("tok.weight__0", "out.weight__0",
                                                             "blocks.0.mixer.wq.weight__0", "blocks.0.mlp.w2.weight__0")]
                mx = max(e[0], key=lambda n: np.mean([q[n] for q in e]))
                line += f" | @{t} " + " ".join(f"{p:.1e}" for p in pick) + f" max {np.mean([q[mx] for q in e]):.1e} ({mx})"
            print(line)


if __name__ == "__main__":
    if "--edges" in sys.argv:
        print(edges(load()[0]))
    else:
        report()

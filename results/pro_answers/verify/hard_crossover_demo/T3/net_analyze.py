"""`net.py` rows: every group's logits change against the law read from init kernels, the joint law, the class
counts' width (in)dependence, and the gate's three parts.

    python net_analyze.py ROWS.json [ROWS.json ...]
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

C2 = 2 / math.pi
N0, V, P, MD = 32, 256, 128, 8
rows = [r for path in sys.argv[1:] for r in json.load(open(path))]
cell = defaultdict(lambda: defaultdict(list))
for r in rows:
    cell[r["group"]][r["n"]].append(r)
widths = sorted(cell["all"])
groups = [g for g in cell if g != "all"]


def ms(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), (v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan"))


def pred(r, kind):
    """RMS logits change from kernels.  ntk: tr K + c (N ||K e||^2 / e'K e - self); classes: tr K + c (row classes of
    the row-normalised gradient + column class of the column-normalised gradient)."""
    c = r["cls"]
    if kind == "ntk":
        tot = r["trK"] + C2 * (c["glob"]["total"] - c["glob"]["a"])
    elif kind == "classes":
        tot = r["trK"] + C2 * (c["row"]["b"] + c["col"]["c"] + c["row"]["d"])
    elif kind == "incoherent":
        tot = r["trK"]
    return r["lr"] * math.sqrt(max(tot, 0) / (P * V))


def slope(vals, ws):
    x = np.log(np.array(ws, dtype=float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return float((w * np.log(vals)).sum())


print("## each group's own step read at the logits: log(measured / law) per width (mean ± se over seeds), slopes")
print("group | " + " | ".join(str(w) for w in widths) + " || slope measured | NTK law | class law | incoherent only | own action")
tab = {}
for g in groups:
    line, meas, law, law2, inc, own = [], [], [], [], [], []
    for w in widths:
        rs = cell[g][w]
        a, se = ms([math.log(r["meas"]["logits"] / pred(r, "ntk")) for r in rs])
        b, _ = ms([math.log(r["meas"]["logits"] / pred(r, "classes")) for r in rs])
        line.append(f"{a:+.3f}±{se:.3f} ({b:+.3f})")
        meas.append(np.mean([r["meas"]["logits"] for r in rs]))
        law.append(np.mean([pred(r, "ntk") for r in rs]))
        law2.append(np.mean([pred(r, "classes") for r in rs]))
        inc.append(np.mean([pred(r, "incoherent") for r in rs]))
        own.append(np.mean([r["own"] for r in rs]))
    tab[g] = (meas, law)
    print(f"{g} | " + " | ".join(line) + f" || {slope(meas, widths):+.3f} | {slope(law, widths):+.3f} | "
          f"{slope(law2, widths):+.3f} | {slope(inc, widths):+.3f} | {slope(own, widths):+.3f}")

print("\n## measured classes of the sign step (a, b, c, d shares) and counts P_eff = c(n-1)a/b, V_eff = c(m-1)a/c, "
      "Q_eff = c(m-1)(n-1)a/d; in brackets the kernel surrogate's")
for g in ("out", "emb", "w2_1", "w2_0", "w1_1", "w3_0", "fd_0", "fu_0"):
    for w in widths:
        rs = cell[g][w]
        n_in, m = rs[0]["fan_in"], rs[0]["m"]
        s = {k: np.mean([r["cls"]["sign"][k] for r in rs]) for k in "abcd"}
        k = dict(b=np.mean([C2 * r["cls"]["row"]["b"] for r in rs]), c=np.mean([C2 * r["cls"]["col"]["c"] for r in rs]),
                 d=np.mean([C2 * r["cls"]["row"]["d"] for r in rs]))
        tot = sum(s.values())
        f = lambda num, den: (num / den if den > 1e-9 * s["a"] else float("inf"))    # noqa: E731
        print(f"{g} n={w} (m {m}, fan-in {n_in}): shares a {s['a']/tot:.3f} b {s['b']/tot:.3f} c {s['c']/tot:.3f} d {s['d']/tot:.3f}"
              f" | P_eff {f(C2*(n_in-1)*s['a'], s['b']):.1f} [{f(C2*(n_in-1)*s['a'], k['b']):.1f}]"
              f" V_eff {f(C2*(m-1)*s['a'], s['c']):.1f} [{f(C2*(m-1)*s['a'], k['c']):.1f}]"
              f" Q_eff {f(C2*(m-1)*(n_in-1)*s['a'], s['d']):.0f} [{f(C2*(m-1)*(n_in-1)*s['a'], k['d']):.0f}]"
              f" | P300 P_eff {1/max((np.mean([r['inv_p_raw'] for r in rs]) - 1/n_in)/(1+1/n_in), 1e-12):.1f}")

print("\n## the joint step at the logits")
print("width | measured | law: sqrt(c |sum_g lr K_g e / sigma_g|^2 + sum_g lr^2 (tr K_g - c self_g)) | with row-normalised "
      "gradients | quadrature of the groups | linear sum")
jm, jl, jr, jq, jlin = [], [], [], [], []
for w in widths:
    v = defaultdict(list)
    for i, a in enumerate(cell["all"][w]):
        seed = a["seed"]
        mine = [r for g in groups for r in cell[g][w] if r["seed"] == seed]
        noise = {k: sum(r["lr"] ** 2 * (r["trK"] - C2 * r["cls"][k]["a"]) for r in mine) / (P * V) for k in ("glob", "row")}
        v["m"].append(a["joint"]["meas"]["logits"])
        v["glob"].append(math.sqrt(C2 * a["joint"]["sum_glob"] ** 2 + noise["glob"]))
        v["row"].append(math.sqrt(C2 * a["joint"]["sum_row"] ** 2 + noise["row"]))
        v["q"].append(math.sqrt(sum(r["meas"]["logits"] ** 2 for r in mine)))
        v["lin"].append(sum(r["meas"]["logits"] for r in mine))
    a, se = ms(v["m"])
    e1, s1 = ms(np.log(np.array(v["m"]) / np.array(v["glob"])))
    e2, s2 = ms(np.log(np.array(v["m"]) / np.array(v["row"])))
    jm.append(a)
    jl.append(np.mean(v["glob"]))
    jr.append(np.mean(v["row"]))
    jq.append(np.mean(v["q"]))
    jlin.append(np.mean(v["lin"]))
    print(f"{w} | {a:.3f} ± {se:.3f} | {jl[-1]:.3f} (log ratio {e1:+.3f} ± {s1:.3f}) | {jr[-1]:.3f} ({e2:+.3f} ± {s2:.3f}) | "
          f"{jq[-1]:.3f} | {jlin[-1]:.3f}")
print("by doubling: measured " + " ".join(f"{math.log2(jm[i+1]/jm[i]):+.3f}" for i in range(len(widths) - 1))
      + " | law " + " ".join(f"{math.log2(jl[i+1]/jl[i]):+.3f}" for i in range(len(widths) - 1))
      + " | row law " + " ".join(f"{math.log2(jr[i+1]/jr[i]):+.3f}" for i in range(len(widths) - 1))
      + " | quadrature " + " ".join(f"{math.log2(jq[i+1]/jq[i]):+.3f}" for i in range(len(widths) - 1)))
print(f"slope over all widths: measured {slope(jm, widths):+.3f}, law {slope(jl, widths):+.3f}, row law {slope(jr, widths):+.3f}, "
      f"quadrature {slope(jq, widths):+.3f}, linear {slope(jlin, widths):+.3f}")

print("\n## the gate logit a_l = f_up f_down z_l: parts, closed forms (log(measured/closed) in brackets)")
for l in range(2):
    print(f"block {l}: width | f_down own (own action x sqrt(1 + phi)) | f_up own (P300) | upstream read through init f_down "
          f"(sqrt(N0/n) rms dz per group, in quadrature) | all measured | sqrt(D^2 + U^2 + N0/n rms(dz_all)^2) | slope pieces below")
    ser = defaultdict(list)
    for w in widths:
        out = defaultdict(list)
        for a in cell["all"][w]:
            seed = a["seed"]
            get = lambda g: next(r for r in cell[g][w] if r["seed"] == seed)        # noqa: E731
            fd, fu = get(f"fd_{l}"), get(f"fu_{l}")
            ip = max((fd["inv_p_raw"] - 1 / w) / (1 + 1 / w), 0)
            phi = C2 * (MD - 1) / w * (1 + (w - 1) * ip) / (1 + C2 * (w - 1) * ip)
            d_law = fd["own"] * math.sqrt(1 + phi)                                  # sigma_up sqrt(m_d) = 1
            ipu = max((fu["inv_p_raw"] - 1 / MD) / (1 + 1 / MD), 0)
            u_law = fu["lr"] * math.sqrt(MD * fu["s"] * (1 + C2 * (MD - 1) * ipu))
            ups = [get(g) for g in groups if g not in (f"fd_{l}", f"fu_{l}") and get(g)["meas"][f"a{l}"] > 0]
            r_meas = math.sqrt(sum(r["meas"][f"a{l}"] ** 2 for r in ups))
            r_law = math.sqrt(N0 / w) * math.sqrt(sum(r["meas"][f"z{l}"] ** 2 for r in ups))
            out["d"].append((fd["meas"][f"a{l}"], d_law))
            out["u"].append((fu["meas"][f"a{l}"], u_law))
            out["r"].append((r_meas, r_law))
            rj_law = math.sqrt(N0 / w) * a["joint"]["meas"][f"z{l}"]              # the joint upstream change, read at random
            out["all"].append((a["joint"]["meas"][f"a{l}"], math.sqrt(d_law ** 2 + u_law ** 2 + rj_law ** 2)))
            out["rj"].append((rj_law, rj_law))
            out["pd"].append(1 / ip if ip else float("inf"))
        txt = []
        for k in ("d", "u", "r", "all", "rj"):
            m_, c_ = np.mean([x[0] for x in out[k]]), np.mean([x[1] for x in out[k]])
            e, se = ms([math.log(x[0] / x[1]) for x in out[k]])
            ser[k].append(m_)
            ser[k + "_law"].append(c_)
            if k != "rj":
                txt.append(f"{m_:.3f} vs {c_:.3f} [{e:+.3f}±{se:.3f}]")
        ser["pd"].append(np.mean(out["pd"]))
        print(f"  {w} | " + " | ".join(txt) + f" | P_d {ser['pd'][-1]:.0f}")
    print("  slopes: " + ", ".join(f"{k} {slope(ser[k], widths):+.3f} (closed {slope(ser[k + '_law'], widths):+.3f})"
                                    for k in ("d", "u", "r", "all")))
    print("  doublings all: measured " + " ".join(f"{math.log2(ser['all'][i+1]/ser['all'][i]):+.3f}" for i in range(len(widths)-1))
          + " | closed " + " ".join(f"{math.log2(ser['all_law'][i+1]/ser['all_law'][i]):+.3f}" for i in range(len(widths)-1)))
    w = widths[-1]
    d2, u2, r2 = ser["d"][-1] ** 2, ser["u"][-1] ** 2, ser["rj"][-1] ** 2
    print("  joint upstream read sqrt(N0/n) rms(dz_all): " + " ".join(f"{v:.3f}" for v in ser["rj"])
          + f" (slope {slope(ser['rj'], widths):+.3f})")
    h = math.pi * ser["pd"][-1] / 2 - 1
    d_flat = d2 / (1 + h / w)
    print(f"  at width {w}: h_d {h:.0f}; (U^2 + R^2) n / (D_incoherent^2 n) = {(u2 + r2) / (d_flat * h / w):.2f} -> gate crossover "
          f"n_gate = h_d (1 + rho_U + rho_R) = {h * (1 + (u2 + r2) / (d_flat * h / w)):.0f}")

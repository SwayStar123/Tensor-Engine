"""The law against the diagnosis' rows (dense Llama, CPU sizes, 128 tokens, graph path).  Inputs read at init only:
each matrix' (n, m, s, P_eff) from `first_step_dense_T128.json`, V = 256, and the engine's exponents (lr n^-1, head
std n^-1).  No slope or level is fitted.

    python diag_compare.py DATA_DIR
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

C2 = 2 / math.pi
V, N0 = 256, 32
data = sys.argv[1]
rows = json.load(open(f"{data}/first_step_dense_T128.json"))
cell = defaultdict(lambda: defaultdict(list))
for r in rows:
    cell[r["name"]][r["ratio"]].append(r)
ratios = sorted(cell["all"])


def inv_p(r):
    return max((r["inv_p"] - 1 / r["n"]) / (1 + 1 / r["n"]), 0.0)


def big_r(n, m, ip, iv):
    """R = 1 + c(n-1)/P + c(m-1)/V_eff + c(m-1)(n-1)/(P V_eff)."""
    return 1 + C2 * (n - 1) * ip + C2 * (m - 1) * iv + C2 * (m - 1) * (n - 1) * ip * iv


def inv_v(name, width):
    """Structural fan-out count: the stream writers are read by the head's iid columns (V); a reader's output is
    read through one more random matrix of the stream's width first (1/V_eff = 1/width + 1/V, unit gain moments)."""
    return 1 / V if name.endswith(("wo.weight", "w2.weight")) else 1 / width + 1 / V


def mean(name, q, key):
    return float(np.mean([r[key] for r in cell[name][q]]))


def shape(name, q):
    """The law's logits change up to the width-independent backward gain: lr * sigma_out(n) * sqrt(s m n R)."""
    rs = cell[name][q]
    r = rs[0]
    ip = float(np.mean([inv_p(x) for x in rs]))
    s = mean(name, q, "s")
    width = N0 * q
    return r["lr"] * (math.sqrt(N0) / width) * math.sqrt(s * r["m"] * r["n"] * big_r(r["n"], r["m"], ip, inv_v(name, width)))


def slope(vals, qs):
    x = np.log(np.array(qs, dtype=float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return float((w * np.log(vals)).sum())


print("## per matrix: the logits' change of its own first step, slope over widths 32,128,512 and by doubling")
print("name | measured 32-128-512 | law | own-action law (P300 alone) | random-read (own - 1/2) | doublings measured | law")
err = []
kinds = defaultdict(list)
for name in sorted(cell):
    if name in ("all", "out.weight"):
        continue
    meas = [mean(name, q, "logits") for q in ratios]
    law = [shape(name, q) for q in ratios]
    own = [mean(name, q, "predicted") for q in ratios]
    w = [ratios.index(q) for q in (1, 4, 16)]
    sm, sl = slope([meas[i] for i in w], (1, 4, 16)), slope([law[i] for i in w], (1, 4, 16))
    so = slope([own[i] for i in w], (1, 4, 16))
    dm = [math.log2(meas[i + 1] / meas[i]) for i in range(len(ratios) - 1)]
    dl = [math.log2(law[i + 1] / law[i]) for i in range(len(ratios) - 1)]
    err.append(sm - sl)
    kinds[name.split(".")[-2]].append((sm, sl, so, dm, dl))
    print(f"{name} | {sm:+.3f} | {sl:+.3f} | {so:+.3f} | {so - .5:+.3f} | " + " ".join(f"{v:+.2f}" for v in dm) + " | "
          + " ".join(f"{v:+.2f}" for v in dl))
err = np.array(err)
print(f"all 28 matrices: measured - law slope: mean {err.mean():+.3f}, rms {math.sqrt((err**2).mean()):.3f}, "
      f"min {err.min():+.3f}, max {err.max():+.3f}")
print("\n## by kind (mean over the 4 blocks)")
for kind, v in kinds.items():
    sm, sl, so = (float(np.mean([x[i] for x in v])) for i in range(3))
    dm, dl = np.mean([x[3] for x in v], 0), np.mean([x[4] for x in v], 0)
    print(f"{kind}: measured {sm:+.3f} law {sl:+.3f} (own-action {so:+.3f}, own - 1/2 {so - .5:+.3f}) | doublings measured "
          + " ".join(f"{x:+.2f}" for x in dm) + " | law " + " ".join(f"{x:+.2f}" for x in dl))

print("\n## levels with no free constant: the last block's w2 (its only path to the logits is the final norm and head)")
print("width | rms(h_final) from the branches' s | law | measured | log(measured/law)")
for q in ratios:
    var = 1.0 + sum(mean(f"blocks.{l}.mixer.wo.weight", q, "s") + mean(f"blocks.{l}.mlp.w2.weight", q, "s") for l in range(4))
    name = "blocks.3.mlp.w2.weight"
    law = shape(name, q) / math.sqrt(var)
    m = mean(name, q, "logits")
    print(f"{N0 * q} | {math.sqrt(var):.3f} | {law:.3f} | {m:.3f} | {math.log(m / law):+.3f}")
print("the last block's wo, direct path only (it also acts through the last MLP, so this is a lower bound)")
for q in ratios:
    var = 1.0 + sum(mean(f"blocks.{l}.mixer.wo.weight", q, "s") + mean(f"blocks.{l}.mlp.w2.weight", q, "s") for l in range(4))
    name = "blocks.3.mixer.wo.weight"
    print(f"{N0 * q} | law {shape(name, q) / math.sqrt(var):.3f} | measured {mean(name, q, 'logits'):.3f}")

print("\n## crossover fans per matrix at the largest width's P_eff (kappa = m/n): h = pi P/2 - 1 (own action), "
      "n1 = (pi/2)/(1/P + kappa/V_eff), n2 = P + V_eff/kappa")
for name in ("blocks.0.mixer.wo.weight", "blocks.0.mlp.w2.weight", "blocks.3.mixer.wo.weight", "blocks.3.mlp.w2.weight",
             "blocks.0.mixer.wq.weight", "blocks.0.mlp.w1.weight"):
    q = ratios[-1]
    r = cell[name][q][0]
    ip = float(np.mean([inv_p(x) for x in cell[name][q]]))
    kappa = r["m"] / r["n"]
    iv = inv_v(name, N0 * q)
    print(f"{name}: P_eff {1/ip:.1f} h {math.pi/(2*ip) - 1:.0f} | fan-in n1 {(math.pi/2)/(ip + kappa*iv):.0f} n2 {1/ip + 1/(iv*kappa):.0f}"
          f"  (V_eff {1/iv:.0f} at width {N0*q})")

# joint brackets on the watch rows (every group, widths 32, 128, 512)
watch = json.load(open(f"{data}/watch_dense_default.json"))
by = defaultdict(lambda: defaultdict(list))
for r in watch:
    by[r["group"]][r["ratio"]].append(r["changes"]["out.weight"])
print("\n## the joint row (watch_dense_default.json): measured against the law's brackets")
print("width | measured all | quadrature of the groups | linear sum | law lower (only fully coherent parts add) | "
      "law upper (row- and column-coherent parts add too)")
out = {k: [] for k in ("meas", "quad", "lin", "lo", "hi")}
for q in (1, 4, 16):
    width = N0 * q
    L = {g: float(np.mean(v[q])) for g, v in by.items() if g != "all"}
    lin, quad = sum(L.values()), math.sqrt(sum(v * v for v in L.values()))
    coh = rowc = colc = inc = notcoh = 0.0
    for g, lv in L.items():
        if g == "out.weight":
            r = cell[g][q][0]
            ip = float(np.mean([inv_p(x) for x in cell[g][q]]))
            fb, fc, fd = 0.0, 0.0, 1 - 1 / (1 + C2 * (r["n"] - 1) * ip)           # its row term is its aligned change
        elif g in cell:
            r = cell[g][q][0]
            ip = float(np.mean([inv_p(x) for x in cell[g][q]]))
            iv = inv_v(g, width)
            n, m = r["n"], r["m"]
            R = big_r(n, m, ip, iv)
            fb, fc, fd = C2 * (n - 1) * ip / R, C2 * (m - 1) * iv / R, C2 * (m - 1) * (n - 1) * ip * iv / R
        elif g == "tok.weight":
            fb, fd = 0.0, 0.0
            fc = 1 - 1 / (1 + C2 * (width - 1) / (V * 128 / 101.0))               # fan-out law, 101 distinct tokens
        else:                                                                      # gains: incoherent at these sizes
            fb = fc = fd = 0.0
        coh += lv * math.sqrt(fd)
        rowc += lv * math.sqrt(fb)
        colc += lv * math.sqrt(fc)
        inc += lv * lv * (1 - fb - fc - fd)
        notcoh += lv * lv * (1 - fd)
        if q == 16 and g in ("blocks.0.mlp.w2.weight", "blocks.0.mixer.wq.weight", "out.weight", "tok.weight"):
            print(f"   fractions at 512, {g}: a {1-fb-fc-fd:.2f} b {fb:.2f} c {fc:.2f} d {fd:.2f}")
    out["meas"].append(float(np.mean(by["all"][q])))
    out["quad"].append(quad)
    out["lin"].append(lin)
    out["lo"].append(math.sqrt(coh ** 2 + notcoh))
    out["hi"].append(math.sqrt(coh ** 2 + rowc ** 2 + colc ** 2 + inc))
for i, q in enumerate((1, 4, 16)):
    print(f"{N0*q} | {out['meas'][i]:.1f} | {out['quad'][i]:.1f} | {out['lin'][i]:.1f} | {out['lo'][i]:.1f} | {out['hi'][i]:.1f}")
for k in ("meas", "quad", "lin", "lo", "hi"):
    print(f"slope 32-128-512 {k}: {slope(out[k], (1, 4, 16)):+.3f}; 32-128 {math.log(out[k][1]/out[k][0])/math.log(4):+.3f}; "
          f"128-512 {math.log(out[k][2]/out[k][1])/math.log(4):+.3f}")

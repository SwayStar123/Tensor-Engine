"""Tables of `peff.py` rows: per law, B and matrix kind, P_eff (1 / the kind's mean 1/P_eff per seed; mean +- se over
seeds), its Gram-only count, h, the law's secant slope 256->2048; token stats; the fit 1/P_eff = a + b/B per seed.

    python analyze_peff.py ROWS.json [...]
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

from law import secant

KINDS = ("QKV b0", "QKV deeper", "w1w3 b0", "w1w3 deeper", "w2", "wo", "head")


def kind(name):
    if name == "out":
        return "head"
    b0 = name.startswith("blocks.0.")
    if name.endswith(("wq", "wk", "wv")):
        return "QKV b0" if b0 else "QKV deeper"
    if name.endswith(("w1", "w3")):
        return "w1w3 b0" if b0 else "w1w3 deeper"
    return name.rsplit(".", 1)[1]


def ms(v):
    v = np.asarray(v, float)
    return v.mean(), (v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan"))


def main():
    rows = [r for p in sys.argv[1:] for r in json.load(open(p))]
    laws = list(dict.fromkeys(r["law"] for r in rows))
    fields = ("inv_p", "inv_p_gram")
    head_fields = ("inv_p", "inv_p_target", "inv_p_sum", "inv_p_sub256", "inv_p_gram")
    out = {}
    for law in laws:
        R = [r for r in rows if r["law"] == law]
        Bs = sorted({r["batch"] for r in R})
        seeds = sorted({r["seed"] for r in R})
        print(f"\n## {law}  (seeds {seeds})")
        print("token stats (mean over seeds): B | ids: P, sum c^2/P^2, 1/that, sum c^3/(P sum c^2), distinct | targets: same")
        for B in Bs:
            st = [r["stats"] for r in R if r["batch"] == B and r["name"] == "out"]
            line = []
            for side in ("ids", "targets"):
                c2 = np.mean([s[side]["c2"] for s in st])
                line.append(f"{st[0][side]['P']} {c2:.3e} {1 / c2:.0f} {np.mean([s[side]['c3'] for s in st]):.3e} "
                            f"{np.mean([s[side]['distinct'] for s in st]):.0f}")
            print(f"  B={B:2d} | " + " | ".join(line) + f" | loss {np.mean([r['loss'] for r in R if r['batch'] == B and r['name'] == 'out']):.3f}")
        print("kind | B | P_eff mean ± se (range over matrices) | Gram-only P | h | secant 256-2048")
        for k in KINDS:
            for B in Bs:
                cell = [r for r in R if r["batch"] == B and kind(r["name"]) == k]
                if not cell:
                    continue
                per_seed = {f: [1 / np.mean([r[f] for r in cell if r["seed"] == s]) for s in seeds] for f in fields}
                per_mat = defaultdict(list)
                for r in cell:
                    per_mat[r["name"]].append(r["inv_p"])
                mats = [1 / np.mean(v) for v in per_mat.values()]
                P, se = ms(per_seed["inv_p"])
                G, gse = ms(per_seed["inv_p_gram"])
                zero = sum(r["zero_rows"] for r in cell)
                out[law, k, B] = dict(P=P, se=se, gram=G, gram_se=gse)
                print(f"  {k:11s} | {B:2d} | {P:9.1f} ± {se:7.1f} ({min(mats):.0f}-{max(mats):.0f}) | {G:9.1f} ± {gse:6.1f}"
                      f" | {math.pi * P / 2 - 1:9.0f} | {secant(256, 2048, 1 / P):+.3f}" + (f" | zero rows {zero}" if zero else ""))
        print("head readings, P_eff mean ± se: B | uniform-row | target-weighted | ratio of sums | 256-row subset | Gram-only")
        for B in Bs:
            cell = [r for r in R if r["batch"] == B and r["name"] == "out"]
            print(f"  B={B:2d} | " + " | ".join("{:.0f} ± {:.0f}".format(*ms([1 / r[f] for r in cell])) for f in head_fields))
        print("fit 1/P_eff = a + b/B per seed (least squares over B), mean ± se over seeds; a in 1e-5")
        for k in KINDS:
            fits = []
            for s in seeds:
                pts = [(B, np.mean([r["inv_p"] for r in R if r["batch"] == B and r["seed"] == s and kind(r["name"]) == k]))
                       for B in Bs]
                A = np.array([[1, 1 / B] for B, _ in pts])
                fits.append(np.linalg.lstsq(A, np.array([v for _, v in pts]), rcond=None)[0])
            fits = np.array(fits)
            a, ase = ms(fits[:, 0] * 1e5)
            b, bse = ms(fits[:, 1])
            resid = max(abs(1 / np.mean([r["inv_p"] for r in R if r["batch"] == B and kind(r["name"]) == k])
                            / (1 / (fits[:, 0].mean() + fits[:, 1].mean() / B)) - 1) for B in Bs)
            print(f"  {k:11s} a = {a:8.2f} ± {ase:6.2f}  (1/a = {1e5 / a if a > 0 else float('inf'):.0f})   "
                  f"b = {b:.3e} ± {bse:.1e} (1/b = {1 / b:.0f})   max |P_fit/P - 1| over B {resid:.3f}")
    json.dump([dict(law=l, kind=k, B=B, **v) for (l, k, B), v in out.items()], open("peff_table.json", "w"), indent=0)


if __name__ == "__main__":
    main()

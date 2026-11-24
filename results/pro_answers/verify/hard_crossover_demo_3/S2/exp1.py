"""Predicted (FD lr-Hessian weights, seed set A) vs measured (optimum shift under a planted mis-scaling, seed set B)."""
import sys, json, numpy as np
from toys import LinToy, MlpToy
from wlib import curves, weights_fd, shifts, jack, argmin_parab
from scan import coarse

H_PLANT, N0 = 300.0, 256.0
WIDTHS = [512, 1024, 2048]
PLANT = [0.5 * np.log2((1 + H_PLANT / n) / (1 + H_PLANT / N0)) for n in WIDTHS]   # delta_g(n) = log2 r_g(n)
OFFS = [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0] + PLANT


def regret(Lm, sgrid, offs, G):
    """Transfer regret L_d(s0) - min_s L_d(s), s0 = rule optimum, per group/offset."""
    s0 = argmin_parab(sgrid, Lm[0])
    out = np.zeros((G, len(offs)))
    for g in range(G):
        for j in range(len(offs)):
            row = Lm[1 + g * len(offs) + j]
            i = int(np.argmin(row))
            if i < 2 or i > len(sgrid) - 3:
                out[g, j] = np.nan
                continue
            c = np.polyfit(sgrid[i - 2:i + 3], row[i - 2:i + 3], 2)
            out[g, j] = np.interp(s0, sgrid, row) - (c[2] - c[1] ** 2 / (4 * c[0]))
    return out


def case(toy, mult, tag, nseed, out, half=3.0):
    G = toy.G
    c = coarse(toy, mult)
    sgrid = c + np.arange(-half, half + 0.01, 0.25)
    A = curves(toy, mult, sgrid, OFFS, range(100, 100 + nseed))
    B = curves(toy, mult, sgrid, OFFS, range(500, 500 + nseed))
    res = dict(tag=tag, mult=list(map(float, mult)), nseed=nseed, offs=OFFS)
    for b in (0.25, 0.5, 1.0):
        v, se = jack(lambda Lm: np.concatenate([weights_fd(Lm, sgrid, OFFS, G, a_steps=2, b=b)[0],
                                                [weights_fd(Lm, sgrid, OFFS, G, a_steps=2, b=b)[1]]]), A)
        res[f"w_b{b}"], res[f"w_b{b}_se"] = v[:G].tolist(), se[:G].tolist()
        res[f"c_b{b}"], res[f"c_b{b}_se"] = float(v[G]), float(se[G])
    sh, sh_se = jack(lambda Lm: shifts(Lm, sgrid, OFFS, G), B)
    rg, rg_se = jack(lambda Lm: regret(Lm, sgrid, OFFS, G), B)
    res.update(shift=sh.tolist(), shift_se=sh_se.tolist(), regret=rg.tolist(), regret_se=rg_se.tolist(),
               sstar=float(argmin_parab(sgrid, A.mean(0)[0])), Lmin=float(A.mean(0)[0].min()))
    out.write(json.dumps(res) + "\n")
    out.flush()
    w, wse, cc = np.array(res["w_b0.5"]), np.array(res["w_b0.5_se"]), res["c_b0.5"]
    print(f"== {tag} mult {mult} seeds {nseed}+{nseed} s* {res['sstar']:.2f} Lmin {res['Lmin']:.4f} c=1'H1 {cc:.4f}({res['c_b0.5_se']:.4f})")
    for b in (0.25, 0.5, 1.0):
        print(f"   w (b={b}): " + " ".join("%s %+.3f(%.3f)" % (toy.names[g], res[f'w_b{b}'][g], res[f'w_b{b}_se'][g]) for g in range(G)))
    for g in range(G):
        print(f"   group {toy.names[g]}: delta | shift measured | predicted -w*delta | regret measured | predicted c w^2 d^2/2")
        for j, d in enumerate(OFFS):
            lab = "" if j < 6 else f"  <- planted h=300, n0=256, n={WIDTHS[j - 6]}"
            print("     %+.3f | %+.3f(%.3f) | %+.3f(%.3f) | %.5f(%.5f) | %.5f%s" % (
                d, sh[g, j], sh_se[g, j], -w[g] * d, wse[g] * abs(d), rg[g, j], rg_se[g, j], 0.5 * cc * (w[g] * d) ** 2, lab))
    sys.stdout.flush()


if __name__ == "__main__":
    which = sys.argv[1]
    with open(f"exp1_{which}.jsonl", "w") as out:
        if which == "lin":
            toy = LinToy()
            case(toy, [0.0, -5.0], "lin-rule", 8, out)
            case(toy, [8.0, -5.0], "lin-Efast", 8, out)
            case(toy, [-10.0, -5.0], "lin-Eslow", 24, out)
        if which == "lin2":
            toy = LinToy()
            case(toy, [-12.0, -5.0], "lin-Eslow12", 24, out)
            case(toy, [-9.0, -5.0], "lin-Eslow9", 24, out)
        if which == "mlp":
            toy = MlpToy()
            case(toy, [0.0, -3.0, -3.0], "mlp-rule", 12, out, half=2.5)
        if which == "mlp2":
            toy = MlpToy()
            case(toy, [0.0, -8.0, -3.0], "mlp-W1slow", 12, out, half=2.5)
            case(toy, [6.0, -3.0, -3.0], "mlp-Efast", 12, out, half=2.5)

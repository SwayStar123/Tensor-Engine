"""Scan the rule constants (per-group base multipliers): FD weights w_g with jackknife SE; sum-to-one check."""
import sys, json, numpy as np
from toys import LinToy, MlpToy, run
from wlib import curves, weights_fd, jack, argmin_parab

OFFS = [-1.0, -0.5, 0.5, 1.0]


def coarse(toy, mult):
    s = np.arange(-14, 3, 1.0)
    L = np.mean([run(toy, s[:, None] + np.asarray(mult)[None], sd) for sd in (0, 1)], 0)
    return s[int(np.argmin(L))]


def measure(toy, mult, seeds, tag, out):
    c = coarse(toy, mult)
    sgrid = c + np.arange(-2.5, 2.51, 0.25)
    tab = curves(toy, mult, sgrid, OFFS, seeds)
    def f(Lm):
        w, H11, Hgg, ss = weights_fd(Lm, sgrid, OFFS, toy.G)
        return np.concatenate([w, [w.sum(), H11, ss, Lm[0].min()], Hgg])
    v, se = jack(f, tab)
    G = toy.G
    row = dict(tag=tag, mult=list(map(float, mult)), w=v[:G].tolist(), w_se=se[:G].tolist(), wsum=v[G], wsum_se=se[G],
               H11=v[G + 1], H11_se=se[G + 1], sstar=v[G + 2], Lmin=v[G + 3], Hgg=v[G + 4:].tolist(), Hgg_se=se[G + 4:].tolist())
    out.write(json.dumps(row) + "\n")
    out.flush()
    print(tag, "mult", mult, "s* %.2f Lmin %.4f H11 %.4f(%.4f)" % (v[G + 2], v[G + 3], v[G + 1], se[G + 1]),
          "w", " ".join("%+.3f(%.3f)" % (v[i], se[i]) for i in range(G)), "sum %.3f(%.3f)" % (v[G], se[G]),
          "sqrt(Hgg/H11)", " ".join("%.2f" % np.sqrt(max(v[G + 4 + i], 0) / v[G + 1]) for i in range(G)), flush=True)


if __name__ == "__main__":
    which = sys.argv[1]
    seeds = range(10, 18)
    with open(f"scan_{which}.jsonl", "w") as out:
        if which == "lin":
            toy = LinToy()
            for mE in (-10, -8, -6, -3, 0, 3, 6, 8, 10):
                measure(toy, [mE, -5.0], seeds, "lin", out)
        if which == "mlp":
            toy = MlpToy()
            for g in range(3):
                for d in (-6, -4, -2, 0, 2, 4):
                    if d == 0 and g > 0:
                        continue
                    m = [0.0, -3.0, -3.0]
                    m[g] += d
                    measure(toy, m, seeds, "mlp", out)

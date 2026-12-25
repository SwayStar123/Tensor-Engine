"""F200-V33 analysis: per-arm slopes of log F (mean +- SE over seeds) per window, against the conditional model, plus
two closed laws at the measured logit RMS: ds i.i.d. (p-free) and ds = J_p g (the logits' change carrying p, as the
propagated part W sign(W^T J_p g) does).

    python fleet/V33/analyse.py fleet/V33/results.json
"""
import json
import sys

import numpy as np
from scipy.special import softmax

WINDOWS = ((2, 4, 8), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (2, 4, 8, 16, 32, 64))
N, DRAWS = 32, 4000


def slope(ratios, ys):
    x = np.log(ratios)
    return np.polyfit(x, np.log(ys), 1)[0]


def law(sigma, carry):
    rng = np.random.default_rng(0)
    p = softmax(rng.standard_normal((DRAWS, N)) * sigma, axis=1)
    jac = lambda v: p * (v - (p * v).sum(-1, keepdims=True))
    ds = rng.standard_normal((DRAWS, N))
    if carry:
        ds = jac(ds)
    return N * np.sqrt((jac(ds) ** 2).mean() / (ds ** 2).mean())


def main(path):
    res = json.load(open(path))
    for win, (m, se) in res.get("model", {}).items():
        print(f"model {win:22s} {m:+.3f} ({se:.3f})")
    meas = res["measured"]
    print("arm        window               slope +- SE (3 seeds)   | law iid  law J_p g  (at measured s rms)")
    for arm, d in meas.items():
        seeds = len(d["2"])
        for win in WINDOWS:
            per = [slope(win, [d[str(r)][k]["F"] for r in win]) for k in range(seeds)]
            sig = [np.mean([x["s"] for x in d[str(r)]]) for r in win]
            li = slope(win, [law(s, False) for s in sig])
            lj = slope(win, [law(s, True) for s in sig])
            print(f"{arm:10s} {str(win):22s} {np.mean(per):+.3f} +- {np.std(per, ddof=1) / np.sqrt(seeds):.3f}"
                  f"              | {li:+.3f}  {lj:+.3f}")
        for r in (2, 8, 64):
            x = d[str(r)]
            print(f"   width {32 * r:5d}: s rms {np.mean([v['s'] for v in x]):.3f}  pmax {np.mean([v['pmax'] for v in x]):.3f}"
                  f"  ds {np.mean([v['ds'] for v in x]):.2e}  corr(|ds|,pmax) {np.mean([v['corr'] for v in x]):+.2f}")


if __name__ == "__main__":
    main(sys.argv[1])

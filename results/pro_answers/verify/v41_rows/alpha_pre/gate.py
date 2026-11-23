"""The release gate (`Check.failure` / `seeds_needed` at SMALL_SIZES, level ERROR_RATE / TESTS) on sweep.py's rows, per
depth window: the check's statistic (`validate.fit`) against the engine's -2 and against planted wrong exponents, as
measured and with the derivation's null block (`onset.block_null`: block 0 of enc.attn) left out of the block mean."""
import json, sys
from collections import defaultdict
import numpy as np
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, Check, fit

TESTS = 4000        # an upper count of the V4.1 conformance checks (Bonferroni; fewer tests only narrow the margin)
rows = [json.loads(l) for l in open(sys.argv[1])]
data = defaultdict(dict)
for r in rows:
    for name, g in r["g"].items():
        data[name].setdefault(r["depth"], {})[r["seed"]] = [g[k] for k in sorted(g, key=int)]
level = ERROR_RATE / TESTS


def verdict(f, seeds, exponent):
    c = Check("param", "", exponent, f.slope, f.se, seeds)
    if c.failure(SMALL_SIZES, level):
        return "FAILS"
    n = c.seeds_needed(SMALL_SIZES, level)
    return "passes" if n is None else f"underpowered ({n})"


for name in sys.argv[2].split(","):
    print(name)
    for window in sys.argv[3].split(","):
        depths = [int(x) for x in window.split("-")]
        seeds = sorted(set.intersection(*(set(data[name][L]) for L in depths)))
        for drop in ((False, True) if name.startswith("enc.attn") else (False,)):
            per = [[float(np.mean(data[name][L][s][1 if drop else 0:])) for s in seeds] for L in depths]
            f = fit(np.log(np.array(depths, dtype=float)), per, 2)
            print(f"  depths {depths} seeds {len(seeds)}{' null block left out' if drop else ''}: slope {f.slope:+.2f} "
                  f"se {f.se:.3f}: " + ", ".join(f"against {e:+.1f} {verdict(f, len(seeds), e)}"
                                                 for e in (-2.0, -1.5, -1.0, -2.5, -3.0)))

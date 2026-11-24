"""Per-block law 16 -> 32: seed-mean RMS of blocks 1..L-1 at depth 16 (48 seeds, blocks_48.pkl) and 32 (12 seeds,
blocks_12_d32.pkl), with a bootstrap over seeds (2.5%, 97.5%); block 0 and the last block's ratio to the bulk at 32."""
import pickle

import numpy as np

a, b = (pickle.load(open(f"data/{f}", "rb")) for f in ("blocks_48.pkl", "blocks_12_d32.pkl"))
rng = np.random.default_rng(0)
for s in ("enc", "dec"):
    for k in ("attn", "moe"):
        for f in ("alpha_pre", "base_pre", "fn_pre"):
            def ms(runs, L):
                return np.array([[r[(s, k, i)][f] ** (2 if f == "alpha_pre" else 1) for i in range(1, L)] for r in runs])
            x, y = ms(a[16], 16), ms(b[32], 32)
            slope = lambda u, v: np.log(v.mean() / u.mean()) / 2 / np.log(2)  # noqa: E731
            boot = [slope(x[rng.integers(0, len(x), len(x))], y[rng.integers(0, len(y), len(y))]) for _ in range(2000)]
            bulk = np.sqrt(np.median(y.mean(0)))
            first = np.sqrt(np.mean([r[(s, k, 0)][f] ** (2 if f == "alpha_pre" else 1) for r in b[32]]))
            print(f"{s}.{k} {f}: 16->32 {slope(x, y):+.2f} [{np.quantile(boot, .025):+.2f}, {np.quantile(boot, .975):+.2f}]"
                  f"  first/bulk {first / bulk:.2g}  last/bulk {np.sqrt(y.mean(0)[-1]) / bulk:.2g}")

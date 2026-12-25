"""F200-V27: the PREREG statistics from exposure.py's routed.json and uniform.json. Usage: python fleet/V27/analyze.py DIR"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def load(path):
    r = json.loads(Path(path).read_text())
    counts = np.array([[s["counts"] for s in log] for log in r["seeds"].values()], float)  # seed, step, layer, expert
    return r, counts / r["config"]["expected_per_expert"]


def main(d):
    r, share = load(Path(d) / "routed.json")
    _, null = load(Path(d) / "uniform.json")
    assert np.allclose(share.mean(-1), 1.0) and np.allclose(null.mean(-1), 1.0)   # counts sum to B*T*k each layer
    null_ratio = null.max(-1)
    q99 = float(np.quantile(null_ratio, 0.99))
    print(f"control: max/mean median {np.median(null_ratio):.3f}, q99 {q99:.3f}, share range "
          f"[{null.min():.3f}, {null.max():.3f}], CV median {np.median(null.std(-1)):.3f}")
    verdicts = []
    for s, seed in enumerate(r["seeds"]):
        log = r["seeds"][seed]
        for layer in range(share.shape[2]):
            x = share[s, :, layer]
            ratio = x.max(-1)
            early, late = x[:50].mean(0), x[150:].mean(0)
            print(f"seed {seed} layer {layer}: max/mean median {np.median(ratio):.3f} (step0 {ratio[0]:.3f}, "
                  f"max {ratio.max():.3f}), CV median {np.median(x.std(-1)):.3f}, min share over steps "
                  f"{x.min():.3f}; share first50 {np.round(early, 3).tolist()} last50 {np.round(late, 3).tolist()}")
            hold = np.median(ratio) <= q99 and ((late >= 0.75) & (late <= 1.25)).all()
            fail = np.median(ratio) > q99 or ((late < 0.5) | (late > 1.5)).any()
            verdicts.append("HOLDS" if hold else "FAILS" if fail else "APPROX")
        print(f"seed {seed}: balance |max| over run {max(s['balance_abs_max'] for s in log)}, requires_grad "
              f"{any(s['balance_requires_grad'] for s in log)}, loss {log[0]['loss']:.3f} -> {log[-1]['loss']:.3f}, "
              f"indexer {log[-1]['indexer']:.4f}")
    print("verdicts per seed/layer:", verdicts)


if __name__ == "__main__":
    main(sys.argv[1])

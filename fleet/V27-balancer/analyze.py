"""F200-V27's statistics (fleet/V27/PREREG.md) for one exposure.py output against the uniform control, with the
balancer's own readings. Usage: python fleet/V27-balancer/analyze.py ROUTED.json UNIFORM.json"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np


def load(path):
    r = json.loads(gzip.open(path, "rt").read() if str(path).endswith(".gz") else Path(path).read_text())
    counts = np.array([[s["counts"] for s in log] for log in r["seeds"].values()], float)  # seed, step, layer, expert
    return r, counts / r["config"]["expected_per_expert"]


def main(routed, uniform):
    r, share = load(routed)
    _, null = load(uniform)
    assert np.allclose(share.mean(-1), 1.0) and np.allclose(null.mean(-1), 1.0)   # counts sum to B*T*k each layer
    q99 = float(np.quantile(null.max(-1), 0.99))
    print(f"{Path(routed).name}: {r['config']}")
    print(f"control: max/mean median {np.median(null.max(-1)):.3f}, q99 {q99:.3f}")
    verdicts = []
    for s, seed in enumerate(r["seeds"]):
        log = r["seeds"][seed]
        for layer in range(share.shape[2]):
            x = share[s, :, layer]
            ratio = x.max(-1)
            late = x[-50:].mean(0)
            ties = {kind: float(np.mean([step["ties"][layer][kind] for step in log])) for kind in log[0]["ties"][layer]}
            print(f"seed {seed} layer {layer}: max/mean median {np.median(ratio):.3f} (first50 "
                  f"{np.median(ratio[:50]):.3f}, last50 {np.median(ratio[-50:]):.3f}), worst share over steps "
                  f"{x.min():.3f} (last50 {x[-50:].min():.3f}); share last50 {np.round(late, 3).tolist()}; final bias "
                  f"{np.round(log[-1]['balance'][layer], 3).tolist()}; tie rate {ties}")
            hold = np.median(ratio) <= q99 and ((late >= 0.75) & (late <= 1.25)).all()
            fail = np.median(ratio) > q99 or ((late < 0.5) | (late > 1.5)).any()
            verdicts.append("HOLDS" if hold else "FAILS" if fail else "APPROX")
        spreads = [step["trainer_spread"] for step in log]
        if spreads[0] is not None:      # the trainer's logged spread is the counted one
            assert np.allclose([p[0] for p in spreads], share[s].max((-1, -2)))
            assert np.allclose([p[1] for p in spreads], share[s].min((-1, -2)))
        print(f"seed {seed}: bias |max| {max(step['balance_abs_max'] for step in log):.3f}, balance loss "
              f"{log[0]['balance_loss']:.2e} -> {log[-1]['balance_loss']:.2e}, loss {log[0]['loss']:.3f} -> "
              f"{log[-1]['loss']:.3f}")
    print("verdicts per seed/layer:", verdicts)


if __name__ == "__main__":
    main(*sys.argv[1:3])

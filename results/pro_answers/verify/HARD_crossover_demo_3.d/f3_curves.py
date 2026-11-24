"""Focus 3 (executed): class-conditional lr curves of the engine-rendered toy of `f2_exec.py`: per group g, the seed-mean
final loss at the shared optimum with g's lr moved u octaves, u = -5.5 .. 3.5 in quarter octaves. `f3_scan.py shape`
reads the scan's statistic on them.

    python f3_curves.py S0 [SEEDS] > out/f3_curves.json
"""
import json
import sys

import numpy as np

import f2_exec

s0 = float(sys.argv[1])
seeds = range(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
grid = np.arange(-5.5, 3.5001, 0.25)
out = {}
for g, name in enumerate(f2_exec.GROUPS):
    mean = [float(np.mean([f2_exec.final_loss(seed, np.full(3, s0) + u * np.eye(3)[g]) for seed in seeds])) for u in grid]
    out[name] = (grid.tolist(), mean)
    print(name, np.round(mean, 4).tolist(), file=sys.stderr, flush=True)
print(json.dumps(out))

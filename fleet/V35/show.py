import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import cpu_shape
from experiments.demos import plan
rows = plan.finished(os.environ["RELEASE_ROOT"])
print(len(rows), "finished")
for arm in ("engine", "sp", "mup"):
    for w in plan.WIDTHS:
        f = plan.losses(rows, "dense", arm, w)
        if not f: continue
        lrs = sorted({lr for lr, s in f}); seeds = sorted({s for lr, s in f})
        print(arm, w, "seeds", len(seeds), " ".join(f"{lr:g}:{f.get((lr, 1), float('nan')):.3f}" for lr in lrs))

"""Joint class factors for the coordinate-tuned reference: per class, the best factor of the coordinate sweep if it beats
the tied best D (mean over seeds). Prints the JSON factors for ARCH."""
import json
import sys
from collections import defaultdict

import numpy as np

import analyze_h2 as h

arch = sys.argv[1]
tied_lr = h.best(h.curve(h.load(f"logs/h2_kappa_{arch}.jsonl")))[0]
tied = np.mean(list(h.curve(h.load(f"logs/h2_kappa_{arch}.jsonl"))[tied_lr].values()))
by = defaultdict(list)
for r in h.load(f"logs/h2_coord_{arch}.jsonl"):
    if len(r["mults"]) == 1:
        by[next(iter(r["mults"].items()))].append(r["excess"])
joint = {}
for cls in ("embed", "head", "mix", "mlp"):
    m = min((0.25, 0.5, 2, 4), key=lambda f: np.mean(by[(cls, f)]))
    if np.mean(by[(cls, m)]) < tied:
        joint[cls] = m
print(json.dumps(joint))

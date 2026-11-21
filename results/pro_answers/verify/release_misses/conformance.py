"""`validate.module_conformance` on a release model (CPU sizes) as `tests/test_release_checks.py` runs it, with the
step's base lr, damping and the gradient reading open; prints the chosen rows.

    python conformance.py MODEL RATIOS SEEDS BASE_LR BASE_EPS GRADIENT_SCALE NAME_PART[,...]
"""
import sys

import torch

from experiments.release_models import release
from tensor_engine import ADAM
from tensor_engine.validate import module_conformance

a = sys.argv
torch.set_num_threads(2)
r = release(a[1], cpu=True)
ratios = tuple(int(x) for x in a[2].split(","))
result = module_conformance(r.build, r.example, r.traced, r.derivation, r.rules, ADAM, ratios={"width": ratios},
                            seeds=int(a[3]), base_lr=float(a[4]), base_eps=float(a[5]), gradient_scale=a[6])
print(a[1:])
for c in result["width"]:
    if any(part in c.name for part in a[7].split(",")):
        print(f"  {c.quantity} {c.name}: measured {c.measured:+.3f} se {c.se:.3f} against {c.engine:+.2f}"
              + (f" [{c.undetermined[:60]}]" if c.undetermined else ""))

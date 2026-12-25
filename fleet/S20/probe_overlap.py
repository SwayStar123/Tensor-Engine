"""F1: `_row_overlap`'s nu on rows that share everything is rounding noise of either sign; `first_step_alignment`
turns a negative one into a negative margin, which `CheckReading.refuted` reads as a refutation."""
import math
import torch
from tensor_engine.validate import CheckReading, _row_overlap

def margin(nu):     # validate.py:6512, verbatim
    return 1.0 if nu >= 1 else 1 / nu if nu else math.inf

signs = {"negative": 0, "zero": 0, "positive": 0}
for seed in range(200):
    g = torch.Generator().manual_seed(seed)
    row = torch.randn(64, generator=g)
    nu = _row_overlap([row.expand(8, 64).clone()], 1, 64)       # 8 identical rows: the perfectly coherent step
    signs["negative" if nu < 0 else "positive" if nu > 0 else "zero"] += 1
    if seed == 0 or (nu < 0 and signs["negative"] == 1):
        r = CheckReading({"W": (margin(nu),)}, {})
        print(f"seed {seed}: nu={nu:.3e} margin={margin(nu):.3e} refuted={r.refuted} confirmed={r.confirmed}")
print("identical rows over 200 seeds:", signs)
# near-identical rows (a shared mean plus 1e-9 noise): same reading
neg = sum(_row_overlap([(torch.randn(64, generator=torch.Generator().manual_seed(s)).expand(8, 64)
                         + 1e-9 * torch.randn(8, 64, generator=torch.Generator().manual_seed(s)))], 1, 64) < 0
          for s in range(200))
print("shared mean + 1e-9 noise: negative nu at", neg, "of 200 seeds")

"""Target 1, null: the isotropic law (J = jI, positive) planted in W_h1 at 8 x 8 and 16 x 16 over 6 seeds: false-alarm
(refute) rate and verdicts; plus the probes' z against the exact isotropic j (Stein, 200000 draws): for a probe h,
q(h) = j for every direction, so (q - j) / SE should be standard normal."""
import math
import sys

import numpy as np
import torch

from common import _drawn, mean_susceptibility, model_step, summary

for n in (8, 16):
    factor = torch.eye(n * n, dtype=torch.float64)
    model = _drawn(n, factor)
    step, shape, _ = model_step(model)
    g = torch.randn(200000, *shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    stein = (torch.func.vmap(step)(g) * g).sum((1, 2)) / (n * n) * n
    j, j_se = stein.mean().item(), stein.std().item() / math.sqrt(len(stein))
    found = mean_susceptibility(model, seeds=6)
    s = summary(found)
    zs = [(x.q - j) / (x.q / x.z) for x in found.smallest.get("W_h1", ())]
    print(f"iso {n}x{n}: exact j*rms {j:.4f} +- {j_se:.4f}; confirmed {s['confirmed']} refuted {s['refuted']} margins "
          f"{s['margins']} partial {s['partial']} unmeasured {s['unmeasured']}; smallest probes {s['smallest']}; "
          f"spectra least {[x[1] for x in (s['spectra'] or [])]}; smallest-probe (q - j)/SE {np.round(zs, 2)} (the "
          "least of ~7 probes: below 0 expected)", flush=True)

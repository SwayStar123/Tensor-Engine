"""Target 3: an entry whose 32 minibatch gradients happen not to vary is read as an infinite ratio with zero SE
(`_filtered_dominance`). Marginal entry: constant mean plus sparse noise (+-1/sqrt(p) w.p. p, unit variance), its TRUE
filtered ratio 0.5 (the assumption false); the other 255 entries Gaussian at filtered ratio 20. False-confirm rate of
`_dominance_margin` at the Bonferroni critical z (nominal at most 0.05), by p."""
import math
import sys

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, __file__.rsplit("/breakit2", 1)[0])
from tensor_engine.calculus import Orthogonal  # noqa: E402
from tensor_engine.validate import ERROR_RATE, _dominance_margin, _filtered_dominance  # noqa: E402

B, E, TRIALS = 32, 256, 4000
rng = np.random.default_rng(8)
filter_ = Orthogonal(momentum=0.5).momentum_filter((0.5, 0.0))
amp = filter_.amplification
critical = float(stats.norm.isf(ERROR_RATE / E))
for p in (0.1, 0.03, 0.01, 0.003):
    confirms = 0
    for _ in range(TRIALS):
        drawn = rng.standard_normal((B, E)) + 20 / amp
        drawn[:, 0] = 0.5 / amp + rng.choice([-1, 1], size=B) * (rng.random(B) < p) / math.sqrt(p)
        ratio, se = _filtered_dominance(torch.from_numpy(drawn), filter_)
        margin = _dominance_margin(ratio, se, critical)
        confirms += margin is not None and margin >= 1
    print(f"p {p}: false-confirm rate {confirms / TRIALS:.3f} (P(no spike in {B}) = {(1 - p) ** B:.3f}; nominal <= "
          f"{ERROR_RATE})", flush=True)

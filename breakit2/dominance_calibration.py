"""Target 3: `validate.mean_dominance`'s per-entry decision (`_filtered_dominance` + `_dominance_margin` at the
Bonferroni critical z, exactly as `mean_dominance` composes them) on synthetic minibatch gradients: E entries, all
strongly dominant (filtered ratio 4) except one marginal entry whose TRUE filtered ratio is 0.9 or 0.5 (< 1: the
assumption is false). False-confirm rate over trials (nominal at most ERROR_RATE = 0.05) by noise law, at B = 32.
Also the null calibration of the ratio's SE: the z of (ratio - truth) / se on the marginal entry."""
import math
import sys

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, __file__.rsplit("/breakit2", 1)[0])
from tensor_engine.calculus import Orthogonal  # noqa: E402
from tensor_engine.validate import ERROR_RATE, _dominance_margin, _filtered_dominance  # noqa: E402

B, E, TRIALS = 32, 256, 4000
rng = np.random.default_rng(7)


def noise(law, shape):
    if law == "gaussian":
        x = rng.standard_normal(shape)
    elif law == "laplace":
        x = rng.laplace(size=shape) / math.sqrt(2)
    elif law == "student t3":
        x = rng.standard_t(3, size=shape) / math.sqrt(3)
    elif law == "sparse 2%":     # +-1/sqrt(p) with probability p: unit variance
        x = rng.choice([-1, 1], size=shape) * (rng.random(shape) < 0.02) / math.sqrt(0.02)
    else:
        raise ValueError(law)
    return x


for momentum in (0.5, 0.95):
    filter_ = Orthogonal(momentum=momentum).momentum_filter((momentum, 0.0))
    amp = filter_.amplification
    critical = float(stats.norm.isf(ERROR_RATE / E))
    for law in ("gaussian", "laplace", "student t3", "sparse 2%"):
        for target in (0.9, 0.5):
            confirms, zs = 0, []
            for _ in range(TRIALS):
                means = np.full(E, 4.0 / amp)
                means[0] = target / amp
                drawn = torch.from_numpy(means + noise(law, (B, E)))
                ratio, se = _filtered_dominance(drawn, filter_)
                margin = _dominance_margin(ratio, se, critical)
                confirms += margin is not None and margin >= 1
                if se[0] > 0:
                    zs.append(((ratio[0] - target) / se[0]).item())
            zs = np.array(zs)
            print(f"momentum {momentum} (amplification {amp:.3f}, critical z {critical:.2f}) {law:10} true filtered "
                  f"ratio {target}: false-confirm rate {confirms / TRIALS:.4f} (SE {math.sqrt(max(confirms, 1)) / TRIALS:.4f}); "
                  f"marginal entry z: mean {zs.mean():+.3f}, sd {zs.std():.3f}, P(z > critical) "
                  f"{(zs > critical).mean():.4f} (nominal {ERROR_RATE / E:.1e})", flush=True)

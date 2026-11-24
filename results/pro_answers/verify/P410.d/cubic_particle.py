"""P410 claim 4: the shipped three-width particle bound (`tp.kappa._particle`) on noiseless replicas of
F(w) = 1 + eps (x - 2)(x - 1)(x - 1/2), x = V / w, which meets `KAPPA_PARTICLE_BIAS` as worded (|r(2V)| = eps / 8 <=
|c2 term at 2V| = 7 eps / 8) and has limit 1 - eps."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from tensor_engine.tp.kappa import _kappa, _particle

eps, R = 0.2, 64
F = lambda x: 1 + eps * (x - 2) * (x - 1) * (x - 0.5)
row = []
for x in (2.0, 1.0, 0.5):                     # widths V/2, V, 2V
    row += [1.0, F(x), 1.0, F(x)]             # a, b at h and h/2: kappa = b / a = F
y = torch.tensor([row] * R, dtype=torch.float64) + 1e-12 * torch.randn(R, 12, dtype=torch.float64)
bias, bound = _particle(y, lambda m, i: _kappa(m[4 * i:4 * i + 4]), 3.0)
print(f"F at V/2, V, 2V: {[F(x) for x in (2.0, 1.0, 0.5)]}; limit {1 - eps}")
print(f"_particle: bias {bias:.3g}, bound {bound:.3g}; true 2V-to-limit gap {F(0.5) - (1 - eps):.3g}; "
      f"remainder at 2V {eps * 0.5 ** 3:.3g} vs c2 term {3.5 * eps * 0.5 ** 2:.3g}")

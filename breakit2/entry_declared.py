"""Target 2: `per_entry` on correctly declared laws. (a) the 24 x 24 cross (truth j_00 rms -0.21 +- 0.007, neg_24.log):
must not certify; (b) the 64 x 64 cross corner-0.05 variant (truth +0.78 +- 0.012, fa_64.log); (c) the estimated-factor
fit (`_kronecker`) on 31-dof batches of the negative 24 x 24 cross: what law it reads, and per_entry's margin on it."""
import math

import torch

from common import _cross
from tests.test_mean_susceptibility import _muon_step, _per_entry
from tensor_engine.validate import _kronecker, per_entry

for name, sd, draws in (("cross 24 (negative)", _cross(24), 20000), ("cross 24 (negative)", _cross(24), 100000),
                        ("cross 64 corner 0.05 (positive)", _cross(64, 0.2, 0.27, 0.05), 10000)):
    found = _per_entry(sd, draws)
    print(f"{name}, declared exactly, {draws} draws: least {found.least:.4f} at {found.entry}, margin {found.margin:.3f}",
          flush=True)
sd = _cross(24)
g = torch.randn(32, 24 * 24, generator=torch.Generator().manual_seed(3), dtype=torch.float64) * sd.flatten()
fit = _kronecker((g - g.mean(0)).T / math.sqrt(31), 31, (24, 24))
if fit is None:
    print("estimated K-FAC: rejected")
else:
    planted = sd.square()
    rotated_corner = (fit.rows[0] ** 2) @ fit.sd.square() @ (fit.cols[0] ** 2)
    print(f"estimated K-FAC accepted: its implied variance at the corner {rotated_corner.item():.3e} (planted "
          f"{planted[0, 0].item():.3e}); its rms {fit.rms:.4f} vs planted {sd.square().sum().sqrt().item():.4f}")
    step, group = _muon_step(torch.ones(1, 1, dtype=torch.float64) * fit.rms, (24, 24))
    found = per_entry(step, group["transform"].singular_value_rules().operator_bound, fit, draws=10000,
                      generator=torch.Generator().manual_seed(0))
    print(f"per_entry on the estimated factors: least {found.least:.4f}, margin {found.margin:.3f} (certified "
          f"positive by its own bound), estimated={found.estimated}")

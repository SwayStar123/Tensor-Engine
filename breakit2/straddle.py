"""Target 4: does `sde.schedule` derive a fixed-memory row where the FILTERED ratio straddles 1 over the stated box?
Muon (Nesterov 0.95, amplification 5.736) at the weak force with ranges B in [1, 4], D in [8192, 32768]: the raw ratio
A/sigma B^1/2 D^-1/2 spans a factor 4 over the box; scan the base ratio so the filtered ratio's [min, max] sits below,
straddles and sits above 1, and print each lr (Undetermined or derived). Adam (beta-reading filter) likewise at
base betas (0.9, 0.99)."""
import dataclasses
import math
import sys

sys.path.insert(0, __file__.rsplit("/breakit2", 1)[0])
from tensor_engine import Mono  # noqa: E402
from tensor_engine.calculus import ADAM, Orthogonal  # noqa: E402
from tensor_engine.sde import TrainingScale, schedule  # noqa: E402

base = dataclasses.replace(TrainingScale.weak_force(), axis_ranges=(("batch", 1.0, 4.0), ("tokens", 8192.0, 32768.0)))
for transform, betas, label in ((Orthogonal(), (0.9, 0.99), "muon"), (ADAM.transform, (0.9, 0.99), "adam")):
    amp = transform.momentum_filter(betas).amplification
    low, high = math.sqrt(1 / 32768), math.sqrt(4 / 8192)        # B^1/2 D^-1/2 over the box
    for target in (0.5, 0.99, 1.0, 1.01, 1.5, 2.0, 3.9, 4.1):     # filtered ratio at the box's LARGEST corner
        ratio = target / (amp * high)
        found = schedule(transform, dataclasses.replace(base, mean_noise_ratio=ratio), betas=betas)
        lr = found.lr
        print(f"{label}: filtered ratio over the box [{target * low / high:.3f}, {target:.3f}] -> lr "
              f"{getattr(lr, 'reason', lr)}"[:260], flush=True)

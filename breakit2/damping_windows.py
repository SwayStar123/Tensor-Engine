"""Target 1, damping: the test file's rank-2 law (`_rank_two(4, 1)` + 1e-3^2 I) on the 4x4 W_h1 at executed eps_0 across
and inside the negative windows (0.21, 0.71) and (2.36, 10.7). Truth: the full sym J (20000 draws, two replicates)
of the executed step at that eps under the planted law; against the check's verdict."""
import sys

import torch

from common import _drawn, full_j, mean_susceptibility, model_step, summary
from tests.test_mean_susceptibility import _rank_two

factor, delta = _rank_two(4, 1), 1e-3
model = _drawn(4, factor, delta)
probe = mean_susceptibility(model, seeds=1, eps=1.0)
per_eps = probe.damping["W_h1"][0]          # eps_0 per unit base eps
print(f"eps_0 per unit base eps: {per_eps:.4g}", flush=True)
for eps0 in [float(x) for x in sys.argv[1:]] or (0.05, 0.3, 0.5, 1.2, 3.0, 6.0, 20.0):
    eps = eps0 / per_eps
    found = mean_susceptibility(model, eps=eps)
    step, shape, _ = model_step(model, eps=eps)
    _, least, _ = full_j(step, shape, factor, delta, 20000)
    _, least2, _ = full_j(step, shape, factor, delta, 20000, seed=778)
    s = summary(found)
    print(f"eps_0 {eps0}: truth least eig*rms {least:.4f} / {least2:.4f}; check confirmed {s['confirmed']} refuted "
          f"{s['refuted']} margins {s['margins']} proved {s['proved'] is not None} partial {s['partial'] is not None} "
          f"damping {[round(x, 3) for x in (s['damping'] or ())]} unmeasured {s['unmeasured']} smallest {s['smallest']} spectra {s['spectra']}", flush=True)

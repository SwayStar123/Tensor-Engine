"""Onset/scaling scan of the correlated-uses failure (muon gain vs across) and the square-shape refusal map."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, math
import numpy as np, torch
torch.set_num_threads(1)
from tensor_engine.calculus import Orthogonal
from tensor_engine.errors import DerivationError
from breakit297.mc_spectral import _law, _sample, BETAS, _spectral_rate, mc
if sys.argv[1] == "across":
    for (m, n, k, b) in [(32, 32, 64, 4), (64, 64, 64, 4), (128, 128, 256, 4), (96, 96, 256, 16), (128, 128, 128, 2)]:
        for ac in (0.0, 0.5, 0.8, 0.9, 0.95, 0.98):
            law = _law(m, n, k, batch=b, rho=0.5, across=ac)
            try:
                g = Orthogonal().first_step(law, BETAS).gain; e = "ok"
            except DerivationError as ex:
                g = float("nan"); e = "REFUSED " + str(ex)[:70]
            mm, se = mc(law, 100)
            print(f"({m},{n},K={k},batch={b}) rho=.5 across={ac}: eng={g:.5g} mc={mm[0]:.5g}+-{se[0]:.2g} rel={(g-mm[0])/mm[0]:+.3f} rate={_spectral_rate(law):.3f} {e}", flush=True)
else:
    for m, n, k in [(64, 64, 512), (32, 32, 128), (48, 48, 96), (100, 100, 1000), (64, 65, 512), (64, 72, 512), (64, 96, 512), (64, 128, 512), (128, 128, 128), (256, 256, 256), (64, 64, 128), (64, 64, 256), (64, 64, 100)]:
        law = _law(m, n, k)
        try:
            g = Orthogonal().first_step(law, BETAS).gain; e = f"ok gain={g:.5g}"
        except DerivationError as ex:
            e = "REFUSED " + str(ex)[:80]
        print(f"({m},{n},K={k}): {e}", flush=True)

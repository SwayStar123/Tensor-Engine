"""The linear-regime equivalent (2.11) C0 = K[(1 + 1/r_C)/r_{L_M} + 1/r_C] on PR #297's own correlated laws (argv[1]:
checkout; M = Gamma as `stein_shared`), against the P121 referee's Monte Carlo ratio of expectations
(cl-verify-p121 stein_engine_cases_part{1,2}.log, executed NS5 divergence) and #297's current bracket."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/tests")
from tests.test_equivalents import _law          # noqa: E402
from tensor_engine.use_kernels import dense      # noqa: E402
from tensor_engine.step_constants import muon_spectrum_response  # noqa: E402

rows = [((16, 16, 16, 2, .5, .3), 2.576, .004), ((8, 8, 8, 2, .5, .3), 2.876, .024), ((6, 6, 6, 2, .9, .5), 3.954, .095),
        ((16, 8, 32, 4, .5, .3), 6.240, .008), ((64, 16, 256, 16, .8, .5), 31.82, .04),
        ((24, 24, 8, 2, .95, .9), 3.134, .009), ((64, 64, 16, 2, .5, .3), 1.724, .003),
        ((128, 128, 32, 4, .5, .3), 1.558, .002), ((48, 48, 48, 6, .5, .3), 2.447, .004),
        ((64, 64, 64, 8, .5, .3), 2.397, .004), ((64, 64, 256, 8, .5, .3), 8.201, .013)]
for (m, n, k, b, rho, ac), roe, se in rows:
    law = _law(m, n, k, b, rho, ac)
    coh = law.coherence
    s, g = dense(coh.inputs, coh.batch), dense(coh.signals, coh.batch)
    w, v = np.linalg.eigh(g)
    gh = v @ np.diag(np.sqrt(np.clip(w, 0, None))) @ v.T
    lm = gh @ s @ gh
    r_l = np.trace(lm) ** 2 / np.trace(lm @ lm)
    c0 = k * ((1 + 1 / n) / r_l + 1 / n)
    try:
        br = muon_spectrum_response(law).shared
    except Exception as e:      # a refusal is a result
        br = f"refused: {e}"[:60]
    print(f"{(m, n, k, b, rho, ac)}: C0 {c0:.3f} | MC RoE {roe} ± {se} | C0/RoE - 1 = {c0 / roe - 1:+.3f} | #297 bracket {br}",
          flush=True)

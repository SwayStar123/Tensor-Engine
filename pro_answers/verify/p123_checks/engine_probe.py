"""PR #297 (argv[1]) on laws where the Stein ratio of expectations is infinite or rests on a missing boundary term:
polar at m = n + 1 (tail index 1), square polar (surface term), s^-1 with 2(1 - p) >= nu, NS5 with d_Delta = rows x
use rank <= 2. Prints what the engine returns (a finite bracket here is a silent wrong value)."""
import sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/tests")
from tests.test_equivalents import _law                                         # noqa: E402
from tensor_engine.step_constants import spectral_response, muon_spectrum_response  # noqa: E402

cases = [("polar m = n + 1 (RoE infinite: nu = 2)", lambda: spectral_response(_law(17, 16, 32, 4, .5, .3), 0.0)),
         ("polar square m = n < K (a.e. divergence misses the surface term)", lambda: spectral_response(_law(16, 16, 32, 4, .5, .3), 0.0)),
         ("polar m = n + 3 (RoE finite: nu = 4)", lambda: spectral_response(_law(19, 16, 32, 4, .5, .3), 0.0)),
         ("s^-1 at (20, 16, 64): nu = 5, 2(1-p) = 4 finite", lambda: spectral_response(_law(20, 16, 64, 4, .5, .3), -1.0)),
         ("s^-1 at (18, 16, 64): nu = 3, 2(1-p) = 4 RoE infinite", lambda: spectral_response(_law(18, 16, 64, 4, .5, .3), -1.0)),
         ("NS5 rows = 2, K = 2 (one sequence, across = 0): d_Delta = 4", lambda: muon_spectrum_response(_law(2, 4, 2, 1, .5, 0.))),
         ("NS5 rows = 2, rank-one uses (rho = 1 within one sequence): d_Delta = 2, RoE infinite",
          lambda: muon_spectrum_response(_law(2, 4, 2, 1, 1.0, 0.)))]
for name, f in cases:
    try:
        r = f()
        print(f"{name}: gain {r.gain:.4g}, fro {r.fro:.4g}, Stein bracket {r.shared}", flush=True)
    except Exception as e:      # a refusal is the expected outcome in some cases
        print(f"{name}: refused ({type(e).__name__}: {str(e)[:150]})", flush=True)

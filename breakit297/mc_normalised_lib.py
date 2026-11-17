import os, sys, math, time, traceback
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, "/home/user/Tensor-Engine")
from tests.test_equivalents import (_law, _lookup, _sample, _monte_carlo, _executed, _action, BETAS, SDS)
from tensor_engine.calculus import Elementwise, Orthogonal
from tensor_engine.update_norms import Balanced, PostSecondMoment
from tensor_engine.errors import DerivationError

import tests.test_equivalents as TE
_orig_sample = TE._sample
def _fast_sample(law, rng):
    """Same draw as the test's `_sample`, skipping the K x K Cholesky/matmul when uses are independent."""
    if law.x is None or law.coherence is not None:
        return _orig_sample(law, rng)
    m, n, k = law.rows, int(law.cols), int(law.uses)
    rows = np.sqrt(TE._profile(law.delta, m))[:, None]
    delta = rows * rng.standard_normal((m, k))
    x = np.sqrt(TE._profile(law.x, n))[:, None] * rng.standard_normal((n, k))
    scale = math.sqrt(TE._noise_f2(law) / (TE._profile(law.delta, m).sum() * TE._profile(law.x, n).sum() * k))
    return scale * delta @ x.T, x
TE._sample = _fast_sample

def check(label, shape, struct, rate, rate_name, value, mean, se):
    err = (value - mean) / abs(mean) if mean else float("nan")
    ok = abs(value - mean) <= rate * abs(mean) + SDS * se
    print(f"{'PASS' if ok else 'FAIL'} | {label:22s} | {shape:12s} | {struct:28s} | eng={value:.6g} mc={mean:.6g}+-{se:.2g} "
          f"relerr={err:+.4%} z={(value-mean)/se if se else float('nan'):+.1f} | rate={rate_name}({rate:.3g})", flush=True)
    return ok

def ratio_stats(mean, se):
    r = mean[0] / mean[1]
    return r, r * math.hypot(se[0] / mean[0], se[1] / mean[1])

def run_steps(shape, struct, law, transforms, reps, rate_of, rate_name):
    for name, tr in transforms:
        try:
            step = tr.first_step(law, BETAS)
        except DerivationError as e:
            print(f"REFUSED | {name:22s} | {shape} | {struct} | DerivationError: {str(e)[:300]}", flush=True); continue
        except Exception as e:
            print(f"ERROR | {name} | {shape} | {struct} | {type(e).__name__}: {str(e)[:300]}", flush=True); continue
        exe = tr
        mean, se = _monte_carlo(law, _executed(exe), reps)
        rate = rate_of(name)
        check(name + " gain", shape, struct, rate, rate_name(name), step.gain, mean[0], se[0])
        check(name + " size", shape, struct, rate, rate_name(name), step.fro, mean[1], se[1])

def run_action(shape, struct, law, transforms, reps, rate, rname):
    for name, tr in transforms:
        try:
            r = tr.action_ratio(law, BETAS)
        except DerivationError as e:
            print(f"REFUSED | {name} action | {shape} | {struct} | {str(e)[:300]}", flush=True); continue
        except Exception as e:
            print(f"ERROR | {name} action | {shape} | {struct} | {type(e).__name__}: {str(e)[:300]}", flush=True); continue
        mean, se = _monte_carlo(law, _action(tr), reps)
        m, s = ratio_stats(mean, se)
        check(name + " action", shape, struct, rate, rname, r, m, s)

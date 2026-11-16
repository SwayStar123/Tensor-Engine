"""Break-it #280: is the latent quadrature's reported standard error (8 scramblings) calibrated? Rerun the whole
quadrature (pilot and fresh scramblings) with independent scrambling seeds; across runs, each gain's scatter should
match the reported SE: z = (gain_r - mean) / SE_r has unit SD under a calibrated estimate (null: chi^2 with runs - 1
dof)."""
import sys
import numpy as np
from scipy import stats
from tensor_engine import latent
from tests import test_first_step_mhc as T

case, name, runs = sys.argv[1], sys.argv[2], int(sys.argv[3])
first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
batch, seq = (8, 16) if case.startswith("written_sharp") else (T.BATCH, T.SEQ)
original = latent._drawn
gains, ses = [], []
for r in range(first, first + runs):
    shift = 1000 * (r + 1)
    latent._drawn = lambda lat, seeds, compose, s=shift: original(lat, [x + s for x in seeds], compose)
    try:
        p = T._predict(case, name, batch, seq)
    except Exception as e:
        print(f"run {r}: REFUSED {type(e).__name__}: {str(e)[:200]}", flush=True)
        continue
    keys = sorted(p.quadrature_error)
    gains.append([p.params[k].gain if k in p.params else 0.0 for k in keys])
    ses.append([p.quadrature_error[k] for k in keys])
    print(f"run {r}: max SE {max(ses[-1]):.4f} " + " ".join(f"{k[0]}={g:.4g}" for k, g in zip(keys, gains[-1])),
          flush=True)
gains, ses = np.array(gains), np.array(ses)
n = len(gains)
print(f"{case} {name}: {n} runs")
for j, k in enumerate(keys):
    mean = gains[:, j].mean()
    if mean == 0:
        continue
    actual = gains[:, j].std(ddof=1) / abs(mean)
    reported = np.sqrt(np.mean(ses[:, j] ** 2))
    ratio = actual / reported
    # two-sided chi^2 test of actual variance against the reported one
    q = (n - 1) * ratio ** 2
    pval = 2 * min(stats.chi2.cdf(q, n - 1), stats.chi2.sf(q, n - 1))
    print(f"  {str(k[0]):>12}: gain {mean:.4g}  actual rel SD {actual:.4f}  reported SE {reported:.4f}  "
          f"ratio {ratio:.2f}  p={pval:.3f}{'  UNDER' if ratio > 1 and pval < 0.01 else ''}")

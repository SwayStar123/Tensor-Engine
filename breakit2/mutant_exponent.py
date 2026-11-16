"""Target 6: would `tests/test_muon_batch_duration.py`'s trajectory statistic still pass with a wrong rule? Plant
lr ~ (B/D)^p for p in 0.3, 0.4, 0.45, 0.55, 0.6, 0.7 (the derived 1/2 plus a mutant) as extra arms and read
`breaks` on seed set 0 exactly as the test does; also a 40-pair null to check calibration.

usage: python mutant_exponent.py MOMENTUM"""
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, __file__.rsplit("/breakit2", 1)[0])
import experiments.muon_batch_duration as mbd  # noqa: E402
from tensor_engine import Mono  # noqa: E402

momentum = float(sys.argv[1])
setup = mbd.SETUPS[momentum]
print("schedule lr", setup.schedule.lr, "conditions", setup.conditions(), flush=True)
for p in ("3/10", "2/5", "9/20", "11/20", "3/5", "7/10"):
    arm = f"lr ~ (B/D)^{p}"
    mbd.CONTROLS[arm] = Mono.of(batch=Fraction(p), tokens=-Fraction(p))
    z = mbd.family_z(setup, arm, 0)
    print(f"{arm}: z per condition (mean/spread) {[(round(a, 2), round(b, 2)) for a, b in z]}  breaks="
          f"{mbd.breaks(z)}", flush=True)
for arm in mbd.ARMS:
    z = mbd.family_z(setup, arm, 0)
    print(f"{arm}: {[(round(a, 2), round(b, 2)) for a, b in z]} breaks={mbd.breaks(z)}", flush=True)
mbd.NULL_PAIRS = 40
null = np.array(mbd.null_z(setup, 5))
print(f"40-pair null (seed set 5): mean z {null.mean(0).round(3)}, mean z^2 {(null ** 2).mean(0).round(3)} "
      f"(expect 1 +- {np.sqrt(2 / 40):.2f}), max |z| {np.abs(null).max():.2f}", flush=True)

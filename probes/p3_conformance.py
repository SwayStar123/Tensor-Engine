"""Item 3: module_conformance of the Engine arm at coord's registered widths / depths / experts, 2 seeds (the least
module_conformance accepts), CPU; failing checks grouped by axis, quantity and failure text."""
import argparse
import collections
import sys
from common import timed
from experiments.release import coord
from tensor_engine.validate import gate, n_tests

arch = sys.argv[1]
widths = list(coord.WIDTHS[arch])
args = argparse.Namespace(log2_lr=-8, steps=coord.STEPS, arch=arch, device="cpu")
with timed() as t:
    checks, error = coord.conformance_checks(args, widths, range(1, 3))
print(f"{arch}: conformance wall time {t.seconds:.1f}s; error: {error}; checks {len(checks)}; tests {n_tests(checks)}")
if error:
    raise SystemExit
level = coord.test_level(n_tests(checks))
failing, under = gate(checks, coord.TOLERANCE, level)
print(f"level {level:.3g}; FAILING {len(failing)}; UNDERPOWERED {len(under)}")
groups = collections.defaultdict(list)
for f in failing:
    groups[f.split(":")[0] + ":" + f.split(":")[1] if ":" in f else f].append(f)
by_axis_q = collections.Counter()
for f in failing:
    by_axis_q[f.split()[0]] += 1
print("failing by axis:name prefix:", dict(by_axis_q))
for f in failing:
    print("FAIL", f)
for u in under:
    print("UNDER", u)

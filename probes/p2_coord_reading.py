"""Item 2: experiments.release.coord's reading (derivation + crossover probes) at the registered design (WIDTHS,
coord._config), DeepSeek; per phase wall times; does SP raise solve.Unsettled? Usage: p2_coord_reading.py ARM"""
import argparse
import faulthandler
import sys
import traceback
from common import timed
from experiments.release import coord, arms
from tensor_engine.solve import Unsettled
from tensor_engine.validate import held_reading

faulthandler.dump_traceback_later(1800, repeat=True, file=sys.stderr)   # where it is, every 30 min
arch, arm = "deepseek", sys.argv[1]
widths = list(coord.WIDTHS[arch])
args = argparse.Namespace(log2_lr=-8 if arm == "engine" else -10, steps=coord.STEPS, arch=arch, device="cpu")
cfg = coord._config(args, arch, arm, widths[0], 1, widths)
print(f"=== {arm}: widths {widths}", flush=True)
try:
    with timed() as t0:
        with timed() as t:
            traced, d0, _ = arms._engine(cfg)
        print(f"trace + derive_for + parameterize (arms._engine): {t.seconds:.1f}s; unresolved {d0.unresolved}", flush=True)
        with timed() as t:
            traced, derivation = arms.predicted(cfg)
        print(f"predicted (arm's evaluation): {t.seconds:.1f}s", flush=True)
        with timed() as t:
            derivation = held_reading(derivation)
        print(f"held_reading: {t.seconds:.1f}s", flush=True)
        with timed() as t:
            reach = derivation.crossover_reach("width")
        print(f"crossover_reach('width'): {t.seconds:.1f}s; rows {len(reach)}", flush=True)
    print(f"TOTAL reading {t0.seconds:.1f}s; issues: {[str(i) for i in derivation.issues]}")
except Unsettled as e:
    print(f"RAISED Unsettled after {t0.seconds:.1f}s total (predicted phase {t.seconds:.1f}s):", list(e.unsettled))
except Exception:
    print("CRASH"); traceback.print_exc()
import resource
print("peak RSS GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)

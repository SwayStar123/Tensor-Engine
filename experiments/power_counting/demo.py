"""Derive and check the demo models: python demo.py relu,adam "z*z,sgd" ..."""
import sys
import time

from balance import check, derive
from models import OPTS, mlp

DIMS = {"h1": 1, "h2": 1, "d": 0}

for spec in sys.argv[1:]:
    act, opt = spec.split(",")[:2]
    start = time.time()
    state, profile, free = derive(mlp(act), OPTS[opt], DIMS)
    report = check(mlp(act), OPTS[opt], DIMS, state)
    print(f"== {spec} ({time.time() - start:.1f}s): " + "  ".join(f"{v}={x}" for v, x in sorted(state.items())))
    print(f"   free: {free or 'none'}; stable: {report['stable']}; "
          f"kept: {report['kept']}; onset: {report['onset']}; balanced: {report['balanced']}")
    if "-v" in spec.split(","):
        for why, term, exponent, load, proved in report["sites"]:
            print(f"     {why:12} {term:5} n^{str(exponent):5} load {str(load):5} "
                  f"{'proved by ' + proved if proved else 'upper bound only'}")

"""Derive and check the demo models: python demo.py relu,adam "z*z,sgd,-v" ..."""
import sys
import time

from balance import check, derive
from calculus import PREMISES
from models import OPTS, mlp

DIMS = {"h1": 1, "h2": 1, "d": 0}


def show(report, verbose):
    """The verdicts of a check; with ``verbose`` every site term and what proves it."""
    for key in ("stable", "kept", "onset", "balanced", "maximal"):
        print(f"   {key}: {report[key]}")
    print(f"   premises: {[f'{name} at {why}' for name, why in report['premises']] or 'none beyond the grounds below'}")
    grounds = {g for site in report["sites"] if site[-1] for g in site[-1]}
    print(f"   grounds: {sorted(grounds)}; premises among them: { {g: PREMISES[g] for g in grounds & set(PREMISES)} }")
    for why, term, exponent, load, proved in report["sites"] if verbose else ():
        print(f"     {why:12} {term:5} n^{str(exponent):5} load {str(load):5} "
              f"{'proved by ' + ', '.join(sorted(proved)) if proved else 'upper bound only'}")


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        act, opt, *flags = spec.split(",")
        start = time.time()
        state, _, free = derive(mlp(act), OPTS[opt], DIMS)
        print(f"== {spec} ({time.time() - start:.1f}s): " + "  ".join(f"{v}={x}" for v, x in sorted(state.items())))
        print(f"   free: {free or 'none'}")
        show(check(mlp(act), OPTS[opt], DIMS, state), "-v" in flags)

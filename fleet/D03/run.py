"""python run.py <case> [conf]: trace, derive under Adam, print table; `conf`: 3-width x 3-seed conformance row."""
import sys, time, traceback
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import torch
from tensor_engine.assumptions import DataLaw
from tensor_engine import ADAM, MSE, derive_for, format_table, format_stated, parameterize, trace, validate
import models

def go(name, conf=False, cases=models.CASES, widths=(8, 16)):
    build, example, layouts = cases[name]
    t0 = time.time()
    try:
        traced = trace(build, example, widths, layouts, objective=MSE)
        d = derive_for(traced.graph, ADAM)
        rules = parameterize(d, ADAM)
    except Exception as e:
        print(f"## {name}: REFUSED {type(e).__name__}: {str(e)[:1500]}")
        return None
    print(f"## {name}: ANSWERED ({time.time()-t0:.0f}s)")
    print(format_table(rules))
    print("issues:", [str(i)[:200] for i in d.issues])
    print("stated:", [s.name for s in d.stated])
    if conf:
        try:
            r = validate.module_conformance(build, example, traced, d, rules, ADAM, (1, 2, 4), seeds=3,
                                            allow_unobservable=True, data_law=DataLaw(gaussian_target_rms=1.0))
            for axis, checks in r.items():
                failing, unresolved = validate.gate(checks, validate.SMALL_SIZES, r.level)
                print(f"conformance[{axis}]: {len(checks)} checks, {len(failing)} failing, {len(unresolved)} unresolved ({time.time()-t0:.0f}s)")
                for f in failing: print("  FAIL", f[:400])
                for u in unresolved[:40]: print("  unres", u[:200])
            print("unchecked:", {a: len(u) for a, u in r.unchecked.items()}, "unobservable:", len(r.unobservable))
        except Exception as e:
            traceback.print_exc(limit=-6)
            print(f"conformance REFUSED {type(e).__name__}: {str(e)[:1500]}")
    return traced, d, rules

if __name__ == "__main__":
    go(sys.argv[1], len(sys.argv) > 2)

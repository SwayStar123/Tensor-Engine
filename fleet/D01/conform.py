"""A 3-width x 3-seed module conformance row (`validate.module_conformance`, Adam) for one model; prints misses."""
import sys, time, warnings
from tensor_engine import ADAM, derive_for, parameterize, trace, validate
from fleet.D01.probe import BUILDS
warnings.simplefilter("ignore")
name = sys.argv[1]
build, example, layouts, options = BUILDS[name]
start = time.time()
traced = trace(build, example, (8, 16), layouts, **options)
derivation = derive_for(traced.graph, ADAM)
rules = parameterize(derivation, ADAM)
result = validate.module_conformance(build, example, traced, derivation, rules, ADAM, seeds=3,
                                     allow_unobservable=True)
print("ratios", validate.DEFAULT_RATIOS, "seconds", round(time.time() - start))
misses = validate.misses(result["width"], validate.SMALL_SIZES, result.level)
print("misses", len(misses))
for miss in misses:
    print(miss)
print(*result["width"], sep="\n")

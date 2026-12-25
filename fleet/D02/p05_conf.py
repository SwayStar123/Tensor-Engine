"""3-width x 3-seed conformance row through validate.module_conformance. Usage: python p05_conf.py <case>"""
import sys, time
from harness import *
from models import *
from tensor_engine import validate

CASES = {
    "resnet": (lambda w: ResNet(w), 8),
    "resnet_eval": (lambda w: ResNet(w).eval(), 8),
    "mb": (lambda w: MobileNet(w), 8),
    "mbse": (lambda w: MobileNet(w, se="conv"), 8),
    "cnx": (lambda w: ConvNeXt(w), 8),
    "cnx_ls1": (lambda w: ConvNeXt(w, ls=1.0), 8),
}
name = sys.argv[1]
build, res = CASES[name]
example = IMG(res)
status, rules, traced, d, warns, dt = run(build, example)
print(name, status, f"{dt:.1f}s")
t0 = time.time()
try:
    out = validate.module_conformance(build, example, traced, d, rules, ADAM, ratios=(1, 2, 4), seeds=3, allow_unobservable=True)
except Exception as e:
    print("conformance raised", type(e).__name__, str(e)[:600])
    raise SystemExit
print(f"conformance {time.time() - t0:.1f}s level={out.level}")
for axis, checks in out.items():
    bad = validate.misses(checks, validate.SMALL_SIZES, out.level)
    print(axis, "checks", len(checks), "misses", len(bad))
    for b in bad:
        print("   MISS", b)
    print("  unchecked:", {k: v[:80] for k, v in out.unchecked.get(axis, {}).items()})
print("unobservable:", out.unobservable[:5])

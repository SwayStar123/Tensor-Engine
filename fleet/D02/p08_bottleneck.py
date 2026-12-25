"""Fixed-width output conv followed by train-mode BN (torchvision Bottleneck's conv3 -> bn3 when only the inner width
scales): table in train and eval mode, and a 3-width x 3-seed conformance row in train mode."""
import sys, time
from harness import *
from models import *
from tensor_engine import validate

from p08_bottleneck_model import Bneck

for mode in ("train", "eval"):
    build = (lambda w: Bneck(w)) if mode == "train" else (lambda w: Bneck(w).eval())
    r = run(build, IMG(8))
    report(f"bottleneck [{mode}]", r)
    if mode == "train":
        keep = (build, r)
build, (status, rules, traced, d, warns, dt) = keep
t0 = time.time()
try:
    out = validate.module_conformance(build, IMG(8), traced, d, rules, ADAM, ratios=(1, 2, 4), seeds=int(sys.argv[1]) if len(sys.argv) > 1 else 3, allow_unobservable=True)
    print(f"conformance {time.time() - t0:.1f}s")
    for axis, checks in out.items():
        for c in checks:
            print("  ", str(c)[:230])
        print("MISSES (validate.misses, allowance SMALL_SIZES, the run's level):")
        for b in validate.misses(checks, validate.SMALL_SIZES, out.level):
            print("   MISS", b[:330])
except Exception as e:
    print("conformance raised", type(e).__name__, str(e)[:800])

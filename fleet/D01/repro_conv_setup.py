"""Repro: setup refuses the traced model itself, at the traced base width, for conv front-ends (HF ViT, Whisper)."""
import sys, warnings
from tensor_engine import ADAM, derive_for, parameterize, trace
from fleet.D01.probe import BUILDS
warnings.simplefilter("ignore")
name = sys.argv[1]
build, example, layouts, options = BUILDS[name]
traced = trace(build, example, (8, 16), layouts, **options)
rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
for width in (8, 16, 32):
    model = build(width)
    try:
        traced.check_forward(model, {"width": width})
        print(name, width, "check_forward: ok")
    except Exception as error:
        print(name, width, "REFUSED:", str(error)[:300])

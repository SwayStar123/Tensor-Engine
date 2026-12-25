"""Reproducer: ViT's module conformance refuses at the trace's own base width (traceback)."""
import traceback

from tensor_engine import ADAM, derive_for, parameterize, validate
from tensor_engine.frontend import trace

from fleet.V24.models import MODELS

build, example, layouts, objective = MODELS["vit"]
t = trace(lambda width: build(width), example, None, layouts, axes={"width": (32, 64)}, objective=objective)
d = derive_for(t.graph, ADAM)
try:
    validate.module_conformance(lambda width: build(width), example, t, d, parameterize(d, ADAM), ADAM,
                                {"width": (1, 2, 4)}, seeds=2, allow_unobservable=True)
    print("no refusal")
except Exception:
    traceback.print_exc()

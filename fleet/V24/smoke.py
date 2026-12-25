"""Trace each model along width (32, 64) only: refusals surface here."""
import sys
import time

from tensor_engine.frontend import trace

from fleet.V24.models import MODELS

for name in sys.argv[1:] or MODELS:
    build, example, layouts, objective = MODELS[name]
    t0 = time.time()
    try:
        t = trace(lambda width: build(width), example, None, layouts, axes={"width": (32, 64)}, objective=objective)
        print(name, "traced", len(t.graph.ops), "ops", len(t.graph.params), "params", f"{time.time()-t0:.0f}s", flush=True)
    except Exception as e:
        print(name, "REFUSED", f"{type(e).__name__}: {str(e)[:1500]}", f"{time.time()-t0:.0f}s", flush=True)

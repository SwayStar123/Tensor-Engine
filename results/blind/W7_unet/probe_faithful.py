import traceback

import torch

from model_faithful import BATCH, CHANNELS, IMAGE, STEPS, Model
from tensor_engine import ADAM, derive_for, parameterize, trace

EXAMPLE = lambda model: (torch.randn(BATCH, CHANNELS, IMAGE, IMAGE), torch.randint(0, STEPS, (BATCH,)))  # noqa: E731
LAYOUTS = {"x": "BCHW", "timesteps": "B"}

for label, axes in (("width+depth", {"width": (32, 64), "depth": (1, 2)}), ("width only", {"width": (32, 64)})):
    print("=====", label, flush=True)
    try:
        traced = trace(lambda **kw: Model(**kw), EXAMPLE, None, LAYOUTS, axes=axes)
        print("TRACED", flush=True)
        derivation = derive_for(traced.graph, ADAM)
        print("DERIVED", flush=True)
        parameterize(derivation, ADAM)
        print("PARAMETERIZED", flush=True)
    except Exception:
        traceback.print_exc()

"""The corpus's diffusers_unet case (tests/test_community_model_corpus.py:249,423), traced directly."""
import sys, time
sys.path.insert(0, "/home/user/Tensor-Engine")
import torch, diffusers
from tensor_engine import ADAM, derive_for, parameterize, trace
from tests.test_community_model_corpus import CASES
case = next(c for c in CASES if c.name == "diffusers_unet")
layouts = dict(case.layouts)
if len(sys.argv) > 1:
    layouts["timestep"] = sys.argv[1]
print("torch", torch.__version__, "diffusers", diffusers.__version__, "layouts", layouts)
t0 = time.time()
try:
    traced = trace(case.build, case.example, (8, 16), layouts, **case.options)
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    print("ANSWERED", len(rules), "params", f"{time.time()-t0:.0f}s")
except Exception as e:
    print("REFUSED", type(e).__name__, str(e)[:3000])

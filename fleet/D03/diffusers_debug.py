"""Print the producer chain of the layout-less operand at diffusers_unet's refusal."""
import sys
sys.path.insert(0, "/home/user/Tensor-Engine")
from tensor_engine import trace
from tensor_engine.defn import pointwise
from tests.test_community_model_corpus import CASES
orig = pointwise._missing
def chain(t, depth=0):
    if depth > 14: return
    p = t.producer
    print("  " * depth, t.name, "layout", t.physical_layout, "<-", None if p is None else (p.kind if hasattr(p, "kind") else type(p).__name__), None if p is None else {k: v for k, v in p.attrs.items() if k in ("channel_axis", "shape", "perm", "dims")})
    if p is not None:
        chain(p.inputs[0], depth + 1)
def missing(op, t):
    r = orig(op, t)
    if r is None and not getattr(missing, "done", False):
        missing.done = True
        print("OP", op.output.name, op.attrs)
        for x in op.inputs: chain(x)
    return r
pointwise._missing = missing
case = next(c for c in CASES if c.name == "diffusers_unet")
try:
    trace(case.build, case.example, (8, 16), case.layouts)
except Exception as e:
    print("REFUSED", str(e)[:200])

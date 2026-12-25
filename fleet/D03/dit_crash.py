"""Finding 3 repro: module_conformance on the DiT crashes in GraphModel execution; prints the op and operand shapes."""
import traceback
import torch
from tensor_engine import ADAM, MSE, derive_for, parameterize, trace, validate
from tensor_engine.assumptions import DataLaw
from tensor_engine.torch_model import GraphModel
import models

orig = GraphModel._run
def run(self, op, values, layer, recorded):
    try:
        return orig(self, op, values, layer, recorded)
    except RuntimeError:
        print("OP", op.output.name, "inputs", [(t.name, tuple(values[t].shape), t.physical_layout) for t in op.inputs])
        raise
GraphModel._run = run
build, example, layouts = models.CASES["dit"]
traced = trace(build, example, (8, 16), layouts, objective=MSE)
d = derive_for(traced.graph, ADAM)
rules = parameterize(d, ADAM)
try:
    validate.module_conformance(build, example, traced, d, rules, ADAM, (1, 2, 4), seeds=3, allow_unobservable=True,
                                data_law=DataLaw(gaussian_target_rms=1.0))
    print("conformance ran")
except Exception as e:
    tb = traceback.extract_tb(e.__traceback__)
    for f in tb[:12]:
        print(f.filename.split("Tensor-Engine/")[-1], f.lineno, f.name)
    print(type(e).__name__, str(e)[:300])

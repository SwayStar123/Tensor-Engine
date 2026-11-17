import sys, traceback, tensor_engine
sys.path.insert(0, "/home/user/Tensor-Engine/breakit297")
import regress_sweep as r
from tensor_engine.model_zoo import models as zoo
from tensor_engine.assumptions import DataLaw
print(tensor_engine.__file__)
O = r.optimizers()
for name, g in (("gated_residual", zoo.gated_residual()), ("gated_residual_bc", zoo.gated_residual(broadcast=True)), ("copy_sum", zoo.copy_sum())):
    r.base_of_orig = getattr(r, "base_of_orig", r.base_of)
    r.base_of = lambda gg: {**r.base_of_orig(gg), **({"one": 1} if "one" in {d.name for t in gg.tensors.values() for d in t.dims} else {})}
    for o in ("adam", "muon", "adam_mini", "adafactor", "normuon", "soap"):
        res = r.run(name, g, o, O[o], (2, 4), "skewed")
        print(name, o, "OK" if res["ok"] else (res["err"], res["msg"][:120]))

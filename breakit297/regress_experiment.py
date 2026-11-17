import sys, tensor_engine
from tensor_engine import ADAM, MUON, SGD
from tensor_engine.geometry import HYPERP
from tensor_engine.assumptions import DataLaw
sys.path.insert(0, sys.argv[1])
from experiments.step_group_constants import Gpt, zipf
print(tensor_engine.__file__)
for name, opt in (("adam", ADAM), ("sgd", SGD), ("muon", MUON), ("hyperp", HYPERP)):
    for batch, data in ((2, None), (8, DataLaw(targets=tuple(zipf(64))))):
        try:
            g = Gpt(opt, 64, 16, 64, 64)
            r = g.predicted(batch, data)
            print(name, "batch", batch, "skewed" if data else "uniform", "OK", round(r.gain(), 4), flush=True)
        except Exception as e:
            print(name, "batch", batch, "skewed" if data else "uniform", type(e).__name__, str(e)[:120], flush=True)

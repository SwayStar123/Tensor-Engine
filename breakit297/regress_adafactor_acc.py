import sys, numpy as np, tensor_engine
from tensor_engine import ADAFACTOR, ADAM_MINI, MUON, SOAP, NORMUON, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
print(tensor_engine.__file__)
g = mlp(depth=2, act="gelu", biases=True); base = {"in": 32, "hidden": 128, "out": 10}
for opt in (ADAFACTOR, ADAM_MINI, MUON, NORMUON, SOAP):
    d = derive_for(g, opt, init_independent_of=("depth",)); r = parameterize(d, opt)
    m = GraphModel(g, d, r, Shape(base, _ratios_of({"width": 1.0}), {}))
    try: p = step_constants(m, opt, batch=8, seq_len=1, betas=DEFAULT_BETAS)
    except Exception as e: print(opt.name, "REFUSES", str(e)[:100]); continue
    ms = [measure_first_step(g, opt, base, {"width": 1.0}, batch=8, seq=1, seed=s, derivation=d) for s in range(24)]
    for k in ("W_in", "W_h1", "W_out"):
        pred = p.params[(k, 0)].gain
        meas = float(np.mean([x.gain[(k, 0)] for x in ms])); se = float(np.std([x.gain[(k, 0)] for x in ms]) / len(ms) ** 0.5)
        print(opt.name, k, "pred", round(pred, 4), "measured", round(meas, 4), "+-", round(se, 4), "pred/meas", round(pred / meas, 4), flush=True)

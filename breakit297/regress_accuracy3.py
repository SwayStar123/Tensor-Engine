import sys, numpy as np, tensor_engine
from tensor_engine import MUON, SOAP, NORMUON, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
print(tensor_engine.__file__)
for w in (16, 32):
  g = mlp(zero_bias=False); base = {"in": w, "hidden": w, "out": w}
  for opt in (MUON, SOAP, NORMUON):
    d = derive_for(g, opt, init_independent_of=("depth",)); r = parameterize(d, opt)
    m = GraphModel(g, d, r, Shape(base, _ratios_of({"width": 1.0}), {}))
    try: p = step_constants(m, opt, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    except Exception as e: print(w, opt.name, "REFUSES", str(e)[:70], flush=True); continue
    ms = [measure_first_step(g, opt, base, {"width": 1.0}, batch=2, seq=4, seed=k, derivation=d) for k in range(40)]
    print(w, opt.name, "pred/measured:", {k[0]: round(st.gain / np.mean([x.gain[k] for x in ms]), 3) for k, st in p.params.items() if k[0].startswith("W")}, flush=True)

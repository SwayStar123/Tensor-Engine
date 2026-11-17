import sys, tensor_engine
from tensor_engine import MUON, SOAP, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
print(tensor_engine.__file__)
def run(opt, w, batch, seq, zero_bias):
    g = mlp(zero_bias=zero_bias); d = derive_for(g, opt, init_independent_of=("depth",)); r = parameterize(d, opt)
    m = GraphModel(g, d, r, Shape({"in": w, "hidden": w, "out": w}, _ratios_of({"width": 1.0}), {"stream": 2}))
    try:
        s = step_constants(m, opt, batch=batch, seq_len=seq, betas=DEFAULT_BETAS)
        return {k[0]: (round(v.response.gain, 4), round(v.response.fro, 4)) for k, v in s.params.items() if k[0].startswith("W")}
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:160]}"
for opt in (MUON, SOAP):
    for w in (8, 32, 128):
        for zb in (True, False):
            print(opt.name, "width", w, "zero_bias", zb, "b2s4:", run(opt, w, 2, 4, zb), flush=True)

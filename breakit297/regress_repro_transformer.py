import sys, tensor_engine
from tensor_engine import SHAMPOO, SOAP, MUON, ADAMUON, ADAFACTOR, NORMUON, derive_for, parameterize
from tensor_engine.model_zoo.models import transformer, deep_transformer, gpt
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
print(tensor_engine.__file__)
def run(name, g, base, opt, batch, seq):
    d = derive_for(g, opt, init_independent_of=("depth",)); r = parameterize(d, opt)
    m = GraphModel(g, d, r, Shape(base, _ratios_of({"width": 1.0}), {"stream": 2}))
    try:
        s = step_constants(m, opt, batch=batch, seq_len=seq, betas=DEFAULT_BETAS)
        return "OK " + str({k[0]: (round(v.response.gain, 3), round(v.response.fro, 3)) for k, v in list(s.params.items())[:6]})
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:150]}"
for opt in (SHAMPOO, SOAP, ADAMUON, MUON, NORMUON, ADAFACTOR):
    for w in (8, 32, 64):
        base = {"vocab": 32, "d_model": w, "heads": 2, "head_dim": w // 2, "d_ff": 2 * w, "ctx": 8}
        print(opt.name, "gpt(1) d_model", w, "b2s8:", run("gpt", gpt(1), base, opt, 2, 8), flush=True)

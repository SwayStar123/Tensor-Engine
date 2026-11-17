"""Minimal reproducers; run with PYTHONPATH=<tree>."""
import dataclasses, tensor_engine
from tensor_engine import ADAMUON, MUON, SOAP, derive_for, parameterize, Chain
from tensor_engine.calculus import Orthogonal
from tensor_engine.model_zoo.models import mlp, gpt
from tensor_engine.step_constants import step_constants, GradientLaw, Stat, dense_columns
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.update_norms import PostSecondMoment, Balanced
from tensor_engine.validate import _ratios_of
print(tensor_engine.__file__)
def sc(g, base, opt, b, s):
    d = derive_for(g, opt, init_independent_of=("depth",)); r = parameterize(d, opt)
    m = GraphModel(g, d, r, Shape(base, _ratios_of({"width": 1.0}), {}))
    try:
        p = step_constants(m, opt, batch=b, seq_len=s, betas=DEFAULT_BETAS)
        return {k[0]: round(v.response.gain, 4) for k, v in p.params.items() if k[0][0] in "Whw"}
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:140]}"
mb = {"in": 32, "hidden": 128, "out": 10}
print("R1 AdaMuon, gelu MLP, batch 8:", sc(mlp(act="gelu"), mb, ADAMUON, 8, 1))
print("R1b AdaMuon, gelu MLP, batch 1 (one use):", sc(mlp(act="gelu"), mb, ADAMUON, 1, 1))
gb = {"vocab": 32, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}
print("R2 SOAP, gpt(1), batch 2 seq 8:", sc(gpt(1), gb, SOAP, 2, 8))
print("R2b Muon, gpt(1), batch 2 seq 8:", sc(gpt(1), gb, MUON, 2, 8))
print("R2c Muon exact_polar, gpt(1):", sc(gpt(1), gb, Chain(Orthogonal(orthogonaliser="exact_polar"), "muon_exact"), 2, 8))
print("R3 Muon, mlp random biases, width 8:", sc(mlp(zero_bias=False), {"in": 8, "hidden": 8, "out": 8}, MUON, 2, 4))
print("R3b Muon, mlp random biases, width 16:", sc(mlp(zero_bias=False), {"in": 16, "hidden": 16, "out": 16}, MUON, 2, 4))
print("R4 Balanced(tau=0.9), mlp relu, batch 8:", sc(mlp(), mb, Chain(Balanced(tau=0.9), "balanced_tau0.9"), 8, 1))
x = Stat(1.0)
law = dataclasses.replace(GradientLaw(16, dense_columns(24, 1, x), 1.0, Stat(0.1), 1.0, True, x), mean=0.05, mean_sd=0.02)
for name, t in (("Muon Orthogonal()", Orthogonal()), ("NorMuon-like PostSecondMoment rows", PostSecondMoment(Orthogonal(), "rows", beta=0.95))):
    try: print("R5 population mean on a one-use matrix law,", name, "->", t.first_step(law, DEFAULT_BETAS))
    except Exception as e: print("R5", name, "->", type(e).__name__, str(e)[:120])

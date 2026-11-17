import sys, numpy as np, tensor_engine
from tensor_engine import MUON, NORMUON, ADAFACTOR, ADAM_MINI, Chain, derive_for, parameterize
from tensor_engine.update_norms import Balanced
from tensor_engine.model_zoo.models import mlp, gpt
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
print(tensor_engine.__file__)
cases = [("mlp relu", mlp(depth=2), {"in": 32, "hidden": 128, "out": 10}, 8, 1),
         ("gpt1", gpt(1), {"vocab": 32, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}, 2, 8)]
opts = [MUON, NORMUON, ADAFACTOR, ADAM_MINI, Chain(Balanced(), "balanced"), Chain(Balanced(tau=0.9), "balanced_tau0.9")]
for cname, g, base, b, s in cases:
    for opt in opts:
        d = derive_for(g, opt, init_independent_of=("depth",)); r = parameterize(d, opt)
        m = GraphModel(g, d, r, Shape(base, _ratios_of({"width": 1.0}), {}))
        try: p = step_constants(m, opt, batch=b, seq_len=s, betas=DEFAULT_BETAS)
        except Exception as e: print(cname, opt.name, "REFUSES", str(e)[:90], flush=True); continue
        try: ms = [measure_first_step(g, opt, base, {"width": 1.0}, batch=b, seq=s, seed=k, derivation=d) for k in range(16)]
        except Exception as e: print(cname, opt.name, "measure failed", str(e)[:80], flush=True); continue
        out = []
        for key, st in p.params.items():
            if key[0].startswith(("W", "head", "unembed", "wte", "emb")):
                v = np.array([x.gain[key] for x in ms]); out.append((key[0], round(st.gain / v.mean(), 3)))
        print(cname, opt.name, "pred/measured gain:", out, flush=True)

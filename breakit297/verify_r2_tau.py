"""R2: SOAP/Shampoo on a GPT at seq > 1; Sinkhorn tau ignored by the mean field."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from laws import law
from tensor_engine import SOAP, SHAMPOO, MUON, derive_for, parameterize
from tensor_engine.model_zoo.models import gpt
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.update_norms import Balanced
g, base = gpt(1), {"vocab": 32, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}
for opt in (SOAP, SHAMPOO, MUON):
    d = derive_for(g, opt, init_independent_of=("depth",))
    m = GraphModel(g, d, parameterize(d, opt), Shape(base, {"width": 1.0}, {}))
    try:
        sc = step_constants(m, opt, batch=2, seq_len=8, betas=DEFAULT_BETAS)
        print(opt.name, "derives; W_k0 gain", round(sc.params[("W_k0", 0)].gain, 4))
    except Exception as e:
        print(opt.name, "RAISES", str(e)[:120])
l = law(64, 48, 16)
for tau in (1e-3, 0.5, 0.9):
    r = Balanced(iterations=3, tau=tau).first_step(l, (0.9, 0.95))
    print(f"Balanced tau={tau}: gain={r.gain:.5g} fro={r.fro:.5g}")

"""F200-S10 #1: Norm.first_step reads a LayerNorm's centred mean square as ms (1 - 1/n), the independent zero-mean
count, on a post-activation input whose entries share a mean: the true value is ms (1 - (E phi)^2 / E phi^2)."""
import math
import sys

import torch

from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, parameterize
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS

FN, EPS, WIDTH = (sys.argv[1] if len(sys.argv) > 1 else "relu"), 0.5, 1024
g = Graph()
din, d, out = g.dim("din", base_size=16), g.dim("d", width=1), g.dim("out", base_size=4)
h = g.act(g.linear(g.linear(g.input("tokens", din), d, "embed"), d, "W1"), FN, name="phi")
y = g.norm(h, "ln", gain=False, kind="layer", eps=EPS)
g.loss(g.linear(y, out, "head"), CROSS_ENTROPY)
derivation = derive_for(g, ADAM)
torch.manual_seed(0)
model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape({"din": 16, "d": WIDTH, "out": 4}, {"width": 1.0}, {}))
constants = step_constants(model, ADAM, batch=64, seq_len=1, betas=DEFAULT_BETAS)
got_in, got = constants.forward["phi"][0].rms, constants.forward["ln"][0].rms

tokens = torch.randint(0, 16, (4096, 1))
with torch.no_grad():
    _, rec = model.forward(tokens, record=True)
phi, ln = rec["phi"][0], rec["ln"][0]
ms, mean = float((phi ** 2).mean()), float(phi.mean())
cosine = mean ** 2 / ms                                    # pair cosine (E phi)^2 / E phi^2
expected = math.sqrt(ms * (1 - cosine) / (ms * (1 - cosine) + EPS))
print(f"{FN}: input rms got {got_in:.4f} measured {math.sqrt(ms):.4f}; pair cosine {cosine:.4f}")
print(f"LayerNorm(eps={EPS}) output rms: got {got:.4f}  expected {expected:.4f}  measured {float((ln ** 2).mean()) ** 0.5:.4f}")
print(f"independent-count reading sqrt(ms (1-1/n) / (ms (1-1/n) + eps)) = {math.sqrt(ms*(1-1/WIDTH)/(ms*(1-1/WIDTH)+EPS)):.4f}")

# the backward at a negligible eps: d ln / d phi scales as 1 / sqrt(centred ms), so the same count misreads it
g2 = Graph()
din, d, out = g2.dim("din", base_size=16), g2.dim("d", width=1), g2.dim("out", base_size=4)
h = g2.act(g2.linear(g2.linear(g2.input("tokens", din), d, "embed"), d, "W1"), FN, name="phi")
g2.loss(g2.linear(g2.norm(h, "ln", gain=False, kind="layer", eps=1e-12), out, "head"), CROSS_ENTROPY)
derivation = derive_for(g2, ADAM)
model = GraphModel(g2, derivation, parameterize(derivation, ADAM), Shape({"din": 16, "d": WIDTH, "out": 4}, {"width": 1.0}, {}))
try:
    constants = step_constants(model, ADAM, batch=64, seq_len=1, betas=DEFAULT_BETAS)
except Exception as refusal:
    raise SystemExit(f"eps=1e-12 backward: refused ({type(refusal).__name__}: entry atom)")
got = constants.backward["phi"][0] / constants.backward["ln"][0]
logits, rec = model.forward(tokens, record=True, retain_grad=True)
logits[0].square().sum().backward()                       # any cotangent: the ratio through the norm is linear in it
measured = float(rec["phi"][0].grad.square().mean() / rec["ln"][0].grad.square().mean())
print(f"LayerNorm(eps=1e-12) backward mean-square ratio d phi / d ln: got {got:.4f}  expected {got / (1 - cosine):.4f}  measured {measured:.4f}")

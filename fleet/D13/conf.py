"""One cheap 3-width conformance row per op class: python conf.py <class>"""
import sys, time, warnings
import torch, torch.nn.functional as Fn
from torch import nn
from tensor_engine import ADAM, MSE, validate
from tensor_engine.assumptions import DataLaw
from tensor_engine.verification import summary
from harness import net, X
warnings.simplefilter("ignore")

def glu(s, w):
    s.g = nn.Linear(w, 2 * w, bias=False)


def temp(s, w):
    s.t = nn.Parameter(torch.ones(()))


def gate(s, w):
    s.gate = nn.Parameter(torch.zeros(()))

CASES = {
 "relu_where": (lambda s, h: torch.where(h > 0, h, 0.0), None),
 "abs": (lambda s, h: h * torch.sign(h), None),
 "clamp_relu_form": (lambda s, h: torch.relu(h + 1) - torch.relu(h - 1) - 1, None),
 "pow": (lambda s, h: h ** 3, None),
 "sqrt_floor": (lambda s, h: torch.sqrt(h * h + 1), None),
 "exp": (lambda s, h: torch.exp(torch.neg(h.square())), None),
 "softcap": (lambda s, h: 15 * torch.tanh(h / 15), None),
 "swiglu": (lambda s, h: (lambda a, b: a * Fn.silu(b))(*s.g(h).chunk(2, -1)), glu),
 "geglu": (lambda s, h: (lambda a, b: a * Fn.gelu(b))(*s.g(h).chunk(2, -1)), glu),
 "glu": (lambda s, h: (lambda a, b: a * torch.sigmoid(b))(*s.g(h).chunk(2, -1)), glu),
 "temperature": (lambda s, h: h * (1 / s.t), temp),
 "log_temperature": (lambda s, h: h * torch.exp(s.gate), gate),
 "sigmoid_gate": (lambda s, h: torch.sigmoid(s.gate) * h, gate),
 "sign_where": (lambda s, h: torch.where(h > 0, 1.0, -1.0), None),
 "ste_sign": (lambda s, h: h + (torch.sign(h) - h).detach(), None),
 "ste_round": (lambda s, h: h + (torch.round(h) - h).detach(), None),
}
name = sys.argv[1]
op, extra = CASES[name]
t0 = time.time()
Y = torch.randn(32, 2, generator=torch.Generator().manual_seed(1))
v = validate.verify(net(op, extra), lambda m: (X,), {"x": "BF"}, ADAM, {"width": (8, 16)}, objective=MSE,
                    data_law=DataLaw(gaussian_target_rms=1.0), ratios=(1, 2, 4), pilot_seeds=2, max_seeds=8)
print(f"### {name} ({time.time() - t0:.0f}s) refused={v.refused!r}")
print(summary(v.rules))

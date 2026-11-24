"""Stripping probe 2: LayerNorm trunk (as the VAE), the KL parts with and without the reconstruction path."""
import traceback
from dataclasses import replace

import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine.assumptions import Assumptions, GradientScale
from tensor_engine.onset import init_forward, orders

BOUND = 5.0


SCALAR = {"square": lambda u, raw: raw ** 2, "exp_only": lambda u, raw: torch.exp(u),
          "exp_minus_u": lambda u, raw: torch.exp(u) - u, "cosh": lambda u, raw: torch.exp(u) + torch.exp(-u),
          "tanh_square": lambda u, raw: u ** 2, "raw_minus_tanh": lambda u, raw: raw - u,
          "exp_minus_raw": lambda u, raw: torch.exp(u) - raw}


class Net(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.trunk = nn.Linear(16, width)
        self.norm = nn.LayerNorm(width)
        self.mu = nn.Linear(width, 4)
        self.lv = nn.Linear(width, 4)
        self.dec = nn.Linear(4, width)
        self.out = nn.Linear(width, 16)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, x, noise):
        kind = self.kind
        h = self.norm(self.trunk(x))
        mu = self.mu(h)
        u = BOUND * torch.tanh(self.lv(h) / BOUND)
        kl_mu = 0.5 * (mu ** 2).sum(-1)
        kl_lv = -0.5 * (1 + u - torch.exp(u)).sum(-1)
        if kind in SCALAR:
            return SCALAR[kind](u, self.lv(h)).sum(-1) + 0 * noise.sum(-1)
        if kind == "kl_mu":
            return kl_mu + 0 * noise.sum(-1)
        if kind == "kl_lv":
            return kl_lv + 0 * noise.sum(-1)
        if kind == "kl_both":
            return kl_mu + kl_lv + 0 * noise.sum(-1)
        if kind == "kl_joint":
            return -0.5 * (1 + u - mu ** 2 - torch.exp(u)).sum(-1) + 0 * noise.sum(-1)
        z = mu if kind.startswith("det") else mu + torch.exp(0.5 * u) * noise
        recon = ((self.out(torch.relu(self.dec(z))) - x) ** 2).mean(-1)
        tail = kind.split("+")[1]
        return recon + {"none": 0, "mu": kl_mu, "lv": kl_lv, "both": kl_mu + kl_lv,
                        "joint": -0.5 * (1 + u - mu ** 2 - torch.exp(u)).sum(-1)}[tail]


def show(label, values, names):
    print(f"  {label}: " + ", ".join(f"{n}={values.get(n)}" for n in names))


def run(kind):
    print(f"===== {kind}", flush=True)
    try:
        traced = trace(lambda width: Net(width, kind), lambda m: (torch.randn(8, 16), torch.randn(8, 4)),
                       None, {"x": "BF", "noise": "BF"}, axes={"width": (32, 64)})
        d = derive_for(traced.graph, ADAM)
        rules = parameterize(d, ADAM)
        init = derive_for(traced.graph, ADAM, replace(Assumptions(), gradient_scale=GradientScale.INIT))
        run_ = orders(d, ADAM, damping=False)
        steps = [*run_.grad, *run_.lower.grad]
        for name, r in rules.items():
            if name in d.params:
                p = d.params[name]
                print(f"{name:13s} init {str(r.init_std):9s} eps {str(r.eps):9s} | grad training {p.grad} init "
                      f"{init.params[name].grad} | onset {[str(s[name]) for s in steps]}")
        tensors = [t for t in d.forward if "." not in t and t not in ("x", "noise")]
        show("forward(training)", d.forward, tensors)
        show("onset.init_forward", init_forward(d), tensors + ["mu.bias", "lv.bias"])
        show("grad(init-scale)", init.grad, tensors)
        show("onset step-1 tensor_grad", run_.tensor_grad[0], tensors)
        print("  stated:", [a.statement[:40] for a in d.stated if a.name == "correlated operands do not cancel"])
    except Exception as error:
        print("ERROR", type(error).__name__, str(error)[:600])
        traceback.print_exc(limit=4)


for kind in (*SCALAR, "kl_both", "kl_joint", "noise+mu", "noise+lv", "noise+both",
             "noise+joint", "det+lv", "det+joint"):
    run(kind)

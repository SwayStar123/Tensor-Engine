"""Shipped-path harness for the P401 checks: the pre-norm ReLU-MLP stack of PR #383's `tests/test_depth_write_gram.py`
(copied: that file is not on cl-train-v43), traced and run as a `GraphModel` under `EngineOptimizer`, float64.
Run with PYTHONPATH at a worktree of origin/cl-train-v43."""
import functools
import math
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, Assumptions, Coherence, derive_for, parameterize, roles
from tensor_engine.frontend import trace
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import EngineOptimizer

S1, S2, D0 = 1.2, 1.3, 4
BASE_WIDTH, ETA, EPS, BETAS = 32, 0.5 / 32, 1e-12, (0.9, 0.99)
W_A, W_B = "blocks.0.a.weight", "blocks.0.b.weight"


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        nn.init.normal_(self.a.weight, std=S1 / width ** 0.5)
        nn.init.normal_(self.b.weight, std=S2 / width ** 0.5)

    def forward(self, h):
        return h + self.b(torch.relu(self.a(F.rms_norm(h, (self.width,)))))


class Stack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.width = width
        self.inp = nn.Linear(D0, width, bias=False).requires_grad_(False)
        nn.init.normal_(self.inp.weight, std=D0 ** -0.5)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.out = nn.Linear(width, 1, bias=False).requires_grad_(False)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(F.rms_norm(h, (self.width,)))


@functools.cache
def traced():
    torch.manual_seed(0)
    return trace(lambda width, depth: Stack(width, depth), lambda m: (torch.randn(1, D0),), None,
                 {"x": "BF"}, axes={"width": (BASE_WIDTH, 2 * BASE_WIDTH), "depth": (1, 2)})


@functools.cache
def end(how):
    d = derive_for(traced().graph, ADAM, Assumptions(depth_coherence=how))
    assert not d.unresolved
    return d, parameterize(d, ADAM)


def stream_seed(seed, *labels) -> int:
    return zlib.crc32("/".join(map(str, (seed,) + labels)).encode())


def unit_input(seed, label="input"):
    x = torch.randn(1, 1, D0, dtype=torch.float64, generator=torch.Generator().manual_seed(stream_seed(seed, label)))
    return x / x.norm() * D0 ** 0.5


def build(how, width, depth, seed, eps=EPS):
    """The engine-init model, its `EngineOptimizer` and the unit-RMS training input (PR #383's `build`)."""
    t, (d, rules) = traced(), end(how)
    model = t.engine_model({"width": width, "depth": depth}, rules, d)
    with torch.no_grad():
        for op in model.graph.ops:
            for layer in range(model.copies(op)) if op.param is not None else ():
                torch.manual_seed(stream_seed(seed, op.param.name, layer))
                model.params[model.key(op.param.name, layer)].copy_(model._init(op))
    opt = EngineOptimizer(param_groups(model, ETA, eps, optimizer=ADAM, base_betas=BETAS))
    return model, opt, unit_input(seed)


def writes(model, x):
    """The executed residual writes U_l (rows, flattened over the probes in x) and the stream start."""
    (block,) = roles.blocks(model.graph).values()
    with torch.no_grad():
        _, rec = model(None, record=True, inputs={"x": x})
    h = rec[block.stream.name] + rec[block.output.name]
    return torch.stack([(h[l + 1] - h[l]).reshape(-1) for l in range(len(h) - 1)]), h[0]


def rho(U):
    G = U @ U.T
    D, Q = float(G.trace()), float(G.sum())
    return (Q / D - 1) / (U.shape[0] - 1)


def output(model, x):
    (y,), _ = model(None, inputs={"x": x})
    return y


def weak_branch(width, depth, seed, a, eta, eps_hat, sigma2=1.0, train_first=0.0):
    """The answers' theorem setting on the shipped path: the engine-built stack with W_b rescaled to c sigma2 / sqrt(n),
    c = a / L; W_b's Adam group at lr c eta / n and eps eps_hat / n (the theorem's normalized step eta and damping
    eps_hat); W_a at lr train_first / n (0: frozen). Returns model, opt, x, and the constants the reference reads:
    sigma1, s (embedding RMS) and the read vector r = n out."""
    model, opt, x = build(Coherence.ALIGNED, width, depth, seed)
    c = a / depth
    sigma1 = None
    with torch.no_grad():
        for k, p in model.params.items():
            if k.startswith(W_B):
                p.mul_(c * sigma2 / width ** 0.5 / float(p.pow(2).mean().sqrt()))
            if k.startswith(W_A):
                sigma1 = float(p.pow(2).mean().sqrt()) * width ** 0.5 if sigma1 is None else sigma1
    for g in opt.param_groups:
        if g["name"].startswith(W_B):
            g["lr"], g["eps"] = c * eta / width, eps_hat / width
        elif g["name"].startswith(W_A):
            g["lr"] = train_first / width
        else:
            raise AssertionError(g["name"])
    (out,) = [p for k, p in model.params.items() if k.startswith("out.")]
    return model, opt, x, sigma1, out.detach().reshape(-1) * width

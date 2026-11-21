"""Shipped-path harness for the depth write Gram (owner referee, engine work item 1).

Everything executed is the engine's: graph (`model_zoo.prenorm_mlp_stack` or the same builder with a variant unit),
`derive_for`, `parameterize`, `GraphModel`, `param_groups`, `EngineOptimizer`, `loss_fn`. This file only builds, steps,
and contracts Q and D from the recorded residual outputs minus carries.
Run with PYTHONPATH=<v43 worktree>.
"""
from __future__ import annotations

import math
import os

import torch

from tensor_engine import ADAM, LION, Assumptions, Coherence, Mono, derive_for, parameterize
from tensor_engine.graph import DENSE, Graph
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import _ratios

torch.set_num_threads(int(os.environ.get("SHIP_THREADS", "2")))      # the VM is shared: 2 threads at most over all runs
DT = torch.float64
BASE_DEPTH = 4
BETAS = (0.9, 0.99)
OPTIMIZERS = {"adam": ADAM, "lion": LION}
ENDS = {"independent": Coherence.INDEPENDENT, "aligned": Coherence.ALIGNED}
D_IN, D_OUT = 16, 8


def stack(unit: str = "relu", zero_last: bool = False) -> Graph:
    """`prenorm_mlp_stack` (the engine's own graph); its builder repeated only for the control units: ``unit``
    "linear" drops the activation, ``zero_last`` zero-initialises the unit's last map."""
    if unit == "relu" and not zero_last:
        return prenorm_mlp_stack()
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in, encoding=DENSE), d, "W_e"), "stream", depth=Mono.of(depth=1))
    z = g.linear(g.norm(h, "ln", gain=False), d_ff, "W_a")
    b = g.linear(g.act(z, "relu", name="act") if unit == "relu" else z, d, "W_b", zero_init=zero_last)
    h = g.residual(h, b, "res", scale=None)
    g.loss(g.linear(g.norm(h, "ln_f", gain=False), d_out, "W_out"))
    return g


def build(depth: int, end: str, opt: str, seed: int, width: int, unit: str = "relu", zero_last: bool = False,
          frozen: bool = False, d_out: int = D_OUT):
    """(model, derivation, rules): the stack at ``depth`` with coefficients transferred from `BASE_DEPTH` by the
    derivation at depth-coherence ``end``. ``frozen``: embedding and readout frozen (`Graph.freeze`)."""
    graph = stack(unit, zero_last)
    if frozen:
        graph.freeze("W_e", "W_out")
    optimizer = OPTIMIZERS[opt]
    d = derive_for(graph, optimizer, Assumptions(depth_coherence=ENDS[end]), init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    torch.manual_seed(seed)
    shape = Shape({"in": D_IN, "d_model": width, "d_ff": width, "out": d_out}, _ratios("depth", depth / BASE_DEPTH),
                  {"stream": BASE_DEPTH})
    return GraphModel(graph, d, rules, shape).to(DT), d, rules


def engine_optimizer(model, opt: str, base_lr: float, base_eps: float | None):
    optimizer = OPTIMIZERS[opt]
    eps = base_eps if opt == "adam" else None
    return EngineOptimizer(param_groups(model, base_lr, eps, optimizer=optimizer, base_betas=BETAS))


_gen = torch.Generator().manual_seed(12345)
TEACHER = (torch.randn(D_IN, 32, generator=_gen, dtype=DT), torch.randn(32, D_OUT, generator=_gen, dtype=DT))


def batch(n: int, seed: int):
    """Gaussian features; class = argmax of a fixed random teacher MLP (as `experiments/depth_coherence.py`)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, D_IN, generator=gen, dtype=DT)
    return x, (torch.relu(x @ TEACHER[0]) @ TEACHER[1]).argmax(-1)


def branch_factor(model) -> float:
    (res,) = [op for op in model.graph.ops if op.output.name == "res"]
    return model.factor(res)


@torch.no_grad()
def gram(model, x) -> dict:
    """Q, D, J, rho of the units' whole writes U_l = h_{l+1} - h_l (executed residual outputs minus carries), pooled
    over the probe inputs ``x``; makeup, stream RMS, write RMS (also per unit branch factor)."""
    _, rec = model(None, record=True, inputs={"x": x})
    h1 = rec["stream"][0]
    hs = torch.stack([h1] + rec["res"])
    u = (hs[1:] - hs[:-1]).flatten(1)
    g = u @ u.T
    depth, count = u.shape[0], h1.numel()
    big_d, big_q = g.diagonal().sum().item(), g.sum().item()
    j = big_q / big_d if big_d else math.nan      # no write yet (a zero-init last map at init)
    c = branch_factor(model)
    write = math.sqrt(big_d / (depth * count))
    return {"Q": big_q / count, "D": big_d / count, "J": j, "rho": (j - 1) / (depth - 1),
            "makeup": math.sqrt(big_q / h1.pow(2).sum().item()), "stream_rms": hs[-1].pow(2).mean().sqrt().item(),
            "embed_rms": h1.pow(2).mean().sqrt().item(), "write_rms": write, "write_rms_per_factor": write / c,
            "c": c, "gram": g / count}


def eps_over_gradient(opt) -> dict:
    """Per engine parameter (worst layer): the group's eps over its gradient's nonzero-entry median and RMS."""
    out: dict[str, dict] = {}
    for group in opt.param_groups:
        (p,) = group["params"]
        if p.grad is None or group.get("eps") is None:
            continue
        a = p.grad.abs().flatten()
        nz = a[a > 0]
        if not nz.numel():
            continue        # an all-zero gradient (below a zero-init map): no step, nothing to damp
        row = {"eps": group["eps"], "eps_over_median": group["eps"] / nz.median().item(),
               "eps_over_rms": group["eps"] / a.pow(2).mean().sqrt().item(),
               "step_over_lr": (a / (a + group["eps"]))[a > 0].mean().item()}
        name = group["name"].rsplit("__", 1)[0]
        if name not in out or row["eps_over_median"] > out[name]["eps_over_median"]:
            out[name] = row
    return out


def train(model, opt, steps, data, probe, random_sign_seed: int | None = None, on_first_grad=None) -> dict:
    """Step ``opt`` on ``data(step)`` batches; `gram` on ``probe`` at step 0 and at each horizon in ``steps``.
    ``random_sign_seed``: the null, every entry's gradient keeps its size and takes a fixed random sign."""
    signs = None
    if random_sign_seed is not None:
        gen = torch.Generator().manual_seed(random_sign_seed)
        signs = {k: torch.randint(0, 2, p.shape, generator=gen).to(DT) * 2 - 1 for k, p in model.params.items()}
    out = {0: gram(model, probe)}
    for step in range(1, max(steps) + 1):
        x, y = data(step)
        opt.zero_grad()
        loss = loss_fn(model(None, inputs={"x": x})[0], y)
        loss.backward()
        if signs is not None:
            for k, p in model.params.items():
                if p.grad is not None:
                    p.grad = p.grad.abs() * signs[k]
        if step == 1 and on_first_grad is not None:
            on_first_grad(opt)
        opt.step()
        if step in steps:
            out[step] = gram(model, probe) | {"loss": loss.item()}
    return out

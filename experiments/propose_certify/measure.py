"""Measure a model's scaling terms as a black box: no per-op code, no op name read.

A model family ``make(n) -> (module, inputs)`` is run at several widths under a dispatch recorder that sees every ATen
call. The terms are the RMS of each recorded value at init, of each parameter's update acting on it (a small step along
the optimizer's direction), and of each gradient; each term's degree in each parameter's scale is read by rescaling the
parameter. A term's exponent is its log-log slope over the widths. Nothing here is a proof: it is the proposer's input.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch.utils._python_dispatch import TorchDispatchMode

LAMBDAS = (2.0 ** -0.5, 2.0 ** 0.5)
# Relative residual of op(lambda u) against lambda^k op(u) below which the op is read homogeneous: a safeguard
# constant (a norm's eps) is then read in its limit, as AutoP reads literals below 1e-3 (autop.md 3.4).
HOMOGENEOUS_TOL = 1e-3
STEP = 1e-5                 # the update's relative size in the finite difference


def rms(t: torch.Tensor) -> float:
    return float(t.double().pow(2).mean().sqrt()) if t.numel() else 0.0


def _tensors(args):
    for a in args:
        if isinstance(a, torch.Tensor):
            yield a
        elif isinstance(a, (list, tuple)):
            yield from _tensors(a)


def _scaled(args, factor):
    if isinstance(args, torch.Tensor):
        return args * factor if args.is_floating_point() else args
    if isinstance(args, (list, tuple)):
        return type(args)(_scaled(a, factor) for a in args)
    return args


@dataclass
class Node:
    name: str                       # the ATen overload, for reports only: no rule reads it
    deps: frozenset                 # parameter names and "data" the value depends on
    inputs: tuple[int, ...]         # producing nodes of its float tensor operands
    degree: float | None            # joint Euler degree in its float operands; None: not homogeneous (a site)
    value: torch.Tensor | None = None


class Recorder(TorchDispatchMode):
    """Every ATen call of one forward pass, with what each value depends on and whether the call is homogeneous."""

    def __init__(self, sources: dict[int, str], test_sites: bool):
        super().__init__()
        self.nodes: list[Node] = []
        self.producer: dict[int, int] = {}
        self.sources, self.test_sites, self.keep = sources, test_sites, []

    def _degree(self, func, args, kwargs, out) -> float | None:
        if not any(t.is_floating_point() for t in _tensors(args)):
            return 0.0
        state, degrees = torch.get_rng_state(), []
        for factor in LAMBDAS:
            torch.set_rng_state(self.rng)
            moved = func(*_scaled(args, factor), **kwargs)
            for a, b in zip(_tensors([out]), _tensors([moved]), strict=True):
                if not a.is_floating_point():
                    if not torch.equal(a, b):
                        return None
                    continue
                if not rms(a) or not math.isfinite(rms(a)):
                    continue
                k = math.log(max(rms(b), 1e-300) / rms(a)) / math.log(factor)
                if rms(b - factor ** k * a) > HOMOGENEOUS_TOL * rms(b):
                    return None
                degrees.append(k)
        torch.set_rng_state(state)
        if not degrees:
            return 0.0
        return degrees[0] if max(degrees) - min(degrees) < 1e-2 else None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.rng = torch.get_rng_state()
        out = func(*args, **kwargs)
        operands = [t for t in _tensors(args)]
        if not any(id(t) in self.producer or id(t) in self.sources for t in operands):
            return out      # a constant: nothing traced reaches it
        deps = frozenset().union(*(
            self.nodes[self.producer[id(t)]].deps if id(t) in self.producer else frozenset({self.sources[id(t)]})
            for t in operands if id(t) in self.producer or id(t) in self.sources))
        inputs = tuple(self.producer[id(t)] for t in operands if id(t) in self.producer and t.is_floating_point())
        degree = self._degree(func, args, kwargs, out) if self.test_sites else 0.0
        outs = list(_tensors([out]))
        value = next((t for t in outs if t.is_floating_point()), None)
        self.nodes.append(Node(str(func), deps, inputs, degree, value))
        for t in outs:
            self.producer[id(t)] = len(self.nodes) - 1
        self.keep.extend((*operands, *outs))
        return out


@dataclass
class Run:
    """One forward and backward at one parameter state."""
    nodes: list[Node]
    output: torch.Tensor
    grads: dict[str, torch.Tensor]


def forward(model, inputs, cotangent=None, test_sites=False, grads=True) -> Run:
    params = dict(model.named_parameters())
    sources = {id(p): k for k, p in params.items()} | {id(x): "data" for x in inputs}
    with Recorder(sources, test_sites) as rec:
        out = model(*inputs)
    for node in rec.nodes:
        node.value = None if node.value is None else node.value.detach()
    found = {}
    if grads:
        loss = (out * cotangent).sum()
        used = [k for k, p in params.items() if p.requires_grad]
        got = torch.autograd.grad(loss, [params[k] for k in used], allow_unused=True)
        found = {k: g.detach() for k, g in zip(used, got) if g is not None}
    return Run(rec.nodes, out.detach(), found)


DIRECTIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "sgd": lambda g: -g,
    "adam": lambda g: -torch.sign(g),       # Adam's first step with eps -> 0
}


@dataclass
class Terms:
    """One state's terms at one width and seed: log RMS, ``None`` for an exact zero."""
    init: dict[int, float | None] = field(default_factory=dict)             # node -> log rms
    change: dict[tuple[int, str], float | None] = field(default_factory=dict)   # (node, param) -> log rms per unit lr
    grad: dict[str, float | None] = field(default_factory=dict)
    weight: dict[str, float | None] = field(default_factory=dict)


def _log(x: float) -> float | None:
    return math.log(x) if x > 0 and math.isfinite(x) else None


def terms(model, inputs, cotangent, optimizer: str, watch: list[int] | None = None) -> tuple[Terms, Run]:
    """The terms at the model's current parameters; ``watch`` limits the nodes (default: all)."""
    base = forward(model, inputs, cotangent, test_sites=watch is None)
    watch = range(len(base.nodes)) if watch is None else watch
    out = Terms()
    params = dict(model.named_parameters())
    for i in watch:
        v = base.nodes[i].value
        out.init[i] = None if v is None else _log(rms(v))
    for name, g in base.grads.items():
        out.grad[name] = _log(rms(g))
        out.weight[name] = _log(rms(params[name].detach()))
        direction = DIRECTIONS[optimizer](g)
        if not rms(direction):
            continue
        step = STEP * (rms(params[name].detach()) or 1.0) / rms(direction)      # a zero-init parameter: unit scale
        saved = params[name].detach().clone()
        with torch.no_grad():
            params[name].add_(step * direction)
        moved = forward(model, inputs, grads=False)     # grad mode on, as the base run: same recorded calls
        with torch.no_grad():
            params[name].copy_(saved)
        if [n.name for n in moved.nodes] != [n.name for n in base.nodes]:
            raise ValueError("the program's op sequence depends on its values")
        for i in watch:
            a, b = base.nodes[i].value, moved.nodes[i].value
            if a is not None and b is not None and a.shape == b.shape:
                out.change[i, name] = _log(rms(b - a) / step)
    return out, base


def build(make, n: int, seed: int, shifts: dict[str, float], base_width: int, dtype=torch.float64):
    """The family's model at width ``n`` with each parameter scaled by ``(n / base_width) ** -shift``."""
    torch.manual_seed(seed)
    model, inputs = make(n)
    model = model.to(dtype)
    inputs = tuple(x.to(dtype) if x.is_floating_point() else x for x in inputs)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.mul_((n / base_width) ** -shifts.get(name, 0.0))
        out = model(*inputs)
    torch.manual_seed(seed + 1000)
    return model, inputs, torch.randn(out.shape, dtype=dtype)

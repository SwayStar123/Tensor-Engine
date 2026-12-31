"""Numerical checks of Lipschitz certificates (`tensor_engine.lipschitz`): a primitive's `OpBound` and a composed
certificate must hold at random points and at the worst points a gradient ascent on the ratio finds.

A bound holds on the balls of its magnitude bounds, so every check evaluates the bound at the radii the two points
actually reach (each input's and the weight's larger norm), which needs no projection onto a ball."""
from __future__ import annotations

from dataclasses import replace

import math

import torch

from tensor_engine import ADAM, derive, derive_for, lipschitz as L, parameterize
from tensor_engine.defn.lipschitz import numerator_rms
from tensor_engine.primitives import of
from tensor_engine.torch_model import GraphModel, Shape

from .cached import cache

KEY_AXIS = 2           # pairwise tensors are (batch, query, key, *features)
SEQ = 5
HEADS = {"heads": 3, "head_dim": 2}           # merged heads fill d_model (6) and RoPE needs an even head_dim


def build(graph, base=None, blocks: int = 1, seed: int = 0, derivation=None, ratios=None, rules=None):
    """A float64 `GraphModel` (every growing base dim 6 unless given, a fixed one its exact extent; ``blocks`` base
    blocks per stream) at the axes' ``ratios`` (default 1: the base shape), derived under Adam (or ``derivation``)."""
    d = derivation or derive(graph)
    streams = {op.output.name for op in graph.ops if of(op).stream_role == "start"}
    sizes = {name: 6 if dim.extent is None else dim.extent for name, dim in graph.dims.items()}
    shape = Shape(sizes | dict(base or {}),
                  {axis: 1.0 for axis in graph.scaling_axes} | dict(ratios or {}), dict.fromkeys(streams, blocks))
    torch.manual_seed(seed)
    return GraphModel(graph, d, parameterize(d, ADAM) if rules is None else rules, shape).double()


def _logits(model, inputs):
    torch.manual_seed(0)
    (y,), _ = model(None, inputs=inputs)
    return y


@cache
def _adam_setup(builder):
    graph = builder()
    d = derive_for(graph, ADAM)
    return graph, d, parameterize(d, ADAM)


def norm_of(x: torch.Tensor, norm: str, n_features: int) -> torch.Tensor:
    """`lipschitz.measure`, differentiable (a masked entry, -inf, is absent)."""
    x = x.masked_fill(torch.isneginf(x), 0.0)
    if norm == "keys_l1":
        return x.abs().sum(KEY_AXIS).max()
    flat = x.flatten(x.dim() - n_features) if n_features else x.unsqueeze(-1)
    # the root after the max: a zero slot's root has an infinite derivative, NaN through the max's zero
    return {"rms": lambda: flat.pow(2).mean(-1).max().sqrt(), "max": lambda: flat.abs().max(),
            "l1": lambda: flat.abs().sum(-1).max()}[norm]()


def difference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a - b, zero where both are masked (-inf)."""
    return torch.where(torch.isneginf(a) & torch.isneginf(b), 0.0, a - b)


def _item(x) -> float:
    return x.detach().item() if isinstance(x, torch.Tensor) else float(x)


def _quotient(a: float, b: float) -> float:
    """a / b for a measured quantity a and its bound b: 0 when a is 0, inf when b is 0 or either is NaN (a NaN is never
    a pass)."""
    if a == 0:
        return 0.0
    return a / b if b > 0 and math.isfinite(a) else math.inf


class OpCheck:
    """One op of a `GraphModel` at layer 0: its function of (inputs, effective weight), its rule, and the worst ratio
    of the actual change (and magnitude) to the bound."""

    def __init__(self, model, op, values: dict, certificate, seq_len: int):
        self.model, self.op, self.cert = model, op, certificate
        self.ctx = replace(model.ctx, seq_len=seq_len, buffer=lambda name: model.fixed_buffer(name, 0))
        self.x0 = [values[t.name].detach().double() for t in op.inputs]
        self.w0 = None if op.param is None else model.used_parameter(op, 0).detach().double()
        self.states = [certificate.tensors[t.name] for t in op.inputs]

    def run(self, xs, w):
        torch.random.default_generator.manual_seed(0)    # a random op (dropout) draws the same mask at both points
        return of(self.op).run(self.op, xs, w, self.ctx)

    def bound(self, xs, xs2, w, w2):
        """The rule at the radii both points reach: each input's measured norms (the larger of the two points) in every
        norm its slot can be read in, the one its state names as the size and the rest as `also`."""
        operands = []
        for s, t, a, b in zip(self.states, self.op.inputs, xs, xs2):
            pairwise = s.keys is not None
            radii = {n: L.const(max(L.measure(L.features_last(a, t), n, len(t.dims), KEY_AXIS),
                                    L.measure(L.features_last(b, t), n, len(t.dims), KEY_AXIS)))
                     for n in L.NORMS if pairwise or n != "keys_l1"}
            operands.append(L.Measured(s.norm, radii.pop(s.norm), s.numel, s.keys, also=radii))
        values = {}
        if w is not None:
            values["w"] = max(of(self.op).weight_norm(self.op, w.detach(), self.ctx),
                              of(self.op).weight_norm(self.op, w2.detach(), self.ctx))
        bound = L.op_bound(self.op, operands, None if w is None else L.symbol("w"), self.ctx)
        constants = (*bound.inputs, bound.size, *bound.also.values(), *(() if bound.weight is None else (bound.weight,)))
        for name in {s for c in constants for s in c.symbols() if s.startswith(L.FLOOR)}:
            # the premise at both points: the smaller normalised-group RMS either meets
            rms = min(numerator_rms(of(self.op), self.op, [x.detach() for x in p], q, self.ctx).min().item()
                      for p, q in ((xs, w), (xs2, w2)))
            values[name] = 1 / rms if rms > 0 else math.inf
        for name in {s for c in constants for s in c.symbols() if s.startswith(L.SPREAD)}:
            # the premise at both points and in their difference
            values[name] = max(L.spread_ratio(self.op, [x.detach() for x in p], self.ctx)
                               for p in (xs, xs2, [a - b for a, b in zip(xs, xs2)]))
        return bound, values

    def unbounded(self) -> frozenset[str]:
        """The reasons the op's own rule, at the sizes of its executed inputs, returns an unbounded constant."""
        b, _ = self.bound(self.x0, self.x0, self.w0, self.w0)
        constants = (*b.inputs, b.size, *b.also.values(), *(() if b.weight is None else (b.weight,)))
        return frozenset().union(*(c.reasons for c in constants))

    def _measure(self, xs, xs2, w, w2):
        """The change, its bound and the magnitude ratio at two points."""
        b, values = self.bound([x.detach() for x in xs], [x.detach() for x in xs2], w, w2)
        y, y2 = self.run(xs, w), self.run(xs2, w2)
        out = self.op.output
        change = norm_of(L.features_last(difference(y, y2), out), b.norm, len(out.dims))
        allowed = sum(lip.evaluate(values) * norm_of(L.features_last(difference(a, c), t), read, len(t.dims))
                      for lip, read, a, c, t in zip(b.inputs, b.reads, xs, xs2, self.op.inputs))
        if w is not None:
            allowed = allowed + b.weight.evaluate(values) * of(self.op).weight_norm(self.op, (w - w2).detach(), self.ctx)
        magnitude = 0.0
        for norm, bound in {b.norm: b.size, **b.also}.items():
            if norm == "keys_l1" and b.keys is None:
                raise ValueError(f"{self.op.output.name}: a bound in keys_l1 on a tensor that is not pairwise")
            size = max(norm_of(L.features_last(v.detach(), out), norm, len(out.dims)).item() for v in (y, y2))
            magnitude = max(magnitude, _quotient(size, bound.evaluate(values)) if bound.bounded else 0.0)
        return change, allowed, magnitude

    def worst(self, trials: int = 20, steps: int = 60, seed: int = 0) -> tuple[float, float]:
        """The largest ratios over random perturbations at several scales and a gradient ascent on the change ratio."""
        gen = torch.Generator().manual_seed(seed)
        worst = (0.0, 0.0)
        for trial in range(trials):
            scale = 10.0 ** (-3 + 3 * trial / max(trials - 1, 1))
            xs = [x + scale * x.masked_fill(x.isneginf(), 0.0).abs().mean().clamp_min(1e-3)
                  * torch.randn(x.shape, generator=gen, dtype=x.dtype) for x in self.x0]
            w = None if self.w0 is None else self.w0 + scale * self.w0.abs().mean().clamp_min(1e-3) * torch.randn(
                self.w0.shape, generator=gen, dtype=self.w0.dtype)
            worst = tuple(map(max, worst, self.ascend(xs, w, steps)))
        return worst

    def ascend(self, xs2, w2, steps: int) -> tuple[float, float]:
        if steps <= 0:
            change, allowed, magnitude = self._measure(self.x0, xs2, self.w0, w2)
            return _quotient(_item(change), _item(allowed)), magnitude
        free = [x.clone().requires_grad_() for x in self.x0] + [x.clone().requires_grad_() for x in xs2]
        n = len(self.x0)
        ws = [] if self.w0 is None else [self.w0.clone().requires_grad_(), w2.clone().requires_grad_()]
        opt = torch.optim.Adam(free + ws, lr=1e-2)
        worst = (0.0, 0.0)
        for _ in range(steps):
            w, w_2 = (None, None) if not ws else ws
            change, allowed, magnitude = self._measure(free[:n], free[n:], w, w_2)
            a, b = _item(change), _item(allowed)
            r = change / allowed if a > 0 and b > 0 else _quotient(a, b)
            worst = tuple(map(max, worst, (_item(r), magnitude)))
            if not isinstance(r, torch.Tensor) or not r.requires_grad:
                break
            opt.zero_grad()
            (-r).backward()
            opt.step()
        return worst


TOL = 1 + 1e-9


def check_bounds(m, ops) -> list[str]:
    """The ops of ``ops`` (of corpus model ``m``, `test_lipschitz.Made`) whose bound fails between their executed
    inputs and perturbed ones (inputs and weight), at random points or at the worst points a gradient ascent on the
    ratio finds, or whose magnitude bounds fail at either; [] where every bound holds."""
    failures = []
    for op in ops:
        change, magnitude = OpCheck(m.model, op, m.values, m.certificate, m.seq).worst(trials=6, steps=25)
        if change > TOL or magnitude > TOL:
            failures.append(f"{op.kind} {op.output.name}: change ratio {change:.6g}, magnitude ratio {magnitude:.6g}")
    return failures

"""Numerical checks of Lipschitz certificates (`tensor_engine.lipschitz`): a primitive's `OpBound` and a composed
certificate must hold at random points and at the worst points a gradient ascent on the ratio finds.

A bound holds on the balls of its magnitude bounds, so every check evaluates the bound at the radii the two points
actually reach (each input's and the weight's larger norm), which needs no projection onto a ball."""
from __future__ import annotations

from dataclasses import replace

import math

import torch

from tensor_engine import lipschitz as L
from tensor_engine.primitives import of

KEY_AXIS = 2           # pairwise tensors are (batch, query, key, *features)
SLOT_NORMS = tuple(norm for norm in L.NORMS if norm != "keys_l1")


def _flatten_features(x: torch.Tensor, n_features: int) -> torch.Tensor:
    return x.flatten(x.dim() - n_features) if n_features else x.unsqueeze(-1)


def _reduce_norm(x: torch.Tensor, norm: str, absolute: torch.Tensor | None = None) -> torch.Tensor:
    if norm == "rms":
        return x.pow(2).mean(-1).sqrt().max()
    if norm == "keys_l1":
        return x.abs().sum(KEY_AXIS).max()
    if norm in ("max", "l1"):
        absolute = x.abs() if absolute is None else absolute
        return absolute.max() if norm == "max" else absolute.sum(-1).max()
    raise KeyError(norm)


def norm_of(x: torch.Tensor, norm: str, n_features: int) -> torch.Tensor:
    """`lipschitz.measure`, differentiable (a masked entry, -inf, is absent)."""
    x = x.masked_fill(torch.isneginf(x), 0.0)
    return _reduce_norm(x if norm == "keys_l1" else _flatten_features(x, n_features), norm)


def _norms_of(x: torch.Tensor, norms: tuple[str, ...], n_features: int) -> list[torch.Tensor]:
    if len(norms) == 1:
        return [norm_of(x, norms[0], n_features)]
    x = x.masked_fill(torch.isneginf(x), 0.0)
    flat = _flatten_features(x, n_features)
    absolute = flat.abs() if "max" in norms or "l1" in norms else None
    return [_reduce_norm(x, norm) if norm == "keys_l1" else _reduce_norm(flat, norm, absolute) for norm in norms]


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
            norms = L.NORMS if s.keys is not None else SLOT_NORMS
            left, right = (_norms_of(L.features_last(x, t).double(), norms, len(t.dims)) for x in (a, b))
            radii = {n: L.const(max(u.item(), v.item())) for n, u, v in zip(norms, left, right)}
            operands.append(L.Measured(s.norm, radii.pop(s.norm), s.numel, s.keys, also=radii))
        values = {}
        if w is not None:
            values["w"] = max(of(self.op).weight_norm(self.op, w.detach(), self.ctx),
                              of(self.op).weight_norm(self.op, w2.detach(), self.ctx))
        bound = L.op_bound(self.op, operands, None if w is None else L.symbol("w"), self.ctx)
        constants = (*bound.inputs, bound.size, *bound.also.values(), *(() if bound.weight is None else (bound.weight,)))
        for name in {s for c in constants for s in c.symbols() if s.startswith(L.FLOOR)}:
            # the premise at both points: the smaller normalised-group RMS either meets
            rms = min(of(self.op).normalised_rms(self.op, [x.detach() for x in p], q, self.ctx).min().item()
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
        bounds = {b.norm: b.size, **b.also}
        if "keys_l1" in bounds and b.keys is None:
            raise ValueError(f"{out.name}: a bound in keys_l1 on a tensor that is not pairwise")
        norms = tuple(bounds)
        left, right = (_norms_of(L.features_last(v.detach(), out), norms, len(out.dims)) for v in (y, y2))
        ratios = (_quotient(max(u.item(), v.item()), bound.evaluate(values)) for bound, u, v in
                  zip(bounds.values(), left, right) if bound.bounded)
        magnitude = max(ratios, default=0.0)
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

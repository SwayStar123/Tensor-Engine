"""Partial evaluation of the same labelled program, with an unknown at each varying entry."""
import math
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace

import torch

from .. import core
from . import contractions, term
from .run import _Interpreter, _Value, _aligned, _axis, _flat, _spread

_HOLE = float("nan")
# An undefined quotient must not be annihilated by a later zero.
_INVALID = float("inf")


@lru_cache(maxsize=None)
def _table(op, device):
    codes = "_v01"
    return torch.tensor([codes.index(c) for c in core.ask("scalar.cells " + op)], device=device)


def _cell(op, value, enabled=True, special=False, single=False):
    """Apply the core's truth table in parallel. Operand holes propagate as NaNs under ordinary arithmetic."""
    bits = (~value.isnan()).long() + 2 * enabled + 4 * special + 8 * single
    take = _table(op, value.device)[bits]
    return torch.where(take == 1, value, torch.where(take == 0, _HOLE, (take - 2).to(value)))


class _Partial(_Interpreter):
    def _eval(self, t):
        if isinstance(t, term.Param):
            # A stopped change to the differential does not change the forward table.
            return _spread(self.w, t.labels)
        if isinstance(t, term.Draw):
            shape, axes = self._box(t.labels)
            return _Value(torch.full(shape, _HOLE, dtype=self.ctx.dtype, device=self.device), axes)
        if isinstance(t, term.Sel):
            x = self.value(t.arg)
            excluded = x.tensor.isneginf() if t.finite else False
            return _Value(_cell("selection", x.tensor, special=excluded), x.axes)
        if isinstance(t, term.Buf) and not hasattr(self.ctx, "buffer"):
            shape, axes = self._box(t.labels)
            return _Value(torch.full(shape, _HOLE, dtype=self.ctx.dtype, device=self.device), axes)
        if isinstance(t, term.Fac) and not hasattr(self.ctx, "factor"):
            return _Value(torch.tensor(_HOLE, dtype=self.ctx.dtype, device=self.device), [])
        return super()._eval(t)

    def _ein(self, t):
        # A diagonal gathers its own row, without multiplying invalid cells in other rows by zero.
        if row := contractions.grouped_row(t):
            pos, logits, _ = row
            target = t.args[1].pred[2]
            x = self.value(t.args[0])
            values = x.tensor.diagonal(dim1=_axis(x, pos), dim2=_axis(x, target))
            axes = [(l, n) for l, n in x.axes if l not in (pos, target)] + [(pos, 1)]
            out = self.value(logits.args[1]).axes
            return _Value(_aligned(_Value(values, axes), out), out)
        return super()._ein(t)

    def _contract(self, spec, args):
        value = super()._contract(spec, args)
        if all(not x.isnan().any() and not x.isinf().any() for x in args):
            return value
        support = super()._contract(spec, [(x != 0).double() for x in args])
        reached = torch.zeros_like(value, dtype=torch.bool)
        for i, x in enumerate(args):
            if x.isinf().any():
                bad = [torch.ones_like(y, dtype=torch.double) for y in args]
                bad[i] = x.isinf().double()
                reached |= super()._contract(spec, bad) > 0
        return _cell("product", value, ~reached, support == 0).masked_fill(reached, _INVALID)

    def _red(self, t):
        out = super()._red(t)
        x = self.value(t.arg)
        axes = tuple(i for i, l in enumerate(_flat(x)) if l in t.over)
        if t.groups != 1 or not axes:
            return out
        result = out.tensor
        if t.how == "prod":
            result = _cell("product", result, ~x.tensor.isinf().any(axes), (x.tensor == 0).any(axes))
        if t.first is not None:
            result = result.masked_fill(x.tensor.isnan().any(axes), _HOLE)
        return _Value(result.masked_fill(x.tensor.isposinf().any(axes), _INVALID), out.axes)

    def _weights(self, row, out):
        logits, axis, sink = row
        x = self.value(logits)
        along = _axis(x, axis)
        selected = ~x.tensor.isneginf()
        count = selected.sum(along, keepdim=True) + int(sink is not None)
        valid = self._guard()
        target = next((l for l in logits.labels if l.extent == axis), None)
        if target is not None and valid.ndim and isinstance(logits, term.Co) and logits.fn == "where":
            # Row evidence is measured in input storage order with the target in place of its source.
            axes = [(target if l == axis else l, n) for l, n in self.value(logits.args[1]).axes]
            valid = _aligned(_Value(valid, axes), x.axes)
        elif valid.ndim + 1 == selected.ndim:
            valid = valid.unsqueeze(along)
        valid = valid & ~x.tensor.isposinf().any(along, keepdim=True)
        return _cell("weights", out.tensor, valid, ~selected, count == 1).masked_fill(~valid, _INVALID)

    def _co(self, t):
        out = super()._co(t)
        args = [self.value(a) for a in t.args]
        xs = [_aligned(a, out.axes) for a in args]
        a = xs[0]
        if t.fn == "where":
            cond, yes, no = xs
            result = torch.where(cond.isnan() & (yes != no), _HOLE, out.tensor)
            return _Value(result.masked_fill(cond.isposinf(), _INVALID), out.axes)
        if t.fn == "div" and (row := contractions.normalized(t)):
            return _Value(self._weights(row, out), out.axes)
        result = out.tensor
        if t.fn == "mul":
            b = xs[1]
            result = _cell("product", result, ~a.isinf() & ~b.isinf(), (a == 0) | (b == 0))
        elif t.fn == "sub":
            x, y = t.args
            same = x is y
            if isinstance(y, term.Red) and y.arg is x and y.how in ("mean", "sum"):
                same = math.prod(args[0].tensor.shape[_axis(args[0], l)] for l in y.over) == y.groups
            result = _cell("difference", result, ~a.isinf(), same)
        elif t.fn == "div":
            denominator = xs[1]
            valid = denominator.isfinite() & (denominator != 0)
            if isinstance(t.args[1], term.Co):
                valid = self._guard()
                if valid.ndim + 1 == a.ndim:
                    valid = valid.unsqueeze(-1)
            result = _cell("quotient", result, valid, a == 0).masked_fill(~valid, _INVALID)
        elif t.fn == "rsqrt":
            source = t.args[0]
            square = source.args[0] if isinstance(source, term.Co) and source.fn == "add" else source
            valid = self._guard() if isinstance(square, term.Red) else a > 0
            if valid.ndim > a.ndim:
                source = self.value(square.arg)
                valid = valid.all(tuple(_axis(source, l) for l in square.over if l not in square.labels))
            result = _cell("guarded", result.masked_fill(result.isinf(), _HOLE), valid).masked_fill(~valid, _INVALID)
        for x in xs:
            result = result.masked_fill(x.isposinf(), _INVALID)
        return _Value(result, out.axes)


def constants(op, definition, step):
    """One execution, using the step's shape, recorded literals and dtype but no draw or parameter values."""
    if not core.available():
        return None
    ctx = step.ctx
    if not hasattr(ctx, "dtype"):
        ctx = SimpleNamespace(dtype=torch.float64, **(vars(ctx) if ctx else {}))
    xs = [x.to(ctx.dtype) for x in step.constants]
    w = None
    if step.w_shape is not None:
        w = torch.full(step.w_shape, _HOLE, dtype=ctx.dtype)
        if view := op.attrs.get("parameter_map"):
            shape = tuple(ctx.size(l.dim) for t in term.walk(definition.out) if isinstance(t, term.Param)
                          for l in t.labels if l.dim is not None)
            if tuple(w.shape) != shape:
                w = torch.full(view.apply(w).shape, _HOLE, dtype=ctx.dtype)
    interp = _Partial(op, xs, w, ctx)
    nodes = term.walk(definition.out)
    for t in nodes:
        if isinstance(t, term.Input):
            x = xs[t.index]
            if step.run is None and x.ndim < len(t.labels) and term.UNPLACED not in t.labels:
                if any(l.sort == term.KEY for l in t.labels):
                    x = x.reshape(*x.shape, *((1,) * (len(t.labels) - x.ndim)))
                elif t.labels[1].sort == term.POSITION:
                    x = x.unsqueeze(1)
            xs[t.index] = x
            interp.env[id(t)] = interp._remember(_spread(x, t.labels))
    evidence = replace(step, ctx=ctx, constants=xs, shapes=[tuple(x.shape) for x in xs])
    from ..primitives import of

    @lru_cache(maxsize=1)
    def guard():
        return torch.as_tensor(of(op).divisor_nonzero(op, [False] * len(xs), evidence))

    interp._guard = guard
    if not guard().any():
        return torch.full(step.out_shape, _HOLE, dtype=torch.float64)
    for t in nodes:
        if isinstance(t, term.Param):
            if w is None:
                shape, axes = interp._box(t.labels)
                interp.env[id(t)] = _Value(torch.full(shape, _HOLE, dtype=ctx.dtype), axes)
            else:
                interp.value(t)
    if not any(isinstance(t, term.Rec) for t in nodes):
        for t in nodes:
            interp.value(t)
    out = interp.value(definition.out).tensor.double().reshape(step.out_shape)
    return out.masked_fill(out.isposinf(), _HOLE)

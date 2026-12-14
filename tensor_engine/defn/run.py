"""A definition's term interpreted (`term`): what its kernel (``executes_as``) must compute. A value's tensor holds
its labels' axes in order; a position label may hold several (a convolution's spatial axes), as many as its input
has left after its other labels."""
from __future__ import annotations

import string

from .term import POSITION, Buf, Co, Const, Defn, Ein, Fac, Input, Param, Rec, Red, Sel, Term, Window


class _Value:
    """A tensor and, per label of its term, how many of its axes that label holds."""

    def __init__(self, tensor, axes: list):
        self.tensor, self.axes = tensor, axes

    def letters(self, names: dict) -> str:
        return "".join(names[lab][:n] for lab, n in self.axes)


def interpret(defn: Defn, op, xs: list, w, ctx):
    """The term's value, every instruction executed as its definition says (`term`)."""
    return _Interpreter(op, xs, w, ctx).value(defn.out).tensor


class _Interpreter:
    def __init__(self, op, xs, w, ctx, env=None):
        self.op, self.xs, self.w, self.ctx = op, xs, w, ctx
        self.env: dict[int, _Value] = dict(env or {})

    def value(self, t: Term) -> _Value:
        if id(t) not in self.env:
            self.env[id(t)] = self._eval(t)
        return self.env[id(t)]

    def _eval(self, t: Term) -> _Value:
        import torch
        if isinstance(t, Input):
            return _spread(self.xs[t.index], t.labels)
        if isinstance(t, Param):
            return _spread(self.w, t.labels)
        if isinstance(t, Fac):
            return _Value(torch.tensor(self.ctx.factor(self.op), dtype=self.ctx.dtype), [])
        if isinstance(t, Const):
            return _Value(torch.as_tensor(t.value(self.ctx), dtype=self.ctx.dtype), [])
        if isinstance(t, Buf):
            return _spread(t.value(self.ctx), t.labels)
        if isinstance(t, Ein):
            return self._ein(t)
        if isinstance(t, Co):
            return self._co(t)
        if isinstance(t, Red):
            return self._red(t)
        if isinstance(t, Sel):
            x = self.value(t.arg)
            axis = _axis(x, t.along)
            index = x.tensor.detach().topk(t.executed_k(self.ctx), dim=axis).indices
            return _Value(torch.zeros_like(x.tensor).scatter(axis, index, 1.0), x.axes)
        if isinstance(t, Window):
            return self._window(t)
        if isinstance(t, Rec):
            return self._rec(t)
        raise NotImplementedError(f"{self.op.kind} {self.op.output.name}: {type(t).__name__} is not interpreted")

    def _ein(self, t: Ein) -> _Value:
        import torch
        args = [self.value(a) for a in t.args]
        arity = {lab: n for a in args for lab, n in a.axes}
        letters = iter(string.ascii_letters)
        names = {lab: "".join(next(letters) for _ in range(n)) for lab, n in arity.items()}
        out = [(lab, arity[lab]) for lab in t.labels]
        spec = ",".join(a.letters(names) for a in args) + "->" + _Value(None, out).letters(names)
        return _Value(torch.einsum(spec, *(a.tensor for a in args)), out)

    def _co(self, t: Co) -> _Value:
        import torch
        from .. import torch_ops
        args = [self.value(a) for a in t.args]
        arity = {lab: n for a in args for lab, n in a.axes}
        out = [(lab, arity[lab]) for lab in t.labels]
        xs = [_aligned(a, out) for a in args]
        fn = {"mul": torch.mul, "add": torch.add, "sub": torch.sub, "div": torch.div, "rsqrt": torch.rsqrt,
              "sq": torch.square, "sqrt": torch.sqrt}.get(t.fn)
        if t.fn == "clamp":
            return _Value(xs[0].clamp_min(t.attr), out)
        return _Value(fn(*xs) if fn is not None else torch_ops.act(xs[0], t.fn), out)

    def _red(self, t: Red) -> _Value:
        x = self.value(t.arg)
        if t.groups != 1:       # one statistic per contiguous group of the first reduced feature's entries
            return self._grouped(t, x)
        axes = tuple(i for i, lab in enumerate(_flat(x)) if lab in t.over)
        reduce = x.tensor.sum if t.how == "sum" else x.tensor.mean
        return _Value(reduce(axes), [(lab, n) for lab, n in x.axes if lab in t.labels])

    def _grouped(self, t: Red, x: _Value) -> _Value:
        flat = _flat(x)
        split = flat.index(next(lab for lab in t.over if lab.dim is not None))
        grouped = x.tensor.unflatten(split, (t.groups, -1))
        axes = tuple(i + (i >= split) for i, lab in enumerate(flat) if lab in t.over)
        reduce = grouped.sum if t.how == "sum" else grouped.mean
        kept = reduce(axes, keepdim=True).expand_as(grouped).flatten(split, split + 1)
        for i in sorted((i for i, lab in enumerate(flat) if lab in t.over and i != split), reverse=True):
            kept = kept.select(i, 0)
        return _Value(kept, [(lab, n) for lab, n in x.axes if lab in t.labels])

    def _window(self, t: Window) -> _Value:
        x = self.value(t.arg)
        spatial = t.spatial(self.ctx)
        kernel = spatial["kernel_size"]
        stride, dilation = ((v,) * len(kernel) if isinstance(v, int) else tuple(v)
                            for v in (spatial.get("stride", 1), spatial.get("dilation", 1)))
        import torch.nn.functional as F
        from ..torch_ops import _pre_padded
        tensor, padding = _pre_padded(x.tensor, spatial.get("padding", 0), spatial.get("padding_mode", "zeros"),
                                      spatial.get("pre_padding"))
        first = next(i for i, lab in enumerate(_flat(x)) if lab.sort == POSITION)
        if padding not in ("valid", 0):
            pads = (padding,) * len(kernel) if isinstance(padding, int) else tuple(padding)
            tensor = F.pad(tensor, [p for pad in reversed(pads) for p in (pad, pad)])
        for axis, (k, s, d) in enumerate(zip(kernel, stride, dilation)):
            tensor = tensor.unfold(first + axis, d * (k - 1) + 1, s)[..., ::d]
        tensor = tensor.flatten(-len(kernel)) if len(kernel) > 1 else tensor
        return _Value(tensor, [*x.axes, (t.taps, 1)])

    def _rec(self, t: Rec) -> _Value:
        import torch
        args = [self.value(a) for a in t.args]
        axes = {id(a): _axis(v, next(lab for lab in a.labels if lab.sort == POSITION)) for a, v in zip(t.args, args)}
        steps = args[0].tensor.shape[axes[id(t.args[0])]]
        state = torch.zeros([self._extent(lab, args) for lab in t.state.labels], dtype=args[0].tensor.dtype)
        outs = []
        for i in range(steps):
            env = {id(slot): _Value(v.tensor.select(axes[id(a)], i), [(lab, n) for lab, n in v.axes
                                                                      if lab.sort != POSITION])
                   for slot, a, v in zip(t.at, t.args, args)}
            env[id(t.state)] = _Value(state, [(lab, 1) for lab in t.state.labels])
            body = _Interpreter(self.op, self.xs, self.w, self.ctx, env)
            state = _aligned(body.value(t.next), [(lab, 1) for lab in t.state.labels])
            outs.append(body.value(t.out))
        position = t.labels.index(next(lab for lab in t.labels if lab.sort == POSITION))
        kept = [(lab, n) for lab, n in outs[0].axes]
        tensor = torch.stack([_aligned(o, kept) for o in outs], position)
        return _Value(tensor, kept[:position] + [(t.labels[position], 1)] + kept[position:])

    @staticmethod
    def _extent(lab, args) -> int:
        return next(v.tensor.shape[_axis(v, lab)] for v in args if lab in dict(v.axes))


def _spread(tensor, labels) -> _Value:
    """``tensor`` read with ``labels``: one axis each but a run of positions (a position label with no dim), which
    holds what the others leave."""
    run = [lab.sort == POSITION and lab.dim is None and lab.width is None for lab in labels]
    rest = tensor.dim() - sum(lab.width or 1 for lab, r in zip(labels, run) if not r)
    if rest < 0 or sum(run) > 1 or rest and not any(run):
        raise ValueError(f"a tensor of {tensor.dim()} axes does not fit its labels {[lab.name for lab in labels]}")
    return _Value(tensor, [(lab, rest if r else lab.width or 1) for lab, r in zip(labels, run)])


def _flat(x: _Value) -> list:
    return [lab for lab, n in x.axes for _ in range(n)]


def _axis(x: _Value, lab) -> int:
    return _flat(x).index(lab)


def _aligned(x: _Value, out: list):
    """``x``'s tensor permuted to the axes of ``out`` (its labels a subset), size 1 on those it lacks."""
    have = _flat(x)
    order = [have.index(lab) + k for lab, n in out if lab in have for k in range(n)]
    tensor = x.tensor.permute(order) if order else x.tensor
    sizes = iter(tensor.shape)
    return tensor.reshape([next(sizes) if lab in have else 1 for lab, n in out for _ in range(n)])

"""A definition's term interpreted (`term`): what its kernel (``executes_as``) must compute. A value's tensor holds
its labels' axes in order; only an explicitly unplaced run can stand for several axes."""
from __future__ import annotations

import math
import operator
import string
from dataclasses import replace
from functools import reduce

from ..graph import Dim, count_value
from .diff import Differential, Transpose
from .term import (POSITION, Aff, Bc, Buf, Cat, Co, Const, Defn, Draw, Drop, Ein, Fac, Fold, Gat, Input, Label,
                   Mod, Move, Param, Pred, Radix, Rec, Red, Sel, Slot, Stop, Term, walk)


class _Value:
    """A tensor and, per label of its term, how many of its axes that label holds."""

    def __init__(self, tensor, axes: list):
        self.tensor, self.axes = tensor, axes

    def letters(self, names: dict) -> str:
        return "".join(names[lab][:n] for lab, n in self.axes)


def interpret(defn: Defn, op, xs: list, w, ctx, *, seed=None):
    """A derivative reads its free Slot from seed, not from a broadcast buffer."""
    interp = _Interpreter(op, xs, w, ctx, seed=seed)
    nodes = walk(defn.out)
    # Shape witnesses may be the only reference to an inactive sibling of a broadcast.
    witnesses = tuple(t.like for t in nodes if isinstance(t, Differential))
    for t in walk(Ein((), (defn.out, *witnesses))) if witnesses else nodes:
        if isinstance(t, (Input, Param)):
            interp.value(t)
    # A sibling index expression can depend on the directional input's shape.
    if seed is not None:
        for t in walk(defn.out, bodies=False):
            if isinstance(t, Slot):
                interp.value(t)
    if not any(isinstance(t, Rec) for t in nodes):
        for t in nodes:
            interp.value(t)
    return interp.value(defn.out).tensor


class _Interpreter:
    def __init__(self, op, xs, w, ctx, env=None, seed=None):
        self.seed = seed
        self.op, self.xs, self.w, self.ctx = op, xs, w, ctx
        self.env: dict[int, _Value] = dict(env or {})
        self.device = xs[0].device if xs else w.device if w is not None else None
        self.shapes = {}
        for v in self.env.values():
            self._remember(v)

    def value(self, t: Term) -> _Value:
        if id(t) not in self.env:
            self.env[id(t)] = self._remember(self._eval(t))
        return self.env[id(t)]

    def _eval(self, t: Term) -> _Value:
        import torch
        if isinstance(t, Input):
            return _spread(self.xs[t.index], t.labels)
        if isinstance(t, Slot) and self.seed is not None:
            return _spread(self.seed, t.labels)
        if isinstance(t, Param):
            w = _spread(self.w, t.labels)
            if t.differential is None:
                return w
            scale = _aligned(self.value(t.differential), w.axes)
            return _Value(self.w.detach() + scale * (self.w - self.w.detach()), w.axes)
        if isinstance(t, Fac):
            return _Value(torch.tensor(self.ctx.factor(self.op), dtype=self.ctx.dtype, device=self.device), [])
        if isinstance(t, Const):
            data = t.resolve(self.ctx)
            v = torch.as_tensor(data, dtype=self.ctx.dtype, device=self.device)
            if v.ndim and not all(l in self.shapes for l in t.labels):
                return _spread(v, t.labels)
            shape, axes = self._box(t.labels)
            return _Value(v.expand(shape), axes)
        if isinstance(t, Buf):
            data = t.value(self.ctx)
            if all(l in self.shapes for l in t.labels):
                shape, axes = self._box(t.labels)
                return _Value(data.expand(shape), axes)
            return _spread(data, t.labels)
        if isinstance(t, Ein):
            return self._ein(t)
        if isinstance(t, Co):
            return self._co(t)
        if isinstance(t, Red):
            return self._red(t)
        if isinstance(t, Sel):
            x = self.value(t.arg)
            axis = _axis(x, t.along)
            scores = x.tensor.detach()
            k = t.resolve(self.ctx)
            if t.finite:
                scores = scores.masked_fill(~scores.isfinite(), -torch.inf)
                k = min(scores.shape[axis], k)
            index = scores.topk(k, dim=axis).indices
            mask = torch.zeros_like(scores).scatter(axis, index, 1.)
            return _Value(mask * scores.isfinite() if t.finite else mask, x.axes)
        if isinstance(t, Move):
            return self._move(t)
        if isinstance(t, Pred):
            return self._pred(t)
        if isinstance(t, Stop):
            x = self.value(t.arg)
            return _Value(x.tensor.detach(), x.axes)
        if isinstance(t, Draw):
            shape, axes = self._box(t.labels)
            return _Value(t.law(self.ctx, torch.empty(shape, dtype=self.ctx.dtype, device=self.device)), axes)
        if isinstance(t, Fold):
            return self.value(t.step)
        if isinstance(t, Transpose):
            return self._transpose(t)
        if isinstance(t, Rec):
            return self._rec(t)
        raise NotImplementedError(f"{self.op.kind} {self.op.output.name}: {type(t).__name__} is not interpreted")

    @staticmethod
    def _contract(spec, args):
        import torch
        return torch.einsum(spec, *args)

    def _ein(self, t: Ein) -> _Value:
        import torch
        args = [self.value(a) for a in t.args]
        labels = t.labels
        if t.partition:
            source, target, high = t.partition
            count = self._count(high.extent)

            def split(ls):
                # The compact matrix and the target split the target; the other operand splits the source.
                low = target if target in ls else source
                i = ls.index(low)
                return (*ls[:i], high, *ls[i:])

            def unpack(x):
                before = _flat(x)
                axis = split(before).index(high)
                axes = split([l for l, _ in x.axes])
                widths = dict(x.axes)
                return _Value(x.tensor.unflatten(axis, (count, -1)), [(l, widths.get(l, 1)) for l in axes])

            args = [unpack(x) for x in args]
            labels = split(labels)
        arity = {lab: n for a in args for lab, n in a.axes}
        letters = iter(string.ascii_letters)
        names = {lab: "".join(next(letters) for _ in range(n)) for lab, n in arity.items()}
        out = [(lab, arity[lab]) for lab in labels]
        spec = ",".join(a.letters(names) for a in args) + "->" + _Value(None, out).letters(names)
        value = self._contract(spec, [a.tensor for a in args])
        if t.partition:
            axis = _flat(_Value(value, out)).index(high)
            value = value.flatten(axis, axis + 1)
            out = [(l, n) for l, n in out if l != high]
        if isinstance(t, Differential):
            shape = self.value(t.like).tensor.shape
            # A common label may have been broadcast from a singleton on either side.
            value = value.expand(torch.broadcast_shapes(value.shape, shape)).sum_to_size(shape)
        return _Value(value, out)

    def _co(self, t: Co) -> _Value:
        import torch
        from .. import torch_ops
        args = [self.value(a) for a in t.args]
        arity = {lab: n for a in args for lab, n in a.axes}
        out = [(lab, arity[lab]) for lab in t.labels]
        xs = [_aligned(a, out) for a in args]
        fn = {"mul": torch.mul, "add": torch.add, "sub": torch.sub, "div": torch.div, "rsqrt": torch.rsqrt,
              "sq": torch.square, "sqrt": torch.sqrt, "exp": torch.exp, "log": torch.log,
              "max": torch.maximum, "min": torch.minimum, "neg": torch.neg, "abs": torch.abs,
              "reciprocal": torch.reciprocal, "sin": torch.sin, "cos": torch.cos, "pow": torch.pow,
              "zeros_like": torch.zeros_like, "ones_like": torch.ones_like, "isfinite": torch.isfinite}.get(t.fn)
        if t.fn == "sqrt0":
            # The root in a Euclidean length chooses a finite zero pullback at zero.
            zero = xs[0] == 0
            return _Value(torch.where(zero, 0., torch.where(zero, 1., xs[0]).sqrt()), out)
        if t.fn == "winner":
            axes = tuple(i for i, lab in enumerate(_flat(args[0])) if lab in t.attr)
            return _Value(_winner(*xs, axes).to(xs[0]), out)
        if t.fn == "slope":
            return _Value(_slope(xs[0], *t.attr), out)
        if t.fn == "equal":
            return _Value((xs[0] == xs[1]).to(self.ctx.dtype), out)
        if t.fn == "share":
            win = xs[0] > xs[1] if t.attr == "max" else xs[0] < xs[1]
            return _Value(win.to(xs[0]) + 0.5 * (xs[0] == xs[1]).to(xs[0]), out)
        if t.fn == "where":
            return _Value(torch.where(xs[0].bool(), xs[1], xs[2]), out)
        if t.fn == "clamp":
            return _Value(xs[0].clamp_min(t.attr), out)
        return _Value(fn(*xs) if fn is not None else torch_ops.act(xs[0], t.fn), out)

    def _red(self, t: Red) -> _Value:
        x = self.value(t.arg)
        if t.groups != 1:       # one statistic per contiguous group of the first reduced feature's entries
            return self._grouped(t, x)
        axes = tuple(i for i, lab in enumerate(_flat(x)) if lab in t.over)
        if t.how == "max" and t.first is not None:
            import torch
            mask = _winner(x.tensor, _aligned(self.value(t.first), x.axes), axes)
            values = torch.where(mask, x.tensor, 0.).sum(axes)
            result = torch.where(mask.any(axes), values, -torch.inf)
        else:
            result = _reduce(x.tensor, t.how, axes)
        return _Value(result, [(lab, n) for lab, n in x.axes if lab in t.labels])

    def _grouped(self, t: Red, x: _Value) -> _Value:
        flat = _flat(x)
        split = flat.index(next(lab for lab in t.over if lab.dim is not None))
        grouped = x.tensor.unflatten(split, (t.groups, -1))
        axes = tuple(i + (i >= split) for i, lab in enumerate(flat) if lab in t.over)
        kept = _reduce(grouped, t.how, axes, keepdim=True).expand_as(grouped).flatten(split, split + 1)
        for i in sorted((i for i, lab in enumerate(flat) if lab in t.over and i != split), reverse=True):
            kept = kept.select(i, 0)
        return _Value(kept, [(lab, n) for lab, n in x.axes if lab in t.labels])

    def _remember(self, value):
        start = 0
        for lab, n in value.axes:
            shape = tuple(value.tensor.shape[start:start + n])
            self.shapes[lab] = shape
            start += n
        return value

    def _count(self, expr):
        def leaf(e):
            if isinstance(e, Label):
                return math.prod(self._shape(e))
            if isinstance(e, Dim):
                return self.ctx.size(e)
            if isinstance(e, tuple):
                return self.ctx.runtime_size(*e[1:])
            return self.ctx.position_count(e)

        def resolve(e):
            if not isinstance(e, tuple) or e[0] == "input":
                return e
            if e[0] == "broadcast":
                import torch
                return torch.broadcast_shapes(*[(self._count(a),) for a in e[1:]])[0]
            if e[0] == "round":
                return round(self._count(e[1]) * e[2])
            return (e[0], *map(resolve, e[1:]))
        return count_value(resolve(expr), leaf)

    def _shape(self, lab):
        if lab in self.shapes:
            return self.shapes[lab]
        if lab.extent != "infer":
            return self._shape(lab.extent) if isinstance(lab.extent, Label) else (self._count(lab.extent),)
        if lab.dim is not None:
            return (self.ctx.size(lab.dim),)
        raise ValueError(f"unknown extent of {lab.name}")

    def _box(self, labels):
        shapes = [self._shape(lab) for lab in labels]
        return tuple(i for shape in shapes for i in shape), [(lab, len(shape)) for lab, shape in zip(labels, shapes)]

    def _pred(self, t):
        import torch
        shape, axes = self._box(t.labels)

        def ev(e):
            if isinstance(e, Label):
                n = math.prod(self._shape(e))
                return torch.arange(n, device=self.device).reshape([
                    j if l == e else 1 for l, _ in axes for j in self._shape(l)])
            if not isinstance(e, tuple) or e[0] == "input":
                return self._count(e)
            op, *args = e
            if op == "size":
                return self._count(args[0])
            if op == "table":
                return torch.as_tensor(args[0], device=self.device)[tuple(map(ev, args[1:]))]
            if op == "floor32":
                return (ev(args[0]).float() * args[1]).floor().long()
            if op == "coord":
                return ev(args[0])
            if op in ("add", "mul", "and"):
                return reduce({"add": operator.add, "mul": operator.mul, "and": operator.and_}[op], map(ev, args))
            if op in ("<=", "<", "=", "floordiv", "mod"):
                return {"<=": operator.le, "<": operator.lt, "=": operator.eq, "floordiv": operator.floordiv,
                        "mod": operator.mod}[op](*map(ev, args))
            return self._count(e)

        result = torch.as_tensor(ev(t.pred), device=self.device, dtype=self.ctx.dtype)
        return _Value(result.expand(shape), axes)

    def _move(self, t, args=None):
        import torch
        ix = t.ix
        args = args or [self.value(a) for a in t.args]
        x = args[0]
        self._remember(x)
        tensor, axes = x.tensor, list(x.axes)
        if isinstance(ix, Cat):
            parts = ix.axes or (ix.out,) * len(args)
            values = [_Value(v.tensor, [(ix.out if l == part else l, n) for l, n in v.axes])
                      for v, part in zip(args, parts, strict=True)]
            axes = values[0].axes
            tensors = [_aligned(v, axes) for v in values]
            i = _axis(values[0], ix.out)
            common = torch.broadcast_shapes(*(z.shape[:i] + (1,) + z.shape[i + 1:] for z in tensors))
            tensor = torch.cat([z.expand(*common[:i], z.shape[i], *common[i + 1:]) for z in tensors], i)
        elif isinstance(ix, Radix):
            kept = [(l, n) for l, n in axes if l not in ix.axes]
            order = kept + [(l, dict(axes)[l]) for l in ix.axes]
            packed = _aligned(x, order)
            sizes = ([-1 if e == "infer" else self._count(e) for e in ix.extents]
                     if ix.extents else [self._count(l) for l in ix.outs])
            tensor = packed.reshape((*packed.shape[:sum(n for _, n in kept)], *sizes))
            axes = kept + [(l, 1) for l in ix.outs]
        elif isinstance(ix, Bc):
            tensor = tensor.unsqueeze(-1).expand(*tensor.shape, self._count(ix.extent))
            axes.append((ix.axis, 1))
        else:
            i = _axis(x, ix.axis)
            j = t.args[0].labels.index(ix.axis)
            if isinstance(ix, Aff):
                frames = ix.frames()
                if len(frames) != axes[j][1]:
                    raise ValueError("one affine frame required per axis")
                for k, frame in enumerate(frames):
                    tensor = _affine(tensor, i + k, ix, *map(self._count, frame))
                axes[j] = (ix.window, len(frames))
                tensor = tensor.flatten(-len(frames))
                if ix.tap is not None:
                    axes.append((ix.tap, 1))
                elif tensor.shape[-1] == 1:
                    tensor = tensor.squeeze(-1)
                else:
                    raise ValueError("a non-singleton kernel needs a tap label")
            elif isinstance(ix, Drop):
                if tensor.shape[i] != 1:
                    raise ValueError("cannot drop a non-singleton axis")
                tensor = tensor.squeeze(i)
                axes.pop(j)
            elif isinstance(ix, Gat) and isinstance(ix.ids, int):
                tensor = tensor.select(i, ix.ids)
                axes.pop(j)
            else:
                n = tensor.shape[i]
                if isinstance(ix, Mod):
                    m = n if ix.extent is None else self._count(ix.extent)
                    ids = (torch.arange(m, device=tensor.device) - self._count(ix.shift)) % n
                else:
                    raw = range(n)[ix.ids] if isinstance(ix.ids, slice) else ix.ids
                    ids = torch.tensor(raw, dtype=torch.long, device=tensor.device)
                    ids = torch.where(ids < 0, ids + n, ids)
                tensor = tensor.index_select(i, ids)
                axes[j] = (ix.out, 1)
        out = [(l, dict(axes)[l]) for l in t.labels]
        return _Value(_aligned(_Value(tensor, axes), out), out)

    def _transpose(self, t):
        import torch
        s, g = t.source, self.value(t.grad)
        x = self.value(s.operands[t.index])
        if isinstance(s, Move):
            # Run the same gather on flat addresses; 0 marks a constant or another operand.
            addresses = []
            for i, a in enumerate(s.args):
                v = self.value(a)
                ids = torch.arange(1, v.tensor.numel() + 1, device=v.tensor.device).reshape(v.tensor.shape)
                addresses.append(_Value(ids if i == t.index else torch.zeros_like(ids), v.axes))
            ix = replace(s.ix, fill=0) if isinstance(s.ix, Aff) else s.ix
            ids = self._move(replace(s, ix=ix), addresses).tensor
            flat = g.tensor.new_zeros(x.tensor.numel() + 1)
            flat.scatter_add_(0, ids.reshape(-1), g.tensor.reshape(-1))
            return _Value(flat[1:].reshape_as(x.tensor), x.axes)
        flat = _flat(x)
        dy = _aligned(g, x.axes)
        if s.groups != 1:
            # One statistic repeated along the split axis: first sum the copies' gradients.
            i = flat.index(next(lab for lab in s.over if lab.dim is not None))
            grouped = dy.unflatten(i, (s.groups, -1))
            dy = grouped.sum(i + 1, keepdim=True).expand_as(grouped).flatten(i, i + 1)
        if s.how == "mean":
            dy = dy / (math.prod(n for l, n in zip(flat, x.tensor.shape) if l in s.over) // s.groups)
        return _Value(dy.expand_as(x.tensor), x.axes)

    def _rec(self, t: Rec) -> _Value:
        import torch
        args = [self.value(a) for a in t.args]
        axes = {id(a): _axis(v, next(lab for lab in a.labels if lab.sort == POSITION)) for a, v in zip(t.args, args)}
        steps = args[0].tensor.shape[axes[id(t.args[0])]]
        state = args[0].tensor.new_zeros([self._extent(lab, args) for lab in t.state.labels])
        outs = []
        for i in reversed(range(steps)) if t.reverse else range(steps):
            env = {id(slot): _Value(v.tensor.select(axes[id(a)], i), [(lab, n) for lab, n in v.axes
                                                                      if lab in slot.labels])
                   for slot, a, v in zip(t.at, t.args, args)}
            env[id(t.state)] = _Value(state, [(lab, 1) for lab in t.state.labels])
            body = type(self)(self.op, self.xs, self.w, self.ctx, env, self.seed)
            state = _aligned(body.value(t.next), [(lab, 1) for lab in t.state.labels])
            outs.append(body.value(t.out))
        if t.reverse:
            outs.reverse()
        position = t.labels.index(next(lab for lab in t.labels if lab.sort == POSITION))
        kept = [(lab, n) for lab, n in outs[0].axes]
        tensor = torch.stack([_aligned(o, kept) for o in outs], position)
        return _Value(tensor, kept[:position] + [(t.labels[position], 1)] + kept[position:])

    @staticmethod
    def _extent(lab, args) -> int:
        return next(v.tensor.shape[_axis(v, lab)] for v in args if lab in dict(v.axes))


def _spread(tensor, labels) -> _Value:
    """Bind each label to one axis. Only an unplaced run takes its rank from the value."""
    dynamic = [lab.extent == "unplaced" for lab in labels]
    extra = tensor.ndim - len(labels)
    if len(set(labels)) != len(labels) or (extra and (extra < -1 or sum(dynamic) != 1)):
        raise ValueError(f"cannot bind {tuple(tensor.shape)} to axes {[l.name for l in labels]}")
    return _Value(tensor, [(lab, 1 + extra if run else 1) for lab, run in zip(labels, dynamic)])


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


def _winner(x, eligible, axes):
    """First eligible maximum in row-major order. Padding loses even to a real minus infinity."""
    import torch
    valid = eligible.bool()
    values = torch.where(valid, x, -torch.inf)
    ties = valid & (values == values.amax(axes, keepdim=True))
    for axis in axes:
        live = ties.any(tuple(i for i in axes if i > axis), keepdim=True)
        ties = ties & (live.cumsum(axis) == 1)
    return ties


def _reduce(x, how, axes, keepdim=False):
    if not axes:
        return x
    if how == "max" and any(x.shape[i] == 0 for i in axes):
        # The maximum of no logits is -inf, the identity when a sink supplies the only slot.
        return x.sum(axes, keepdim=keepdim) - float("inf")
    if how == "prod":
        for i in reversed(axes):
            x = x.prod(i, keepdim=keepdim)
        return x
    return {"sum": x.sum, "mean": x.mean, "max": x.amax}[how](axes, keepdim=keepdim)


def _affine(x, axis, ix, lo, hi, stride, dilation, kernel):
    import torch
    n = x.shape[axis]
    m = (n + lo + hi - dilation * (kernel - 1) - 1) // stride + 1
    tap = torch.arange(kernel, device=x.device)
    offset = dilation * (kernel - 1 - tap if ix.reverse else tap)
    ids = stride * torch.arange(m, device=x.device)[:, None] + offset - lo
    if n == 0 and ix.mode == "zeros":
        return x.new_full((*x.shape[:axis], m, *x.shape[axis + 1:], kernel), ix.fill)
    if ix.mode == "circular":
        index = ids % n
    elif ix.mode == "reflect":
        index = n - 1 - ((ids % (2 * n - 2)) - n + 1).abs()
    elif ix.mode in ("zeros", "replicate"):
        index = ids.clamp(0, n - 1)
    else:
        raise ValueError(ix.mode)
    gathered = x.index_select(axis, index.flatten()).unflatten(axis, (m, kernel)).movedim(axis + 1, -1)
    if ix.mode != "zeros":
        return gathered
    valid = ((ids >= 0) & (ids < n)).reshape((1,) * axis + (m,) + (1,) * (x.ndim - axis - 1) + (kernel,))
    return torch.where(valid, gathered, ix.fill)


def _slope(x, fn, attr):
    import torch
    from ..activations import ACTIVATIONS, DECAY_LOG_FLOOR, DECAY_CONTRACTION
    if fn == "clamp":
        return (x > attr).to(x)
    if fn == "relu":
        return (x > 0).to(x)
    if fn == "relu6":
        return ((x > 0) & (x < 6)).to(x)
    if fn == "hardsigmoid":
        return (x.abs() < 3).to(x) * x.new_tensor(1 / 6, dtype=torch.float32).to(x)
    if fn == "hardswish":
        return torch.where(x.abs() < 3, 0.5 + x / 3, (x >= 3).to(x))
    if fn == "abs":
        return x.sign()
    if fn.partition("@")[0] == "leaky_relu":
        return torch.where(x > 0, torch.ones_like(x), ACTIVATIONS[fn].value)
    if fn == "silu":
        s = x.sigmoid()
        return s * (1 + x * (1 - s))
    if fn == "gelu":
        return 0.5 * (1 + torch.erf(x / math.sqrt(2))) + x * (-0.5 * x.square()).exp() / math.sqrt(2 * math.pi)
    if fn == "gelu_tanh":
        k = math.sqrt(2 / math.pi)
        t = (k * (x + 0.044715 * x**3)).tanh()
        return 0.5 * (1 + t + x * (1 - t.square()) * k * (1 + 3 * 0.044715 * x.square()))
    if fn in ("softplus", "sqrt_softplus"):
        s = torch.where(x > 20, torch.ones_like(x), x.sigmoid())
        return s if fn == "softplus" else s / (2 * torch.nn.functional.softplus(x).sqrt())
    if fn == "bounded_decay":
        s = x.sigmoid()
        y = (DECAY_LOG_FLOOR * s).exp()
        cap = DECAY_CONTRACTION.consumer_bound
        return y * DECAY_LOG_FLOOR * s * (1 - s) * ((y < cap).to(x) + 0.5 * (y == cap).to(x))
    raise NotImplementedError(f"no derivative of {fn}")

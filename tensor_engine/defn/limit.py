"""Lower labelled terms to series operations. Keep the executed kernel for fused array operations."""
import math

import torch

from .. import torch_ops
from ..errors import LimitRefusal
from ..graph import Dim
from ..tp.claim_bridge import sum_power
from ..tp.select import TIED, refuse_untracked, topk_mask
from ..tp.series import Scalar, Series, WINDOW
from ..tp.tape import Node
from . import contractions, fold, laws, movement, scan, selection, structure
from .mask import Inverted
from .term import (ENTRIES, FEATURE, KEY, Aff, Bc, Buf, Cat, Co, Const, Draw, Ein, Fac, Fold, Input, Move, Param,
                   Pred, Rec, Red, Sel, Stop, walk)


def masked(op, out):
    """Only these maps propagate or consume the extended-real score mask."""
    match out:
        case Stop() | Move(ix=Cat()) | Co(fn="where"):
            return True
        case Co(fn="add", args=(Input(), Param() | Move(ix=Aff()) | Ein(args=(Pred(), Param())) | Const() | Buf())):
            return True
        case Co(fn="mul", args=(Input() | Co(fn="mul" | "div", args=(Input(), _)), Fac())):
            return True
    if movement.physical(op, out):
        return False
    if isinstance(out, Input):
        return movement.view(op, out) or "sources" in op.attrs
    return movement.view(op, out) or movement.copies(out) is not None or contractions.row(out) is not None


def _sum_scale(op, model, reduction):
    red, _, mean = reduction
    over = tuple(l.dim for l in red.over)
    count = math.prod(model.layout.base[d.name] for d in over)
    f = model.factor(op)
    return over, count, Scalar(f.coef * (1. / count) if mean else f.coef, f.exp)


def fluctuation(out, op, model, layer, exponent, coef):
    """Transport a scalar init RMS only along a known linear path."""
    reduction = contractions.scaled_sum(out)
    positions = reduction and any(l.sort != FEATURE for l in reduction[0].over)
    match out:
        case Co(fn="mul", args=(Ein(args=(Const(), Input())), Fac())):
            positions = True
    if movement.physical(op, out) or positions:
        window = "sliding-window " if movement.window(out) else ""
        label = "spatial-transform" if "transform" in op.attrs else op.kind
        raise LimitRefusal(f"{op.output.name}: {label} fluctuation requires {window}position covariance statistics")
    from .step_moves import rotated_axis
    if isinstance(out, Input) and out.index == 0 or movement.view(op, out) or rotated_axis(out):
        return exponent, coef
    match out:
        case Fold(step=Input(index=0)) | Co(fn="add", args=(Input(), Param() | Move(ix=Aff()) | Ein(args=(Pred(), Param())))):
            return exponent, coef
        case Co(fn="mul", args=(Input(), Param())):
            w = model.param(op, layer).value
            if not w.is_zero:
                return exponent + w.lead, coef * w.terms[w.lead].coef.abs().mean().item()
        case Co(fn="mul", args=(Input(), Fac())):
            f = model.factor(op)
            return exponent + f.exp, coef * abs(f.coef)
        case Co(fn="mul", args=(Co(fn="mul" | "div", args=(Input(), _)), Fac())):
            raise LimitRefusal(f"scale {op.output.name}: a scalar fluctuation RMS does not specify its "
                               "joint law with the fixed table")
    if reduction:
        model.read_independent(op.output.name)
        over, count, s = _sum_scale(op, model, reduction)
        power = sum_power(sum(map(model.layout.grows, over)), zero_mean=True)
        return exponent + power + s.exp, coef * math.sqrt(count) * abs(s.coef)
    return None


def lower(out, op, model, xs, layer, name):
    if movement.physical(op, out):
        return _physical(out, op, model, xs[0], name)
    if isinstance(out, Fold) and (write := fold.write(out)) and write[1] is not None:
        # Apply the fused projection to the unnormalised write.
        h = _expression(out.step.args[0], op, model, xs, layer)
        zero, n = torch.zeros((), dtype=model.dtype), len(op.output.dims)
        return model.smooth(lambda a: torch_ops.normalized_residual(a, a, zero, n_over=n), op,
                            h, model.act_axes(op.output), name)
    if isinstance(out, Fold) and isinstance(out.step, Input):
        return xs[out.step.index]
    if isinstance(out, Fold):
        out = out.step
    if radial := laws.radial(out):
        return _radial(radial, op, model, xs, layer, name)
    if movement.view(op, out):
        return _view(op, model, xs, name)
    if (pairs := movement.copies(out)) is not None:
        return _copies(pairs, op, model, xs[0], name)
    tape = model.tape
    if structure.activation(out) or contractions.balancing(out):
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output), name)
    if row := contractions.row(out):
        return _softmax(row, op, model, xs[0], layer, name)
    if isinstance(out, Rec) and (transition := scan.rank_one(out)):
        return _memory(out, transition, op, model, xs, name)
    if (parts := selection.parts(out)) and selection.matches(None, parts):
        return _selected(parts, op, model, xs, name)
    if isinstance(out, (Red, Ein)) and contractions.mixture_axis(out):
        if isinstance(out, Red):
            return _pool(out, op, model, xs, layer, name)
        return _mixture(out, op, model, xs, layer, name)
    if reduction := contractions.scaled_sum(out):
        red, keep, _ = reduction
        if not all(l.sort == FEATURE for l in red.over):
            return tape.scale(model.linear_map(op, xs[0], model.fn(op), name), model.factor(op), name)
        over, _, s = _sum_scale(op, model, reduction)
        grows = tuple(d for d in over if model.layout.grows(d))
        node = tape.reduce(xs[0], red.axes, model.map_axes(op, xs[0], name), name, keep)
        unit = Series.of(torch.ones((), dtype=tape.dtype))
        model.record_fluctuation(name, lambda a, _: a.sum(red.axes, keepdim=keep), xs[0].value, unit, grows, s)
        return tape.scale(node, s, name)
    match out:
        case Stop(arg=Input(index=i)):
            return tape.detach(xs[i], name)
        case Const(value=0, like=Input(index=i)):
            return tape.scale(xs[i], Scalar(0.0), name)
        case Co(fn="mul", args=(Ein(args=(Const(), Input())), Fac())):
            return tape.scale(model.linear_map(op, xs[0], model.fn(op), name), model.factor(op), name)
        case Co(fn="mul", args=(x, Fac())) if structure.matrix(x):
            from ..primitives.linear import _product
            f = model.factor(op)
            return tape.scale(_product(op, model, xs[0], layer, name, f), f, name)
        case Co(fn="mul", args=(Ein(args=(Input(), Input())) as dot, Fac())):
            a, b = xs
            pairs = any(l.sort == KEY for l in dot.labels)
            axes = ("B", "P", "K", *op.output.dims) if pairs else model.act_axes(op.output)
            grows = tuple(l.dim for l in contractions.summed(dot) if model.layout.grows(l.dim))
            fn, f = model.fn(op), model.factor(op)
            node = tape.bilinear(fn, a, b, axes, moment=grows, name=name, weighted=None if grows or pairs else 0)
            model.record_fluctuation(name, fn, a.value, b.value, grows, f)
            return tape.scale(node, f, name)
        case Ein(args=(Input(), Input())):
            return tape.bilinear(model.fn(op), *xs, model.act_axes(op.output), name=name)
        case Ein(args=(Move(ix=Aff()), Param())) | Co(fn="mul", args=(Input(), Param())):
            return tape.bilinear(model.fn(op), xs[0], model.param(op, layer), model.act_axes(op.output),
                                 name=name, weighted=1 if isinstance(out, Co) else None)
        case Co(fn="mul", args=(Input(), Input())):
            return tape.bilinear(model.fn(op), *xs, max((x.axes for x in xs), key=len), name=name)
        case Co(fn="mul", args=(Input(), Draw(law=Inverted()) as draw)):
            return _draw(draw, op, model, xs, name)
        case Co(fn="mul", args=(Input() | Co(fn="mul" | "div", args=(Input(), _)), Fac())):
            return _scale(out.args[0], op, model, xs, name)
        case Co(fn="where", args=(shown, Input(), Const())):
            return _mask(shown, op, model, xs, name)
        case Co(fn="add", args=(Input(), Const() | Buf())):
            return _shift(op, model, xs, name)
        case Co(fn="add", args=(Input(), Ein(args=(Pred(), Param())))):
            return _gather(op, model, xs, layer, name)
        case Co(fn="add", args=(Input(), Move(ix=Aff(), args=(Param(),)))):
            from ..primitives.bias import Bias
            axis = out.args[1].ix
            size = model.shape.size(model.graph, axis.axis.dim.name)
            expected = model.shape.size(model.graph, axis.window.dim.name)
            lo, hi = Bias._slice_bounds(op, size, expected)
            part = model.fixed_map(model.param(op, layer), lambda w: w[lo:hi], (axis.window.dim,), name + ".parameter_slice")
            return tape.add(xs[0], part, name)
        case Red(arg=Co(fn="where", args=(Pred(), Input(), Const()))):
            return _prefix(out, op, model, xs, name)
        case Move(ix=Cat() as join) if join.out.sort != ENTRIES:
            return _concat(join, op, model, xs, name)
        case Move(ix=Bc(axis=axis)) if axis.sort == ENTRIES:
            return model.fixed_map(xs[0], model.fn(op), ("B", "P", "N", *op.output.dims), name)
    return _expression(out, op, model, xs, layer, name)


def _expression(t, op, model, xs, layer, name=""):
    """Linear combinations and bilinear writes inside a stream step."""
    def read(a):
        return _expression(a, op, model, xs, layer)

    tape = model.tape
    match t:
        case Input(index=i):
            return xs[i]
        case Param():
            return model.param(op, layer)
        case Co(fn="add", args=(a, b)):
            return tape.add(read(a), read(b), name)
        case Co(fn="sub", args=(a, b)):
            return tape.add(read(a), tape.scale(read(b), Scalar(-1.0)))
        case Co(fn="mul", args=(x, Fac()) | (Fac(), x)):
            return tape.scale(read(x), model.factor(op))
        case Co(fn="mul", args=(Co(fn="mul", args=(Fac(), Param() as w)), x)):
            step = tape.bilinear(torch_ops.gain, read(x), read(w), model.act_axes(op.output))
            return tape.scale(step, model.factor(op))
        case Co(fn="mul", args=(Param() as a, b)):
            return tape.bilinear(torch.mul, read(a), read(b), model.act_axes(op.output))
        case Co(fn="mul", args=(Input() as a, Input() as b)):
            return tape.bilinear(torch_ops.write_streams, read(a), read(b), model.act_axes(op.output))
        case Ein(args=(Input() as a, Input() as b)):
            return tape.bilinear(torch_ops.mix_streams, read(b), read(a), model.act_axes(op.output))
        case Move(ix=Cat(out=axis), args=(stack, entry)) if axis.sort == ENTRIES:
            return tape.concat([read(stack), read(entry)], 2, ("B", "P", "N", *op.output.dims), name)
        case Move(ix=Bc(axis=axis, extent=1), args=(x,)) if axis.sort == ENTRIES:
            return model.fixed_map(read(x), lambda a: a.unsqueeze(2), ("B", "P", "N", *op.output.dims))
    raise LimitRefusal(f"limit of op kind {op.kind!r}")


def _concat(join, op, model, xs, name):
    if join.out.sort == FEATURE:
        raise LimitRefusal(f"concat {op.output.name} along features is not executed")
    pairwise = len(xs[0].shape) == 3 + len(op.output.dims)
    dim = 2 if pairwise else 1
    axes = (("B", "P", "K") if pairwise else ("B", "P")) + tuple(op.output.dims)
    out = model.tape.concat(xs, dim, axes, name)
    if any(x.mask is not None for x in xs):
        out.mask = torch.cat([torch.zeros(x.shape, dtype=torch.bool) if x.mask is None else x.mask for x in xs],
                             dim)
    return out


def _prefix(red, op, model, xs, name):
    if red.how == "sum":
        return model.linear_map(op, xs[0], model.fn(op), name)

    x, axis = xs[0], red.axes[0]
    axes = model.map_axes(op, x, name)
    prefixes, product = [], None
    for index in range(x.shape[axis]):
        factor = model.fixed_map(x, lambda a, index=index: a.narrow(axis, index, 1), axes)
        product = factor if product is None else model.tape.bilinear(torch.mul, product, factor, axes)
        prefixes.append(product)
    return model.tape.concat(prefixes, axis, axes, name)


def _shift(op, model, xs, name):
    from ..primitives.offset import _constant
    if "table_value" in op.attrs or "buffer" in op.attrs:
        value = _constant(op, torch.zeros((), dtype=model.dtype), model.context(op))
        model.check_table(op, value, xs[0].axes, xs[0].shape)
        axes = xs[0].axes[-value.ndim:] if value.ndim else ()
        constant = Node.leaf(Series.of(value), axes, tuple(value.shape))
    else:
        shape = (1,) * len(xs[0].shape)
        constant = Node.leaf(Series.of(torch.full(shape, _constant(op), dtype=model.dtype)), xs[0].axes, shape)
    finite = all(bool(torch.isfinite(c).all()) for t in constant.value.terms.values() for c, _, _ in t.parts())
    if xs[0].mask is not None and not finite:
        raise LimitRefusal(f"{name}: masked scores require a finite offset")
    return model.tape.add(xs[0], constant, name)


def _gather(op, model, xs, layer, name):
    parameter = model.param(op, layer)
    scores = xs[0]
    if scores.axes[:3] != ("B", "P", "K"):
        raise LimitRefusal(f"{name}: score_bias needs pairwise (B, P, K) scores, got axes {scores.axes}")
    copies = tuple(axis for axis in scores.axes if isinstance(axis, Dim) and axis not in parameter.axes)
    gathered = model.fixed_map(
        parameter, lambda table: torch_ops.indexed_bias(scores.zeros(model.dtype), table, op.attrs["index_table"]),
        scores.axes, f"{name}.gather", sums=copies)
    return model.tape.add(scores, gathered, name)


def _scale(xterm, op, model, xs, name):
    from ..primitives.scale import _table
    x = xs[0]
    if "table_value" in op.attrs or "buffer" in op.attrs:
        table = _table(op, x.zeros(model.dtype), model.context(op))
        model.check_table(op, table, x.axes, x.shape)
        fn = (lambda value: value / table) if xterm.fn == "div" else (lambda value: value * table)
        if x.mask is not None and not bool((torch.isfinite(table) & (table > 0)).all()):
            raise LimitRefusal(f"{name}: masked scores require a finite positive table")
        mask = x.mask
        if x.pairwise:
            x = model.fixed_map(x, fn, x.axes, name + ".table")
        else:
            x = model.linear_map(op, x, fn, name + ".table")
        if mask is not None:
            x.mask = mask.expand(x.shape)
    return model.tape.scale(x, model.factor(op), name)


def _draw(draw, op, model, xs, name):
    from ..primitives.dropout import _masked
    x, f = xs[0], model.factor(op)
    rho = math.sqrt(op.attrs["p"] / (1 - op.attrs["p"])) * f.coef
    if not model.ctx.training or rho == 0:
        return x
    if f.exp < 0 and len(draw.labels) == 1:
        if 2 * f.exp < -WINDOW:
            raise LimitRefusal(
                f"dropout {op.output.name}: fading per-example correction r^{2 * f.exp} exceeds the "
                f"series window r^-{WINDOW}"
            )
        shape = (x.shape[0],) + (1,) * (len(x.shape) - 1)
        ones = torch.ones(shape, dtype=model.dtype)
        mask = Series.of(ones) + Series.of(ones).scale(rho * rho, 2 * f.exp)
        return _masked(model, x, mask, shape, name)
    if f.exp != 0:
        case = "coordinate rare events" if f.exp < 0 else "a growing noise ratio"
        raise LimitRefusal(f"dropout {op.output.name}: width-varying noise ratio r^{f.exp} has no supported "
                           f"fixed-particle series limit for {case}")
    keep = 1 / (1 + rho * rho)                       # q = 1 - p, with p = rho^2 / (1 + rho^2)
    shape = x.shape if len(draw.labels) != 1 else (x.shape[0],) + (1,) * (len(x.shape) - 1)
    noise = torch.rand(shape, generator=model.stream(f"op {op.output.name}"), dtype=model.dtype)
    drawn = (noise < keep).to(model.dtype)
    mask = Series.of(drawn / keep)
    return _masked(model, x, mask, shape, name)


def _pool(out, op, model, xs, layer, name):
    from ..primitives.pool import pool
    values, logits = xs
    block, overlap = model.ctx.size(op.attrs["block"]), op.attrs["overlap"]
    inputs = [values, logits]
    if any(isinstance(t, Param) for t in walk(out)):
        inputs.append(model.param(op, layer))
    return model.tape.smooth(lambda v, z, *b: pool(v, z, block, *b, overlap=overlap), inputs,
                             [1, None, None][:len(inputs)], model.act_axes(op.output), name=name, linear=0)


def _mixture(out, op, model, xs, layer, name):
    from ..primitives.depth_read import source_keys, mix_sources
    tape = model.tape
    dims = tuple(op.output.dims)
    sources = ("B", "P", "N")
    values = _expression(out.args[1], op, model, xs, layer)
    features = tuple(range(3, len(values.shape)))
    keys = tape.smooth(lambda v: source_keys(v, features), [values], [0], sources + dims, odd=True)
    grows = tuple(d for d in dims if model.layout.grows(d))
    logits = tape.bilinear(lambda k, w: (k * w).sum(features), keys, model.param(op, layer), sources, moment=grows)
    weights = tape.smooth(lambda z: torch.softmax(z, dim=2), [logits], [None], sources)
    return tape.bilinear(mix_sources, weights, values, model.act_axes(op.output), name=name)


def _memory(out, transition, op, model, xs, name):
    from ..primitives.delta_rule import (decay_state, grow_sources, head_gate, key_read, key_write, place_source,
                                         read_sources, source_gate)
    # Unroll the rank-one writes as source vectors. Never materialise a state with two growing sides.
    slots, erase = transition.slots, transition.erase
    tape = model.tape

    def scan(*nodes):
        s = dict(zip(slots, nodes))
        q, k, v = s["q"], s["k"], s["v"]
        decay, beta = s.get("decay"), s.get("beta")
        T = q.shape[1]
        lead_axes, dk, dv = tuple(q.axes[2:-1]), q.axes[-1], v.axes[-1]
        key_moment = (dk,) if model.layout.grows(dk) else ()
        state_axes = ("B", "S") + lead_axes + (dk,)

        def at(x, t):
            return model.fixed_map(x, lambda a: a[:, t], ("B",) + tuple(x.axes[2:]))

        reads = []
        for t in range(T):
            qt, kt = at(q, t), at(k, t)
            if t == 0:          # the memory holds the first key alone
                state = model.fixed_map(kt, lambda a: place_source(a, 0, 1), state_axes)
            else:               # sources 0 .. t - 1, then the empty slot t
                if decay is None:
                    state = model.fixed_map(state, grow_sources, state_axes)
                else:
                    state = tape.bilinear(decay_state, at(decay, t), state, state_axes)
                if erase:
                    proj = tape.bilinear(key_read, kt, state, ("B", "S") + lead_axes, moment=key_moment)
                    if beta is not None:
                        proj = tape.bilinear(head_gate, at(beta, t), proj, proj.axes)
                    # the erase and the write of slot t (empty, so its read is 0) as one outer product with k_t
                    unit = proj.zeros(tape.dtype)
                    unit[:, t] = 1.0
                    slot = Node.leaf(Series.of(unit), proj.axes, proj.shape)
                    write = tape.add(tape.scale(proj, Scalar(-1.0)), slot)
                    state = tape.add(state, tape.bilinear(key_write, write, kt, state_axes))
                else:
                    state = tape.add(state, model.fixed_map(kt, lambda a, t=t: place_source(a, t, t + 1), state_axes))
            scores = tape.bilinear(key_read, qt, state, ("B", "S") + lead_axes, moment=key_moment)
            if beta is not None:
                scores = tape.bilinear(source_gate, beta, scores, scores.axes)
            read = tape.bilinear(read_sources, scores, v, ("B",) + lead_axes + (dv,))
            reads.append(model.fixed_map(read, lambda a: a.unsqueeze(1), model.act_axes(op.output)))
        return tape.concat(reads, 1, model.act_axes(op.output), name)

    return tape.checkpoint(scan, xs)


def _top(sel, selector, model, op):
    from ..primitives.route import executed_k
    count = sel.resolve(model.ctx) if sel.finite else executed_k(op, model.ctx)
    refuse_untracked(selector, model.refuse, op.output.name)
    allowed = ~selector.mask if sel.finite and selector.mask is not None else None
    axis = sel.labels.index(sel.along)
    chosen, ties = topk_mask(selector.value, count, axis, selector.shape, allowed)
    if ties:
        unit = "rows" if sel.finite else "positions"
        model.refuse(f"{op.output.name}: {TIED} at {ties} {unit}")
    return chosen


def _mask(shown, op, model, xs, name):
    from ..primitives.keymask import members, visible
    sel = next((t for t in walk(shown) if isinstance(t, Sel)), None)
    scores = xs[0]
    mode, count, block = op.attrs["mode"], op.attrs["count"], op.attrs["block"]
    if isinstance(count, Dim):
        count = model.ctx.size(count)
    block = None if block is None else model.ctx.size(block)
    extra = len(scores.shape) - 3
    if sel is not None:
        selector = xs[sel.arg.index]
        chosen = _top(sel, selector, model, op)
        chosen = members(chosen.movedim(2, -1), block, scores.shape[2]).movedim(-1, 2)
        keep = chosen.reshape(chosen.shape + (1,) * (len(scores.shape) - len(selector.shape)))
    else:
        keep = visible(mode, scores.shape[1], scores.shape[2], count, block).reshape(
            1, scores.shape[1], scores.shape[2], *([1] * extra))
    if scores.mask is not None:
        keep = keep & ~scores.mask
    axes = ("B", "P", "K") + tuple(op.output.dims)
    out = model.fixed_map(scores, lambda a: a * keep, axes, name, data=xs)
    out.mask = ~keep.expand(out.shape)
    return out


def _selected(parts, op, model, xs, name):
    from ..primitives.route import members_sum
    _, _, sel, normalize, floor, scale = parts
    base = scale.resolve(model.ctx)
    scores, values = xs
    tape = model.tape
    if op.attrs["top_dim"] is None and sel.k.get("width") != 0:
        raise LimitRefusal(f"route {op.output.name}: a width-varying Mono top count needs a "
                           "growing-member limit rule")
    if isinstance(sel.arg, Co) and sel.arg.args[1].value(model.context(op)).any():
        raise LimitRefusal(f"route {op.output.name}: a nonzero selection bias needs a limit rule for the biased "
                           "ranking")
    keep = _top(sel, scores, model, op)
    selected = model.fixed_map(scores, lambda a: a * keep, scores.axes, data=(scores,))
    if normalize:
        eps = floor.resolve(model.ctx)
        weights = tape.smooth(lambda a: a / (a.sum(-1, keepdim=True) + eps), [selected], [0], scores.axes)
    else:
        weights = selected
    out = tape.bilinear(members_sum, weights, values, model.act_axes(op.output))
    f = model.factor(op)
    return tape.scale(out, Scalar(base * f.coef, f.exp), name)


def _softmax(row, op, model, x, layer, name):
    from ..primitives.feature_softmax import _in_groups
    axis, scores, sink = row
    plain = fn = model.fn(op)
    if x.mask is not None:
        hidden = x.mask.expand(x.shape)
        if axis.sort == KEY and sink is None:
            if isinstance(scores, Co) and scores.fn == "where":
                queries, keys = x.shape[1:3]
                future = ~torch.ones(queries, keys, dtype=torch.bool).tril()
                hidden = hidden | future.reshape(1, queries, keys, *[1] * (len(x.shape) - 3))
            if bool(hidden.all(x.axes.index("K")).any()):
                raise LimitRefusal(f"{name}: a fully masked softmax row produces NaNs in execution")
        elif axis.sort != KEY:
            counts = _in_groups(op, ~hidden) if axis.sort != FEATURE else (~hidden).sum(-1, keepdim=True)
            if bool((counts == 0).any()):
                raise LimitRefusal(f"{name}: an empty masked softmax group produces NaNs in execution")
        fn = lambda s, *w: plain(s.masked_fill(x.mask, float("-inf")), *w)
    if sink is not None:
        return model.tape.smooth(fn, [x, model.param(op, layer)], [None, None], x.axes, name=name)
    return model.smooth(fn, op, x, x.axes if axis.sort == KEY else model.act_axes(op.output), name)



def _radial(radial, op, model, xs, layer, name):
    """Use the true sum for a growing L2 statistic; guard the projection before multiplying by its gain."""
    from fractions import Fraction
    from ..primitives.norm import (_clamped_l2, _degenerate, _floor, _held_eps, _normalise, _order, _outgrows,
                                  _reach, _share, _tail_guard)
    axes = model.act_axes(op.output)
    reduction = op.attrs["over"]
    over, clamp = radial.dims, radial.clamp
    grows = [d for d in over if isinstance(d, Dim) and model.layout.grows(d)]
    coef, power = model.layout.sum_factor(grows)
    lead = xs[0].value.lead
    grouped = next((d for d in over if isinstance(d, Dim)), None) if radial.square.groups > 1 else None
    if grouped is not None and model.layout.vsize(grouped) % radial.square.groups:
        raise LimitRefusal(f"{name}: {radial.square.groups} groups of {grouped.name} (particle width "
                           f"{model.layout.vsize(grouped)}): the group count must divide the particle width")
    eps = radial.eps(model.ctx)

    def normalise(a):
        return _normalise(op, a, None, model.ctx)
    held = model.eps_moments.get(op.output.name)
    held = held if lead is not None and not radial.summed else None
    dims = reduction.executed(len(axes))
    init = model.init_input(name, xs[0].value)
    rows = [d for d in op.output.dims if d not in over and model.layout.grows(d)]
    sampled = bool(rows) and not power and held is None and lead is not None and lead >= 0    # law-sampled rows
    if model.at_init:
        particles = tuple(i for i, axis in enumerate(axes[:len(axes) - len(over)])
                          if isinstance(axis, Dim) and model.layout.grows(axis)) if sampled else ()
        found = _degenerate(op, xs[0].value, xs[0].shape, coef, power, eps, held, particles)
        if found is not None and found[1] and lead is not None and _order(op, xs[0].value, power) > 0 \
                and _outgrows(op, xs[0].value, xs[0].shape, coef, power, found[2]):
            model.refuse(f"{name}: {found[0]}")
            model.degenerate_at_init(name, None)
        elif found is not None:
            model.degenerate_at_init(name, found[0], found[2])
        else:
            model.degenerate_at_init(name, None)
    else:
        model.record_reach(name, _reach(op, xs[0].value, init, xs[0].shape, coef, power, eps))
    if clamp:
        out = _clamped_l2(op, model, xs[0], axes, dims, name, coef, power)
    elif held is not None:
        out = _held_eps(op, model, xs[0], axes, dims, name, held)
    elif radial.summed and grows:     # eps against the particles' sum, not the true one
        out = model.smooth(lambda a: normalise(a) / math.sqrt(coef), op, xs[0], axes, name,
                           shift=Fraction(-power, 2), all_orders=True)
    else:
        out = model.smooth(normalise, op, xs[0], axes, name,
                           radial=(_share(op, eps), dims, reduction.split(len(axes))), all_orders=True)
    if sampled:
        _tail_guard(op, model, name, out, layer, _floor(op, xs[0].value, power, eps) > 0)
    if any(isinstance(g, Param) for g in radial.gains):
        def gain(a, w):
            channel = op.attrs.get("channel_axis")
            return torch_ops.gain(a, w if channel is None else torch_ops.channel_gain(w, channel, a.dim()))
        out = model.tape.bilinear(gain, out, model.param(op, layer), axes, name=name)
    return out



def _copies(pairs, op, model, x, name):
    """Fixed repetitions sum on the array. Only growing copies of fixed features need a backward moment."""
    grows = model.layout.grows
    dims_in = op.inputs[0].dims
    copies = tuple(d for d, src in pairs if src is None or (grows(d) and not grows(src)))
    repeats = tuple((frozenset({src.name}), frozenset({d.name})) for d, src in pairs
                    if src is not None and grows(d) and grows(src) and d.name != src.name)
    fn = model.fn(op)
    if op.inputs[0].physical_layout is None and x.pairwise:
        axes, expected = ("B", "P", "K", *op.output.dims), ("B", "P", "K", *dims_in)
    else:
        axes, expected = model.map_axes(op, x, name), None
    out = model.fixed_map(x, fn, axes, name, sums=copies, expected_axes=expected, segments=repeats)
    if x.mask is not None:
        out.mask = fn(x.mask)
    return out



def _physical(out, op, model, x, name):
    from ..physical_layout import PhysicalLayout
    from ..primitives.spatial_pool import _max_pool_winners
    from ..primitives.unfold import _require_layouts

    if movement.window(out):
        _require_layouts(op, op.inputs[0].physical_layout, op.output.physical_layout, refusal=LimitRefusal)
        source = PhysicalLayout(op.inputs[0], model)
    else:
        model.validate_axes(x, op.inputs[0], op, name)
        shape = op.attrs["input_shape"] or op.inputs[0].physical_layout
        source = PhysicalLayout(op.inputs[0], model, shape, op.attrs["input_sizes"])
    target = PhysicalLayout(op.output, model)
    fn = model.fn(op)

    def convert(value):
        return target.tape(fn(source.physical(value)))

    if movement.window(out):
        return model.linear_map(op, x, convert, name)
    if isinstance(out, Red) and out.how == "max":
        config = dict(op.attrs["spatial_pool"])
        kind = config.pop("kind")
        refuse_untracked(x, model.refuse, name)
        winners, shape, selection, ties = _max_pool_winners(x.value, source.physical, x.shape, config,
                                                            kind == "adaptive_max")
        if ties:
            model.refuse(f"{name}: {TIED} at {ties} windows")

        def pool(value):
            return target.tape(source.physical(value).flatten(2).gather(-1, winners).reshape(shape))

        return model.fixed_map(x, pool, model.act_axes(op.output), name, selection=selection, data=(x,))
    if isinstance(out, Co) and out.fn == "div":
        return model.fixed_map(x, convert, model.act_axes(op.output), name)
    # A pad is affine: separate the filled entries so they occur only at order zero.
    constant = convert(x.zeros(model.tape.dtype))
    node = model.fixed_map(x, lambda value: convert(value) - constant, model.act_axes(op.output), name)
    if bool(constant.any()):
        return model.tape.add(node, Node.leaf(Series.of(constant), node.axes, node.shape), name)
    return node


def _view(op, model, xs, name):
    from ..physical_layout import PhysicalLayout, factors
    from ..primitives.reshape import _is_integer
    from ..tp.tape import regroup
    layouts = [t.physical_layout for t in (op.inputs[0], op.output)]
    if any(layout is not None and any(len(factors(axis)) > 1 for axis in layout) for layout in layouts):
        if xs[0].mask is not None:
            raise LimitRefusal(f"{name}: a masked tensor through a packed physical layout has no limit rule")
        source, target = (PhysicalLayout(t, model) for t in (op.inputs[0], op.output))
        fn = model.fn(op)
        return model.linear_map(op, xs[0], lambda value: target.tape(fn(source.physical(value))), name)
    fn = model.fn(op)
    if op.inputs[0].physical_layout is None and xs[0].pairwise:
        if "physical_index" in op.attrs:
            raise LimitRefusal(f"{name}: a pairwise tensor's physical index requires a physical layout")
        if "order" in op.attrs and tuple(op.attrs["order"][:3]) != (0, 1, 2):
            raise LimitRefusal(f"{name}: moving pairwise position axes requires a physical layout")
        selected = op.attrs.get("position_index")      # an integer index removes its axis
        removed = {selected[0] % len(xs[0].axes)} if selected and _is_integer(selected[1]) else set()
        axes = (*(a for i, a in enumerate(("B", "P", "K")) if i not in removed), *op.output.dims)
        model_axes = ("B", "P", "K", *op.inputs[0].dims)
        out = model.fixed_map(xs[0], fn, axes, name, expected_axes=model_axes,
                              segments=regroup(op, model.layout.base))
        if out.shape[:3 - len(removed)] != tuple(n for i, n in enumerate(xs[0].shape[:3]) if i not in removed):
            raise LimitRefusal(f"{name}: a physical_shape must keep the leading (B, P, K) axes")
    else:
        out = model.linear_map(op, xs[0], fn, name)
    if xs[0].mask is not None:
        out.mask = fn(xs[0].mask)
    return out

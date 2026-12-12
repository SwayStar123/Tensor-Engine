"""Entry energy and cross-position correlation for labelled operations without a retained row law."""
from __future__ import annotations

import math

from ..errors import FirstStepRefused
from ..graph import Dim
from ..primitives.base import init_value, known_feature_axis, mix, weight_std
from . import contractions, movement, term as t
from .mask import Inverted


def causal_taps(kernel: int, n: int) -> float:
    """Mean number of non-padding taps over a sequence, also for the transposed window."""
    used = min(n, kernel)
    return (used * (used + 1) // 2 + (n - used) * used) / n


def _draw(x, draw, op, ctx):
    """Independent dropout masks preserve covariance; shared masks also scale it by the inverse keep rate."""
    source = op.inputs[x.index]
    if source in ctx.notes:
        if ctx.training:
            raise FirstStepRefused("prediction of dropout on attention probabilities: dropped softmax weights "
                                   "are not supported by the attention moment rules")
        ctx.notes[op.output] = ctx.notes[source]
    return 1 - draw.law.probability(ctx)


def _row(parts, op, read, ctx):
    from ..primitives.feature_softmax import correlation_map
    from ..primitives.softmax import mean_sum_p2, row_visibility
    axis, logits, sink = parts
    if axis.sort == t.POSITION:
        raise FirstStepRefused(f"{op.output.name}: grouped softmax moments require position covariance statistics")
    if axis.sort == t.KEY:
        mask = row_visibility(op, ctx)
        if isinstance(logits, t.Co) and logits.fn == "where":
            logits = logits.args[1]
        ctx.notes[op.output] = (read(logits).rms, mask if sink is None else mask.with_sink(0.))
        return float("nan"), 0.
    rms, rho = read(logits).moments
    n = ctx.size(axis.dim)
    return math.sqrt(mean_sum_p2(n, rms) / n), float(correlation_map(n, rms)(rho))


def _visible(condition, op, ctx):
    from ..primitives.keymask import Visibility
    from ..primitives.softmax import noted_visibility
    match condition:
        case t.Pred(pred=("and", ("<=", _, _), ("<", _, ("add", _, count)))):
            mode, block = "window", None
        case t.Pred(pred=("<", _, ("floordiv", _, block))):
            mode, count = "blocks", None
        case _:
            selected, = (m for m in t.walk(condition) if isinstance(m, t.Sel))
            mode, count = "topk", selected.executed_k
            extent = selected.along.extent
            block = extent[2] if isinstance(extent, tuple) and extent[0] == "floordiv" else None
    ctx.notes[op.output] = Visibility(
        mode, count=ctx.size(count) if isinstance(count, Dim) else (count or 0),
        block=ctx.size(block) if block is not None else 1,
        within=noted_visibility(op.inputs[1], ctx) if len(op.inputs) > 1 else None,
        extent=noted_visibility(op.inputs[0], ctx))


def _join(out, op, read, ctx):
    from ..primitives.keymask import Visibility
    from ..primitives.softmax import noted_visibility
    notes = [noted_visibility(x, ctx) for x in op.inputs]
    if notes and None not in notes:
        ctx.notes[op.output] = Visibility.join(notes)
    parts = [read(a).moments for a in out.args]
    # The moment state carries no executed counts for the parts; weight them equally.
    power = sum(r * r for r, _ in parts) / len(parts)
    rho = sum(r * r * c for r, c in parts) / len(parts) / power if power > 0 else 0.
    return power ** .5, rho


def _count_key(tensor):
    from ..graph import Graph
    return "depth_stack entries", Graph.stream_of(tensor).name


def _entries(values, op, read, ctx, *, append):
    """Power and covariance of a growing stack; a read averages its uncorrelated entries at a zero query."""
    key = _count_key(op.inputs[0])
    count = ctx.notes.get(key, 1)
    joined = isinstance(values, t.Move) and isinstance(values.ix, t.Cat)
    stack, rho = read(values.args[0] if joined else values).moments
    power, cov = count * stack * stack, count * stack * stack * rho
    if joined:
        entry, corr = read(values.args[1]).moments
        power += entry * entry
        cov += entry * entry * corr
        count += 1
    if append:
        ctx.notes[key] = count
    rms = math.sqrt(power / count) if append else math.sqrt(power) / count
    return rms, cov / power if power > 0 else 0.


def _fold(out, op, read, ctx):
    from .fold import write
    step = out.step
    if isinstance(step, t.Move) and isinstance(step.ix, t.Bc) and step.ix.axis.sort == t.ENTRIES:
        ctx.notes[_count_key(op.output)] = 1
        return read(step.args[0]).moments
    if isinstance(step, t.Move) and isinstance(step.ix, t.Cat):
        return _entries(step, op, read, ctx, append=True)
    stream = read(out.stream).moments
    if parts := write(out):
        branch, weight = parts
        r, p = read(branch).moments
        total = mix(stream, (ctx.factor(op) * r, p))
        return (1., total[1]) if weight is not None else total
    match step:
        case t.Co(fn="add", args=(t.Ein(), t.Co(fn="mul", args=(t.Fac(), t.Co(fn="mul", args=(w, b)))))):
            # Transport retains the stream's power; only the independent branch write adds power.
            rw, pw = read(w).moments
            rb, pb = read(b).moments
            return mix(stream, (ctx.factor(op) * rw * rb, pw * pb))
    return read(step).moments


def _clt(reduction, op, read, ctx):
    """A fixed linear reduction of orthogonal coordinates. The graph excludes coherent reads beforehand."""
    red, _, ratio = reduction
    x = op.inputs[red.arg.index]
    layout = x.physical_layout
    if layout is None or any(known_feature_axis(layout, x.dims, i) is None for i in red.axes):
        raise FirstStepRefused(f"{op.output.name}: feature reduction has no logical slots for its CLT sum")
    n = ctx.numel(tuple(l.dim for l in red.over))
    r, p = read(red.arg).moments
    scale = ratio(ctx) if ratio else 1.
    if red.how == "mean":
        scale /= n
    return r * math.sqrt(n) * ctx.factor(op) * scale, p


def _window(window, op, xs, ctx):
    from ..primitives.softmax import mean_sum_p2
    frame, overlap = window
    n = ctx.size(frame.kernel) * (2 if overlap else 1)
    x, rho = xs[0].moments
    bias = 0. if op.param is None else weight_std(op, ctx)
    share = (1 - rho) * mean_sum_p2(n, math.hypot(xs[1].rms, bias)) + rho
    return x * math.sqrt(share), rho / share if share > 0 else 0.


def _shift(x, b, op, ctx):
    """Independent random table entries correlate queries only where they read the same row."""
    from ..primitives.bias import _init_std
    from ..primitives.score_bias import shared_row
    _, std = _init_std(op, ctx)
    if not std:
        return x
    rho = shared_row(b.args[0].pred[2][1]) if isinstance(b, t.Ein) else 1.
    return mix(x, (std, rho))


def _rotate(out, axis, x, ctx):
    """Equally energetic planes carry the input covariance times their mean cosine of angle differences."""
    import numpy as np
    import torch
    from ..torch_ops import rope_angles
    rms, rho = x
    n = ctx.seq_len
    if n == 1 or not rho:
        return x
    time, tiled = out.args[0].args[1].args[0].args
    freq, = tiled.args
    scale = time.args[1].resolve(ctx)
    if isinstance(freq, t.Co):
        angles = rope_angles(n, ctx.size(axis.dim), freq.args[0].resolve(ctx), scale)
    else:
        frequencies = torch.as_tensor(freq.resolve(ctx) if isinstance(freq, t.Const) else freq.value(ctx),
                                      dtype=torch.float64)
        angles = rope_angles(n, ctx.size(axis.dim), position_scale=scale, frequencies=frequencies)
    turns = np.exp(1j * angles.numpy())
    return rms, rho * float(((np.abs(turns.sum(0)) ** 2 - n) / (n * (n - 1))).mean())


def _missing(out, op):
    """Where the Gram at one position pair does not determine the variance after a gather or sum."""
    if movement.window(out) is not None:
        return "unfold moment statistics are not implemented"
    if movement.physical(op, out):
        if any(isinstance(n, t.Red) and (n.how == "max" or isinstance(n.arg, t.Pred)
                                        or any(l.sort == t.FEATURE for l in n.over)) for n in t.walk(out)):
            return "spatial pooling moment statistics are not implemented"
        return "spatial-transform moment statistics are not implemented"
    match out:
        case t.Red(arg=t.Co(fn="where", args=(t.Pred(pred=("<=", _, _)), _, _))):
            return "scan moments require covariance statistics along its axis"
        case t.Co(fn="mul", args=(t.Ein(args=(t.Const(), t.Input())), t.Fac())):
            return "position reduction moments require position covariance statistics"
    if (reduction := contractions.scaled_sum(out)) and any(l.sort != t.FEATURE for l in reduction[0].over):
        return "position reduction moments require position covariance statistics"
    return None


def _scale(source, op, read, ctx):
    if "table_value" in op.attrs:
        raise FirstStepRefused(f"scale {op.output.name}: fixed table statistics are not implemented")
    x, rho = read(source).moments
    return x * ctx.factor(op), rho


def _product(product, read, ctx):
    """Independent rows: each contracted coordinate adds one product's second moment."""
    a, b = product.args
    x, y = read(a), read(b)
    size = ctx.numel(tuple(l.dim for l in contractions.summed(product)))
    rho = x.moments[1]
    if not contractions.pairwise(product):
        rho *= y.moments[1]
    return x.rms * y.rms * math.sqrt(size), rho


def _local(out, op, read, ctx):
    from . import structure
    from .step_moves import rotated_axis
    if shifted := structure.shift(out):
        x, bias, _ = shifted
        return _shift(read(x).moments, bias, op, ctx)
    if axis := rotated_axis(out):
        return _rotate(out, axis, read(out.args[0].args[0]).moments, ctx)
    if endpoints := structure.interpolation(out):
        x, y, _ = endpoints
        # E[(1-w)^2] = 1 + E[w^2] for the independent, centred interpolation weight.
        a, p = read(x).moments
        b, q = read(y).moments
        variance = weight_std(op, ctx) ** 2
        left, right = (1 + variance) * a * a, variance * b * b
        return math.sqrt(left + right), (left * p + right * q) / (left + right)
    match out:
        case t.Co(fn="add", args=(x, (t.Const() | t.Buf()) as offset)):
            from ..primitives.offset import _constant
            r, p = read(x).moments
            c = offset.resolve(ctx) if isinstance(offset, t.Const) and not offset.labels else _constant(op)
            power = r * r + c * c
            return math.sqrt(power), (p * r * r + c * c) / power
        case t.Co(fn="add", args=(a, b)):
            return mix(read(a).moments, read(b).moments)
        case t.Co(fn="mul", args=(x, t.Draw(law=Inverted()) as draw)):
            q = _draw(x, draw, op, ctx)
            r, p = read(x).moments
            return r / math.sqrt(q), p if draw.labels == x.labels[:1] else p * q
        case t.Co(fn="mul", args=(x, t.Param())):
            r, p = read(x).moments
            return r * abs(init_value(op, ctx)), p
        case t.Co(fn="mul", args=(t.Input() as x, t.Fac())):
            return _scale(x, op, read, ctx)
        case t.Co(fn="mul", args=(t.Co(fn="mul" | "div", args=(t.Input() as x, table)), t.Fac())) if (
                not any(isinstance(a, t.Input) for a in t.walk(table))):
            return _scale(x, op, read, ctx)
        case t.Co(fn="mul", args=(a, b)) if not isinstance(b, t.Fac):
            x, p = read(a).moments
            y, q = read(b).moments
            return x * y, p * q
        case t.Co(fn="where", args=(condition, t.Input() as x, t.Const())):
            _visible(condition, op, ctx)
            return read(x).moments
    return None


def moments(out, op, xs, read, ctx):
    """The two moments where no distributional or radial information is retained."""
    if why := _missing(out, op):
        raise FirstStepRefused(f"{op.output.name}: {why}")
    if parts := contractions.row(out):
        return _row(parts, op, read, ctx)
    if balance := contractions.balancing(out):
        return 1. / ctx.size(balance[0]), 1.
    if (reduction := contractions.scaled_reduction(out)) and isinstance(reduction[0].arg, t.Input):
        return _clt(reduction, op, read, ctx)
    match out:
        case t.Fold():
            return _fold(out, op, read, ctx)
        case t.Stop(arg=x):
            return read(x).moments
        case t.Const(value=0, like=t.Input()):
            return 0., 0.
        case t.Move(ix=t.Cat()):
            return _join(out, op, read, ctx)
        case t.Move() if movement.view(op, out) or movement.copies(out) is not None:
            return xs[0].moments
        case t.Ein(args=(_, values)) if contractions.mixture_axis(out):
            return _entries(values, op, read, ctx, append=False)
        case t.Red(how="sum", arg=t.Co(fn="mul", args=(weights, values))):
            if window := contractions.window(weights, values):
                return _window(window, op, xs, ctx)
        case t.Co(fn="mul", args=(t.Ein(args=(t.Input(), t.Input())) as product, t.Fac())):
            r, p = _product(product, read, ctx)
            return r * ctx.factor(op), p
        case t.Ein(args=(t.Move(ix=t.Aff(reverse=True) as frame, args=(x,)), t.Param())):
            taps = causal_taps(ctx.size(frame.kernel), ctx.seq_len)
            r, p = read(x).moments
            return weight_std(op, ctx) * r * math.sqrt(taps), p
        case t.Co():
            return _local(out, op, read, ctx)
    return None

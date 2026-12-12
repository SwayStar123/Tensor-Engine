"""Slot norm bounds on labelled instructions and on normalised rows."""
import math
from dataclasses import replace

from ..lipschitz import (UNIT_BOUND, OpBound, const, extent, factor, feature_axes, key_count, largest, layout_of,
                         least, no_rule, normaliser, scaled, spread, trailing)
from . import contractions, fold, laws, movement, scan, selection, structure
from .mask import Inverted
from .term import (ENTRIES, FEATURE, KEY, POSITION, Mod, Aff, Bc, Buf, Cat, Co, Const, Draw, Ein, Fac, Fold, Input, Move, Param,
                   Pred, Radix, Rec, Red, Sel, Stop, walk)


def layouts(op, out):
    """Pointwise maps, or rules which check the physical axes themselves."""
    if movement.physical(op, out) or movement.view(op, out):
        return True
    if isinstance(out, Fold):
        write = fold.write(out)
        return isinstance(out.step, Input) or (write is not None and write[1] is None)
    match out:
        case Stop() | Const() | Move(ix=Cat()):
            return True
        case Co(fn="add", args=(Input(), b)):
            return isinstance(b, (Input, Param, Move, Buf, Const))
        case Co(fn="mul", args=(Input(), Input() | Param() | Draw())):
            return True
        case Co(fn="mul", args=(x, Fac())):
            if reduction := contractions.scaled_sum(out):
                return all(l.sort != FEATURE for l in reduction[0].over)
            return (isinstance(x, (Input, Co)) or structure.matrix(x) is not None
                    or isinstance(x, Ein) and isinstance(x.args[0], Const))
    return bool(structure.activation(out) or laws.radial(out))


def heads(out):
    """A pairwise dot reads both operands per retained feature. A sum over keys reads the values per head."""
    match out:
        case Co(fn="mul", args=(Ein(args=(Input() as a, Input() as b)) as dot, Fac())):
            if not contractions.pairwise(dot):
                return {}
            indices = (a.index, b.index)
        case Ein(args=(Input(), Input() as v)) as dot if any(l.sort == KEY for l in contractions.summed(dot)):
            indices = (v.index,)
        case _:
            return {}
    dims = tuple(l.dim for l in dot.labels if l.sort == FEATURE and all(l in a.labels for a in dot.args))
    return dict.fromkeys(indices, dims) if dims else {}


def rms(out, op, xs, w, ctx):
    """Read the actual input to the root statistic, including any centring, writes or concatenated entries."""
    from .run import interpret
    from .term import Defn
    if radial := laws.radial(out):
        from ..primitives.norm import _centred, _per_statistic
        values = _centred(op, xs[radial.source.index])
        return _per_statistic(op, values.square(), lambda t, axes: t.mean(axes, keepdim=True)).sqrt()
    for t in walk(out):
        if square := structure.projection(t):
            mean = replace(square, how="mean")
            return interpret(Defn(mean, None), op, xs, w, ctx).sqrt()
    raise NotImplementedError(f"{op.kind} normalises nothing")


def bound(out, op, xs, weight, ctx):
    from .step_moves import rotated_axis
    if rotated_axis(out):
        # Each fixed orthogonal pair preserves energy and an entry is at most the pair's Euclidean norm.
        x = xs[0]
        return OpBound(("rms",), (UNIT_BOUND,), x.size_in("rms"), also={"max": math.sqrt(2) * x.size_in("max")})
    if movement.physical(op, out):
        return _physical(out, op, xs[0])
    if movement.view(op, out):
        return _view(op, xs, ctx)
    if movement.copies(out) is not None:
        return _copies(op, xs[0], ctx)
    if act := structure.activation(out):
        return _activation(act, op, xs[0], ctx)
    if radial := laws.radial(out):
        return _projection(radial, op, weight, ctx)
    if isinstance(out, Rec) and (transition := scan.rank_one(out)):
        return _memory(out, transition, xs, ctx)
    if (parts := selection.parts(out)) and selection.matches(None, parts):
        return _selected(parts, op, xs, ctx)
    if row := contractions.row(out):
        axis, _, sink = row
        if axis.sort == KEY:
            # ||dp||_1 is the mean absolute deviation of ds, at most max |ds|. Dropping a sink only lowers it.
            unit = const(1.)
            return OpBound(("max",), (unit,), unit, "keys_l1", weight=unit if sink else None, keys=key_count(op, ctx),
                           also={"max": unit})
        if axis.sort != FEATURE:
            # A single entry's Jacobian has row sum 2 p (1 - p) <= 1/2.
            return OpBound(("max",), (const(0.5),), const(1.), "max")
        return _mass(axis.dim, 1, op, ctx)
    if balance := contractions.balancing(out):
        # Each log normalisation at most doubles the max change. |dy| <= y |d log y| integrates along the segment.
        rows, steps = balance
        return _mass(rows, 2. ** (steps + 1), op, ctx)
    if isinstance(out, (Red, Ein)) and contractions.mixture_axis(out):
        if isinstance(out, Red):
            return _pool(op, xs, weight, ctx)
        return _mixture(op, xs, weight, ctx)
    if reduction := contractions.scaled_sum(out):
        red, _, mean = reduction
        if all(l.sort == FEATURE for l in red.over):
            return _reduce(red, mean, op, xs, ctx)
        return _positions(red, op, xs)
    if isinstance(out, Fold) and fold.write(out):
        square = structure.projection(out.step)
        if not square:
            return _combination(out.step, xs, weight, factor(ctx, op), "rms")
        # Normalisation is a projection, not two independent factors.
        move = _combination(square.arg.args[0], xs, weight, factor(ctx, op), "rms")
        slope = normaliser(op, out.step.args[1].args[0].args[1].resolve(ctx))
        return OpBound(move.reads, tuple(k * slope for k in move.inputs), UNIT_BOUND, weight=move.weight * slope)
    if isinstance(out, Fold):
        out = out.step
    match out:
        case Input(index=i) if len(xs) > 1:
            return OpBound(("rms",) * len(xs), tuple(const(float(i == j)) for j in range(len(xs))), xs[i].size_in("rms"))
        case Input() | Stop() | Move(ix=Bc()):
            return scaled(xs[0])
        case Const(value=0, like=Input()):
            return scaled(xs[0], 0.)
        case Move(ix=Cat() as join):
            if join.out.sort == ENTRIES:
                return _stack(xs)
            return _concat(join, op, xs, ctx)
        case Co(fn="where", args=(shown, Input(), Const())):
            if any(isinstance(t, Sel) for t in walk(shown)):
                return no_rule(op, "no finite bound: the top-k selection jumps where the selector's scores tie")
            return scaled(xs[0])
        case Co(fn="mul", args=(Input(), Draw(law=Inverted()))):
            # for one mask (the same draw at both points) m x / q scales each entry by 0 or 1 / q; eval mode: the identity
            p0 = op.attrs["p"]                # 1 / (1 - p) = 1 + r^2, r = r0 x the factor (`rate`)
            return scaled(xs[0], 1 + p0 / (1 - p0) * factor(ctx, op) ** 2 if ctx.training else 1.0)
        case Co(fn="mul", args=(Input(), Param())):
            return _combination(out, xs, weight)
        case Co(fn="mul", args=(Input(), Input())):
            # |ab - a'b'| <= |a - a'| |b| + |a'| |b - b'| entrywise: each RMS change times the other's largest entry
            a, b = xs
            size = least(a.size_in("rms") * b.size_in("max"), a.size_in("max") * b.size_in("rms"))
            return OpBound(("rms", "rms"), (b.size_in("max"), a.size_in("max")), size)
        case Co(fn="mul", args=(Ein(args=(Const() as matrix, Input())), Fac())):
            mass = const(max(sum(row) for row in matrix.value))
            return OpBound(("max",), (mass,), mass * xs[0].size_in("max"), "max", keys=xs[0].keys)
        case Co(fn="mul", args=(x, Fac())) if structure.matrix(x):
            return _matrix(structure.matrix(x), op, xs, weight, ctx)
        case Co(fn="mul", args=(Ein(args=(Input() as a, Input())) as dot, Fac())):
            over = tuple(l.dim for l in contractions.summed(dot))
            if contractions.pairwise(dot):
                return _dot(dot, over, op, xs, ctx)
            return _mix(over, op, xs, ctx)
        case Co(fn="mul", args=(Input() | Co(fn="mul" | "div", args=(Input(), _)), Fac())):
            return _scale(out.args[0], op, xs, ctx)
        case Co(fn="add", args=(Input(), Input())):
            norm = xs[0].norm if xs[0].norm == xs[1].norm and xs[0].norm != "l1" else "rms"
            return replace(_combination(out, xs, weight, norm=norm), keys=xs[0].keys)
        case Co(fn="add", args=(Input(), Param() | Move(ix=Aff()))):
            axis, layout = op.attrs.get("channel_axis"), layout_of(op.inputs[0])
            added = trailing(op.inputs[0]) if axis is None else (
                None if layout is None else (axis % len(layout) - len(layout),))
            if feature_axes(op.inputs[0]) != added:
                return no_rule(op, "no bound derived: no layout shows the axes it adds along are the feature axes")
            # every entry of the (sliced) bias is repeated equally often over a slot, so the slot RMS is the bias's RMS
            return OpBound(("rms",), (const(1.0),), xs[0].size_in("rms") + weight, weight=const(1.0))
        case Co(fn="add", args=(Input(), Ein(args=(Pred(), Param())))):
            # a slot adds rows of b (none at a -1 entry), each of RMS at most sqrt(R) RMS(b) over the R rows whatever the
            # read counts; RMS(b) is its norm (its stored axes all written: one column, `param_geometry.ParamNorm`)
            rows = extent(ctx, op.param.out_dims[:1]) ** 0.5
            return OpBound(("rms",), (const(1.0),), xs[0].size_in("rms") + rows * weight, weight=rows)
        case Co(fn="add", args=(Input(), Buf() | Const())):
            return _shift(op, xs, ctx)
        case Co(fn="add", args=(Input() as a, Co(fn="mul", args=(Param(), Co(fn="sub", args=(Input(), b)))))) if a is b:
            return _combination(out, xs, weight)
        case Co(fn="add", args=(Ein(), Co(fn="mul", args=(Fac(), Co(fn="mul"))))):
            return _outer_write(xs, factor(ctx, op))
        case Ein(args=(Move(ix=Aff()), Param())):
            # R = max_c sqrt(K) ||w_c||_2 (the taps' rows norm): |y_t[c]| <= ||w_c|| ||x_{t-K+1..t}[c]|| <= R max |x|, and
            # sum_c y_t[c]^2 <= sum_c ||w_c||^2 sum_j x_{t-j}[c]^2 <= R^2 / K sum_j ||x_{t-j}||^2 <= R^2 C RMS(x)^2;
            # linear in w alike, with the taps' change
            x = xs[0]
            reach = least(x.size_in("rms"), x.size_in("max"))
            return OpBound(("rms",), (weight,), weight * reach, weight=reach, also={"max": weight * x.size_in("max")})
        case Ein(args=(Input(), Input())) if any(l.sort == KEY for l in contractions.summed(out)):
            return _attend(out, op, xs, ctx)
        case Red(arg=Co(fn="where", args=(Pred(), Input(), Const()))):
            return no_rule(op, "no bound derived: its constant is a power of its axis's fixed extent (K for a sum, a power "
                               "of the factors' bound for a product), which the certificate's context does not carry")
    return no_rule(op, "no bound derived for this term")


def _mass(axis, slope, op, ctx):
    # Unit mass bounds each row's l2 norm by 1. Its RMS across the slot is at most 1/sqrt(row length).
    n = extent(ctx, (axis,))
    unit = n ** -0.5
    return OpBound(("max",), (slope * unit,), unit, also={"max": const(1.), "l1": extent(ctx, op.output.dims) / n})


def _activation(act, op, x, ctx):
    from ..primitives.act import nonpositive_read
    if act.floored:
        return no_rule(op, f"{op.attrs['fn']}'s constant 1 / (2 sqrt m) needs its input floor m, which the "
                           "certificate does not track")
    norm = "max" if x.norm == "max" else "rms"        # an entrywise bound holds in either; l1 is read as rms
    if nonpositive_read(op):
        # on x <= 0: |phi| and |phi'| at most their sups there (`Activation.nonpositive`)
        magnitude, slope, _ = act.nonpositive
        return OpBound((norm,), (const(slope),), const(magnitude), norm, also={"max": const(magnitude)})
    if act.on_range is not None:
        # the value-range certificate: on the ball |x| <= M of the input's max-norm bound, |phi| and |phi'| <= c(M)
        m = x.size_in("max")
        known = m.evaluate(dict.fromkeys(m.symbols(), math.inf))      # M whatever the weights and data
        overflow = act.overflow(ctx.dtype)
        if math.isfinite(known) and known >= overflow:
            return no_rule(op, f"{op.attrs['fn']}'s input range M = {known:g} reaches its {ctx.dtype} overflow "
                               f"{overflow:.4g}: the executed output is inf")
        c = act.on_range(m)
        return OpBound((norm,), (c,), c, norm, also={} if norm == "max" else {"max": c})
    a, b, cap = act.magnitude

    def size(n):
        bound = a + b * x.size_in(n)
        return bound if cap is None else least(bound, cap)
    return OpBound((norm,), (const(act.lipschitz),), size(norm), norm, also={"max": size("max")})


def _memory(out, transition, xs, ctx):
    # Per head, in l2 / spectral norms, with |q|, |k|, |v| <= Q, K, V, |beta| <= b, |decay| <= a, e the erasure:
    # A_t = (I - e beta k k^T) Diag(decay) has ||A_t|| <= rho = a (1 + e b K^2), so ||S_t|| <= sigma = b K V G with
    # G = sum_{i<T} rho^i. dS_t = A_t dS_{t-1} + dA_t S'_{t-1} + d(beta k v^T)_t, with ||dA|| <= (1 + e b K^2)
    # |d decay| + e a (K^2 |dbeta| + 2 b K |dk|) and ||d(beta k v^T)|| <= K V |dbeta| + b V |dk| + b K |dv|, gives
    # ||dS_t|| <= G x (those terms), and do_t = S_t^T dq + dS_t^T q'. A head's l2 norm is at most the slot's
    # (sqrt(numel) RMS); the output's RMS over H dv features is at most a head's l2 norm / sqrt(dv).
    slots, erase = transition.slots, transition.erase
    s, dims = dict(zip(slots, xs)), dict(zip(slots, (tuple(l.dim for l in t.labels if l.sort == FEATURE) for t in out.args)))
    root = {name: extent(ctx, dims[name]) ** 0.5 for name in ("q", "k", "v")}
    q, k, v = (least(root[n] * s[n].size_in("rms"), extent(ctx, dims[n][-1:]) ** 0.5 * s[n].size_in("max"))
               for n in ("q", "k", "v"))
    b = s["beta"].size_in("max") if "beta" in s else const(1.0)
    a = s["decay"].size_in("max") if "decay" in s else const(1.0)
    e = 1.0 if erase else 0.0
    rho = a * (1 + e * b * k * k)
    g = const(1.0)
    for _ in range(ctx.seq_len - 1):
        g = 1 + rho * g
    sigma = b * k * v * g
    out = extent(ctx, dims["v"][-1:]) ** -0.5
    reads = q * g * out
    lips = {"q": sigma * root["q"] * out, "k": reads * (2 * e * a * b * k * sigma + b * v) * root["k"],
            "v": reads * b * k * root["v"], "beta": reads * (e * a * k * k * sigma + k * v),
            "decay": reads * sigma * (1 + e * b * k * k)}
    return OpBound(tuple("max" if name in ("beta", "decay") else "rms" for name in slots),
                   tuple(lips[name] for name in slots), q * sigma * out)


def _projection(radial, op, weight, ctx):
    if any(l.sort != FEATURE for l in radial.square.over):
        return no_rule(op, "no bound derived: its statistic sums over batch or position entries, coupling the "
                           "slots, whose count is not in the shape")
    if op.attrs["over"].axes is None and feature_axes(op.inputs[0]) != trailing(op.inputs[0]):
        return no_rule(op, "no bound derived: it normalises the trailing axes, which do not hold its features")
    # the normaliser (`lipschitz.normaliser`; mean removal first for layer, a projection) per normalised group,
    # output RMS at most 1 (l2: n^-1/2); the gain then multiplies entrywise
    c = math.prod(abs(g.resolve(ctx)) for g in radial.gains if isinstance(g, Const))
    # (its groups are feature entries of one slot: the reduction holds no count); an l2 norm's output has unit l2
    # norm per group, so RMS sqrt(groups / n) over the slot's n features
    unit = (radial.square.groups / extent(ctx, radial.dims)) ** 0.5 if radial.summed else UNIT_BOUND
    g = const(1.0) if weight is None else weight
    return OpBound(("rms",), (c * g * normaliser(op, radial.eps(ctx)),), c * g * unit,
                   weight=None if weight is None else c * unit)


def _matrix(mat, op, xs, weight, ctx):
    # u: x, or a convolution's patch of K slots (zero padded), RMS(u) <= RMS(x); stacked matrices: each member's
    if isinstance(mat.args[0], Move):
        if op.param.group_dims:
            return no_rule(op, "no bound derived: a grouped convolution's output holds its (group, out) dims in "
                               "one channel axis, which no layout places")
        channels = (-1 - len(op.attrs["spatial"]["kernel_size"]),)
        if feature_axes(op.inputs[0]) != channels or feature_axes(op.output) != channels:
            return no_rule(op, "no bound derived: no layout places its channels on the axis the convolution reads")
    elif any(feature_axes(t) != trailing(t) for t in (op.inputs[0], op.output)):
        return no_rule(op, "no bound derived: its rule reads features on the trailing axes")
    k, read = factor(ctx, op), "l1" if isinstance(mat.args[0], Input) and mat.args[0].one_hot else "rms"
    x = xs[0].size_in(read)
    return OpBound((read,), (k * weight,), k * weight * x, weight=k * x)


def _mix(over, op, xs, ctx):
    # per slot (a pairwise X: per key pair) y = c W^T X, W terms x targets, X terms x rest: ||W^T X||_F <= ||W||_F
    # ||X||_F, bilinear, so each factor's change times the other's bound; an entry is at most
    # |c| max_t sum_i |W_it| max |X|
    w, x = xs
    c = factor(ctx, op)
    r = c / extent(ctx, op.output.dims) ** 0.5
    column = least(w.size_in("l1"), extent(ctx, over) * w.size_in("max"))
    return OpBound(("rms", "rms"), (r * w.numel ** 0.5 * x.l2(), r * w.l2() * x.numel ** 0.5),
                   r * w.l2() * x.l2(), keys=x.keys, also={"max": c * column * x.size_in("max")})


def _dot(dot, over, op, xs, ctx):
    # per score entry |c a_h . b_h| <= |c| ||a_h|| ||b_h|| (Cauchy-Schwarz over the n contracted features; a head's
    # l2 norm is at most the slot's, sqrt(N) RMS, s sqrt(n) RMS under the spread premise, or sqrt(n) max);
    # a_h . b_h - a'_h . b'_h = da_h . b_h + a'_h db_h
    c, n = factor(ctx, op), extent(ctx, over) ** 0.5
    head = least(extent(ctx, op.inputs[0].dims) ** 0.5, spread(op) * n) if any(l.sort == FEATURE for l in dot.labels) else n
    a, b = (least(head * x.size_in("rms"), n * x.size_in("max")) for x in xs)
    return OpBound(("rms", "rms"), (c * head * b, c * head * a), c * a * b, "max", keys=key_count(op, ctx))


def _attend(out, op, xs, ctx):
    # per query and head h, ||sum_k p_kh u_kh|| <= ||p_.h||_1 max_k ||u_kh|| (u: a value or its change), and
    # sum_h max_k ||u_kh||^2 <= s^2 N max_k RMS(u_k)^2 over the N features, s^2 = H at worst or the spread premise:
    # RMS at most s ||p|| RMS(u); entrywise at most ||p|| max |u|. dout = dp v + p' dv
    p, v = xs
    s = extent(ctx, op.inputs[0].dims) ** 0.5
    if heads(out):
        s = least(s, spread(op))
    mass, values = p.size_in("keys_l1"), least(s * v.size_in("rms"), v.size_in("max"))
    return OpBound(("keys_l1", "rms"), (values, s * mass), mass * values, also={"max": mass * v.size_in("max")})


def _stack(xs):
    # the entries side by side: the largest slot's norm is the larger of the two (at most their sum)
    stack, entry = (x.size_in("rms") for x in xs)
    return OpBound(("rms", "rms"), (const(1.0), const(1.0)), stack + entry,
                   also={"max": xs[0].size_in("max") + xs[1].size_in("max")})


def _mixture(op, xs, weight, ctx):
    from ..primitives.depth_read import KEY_EPS
    # h = sum_s a_s v_s, a = softmax(w . u_s), u_s = v_s / sqrt(ms(v_s) + eps): ||u_s|| <= sqrt(N), Lipschitz
    # `lipschitz.normaliser` in RMS, so |dz_s| <= sqrt(N) (|dw| + |w| RMS(dv_s) normaliser) (l2 norm of w); with a
    # fixed, h moves by at most each source's RMS change; a logit change moves it by Cov_a(dz, v), at most
    # max |dz| max_s RMS(v_s) (Popoviciu); a convex mixture's RMS is at most its sources' largest. w is measured
    # as a row (sqrt(numel) |w|, `param_geometry.ParamNorm`)
    n = (extent(ctx, op.output.dims) / extent(ctx, op.param.shape)) ** 0.5
    size = sum((x.size_in("rms") for x in xs[1:]), xs[0].size_in("rms"))
    lip = 1 + size * weight * n * normaliser(op, KEY_EPS)
    return OpBound(("rms",) * len(xs), (lip,) * len(xs), size, weight=size * n,
                   also={"max": sum((x.size_in("max") for x in xs[1:]), xs[0].size_in("max"))})


def _outer_write(xs, c):
    # per slot X' = M^T X + c w b^T: ||M^T X||_F <= ||M||_F ||X||_F and ||w b^T||_F = ||w|| ||b||, each product
    # bilinear; an entry is at most max_k sum_j |M_jk| max |X| + |c| max |w| max |b|
    stream, mixing, write, branch = xs
    r = stream.numel ** -0.5
    column = least(mixing.size_in("l1"), write.numel * mixing.size_in("max"))
    return OpBound(("rms",) * 4,
                   (mixing.l2(), r * mixing.numel ** 0.5 * stream.l2(),
                    c * r * write.numel ** 0.5 * branch.l2(), c * r * branch.numel ** 0.5 * write.l2()),
                   r * (mixing.l2() * stream.l2() + c * write.l2() * branch.l2()),
                   also={"max": column * stream.size_in("max") + c * write.size_in("max") * branch.size_in("max")})


def _combination(out, xs, weight, scale=UNIT_BOUND, norm=None):
    """Triangle and product rules for sums of inputs multiplied by scalar factors and learned diagonal maps.

    Each path contributes its absolute gain and its sensitivity to the weight in max norm. Collect repeated
    inputs before applying their radii, e.g. x + w (y - x) reads x with gain 1 + |w|.
    """
    if norm is None:
        norm = "max" if all(x.norm == "max" for x in xs) else "rms"
    gains, slopes = [const(0.)] * len(xs), [const(0.)] * len(xs)

    def visit(t, gain, slope):
        match t:
            case Input(index=i):
                gains[i] += gain
                slopes[i] += slope
            case Co(fn="add" | "sub", args=(a, b)):
                visit(a, gain, slope)
                visit(b, gain, slope)
            case Co(fn="mul", args=(a, Fac()) | (Fac(), a)):
                visit(a, gain * scale, slope * scale)
            case Co(fn="mul", args=(a, Param()) | (Param(), a)):
                visit(a, gain * weight, slope * weight + gain)
            case Co(fn="mul", args=(Co(fn="mul", args=(Fac(), Param())), a)):
                visit(a, gain * scale * weight, (slope * weight + gain) * scale)
            case _:
                raise NotImplementedError("not a diagonal linear combination")

    def total(terms, n):
        return sum(k * x.size_in(n) for k, x in zip(terms, xs))

    visit(out, UNIT_BOUND, const(0.))
    return OpBound((norm,) * len(xs), tuple(gains), total(gains, norm), norm,
                   weight=None if weight is None else total(slopes, norm),
                   also={} if weight is None else {"max": total(gains, "max")})


def _shift(op, xs, ctx):
    from ..primitives.offset import _constant
    # x + c: a shift, 1-Lipschitz in every norm; a slot of c has RMS and largest entry at most max |c|
    import torch
    if not {"value", "table_value", "buffer"} & set(op.attrs):
        return no_rule(op, "no bound derived: its fixed table is not recorded")
    x = xs[0]
    norm = x.norm if x.norm in ("rms", "max") else "rms"
    c = torch.as_tensor(_constant(op, torch.zeros((), dtype=torch.float64), ctx, whole=True)).abs().max().item()
    c = const(c) if "value" in op.attrs else const(c, f"{op.output.name}: a fixed table's entries")
    return OpBound((norm,), (const(1.0),), x.size_in(norm) + c, norm, keys=x.keys,
                   also={"max": x.size_in("max") + c})


def _scale(xterm, op, xs, ctx):
    from ..primitives.scale import _table
    k = factor(ctx, op)
    if "buffer" in op.attrs or "table_value" in op.attrs:
        # a fixed table multiplies entrywise: by at most max |t| (dividing: 1 / min |t|)
        import torch
        table = _table(op, torch.zeros((), dtype=torch.float64), ctx, whole=True).abs()
        k *= const((1 / table.min() if xterm.fn == "div" else table.max()).item(),
                   f"{op.output.name}: a fixed table's entries")
    return scaled(xs[0], k)


def _concat(join, op, xs, ctx):
    norms = {x.norm for x in xs}
    if join.out.sort != FEATURE:
        # the parts' slots side by side: a per-slot norm is the parts' largest (the change at most their sum);
        # along a pairwise tensor's keys its key sums add
        keys = None if any(x.keys is None for x in xs) else sum(x.keys for x in xs)
        if norms == {"keys_l1"}:
            return OpBound(("keys_l1",) * len(xs), (const(1.0),) * len(xs), sum(x.size for x in xs),
                           "keys_l1", keys=keys)
        norm = norms.pop() if len(norms) == 1 and "keys_l1" not in norms else "rms"
        return OpBound((norm,) * len(xs), (const(1.0),) * len(xs), largest(*(x.size_in(norm) for x in xs)), norm,
                       keys=keys, also={"max": largest(*(x.size_in("max") for x in xs))})
    if any(trailing(t) != feature_axes(t) for t in (*op.inputs, op.output)):
        return no_rule(op, "no bound derived: it joins the trailing axes, which a layout places elsewhere than "
                           "the features")
    # the parts' slots joined: ms = sum_i n_i ms_i / n, so RMS <= sum_i sqrt(n_i / n) RMS_i; entries are the parts'
    top = largest(*(x.size_in("max") for x in xs))
    if norms == {"max"}:
        return OpBound(("max",) * len(xs), (const(1.0),) * len(xs), top, "max", keys=xs[0].keys)
    n = extent(ctx, op.output.dims)
    share = [(extent(ctx, t.dims) / n) ** 0.5 for t in op.inputs]
    size = sum(s * x.size_in("rms") for s, x in zip(share, xs))
    return OpBound(("rms",) * len(xs), tuple(share), size, keys=xs[0].keys, also={"max": top})


def _pool(op, xs, weight, ctx):
    # per output channel: |sum_j p_j dv_j| <= max_j |dv_j| (p fixed), and a logit change moves it by
    # Cov_p(dz, v) <= max_j |dz_j| max_j |v_j| (Popoviciu); sum_c max_j u_j[c]^2 over the m pooled positions is at
    # most min(m, D_out) times a position's sum of squares: RMS factor sqrt(min(m, D_out) D_in / D_out). The bias
    # is measured as columns (its largest per-channel RMS over its S slots), so max |db| <= sqrt(S) times it
    d_in, d_out = extent(ctx, op.inputs[0].dims), extent(ctx, op.output.dims)
    m = extent(ctx, (op.attrs["block"],)) * (2 if op.attrs["overlap"] else 1)
    spread = (least(m, d_out) * d_in / d_out) ** 0.5
    v = xs[0]
    top = v.size_in("max")
    slots = None if weight is None else extent(ctx, op.param.shape[:1]) ** 0.5
    return OpBound(("rms", "rms"), (spread, spread * top), least(top, spread * v.size_in("rms")),
                   weight=None if weight is None else slots * top, also={"max": top})


def _selected(parts, op, xs, ctx):
    from ..primitives.route import executed_k
    _, _, sel, normalize, _, scale = parts
    members = extent(ctx, (sel.along.dim,))
    if executed_k(op, ctx) < members.value:
        return no_rule(op, "no finite bound: the top-k selection jumps where the biased scores tie")
    if normalize:
        return no_rule(op, "no finite bound: s / sum(s) is unbounded where the scores sum to 0")
    # every member selected: out = c sum_e s_e v_e, and ||sum_e s_e v_e|| <= ||s|| ||v||_F (Cauchy-Schwarz over the
    # N members): RMS at most |c| N RMS(s) RMS(v); bilinear, so each factor's change times the other's bound
    c = abs(scale.resolve(ctx)) * factor(ctx, op) * members          # |`executed_scale`| N
    s, v = (x.size_in("rms") for x in xs)
    return OpBound(("rms", "rms"), (c * v, c * s), c * s * v)


def _reduce(red, mean, op, xs, ctx):
    # |c sum_j x_j| <= c sqrt(m) ||x||_2 over the m reduced features (Cauchy-Schwarz; c = 1 / m for a mean), so
    # ms(y) <= c^2 m ms(x) n_in / n_out; an entry is at most c m max |x|
    x, m = xs[0], extent(ctx, (l.dim for l in red.over))
    c = 1 / m if mean else 1.0
    k = c * (m * extent(ctx, op.inputs[0].dims) / extent(ctx, op.output.dims)) ** 0.5
    return OpBound(("rms",), (k,), k * x.size_in("rms"), also={"max": c * m * x.size_in("max")})


def _positions(red, op, xs):
    x = xs[0]
    if red.how == "sum":
        return no_rule(op, "no bound derived: a sum's constant is its reduced position count, which the "
                           "certificate's context does not carry")
    # a mean over slots: a per-slot norm is at most the slots' largest ("keys_l1" is not per slot: a pairwise
    # input is read entrywise)
    norm = "max" if x.norm == "keys_l1" else x.norm
    also = {n: x.size_in(n) for n in ("rms", "max") if n != norm}
    return OpBound((norm,), (const(1.0),), x.size_in(norm), norm, keys=x.keys, also=also)



def _copies(op, x, ctx):
    # Equal multiplicity keeps RMS, max and key sums. Only the l1 norm counts the copies.
    copies = extent(ctx, op.output.dims) / extent(ctx, op.inputs[0].dims)
    k = {n: copies if n == "l1" else UNIT_BOUND for n in (x.norm, *x.also)}
    return OpBound((x.norm,), (k[x.norm],), k[x.norm] * x.size, x.norm, keys=x.keys,
                   also={n: k[n] * b for n, b in x.also.items()})


def _physical(out, op, x):
    if window := movement.window(out):
        source = op.inputs[0]
        fx = feature_axes(source)
        if isinstance(out.ix, Radix):
            features = tuple(l for l in out.labels if l.sort == FEATURE)
            expected = (-3, -2) if fx == (-3,) and len(features) == 2 and not any(l.packed for l in features) else None
        else:
            positions = source.physical_layout is not None and window.axis.sort == POSITION
            expected = (*(f - 1 for f in fx), -1) if positions else None
        if expected is None or feature_axes(op.output) != expected:
            return no_rule(op, "no bound derived: no layout places its windows' (feature, tap) axes")
        # A window gathers K slots of C channels (or zeros), with squared norm at most K C RMS(x)^2.
        norm = x.norm if x.norm in ("rms", "max") else "rms"
        return OpBound((norm,), (const(1.),), x.size_in(norm), norm, also={"max": x.size_in("max")})
    if isinstance(out, Move) and isinstance(out.ix, Mod):
        return scaled(x)
    shape = op.attrs["input_shape"]
    placed = shape and feature_axes(op.inputs[0]) == (1 - len(shape),)
    if total := movement.pooling(out):
        from ..primitives.spatial_pool import _may_be_empty
        if isinstance(out, Red) and out.how == "max" and _may_be_empty(op):
            return no_rule(op, "max pooling may return -inf on an all-padding window")
        if not placed:
            return no_rule(op, "no bound derived: no layout places its input's channels on the axis it pools")
        window = x.numel if isinstance(total.arg, Co) else const(math.prod(l.extent for l in total.over))
        if total.how == "max":
            # The sum of per-channel maxima of squares is bounded by both C and the window size times max slot energy.
            spread = least(window, x.numel) ** 0.5
            return OpBound(("rms",), (spread,), least(spread * x.size_in("rms"), x.size_in("max")),
                           also={"max": x.size_in("max")})
        divisor = out.args[1]
        return scaled(x, window / divisor.value if isinstance(divisor, Const) else 1.)
    if not placed:
        return no_rule(op, "no bound derived: no layout places its input's channels before the spatial axes")
    pads = [t.ix for t in walk(out) if isinstance(t, Move) and isinstance(t.ix, Aff)]
    if any(ix.axis.sort != POSITION for ix in pads):
        return no_rule(op, "no bound derived: it pads the channel axis")
    # Each slot is copied or filled with one constant.
    v = max((abs(ix.fill) for ix in pads if ix.fill and (ix.lo > 0 or ix.hi > 0)), default=0.)
    norm = x.norm if x.norm in ("rms", "max") else "rms"
    return OpBound((norm,), (const(1.),), largest(x.size_in(norm), v), norm,
                   also={"max": largest(x.size_in("max"), v)})



def _view(op, xs, ctx):
    from ..primitives.reshape import _touched
    x = xs[0]
    n_in, n_out = extent(ctx, op.inputs[0].dims), extent(ctx, op.output.dims)
    touched = _touched(op, n_in, n_out)
    order = op.attrs.get("order")
    if x.norm == "keys_l1" and order is not None and any(
            order[i] != i for i in range(len(order)) if i - len(order) not in feature_axes(op.output)):
        touched = None                            # the key axis may move: its row sums are not kept
    if touched is None:
        # entries moved across slots (or selected), or the slots permuted: each is one of the example's, so the
        # largest is kept
        return OpBound(("max",), (const(1.0),), x.size_in("max"), "max", keys=x.keys)
    same = (n_in.value, n_in.scale) == (n_out.value, n_out.scale)
    if same and (touched.value, touched.scale) == (UNIT_BOUND.value, UNIT_BOUND.scale):
        return scaled(x)                          # a slot's entries regrouped
    # an output slot holds entries of at most `touched` input slots: ms(y) <= touched n_in ms(x) / n_out
    k = (touched * n_in / n_out) ** 0.5
    return OpBound(("rms",), (k,), least(k * x.size_in("rms"), x.size_in("max")), keys=x.keys,
                   also={"max": x.size_in("max")})

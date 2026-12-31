"""Queries on a coordinate image or an input divided by its root statistic, before sizes are known."""
from __future__ import annotations

from fractions import Fraction
import math

from .. import provenance
from ..activations import ACTIVATIONS
from ..assumptions import ACT_ZEROS_IN_RANGE, FLOOR_ROWS_CHECK
from ..constants import exact_second_moment
from ..exponents import ONE
from ..primitives.base import (AT_LEAST, AT_MOST, EXACT, UNIT, Base, Premise, bounding, floor_ratio, fresh_use,
                               sign_symmetric_draw, unit_start, unknown_value)
from ..vanish import NONE, UNDECIDED, act_zero_set
from . import term as t
from .laws import matrix, radial
from .reads import interval
from .memo import fact, dependent
from .structure import activation


@fact
def shift(y):
    """The parameter entry added at each coordinate (a fixed row selector may skip some)."""
    from .rules import broadcast_parameter
    match y:
        case t.Co(fn="add", args=(t.Input(index=0) as x, b)) if (
                set(b.labels) <= set(x.labels) and broadcast_parameter(b)):
            return b
    return None


@dependent
def init_copy(op, zero):
    """The input copied at init (`GOp.passes`), from the same guarded program as the certificate. No stream jumps."""
    from .. import core
    from ..primitives import of
    from ..rulecheck_fields import token
    from .memo import term_for
    from .scalar import guarded
    if op.stream_role is not None or not op.inputs or (d := term_for(of(op), op)) is None:
        return None
    inputs = ";".join(f"x{i}" for i in range(len(op.inputs)))
    line = f"op 0 in={inputs} out=y prog={token(guarded(op, d))}"
    if op.param is not None:
        law = "zero" if zero and op.param.pretrained is None else "-"
        line += f" pname=p law={law} mapped={int(op.value_mapped)}"
    i = core.passes(line).get("y")
    return i if i is not None and i < len(op.inputs) else None


def passes_shift(op, zero):
    return zero and op.param.pretrained is None and init_copy(op, zero) == 0


def shift_limit(b, op, source, out):
    if op.param.name in out.zero:
        return source if passes_shift(op, True) else None
    if not sign_symmetric_draw(op) or op.value_mapped or not fresh_use(op):
        return None
    match b:
        case t.Ein(args=(t.Pred(pred=("=", _, ("table", index, _, _))), _)):
            if any(row < 0 for keys in index for row in keys):
                return None     # some positions miss the draw's variance
    return source


def stopped(y):
    return isinstance(y, t.Stop) and isinstance(y.arg, t.Input)


def regroup(y):
    return isinstance(y, t.Move) and isinstance(y.ix, t.Radix) and isinstance(y.args[0], t.Input)


@fact
def padded(y):
    """A zero-filled position also lacks the input variance. A pure crop does not."""
    while isinstance(y, t.Move):
        ix = y.ix
        if isinstance(ix, t.Aff) and ix.mode == "zeros" and any(
                not isinstance(n, int) or n > 0 for n in (ix.lo, ix.hi)):
            # For 0 ≤ a < b ≤ 1 both rounded endpoints are inside [0, size]; neither pad is positive.
            window = interval(ix)
            if window is None or not all(isinstance(v, (int, Fraction)) for v in window) \
                    or not 0 <= window[0] < window[1] <= 1:
                return True
        if len(y.args) != 1:
            break
        y, = y.args
    return False


def channel(y, op, inner):
    """The channel variance law along a chain of independent maps, direction projections and a last image."""
    from ..primitives import of
    if m := matrix(op, y):
        return m.channel(op, inner)
    if shift(y) is not None:
        return inner() if passes_shift(op, op.param.zero_init) else None
    if stopped(y) or (isinstance(y, t.Input) or regroup(y)) and of(op).keeps_entries(op):
        return inner()
    if activation(y):
        law = inner()
        return law if law is None or ACTIVATIONS[y.fn].preserves_values else law.mapped(op)
    if r := radial(y):
        from ..primitives.norm import not_feature_statistics
        p = op.param
        ones = p is None or not p.zero_init and p.init_law is None and unknown_value(op) is None
        if ones and None not in r.dims and not not_feature_statistics(op):
            law = inner()
            return None if law is None else law.normed(r.dims)
    return None


def limit(r, op, ins):
    """Over a growing feature group the denominator concentrates; an unknown gain can mix scales."""
    if None in r.dims:
        return None
    if r.size == ONE:
        return "steady"
    if not provenance.grows(r.dims):
        return None
    known = op.param is None or unknown_value(op) is None
    return "gaussian" if known and ins[r.source.index] == "gaussian" else "steady"


def order(y, op, orders, n):
    """Small-ball order: the certified zero set on [-8,8] for an image; a whole unfloored row has fixed length."""
    if m := matrix(op, y):
        return m.order(op, orders, n)
    if (regroup(y) and all(l.sort == t.FEATURE for l in (*y.ix.axes, *y.ix.outs))
            and tuple(l for l in y.labels if l.sort != t.FEATURE) ==
            tuple(l for l in y.args[0].labels if l.sort != t.FEATURE)):
        return orders.of(op.inputs[0], n)
    if activation(y):
        verdict = act_zero_set(y.fn)
        if verdict == UNDECIDED:
            return None
        if ACT_ZEROS_IN_RANGE not in orders.stated:
            orders.stated.append(ACT_ZEROS_IN_RANGE)
        return math.inf if verdict == NONE else orders.of(op.inputs[y.args[0].index], n)
    if r := radial(y):
        from ..primitives.norm import reduction_count
        if n >= reduction_count(op, orders.ctx) and not r.eps(orders.ctx):
            return math.inf
        return orders.of(op.inputs[r.source.index], n)
    return None


def _symmetric(x):
    """A fresh sign-symmetric parameter enters linearly, so its output is sign-symmetric."""
    from .init import dense
    from .writes import fresh
    return dense(x) is not None and fresh(x)


def base_value(y, op, bases, floored):
    if activation(y):
        i = y.args[0].index
        c = exact_second_moment(y.fn)
        if c is None or bases[i] is None or not _symmetric(op.inputs[i].producer):
            return None
        return bases[i].scaled(math.sqrt(c), factor_square=c)._replace(centred=frozenset(), mean_over=frozenset())
    r = radial(y)
    if r is None or r.centred or op.param is not None and not unit_start(op):
        return None
    entries = r.entries
    if entries is None:
        return None
    gains = [g.value for g in r.gains if isinstance(g, t.Const)]
    if any(map(callable, gains)):
        return None     # a gain set at execution has no static value
    gain = abs(math.prod(gains)) / math.sqrt(entries)
    count = Fraction(math.prod(d.base_size for d in r.dims), r.square.groups) if r.summed else Fraction(1)
    square = math.prod(Fraction(g) ** 2 for g in gains) / count
    if not floored(op):
        return Base(gain, EXACT, square=square)
    x = bases[r.source.index]
    if not provenance.count_grows(r.size) or x is None or x.side == UNIT:
        return None
    # m/(m+eps) and min(1,m/eps²) are concave. A lower bound on m alone gives only the unit cap.
    passed = Fraction(1)
    if x.side != AT_LEAST:
        if not math.isfinite(x.value):
            return None
        energy = count * (x.square if x.square is not None else Fraction(x.value) ** 2)
        floor = Fraction(r.floor) ** 2 if r.clamp else Fraction(r.against(op))
        if floor:
            passed = min(1, energy / floor) if r.clamp else energy / (energy + floor)
    return Base(gain * math.sqrt(passed), AT_MOST, gain * (1.0 if r.clamp else math.sqrt(0.5)),
                premises=frozenset({Premise(FLOOR_ROWS_CHECK, op.output.name)}), square=square * passed)


def eps_moment(r, op, ins, bases):
    """The scale and side of the statistic compared to a floor on its square or root."""
    i, entries, eps = r.source.index, r.entries, r.against(op)
    moment = ins[i] * 2 + (r.size if r.summed else ONE)
    base, n = bases[i], r.count
    if not r.centred and not r.summed and not r.clamp:
        from .moment import threshold
        if comparison := threshold(2, eps, base):
            return moment, *comparison
    if base is None:
        ratio = None
    elif r.centred and base.side == AT_LEAST and n is not None and set(r.dims) <= base.centred:
        ratio, side = floor_ratio(eps, base.scaled(math.sqrt(1 - 1 / n))), AT_LEAST
    else:
        ratio = floor_ratio(eps / (entries or 1), base)
        side = bounding(base.side, AT_MOST if r.centred else AT_LEAST if entries is None else EXACT)
    return (moment, eps / (entries or 1), UNIT) if ratio is None else (moment, ratio, side)


def _sources(value, entries=None):
    """Broadcasts repeat a row; concatenation along the mixture axis keeps its constituent rows separate."""
    sources = []
    for n in t.walk(value):
        match n:
            case t.Input(index=i):
                sources.append(i)
            case t.Move(ix=t.Bc()):
                pass
            case t.Move(ix=t.Drop(axis=a)) if a.extent == 1:
                pass
            case t.Move(ix=t.Cat(out=a)) if a == entries:
                pass
            case _:
                return ()
    return tuple(sources)


def composed_moment(out, op, ins):
    """Lower scale of every statistic, without a base estimate for accumulated or interpolated values."""
    from ..exponents import Mono, mono_min
    from . import contractions, fold, normalise
    r = normalise.row_statistic(out)
    if not r or r.summed or r.centred:
        return None
    if isinstance(out, t.Fold) and (pair := fold.residual_ports(out)) and pair[1] is not None:
        # Under UNCORRELATED_WRITES, min_c ((1-c)^2 X + c^2 B) = XB/(X+B) >= min(X,B)/2.
        state, branch = _sources(out.stream), _sources(pair[0])
        if len(state) != 1 or len(branch) != 1:
            return None
        a, b = ins[state[0]], ins[branch[0]]
        least = Mono.from_dict({axis: min(a.get(axis), b.get(axis)) for axis in a.axes | b.axes})
    elif (axis := contractions.mixture_axis(out)) in r.source.labels and (slots := _sources(r.source, axis)):
        least = mono_min(ins[i] for i in slots)
    else:
        return None
    return least * 2, r.against(op), UNIT


def instruction(definition, op, ctx):
    """Compile the width-theorem fragment. Reuse across steps is checked on the unrolled program."""
    from ..init_law import InitLaw
    from ..netsor import Combine, Identity, MatMul, Nonlin, Outside
    from ..primitives.act import lipschitz_claim
    from ..primitives.base import weight_std
    from . import fold
    from .structure import plain_sum

    name = f"{op.kind} {op.output.name!r}"
    y = None if definition is None else definition.out
    if m := matrix(op, y):
        if not op.param.group_dims:
            excluded = ((m.transposed, "a transposed use"), (m.window, "a convolution"),
                        ("embedding" in op.attrs, "an embedding lookup"),
                        (not m.whole(op), "a partial or mapped use"),
                        (ctx.init_law != InitLaw.GAUSSIAN, f"initialised with the {ctx.init_law.value} law"),
                        (op.factor is None, "scaled by a factor the engine derives"),
                        (not (m.gaussian(op) or op.param.zero_init), "not an i.i.d. draw"))
            for present, why in excluded:
                if present:
                    return Outside(f"{name} is {why}, not a fresh Gaussian matrix")
            std = weight_std(op, ctx) * ctx.factor(op)
            return MatMul(op.param.name, std, ctx.numel(m.fan), m.fan, m.out)
    elif shift(y) is not None:
        if passes_shift(op, op.param.zero_init):
            return Identity()
        reason = "randomly initialised" if sign_symmetric_draw(op) else "not certified zero"
        return Outside(f"{name}: {op.param.name!r} is {reason}")
    elif act := activation(y):
        fn = y.fn.partition("@")[0]
        claim = lipschitz_claim(fn)
        lipschitz = dict(claim.constants).get(f"lipschitz_{fn}")
        if lipschitz is None:
            return Outside(f"{name}: claim {claim.name} states no Lipschitz constant for {fn!r}")
        return Nonlin(y.fn, lipschitz, abs(float(act.numpy(0.0))), act.homogeneity_claim)
    elif isinstance(y, t.Fold):
        if y.step is y.stream and isinstance(y.stream, t.Input):
            return Identity()
        if write := fold.residual_ports(y):
            branch, weight = write
            if weight is not None:
                return Outside(f"{name}: a normalised stream update is not a sum")
            if op.factor is None:
                return Outside(f"{name}: a branch factor the engine derives, with no stated width law")
            if isinstance(y.stream, t.Input) and isinstance(branch, t.Input):
                ports = range(len(op.inputs))
                if {y.stream.index, branch.index} == set(ports) and len(ports) == 2:
                    return Combine(tuple(1.0 if i == y.stream.index else ctx.factor(op) for i in ports))
    elif plain_sum(y):
        # an input summed k times has coefficient k
        reads = [next(x.index for x in t.walk(a) if isinstance(x, t.Input)) for a in y.args]
        return Combine(tuple(float(reads.count(i)) for i in range(len(op.inputs))))
    else:
        match y:
            case t.Co(fn="mul", args=(x, t.Fac())):
                if op.factor is None:
                    return Outside(f"{name}: a factor the engine derives, with no stated width law")
                if isinstance(x, t.Input):
                    return Combine((ctx.factor(op),))
                return Outside(f"{name}: not a scalar multiple of an input")
    return Outside(f"{name}: not a NETSOR instruction at init")


@fact
def _rows(y):
    """A softmax of the input scores over keys, unmasked or with a causal prefix."""
    from .rules import softmax_parts
    parts = softmax_parts(y)
    if not parts or parts[1].sort != t.KEY:
        return False
    x, key = parts
    match x:
        case t.Co(fn="where", args=(t.Pred(pred=("<=", k, q)), scores, t.Const(value=v))) if (
                k == key and q.sort == t.POSITION and math.isinf(v) and v < 0):
            x = scores
    return isinstance(x, t.Input) and x.labels == y.labels


@dependent
def carries(op, y):
    """Score-value covariance evidence (exact carries) for Core.Overlap; the core checks paths, draw freshness and
    zero starts."""
    from .. import coordinates
    from ..overlap import Carry, Role
    from ..primitives import of
    from ..primitives.softmax import plain_rows
    from . import contractions
    from .key_sum import over_keys
    from .structure import plain_sum

    if not op.has_factor and plain_sum(y):
        return (Carry(Role.SUM),) * len(op.inputs)
    if len(op.inputs) == 2:
        match y:
            case t.Ein(args=(t.Input(index=0) as w, t.Input(index=1) as v)) if over_keys(y, w, v):
                _, query, key, *_ = w.labels
                counts = (key.count, query.count, op.output.size - op.inputs[0].size)
                return Carry(Role.WEIGHTS, counts=counts), Carry(Role.VALUES)
            case t.Co(fn="mul", args=(t.Ein(args=(t.Input(index=0) as q, t.Input(index=1) as k)) as dot, t.Fac())):
                over = contractions.summed(dot)
                if (over and q.labels[1].sort == t.POSITION and k.labels[1].sort == t.KEY
                        and q.labels[2:] == k.labels[2:] == (*dot.labels[3:], *over)
                        and dot.labels[:3] == (t.B, q.labels[1], k.labels[1])
                        and all(l.sort == t.FEATURE for l in over)):
                    axes = tuple(range(len(op.output.dims), len(op.inputs[0].dims)))
                    return Carry(Role.QUERIES, axes), Carry(Role.KEYS, axes)
    if len(op.inputs) != 1:
        return None
    x, dims = op.inputs[0], op.output.dims
    if m := matrix(op, y):
        if not m.whole(op) or not m.gaussian(op) or op.param.tied:
            return None
        if m.lookup:
            return (Carry(Role.LOOKUP),) if x.dims == m.fan else None
        prefix = len(x.dims) - len(m.fan)
        return (Carry(Role.MAP, tuple(range(prefix, len(x.dims))), tuple(range(prefix)) + (None,) * len(m.out)),)
    if stopped(y) or (act := activation(y)) and act.preserves_values:
        return (Carry(Role.SAME),)
    if _rows(y) and plain_rows(x):
        return (Carry(Role.ROWS),)
    if r := radial(y):
        if (r.square.groups != 1 or len(set(dims)) != len(dims) or not set(r.dims) <= set(dims)
                or not of(op).renormalises_output(op)):
            return None
        over = op.attrs["over"]
        layout = x.physical_layout
        executed = (dims[len(dims) - len(r.dims):] if over.axes is None
                    else None if layout is None else tuple(layout[a] for a in over.executed(len(layout))))
        if executed == r.dims:
            return (Carry(Role.NORM, tuple(map(dims.index, r.dims))),)
    if isinstance(y, t.Move) and dims == x.dims and of(op).keeps_entries(op):
        held = coordinates.source(x.name, x.dims)
        if of(op).held_coordinates(op, held) == held:
            return (Carry(Role.SAME),)
    return None

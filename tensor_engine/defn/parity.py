"""A primitive's init parity read off its term: a sum merges, a product multiplies, an odd function keeps its input's
parity, any other mixes it (matrix uses: `_matrix`; sums over a growing count: `_summed`)."""
from __future__ import annotations

from collections import Counter
from functools import reduce
from typing import NamedTuple

from .. import lineage, provenance, rules
from ..activations import ACTIVATIONS
from ..primitives.base import sign_symmetric_draw
from ..provenance import Parity, par_generic, par_merge, par_mul
from . import counts, structure, term
from .memo import term_for
from .stochastic import stored_axes

FIXED = (term.Pred, term.Const, term.Fac, term.Buf)     # leaves no source flips


class Zero(NamedTuple):
    """An exactly zero value and its expression's parity with the zeros read as constants."""
    shadow: Parity


class Drawn(NamedTuple):
    """A sign-symmetric draw of ``op``'s parameter: a source only where a product contracts over it or a second read
    (``twice``: in this term) sees its entries."""
    op: object
    reread: bool
    data: bool
    twice: bool

    @property
    def source(self) -> Parity:
        return provenance.source(self.op.param.name)


def init_parity(prim, op, xs, sweep) -> Parity:
    """The op's output parity from its inputs' ``xs``, appending the sums it records to ``sweep``."""
    defn = term_for(prim, op)
    nodes = term.walk(defn.out, bodies=False)
    paths = Counter({id(defn.out): 1})          # reads of each node in the expanded term
    for x in reversed(nodes):
        for a in term.children(x, bodies=False):
            paths[id(a)] += paths[id(x)]
    twice = sum(paths[id(x)] for x in nodes if isinstance(x, term.Param)) > 1
    output = _value(defn.out)
    values = {}
    for x in nodes:
        args = [values[id(a)] for a in term.children(x, bodies=False)]
        match x:
            case term.Input():
                v = Parity.of(xs[x.index])
            case term.Param():
                v = _param(op, twice, sweep)
            case term.Red() if x.how in ("sum", "mean"):              # a sum keeps its terms' parity
                v = _summed(prim, op, defn, x, args[0], sweep) if x is output else args[0]
            case term.Ein() if (use := _matrix_use(op, x)) is not None:
                w = next(i for i, a in enumerate(x.args) if isinstance(a, term.Param))
                v = _matrix(op, use, _parity(args[1 - w]), sweep)
            case _:
                v = _node(x, args)
        values[id(x)] = v
    return _parity(values[id(defn.out)])


def _value(t):
    """The node the output ``t`` is, up to moves and fixed factors."""
    while True:
        if isinstance(t, term.Move) and len(t.args) == 1:
            t = t.args[0]
        elif isinstance(t, term.Co) and t.fn == "mul" and _gathers(t):
            t = next(a for a in t.args if not isinstance(a, FIXED))
        else:
            return t


def _parity(v) -> Parity:
    """A value as a factor of a product or a function's argument."""
    if isinstance(v, Zero):
        return v.shadow
    if isinstance(v, Drawn):
        return v.source
    return v


def _node(x, args):
    match x:
        case term.Const():
            zero = isinstance(x.value, (int, float)) and x.value == 0
            return Zero(_parity(args[0]) if args else Parity()) if zero else Parity()
        case term.Stop() | term.Fold():
            return args[0]
        case term.Move():
            if isinstance(x.ix, term.Cat):
                return _sum(args)
            if not (isinstance(x.ix, term.Aff) and x.ix.fill != 0):
                return args[0]
            v = args[0].source if isinstance(args[0], Drawn) and not args[0].data else args[0]
            return _sum([v, Parity()])
        case term.Sel():
            return par_generic(_parity(args[0]))
        case term.Ein():
            return _product(args, _gathers(x))
        case term.Co():
            return _co(x, args)
        case term.Red() | term.Rec():           # a reduction, or a recurrence over positions: mixes its operands
            return par_generic(*map(_merged, args))
        case term.Pred() | term.Fac() | term.Buf() | term.Draw():
            return Parity()                 # fixed, or a fresh draw: independent of every source
        case term.Rec():
            return _recurrence(x, args)
    raise TypeError(f"no parity rule for term node {type(x).__name__}")


def _recurrence(x, args):
    """A recurrence's output: its step's, the state merged over the steps from zero to a fixed point."""
    state = Zero(Parity())
    while True:
        slots = {id(x.state): state} | {id(slot): a for slot, a in zip(x.at, args)}
        merged = _sum([state, _body(x.next, slots)])
        if merged == state:
            return _body(x.out, slots)
        state = merged


def _body(t, slots):
    """``t``'s value inside a recurrence's step, its slots read from ``slots``."""
    values = {}
    for y in term.walk(t, bodies=False):
        values[id(y)] = slots[id(y)] if isinstance(y, term.Slot) else _node(y, [values[id(a)] for a in
                                                                                  term.children(y, bodies=False)])
    return values[id(t)]


def _co(x, args):
    fn = x.fn.partition("@")[0]
    if fn in ("add", "sub"):
        return _sum(args)
    if fn in ("mul", "div"):
        return _product(args, _gathers(x))
    if fn == "where" and _parity(args[0]) == Parity():
        return _sum(args[1:])
    if len(args) == 1 and (fn == "neg" or fn in ACTIVATIONS and ACTIVATIONS[x.fn].odd):
        return args[0]
    if fn == "sq":
        return _product([args[0], args[0]], False)
    return par_generic(*(_merged(a) for a in args))


def _merged(v) -> Parity:
    """What a value adds to a generic function of it: a draw only where another read sees its entries."""
    if isinstance(v, Drawn):
        return v.source if v.reread and not v.data else Parity()
    return _parity(v)


def _sum(args):
    terms = [a for a in args if not isinstance(a, Zero)]
    if not terms:
        return Zero(reduce(par_merge, (a.shadow for a in args)))
    draws = [a for a in terms if isinstance(a, Drawn)]
    rest = [a for a in terms if not isinstance(a, Drawn)]
    if not rest:
        return draws[0] if len(draws) == 1 else par_generic(*map(_merged, draws))
    out = reduce(par_merge, rest)
    for d in draws:
        if d.data:
            out = par_merge(out, Parity())
        elif d.reread:
            out = par_merge(out, d.source)
        elif set(range(len(d.op.output.dims))) - set().union(*stored_axes(d.op)[1]):     # broadcast
            out = provenance.own_mixed(out)
    return out


def _gathers(x) -> bool:
    """Whether product ``x`` has one operand not `FIXED`."""
    return sum(not isinstance(a, FIXED) for a in x.args) == 1


def _product(args, gathers):
    if any(isinstance(a, Zero) for a in args):
        return Zero(reduce(par_mul, map(_parity, args), Parity()))
    if gathers and any(isinstance(a, Drawn) for a in args):
        return next(a for a in args if isinstance(a, Drawn))
    fixed = lambda a: isinstance(a, Drawn) and not a.twice and "in" not in structure.use(a.op).roles
    return reduce(par_mul, (Parity() if fixed(a) else _parity(a) for a in args), Parity())


def _param(op, twice, sweep):
    if op.param.name in sweep.out.zero:
        return Zero(Parity())
    if not sign_symmetric_draw(op):
        return Parity()
    return Drawn(op, twice or op.param.name in sweep.out.reread, sweep.data, twice)


def _summed(prim, op, defn, t, x, sweep):
    """The output's sum ``t``: an input's entries summed over a growing count are recorded (`record_sum`) with whether
    their mean is coherent; any other keeps its terms' parity, unrecorded."""
    found = {id(s): f for s, f in counts.inventory(op, defn, prim.count_dims(op))}.get(id(t))
    if found is None or not isinstance(t.arg, term.Input) or not provenance.count_grows(found.length):
        return x
    out, tensor = sweep.out, op.inputs[t.arg.index]
    anchors = [a for a in found.axes or ()
               if provenance.grows((tensor.dims[a[2]] if isinstance(a, tuple) else a.dim,))]
    if not anchors:                                 # positions alone
        mean = provenance.position_mean((tensor,), out)
        provenance.record_sum(op, out, t.arg.index, prim.count_dims(op), (mean[0] != provenance.ZERO,), ((),), mean)
        return x
    if all(isinstance(a, tuple) for a in anchors):  # else: no positional evidence, undecided
        axes = tuple(a[2] for a in anchors)
        repeated = provenance.repeated_axes(out.lineage[tensor.name], tensor, axes)
        parity = provenance.summed_parity(x, out)
        along = tuple(provenance.correlated(tensor, parity, shared, out) for shared in repeated)
        provenance.record_sum(op, out, t.arg.index, tuple(tensor.dims[k] for k in axes), along, repeated,
                              provenance.feature_mean(tensor, out))
    return provenance.own_mixed(x)


def _matrix_use(op, x):
    """The op's use if Ein ``x`` is its matrix contraction; None without a parameter or for a weight with no stored
    input side (taps, a score bias), a plain product."""
    def weighted(a):        # the weight reaches ``a`` without an earlier contraction
        return isinstance(a, term.Param) or not isinstance(a, term.Ein) and any(map(weighted, term.children(a, False)))
    if op.param is None or not any(map(weighted, x.args)):
        return None
    use = structure.use(op)
    if use.matrix and any(isinstance(a, term.Param) for a in x.args):
        return use
    if not any(slot and slot[0] == "in_dims" for slot in use.weight.slots):
        return None
    raise TypeError(f"no parity rule for {op.kind}'s product with a stored input side that is not its matrix use")


def _matrix(op, use, x, sweep):
    """W x: flipping a source flips it with x; a reused weight's history (`Sweep.fed`, `Sweep.hist`) adds the vectors
    fed to its other side."""
    p = op.param
    src = provenance.source(p.name)
    if p.name in sweep.out.zero:
        return Parity()
    transpose = use.transposed
    after = (p.name, not transpose) in sweep.hist          # x passed through the other side
    key = (p.name, transpose)
    sweep.fed.setdefault(key, []).append(op.inputs[0])     # every use: `lineage` reads what fed the other side
    sweep.hist = sweep.hist | {key}
    if provenance.kind_of(p) == "nn":
        # Z-hat^{Wx} is a leaf of W's Gaussian family: another source's own-values flip fixes it, so x's ~ keys reset
        y = par_mul(provenance.without_own(x), src)
        if after:                                          # the Z-dot term, a combination of the vectors fed
            other = sweep.fed[(p.name, not transpose)]     # to the other side
            sweep.out.zdot[op.output.name] = tuple(dict.fromkeys(t.name for t in other))
            fed = reduce(par_merge, (sweep.out.parity[t.name] for t in other))
            leaf = par_mul(provenance.without_own(fed), src)
            y = par_merge(y, provenance.zdot_parity(fed, x, leaf))
            # its mean f s^2 h is a coherent sum over the summed side: it leads where that side outgrows the other
            _matrix_sum(op, src, x, sweep)
        return y
    if provenance.grows(use.fans[0]):                       # a moment of the weight's vectors with x
        _matrix_sum(op, src, x, sweep)
        # W's flip read mixed: parities miss the diagonal W W^T leaves, so a later read through W^T must not see W odd
        y = provenance.own_mixed(par_mul(x, par_generic(src)))
    else:
        y = par_mul(x, src)
    if not after:
        return y
    # correlated with the vectors fed there, through a fixed-size sum whose sign the parities do not follow
    return par_generic(y, *(sweep.out.parity[t.name] for t in sweep.fed[(p.name, not transpose)]))


def _matrix_sum(op, src, x, sweep):
    """Records the sum over the growing summed side, coherent along an axis where the input is not odd in the weight
    and the sources each term reads apart along it (`lineage.bounded_along`)."""
    t = op.inputs[0]
    read = sweep.out.lineage[t.name]
    x = provenance.without_sources(x, sweep.out.pretrained - {op.param.name})
    grown, coherent, odd = [], [], set()
    for k in (end[2] for link in rules.summed_links(op) for end in link if end[0] == "in"):
        if not provenance.grows((t.dims[k],)):
            continue
        kept = {op.param.name} | lineage.bounded_along(read, k)
        names = provenance.odd_sources(src, {key: v for key, v in x.items()
                                             if key.removesuffix(provenance.OWN) in kept})
        grown.append(t.dims[k])
        coherent += [t.dims[k]] * (not names)
        odd.update(name.removesuffix(provenance.OWN) for name in names)
    if not grown:
        return
    reason = "; ".join([f"input odd under {', '.join(sorted(odd))} apart"] * bool(odd)
                       + [f"input shares source {op.param.name}"] * bool(coherent))
    sweep.out.contractions.append(provenance.Contraction(op.output.name, op.kind, tuple(grown), tuple(coherent),
                                                         tuple(coherent), reason))

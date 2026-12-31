"""A primitive's init parity read off its term (`Primitive.init_parity`, `provenance.init_provenance`): each node's
parity from its operands' by the parity algebra (a sum merges, a product multiplies, an odd function keeps its input's,
any other function mixes it). An exactly zero value is the identity of a sum and carries its expression's parity with
the zeros read as constants; a sign-symmetric draw of the op's parameter is a source where a product is odd in it. A
matrix use reads its weight's history (`_matrix`); a sum of an input's entries over a growing count is recorded
(`_summed`); any other sum over a growing count records nothing, so is read coherent (`undecided_sums`)."""
from __future__ import annotations

from functools import cached_property, reduce
from typing import NamedTuple

from .. import lineage, provenance, rules
from ..activations import ACTIVATIONS
from ..primitives.base import sign_symmetric_draw
from ..provenance import Parity, par_generic, par_merge, par_mul
from . import counts, structure, term
from .memo import term_for
from .stochastic import stored_axes

ODD = frozenset({"identity", "neg"})        # unary instructions odd by definition
FIXED = (term.Pred, term.Const, term.Fac, term.Buf)     # leaves no source flips


class Zero(NamedTuple):
    """An exactly zero value and its expression's parity with the zeros read as constants."""
    shadow: Parity


class Drawn(NamedTuple):
    """A sign-symmetric draw of ``op``'s parameter: a source in a product contracting over its slots (`contracted`),
    a fixed factor in any other (its flip not followed: conservative); in a sum a source only where another read sees
    its entries (`InitProvenance.reread`), else mean zero over it (one broadcast along an output axis adds one entry at
    several coordinates: `own_mixed`); under the data's flips alone one value every position shares."""
    op: object
    reread: bool
    data: bool

    @property
    def name(self) -> str:
        return self.op.param.name

    @property
    def contracted(self) -> bool:
        return "in" in structure.use(self.op).roles

    @property
    def broadcast(self) -> bool:
        return bool(set(range(len(self.op.output.dims))) - set().union(*stored_axes(self.op)[1]))


class _Reading:
    def __init__(self, prim, op, xs, sweep):
        self.prim, self.op, self.sweep = prim, op, sweep
        self.xs = [Parity.of(p) for p in xs]
        self.defn = term_for(prim, op)

    @cached_property
    def sums(self) -> dict:
        """Node id -> its `ForwardSum` (`counts.inventory`)."""
        return {id(t): s for t, s in counts.inventory(self.op, self.defn, self.prim.count_dims(self.op))}

    @cached_property
    def value(self) -> int:
        """The id of the node the output is, up to moves and fixed factors."""
        t = self.defn.out
        while True:
            if isinstance(t, term.Move) and len(t.args) == 1:
                t = t.args[0]
            elif isinstance(t, term.Co) and t.fn == "mul" and _gathers(t):
                t = next(a for a in t.args if not isinstance(a, FIXED))
            else:
                return id(t)


def init_parity(prim, op, xs, sweep) -> Parity:
    """The op's output parity from its inputs' ``xs``, appending the sums it records to ``sweep``."""
    r = _Reading(prim, op, xs, sweep)
    values = {}
    for x in term.walk(r.defn.out, bodies=False):
        values[id(x)] = _node(r, x, [values[id(a)] for a in term.children(x, bodies=False)])
    return _parity(values[id(r.defn.out)])


def _parity(v) -> Parity:
    """A value as a factor of a product or a function's argument."""
    if isinstance(v, Zero):
        return v.shadow
    if isinstance(v, Drawn):
        return provenance.source(v.name)
    return v


def _node(r, x, args):
    match x:
        case term.Input():
            return r.xs[x.index]
        case term.Param():
            return _param(r.op, r.sweep)
        case term.Const():
            zero = isinstance(x.value, (int, float)) and x.value == 0
            return Zero(_parity(args[0]) if args else Parity()) if zero else Parity()
        case term.Stop() | term.Fold():
            return args[0]
        case term.Move():
            if isinstance(x.ix, term.Cat):
                return _sum(args)
            return _sum([args[0], Parity()]) if _fills(x.ix) else args[0]
        case term.Sel():
            return par_generic(_parity(args[0]))
        case term.Red() if x.how in ("sum", "mean"):
            return _summed(r, x, args[0])
        case term.Ein():
            if (use := _matrix_use(r.op, x)) is not None:
                w = next(i for i, a in enumerate(x.args) if isinstance(a, term.Param))
                return _matrix(r.op, use, _parity(args[1 - w]), r.sweep)
            return _product(args, _gathers(x))
        case term.Co():
            return _co(x, args)
        case term.Red() | term.Rec():
            return par_generic(*map(_merged, args))
        case term.Pred() | term.Fac() | term.Buf() | term.Draw():
            return Parity()                 # fixed, or a fresh draw: independent of every source
    raise TypeError(f"no parity rule for term node {type(x).__name__}")


def _fills(ix) -> bool:
    """Whether an affine gather writes a nonzero constant (positive padding)."""
    return isinstance(ix, term.Aff) and ix.fill != 0 and any(
        not isinstance(v, int) or v > 0 for frame in ix.frames() for v in frame[:2])


def _co(x, args):
    fn = x.fn.partition("@")[0]
    if fn in ("add", "sub"):
        return _sum(args)
    if fn in ("mul", "div"):
        return _product(args, _gathers(x))
    if fn == "where" and _parity(args[0]) == Parity():
        return _sum(args[1:])
    if len(args) == 1 and (fn in ODD or fn in ACTIVATIONS and ACTIVATIONS[fn].odd):
        return args[0]
    if fn == "sq":
        return _product([args[0], args[0]], False)
    return par_generic(*(_merged(a) for a in args))


def _merged(v) -> Parity:
    """What a value adds to a generic function of it: a draw only where another read sees its entries."""
    if isinstance(v, Drawn):
        return provenance.source(v.name) if v.reread and not v.data else Parity()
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
            out = par_merge(out, provenance.source(d.name))
        elif d.broadcast:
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
    return reduce(par_mul, (Parity() if isinstance(a, Drawn) and not a.contracted else _parity(a) for a in args),
                  Parity())


def _param(op, sweep):
    if op.param.name in sweep.out.zero:
        return Zero(Parity())
    if not sign_symmetric_draw(op):
        return Parity()
    return Drawn(op, op.param.name in sweep.out.reread, sweep.data)


def _summed(r, t, x):
    """A sum keeps its terms' parity. The output's sum of an input's entries over a growing count is recorded
    (`record_sum`): along growing feature labels coherent where its entries may correlate (`provenance.correlated`: read
    one source entry at several coordinates, or a mean not derived zero), its own-values keys mixed; over positions
    alone coherent unless the entries' mean is derived zero (`provenance.position_mean`). A growing feature label with
    no positional evidence leaves it undecided."""
    found = r.sums.get(id(t))
    if (found is None or id(t) != r.value or not isinstance(t.arg, term.Input)
            or not provenance.count_grows(found.length)):
        return x
    out, tensor = r.sweep.out, r.op.inputs[t.arg.index]
    anchors = [a for a in found.axes or ()
               if provenance.grows((tensor.dims[a[2]] if isinstance(a, tuple) else a.dim,))]
    if not anchors:
        mean = provenance.position_mean((tensor,), out)
        provenance.record_sum(r.op, out, t.arg.index, r.prim.count_dims(r.op), (mean[0] != provenance.ZERO,), ((),),
                              mean)
        return x
    if all(isinstance(a, tuple) for a in anchors):
        axes = tuple(a[2] for a in anchors)
        repeated = provenance.repeated_axes(out.lineage[tensor.name], tensor, axes)
        parity = provenance.summed_parity(x, out)
        along = tuple(provenance.correlated(tensor, parity, shared, out) for shared in repeated)
        provenance.record_sum(r.op, out, t.arg.index, tuple(tensor.dims[k] for k in axes), along, repeated,
                              provenance.feature_mean(tensor, out))
    return provenance.own_mixed(x)


def _matrix_use(op, x):
    """Whether Ein ``x`` is the op's matrix contraction (`structure.ParameterUse.matrix`)."""
    if op.param is None:
        return None
    use = structure.use(op)
    return use if use.matrix and any(isinstance(a, term.Param) for a in x.args) else None


def _matrix(op, use, x, sweep):
    """W x: flipping a source flips it with x (exact); a reused weight's history (`Sweep.fed`, `Sweep.hist`) adds the
    vectors fed to its other side."""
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
        # Flipping a source flips W x with x (exact). In the limit Z-hat^{Wx} is a leaf of W's Gaussian family,
        # whose law depends on its inputs only through deterministic Gram entries: the own-values flip (key~)
        # of another source fixes every W-leaf and W's own negates them all, so x's ~ keys are reset (`source`)
        y = par_mul(provenance.without_own(x), src)
        if after:                                          # the Z-dot term, a combination of the vectors fed
            other = sweep.fed[(p.name, not transpose)]     # to the other side
            sweep.out.zdot[op.output.name] = tuple(dict.fromkeys(t.name for t in other))
            fed = reduce(par_merge, (sweep.out.parity[t.name] for t in other))
            leaf = par_mul(provenance.without_own(fed), src)
            y = par_merge(y, provenance.zdot_parity(fed, x, leaf))
            # its mean (W^T W h ∋ f s^2 h) is a coherent sum over the summed side, beside the CLT rest: it leads
            # where the summed side outgrows the other (fan ratios growing along different axes)
            _matrix_sum(op, src, x, sweep)
        return y
    if provenance.grows(use.fans[0]):                       # a moment of the weight's vectors with x
        _matrix_sum(op, src, x, sweep)
        # its input's parity kept (a sum keeps its terms', `own_mixed`); W's flip, exact but read mixed: parities
        # see a shared mean, not the diagonal W W^T leaves, so a later read through W^T must not see W odd
        y = provenance.own_mixed(par_mul(x, par_generic(src)))
    else:
        y = par_mul(x, src)                                 # columns times fixed-size inputs
    if not after:
        return y
    # after the other side: correlated with the vectors fed there (W^T tanh(W h) with h, at O(fixed side / n)^1/2),
    # through a fixed-size sum whose sign the parities do not follow: mixed
    return par_generic(y, *(sweep.out.parity[t.name] for t in sweep.fed[(p.name, not transpose)]))


def _matrix_sum(op, src, x, sweep):
    """Records the sum over the growing summed side, coherent along a summed axis where the input is not odd in the
    weight and the sources each term reads apart along it (`lineage.bounded_along`), the rest (and pretrained
    sources, which have no sign symmetry) conditioned on: x = W h has the mean f s^2 h, x = (W h)(V h) a CLT sum
    over V's rows."""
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

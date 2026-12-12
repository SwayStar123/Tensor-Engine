"""add: a + b of two activations with the same dims."""
from __future__ import annotations


from .. import provenance
from ..capture import join_scaled, leading_indices
from ..graph import Graph, Tensor
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import (first_order, AT_LEAST, EXACT, FEATURES, SHIFTS, BaseValue, Dependence, InitRows, Primitive, Sums,
                   centred_write, equal, heavier, mix, own_sum, passes, released_zeros_stated, rescaled, scaled_tail,
                   zero_write)


def _expression(a, b):
    return term.co("add", a, b)


class Add(BaseValue, InitRows, Primitive):
    kind = "add"
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.binary("add"))
    claims = rule_set.claims()
    unit_constant = False
    gradient_order = first_order
    flip_sum = True
    equivariant = True
    affine = True
    sums_operands = True

    def base_value(self, op, bases, graph):
        """A term's own beside a zero write (`zero_write`); at least an exact or lower-bounded term's beside a centred
        write (`centred_write`: E |a + b|^2 = E |a|^2 + E |b|^2); else not derived."""
        if len(op.inputs) != 2:
            return None
        for i, base in enumerate(bases):
            other = op.inputs[1 - i]
            if base is None or other.dims != op.output.dims:
                continue
            if zero_write(other):
                return base
            write = centred_write(other, op.inputs[i])
            if write is not None and base.side in (EXACT, AT_LEAST):
                return base._replace(side=AT_LEAST, lower=None, centred=base.centred & write)
        return None

    builders = ("add",)

    def defn(self, op):
        out = _expression(*pointwise.inputs(op))
        return term.Defn(out, lambda xs, w, ctx: xs[0] + xs[1])

    sums = Sums.NONE  # two operands: an O(1) sum, not an accumulation

    def exchangeable_inputs(self, op):
        return (0, 1)           # a + b = b + a

    @staticmethod
    def add(graph: Graph, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        graph._same(a, b)
        return graph._op(Add.kind, (a, b), a.dims, name or f"{a.name}+{b.name}")

    def entry_tail(self, op, tails):
        # ||a + b||_psi2 <= ||a||_psi2 + ||b||_psi2; independent along a dim only for operands with disjoint random
        # sources (`heavier`)
        return scaled_tail(op, heavier(op, *tails))

    def capture_law(self, op, laws, scales):
        return join_scaled(laws, [scales[t.name] for t in op.inputs])

    def capture_inputs(self, op, laws, scales):
        return leading_indices([scales[t.name] for t in op.inputs])

    stated = released_zeros_stated

    def rescaling(self, op):
        return rescaled(op, {0: 1, 1: 0}, equal(0, 1))

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        # claims.ADD_FORWARD's orthogonal parts, `mix`, the first step's sum_kurtosis
        return Dependence(((0, 1),), sum=True)

    def coherence_sign(self, op, own):
        # the coefficient is linear in the change; a sum fed to a trained matrix has no sign rule for x . x'
        return f"{op.output.name} feeds a trained matrix and has no sign rule" if own else None

    def own_gains(self, op):
        return own_sum()

    def invariance(self, op, out, copies):
        return [passes(out, SHIFTS | {FEATURES})] * len(op.inputs)     # a summand's shift is the sum's

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], xs[1])

    def init_rows(self, op, over, rows):
        return rows.summed([(t, rows.d.forward[t.name]) for t in op.inputs], over)

    def scalar_function(self, op):
        return ()

    def jet(self, op, xs):
        return xs[0] + xs[1]

    def predict(self, op, xs, ctx):
        return mix(xs[0], xs[1])

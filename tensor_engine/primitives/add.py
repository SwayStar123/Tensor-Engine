"""add: a + b of two activations with the same dims."""
from __future__ import annotations

from dataclasses import replace

from .. import provenance
from ..graph import Graph, Tensor
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import (first_order, FEATURES, KEPT, MASKED, NONNEGATIVE, POSITIVE, RELEASED,
                   SHIFTS, ZERO, BaseValue, Dependence, InitRows, Primitive, Sums, equal, mix, own_sum, passes, released_zeros_stated, rescaled, union_restrictions,
                   visible_keys, NONPOSITIVE, entry_ceiling, entry_floor)


def _expression(a, b):
    return term.co("add", a, b)


class Add(BaseValue, InitRows, Primitive):
    kind = "add"
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.binary("add"))
    claims = rule_set.claims()
    gradient_order = first_order
    flip_sum = True
    equivariant = True
    affine = True
    sums_operands = True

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

    def entry_floor(self, op, floors):
        # a + b >= m + 0 when one is floored at m > 0 and the other nonnegative
        if op.has_factor or None in floors:
            return None
        return POSITIVE if POSITIVE in floors else NONNEGATIVE

    def entry_ceiling(self, op, floors, ceilings):
        # a sum of nonpositive terms
        return NONPOSITIVE if not op.has_factor and all(c is not None for c in ceilings) else None

    stated = released_zeros_stated

    def hidden_after(self, op, hidden):
        return KEPT if hidden == MASKED else RELEASED       # -inf + y = -inf for a finite y; 0 + y is not 0 (stated)

    def visible_keys(self, op):
        # weights zero outside their keys sum to weights zero outside the union: as many keys as the larger part; a
        # row shows a key where any part's does only if the parts share a sign (else visible weights may cancel)
        parts = [visible_keys(t) for t in op.inputs]
        if not all(r is not None and r.hidden == ZERO for r in parts):
            return super().visible_keys(op)
        union = union_restrictions(parts, ZERO, True)
        signed = (all(entry_floor(t) in (POSITIVE, NONNEGATIVE) for t in op.inputs)
                  or all(entry_ceiling(t) == NONPOSITIVE for t in op.inputs))
        return union if signed or union.pairs is None else replace(union, empty=True)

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

    def constants(self, op, step):
        return step.constants[0] + step.constants[1]

    def scalar_function(self, op):
        return ()

    def jet(self, op, xs):
        return xs[0] + xs[1]

    def predict(self, op, xs, ctx):
        return mix(xs[0], xs[1])

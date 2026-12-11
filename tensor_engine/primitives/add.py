"""add: a + b of two activations with the same dims."""
from __future__ import annotations

from dataclasses import replace

from .. import provenance, rulelang
from ..capture import join_scaled, leading_indices
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const
from ..netsor import Combine
from ..rulelang import DX, G, X, Change, Input, claim, present
from ..index_maps import position_wise
from .base import (first_order, AT_LEAST, CARRIES, EXACT, FEATURES, KEPT, MASKED, NONNEGATIVE, POSITIVE, RELEASED,
                   SHIFTS, ZERO, BaseValue, Dependence, InitRows, Primitive, Sums, centred_write, equal, heavier,
                   mix, own_sum, passes, released_zeros_stated, rescaled, same_axes, scaled_tail, union_restrictions,
                   visible_keys, zero_write, NONPOSITIVE, entry_ceiling, entry_floor)


class Add(BaseValue, InitRows, Primitive):
    first_step_requires_lost = True
    kind = "add"
    reads_moments = True
    assumes = ()
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: both inputs get the output's gradient
    flip_sum = True

    def slot_sum(self, op):
        return True                         # x + y, each weighted by a constant
    elementwise = True
    layout_preserving = True
    equivariant = True
    affine = True
    sums_operands = True

    def keeps_entries(self, op):
        return False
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

    def axis_links(self, op):
        return same_axes(op, [0, 1])

    builders = ("add",)

    sums = Sums.NONE  # two operands: an O(1) sum, not an accumulation

    def index_map(self, op):
        return position_wise(op)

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

    def entry_floor(self, op, floors):
        # a + b >= m + 0 when one is floored at m > 0 and the other nonnegative
        if op.has_factor or None in floors:
            return None
        return POSITIVE if POSITIVE in floors else NONNEGATIVE

    def entry_ceiling(self, op, floors, ceilings):
        # a sum of nonpositive terms
        return NONPOSITIVE if not op.has_factor and all(c is not None for c in ceilings) else None

    def capture_law(self, op, laws, scales):
        return join_scaled(laws, [scales[t.name] for t in op.inputs])

    def capture_inputs(self, op, laws, scales):
        return leading_indices([scales[t.name] for t in op.inputs])

    # ----- theory --------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "add", forward=claim("ADD_FORWARD", a=X, b=Input(1)), delta=present("ADD_BOUND", a=DX, b=Change(1)),
        backward=(claim("ADD_BACKWARD", g=G), claim("ADD_BACKWARD", g=G)))
    claims = rule_set.claims()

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

    def netsor(self, op, ctx):
        return Combine((1.0, 1.0))

    def coherence_sign(self, op, own):
        # the coefficient is linear in the change; a sum fed to a trained matrix has no sign rule for x . x'
        return f"{op.output.name} feeds a trained matrix and has no sign rule" if own else None

    def own_gains(self, op):
        return own_sum()

    def invariance(self, op, out, copies):
        return [passes(out, SHIFTS | {FEATURES})] * len(op.inputs)     # a summand's shift is the sum's

    def forward_zero(self, op, z, pz):
        return all(z)

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], xs[1])

    def init_rows(self, op, over, rows):
        return rows.summed([(t, rows.d.forward[t.name]) for t in op.inputs], over)

    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        norm = xs[0].norm if xs[0].norm == xs[1].norm and xs[0].norm != "l1" else "rms"     # the triangle inequality
        return OpBound((norm, norm), (const(1.0), const(1.0)), xs[0].size_in(norm) + xs[1].size_in(norm), norm, keys=xs[0].keys)

    def constants(self, op, step):
        return step.constants[0] + step.constants[1]

    def scalar_function(self, op):
        return ()

    def jet(self, op, xs):
        return xs[0] + xs[1]

    def run(self, op, xs, w, ctx):
        return xs[0] + xs[1]

    def predict(self, op, xs, ctx):
        return mix(xs[0], xs[1])

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..along import elementwise_size, sum_rms, summand_projections, summed
        from ..step_constants import (GAUSSIAN_ROWS, StepRule, mix_uses, sum_flags, sum_kurtosis, summand_energy,
                                      summand_gradients, summand_scales)
        uses = mix_uses(sc, [(x, x.rms ** 2) for x in xs]) if sum(x.rms ** 2 for x in xs) > 0 else None
        # independent operands over the output's dims: second moments along fixed axes add (else not derived)
        parts = [(x.along, x.rms) for x in xs]
        along = summed(parts, elementwise_size(op, [a for a, _ in parts], sc.ctx))
        # Derived nonzero means add a cross term to the mean square.
        means = [None if a is None else a.mean for a, _ in parts]
        rms = sum_rms(parts) if None not in means and any(means) else None
        projections = summand_projections(parts)

        def backward(g):                                    # claims.ADD_BACKWARD
            return summand_gradients(op, g, projections, sc, op.inputs[:1], op.inputs[1:], values=xs)
        scales = summand_scales(sc.ctx, [x.name for x in op.inputs]) if any(x.random_gram for x in xs) else None
        # independent Gaussian rows of fixed variances (`sum_kurtosis`'s premise) sum to Gaussian rows
        rows = all(x.row == GAUSSIAN_ROWS for x in xs if x.rms > 0) and any(x.rms > 0 for x in xs)
        return StepRule(backward, kurt=sum_kurtosis(xs[0], xs[1]), uses=uses, structured=True, fixed_directions=True,
                        along=along, rms=rms, row=GAUSSIAN_ROWS if rows else None,
                        **summand_energy(sc, (op.inputs[:1], op.inputs[1:]), (1.0, 1.0)),
                        **sum_flags(xs, scales, sc.ctx))

    def limit(self, op, model, xs, layer, name):
        return model.tape.add(xs[0], xs[1], name)

"""Bind a contraction's forward and adjoint premises to its actual operands."""
from __future__ import annotations

from dataclasses import dataclass

from .. import measurable, provenance, rules
from ..assumptions import (CONTRACT_FORWARD_PRODUCT_LAW, RANDOM_FORWARD_INDEPENDENCE, UNCORRELATED_SUMMED_COORDINATES,
                           VANISHING_Z_DOT, Coherence)
from ..rulelang import Under
from . import contractions, normalise, structure, term
from .memo import fact


@dataclass(frozen=True)
class Product:
    over: tuple[term.Label, ...]
    left: term.Input
    right: term.Input | term.Param
    stream: term.Input | None = None

    @property
    def scores(self):
        return (any(l.sort == term.KEY and l not in self.left.labels for l in self.right.labels)
                and any(l.sort == term.POSITION and l not in self.right.labels for l in self.left.labels))

    @property
    def feature_mix(self):
        return (isinstance(self.right, term.Input) and not self.scores and bool(self.over)
                and all(l.sort == term.FEATURE for l in self.over))

    def coefficients(self):
        """For transport it is the state that supplies values; otherwise weights come first."""
        return (self.right, self.left) if self.stream is self.left else (self.left, self.right)


@fact
def product(out):
    """The output contraction, or the transport of the incoming state in a fold. A layout can pack
    matrix groups after the contraction, and its input can be a gathered window."""
    stream = None
    match out:
        case term.Fold(stream=term.Input() as stream, step=term.Co(fn="add", args=(mixed, _))):
            out = mixed
        case term.Co(fn="mul", args=(value, term.Fac())):
            out = value
    while isinstance(out, term.Move) and isinstance(out.ix, term.Radix):
        out, = out.args
    match out:
        case term.Ein(args=(a, term.Param() as weight)):
            while isinstance(a, term.Move) and len(a.args) == 1:
                a, = a.args
            if isinstance(a, term.Input):
                return Product(contractions.summed(out), a, weight)
        case term.Ein(args=(term.Input() as a, term.Input() as b)) if stream is None or stream in (a, b):
            return Product(contractions.summed(out), a, b, stream)
    return None


def certificates(out, primitive):
    """Bind existing init evidence. A value coordinate summed in dw occurs in v but not w;
    a free key also summed there has no feature-slice evidence."""
    p = product(out)
    if p is None:
        return {}
    if isinstance(p.right, term.Param):
        def independent_where_read(facts, op):
            return measurable.independent_where_read(facts, op, activation=op.inputs[p.left.index])

        return {s: independent_where_read for s in (VANISHING_Z_DOT, RANDOM_FORWARD_INDEPENDENCE)
                if primitive._rests_on(s)}
    if p.scores and primitive._rests_on(CONTRACT_FORWARD_PRODUCT_LAW):
        return {CONTRACT_FORWARD_PRODUCT_LAW: lambda facts, op: op.output.name in facts.product_laws}
    # Discharge at op scope only for a unique, init-only adjoint obligation.
    backward = primitive.rule_set.backward
    if not isinstance(backward, tuple):
        return {}
    slots = [i for i, g in enumerate(backward) if isinstance(g, Under) and g.init_only
             and UNCORRELATED_SUMMED_COORDINATES in g.stated]
    if slots != [p.left.index]:
        return {}
    w, v = p.left, p.right
    paired = any(l.sort == term.KEY and l not in w.labels for l in v.labels)
    features = [l for l in v.labels if l.sort == term.FEATURE]
    summed = tuple(i for i, l in enumerate(features) if l not in w.labels)
    return {UNCORRELATED_SUMMED_COORDINATES:
            lambda facts, op: not paired and measurable.uncorrelated_over(facts, op.inputs[v.index], summed)}


def change_coherence(out, op, trained, assumptions, zero):
    from .scan import rank_one
    name = op.output.name
    if isinstance(out, term.Rec) and rank_one(out):
        q, k = out.args[:2]
        over = q.labels[-1:]
        aligned = "dq ~ S do, dk ~ G v: built from the state the scores read"
        independent = "q and k not trained"
    else:
        p = product(out)
        if p is None or p.stream is not None:
            return None
        over, q, k = p.over, p.left, p.right
        if isinstance(k, term.Param):
            if (not op.param.is_matrix or provenance.kind_of(op.param) == "nn"
                    or not provenance.grows(structure.parameter(out).fans[0]) or op.param.name in zero):
                return None
            built = trained[op.inputs[q.index].name]
            reason = "input changes by updates whose gradient passed through W^T" if built else "input not trained"
            configured = "independent" if rules.built_share(assumptions, op) is None else "built"
            return provenance.ChangeCoherence(name, "propagation", "built" if built else "independent", configured, reason)
        if not (p.scores or p.feature_mix):
            return None
        aligned = "dq ~ sum_k dS k, dk ~ sum_q dS q" if p.scores else "dw ~ sum_r g_r x_r, dx ~ w g"
        independent = "operands not trained"
    if not provenance.grows(l.dim for l in over):
        return None
    moved = any(trained[op.inputs[i.index].name] for i in (q, k))
    derived = Coherence.ALIGNED if moved else Coherence.INDEPENDENT
    return provenance.ChangeCoherence(name, "activation_alignment", derived, rules.activation_alignment(op, assumptions),
                                      aligned if moved else independent)


def streamed(p, xs):
    """The mixed-stream formula needs fixed weight axes and unpermuted values
    with growing trailing coordinates. A pair axis is not a feature coordinate."""
    weights, values = p.coefficients()
    lead = tuple(l for l in weights.labels if l.sort != term.FEATURE)
    targets = tuple(l for l in weights.labels if l.sort == term.FEATURE and l not in p.over)
    rest = tuple(l for l in values.labels if l.sort == term.FEATURE and l not in p.over)
    w, x = xs[weights.index].along, xs[values.index].along
    return (weights.labels == lead + p.over + targets and values.labels == lead + p.over + rest
            and all(not l.dim.size.powers for l in (*p.over, *targets)) and all(l.dim.size.powers for l in rest)
            and w is not None and w.mean is not None and x is not None and x.mean is not None
            and (x.cov is not None or all(l.dim.extent == 1 for l in p.over) or bool(targets)))


def first_step_reads_along(out, xs):
    p = product(out)
    if p is not None and p.feature_mix:
        _, values = p.coefficients()
        if p.stream is not None or streamed(p, xs) and xs[values.index].along.cov is not None:
            return frozenset((values.index, l.dim.name) for l in p.over)
    return frozenset()


def unattained_inputs(out, op, claim, graph):
    from ..claims import COEFFICIENT_GRADIENT
    if claim.name == COEFFICIENT_GRADIENT.name and (p := product(out)) and p.feature_mix:
        # Only the coefficient acting on a carried state lacks attainment. The branch and
        # ordinary values use the stated alignment reading, independence at init.
        return frozenset({p.coefficients()[0].index}) if p.stream is not None else frozenset()
    if (projection := normalise.parts(out)) and claim.name == f"{projection[1]}_norm_backward":
        return frozenset() if normalise.backward_entries(projection, graph) else frozenset({projection[0].index})
    return frozenset(range(max(1, len(op.inputs))))

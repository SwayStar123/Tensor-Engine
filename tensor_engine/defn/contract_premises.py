"""Bind a contraction's forward and adjoint premises to its actual operands."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

from .. import claims, core, measurable, provenance, rules, rulelang as r
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, CONTRACT_FORWARD_PRODUCT_LAW, NONZERO_NORM_ROWS,
                           RANDOM_FORWARD_INDEPENDENCE, UNCORRELATED_SUMMED_COORDINATES, VANISHING_Z_DOT, Coherence)
from ..rulelang import Under
from . import contractions, evidence, normalise, structure, term
from .memo import fact


@dataclass(frozen=True)
class Product:
    over: tuple[term.Label, ...]
    left: term.Input
    right: term.Input | term.Param
    stream: term.Input | None = None
    write: tuple[term.Input, term.Input] | None = None
    scores: bool = False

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
    match out:
        case term.Fold(stream=term.Input() as state, step=term.Co(fn="add", args=(
                term.Ein(args=(term.Input() as a, term.Input() as b)) as mix,
                term.Co(fn="mul", args=(term.Fac(), term.Co(fn="mul", args=(
                    term.Input() as write, term.Input() as branch))))))) if state in (a, b):
            return Product(contractions.summed(mix), a, b, state, (write, branch))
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
        case term.Ein(args=(term.Input() as a, term.Input() as b)):
            ports = contractions.roles(out)
            if ports is None or ports.attends and not ports.ordered_weights(out):
                return None
            # A declared mixture binds the coefficient port even when its free side is empty.
            if ports.query is not None:
                a, b = ports.left, ports.right
            return Product(ports.over, a, b, scores=ports.scores)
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
        def product_law(facts, op):
            # Conditional source separation does not prove isotropic row moments.
            return core.available() and op.output.name in facts.product_laws

        return {CONTRACT_FORWARD_PRODUCT_LAW: product_law}
    if p.stream is not None or not isinstance(getattr(primitive, "rule_set", None), r.RuleSet):
        return {}
    uses = _uses(primitive.rule_set)
    if not uses:
        return {}

    def uncorrelated_over(facts, op):
        w, v = p.coefficients()
        value = op.inputs[v.index]
        labels = {}

        def label(l):
            return labels.setdefault(l, len(labels))

        weights = evidence.sequence(label(l) for l in w.labels)
        axes = []
        features = (l for l in v.labels if l.sort == term.FEATURE)
        positions = {l: i for i, l in enumerate(features)}
        for l in v.labels:
            i = positions.get(l)
            uncorrelated = i is not None and measurable.uncorrelated_along(facts, value, i)
            sliced = i is not None and bool(facts.sliced_along(value, i))
            axes.append(f"{label(l)} {int(i is not None)} {int(l.sort == term.KEY)} {int(uncorrelated)} {int(sliced)}")
        return evidence.proves("discharge", w.index, v.index, 0, evidence.sequence(_bound_uses(uses, op, p)), weights,
                               evidence.sequence(axes), int(value.name in facts.grown))

    return {UNCORRELATED_SUMMED_COORDINATES: uncorrelated_over}


def _coefficient(node):
    """A read that depends on the noise law of a coefficient gradient."""
    if isinstance(node, (r.Claim, r.Scale)):
        law = getattr(claims, node.name if isinstance(node, r.Claim) else node.claim, None)
        if law and COEFFICIENT_GRADIENT_INDEPENDENCE in law.rests:
            return law
    return None


def _adjoint(root):
    """Bind the value, its effective-count mean and both guards at this use."""
    if not (isinstance(root, Under) and UNCORRELATED_SUMMED_COORDINATES in root.stated
            and isinstance(root.e, Under) and root.over is not None and root.e.over is not None):
        return None
    inner = root.e
    call = inner.e.e if isinstance(inner.e, r.MaxOf) else inner.e
    if not isinstance(call, r.Claim) or call.present or not (law := _coefficient(call)):
        return None
    from .rules import coefficient_call, unify
    args = dict(call.args)
    noise, count = args.get("noise"), args.get("count")
    if not isinstance(noise, r.Input) or count is None:
        return None
    expected = coefficient_call(r.G, noise, count, args.get("factor"))
    reference = getattr(claims, expected.name)
    if (law.terms != reference.terms or law.counts != reference.counts or law.bounds != reference.bounds
            or unify(call, replace(expected, name=call.name)) is None):
        return None
    aligned = COEFFICIENT_GRADIENT_INDEPENDENCE in inner.stated and not inner.init_only
    return call, law, noise.index, aligned


@cache
def _uses(program, *, attainment=False):
    """All occurrences, including nested reads at any result. Zero denotes unbound scope.
    A shared subtree need only invalidate the certificate once."""
    uses, pending, seen = [], [], set()
    for direction, roots in program.roots():
        for i, root in enumerate(roots):
            bound = _adjoint(root) if direction == "backward" else None
            if bound is None:
                pending.append(root)
                continue
            call, law, noise, aligned = bound
            if not attainment or law.unattained:
                # Preserve expression identity across the claim and both guards.
                counts = {}
                refs = [counts.setdefault(id(x), len(counts)) for x in
                        (dict(call.args)["count"], root.over, root.e.over)]
                wire = f"1 {i} {noise} {int(root.init_only)} {int(aligned)} " + " ".join(map(str, refs))
                uses.append((wire, dict(call.args)["count"]))
            pending.extend(r.children(call))
            pending.extend((root.over, root.e.over))
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if (isinstance(node, Under) and UNCORRELATED_SUMMED_COORDINATES in node.stated
                or _coefficient(node)):
            uses.append(("0", None))
        pending.extend(r.children(node))
    return tuple(uses)


def _bound_uses(uses, op, product):
    """The two guards sharing a reference is not enough: it must count the actual reduced axes."""
    weights, values = product.coefficients()
    labels = set(values.labels) - set(weights.labels)
    for wire, count in uses:
        yield wire if count is not None and contractions.count_matches(op, count, labels) else "0"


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


def first_step_reads_along(out, xs, rule):
    """Only the value covariance actually consumed by the returned first-step rule."""
    p = product(out)
    if p is not None and p.feature_mix:
        _, values = p.coefficients()
        receipt = rule.mixed_values
        if receipt is not None and evidence.proves("consumed", id(xs[values.index]), id(receipt),
                                                    int(receipt.along.cov is not None)):
            return frozenset((values.index, l.dim.name) for l in p.over)
    return frozenset()


def unattained_inputs(primitive, out, op, claim, graph):
    if (claim.unattained and COEFFICIENT_GRADIENT_INDEPENDENCE in claim.rests
            and (p := product(out)) and p.feature_mix
            and isinstance(getattr(primitive, "rule_set", None), r.RuleSet)):
        uses = evidence.sequence(_bound_uses(_uses(primitive.rule_set, attainment=True), op, p))
        w, v = p.coefficients()
        edges = [f"{w.index} {v.index} {int(p.stream is not None)}"]
        if p.write is not None:
            write, branch = p.write
            edges.append(f"{write.index} {branch.index} 0")
        return frozenset(i for i in range(len(op.inputs))
                         if not evidence.proves("covered", evidence.sequence(edges), uses, i))

    # The selected backward reading needs room in the actual statistic, including any centring.
    if (claim.unattained and NONZERO_NORM_ROWS in claim.rests and (projection := normalise.parts(out))
            and normalise.matches(None, projection)):
        return frozenset() if normalise.backward_entries(projection, graph) else frozenset({projection[0].index})
    return frozenset(range(max(1, len(op.inputs))))

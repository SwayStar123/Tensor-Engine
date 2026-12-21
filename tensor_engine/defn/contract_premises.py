"""Bind a contraction's forward and adjoint premises to its actual operands."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import cache

from .. import core, measurable, provenance, rules, rulelang as r
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, CONTRACT_FORWARD_PRODUCT_LAW, NONZERO_NORM_ROWS,
                           RANDOM_FORWARD_INDEPENDENCE, UNCORRELATED_SUMMED_COORDINATES, VANISHING_Z_DOT, Coherence)
from ..rulelang import Under, semantics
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
    factor: r.Expr | None = None

    @property
    def feature_mix(self):
        return (isinstance(self.right, term.Input) and not self.scores and bool(self.over)
                and all(l.sort == term.FEATURE for l in self.over))

    def coefficients(self):
        """For transport it is the state that supplies values; otherwise weights come first."""
        return (self.right, self.left) if self.stream is self.left else (self.left, self.right)


def _factors(node, capacity):
    """Expose a bounded product independent of association. A larger product needs another law."""
    pending, factors = [node], []
    while pending and len(pending) + len(factors) <= capacity:
        x = pending.pop()
        if isinstance(x, term.Co) and x.fn == "mul" and x.attr is None:
            pending.extend(reversed(x.args))
        else:
            factors.append(x)
    return () if pending else tuple(factors)


def _fold_edges(fold):
    """Transport reads the state. The coefficient of the separate write indexes the new coordinates."""
    state, step = fold.stream, fold.step
    if not isinstance(state, term.Input) or not isinstance(step, term.Co) or step.fn != "add":
        return None
    transports = [x for x in step.args if isinstance(x, term.Ein) and state in x.args]
    if len(transports) != 1 or len(step.args) != 2:
        return None
    mix, = transports
    if len(mix.args) != 2 or not all(isinstance(x, term.Input) for x in mix.args):
        return None
    addend, = (x for x in step.args if x is not mix)
    factors = _factors(addend, 3)
    inputs = [x for x in factors if isinstance(x, term.Input)]
    targets = set(mix.labels) - set(state.labels)
    if (not targets or len(inputs) != 2 or not any(isinstance(x, term.Fac) for x in factors)
            or set(mix.labels) != set(step.labels) or set(addend.labels) != set(step.labels)):
        return None
    weights = [x for x in inputs if targets <= set(x.labels)]
    values = [x for x in inputs if targets.isdisjoint(x.labels)]
    if len(weights) != 1 or len(values) != 1:
        return None
    return Product(contractions.summed(mix), *mix.args, state, (weights[0], values[0]), factor=r.ONE_)


@fact
def product(out):
    """Bind the same incidence relation for lowering, evidence and attainment."""
    if isinstance(out, term.Fold):
        return _fold_edges(out)
    factors = _factors(out, 2)
    if not factors:
        return None
    tensors = [x for x in factors if not isinstance(x, term.Fac)]
    if len(tensors) != 1:
        return None
    factor = r.K if len(factors) != len(tensors) else None
    out, = tensors
    while isinstance(out, term.Move) and isinstance(out.ix, term.Radix):
        out, = out.args
    if not isinstance(out, term.Ein) or len(out.args) != 2:
        return None
    ports = contractions.roles(out)
    if ports is None or ports.attends and not ports.row_action():
        return None
    a, b = ports.left, ports.right
    if isinstance(b, term.Param):
        while isinstance(a, term.Move) and len(a.args) == 1:
            a, = a.args
    if isinstance(a, term.Input) and isinstance(b, (term.Param, term.Input)):
        return Product(ports.over, a, b, scores=ports.scores, factor=factor)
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
    uses = _uses(primitive.rule_set, p)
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
        law = semantics.declaration(node)
        if law and COEFFICIENT_GRADIENT_INDEPENDENCE in law.rests:
            return law
    return None


def _instance(actual, required, *, count=None):
    """Two independent postorder DAGs. Only atomic symbols share a namespace.
    The core checks every child index, argument, guard, count and law, not an occurrence flag.
    """
    from .ein import Application, Common, Count, projection

    symbols = {}

    def symbol(x):
        return symbols.setdefault((type(x), x), len(symbols))

    def law(c):
        return symbol(None if c is None else replace(c, name="", used_by=""))

    def program(root, variable):
        rows = {}

        @cache
        def emit(node):
            # Empty instruction: the count variable whose definition travels on this Read.
            if variable(node):
                return rows.setdefault((), len(rows))
            tag = type(node)
            if tag in (r.Claim, Application):
                c = node.law if tag is Application else semantics.declaration(node)
                header, children = (symbol(r.Claim), law(c), symbol(node.present)), (node.args,)
            elif tag in (r.Scale, Common):
                c, term_index, variable, arg = projection(node)
                header, children = (symbol(r.Scale), law(c), symbol(term_index), symbol(variable)), (arg,)
            elif isinstance(node, (r.Expr, r.Cond, r.Str)):
                header, children = (symbol(tag),), tuple(getattr(node, f.name) for f in fields(node))
            elif tag is tuple:
                header, children = (symbol(tag),), node
            else:
                header, children = (symbol(tag), symbol(node)), ()
            row = (*header, *(emit(child) for child in children))
            return rows.setdefault(row, len(rows))

        emit(root)
        return evidence.sequence(evidence.sequence(row) for row in rows)

    return (program(actual, lambda x: count is not None and x is count) + " "
            + program(required, lambda x: isinstance(x, Count)))


def _occurrences(root):
    """All scoped reads in a result; the complete enclosing program goes to the checker."""
    stack, seen = [root], set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(r.children(node))


def _uses(program, p, query=None):
    """Bind occurrences to candidate edges without privileging a guard nesting or claim spelling."""
    from .ein import Count, coefficient_sum
    w, v = p.coefficients()
    edges = {w.index: (w, v, p.factor)}
    if p.write is not None:
        write, branch = p.write
        edges[write.index] = write, branch, r.K
    uses = []
    for direction, roots in program.roots():
        for i, root in enumerate(roots):
            guards, readings, inputs = [], [], set()
            for node in _occurrences(root):
                if isinstance(node, Under) and UNCORRELATED_SUMMED_COORDINATES in node.stated:
                    guards.append(node.over)
                if isinstance(node, r.Input):
                    inputs.add(node.index)
                if (law := _coefficient(node)) is not None:
                    readings.append(law)
            if not guards and not readings:
                continue
            if (direction != "backward" or i not in edges or len(guards) != 1
                    or len(readings) != 1 or len(inputs) != 1 or guards[0] is None):
                return (None,)
            weights, value, factor = edges[i]
            expected = coefficient_sum(r.G, r.Input(value.index), factor, Count(value.index, ()),
                                       collapse=p.stream is not None)
            # A different obligation cannot inherit a matching occurrence's exemption.
            if query is not None:
                root = (root, replace(query, name="", used_by=""))
                expected = (expected, replace(readings[0], name="", used_by=""))
            uses.append((i, next(iter(inputs)), guards[0], value.labels, weights.labels, root, expected))
    return tuple(uses)


def _bound_uses(uses, op, p):
    for use in uses:
        if use is None:
            yield "0"
            continue
        result, noise, count, source, target, root, expected = use
        block = contractions.count_program(op, count, p, target, source)
        if block is None:
            yield "0"
            continue
        code, weights, values = block
        instance = _instance(root, expected, count=count)
        yield " ".join(map(str, (1, result, noise, instance, code, values, weights)))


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


def _projection_binding(rule, op, source, claim):
    """Bind the whole guarded gradient of this statistic, including the sole input and active law."""
    from .ein import apply
    nominal = normalise.gradient(r.Input(source.index), r.G, apply)
    active = nominal
    while isinstance(active, r.If):
        active = active.then if semantics.condition(active.cond, op) else active.orelse
    required = (normalise.through_floor(nominal),)
    return evidence.proves("conforms", _instance((rule.backward, claim), (required, active.law)))


def unattained_inputs(primitive, out, op, claim, graph):
    if (claim.unattained and COEFFICIENT_GRADIENT_INDEPENDENCE in claim.rests
            and (p := product(out)) and p.feature_mix
            and isinstance(getattr(primitive, "rule_set", None), r.RuleSet)):
        uses = evidence.sequence(_bound_uses(_uses(primitive.rule_set, p, claim), op, p))
        w, v = p.coefficients()
        edges = [f"{w.index} {v.index} {int(p.stream is not None)}"]
        if p.write is not None:
            write, branch = p.write
            edges.append(f"{write.index} {branch.index} 0")
        return frozenset(i for i in range(len(op.inputs))
                         if not evidence.proves("covered", evidence.sequence(edges), uses, i))

    # The selected backward reading needs room in the actual statistic, including any centring.
    if (claim.unattained and NONZERO_NORM_ROWS in claim.rests and (projection := normalise.parts(out))
            and normalise.applies(op, projection)
            and _projection_binding(primitive.rule_set, op, projection[0], claim)):
        return frozenset() if normalise.backward_entries(projection, graph) else frozenset({projection[0].index})
    return frozenset(range(max(1, len(op.inputs))))

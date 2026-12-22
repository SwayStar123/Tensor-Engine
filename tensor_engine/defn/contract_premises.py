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
    writes: tuple[Product, ...] = ()
    scores: bool = False
    factor: r.Expr | None = None

    @property
    def feature_mix(self):
        return (isinstance(self.right, term.Input) and not self.scores and bool(self.over)
                and all(l.sort == term.FEATURE for l in self.over))

    def coefficients(self):
        """For transport it is the state that supplies values; otherwise use the incidence order."""
        return (self.right, self.left) if self.stream is self.left else (self.left, self.right)

    def edges(self):
        for action in (self, *self.writes):
            w, v = action.coefficients()
            yield w, v, action.factor, action.stream is not None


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


def _bilinear(out, *, broadcast=False):
    """The two factors of an action, optionally scaled. An outer product binds no labels."""
    factors = _factors(out, 3)
    tensors = [x for x in factors if not isinstance(x, term.Fac)]
    if not tensors or len(factors) - len(tensors) > 1:
        return None
    scale = r.K if len(factors) > len(tensors) else None
    if len(tensors) == 1:
        dot, = tensors
        while isinstance(dot, term.Move) and isinstance(dot.ix, term.Radix):
            dot, = dot.args
        if not isinstance(dot, term.Ein) or len(dot.args) != 2:
            return None
    elif broadcast and len(tensors) == 2 and set(out.labels) == set().union(*(x.labels for x in tensors)):
        dot = term.ein(out.labels, *tensors)
    else:
        return None
    ports = contractions.roles(dot)
    if ports is None or ports.attends and not ports.row_action():
        return None
    a, b = ports.left, ports.right
    if isinstance(b, term.Param):
        while isinstance(a, term.Move) and len(a.args) == 1:
            a, = a.args
    if isinstance(a, term.Input) and isinstance(b, (term.Param, term.Input)):
        return Product(ports.over, a, b, scores=ports.scores, factor=scale)
    return None


def _fold_edges(fold):
    """Transpose a sum of bilinear maps independently at each distinct input.
    Repeated uses, incomplete summands or more than one state edge need a joint law.
    """
    state = fold.stream
    if not isinstance(state, term.Input):
        return None
    pending, seen, writes = [fold.step], set(), []
    transport = None
    while pending:
        node = pending.pop()
        if node in seen or node.labels != fold.step.labels:
            return None
        seen.add(node)
        if isinstance(node, term.Co) and node.fn == "add" and node.attr is None:
            pending.extend(node.args)
            continue
        action = _bilinear(node, broadcast=True)
        if action is None or not isinstance(action.right, term.Input):
            return None
        if action.factor is None:
            action = replace(action, factor=r.ONE_)
        if state in (action.left, action.right):
            if transport is not None:
                return None
            transport = replace(action, stream=state)
        else:
            writes.append(action)
    if transport is None or transport.right is transport.left:
        return None
    uses = [x.index for a in (transport, *writes) for x in (a.left, a.right)]
    if len(uses) != len(set(uses)):
        return None
    return replace(transport, writes=tuple(writes))


@fact
def product(out):
    """Bind the same incidence relation for lowering, evidence and attainment."""
    return _fold_edges(out) if isinstance(out, term.Fold) else _bilinear(out)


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
        return evidence.proves("discharge", w.index, v.index, 0, evidence.sequence(_bound_uses(uses, op, p, labels)), weights,
                               evidence.sequence(axes), int(value.name in facts.grown))

    return {UNCORRELATED_SUMMED_COORDINATES: uncorrelated_over}


def _coefficient(node):
    """A read that depends on the noise law of a coefficient gradient."""
    if isinstance(node, (r.Claim, r.Scale)):
        law = semantics.declaration(node)
        if law and COEFFICIENT_GRADIENT_INDEPENDENCE in law.rests:
            return law
    return None


def _instance(actual, required, *, query, count=None, guards=None):
    """Two independent postorder DAGs. Only atomic symbols share a namespace.
    The core checks every child index, argument, guard, count and law, not an occurrence flag.
    """
    from .ein import Application, Common, Count, projection

    symbols = {}

    def symbol(x):
        return symbols.setdefault((type(x), x), len(symbols))

    def law(c):
        return symbol(None if c is None else replace(c, name="", used_by=""))

    def program(root, variable, valuation):
        rows = {}

        @cache
        def emit(node):
            tag = type(node)
            if variable(node):
                row = "count"
            elif tag is r.Input:
                row = f"input {node.index}"
            elif tag in (r.Claim, Application):
                c = node.law if tag is Application else semantics.declaration(node)
                names = evidence.sequence(symbol(k) for k, _ in node.args)
                args = evidence.sequence(emit(x) for _, x in node.args)
                row = f"call {law(c)} {int(node.present)} {names} {args}"
            elif tag is r.If and valuation is not None:
                choice = valuation(node.cond)
                flag = "0" if choice is None else f"1 {int(choice)}"
                row = f"branch {emit(node.cond)} {flag} {emit(node.then)} {emit(node.orelse)}"
            elif tag is r.Sum and node.parts:
                first, *rest = map(emit, node.parts)
                row = f"add {first} {evidence.sequence(rest)}"
            elif tag is Under:
                premises = evidence.sequence(map(symbol, node.stated))
                row = f"scope {int(node.init_only)} {premises} {emit(node.e)} {emit(node.over)}"
            elif tag is r.MaxOf:
                row = f"max {emit(node.e)}"
            else:
                if tag in (r.Scale, Common):
                    c, index, component, arg = projection(node)
                    header, children = (symbol(r.Scale), law(c), symbol(index), symbol(component)), (arg,)
                elif isinstance(node, (r.Expr, r.Cond, r.Str)):
                    header, children = (symbol(tag),), tuple(getattr(node, f.name) for f in fields(node))
                elif tag is tuple:
                    header, children = (symbol(tag),), node
                else:
                    header, children = (symbol(tag), symbol(node)), ()
                row = f"other {evidence.sequence(header)} {evidence.sequence(map(emit, children))}"
            return rows.setdefault(row, len(rows))

        emit(root)
        return evidence.sequence(rows)

    executed, expected = guards or (None, None)
    pair = (program(actual, lambda x: count is not None and x is count, executed) + " "
            + program(required, lambda x: isinstance(x, Count), expected))
    if guards is not None:
        return pair, law(query)
    return pair, (law(query), symbol(UNCORRELATED_SUMMED_COORDINATES), symbol(COEFFICIENT_GRADIENT_INDEPENDENCE))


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
    edges = {w.index: (w, v, factor) for w, v, factor, _ in p.edges()}
    uses = []
    for direction, roots in program.roots():
        for i, root in enumerate(roots):
            guards, readings, inputs = [], [], set()
            collapse = False
            for node in _occurrences(root):
                if isinstance(node, r.MaxOf):
                    collapse = True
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
                                       collapse=collapse)
            uses.append((i, next(iter(inputs)), guards[0], value.labels, weights.labels,
                         root, expected, readings[0] if query is None else query))
    return tuple(uses)


def _bound_uses(uses, op, p, labels=None):
    for use in uses:
        if use is None:
            yield "0"
            continue
        result, noise, count, source, target, root, expected, query = use
        block = contractions.count_program(op, count, p, target, source, labels)
        if block is None:
            yield "0"
            continue
        code, weights, values = block
        instance, obligations = _instance(root, expected, count=count, query=query)
        yield " ".join(map(str, (1, result, noise, instance, code, values, weights, *obligations)))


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


def _projection_binding(rule, projection, claim, op):
    """Match actual static choices to the statistic; dynamic guards must preserve the read in both arms."""
    from .ein import apply
    from ..rulelang.vocabulary import STRS, StringAttribute
    if not isinstance(rule.backward, tuple) or len(rule.backward) != 1:
        return False
    source, variant, *_ = projection
    nominal = normalise.gradient(r.Input(source.index), r.G, apply)

    def executed(cond):
        if (isinstance(cond, r.StrIn) and isinstance(cond.s, r.Str)
                and type(STRS.get(cond.s.name)) is StringAttribute):
            return semantics.condition(cond, op)

    def expected(cond):
        if isinstance(cond, r.StrIn):
            return variant in cond.values

    actual, = rule.backward
    wire, law = _instance(actual, normalise.through_floor(nominal), query=claim, guards=(executed, expected))
    return evidence.proves("active", wire, law)


def unattained_inputs(primitive, out, op, claim, graph):
    if (claim.unattained and COEFFICIENT_GRADIENT_INDEPENDENCE in claim.rests
            and (p := product(out)) and p.feature_mix
            and isinstance(getattr(primitive, "rule_set", None), r.RuleSet)):
        uses = evidence.sequence(_bound_uses(_uses(primitive.rule_set, p, claim), op, p))
        edges = [f"{w.index} {v.index} {int(carried)}" for w, v, _, carried in p.edges()]
        return frozenset(i for i in range(len(op.inputs))
                         if not evidence.proves("covered", evidence.sequence(edges), uses, i))

    # The selected backward reading needs room in the actual statistic, including any centring.
    if (claim.unattained and NONZERO_NORM_ROWS in claim.rests and (projection := normalise.parts(out))
            and normalise.applies(op, projection)
            and isinstance(getattr(primitive, "rule_set", None), r.RuleSet)
            and _projection_binding(primitive.rule_set, projection, claim, op)):
        return frozenset() if normalise.backward_entries(projection, graph) else frozenset({projection[0].index})
    return frozenset(range(max(1, len(op.inputs))))

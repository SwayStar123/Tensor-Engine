"""Exponent rules for visibility, prefix triangles and normalized rows."""
from .. import provenance
from ..assumptions import (BALANCED_EXPOSURE, SPREAD_ATTENTION, UNCORRELATED_COPY_GRADIENTS,
                           Decided, Decision)
from ..exponents import ONE
from ..graph import Dim
from ..rulelang import (BOUNDED_CHANGE, NOTHING, ONE_, UPDATE, Absent, Cat, Do, If, Regime, Require,
                        Str, StrIn, Sum, Var, broadcast_pick, claim, present)
from . import contractions, term
from .program import Reading, require
from .rules import Transfer, summary


def _selection_readers(scores, readers, roots):
    """Follow all paths from the scores to their first weighted sum."""
    from ..primitives import of

    pending, seen, sums = [(scores, False)], set(), []
    while pending:
        t, weights = pending.pop()
        if (t, weights) in seen:
            continue
        seen.add((t, weights))
        consumers = readers.get(t, ())
        if t in roots or not consumers:
            return (), f"{t.name} reaches an output or has no reader before a weighted sum"
        for op in consumers:
            read = of(op).convex_read(op, t, weights)
            if read is None:
                return (), (f"{op.output.name} ({op.kind}) reads {t.name} outside a convex-combination path "
                            "with a guaranteed finite slot")
            for count in read.key_counts:
                if count is None:
                    return (), f"{op.output.name}: visible key count not derived"
                if count != ONE:
                    return (), f"{op.output.name}: attended key count {count} is not fixed"
            if read.values is not None:
                sums.append((op.output, read.values))
            else:
                pending.append((op.output, read.weights))
    return sums, None


def _mask_stated(self, op, assumptions=None):
    from ..primitives.keymask import hidden_diagonal
    if op.attrs["mode"] == "topk":
        return self.assumes                 # both are about the top-k selection
    # its maps' law and its input's Gram magnitude (`overlap.gram`) are stated, not derived
    return (provenance.GRAM_ACROSS_POSITIONS,) if hidden_diagonal(op) is not None else ()

def _mask_post(self, op, d, readers):
    from ..primitives.keymask import RESELECTION_UPPER_BOUND, RESELECTION_VALUE_SCALE
    if op.attrs["mode"] != "topk":
        return ()

    def failed(reason):
        return (Decided(RESELECTION_UPPER_BOUND.name, Decision.FAILED, f"{op.output.name}: {reason}"),)

    count = op.attrs["count"]
    if isinstance(count, Dim) and count.size != ONE:
        return failed(f"top-k count {count.size} is not fixed")
    if op.attrs["keys"] != ONE:
        return failed(f"top-k declared key count {op.attrs['keys']} is not fixed")
    roots = set(d.graph.loss_inputs + d.graph.return_inputs)
    sums, reason = _selection_readers(op.output, readers, roots)
    if reason is not None:
        return failed(reason)
    if not d.settled:
        return failed("held change not derived because the derivation is unsettled")

    for output, values in sums:
        held, scale = d.delta.get(output.name), d.trained(values.name)
        if held is None:
            return failed(f"{output.name}: no held change to cover the values' scale {scale}")
        if not scale.le(held):
            return failed(f"{output.name}: held change {held} falls below the values' scale {scale} on some ray")

    from ..claims import CONVEX_COMBINATION_DIAMETER      # cited in the reason, read by no rule
    sources = provenance.upstream_sources(d.graph, op.inputs[1])
    dependent = [output.name for output, values in sums if sources & provenance.upstream_sources(d.graph, values)]
    outputs = ", ".join(output.name for output, _ in sums)
    reason = (f"{op.output.name} at {outputs}: convex combinations over fixed key counts and a held change "
              "reaching the values' scale. "
              f"{CONVEX_COMBINATION_DIAMETER.name} bounds the re-selection by the value diameter.")
    decision = Decided(RESELECTION_UPPER_BOUND.name, Decision.DERIVED, reason + (
        f" The premise '{RESELECTION_VALUE_SCALE.name}' is stated at {', '.join(dependent)}." if dependent else
        " The selector and values have disjoint upstream sources: distinct graph inputs read as independent "
        "(the data law's assumption)."))
    return (decision, RESELECTION_VALUE_SCALE) if dependent else (decision,)


def restrict(x):
    from ..primitives.keymask import SELECTION_FIXED
    hidden = Var("hidden_diagonal")
    value = If(Absent(hidden), claim("KEYMASK_RESTRICTION", x=x.value),
               claim("KEYMASK_HIDDEN_DIAGONAL", x=x.value, overlap=hidden))
    return Transfer(value, present("KEYMASK_RESTRICTION", x=x.change),
                    lambda g: x.pull(claim("KEYMASK_RESTRICTION", x=g)), (SELECTION_FIXED, BALANCED_EXPOSURE),
                    stated=_mask_stated, post=_mask_post)


def _picked(condition, key):
    """Either finite selected entries, or all the slots of their complete groups."""
    choice, block = condition, None
    if isinstance(condition, term.Move):
        match condition:
            case term.Move(args=(term.Move(ix=term.Radix(axes=(group, slot), outs=(flat,), extents=("infer",)),
                    args=(term.Move(ix=term.Bc(axis=copy, extent=block), args=(choice,)) as repeated,)) as packed,)):
                if (not isinstance(block, Dim) or condition.ix != term.Aff(flat, key, hi=("mod", key, block))
                        or copy != slot or slot.extent != block or group.extent != ("floordiv", key, block)
                        or choice.labels[2:3] != (group,) or repeated.labels != (*choice.labels[:3], slot, *choice.labels[3:])
                        or packed.labels != (*choice.labels[:2], flat, *choice.labels[3:])):
                    return None
            case _:
                return None
    if (isinstance(choice, term.Sel) and choice.finite and choice.arg.labels == choice.labels
            and choice.labels[2:3] == (choice.along,) and choice.along.sort == term.KEY
            and (block is not None or choice.along == key)):
        return choice.arg, choice.executed_k, block
    return None


def visibility(t):
    """The operands, predicate and extents of the visible entries of a score row."""
    match t.args:
        case (visible, scores, term.Const(labels=(), value=value)) if (
                contractions.masked(value) and t.labels == scores.labels and len(t.labels) >= 3):
            pass
        case _:
            return None
    query, key = t.labels[1:3]
    if (query.sort, key.sort) != (term.POSITION, term.KEY):
        return None
    inputs = (scores,)
    match visible:
        case term.Pred(pred=("and", ("<=", a, b), ("<", c, ("add", d, count)))) if (
                (a, b, c, d) == (key, query, query, key)):
            mode, block = "window", None
        case term.Pred(pred=("<", a, ("floordiv", b, block))) if (a, b) == (key, query):
            mode, count = "blocks", None
        case _:
            picked = _picked(visible, key)
            if not picked:
                return None
            selector, count, block = picked
            require(visible.labels == scores.labels[:len(visible.labels)] and selector.labels[:2] == scores.labels[:2]
                    and selector.labels[3:] == visible.labels[3:], t, "aligned selector rows and score keys")
            inputs, mode = (scores, selector), "topk"
    return inputs, mode, count, block


def restriction(t, visit):
    parts = visibility(t)
    if not parts:
        return None
    inputs, mode, count, block = parts
    query, key = t.labels[1:3]

    def applies(op):
        attrs = op.attrs
        return (attrs["mode"] == mode and attrs["block"] == block and (mode == "blocks" or attrs["count"] == count)
                and attrs["keys"] == key.count and attrs["queries"] == query.count)

    def build(g, name, factor, s, *selector):
        return g.keymask(s, name, mode, count=count, block=block, selector=selector[0] if selector else None)
    return Reading(t, tuple(map(visit, inputs)), build, summary(restrict, 1), domain=applies)


def with_sink(x):
    """The extra logit changes all the returned weights by minus their product with its own weight."""
    from ..primitives.sink_softmax import WEIGHT
    from ..primitives.softmax import VISIBLE
    value = Do(Regime(0, "input"), Do(Regime(None, "sink logit"), claim("SINK_SOFTMAX_NORMALISATION", keys=VISIBLE)))
    change = Cat(Do(Require(x.change, BOUNDED_CHANGE), present("BLOCK_SOFTMAX_DERIVATIVE", v=x.change, size=VISIBLE)),
                 Do(Require(UPDATE, "sink logit's change of {kind} {name} must be O(1)"), Sum(UPDATE, WEIGHT, WEIGHT)))
    gradient = broadcast_pick(claim("CONVEX_MEAN_PLUS_NOISE", size=VISIBLE, mean=ONE_, noise=ONE_),
                              (UNCORRELATED_COPY_GRADIENTS,), VISIBLE)
    return Transfer(value, change, lambda g: x.pull(claim("BLOCK_SOFTMAX_DERIVATIVE", v=g, size=VISIBLE)),
                    (SPREAD_ATTENTION,), Sum(WEIGHT, gradient))


def _balanced_stated(self, op, assumptions=None):
    from ..primitives.sinkhorn import POSITIVE_EPS_TRANSFER, _copy_defect
    own = self.default_stated(op)
    if op.attrs["eps"] == 0:
        return own
    decay = ONE if assumptions is None else assumptions.sinkhorn_defect_decay
    return own + (POSITIVE_EPS_TRANSFER, *_copy_defect(op, decay))


def balanced(x):
    from ..primitives.sinkhorn import BOUNDED_LOGITS, ROWS
    value = Do(Regime(0, "input"), present("SINKHORN_EXECUTED", size=ROWS))
    change = If(Absent(x.change), NOTHING,
                Do(Require(x.change, BOUNDED_CHANGE), claim("SINKHORN_STEP_DERIVATIVE", v=x.change, size=ROWS)))
    return Transfer(value, change, lambda g: x.pull(claim("SINKHORN_STEP_DERIVATIVE", v=g, size=ROWS)),
                    (BOUNDED_LOGITS,), stated=_balanced_stated)


def alternating(t, parts, visit):
    scores, rows, cols, epsilon, iterations = parts

    def applies(op):
        return (op.attrs["rows"] == rows.dim and op.attrs["cols"] == cols.dim and op.attrs["iters"] == iterations
                and isinstance(epsilon, term.Numeric) and epsilon.op is op
                and epsilon.attribute == "eps" and op.attrs["eps"] >= 0)

    def build(g, name, factor, x):
        require(epsilon == 0, t, "a transfer law for the numeric floor under repeated mixing")
        return g.sinkhorn(x, rows.dim, cols.dim, name, iters=iterations, eps=0.)
    return Reading(t, (visit(scores),), build, summary(balanced, 1), domain=applies)


def _prefix_stated(self, op, assumptions=None):
    from ..primitives.base import coupled_examples
    return (self.assumes if op.attrs["fn"] == "prod" else ()) + coupled_examples(op)


def prefix(x):
    """The triangular sum and its inverse are bounded at fixed length. Products additionally need bounded factors."""
    from ..primitives.scan import PREFIX_PRODUCT_ROWS
    product = StrIn(Str("fn"), ("prod",))
    value = Do(If(product, Regime(0, "input"), NOTHING), x.value)
    change = If(product, Do(Require(x.change, BOUNDED_CHANGE), x.change), x.change)
    return Transfer(value, change, x.pull, (PREFIX_PRODUCT_ROWS,), stated=_prefix_stated)


def triangle(t, parts, visit):
    source, axis = parts
    lab = t.over[0]

    def applies(op):
        return (op.attrs["fn"] == t.how and op.attrs["axis"] == axis and op.attrs["over"] == lab.dim
                and (lab.dim is not None or lab.count is not None) and lab.terms == ONE)

    return Reading(t, (visit(source),), lambda g, n, k, x: g.scan(x, n, t.how, axis),
                   summary(prefix, 1), domain=applies)

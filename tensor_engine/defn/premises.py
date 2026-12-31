"""Read the obligations of a local instruction in the phase supplying their evidence.

Only structural bindings are intrinsic. Capture laws, optimiser choices, readers and
solved scales belong to the current use, not to the term.
"""
from .. import core, provenance
from ..assumptions import (BOUNDED_CENTRED_SHARE, CONTRACTED_CONCAT_AXIS, FIXED_NORM_GROUP_ENTRIES,
                           INPUT_PROPORTIONAL_UPDATE, JOINT_CAPTURE_INDEPENDENCE, UNCORRELATED_WRITES)
from ..capture import Law
from ..errors import DerivationError
from ..exponents import ONE
from . import contractions, fold, normalise, rules, scan, selection, structure, term
from .contract_premises import product
from .memo import fact, term_for


@fact
def _transfer(out):
    return rules.read(out).transfer


def capture_stated(out, primitive, op, laws, scales):
    if out is None:
        return ()
    if primitive.rule_set.source is not None:
        guard = _transfer(out).joint
    elif isinstance(out, term.Red) and contractions.mixture_axis(out):
        guard = rules.JointCapture.KNOWN
    else:
        return ()
    if guard is None:
        return ()
    law = primitive.capture_law(op, laws, scales)
    used = (law is not Law.UNKNOWN if guard is rules.JointCapture.KNOWN
            else Law.DIFFUSE in laws and law is Law.DIFFUSE)
    return (JOINT_CAPTURE_INDEPENDENCE,) if used else ()


def issues(definition, op, assumptions):
    if definition is None:
        return ()
    out = definition.out
    if isinstance(out, term.Rec) and (transition := scan.rank_one(out)):
        return scan.issues(op, definition, transition)
    if selected := selection.parts(out):
        return selection.issues(op, assumptions, selected)
    if operands := fold.projected_write(op, out):
        _, branch = operands
        if fold.floored_end(branch):
            return ()
        return (f"{op.output.name}: the branch is not ended by a norm with a positive epsilon (through value-preserving "
                "ops): `NORMALIZED_STREAM_TRANSPORT` bounds the average of K_l Lambda_l, Lambda_l <= 2 / sqrt(ms + eps_b) "
                "such a normaliser's local constant; without one it holds only if the branch RMS is bounded below, which "
                "the engine does not establish",)
    return ()


def upstream_stated(out, primitive, op, d, optimizer):
    if selected := selection.parts(out):
        return selection.upstream(op, d, optimizer, selected)
    if projection := normalise.parts(out):
        return (FIXED_NORM_GROUP_ENTRIES,) if normalise.undeclared_fixed_extent(projection[2], d.graph) else ()
    if (isinstance(out, term.Fold) and primitive.rule_set.source is not None
            and _transfer(out) is rules.summary(fold.through, 2)):
        stream, value = fold.ports(out, out.step)
        return () if op.inputs[value] is op.inputs[stream] else (fold.TRANSPORT,)
    if isinstance(out, term.Move) and isinstance(out.ix, term.Cat) and INPUT_PROPORTIONAL_UPDATE in primitive.stated(op):
        readers = [r for r in d.graph.ops if op.output in r.inputs]
        return () if contractions.contracts_joined_axis(op, readers) else (CONTRACTED_CONCAT_AXIS,)
    # The copy adjoint can use scale invariance only for a collapse (no target features).
    if (p := product(out)) and p.feature_mix and p.stream is None and not any(
            l.sort == term.FEATURE and l not in p.over for l in p.left.labels):
        from ..onset import invariances
        from ..primitives.base import SCALE
        found = provenance.cached(("invariances",), d.graph, lambda: invariances(d.graph))
        if SCALE in found.kinds[op.output.name]:
            return tuple(found.relies[op.output.name])
    return ()


def post_solve_premises(primitive, op, d, readers):
    """Check each additive transport use, even outside copy flows. A valid scale leaves its premise stated."""
    from ..solve import refute_premise
    w = fold.transport(op)
    definition = term_for(primitive, op)
    found = _local(definition.out if definition else None, primitive, op, d, readers)
    if w is None or w.product.learned is None:
        return found
    learned = w.product.learned
    premise = w.product.evidence.premise
    try:
        over = core.scale_add(d.forward[learned.name], w.depth)
        holds = core.le(over, ONE)
    except (KeyError, core.CoreError):
        holds = core.UNKNOWN
    if holds is core.UNKNOWN:
        raise DerivationError(f"{op.output.name}: the verified core cannot decide {premise.name}'s init scale bound")
    if holds:
        return found
    return found + refute_premise(op, d, premise, (
        f"the learned part {learned.name} of its near-identity mixing is {d.forward[learned.name]} at init, "
        f"{over} over its {w.depth} blocks, not O(1)", None))


def _local(out, primitive, op, d, readers):
    from ..primitives.base import branch_stated, floor_read
    from ..solve import refute_premise
    from . import moment
    if ratio := moment.at(primitive, op):
        ratio.require_room(op, d, readers)
        branch = branch_stated(op, d)
        return () if branch is None else (branch,)
    if projection := normalise.parts(out):
        if reason := normalise.centred_share_failure(op, d, projection):
            return refute_premise(op, d, BOUNDED_CENTRED_SHARE, reason)
        return floor_read(op, d, readers) if primitive.floored(op) else ()
    if operands := fold.projected_write(op, out):
        if reason := fold.write_correlation_failure(operands, d):
            return refute_premise(op, d, UNCORRELATED_WRITES, reason)
        return floor_read(op, d, readers)
    match out:
        case term.Co(fn="where", args=(visible, _, _)):
            nodes = term.walk(visible)
            selectors = [node for node in nodes if isinstance(node, term.Sel)]
            if selectors:
                keys = [l.count for l in out.labels if l.sort == term.KEY]
                return selection.reselection(op, d, readers, selectors, keys, nodes)
        case term.Ein(args=(weights, _)) if contractions.mixture_axis(out):
            # A zero, frozen query never reads the normalised keys for the forward scale.
            if op.param is not None and any(structure.projection(node) for node in term.walk(weights)):
                return floor_read(op, d, readers, output=op.param.trainable or not op.param.zero_init)
    return ()

"""Read the obligations of a local instruction in the phase supplying their evidence.

Only structural bindings are intrinsic. Capture laws, optimiser choices, readers and
solved scales belong to the current use, not to the term.
"""
from .. import provenance
from ..assumptions import (BOUNDED_CENTRED_SHARE, CONTRACTED_CONCAT_AXIS, FIXED_NORM_GROUP_ENTRIES,
                           INPUT_PROPORTIONAL_UPDATE, JOINT_CAPTURE_INDEPENDENCE, UNCORRELATED_WRITES)
from ..capture import Law
from . import contractions, fold, normalise, rules, scan, selection, structure, term
from .contract_premises import product
from .memo import fact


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


def _projected_write(out):
    return isinstance(out, term.Fold) and (write := fold.write(out)) is not None and write[1] is not None


def issues(out, op, assumptions):
    from ..primitives.residual import _floored_end
    if isinstance(out, term.Rec) and (transition := scan.rank_one(out)):
        return scan.issues(op, out, transition)
    if selected := selection.parts(out):
        return selection.issues(op, assumptions, selected)
    if _projected_write(out) and not _floored_end(op.inputs[1]):
        return (f"{op.output.name}: the branch is not ended by a norm with a positive epsilon (through value-preserving "
                "ops): `NORMALIZED_STREAM_TRANSPORT` bounds the average of K_l Lambda_l, Lambda_l <= 2 / sqrt(ms + eps_b) "
                "such a normaliser's local constant; without one it holds only if the branch RMS is bounded below, which "
                "the engine does not establish",)
    return ()


def upstream_stated(out, primitive, op, d, optimizer):
    if selected := selection.parts(out):
        return selection.upstream(op, d, optimizer, selected)
    if normalise.parts(out):
        from ..primitives.norm import undeclared_fixed_extent
        return (FIXED_NORM_GROUP_ENTRIES,) if undeclared_fixed_extent(op, d.graph) else ()
    if (isinstance(out, term.Fold) and primitive.rule_set.source is not None
            and _transfer(out) is rules.summary(fold.through, 2)):
        from ..primitives.stream_map import TRANSPORT
        return () if op.inputs[1] is op.inputs[0] else (TRANSPORT,)
    if isinstance(out, term.Move) and isinstance(out.ix, term.Cat) and INPUT_PROPORTIONAL_UPDATE in primitive.stated(op):
        from ..primitives.concat import contracts_joined_axis
        readers = [r for r in d.graph.ops if op.output in r.inputs]
        return () if contracts_joined_axis(op, readers) else (CONTRACTED_CONCAT_AXIS,)
    # The copy adjoint can use scale invariance only for a collapse (no target features).
    if (p := product(out)) and p.feature_mix and p.stream is None and not any(
            l.sort == term.FEATURE and l not in p.over for l in p.left.labels):
        from ..onset import invariances
        from ..primitives.base import SCALE
        found = provenance.cached(("invariances",), d.graph, lambda: invariances(d.graph))
        if SCALE in found.kinds[op.output.name]:
            return tuple(found.relies[op.output.name])
    return ()


def post_solve_premises(out, primitive, op, d, readers):
    from ..primitives.base import floor_read
    from ..solve import refute_premise
    if normalise.parts(out):
        from ..primitives.norm import _centred_share_failure
        if reason := _centred_share_failure(op, d):
            return refute_premise(op, d, BOUNDED_CENTRED_SHARE, reason)
        return floor_read(op, d, readers) if primitive.floored(op) else ()
    if _projected_write(out):
        from ..primitives.residual import _write_correlation_failure
        if reason := _write_correlation_failure(op, d):
            return refute_premise(op, d, UNCORRELATED_WRITES, reason)
        return floor_read(op, d, readers)
    match out:
        case term.Co(fn="where", args=(visible, _, _)):
            for sel in term.walk(visible):
                if isinstance(sel, term.Sel) and sel.finite and sel.along.sort == term.KEY:
                    return selection.reselection(op, d, readers, sel)
        case term.Ein(args=(weights, _)) if contractions.mixture_axis(out):
            # A zero, frozen query never reads the normalised keys for the forward scale.
            if op.param is not None and any(structure.projection(node) for node in term.walk(weights)):
                return floor_read(op, d, readers, output=op.param.trainable or not op.param.zero_init)
    return ()

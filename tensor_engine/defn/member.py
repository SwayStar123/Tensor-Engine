"""A matrix with a retained group coordinate, broadcast or aligned with the operand."""
from ..assumptions import UNCORRELATED_COPY_GRADIENTS
from ..exponents import ONE
from . import matrix, program, term
from .program import Reading, require
from .rules import Transfer, summary
from ..rulelang import NOTHING, G, K, Absent, Cat, Do, Flag, If, Need, Sum, Term, Under, Var, claim

MEMBERS = Need(Var("group"), "the parameter's group")
ACTIVE = Need(Var("active_members"), "the members a routed group's gradient reaches")
# W_h sum_g W_g^T dy_g = W_h W_h^T dy_h + CLT cross terms: PROPAGATION_SPLIT on the rows dy reaches (active)
PROPAGATION_FAN_OUT = If(Flag("batched"), matrix.FAN_OUT, Sum(ACTIVE, Var("param_fan_out")))
BUILT, CLT, SPLIT_DELTA, DELTA = matrix.delta(PROPAGATION_FAN_OUT)
# the members' random parts summed over the whole group, coherent or CLT: the gradient's RMS is over all members, so
# k active ones add to the CLT G / 2 exactly (coherent: G bounds sqrt(k G), claims.SPARSE_ALIGNED_SUM); each member's
# grown part on its own gradient, aligned over the active members (`matrix.routed_grown`). The active members are
# read first: a group routed over another dim is not supported.
MEMBER = claim("LINEAR_BACKWARD_RANDOM", sigma=matrix.SIGMA, fan_out=Var("param_fan_out"), g=G, factor=K)
MEMBER_SUM = claim("GROUPED_MEMBER_SUM", members=MEMBERS, mean=MEMBER, noise=MEMBER)
BROADCAST_BACKWARD = Do(ACTIVE, Cat(
    If(Absent(matrix.SIGMA), NOTHING,
       If(Flag("coherent_members"), Term(MEMBER_SUM, 0),
          Under((UNCORRELATED_COPY_GRADIENTS,), Term(MEMBER_SUM, 1), MEMBERS))),
    If(matrix.GROWN_ACTS, matrix.routed_grown(ACTIVE, MEMBERS, Var("param_fan_out"), Var("param_fan_in")), NOTHING)))


def action(x):
    """Only broadcast uses sum over members in the input adjoint and the propagated row count."""
    backward = If(Flag("batched"), matrix.BACKWARD, BROADCAST_BACKWARD)
    return Transfer(matrix.FORWARD, DELTA, lambda g: x.pull(backward), parameter=matrix.PARAM_ACTIVATION,
                    stated=matrix.stated)


def _packed(node, axes, packed, positions):
    return (len(packed) == 1 and packed[0].packed == axes and node.labels == (term.B, *packed, *positions)
            and packed[0].extent == ("mul", *(l.dim for l in axes)))


def sides(dot):
    """The member axis, written side (possibly scalar) and contracted side, in storage order."""
    match dot:
        case term.Ein(args=(a, term.Param(labels=(group, *rest)) as w)):
            outs = tuple(l for l in rest if l in dot.labels)
            ins = tuple(l for l in rest if l not in dot.labels)
            read = (group, *ins) if group in a.labels else ins
            free = tuple(l for l in a.labels if l not in w.labels)
            if (ins and w.slots == term.parameter_slots(outs, ins, (group,)) and w.labels == (group, *outs, *ins)
                    and all(l.sort == term.FEATURE and l.dim is not None for l in w.labels)
                    and len(set(w.labels)) == len(w.labels)
                    and tuple(l for l in a.labels if l in w.labels) == read
                    and tuple(l for l in dot.labels if l in w.labels) == (group, *outs)
                    and free == tuple(l for l in dot.labels if l not in w.labels)):
                return group, outs, ins
    return None


def read(t, dot, visit, packed=None):
    a, w = dot.args
    parts = sides(dot)
    require(parts is not None, t, "one group and one complete contracted side")
    group, outs, ins = parts
    batched = group in a.labels
    operand = a
    frames = ()
    if packed is None:
        tail = (group, *ins) if batched else ins
        prefix = a.labels[:-len(tail)]
        require(a.labels == prefix + tail and dot.labels == (*prefix, group, *outs), t,
                "one matrix per group on trailing axes")
    else:
        source, frames = matrix.window(a, ins[-1])
        positions = tuple(ix.axis for ix in frames)
        require(len(ins) == 2 and len(outs) == 1 and frames and isinstance(source, term.Move)
                and isinstance(source.ix, term.Radix) and len(source.args) == 1
                and source.ix.outs == (group, ins[0]) and source.labels == (term.B, group, ins[0], *positions)
                and _packed(source.args[0], source.ix.outs, source.ix.axes, positions)
                and dot.labels == (term.B, group, *outs, *positions) and packed.ix.axes == (group, *outs)
                and _packed(packed, packed.ix.axes, packed.ix.outs, positions), t,
                "matching packed input and output channels for the same member window")
        operand = source.args[0]

    def applies(op):
        p = op.param
        support = op.attrs.get("support") if op.attrs.get("support_over") == group.dim else None
        if (p.group_dims != (group.dim,) or tuple(l.dim for l in outs) != p.out_dims
                or tuple(l.dim for l in ins) != p.in_dims or group.count != support or op.attrs.get("transpose")
                or op.attrs["batched"] != batched or not matrix.matches_lookup(op, operand, bool(frames))):
            return False
        return ("kernel" not in op.attrs if not frames else
                op.attrs["kernel"] == ins[-1].dim and matrix.patches_match(a, source, ins[-1], op))

    def build(g, name, factor, x):
        require(t is dot or factor == ONE, t, "an unscaled group action")
        if frames:
            return program.convolution(g, x, name, dot, ins, outs, frames, group)
        return g.grouped(x, group.dim, tuple(l.dim for l in outs), name)
    return Reading(t, (visit(operand),), build, summary(action, 1), w, domain=applies)

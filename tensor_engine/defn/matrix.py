"""A parameter contraction and its transpose, including the split by source of a change."""
from .. import provenance, rules
from ..assumptions import (BACKWARD_ALIGNMENT, COMMON_PART_POSITIONS, GAUSSIAN_INIT_DRAWS, GROWN_ROW_ENVELOPE, PER_BLOCK_ACTION,
                           SPREAD_COTANGENT_UPDATES,
                           POLAR_ROUTER_ROWS, RANDOM_FORWARD_INDEPENDENCE, SPAN_RANK_POSITIONS,
                           UNCORRELATED_COPY_GRADIENTS, UNDRAWN_INIT_READING, VANISHING_Z_DOT)
from ..param_geometry import lookup_growth, lookup_ids
from ..rulelang import semantics
from ..rulelang import (COHERENT_SIZE, DX, G, K, NOTHING, ONE_, TRAINING, X, Absent, Acting, And, Attr, Cat, Do,
                        Else, Emit, Expr, Flag, If, Le, Let, MaxOf, OnTestedInput, Or, PropagationGain, Ref, Scale,
                        Str, StrIn, Sub, Sum, SumGains, Under, UpdateGains, Var, broadcast_pick, claim, present_,
                        str_eq)
from . import structure, term
from .rules import Transfer


def slots(outs, ins, groups=()):
    sides = (("group_dims", groups), ("out_dims", outs), ("in_dims", ins))
    return tuple((side, i) for side, labels in sides for i in range(len(labels)))


def contracts(product):
    """Contract one complete side and introduce the other, possibly empty (one output)."""
    x, w = product.args
    read = tuple(l for l in x.labels if l not in product.labels)
    written = tuple(l for l in product.labels if l not in x.labels)
    if not read or any(l.sort != term.FEATURE or l.dim is None for l in w.labels):
        return False
    return (w.labels == written + read and (not w.slots or w.slots == slots(written, read))
            or w.labels == read + written and w.slots == slots(read, written))


def window(x, tap):
    """Peel exactly the affine gathers of a tap, which may pack several spatial axes."""
    node, taps = x, (tap,)
    match node:
        case term.Move(args=(arg,), ix=term.Radix(axes=axes, outs=(out,))) if out == tap and axes:
            node, taps = arg, axes
    frames = []
    for lab in reversed(taps):
        match node:
            case term.Move(args=(arg,), ix=term.Aff() as ix) if ix.tap == lab and node.labels == (*arg.labels, lab):
                frames.append(ix)
                node = arg
            case _:
                return x, ()
    return node, tuple(reversed(frames))


def matches_lookup(op, source, windowed):
    """A window is not one id. With fixed fan the lookup and dense fan exponents coincide."""
    from ..param_geometry import is_lookup_input
    ids = is_lookup_input(op.inputs[0])
    if not windowed:
        return source.one_hot == ids
    return not source.one_hot and (not ids or not op.param.fan_in.powers)


def applies(op, product, source):
    x, w = product.args
    slots = tuple((side, i) for side in ("out_dims", "in_dims") for i in range(len(getattr(op.param, side))))
    if (w.slots != slots or structure.parameter(product).transposed != bool(op.attrs.get("transpose"))
            or not matches_lookup(op, source, x is not source)):
        return False
    if "kernel" not in op.attrs:
        return x is source
    expected = term.patches(source, w.labels[-1], op.attrs.get("spatial"))
    while isinstance(expected, term.Move):
        if not isinstance(x, term.Move) or expected.ix != x.ix or expected.labels != x.labels:
            return False
        expected, x = expected.args[0], x.args[0]
    return x is source


SIGMA, GROWN = Var("sigma"), Var("grown")        # the weight parts (absent: zero init, no grown part)
STRUCTURE, RANK, ROUTED = Str("structure"), Var("rank"), Var("routed_output")
# the fans as used (a tied head transposed)
_USED_FAN_IN = If(Flag("transpose"), Var("param_fan_out"), Var("param_fan_in"))
FAN_OUT = If(Flag("transpose"), Var("param_fan_in"), Var("param_fan_out"))
# a one-hot input selects one weight entry per output (claims.LINEAR_LOOKUP): the rules read the layer as a sum over
# fan-in 1 of an O(1) input, whether or not the one-hot dim grows
FAN_IN = If(Flag("selects"), Scale("LINEAR_LOOKUP", "fan_in", _USED_FAN_IN), _USED_FAN_IN)
# P_eff the weight gradient sums over: a routed member's parameter sums over the positions selecting it
# (claims.ROUTED_EFFECTIVE_POSITIONS); the group without its support raises (`vocabulary._support_over_size`), so the
# dense branch is a plain use
DENSE_POSITIONS = Else(Attr("positions"), ONE_)
ROUTED_MEMBER = And(present_(Var("support_over_size")), present_(Attr("support")))
POSITIONS = Else(Attr("action_positions"),
                 If(ROUTED_MEMBER,
                    MaxOf(claim("ROUTED_EFFECTIVE_POSITIONS", positions=DENSE_POSITIONS, top=Attr("support"),
                                members=Var("support_over_size"))),
                    DENSE_POSITIONS))
BACKWARD_POSITIONS = Else(Attr("backward_action_positions"), POSITIONS)     # declared P_eff of the transposed action
# whether `POSITIONS` / `BACKWARD_POSITIONS` read a routed member's M (no declared P_eff in its place)
READS_M = And(Absent(Attr("action_positions")), ROUTED_MEMBER)
BACKWARD_READS_M = And(Absent(Attr("backward_action_positions")), READS_M)


def forward_gains(part: str) -> Expr:
    """The update's gains on its tested input x, reading its tested-use conditions (`OnTestedInput`)."""
    gains = OnTestedInput(UpdateGains(FAN_IN, FAN_OUT, STRUCTURE, POSITIONS, RANK, part), READS_M)
    return If(And(str_eq(STRUCTURE, "flat"), present_(ROUTED)),
              Under((POLAR_ROUTER_ROWS,), claim("SELECTED_RMS", x=gains, total=ROUTED, active=Attr("support"))),
              gains)


GAINS = forward_gains("whole")
GROWN_ACTS = And(present_(GROWN), Or(TRAINING, Absent(SIGMA)))


def routed_grown(active: Expr, blocks: Expr, block_fan_out: Expr, fan_in: Expr) -> Expr:
    """The grown part's backward on a gradient g (RMS over all its coordinates) supported on ``active`` of ``blocks``
    blocks of ``block_fan_out`` coordinates: each block's grown rows act on its own gradient like an update with the
    fans swapped (`PER_BLOCK_ACTION`, stated where N / k grows: for a flat update it is (N / k)^1/2 below the whole
    matrix's spectral bound), and the blocks add aligned over the active ones only (claims.SPARSE_ALIGNED_SUM)."""
    return Under((PER_BLOCK_ACTION,), Sum(claim("SPARSE_ALIGNED_SUM", active=active, total=blocks, x=G), GROWN, K,
                                          transposed_gains(block_fan_out, fan_in)), Sub(blocks, active))


def transposed_gains(fan_out: Expr, fan_in: Expr) -> Expr:
    """The gains of the grown part acting on g, its tested input, with the fans swapped (backward alignment)."""
    gains = OnTestedInput(UpdateGains(fan_out, fan_in, STRUCTURE, BACKWARD_POSITIONS, RANK), BACKWARD_READS_M)
    return Under((BACKWARD_ALIGNMENT,), gains, fan_out)


# a loss input's cotangent over its features relative to its per-entry seed G (`objectives.cotangent`; absent: dense):
# its RMS, which CLT sums read, and its mean absolute entry, which bounds a coherent sum (Hölder)
RMS, L1 = Else(Var("cotangent_rms"), ONE_), Var("cotangent_l1")
G_RMS = Sum(G, RMS)
# the output's entries are the fan-out's (no prefix), so the cotangent's norms are over the sum's own terms
SPARSE_OVER_FAN_OUT = And(present_(L1), Le(Var("output_size"), FAN_OUT))
HOLDER = Under((GROWN_ROW_ENVELOPE,), claim("LINEAR_BACKWARD_HOLDER", grown=GROWN, fan_out=FAN_OUT, g=G, l1=L1, factor=K))
# Hölder below every structure's read: an aligned one (Cauchy-Schwarz over the fan-out, l1 <= sqrt(fan_out) l2), or
# any where it is at most the CLT sum over the fan-out, which every update gain reaches (`rules.update_gains`)
HOLDER_BELOW = Or(str_eq(STRUCTURE, "aligned"),
                  Le(Sum(FAN_OUT, L1), Sum(RMS, Scale("LINEAR_BACKWARD_RANDOM", "fan_out", FAN_OUT, 0))))

BACKWARD = Cat(
    # random part: CLT over fan_out (claims.LINEAR_BACKWARD_RANDOM) of g's RMS
    If(Absent(SIGMA), NOTHING, claim("LINEAR_BACKWARD_RANDOM", sigma=SIGMA, fan_out=FAN_OUT, g=G_RMS, factor=K)),
    # grown part: acts on g like an update acts on x, with the fans swapped; g vanishes outside the active blocks of a
    # routed output dim (`Graph.route`); on a sparse cotangent, the Hölder bound where it is below that read
    If(GROWN_ACTS,
       If(present_(ROUTED), routed_grown(Attr("support"), ROUTED, Sub(FAN_OUT, ROUTED), FAN_IN),
          If(And(SPARSE_OVER_FAN_OUT, HOLDER_BELOW), HOLDER,
             If(str_eq(STRUCTURE, "aligned"),
                claim("LINEAR_BACKWARD_ALIGNED", grown=GROWN, fan_out=FAN_OUT, g=G_RMS, factor=K),
                Sum(G_RMS, K, GROWN, transposed_gains(FAN_OUT, FAN_IN))))),
       NOTHING))

FORWARD = If(Absent(SIGMA),
             # zero init: exactly zero at init; downstream ops see the size it grows to (claims.LINEAR_ZERO_INIT_GROWN)
             claim("LINEAR_ZERO_INIT_GROWN", grown=GROWN, gain=GAINS, x=X, factor=K),
             # the input carries this weight's own row (weight reuse): a coherent sum (claims.LINEAR_INIT_COHERENT) over
             # the dims it is coherent along, a CLT sum over the rest where it grows (a lookup has no sum to split)
             If(Flag("init_coherent"),
                If(Or(Flag("selects"), Le(_USED_FAN_IN, COHERENT_SIZE)),
                   claim("LINEAR_INIT_COHERENT", sigma=SIGMA, fan_in=FAN_IN, x=X, factor=K),
                   Sum(claim("LINEAR_INIT_COHERENT", sigma=SIGMA, fan_in=COHERENT_SIZE, x=X, factor=K),
                       SumGains(Sub(FAN_IN, COHERENT_SIZE), "independent"))),
                claim("LINEAR_INIT_FORWARD", sigma=SIGMA, fan_in=FAN_IN, x=X, factor=K)))

SHARE = Var("share")
# the change channels' parts (`rules.Channel`): an update's coherent action and its own fluctuation (a sign update's,
# claims.SIGN_UPDATE_COHERENCE), W's random part on the part of dx built through W^T and its CLT action on the rest
# (claims.PROPAGATION_SPLIT)
COHERENT_GAINS = forward_gains("coherent")
OWN_GAINS = OnTestedInput(UpdateGains(FAN_IN, FAN_OUT, STRUCTURE, POSITIONS, RANK, "own"), READS_M)
SHARED = str_eq(Str("channel"), "shared")


def _into(channel: str, e: Expr) -> Expr:
    """``e`` kept in ``channel``, else emitted to it."""
    return If(str_eq(Str("channel"), channel), e, Emit(channel, e))


# at a sparse-cotangent loss input the part built through W^T (W W^T dy) has the cotangent's shape: read at its largest
# entry, F^(1/2 - l2) above its RMS (`objectives.relative_norms`), or in RMS under `SPREAD_COTANGENT_UPDATES`
PEAK = Var("cotangent_peak")


def _peak(e: Expr) -> Expr:
    return If(Absent(PEAK), e, If(Le(PEAK, ONE_), Under((SPREAD_COTANGENT_UPDATES,), e), Sum(e, PEAK)))


def delta(fan_out: Expr) -> tuple[Expr, Expr, Expr, Expr]:
    """(BUILT, CLT, SPLIT_DELTA, DELTA) with W's init action on dx read on a matrix of ``fan_out`` rows
    (claims.PROPAGATION_SPLIT): the use's own fan-out, or a broadcast stack's (`grouped.PROPAGATION_FAN_OUT`)."""
    built = If(present_(SHARE), _peak(Sum(SIGMA, PropagationGain(FAN_IN, fan_out, SHARE, "built"), DX, K)), NOTHING)
    clt = Sum(SIGMA, PropagationGain(FAN_IN, fan_out, SHARE, "clt"), DX, K)
    # a use carrying a route's selection (``support_over``, every such use: values, gates, router): its change splits
    # into parts the route reads aligned across the members in "shared" (an update's and a grown map's coherent action,
    # a built part) and parts uncorrelated across them in "local" (the CLT action; the update's and grown map's own
    # fluctuations only on a member-private input, `route.member_private`: a shared input correlates them through shared
    # positions)
    split = Let("coherent", Cat(Sum(Var("mu"), COHERENT_GAINS, K, X), built, Sum(GROWN, COHERENT_GAINS, K, DX)),
                Let("own", Cat(Sum(Var("mu"), OWN_GAINS, K, X), Sum(GROWN, OWN_GAINS, K, DX)),
                    Cat(_into("shared", Cat(Ref("coherent"), If(Flag("private_input"), NOTHING, Ref("own")))),
                        _into("local", Cat(clt, If(Flag("private_input"), Ref("own"), NOTHING))))))
    whole = If(And(StrIn(Str("channel"), ("shared", "local")), present_(Var("support_over_size"))), split,
               Let("updates", Sum(GAINS, K),
                   # random part of W @ dx; a random W rotates a shared change into a local one
                   Let("random", If(And(present_(PEAK), present_(SHARE)), Cat(built, clt),
                                    Sum(SIGMA, PropagationGain(FAN_IN, fan_out, SHARE), DX, K)),
                       Do(If(SHARED, Emit("local", Ref("random")), NOTHING),
                          Acting(Cat(Sum(Var("mu"), Ref("updates"), X),                # dW @ x
                                     If(SHARED, NOTHING, Ref("random")),
                                     Sum(GROWN, Ref("updates"), DX)),                  # grown part of W @ dx: aligned
                                 init=(1,), grown=(2,), decorrelates=True)))))
    return built, clt, split, whole


BUILT, CLT, SPLIT_DELTA, DELTA = delta(FAN_OUT)
# the output axes no parameter axis indexes (a use's prefix): the weight gradient sums its terms g x^T over them
PREFIX = Sub(Sub(Var("output_size"), FAN_OUT), Var("group"))
# a fused multiplier scales this use's gradient contribution; a lookup row's by its `read_share` of the uses; the sum
# over the prefix as a broadcast sum (claims.BROADCAST_BACKWARD_SUM: coherent over identical terms, `copy_sums`)
PARAM_ACTIVATION = Sum(If(Flag("selects"), Sum(X, K, Var("read_share")), Sum(X, K)),
                       broadcast_pick(claim("BROADCAST_BACKWARD_SUM", copies=PREFIX, mean=ONE_, noise=ONE_),
                                      (UNCORRELATED_COPY_GRADIENTS,), PREFIX))


def stated(self, op, assumptions=None):
    """Conditions behind the random-matrix readings and sign-update gains."""
    from ..primitives.linear import lookup_law, selects_rows, read_fans
    update = () if assumptions is None else rules.tested_use_stated(
        rules.param_structure(op, assumptions), semantics.quantity(POSITIONS, op), read_fans(op)[0],
        semantics.condition(READS_M, op))
    rows = lookup_law(op).stated(lookup_ids(op.inputs[0]), lookup_growth(op.inputs[0])) if selects_rows(op) else ()      # `read_share`'s law
    rows += (COMMON_PART_POSITIONS,) if op.attrs.get("common_part") else ()
    rows += (SPAN_RANK_POSITIONS,) if op.attrs.get("span_rank") else ()
    if provenance.zero_at_init(op.param):
        return self.assumes + update + rows
    law, undrawn = (((GAUSSIAN_INIT_DRAWS,) if provenance.limit_square(op.param) else ()), ()) if provenance.drawn(
        op.param) else ((), (UNDRAWN_INIT_READING,))
    forward = () if selects_rows(op) else (VANISHING_Z_DOT, RANDOM_FORWARD_INDEPENDENCE) + law
    return self.assumes + forward + undrawn + update + rows


def contraction(x):
    """The VJP of Ein closes over the same matrix with the two fans swapped."""
    def pull(g):
        return x.pull(BACKWARD)
    return Transfer(FORWARD, DELTA, pull, parameter=PARAM_ACTIVATION, stated=stated)

"""depth_push: appends a block's sum to the depth stack that is its input 0, once per block (Block AttnRes).

The stream update of a depth stack (`depth_stack`): where a residual adds a block's branch into the stream, a push
writes the block's own sum (e.g. the sum of its sublayers' outputs) as a new entry, which every later read of the stack
mixes. A fixed shift into a new slot: the executor needs no layer index (it concatenates along the entries axis).

The stack's state is the sum of its entries, a residual stream with factor 1 (`depth_stack`; a read at a zero query
is that sum over n, claims.DEPTHMIX_UNIFORM_WEIGHTS). So a push has a residual's rules (`residual.summed_forward`,
`residual.grown_response`): at init the entries, uncorrelated (`UNCORRELATED`), add as a CLT sum that must stay within
the stack's start; per step their changes add with each channel's depth coherence (`rules.depth_coherence`), and a
stack change acted on by the blocks' grown maps compounds through them. The pushed sum's gradient is the stack's (an
entry's: the sum over every later read of the stack, `solve._repeated_reads`, reaching this op through the stream's
single gradient).
"""
from __future__ import annotations

from .. import provenance, rules, rulelang
from ..assumptions import Stated
from ..capture import join_scaled, leading_indices
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const
from ..rulelang import ONE_, Attr, G, Cat, Change, If, Input, Let, Ref, Str, Sum, SumGains
from ..rulelang import semantics
from ..index_maps import position_wise
from .base import (first_order, at_least, AT_LEAST, EXACT, MOVES_COORDINATES, BaseValue, Dependence, KeepsStreamMoment,
                   Primitive, Sums, backward_sum, centred_write, gradient_formed, own_sum, same_axes)
from .dependence import Gather
from .depth_stack import DepthStack, _count_key, stack_depth, stack_start
from .residual import GROWN_RESPONSE_READ, grown_response, summed_forward, summed_share

STACK, ENTRY, DEPTH = Input(0), Input(1), Attr("depth")         # the stack's blocks (`Primitive.depth_rules`)
PUSHED = dict(stream=STACK, factor=ONE_, depth=DEPTH, branch=ENTRY)     # the stack's start plus the entries over depth

UNCORRELATED = Stated(
    "uncorrelated depth sources",
    "at init the entries pushed to a depth stack are pairwise uncorrelated and uncorrelated with its start: each "
    "block's sum ends in its own block's independently initialised zero-mean random map and the start (an embedding) "
    "is independent of them, so the stack's state (their sum) is a CLT sum (claims.RESIDUAL_FORWARD) and a read at a "
    "zero query, that state over n, is its start's scale over n (a random query's read: `depth_read.RANDOM_QUERY`). "
    "Entries written by no independent random map (a zero-initialised last map, a shared component) are read as the "
    "depth-tied writes of a residual")


class DepthPush(BaseValue, KeepsStreamMoment, Gather, Primitive):
    kind = "depth_push"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    affine = True
    first_step_excluded = (
        "writes an entry of the depth stack, an axis the first-step `Stat` does not carry (see depth_stack)")
    stream_role = "update"

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        return same_axes(op, [0, 1])

    builders = ("depth_push",)

    sums = Sums.DECLARED

    def index_map(self, op):
        return position_wise(op)  # appends one position's block sum

    def forward_sums(self, op):
        return ()                           # its gradient sums the later reads; the forward concatenates

    def sum_rule(self, op, d):
        """Its forward concatenates; backward, an entry's gradient sums the reads of every later block over the stack's
        depth (`solve._repeated_reads`: independent at init, read aligned in training, `backward_sum`)."""
        if not gradient_formed(op, d, 0):
            return ()
        return (backward_sum("stack gradient", semantics.quantity(DEPTH, op), d),)

    @staticmethod
    def depth_push(graph: Graph, stack: Tensor, entry: Tensor, name: str) -> Tensor:
        """Append ``entry`` (e.g. the block's sum) to the depth ``stack``, once per block."""
        try:
            start = stack_start(stack)
        except ValueError as error:
            raise ValueError(f"{name}: depth_push needs a depth stack (graph.depth_stack), not {stack.name}") from error
        if start.kind != DepthStack.kind:
            raise ValueError(f"{name}: depth_push needs a depth stack (graph.depth_stack), not {stack.name}")
        graph._same(stack, entry)
        return graph._op(DepthPush.kind, (stack, entry), stack.dims, name, depth=stack_depth(stack))

    def capture_law(self, op, laws, scales):
        return join_scaled(laws, [scales[t.name] for t in op.inputs])

    def capture_inputs(self, op, laws, scales):
        return leading_indices([scales[t.name] for t in op.inputs])

    def capture_write_scale(self, op, scales):
        return scales[op.inputs[1].name]

    def capture_write_inputs(self, op, laws, scales):
        return (1,)

    # ----- theory ----------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "depth_push",
        # the start plus the entries over depth, as a residual's stream plus its branches; a read's re-weighting of the
        # init entries is its own change rule's, at the queries' actual logit change (`depth_read.DELTA`)
        forward=summed_forward(PUSHED),
        # the entries' changes summed over the blocks with each channel's depth coherence; a stack change acted on by
        # the blocks' grown maps compounds through them (`residual.grown_response`)
        delta=Let("over_depth", SumGains(DEPTH, Str("depth_how")),
                  Cat(Change(0), If(GROWN_RESPONSE_READ, grown_response(Change(1), DEPTH),
                                    Sum(Ref("over_depth"), Change(1))))),
        backward=(G, G))                    # the stack's gradient, and the new entry's (an entry's: the stack's)
    claims = rule_set.claims()

    def depth_share(self, op, derivation):
        return summed_share(self, op, derivation)

    def own_stated(self, op, assumptions=None):
        """`UNCORRELATED` behind the entries' CLT sum, unless they are depth-tied (read coherently)."""
        tied = assumptions is not None and rules.stream_depth_tied(op, assumptions)
        return super().own_stated(op, assumptions) + (() if tied else (UNCORRELATED,))

    def keeps_stream_moment(self, op):
        """The state plus an entry centred given the stack (`centred_write`): E |S + b|^2 = E |S|^2 + E |b|^2."""
        return centred_write(op.inputs[1], op.inputs[0]) is not None

    def base_value(self, op, bases, graph):
        """The state's: at least its stack input's where it keeps the state's mean square (`keeps_stream_moment`)."""
        x = bases[0]
        if x is None or x.side not in (EXACT, AT_LEAST) or not self.keeps_stream_moment(op):
            return None
        return at_least(x, op.output, op.inputs[0])

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        # the state the engine reads, the stack plus the entry (claims.RESIDUAL_FORWARD): provenance checks their cross
        # moment; the executed concatenation's RMS (`predict`) needs none, so `GraphModel` skipping it is exact
        return Dependence(((0, 1),), sum=True)

    def own_gains(self, op):
        return own_sum(MOVES_COORDINATES)

    # ----- structural zeros: the stack with one more entry -----------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] and z[1]

    def backward_zero(self, op, z, pz):
        return [False, False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], xs[1])

    # ----- execution -------------------------------------------------------------------------------------------------
    def lipschitz(self, op, xs, weight, ctx):
        # the entries side by side: the largest slot's norm is the larger of the two (at most their sum)
        stack, entry = (x.size_in("rms") for x in xs)
        return OpBound(("rms", "rms"), (const(1.0), const(1.0)), stack + entry,
                       also={"max": xs[0].size_in("max") + xs[1].size_in("max")})

    def run(self, op, xs, w, ctx):
        return depth_push(xs[0], xs[1])

    def predict(self, op, xs, ctx):
        key = _count_key(op.inputs[0])
        count = ctx.notes.get(key, 1)
        ctx.notes[key] = count + 1
        (stack, rho_s), (entry, rho_e) = xs
        # entries' RMS over the count + 1 entries (one prediction pass: the next block reads the grown stack)
        power = count * stack * stack + entry * entry
        rms = (power / (count + 1)) ** 0.5
        rho = (count * stack * stack * rho_s + entry * entry * rho_e) / power if power > 0 else 0.0
        return rms, rho

    def limit(self, op, model, xs, layer, name):
        """The entries side by side along the entries axis: the stack, then the new entry in its own slot (a linear sum
        of the two series)."""
        stack, entry = xs
        axes = ("B", "P", "N") + tuple(op.output.dims)
        new = model.fixed_map(entry, lambda a: a.unsqueeze(2), axes)
        return model.tape.concat([stack, new], 2, axes, name)

    # ----- the torch frontend ----------------------------------------------------------------------------------------
    def traced(self):
        return (depth_push,)

    def trace(self, builder, node, args):
        from ..frontend import Value
        stack, entry = args
        return Value(builder.g.depth_push(stack.tensor, entry.tensor, node.name), stack.axes)

    def conformance_case(self):
        from .depth_read import attnres_case
        return attnres_case(axes=("depth",), optimizers=("adam",))      # the shared graph, measured once per setting


def depth_push(stack, entry):
    """Append ``entry`` (batch, positions, *features) to the depth ``stack`` (batch, positions, entries, *features).
    The torch-level function a model calls; the frontend traces it to a depth_push op."""
    import torch
    return torch.cat([stack, entry.unsqueeze(2)], dim=2)

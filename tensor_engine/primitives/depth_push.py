"""depth_push: appends a block's sum to the depth stack that is its input 0, once per block (Block AttnRes).

The stream update of a depth stack (`depth_stack`): where a residual adds a block's branch into the stream, a push
writes the block's own sum (e.g. the sum of its sublayers' outputs) as a new entry, which every later read of the stack
mixes. A fixed shift into a new slot: the executor needs no layer index (it concatenates along the entries axis).

The stack's state is the sum of its entries, a residual stream with factor 1 (`depth_stack`; a read at a zero query
is that sum over n, claims.DEPTHMIX_UNIFORM_WEIGHTS). So a push has a residual's rules (`defn.fold.summed_forward`,
`defn.fold.grown_response`): at init the entries, uncorrelated (`UNCORRELATED`), add as a CLT sum that must stay within
the stack's start; per step their changes add with each channel's depth coherence (`rules.depth_coherence`), and a
stack change acted on by the blocks' grown maps compounds through them. The pushed sum's gradient is the stack's (an
entry's: the sum over every later read of the stack, `solve._repeated_reads`, reaching this op through the stream's
single gradient).
"""
from __future__ import annotations

from ..defn import fold, rules as exponents
from ..assumptions import Stated
from ..graph import Graph, Tensor
from ..rulelang import semantics
from ..defn import term
from .base import MOVES_COORDINATES, Dependence, Primitive, backward_sum, gradient_formed, own_sum
from .dependence import Gather
from .depth_stack import DepthStack, _count_key, appended, stack_depth, stack_start

UNCORRELATED = Stated(
    "uncorrelated depth sources",
    "at init the entries pushed to a depth stack are pairwise uncorrelated and uncorrelated with its start: each "
    "block's sum ends in its own block's independently initialised zero-mean random map and the start (an embedding) "
    "is independent of them, so the stack's state (their sum) is a CLT sum (claims.RESIDUAL_FORWARD) and a read at a "
    "zero query, that state over n, is its start's scale over n (a random query's read: `depth_read.RANDOM_QUERY`). "
    "Entries written by no independent random map (a zero-initialised last map, a shared component) are read as the "
    "depth-tied writes of a residual")


class DepthPush(Gather, Primitive):
    kind = "depth_push"
    stream_role = "update"

    builders = ("depth_push",)

    def sum_rule(self, op, d):
        """Its forward concatenates; backward, an entry's gradient sums the reads of every later block over the stack's
        depth (`solve._repeated_reads`: independent at init, read aligned in training, `backward_sum`)."""
        if not gradient_formed(op, d, 0):
            return ()
        return (backward_sum("stack gradient", semantics.quantity(fold.DEPTH, op), d),)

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

    # ----- theory ----------------------------------------------------------------------------------------------------
    rule_set, assumes = exponents.declare(kind, exponents.summary(fold.append, 2))
    claims = rule_set.claims()

    def dependence(self, op):
        # the state the engine reads, the stack plus the entry (claims.RESIDUAL_FORWARD): provenance checks their cross
        # moment; the executed concatenation's RMS (`predict`) needs none, so `GraphModel` skipping it is exact
        return Dependence(((0, 1),), sum=True)

    def own_gains(self, op):
        return own_sum(MOVES_COORDINATES)

    # ----- structural zeros: the stack with one more entry -----------------------------------------------------------

    def defn(self, op):
        stack, step = appended(op)
        fold = term.Fold(step.labels, step, stack, op.attrs["depth"])
        return term.Defn(fold, lambda xs, w, ctx: depth_push(*xs))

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

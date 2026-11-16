"""depth_push: appends a block's sum to the depth stack that is its input 0, once per block (Block AttnRes).

The stream update of a depth stack (`depth_stack`): where a residual adds a block's branch into the stream, a push
writes the block's own sum (e.g. the sum of its sublayers' outputs) as a new entry, which every later read of the stack
mixes. A fixed shift into a new slot: the executor needs no layer index (it concatenates along the entries axis).

Each entry is one block's sum, so the stack's scale stays its entries' (a push is required to stay within it). The
stack's change per step is that of its uniform mixture over the entries (`depth_stack`): this op adds the change of
the n blocks' sums, each 1/n of the mixture (claims.depthmix_uniform_weights), summed over the blocks as a residual
sums its branches (`rules.depth_coherence`). The pushed sum's gradient is the stack's (an entry's: the sum over every
later read of the stack, `solve._repeated_reads`, reaching this op through the stream's single gradient).
"""
from __future__ import annotations

from .. import provenance, rulelang
from ..assumptions import Stated
from ..capture import join_scaled, leading_indices
from ..exponents import mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const
from ..rulelang import G, Cat, Change, Do, Input, Need, Require, Str, Sub, Sum, SumGains, Var
from ..rulelang import semantics
from .base import (MOVES_COORDINATES, POSITION_WISE, Dependence, DepthShare, Primitive, Sums, backward_sum,
                   gradient_formed, own_sum, same_axes)
from .dependence import Gather
from .depth_stack import DepthStack, _count_key, stack_start, uniform_weight

STACK, ENTRY, DEPTH = Input(0), Input(1), Need(Var("stack_depth"), "the stream's depth")

SMALLER_ENTRIES = Stated(
    "depth entries below the first",
    "the pushed entries e sit below the stack's first entry x on some ray (e.g. no norm after a read, a multiplier on "
    "the pushed sums): a zero-query read of n entries is then max(x / n, e n^-1/2), the rules read x n^-1/2, so the "
    "reads, the norms after them and the gradients through them may be under-stated (not derived)")


class DepthPush(Gather, Primitive):
    kind = "depth_push"
    affine = True
    first_step_excluded = (
        "writes an entry of the depth stack, an axis the first-step `Stat` does not carry (see depth_stack)")
    stream_role = "update"

    def axis_links(self, op):
        return same_axes(op, [0, 1])

    builders = ("depth_push",)

    sums = Sums.DECLARED

    def position_map(self, op):
        return POSITION_WISE  # appends one position's block sum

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
        return graph._op(DepthPush.kind, (stack, entry), stack.dims, name)

    def capture_law(self, op, laws, scales):
        return join_scaled(laws, [scales[t.name] for t in op.inputs])

    def capture_inputs(self, op, laws, scales):
        return leading_indices([scales[t.name] for t in op.inputs])

    def capture_write_scale(self, op, scales):
        return scales[op.inputs[1].name]

    def capture_write_inputs(self, op, laws, scales):
        return self.capture_inputs(op, laws, scales)

    # ----- theory ----------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "depth_push",
        # the stack's scale is its entries' (the start's): the representative block reads it before this push
        forward=Do(Require(Sub(ENTRY, STACK), "{name}: the pushed entry stays within the stack's entry scale"), STACK),
        # the n blocks' sums, each 1/n of the mixture, summed over the blocks with the channel's depth coherence
        delta=Cat(Change(0), Sum(Change(1), SumGains(DEPTH, Str("depth_how")), uniform_weight(DEPTH))),
        backward=(G, G))                    # the stack's gradient, and the new entry's (an entry's: the stack's)
    claims = rule_set.claims()

    def depth_share(self, op, derivation):
        """The n entries as the rules hold them (`Primitive.depth_rules`): no sum at init (each its own slot), per step the
        uniform mixture's change summed coherently. One entry's share whatever the depth: a push fades only with its entry."""
        stack, entry = op.inputs
        forward = derivation.forward
        each_change = derivation.delta[entry.name]
        required, changes = self.depth_rules(op, derivation, [None, each_change])
        (init,) = required
        return DepthShare(stack, (entry,), forward[entry.name], each_change, init + forward[stack.name],
                          mono_max(changes) if changes else None,
                          "no sum: each entry its own slot of the stack, the forward rule",
                          "the uniform mixture's change, each entry 1/n summed coherently, "
                          "claims.DEPTHMIX_UNIFORM_WEIGHTS and claims.RESIDUAL_DEPTH_SUMS (2)")

    def carried(self, op):
        return op.inputs

    def upstream_stated(self, op, d, optimizer):
        """`SMALLER_ENTRIES` where the pushed entry is below the stack on some ray."""
        from ..solve import above_somewhere       # cycle: solve imports the primitives
        stack, entry = (d.forward[t.name] for t in op.inputs)
        return (SMALLER_ENTRIES,) if above_somewhere(stack, entry) else ()

    def dependence(self, op):
        return Dependence()     # the stack and the entry in their own slots: the mean of their second moments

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

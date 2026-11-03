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

from .. import provenance, rules
from ..capture import join_scaled, leading_indices
from ..claims import DEPTHMIX_UNIFORM_WEIGHTS
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const
from .base import MOVES_COORDINATES, Dependence, DepthShare, Primitive, Sums, backward_sum, gradient_formed, own_sum
from .dependence import Gather
from .depth_stack import DepthStack, _count_key, stack_start


class DepthPush(Gather, Primitive):
    kind = "depth_push"
    affine = True
    first_step_excluded = (
        "writes an entry of the depth stack, an axis the first-step `Stat` does not carry (see depth_stack)")
    stream_role = "update"
    claims = ("DEPTHMIX_UNIFORM_WEIGHTS",)

    builders = ("depth_push",)

    sums = Sums.DECLARED

    def sum_rule(self, op, d):
        """Its forward concatenates; backward, an entry's gradient sums the reads of every later block over the stack's
        depth (`solve._repeated_reads`: independent at init, read aligned in training, `backward_sum`)."""
        if not gradient_formed(op, d, 0):
            return ()
        return (backward_sum("stack gradient", stack_start(op.inputs[0]).attrs["depth"], d),)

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
    def forward(self, op, xs, p, ctx):
        stack, entry = xs
        # the stack's scale is its entries' (the start's): the representative block reads it before this push
        ctx.require_le(entry - stack, ONE, f"{op.output.name}: the pushed entry stays within the stack's entry scale")
        return [stack]

    def delta(self, op, xs, dxs, p, ctx):
        start = stack_start(op.inputs[0])
        depth = start.attrs["depth"]
        (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=depth)
        # the n blocks' sums, each 1/n of the mixture, summed over the blocks with the channel's depth coherence
        tied = rules.stream_depth_tied(op, ctx.assumptions)
        gains = rules.sum_gains(depth, rules.depth_coherence(ctx.channel, tied))
        return rules._keep(dxs[0], *(rules._sum(dxs[1], gain, weight) for gain in gains))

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

    def backward(self, op, xs, g, p, factor, a):
        return [g, g]                       # the stack's gradient, and the new entry's (an entry's: the stack's)

    def carried(self, op):
        return op.inputs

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

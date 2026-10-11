"""depth_push: appends a block's sum to the depth stack that is its input 0, once per block (Block AttnRes).

The stream update of a depth stack (`depth_stack`): where a residual adds a block's branch into the stream, a push
writes the block's own sum (e.g. the sum of its sublayers' outputs) as a new entry, which every later read of the stack
mixes. A fixed shift into a new slot: the executor needs no layer index (it concatenates along the entries axis).

Each entry is one block's sum, so the stack's scale stays its entries' (a push is required to stay within it). The
stack's change per step is that of its uniform mixture over the entries (`depth_stack`): this op adds the change of
the n blocks' sums, each 1/n of the mixture (claims.depthmix_uniform_weights), summed over the blocks as a residual
sums its branches: a change set directly by a block's own update ("shared") with the depth coherence of the blocks'
shared direction, one rotated by a block's own random weights ("local") with the local depth coherence, one inherited
from the stack ("prop") as a random sum. The pushed sum's gradient is the stack's (an entry's: the sum over every
later read of the stack, `solve._repeated_reads`, reaching this op through the stream's single gradient).
"""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import Coherence
from ..claims import DEPTHMIX_UNIFORM_WEIGHTS
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor
from .base import Primitive
from .depth_stack import DepthStack, _count_key, stack_start


class DepthPush(Primitive):
    kind = "depth_push"
    first_step_excluded = (
        "writes an entry of the depth stack, an axis the first-step `Stat` does not carry (see depth_stack)")
    stream_role = "update"

    claims = ("DEPTHMIX_UNIFORM_WEIGHTS",)

    builders = ("depth_push",)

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
        if entry.position_sizes != stack.position_sizes[:-1]:
            raise ValueError(f"depth_push {name}: entry requires the stack position layout")
        return graph._op(DepthPush.kind, (stack, entry), stack.dims, name,
                         position_axes=stack.position_axes, position_sizes=stack.position_sizes)

    # ----- theory ----------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        stack, entry = xs
        # the stack's scale is its entries' (the start's): the representative block reads it before this push
        ctx.require_le(entry - stack, ONE, f"{op.output.name}: the pushed entry stays within the stack's entry scale")
        return [stack]

    def delta(self, op, xs, dxs, p, ctx):
        a = ctx.assumptions
        start = stack_start(op.inputs[0])
        depth = start.attrs["depth"]
        (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=depth)
        # the n blocks' sums, each 1/n of the mixture, summed over the blocks with the channel's depth coherence (any
        # other channel, e.g. a noise drawn independently per block, is a random sum)
        how = {rules.Channel.SHARED: a.depth_alignment, rules.Channel.LOCAL: a.local_depth_alignment}.get(
            ctx.channel, Coherence.INDEPENDENT)
        gains = rules.sum_gains(depth, how, start.attrs.get("dilution", ONE))
        return rules._keep(dxs[0], *(rules._sum(dxs[1], gain, weight) for gain in gains))

    def backward(self, op, xs, g, p, factor, a):
        return [g, g]                       # the stack's gradient, and the new entry's (an entry's: the stack's)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return mono_max([v for v in ins if v is not None])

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
    def position_lengths(self, op, inputs, ctx):
        return inputs[0][:-1] + (inputs[0][-1] + 1,)

    def position_layout(self, op, inputs):
        return inputs[0]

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
        new = model.tape.linear_map(entry, lambda a: a.unsqueeze(2), axes)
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

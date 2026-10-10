"""depth_stack: starts a depth stack, a stream whose state is the list of what its blocks wrote (Block AttnRes).

A residual stream carries one tensor that every block adds into. A depth stack carries the list of its sources: its
input x as the first entry (e.g. the token embedding), then one entry per block, appended by `depth_push` (the block's
own sum); blocks read it only through learned mixtures over the entries (`depth_read`). Its depth (number of blocks,
``depth``) grows like a residual stream's; the entries are implicit like key positions (executed as an extra axis
after the positions: (batch, positions, entries, *features)), so the stack has x's feature dims.

Theory (the stream's single scale per tensor, as for a residual stream):
* scale: that of its entries (the start's input; each push is required to stay within it);
* change per step: that of the stack's uniform mixture over its entries, (1/n) sum_s dv_s, which is what a read at
  uniform weights sees. The entries keep each block's sum separately, so the depth sum is done where an entry is
  written, the only place its change channels are known: the first entry contributes 1/n of its change here, a block's
  sum its change summed over the n blocks with each channel's depth coherence, times 1/n (`depth_push`, as a residual
  sums its branches). An entry's own change (at most one block's) is that of the written tensor, checked there;
* gradient: that of an entry. Every entry is read by every later read of the stack (`keeps_history`): the gradient a
  read of the representative block sends to the stack sums over its copies in the later blocks
  (`solve._repeated_reads`), and what is written into the stack (x here, a block's sum at `depth_push`) gets it.
"""
from __future__ import annotations

from .. import rules
from ..claims import DEPTHMIX_UNIFORM_WEIGHTS
from ..exponents import ONE, Mono
from ..graph import Graph, Tensor
from .base import Primitive


def stack_start(t: Tensor):
    """The depth_stack op of the stream ``t`` is a view of, or None if ``t`` is not part of one."""
    try:
        start = Graph.stream_of(t)
    except ValueError:
        return None
    return start.producer if start.producer.kind == DepthStack.kind else None


def stack_depth(t: Tensor) -> Mono:
    """How the number of entries of the depth stack ``t`` grows (its stream's depth; ONE outside a stream)."""
    start = stack_start(t)
    return ONE if start is None else start.attrs["depth"]


class DepthStack(Primitive):
    kind = "depth_stack"
    first_step_excluded = (
        "the stack's entries (one per block) are an axis the first-step `Stat` does not carry: reads mix them "
        "with weights and parameters see batch x seq x entries uses")
    stream_role = "start"

    claims = ("DEPTHMIX_UNIFORM_WEIGHTS",)

    builders = ("depth_stack",)

    @staticmethod
    def depth_stack(graph: Graph, x: Tensor, name: str, depth: Mono = ONE, dilution: Mono | None = None) -> Tensor:
        """Start a depth stack whose first entry is ``x``, through ``depth`` repeated blocks (e.g.
        ``Mono.of(depth=1)``; the frontend sets it from the stack of blocks that reads it). As for a residual stream,
        the graph describes ONE representative block: the ops after this one that read the stack, up to its last
        `depth_push`, are repeated ``depth`` times. ``dilution``: K, where K^-1/2 is the relative size of the direction
        the blocks' backward signals share (default: the graph's ``depth_dilution``)."""
        return graph._op(DepthStack.kind, (x,), x.dims, name, depth=depth,
                         dilution=graph.depth_dilution if dilution is None else dilution)

    # ----- theory: the first entry; what it is read as is `depth_read`'s ---------------------------------------------
    def forward(self, op, xs, p, ctx):
        return [xs[0]]

    def additive_alternatives(self, op, xs, p, ctx):
        return xs[0]

    def delta(self, op, xs, dxs, p, ctx):
        # the first entry is one of the n entries of the stack's uniform mixture (claims.depthmix_uniform_weights)
        (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=op.attrs["depth"])
        return rules._keep(rules._sum(dxs[0], weight))

    def backward(self, op, xs, g, p, factor, a):
        return [g]                          # the first entry's gradient: the stack's

    def stream_depth(self, op):
        return op.attrs["depth"]

    def keeps_history(self, op):
        return True                         # every entry is read by every later read of the stack

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    # ----- structural zeros: the first entry is x --------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    # ----- execution -------------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        return depth_stack(xs[0])

    def predict(self, op, xs, ctx):
        ctx.notes[_count_key(op.output)] = 1          # entries written so far, for the reads (one prediction pass)
        return xs[0]

    def limit(self, op, model, xs, layer, name):
        return model.tape.linear_map(xs[0], model.fn(op), ("B", "P", "N") + tuple(op.output.dims), name)

    # ----- the torch frontend ----------------------------------------------------------------------------------------
    def traced(self):
        return (depth_stack,)

    def trace(self, builder, node, args):
        from ..frontend import Axis, FrontendError, Value
        x = args[0]
        if [a.role for a in x.axes[:2]] != ["batch", "pos"] or any(a.role != "feat" for a in x.axes[2:]):
            raise FrontendError(f"{node.name}: depth_stack of a tensor not laid out (batch, positions, *features)")
        # its depth is set by the stack of blocks that reads it (the frontend's stream adoption)
        t = builder.g.depth_stack(x.tensor, node.name)
        return Value(t, x.axes[:2] + [Axis("pos")] + x.axes[2:])

    def conformance_case(self):
        from .depth_read import attnres_case
        return attnres_case(axes=("depth",), optimizers=("muon",))      # the shared graph, measured once per setting


def _count_key(t: Tensor) -> tuple:
    """`Context.notes` key of the number of entries a depth stack holds during one prediction pass."""
    start = stack_start(t)
    return ("depth_stack entries", start.output.name if start is not None else t.name)


def depth_stack(x):
    """A depth stack holding ``x`` (batch, positions, *features) as its first entry: (batch, positions, 1, *features).
    The torch-level function a model calls; the frontend traces it to a depth_stack op."""
    return x.unsqueeze(2)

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
  (`solve._repeated_reads`). The early entries (x, the first blocks' sums) are read by nearly every block, the early
  reads weighing them most: every gradient is read at theirs, the largest (`earliest_gradient`, `EARLY_READS`).
"""
from __future__ import annotations

from .. import rulelang
from ..assumptions import Stated
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import scaled
from ..rulelang import DX, G, X, Attr, Expr, Need, Sum, Term, claim
from .base import MOVES_COORDINATES, POSITION_WISE, Dependence, Primitive, Sums, own_first, same_axes
from .dependence import Gather


def uniform_weight(sources: Expr) -> Term:
    """One entry's weight in the stack's uniform mixture over ``sources`` many (claims.depthmix_uniform_weights)."""
    return Term(claim("DEPTHMIX_UNIFORM_WEIGHTS", sources=sources), 0, 1)


UNIFORM_WEIGHT = uniform_weight(Need(Attr("depth"), "attrs[depth]"))

EARLY_READS = Stated(
    "depth stack early reads",
    "an entry's gradient at init is H_s^2 = A^2 + sum_{l>s} share_l^2 H_l^2 (linear in training), share_l read as the "
    "representative read's at l sources: at share l^-1/2 (l^-1 in training: zero queries, a norm after each read, "
    "entries at one scale) H_s ~ H_L (L/s)^(c/2), read at c = 1 (c > 1, e.g. GELU's K <= 1.07, adds L^((c-1)/2)); "
    "at l^-1 or less H_s ~ H_L; in between over-stated. Every gradient is read at the earliest entries' with the "
    "representative forward, over-stating the reads' own (block 1's read mixes one source) and a depth-tied "
    "parameter's sum over its copies")


def stack_start(t: Tensor):
    """The starting op of the depth stack ``t`` is a view of."""
    return Graph.stream_of(t).producer


def stack_depth(t: Tensor) -> Mono:
    """How the number of entries of the depth stack ``t`` grows."""
    return stack_start(t).attrs["depth"]


class DepthStack(Gather, Primitive):
    kind = "depth_stack"
    affine = True
    first_step_excluded = (
        "the stack's entries (one per block) are an axis the first-step `Stat` does not carry: reads mix them "
        "with weights and parameters see batch x seq x entries uses")
    stream_role = "start"
    assumes = (EARLY_READS,)

    def axis_links(self, op):
        return same_axes(op, [0])

    builders = ("depth_stack",)

    sums = Sums.NONE  # starts a depth stack; its reads are summed by depth_read

    def position_map(self, op):
        return POSITION_WISE  # its entries are one position's block sums

    @staticmethod
    def depth_stack(graph: Graph, x: Tensor, name: str, depth: Mono = ONE) -> Tensor:
        """Start a depth stack whose first entry is ``x``, through ``depth`` repeated blocks (e.g.
        ``Mono.of(depth=1)``; the frontend sets it from the stack of blocks that reads it). As for a residual stream,
        the graph describes ONE representative block: the ops after this one that read the stack, up to its last
        `depth_push`, are repeated ``depth`` times."""
        return graph._op(DepthStack.kind, (x,), x.dims, name, depth=depth)

    def capture_law(self, op, laws, scales):
        return laws[0]

    # ----- theory: the first entry; what it is read as is `depth_read`'s ---------------------------------------------
    rule_set = rulelang.RuleSet(
        "depth_stack",
        forward=X,
        # the first entry is one of the n entries of the stack's uniform mixture (claims.depthmix_uniform_weights)
        delta=Sum(DX, UNIFORM_WEIGHT),
        backward=(G,),                      # the first entry's gradient: the stack's, at its earliest entries
        forward_homogeneity="forwardPrim_depthStack_homogeneous")
    claims = rule_set.claims()

    def stream_depth(self, op):
        return op.attrs["depth"]

    def keeps_history(self, op):
        return True                         # every entry is read by every later read of the stack

    def earliest_gradient(self, op, g, reads):
        """`EARLY_READS`: the per-copy gradient times the sum's gain squared, at least ``g``."""
        return mono_max([g] + [gx + gain + gain for gx, gains in reads for gain in gains])

    def carried(self, op):
        return op.inputs

    def value_preserving_inputs(self, op):
        return (0,)                         # its input as the stack's one entry (`run`: an unsqueeze)

    def held_coordinates(self, op, held):
        return held                         # each entry where it was

    def dependence(self, op):
        return Dependence()     # the identity

    def own_gains(self, op):
        return own_first(MOVES_COORDINATES)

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
    def lipschitz(self, op, xs, weight, ctx):
        return scaled(xs[0])                        # x as the stack's one entry (a slot per entry)

    def run(self, op, xs, w, ctx):
        return depth_stack(xs[0])

    def predict(self, op, xs, ctx):
        ctx.notes[_count_key(op.output)] = 1          # entries written so far, for the reads (one prediction pass)
        return xs[0]

    def limit(self, op, model, xs, layer, name):
        return model.fixed_map(xs[0], model.fn(op), ("B", "P", "N") + tuple(op.output.dims), name)

    # ----- the torch frontend ----------------------------------------------------------------------------------------
    def traced(self):
        return (depth_stack,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Axis, Value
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
    return ("depth_stack entries", start.output.name)


def depth_stack(x):
    """A depth stack holding ``x`` (batch, positions, *features) as its first entry: (batch, positions, 1, *features).
    The torch-level function a model calls; the frontend traces it to a depth_stack op."""
    return x.unsqueeze(2)

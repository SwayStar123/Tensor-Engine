"""depth_stack: starts a depth stack, a stream whose state is the list of what its blocks wrote (Block AttnRes).

A residual stream carries one tensor that every block adds into. A depth stack carries the list of its sources: its
input x as the first entry (e.g. the token embedding), then one entry per block, appended by `depth_push` (the block's
own sum); blocks read it only through learned mixtures over the entries (`depth_read`). Its depth (number of blocks,
``depth``) grows like a residual stream's; the entries are implicit like key positions (executed as an extra axis
after the positions: (batch, positions, entries, *features)), so the stack has x's feature dims.

Theory: the stack stands for its state, the sum of its entries, which is a residual stream with factor 1 (a read at a
zero query is exactly that sum over n, claims.DEPTHMIX_UNIFORM_WEIGHTS):
* scale: that of its start x, which the entries summed over depth must stay within (`depth_push`, as a residual's
  branches);
* change per step: x's change plus the entries' changes summed over the blocks with each channel's depth coherence
  (`depth_push`);
* gradient: that of an entry. Every entry is read by every later read of the stack (`earliest_gradient`): the gradient a
  read of the representative block sends to the stack sums over its copies in the later blocks
  (`solve._repeated_reads`). A read at block l is the state over l; a normaliser after it cancels the 1/l, so the
  gradient it sends an entry is the same at every l and the representative's sum over the L copies bounds every
  entry's (fewer later reads; the read's own gradient still goes as l, its query's as the writes so far:
  `depth_read.STATE_DIRECTION`). Where none does (`solve.profiled_reads`), the early reads weigh the early entries
  most: every gradient is read at theirs (`earliest_gradient`, `EARLY_READS`).
"""
from __future__ import annotations

from .. import rulelang
from ..assumptions import Stated
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import scaled
from ..rulelang import DX, G, X
from ..index_maps import position_wise
from .base import first_order, MOVES_COORDINATES, Dependence, Primitive, Sums, own_first, same_axes
from .dependence import Gather


EARLY_READS = Stated(
    "depth stack early reads",
    "a read of a depth stack at block l is its state over l (a zero query; a random one within a constant), so where "
    "the loss sees the read's scale (no normaliser after it, `solve.profiled_reads`) the early blocks read up to L / l "
    "above the representative read and send each entry their gradient over l: at a consumer linear in the read an "
    "entry's gradient sums sum_{l>s} G / l: at init the earliest entries' is L^1/2 above the typical entry's, in "
    "training (coherent) within a log of it; every gradient is read at theirs, the representative per-copy gradient "
    "G / L times the stack's depth (a bound at any coherence up to that log). The early blocks' forward is not "
    "derived: the reads, the maps after them and the gradients through them may be under-stated")


def stack_start(t: Tensor):
    """The starting op of the depth stack ``t`` is a view of."""
    return Graph.stream_of(t).producer


def stack_depth(t: Tensor) -> Mono:
    """How the number of entries of the depth stack ``t`` grows."""
    return stack_start(t).attrs["depth"]


class DepthStack(Gather, Primitive):
    kind = "depth_stack"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    affine = True
    first_step_excluded = (
        "the stack's entries (one per block) are an axis the first-step `Stat` does not carry: reads mix them "
        "with weights and parameters see batch x seq x entries uses")
    stream_role = "start"

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        return same_axes(op, [0])

    builders = ("depth_stack",)

    sums = Sums.NONE  # starts a depth stack; its reads are summed by depth_read

    def index_map(self, op):
        return position_wise(op)  # its entries are one position's block sums

    @staticmethod
    def depth_stack(graph: Graph, x: Tensor, name: str, depth: Mono = ONE) -> Tensor:
        """Start a depth stack whose first entry is ``x``, through ``depth`` repeated blocks (e.g.
        ``Mono.of(depth=1)``; the frontend sets it from the stack of blocks that reads it). As for a residual stream,
        the graph describes ONE representative block: the ops after this one that read the stack, up to its last
        `depth_push`, are repeated ``depth`` times."""
        return graph._op(DepthStack.kind, (x,), x.dims, name, depth=depth)

    def capture_law(self, op, laws, scales):
        return laws[0]

    # ----- theory: the state's start; what it is read as is `depth_read`'s -------------------------------------------
    rule_set = rulelang.RuleSet(
        "depth_stack",
        forward=X,
        delta=DX,
        backward=(G,),                      # the first entry's gradient: the stack's
        forward_homogeneity="forwardPrim_depthStack_homogeneous")
    claims = rule_set.claims()

    def stream_depth(self, op):
        return op.attrs["depth"]

    def earliest_gradient(self, op, g, reads):
        """`EARLY_READS`: the per-copy gradient times the stack's depth, at least ``g``."""
        return mono_max([g] + [gx + op.attrs["depth"] for gx in reads])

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

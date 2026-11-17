"""score_bias: a learned table b (rows, *dims) added to a pairwise (query, key) tensor, entry (q, k) reading row
``index[q][k]`` of a fixed index table (-1: no added bias): a learned score bias, e.g. T5's
relative-position buckets.

Theory: `Bias`'s rules. Each score entry adds one table entry, so the output, its change and the gradient to the scores
are a bias's (claims.ADD_FORWARD / ADD_BOUND / ADD_BACKWARD); a row's gradient sums over the pairs and the batch that
read it (claims.BROADCAST_BACKWARD_SUM). The rows are a fixed count read at a fixed table, so the pairs per row are
constants at the traced length (they are not a law over a growing position axis).
"""
from __future__ import annotations

import numpy as np

from ..errors import DerivationError, LimitRefusal
from ..graph import DENSE, Dim, Graph, Tensor
from ..lipschitz import OpBound, const, extent
from ..position_cov import PositionCov
from .base import (ALL, KEYS, POSITION, SHIFTS, Dependence, PositionMap, Primitive, passes, weight_std,
                   param_axes, same_axes, suffix_axes)
from .bias import Bias


# finite-size allowance (`validate.off`): d_model 32-512 (ratios to 16) with fixed scores over SEQ positions, whose
# slopes settle closer than a block's
SCORE_BIAS_SIZES = 0.2
SEQ = 5                                     # the conformance graph's (query, key) extent, fixed by its index table


class ScoreBias(Bias):
    kind = "score_bias"
    builders = ("score_bias",)
    claims = ()                             # its rule set's are Bias's
    first_step_excluded = ("its rows are read by unequal numbers of (query, key) pairs, and a random table makes the "
                           "scores of a query's row dependent, against the i.i.d. score rows the softmax's law assumes")

    def axis_links(self, op):
        dims = param_axes(op, "out_dims")[1:]           # stored (rows, *dims), dims a suffix of x's
        return same_axes(op, [0]) + suffix_axes(len(op.inputs[0].dims), dims)

    def position_map(self, op):
        # not Bias's True: a (query, key) table row by relative position
        return PositionMap()

    @staticmethod
    def score_bias(graph: Graph, x: Tensor, name: str, rows: Dim, index: tuple[tuple[int, ...], ...],
                   dims: tuple[Dim, ...] = (), zero_init: bool = True, param_name: str | None = None) -> Tensor:
        """Add the learned table, stored (``rows``, *``dims``), ``dims`` a suffix of the pairwise ``x``'s (none: shared
        by every dim). ``rows`` is a fixed dim; the queries and keys are fixed counts (a table over growing positions
        needs its row-exposure law) in the canonical (batch, query, key, *dims) layout."""
        if graph.seq.powers or graph.positions.powers:
            raise DerivationError(f"score bias {name}: a fixed index table over growing positions ({graph.positions} "
                                  f"queries, {graph.seq} keys) needs its row-exposure law")
        if x.physical_layout is not None:
            raise DerivationError(f"score bias {name}: scores in the physical layout {x.physical_layout}")
        if rows.size.powers:
            raise DerivationError(f"score bias {name}: its rows {rows} must be a fixed count, not scale")
        if not index or not index[0]:
            raise ValueError(f"score bias {name}: an empty index table")
        read = {row for keys in index for row in keys}
        if len({len(keys) for keys in index}) != 1 or min(read) < -1 or (
                rows.base_size is not None and max(read) >= rows.base_size):
            raise ValueError(f"score bias {name}: index must be a rectangular (query, key) table of rows of {rows} "
                             "or -1")
        dims = graph._suffix(x, dims) if dims else ()
        stored = (rows, *dims)
        p = graph._param(param_name or name, stored, zero_init=zero_init, shared=param_name is not None)
        return graph._op(ScoreBias.kind, (x,), x.dims, name, param=p,
                         index_table=tuple(tuple(int(row) for row in keys) for keys in index),
                         uses=graph._parameter_uses(x, dims, name=name))

    def validate_shape(self, op, ctx) -> None:
        if max(row for keys in op.attrs["index_table"] for row in keys) >= ctx.size(op.param.out_dims[0]):
            raise ValueError(f"score bias {op.output.name}: its index table reads beyond the {op.param.out_dims[0]} "
                             "rows")

    def dependence(self, op):
        return Dependence()     # its input plus a table entry per pair: no operand pair (the table is no lineage source)

    def law(self, op, ins, sweep):
        # Bias's, but a random table read at some pairs only (-1: none) leaves a different variance at the others
        skips = any(row < 0 for keys in op.attrs["index_table"] for row in keys)
        return None if skips and op.param.name not in sweep.out.zero else super().law(op, ins, sweep)

    def predict(self, op, xs, ctx):
        """x plus the table entry its pair reads (independent of x), averaged over the keys: queries t, u share it at a
        key where both read one row; queries of equal table rows are exchangeable. The per-pair variance is noted for
        the softmax, whose rows average it over their visible keys (`softmax.visible_scores`)."""
        index = np.asarray(op.attrs["index_table"])
        if len(index) != xs[0].positions:
            raise DerivationError(f"{op.output.name}: an index table of {len(index)} query rows for "
                                  f"{xs[0].positions} positions")
        variance = weight_std(op, ctx) ** 2
        shared = ((index[:, None, :] == index[None, :, :]) & (index[:, None, :] >= 0)).mean(axis=2)
        ctx.notes[op.output] = variance * (index >= 0)      # per pair, for the softmax's visible keys (`visible_scores`)
        return xs[0].plus(PositionCov.from_matrix(variance * shared, index))

    def invariance(self, op, out, copies):
        # a change of b is a shift constant along the keys where each query reads one row, the same everywhere where
        # the whole table reads one
        index = op.attrs["index_table"]
        invisible = (POSITION in out and len({row for keys in index for row in keys}) == 1
                     or KEYS in out and all(len(set(keys)) == 1 for keys in index))
        return [passes(out, SHIFTS), ALL if invisible else passes(out)]

    lipschitz_layouts = Primitive.lipschitz_layouts      # its rule reads features on the trailing axes

    def lipschitz(self, op, xs, weight, ctx):
        # a slot adds rows of b (none at a -1 entry), each of RMS at most sqrt(R) RMS(b) over the R rows whatever the
        # read counts; RMS(b) is its norm (its stored axes all written: one column, `param_geometry.ParamNorm`)
        rows = extent(ctx, op.param.out_dims[:1]) ** 0.5
        return OpBound(("rms",), (const(1.0),), xs[0].size_in("rms") + rows * weight, weight=rows)

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.indexed_bias(xs[0], w, op.attrs["index_table"])

    # `coherence_sign` is Bias's (a score is read by a softmax, a trained matrix only through ``own``); it is not
    # derived for a table row shared by several pairs, whose update sums over them

    first_step = Primitive.first_step       # excluded (`first_step_excluded`)

    def limit(self, op, model, xs, layer, name):
        from .. import torch_ops
        parameter = model.param(op, layer)
        scores = xs[0]
        if scores.axes[:3] != ("B", "P", "K"):
            raise LimitRefusal(f"{name}: score_bias needs pairwise (B, P, K) scores, got axes {scores.axes}")
        copies = tuple(axis for axis in scores.axes if isinstance(axis, Dim) and axis not in parameter.axes)
        gathered = model.fixed_map(
            parameter, lambda table: torch_ops.indexed_bias(scores.zeros(model.dtype), table, op.attrs["index_table"]),
            scores.axes, f"{name}.gather", sums=copies)
        return model.tape.add(scores, gathered, name)

    def conformance_case(self):
        from ..validate import ConformanceCase, powered_seeds
        base = {"feats": 16, "d_model": 32, "heads": 2, "head_dim": 16, "buckets": 4, "classes": 8}
        return ConformanceCase(conformance_graph, allowance=SCORE_BIAS_SIZES,
                               kwargs=(("ratios", (1, 4, 16)), ("seq", SEQ), ("batch", 4), ("seeds", powered_seeds(12)),
                                       ("base", base)))


def conformance_graph() -> Graph:
    """Causal attention whose scores get a random (bucket, head) table read at the buckets min(query - key, 3) (the
    masked pairs read none), the heads growing with width."""
    g = Graph()
    feats, d, classes = g.dim("feats"), g.dim("d_model", width=1), g.dim("classes")
    heads, head_dim, buckets = g.dim("heads", width=1), g.dim("head_dim"), g.dim("buckets", base_size=4)
    # dense: test_liveness draws every input dense, so a one-hot input (unit gain per column) saturated a softmax row
    # to an exact 1 (a rounding zero gradient) at seed 2
    h = g.linear(g.input("x", feats, encoding=DENSE), d, "embed")
    q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    index = [[min(query - key, 3) if key <= query else -1 for key in range(SEQ)] for query in range(SEQ)]
    biased = g.score_bias(scores, "biased", buckets, index, (heads,), zero_init=False, param_name="rel")
    g.loss(g.linear(g.reshape(g.attend(g.softmax(biased, "probs"), v, "attn"), (d,), "merge"), classes, "W_o"))
    return g

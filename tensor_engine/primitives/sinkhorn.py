"""sinkhorn: the Sinkhorn-Knopp projection of exp(logits) onto doubly-stochastic matrices over two fixed dims.


DeepSeek-style finite mHC projection: a softmax along the columns' dim (each row) plus eps, then normalising
each column (dividing by its sum + eps), then ``iters - 1`` more (row, column) rounds, so it ends with a column
normalisation: every column sums to 1 (up to eps), every row approximately. Uses: mHC's residual mixing (a
doubly-stochastic matrix is an l2 contraction closed under products, `primitives.hyper_residual`), optimal-transport
attention (Sinkformer-style doubly-stochastic weights) and balanced assignment matrices.

Theory like softmax: the logits must be O(1) (bounded range); the entries are then Theta(1/n) (claims.SINKHORN_ENTRIES,
two-sided) and the derivative ~ v/n (claims.SINKHORN_STEP_DERIVATIVE, an upper bound composed over the steps).
"""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import Stated
from ..claims import SINKHORN_ENTRIES, SINKHORN_STEP_DERIVATIVE
from ..exponents import mono_max
from ..graph import Dim, Graph, Tensor
from .base import Primitive

BOUNDED_LOGITS = Stated(
    "bounded sinkhorn logits",
    "the logits' range over the matrix is O(1) (log kappa bounded independently of the scaling axes), so every entry "
    "of the projection is Theta(1/n) (claims.SINKHORN_ENTRIES) and the derivative's constant C(kappa, iters) of "
    "claims.SINKHORN_STEP_DERIVATIVE is O(1); logits whose range grows (a sharpening assignment) make the entries "
    "and the derivative rules under-estimates")

NEGLIGIBLE_EPS = Stated(
    "negligible sinkhorn eps",
    "a finite epsilon-regularized Sinkhorn projection is treated as having fixed row and column sums when that structural "
    "promise is used; its nonzero residual depends on the op's eps and iteration count and is assumed below every copy "
    "deviation it multiplies (`claims.FIXED_SUM_ANNIHILATION`)")


def sinkhorn_project(logits, iters: int = 20, eps: float = 1e-6):
    """DeepSeek's order over the last two dims (rows, cols): softmax over cols + eps, normalise the columns, then
    iters - 1 rounds of (rows, columns): every column ends summing to 1 (up to eps)."""
    x = logits.softmax(dim=-1) + eps
    x = x / (x.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        x = x / (x.sum(dim=-1, keepdim=True) + eps)
        x = x / (x.sum(dim=-2, keepdim=True) + eps)
    return x


def sinkhorn(logits, iters: int = 20, eps: float = 1e-6):
    """torch-level Sinkhorn projection over the last two dims of ``logits`` (..., n, n) (`sinkhorn_project`)."""
    return sinkhorn_project(logits, iters, eps)


class Sinkhorn(Primitive):
    kind = "sinkhorn"
    first_step_excluded = (
        "the Sinkhorn projection is an iteration of row and column normalisations: its backward map has no "
        "Gaussian closed form (claims.SINKHORN_STEP_DERIVATIVE is an upper bound composed over the "
        "iterations)")
    assumes = (BOUNDED_LOGITS,)

    claims = ("SINKHORN_ENTRIES", "SINKHORN_STEP_DERIVATIVE")

    builders = ("sinkhorn",)

    @staticmethod
    def sinkhorn(graph: Graph, logits: Tensor, rows: Dim, cols: Dim, name: str, iters: int = 20,
                 eps: float = 1e-6) -> Tensor:
        """Sinkhorn projection of exp(logits) over its last two dims ``(rows, cols)`` (of equal sizes), ``iters``
        (row, column) rounds ending with a column normalisation (DeepSeek's mHC kernel)."""
        if logits.dims[-2:] != (rows, cols):
            raise ValueError(f"sinkhorn {name}: {logits.name}'s last two dims must be {(rows, cols)}, not "
                             f"{logits.dims}")
        if rows.size != cols.size:
            raise ValueError(f"sinkhorn {name}: a doubly-stochastic matrix needs rows and cols of one size")
        if iters < 1:
            raise ValueError(f"sinkhorn {name}: iters must be >= 1")
        return graph._op(Sinkhorn.kind, (logits,), logits.dims, name, rows=rows, cols=cols, iters=iters, eps=eps)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        rules._bounded(ctx, op, xs[0], "input")
        # entries in [1/(n kappa^2), kappa^2/n] for logits of range log kappa (claims.SINKHORN_ENTRIES)
        return SINKHORN_ENTRIES.exponent(size=op.attrs["rows"].size)

    def delta(self, op, xs, dxs, p, ctx):
        dx = dxs[0]
        if dx is None:
            return []
        rules._bounded(ctx, op, dx, "input change")
        # each step subtracts the relative change's weighted mean (claims.SINKHORN_STEP_DERIVATIVE): ~ v/n
        return SINKHORN_STEP_DERIVATIVE.exponent(v=dx, size=op.attrs["rows"].size)

    def backward(self, op, xs, g, p, factor, a):
        # the adjoint of the change map: the same bound
        return SINKHORN_STEP_DERIVATIVE.exponent(v=g, size=op.attrs["rows"].size)

    def fixed_sums(self, op):
        op.attrs["fixed_sums_used"] = True
        return op.attrs["rows"].name, op.attrs["cols"].name

    def stated(self, op, assumptions=None):
        stated = list(self.assumes)
        if op.attrs.get("fixed_sums_used"):
            stated.append(Stated(NEGLIGIBLE_EPS.name,
                                 f"{NEGLIGIBLE_EPS.statement}; {op.output.name} uses eps={op.attrs['eps']} and "
                                 f"iters={op.attrs['iters']}"))
        return tuple(stated)

    def copy_backward(self, op, xs, g, p, factor, a, sym):
        """Adding a constant along the rows or along the columns to the logits leaves the projection unchanged (exactly
        at convergence), so its backward annihilates the gradient's parts constant along either: with rows and columns
        one copy axis only the gradient's centered part reaches the logits (zero for a copy-constant gradient)."""
        axis = op.attrs["rows"].name
        if op.attrs["cols"].name != axis or axis not in sym.out_axes:
            return super().copy_backward(op, xs, g, p, factor, a, sym)
        grads, cen = super().copy_backward(op, xs, g, p, factor, a, sym)
        part = sym.centered[axis]
        grads[0] = cen[0][axis] = None if part is None else mono_max(self.backward(op, xs, part, p, factor, a))
        return grads, cen

    def carried(self, op):
        return ()                           # weights over streams, not the logits' coordinates

    def forward_zero(self, op, z, pz):
        return False                        # positive entries

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        return sinkhorn_project(xs[0], op.attrs["iters"], op.attrs["eps"])

    def predict(self, op, xs, ctx):
        """Entries ~ 1/n (exactly 1/n for constant logits); the matrices of different positions are alike when the
        logits are dominated by a shared part (a static bias), correlation taken as 1."""
        return 1.0 / ctx.size(op.attrs["rows"]), 1.0

    def limit(self, op, model, xs, layer, name):
        # a smooth map of the (bounded) logits over two fixed dims: the executed iteration on the particles
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output.dims), name)

    # ----- the torch frontend --------------------------------------------------------------------------------------
    def traced(self):
        return (sinkhorn,)

    def trace(self, builder, node, args):
        from ..frontend import FrontendError, Value
        x = args[0]
        if len(x.axes) < 2 or x.axes[-1].role != "feat" or x.axes[-2].role != "feat":
            raise FrontendError(f"{node.name}: sinkhorn over the last two axes, which must be feature axes")
        iters = builder.literal(node, 1, "iters", 20)[0]
        eps = builder.literal(node, 2, "eps", 1e-6)[0]
        y = builder.g.sinkhorn(x.tensor, x.axes[-2].dim, x.axes[-1].dim, node.name, iters=int(iters), eps=float(eps))
        return Value(y, list(x.axes))

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(graph=_conformance_graph, axes=("width",), optimizers=("adam", "muon"),
                               kwargs=(("base", {"vocab": 64, "d": 32, "n": 4, "m": 32}), ("ratios", (1, 2, 4, 8)),
                                       ("batch", 2), ("seq", 4), ("seeds", 3), ("gradient_scale", "init")))


def _conformance_graph() -> Graph:
    """Logits from a learned linear (n x n per position), projected, then used as the weights of a mix of n x n
    learned vectors."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("m", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    b = g.sinkhorn(g.linear(x, (n, n), "W_logits"), n, n, "B")
    y = g.mix(b, g.linear(x, (n, n, m), "W_v"), (n, n), "read")
    g.loss(g.linear(g.norm(y, "ln_y", gain=False), vocab, "head"))
    return g

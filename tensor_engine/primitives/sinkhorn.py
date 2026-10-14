"""sinkhorn: DeepSeek's finite mHC projection of square logits over two fixed dims, as executed
(`torch_ops.sinkhorn`): softmax(Z) + eps, a column division, then ``iters - 1`` (row, column) rounds, each dividing by
sum + eps. It ends on an eps-regularised column step, so for eps > 0 no sum is exact: M = y diag(1 / (s + eps)) with
column sums 1 - eta_k, eta_k = eps / (s_k + eps) (claims.SINKHORN_EXECUTED).

Theory like softmax: the logits must be O(1) (bounded range); the entries are then Theta(1/n) (claims.SINKHORN_ENTRIES,
two-sided) and the derivative ~ v/n (claims.SINKHORN_STEP_DERIVATIVE, an upper bound composed over the steps). As a
stream mixing (`hyper_residual`) the executed matrix transports, contracts copy deviations and, for eps > 0, forces them
from the stream mean and leaks the mean (`Sinkhorn.mixing_bound`).
"""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import Stated
from ..claims import SINKHORN_ENTRIES, SINKHORN_EXECUTED, SINKHORN_STEP_DERIVATIVE
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor
from .base import MixingBound, Primitive

BOUNDED_LOGITS = Stated(
    "bounded sinkhorn logits",
    "the logits' range over the matrix is O(1) (log kappa bounded independently of the scaling axes), so every entry "
    "of the projection is Theta(1/n) (claims.SINKHORN_ENTRIES) and the derivative's constant C(kappa, iters) of "
    "claims.SINKHORN_STEP_DERIVATIVE is O(1); logits whose range grows (a sharpening assignment) make the entries "
    "and the derivative rules under-estimates")

EPS_SCALE = Stated(
    "sinkhorn eps scale",
    "a positive eps is read at its declared scale along the scaling axes (`Graph.sinkhorn`'s eps_scale). The default "
    "assumes only what a depth-uniform reading needs: L^-1, the leak budget eps L = O(1) of a stream mixed by it "
    "(`hyper_residual`), and a constant along every other axis. Its column sums fall short of one by "
    "eta_k = eps / (s_k + eps) >= eps / (n (1 + n eps) + eps) (claims.SINKHORN_EXECUTED), so a stream mixed over L "
    "blocks keeps (1 - eta)^L of its copy-constant part: a fixed eps with L >> 1/eps is outside every rule. Readings "
    "that would be tighter for an eps smaller in width are pre-asymptotic at a width-constant eps")


class Sinkhorn(Primitive):
    kind = "sinkhorn"
    first_step_excluded = (
        "the Sinkhorn projection is an iteration of row and column normalisations: its backward map has no "
        "Gaussian closed form (claims.SINKHORN_STEP_DERIVATIVE is an upper bound composed over the "
        "iterations)")
    assumes = (BOUNDED_LOGITS,)
    built_gradient_order = None             # the bound does not determine the order at symmetric inputs

    claims = ("SINKHORN_ENTRIES", "SINKHORN_STEP_DERIVATIVE", "SINKHORN_EXECUTED")

    builders = ("sinkhorn",)

    @staticmethod
    def sinkhorn(graph: Graph, logits: Tensor, rows: Dim, cols: Dim, name: str, iters: int = 20,
                 eps: float = 1e-6, eps_scale: Mono | None = None) -> Tensor:
        """The executed projection of ``logits`` over its last two dims ``(rows, cols)`` (of equal sizes).
        ``eps_scale``: how a positive ``eps`` scales along the axes (default L^-1, `EPS_SCALE`)."""
        if logits.dims[-2:] != (rows, cols):
            raise ValueError(f"sinkhorn {name}: {logits.name}'s last two dims must be {(rows, cols)}, not "
                             f"{logits.dims}")
        if rows.size != cols.size:
            raise ValueError(f"sinkhorn {name}: a square projection needs rows and cols of one size")
        if iters < 1:
            raise ValueError(f"sinkhorn {name}: iters must be >= 1")
        if eps < 0:
            raise ValueError(f"sinkhorn {name}: eps must be >= 0")
        if eps == 0 and eps_scale is not None:
            raise ValueError(f"sinkhorn {name}: eps_scale needs a positive eps")
        scale = None if eps == 0 else Mono.of(depth=-1) if eps_scale is None else eps_scale
        if scale is not None and not (scale + rows.size).le(ONE):
            raise ValueError(f"sinkhorn {name}: n eps grows ({rows.size} rows, eps at {scale}): the entry floor of "
                             "claims.SINKHORN_EXECUTED is n-uniform only while n eps = O(1); declare eps_scale")
        return graph._op(Sinkhorn.kind, (logits,), logits.dims, name, rows=rows, cols=cols, iters=iters, eps=eps,
                         eps_scale=scale)

    def stated(self, op, assumptions=None):
        return self.assumes + (() if op.attrs["eps_scale"] is None else (EPS_SCALE,))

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
        # the final column step makes the sums over the row axis s / (s + eps): exactly one only for eps = 0
        return frozenset({op.attrs["rows"].name}) if op.attrs["eps"] == 0 else frozenset()

    def mixing_bound(self, op, source):
        if source != op.attrs["rows"].name:
            return None
        iters, eps, scale = op.attrs["iters"], op.attrs["eps"], op.attrs["eps_scale"]
        text = (
            f"the executed Sinkhorn projection (iters={iters}, eps={eps:g}) is positive with column sums at most one, "
            "so it transports the stream without expanding it (max over streams) and its transpose the gradient (sum "
            "over streams) at every layer (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT); for logits of range at most "
            f"log kappa every entry is at least a delta(kappa, n, eps, iters) > 0 (claims.SINKHORN_EXECUTED), so the "
            "copy deviation contracts by 1 - n delta - eta_lo per layer (claims.HYPER_STREAM_DEVIATION): geometric "
            "memory, no depth sum")
        if scale is None:
            return MixingBound(Stated("finite Sinkhorn mixing", text + "; eps = 0 makes the column sums exactly one, so "
                                      "a change of the mixing annihilates copies (claims.FIXED_SUM_ANNIHILATION)"), None)
        return MixingBound(Stated(
            "finite Sinkhorn mixing with eps",
            text + "; eps > 0 leaves column defects eta_k = eps / (s_k + eps) whose spread forces a deviation "
            "(eta_hi - eta_lo) |mean| per layer and through which a change of the mixing reaches the mean: both are "
            f"eps times the mixing's variation, read at eps's scale {scale} (EPS_SCALE)"),
            mono_max(SINKHORN_EXECUTED.exponent(eps=scale)))

    def copy_backward(self, op, xs, g, p, factor, a, sym):
        """Along the copy axis it mixes, the centered part of the cotangent is its source-centered part (G_jk minus its
        mean over the source j, what `hyper_residual` and `mix` report): the whole map factors through the column sums
        s_k / (s_k + eps), so a source-constant cotangent passes only with the factor eps (zero for eps = 0;
        claims.SINKHORN_EXECUTED) and the centered part passes fully. Other copy axes: the whole gradient."""
        grads = rules.backward(op, xs, g, p, factor, a)
        axis, scale = op.attrs["rows"].name, op.attrs["eps_scale"]
        if op.attrs["cols"].name == axis and axis in sym.out_axes:
            part = sym.centered[axis]
            terms = ([] if part is None else rules.backward(op, xs, part, p, factor, a)) + (
                [] if scale is None else [grads[0] + scale])
            grads[0] = mono_max(terms) if terms else None
        return grads, [dict.fromkeys(sym.axes[0], grads[0])]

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
        from .. import torch_ops
        return torch_ops.sinkhorn(xs[0], op.attrs["iters"], op.attrs["eps"])

    def predict(self, op, xs, ctx):
        return 1.0 / ctx.size(op.attrs["rows"]), 1.0

    def limit(self, op, model, xs, layer, name):
        # a smooth map of the (bounded) logits over two fixed dims: the executed iteration on the particles
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output.dims), name)

    # ----- the torch frontend --------------------------------------------------------------------------------------
    def traced(self):
        from .. import torch_ops
        return (torch_ops.sinkhorn,)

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

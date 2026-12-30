"""Finite DeepSeek Sinkhorn ending in an epsilon-regularised column normalization."""
from __future__ import annotations

import math
from dataclasses import replace

from ..objectives import CROSS_ENTROPY
from .. import provenance, rulelang
from .._scalar import real_literal
from ..capture import Law
from ..assumptions import BOUNDED_LOGITS, Stated
from ..claims import SINKHORN_COLUMN_SENSITIVITY
from ..errors import DerivationError
from ..exponents import Mono
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const, extent
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Do, If, Regime, Require, Var, claim, present
from ..defn import alternating, term
from ..defn.surface import Surface
from .base import Dependence, Primitive

ROWS = Var("rows_size")

POSITIVE_EPS_TRANSFER = Stated(
    "positive sinkhorn epsilon transfer",
    "positive epsilon is transferred by the numeric-scale record as eps * (composed depth) fixed, so the mean "
    "retention exp(-Theta(eps L)) stays Theta(1); without a growing composed depth epsilon is width-constant")


def _copy_defect(op, decay) -> tuple[Stated, ...]:
    """The copy rule's assumptions on the column sums of identical input copies at ``op``. The defect's logit
    gradient is eps C rho^(K-1) in l1 (SINKHORN_COLUMN_SENSITIVITY: C n-free, H of BOUNDED_LOGITS, rate at H + 1), so
    a fixed count on a fixed-size matrix states nothing (a growing one keeps the whole gradient); only a declared
    growth of the count does, and its C may carry a matrix-size factor (an RMS exponent from an l1 bound)."""
    if "column_sum_sensitivity" not in SINKHORN_COLUMN_SENSITIVITY.facts:
        raise DerivationError("the sinkhorn copy rule needs the column-sum sensitivity of "
                              "claims.SINKHORN_COLUMN_SENSITIVITY")
    if not decay.powers:
        return ()
    gamma = ", ".join(f"{a}: {p}" for a, p in decay.powers)
    return (Stated("declared Sinkhorn iteration growth",
                   "the iteration count grows with the scaling axes so that C rho^(K-1) <= c prod "
                   f"N_axis^(-gamma_axis) (C with any matrix-size factor), gamma = {{{gamma}}} "
                   f"(Assumptions.sinkhorn_defect_decay); the traced K={op.attrs['iters']} is the model's count "
                   "at the traced size and is not checked against it; on copied input streams the copy rule's "
                   "source-constant term takes the eps scale minus gamma; claims.SINKHORN_COLUMN_SENSITIVITY "
                   "bounds the l1 norm of the logit gradient with C n-free, so per entry (RMS) C may grow like the "
                   "matrix size"),)


def _schedule(name, iters, eps):
    count = real_literal(iters, f"{name} iteration count")
    eps = real_literal(eps, f"{name}.eps")
    if type(count) is not int or count < 1 or eps < 0:
        raise DerivationError(f"{name}: expected a positive iteration count and nonnegative eps")
    return count, eps


class Sinkhorn(Primitive):
    kind = "sinkhorn"
    sums_operands = False
    unit_constant = False
    assumes = (BOUNDED_LOGITS,)

    def defn(self, op):
        """softmax(x) + eps over the columns, its columns normalised, then iters - 1 rounds normalising the rows and the
        columns, each y / (sum + eps)."""
        iters, _ = _schedule(op.output.name, op.attrs.get("iters"), op.attrs.get("eps"))
        if len(op.inputs) != 1 or len(op.output.dims) < 2 or any(x.dims != op.output.dims for x in op.inputs):
            raise DerivationError(f"{op.output.name}: expected one matching matrix input")
        x, = op.inputs
        rows, cols = term.features(x.dims)[-2:]
        rows, cols = replace(rows, attr=("rows", 0)), replace(cols, attr=("cols", 0))
        return alternating.projection(x, rows, cols, alternating.Regularizer(op, "eps", iters))

    builders = ("sinkhorn",)

    # backward, each normalisation sums g x over a row or column; from the second-to-last back the cotangent tends to
    # one the diagonal scalings annihilate: those sums tend to zero, cancelling beyond independent terms,
    # by a per-sweep factor no rule derives (not `BOUNDED_PARTIAL_SUMS`)
    sums = "its backward normalisation sums (no gain from structure)"

    def capture_law(self, op, laws, scales):
        return Law.MEAN

    def capture_inputs(self, op, laws, scales):
        return ()

    @staticmethod
    def sinkhorn(graph: Graph, logits: Tensor, rows: Dim, cols: Dim, name: str, iters: int = 20,
                 eps: float = 1e-6) -> Tensor:
        """The executed projection of ``logits`` over its last two dims ``(rows, cols)`` (of equal sizes)."""
        if logits.dims[-2:] != (rows, cols):
            raise ValueError(f"sinkhorn {name}: {logits.name}'s last two dims must be {(rows, cols)}, not "
                             f"{logits.dims}")
        if rows.size != cols.size:
            raise ValueError(f"sinkhorn {name}: a square projection needs rows and cols of one size")
        iters, eps = _schedule(name, iters, eps)
        alternating.matrix(logits, *term.features(logits.dims)[-2:])
        return graph._op(Sinkhorn.kind, (logits,), logits.dims, name, rows=rows, cols=cols, iters=iters, eps=eps)

    def own_stated(self, op, assumptions=None):
        own = super().own_stated(op, assumptions)
        if op.attrs["eps"] == 0:
            return own
        decay = Mono() if assumptions is None else assumptions.sinkhorn_defect_decay
        return own + (POSITIVE_EPS_TRANSFER, *_copy_defect(op, decay))

    # ----- theory --------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "sinkhorn",
        # the iteration-uniform executed entry bound, valid for every eps >= 0
        forward=Do(Regime(0, "input"), present("SINKHORN_EXECUTED", size=ROWS)),
        # each step subtracts the relative change's weighted mean (claims.SINKHORN_STEP_DERIVATIVE): ~ v/n, the composed
        # constant uniform in iters under bounded logits
        delta=If(Absent(DX), NOTHING,
                 Do(Require(DX, BOUNDED_CHANGE), claim("SINKHORN_STEP_DERIVATIVE", v=DX, size=ROWS))),
        # the adjoint of the change map: the same bound
        backward=(claim("SINKHORN_STEP_DERIVATIVE", v=G, size=ROWS),))
    claims = rule_set.claims() + ("SINKHORN_COLUMN_SENSITIVITY",)     # the copy rule reads its fact

    def carried(self, op):
        return ()                           # weights over streams, not the logits' coordinates

    def dependence(self, op):
        return Dependence()     # a fixed doubly stochastic value at init (1 / rows), whatever its logits

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        """The executed map's moments over Gaussian logits as certified small-sigma enclosures
        (`sinkhorn_moments`): the output's mean, covariance over its 16 entries, fourth moment and use correlations;
        the logits' gradient from E[J^T S J] (S the cotangent's second moments over the entries), its use
        correlations, and where a trained gradient reads its law, E sqrt((J^T S J)_bb) and E (J^T S J)_bb^2 (a
        Gaussian cotangent)."""
        from .. import sinkhorn_moments as moments
        from ..along import of_second
        from ..step_constants import StepRule, mapped_signal, mapped_uses, sign_mean
        sigma = _logit_rms(op, xs[0], sc)
        sc.state(SMALL_LOGITS)
        iters, eps = op.attrs["iters"], float(sc.ctx.numeric(op, "eps"))
        out = moments.forward(iters, eps, sigma)
        ms, along = of_second(out.second, out.mean)
        z = sc.uses_of(xs[0])

        def backward(g):
            s = _cotangent(op, g)
            if _row_constant(s):
                return (_column_defect(sc, g, z, iters, eps, sigma),)
            ms_g, g_along = of_second(moments.backward(iters, eps, sigma, s), 0.0)
            abs_mean, kurt = None, 3.0                  # unread (`StepContext.reads`)
            if sc.reads(op.inputs[0], g):
                _centred_cotangent(op, g)
                root, square = moments.backward_roots(iters, eps, sigma, s)
                abs_mean, kurt = sign_mean() * g.rms * root, 3.0 * square / ms_g ** 2
            dz = mapped_signal(sc, g, z, moments.backward_correlation(iters, eps, sigma, s), math.sqrt(ms_g),
                               abs_mean, kurt)
            # orthogonal to row constants, not derived along the logits themselves
            return (replace(dz, along=g_along, radial=None, projected=True, oblique=False),)
        return StepRule(backward, abs_mean=out.mean, kurt=out.fourth / ms ** 2,
                        uses=mapped_uses(z, moments.forward_correlation(iters, eps, sigma)), rms=math.sqrt(ms),
                        structured=True, along=along)

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz(self, op, xs, weight, ctx):
        # by hand: the term's rule (`defn.lipschitz`) bounds no sum and no divisor without a fixed floor.
        # In log coordinates the softmax moves an entry by at most 2 max |dz| (its row's spread) and each of the
        # 2 iters - 1 normalisations x / (sum + eps), eps >= 0, at most doubles that: |d log y| <= 4^iters max |dz|.
        # y >= 0 with column sums below 1, so entries are at most 1 and a column's l2 norm at most 1: |dy| <=
        # y |d log y| integrates to an RMS change of at most 4^iters max |dz| / sqrt(rows)
        rows = extent(ctx, (op.attrs["rows"],))
        unit = rows ** -0.5
        return OpBound(("max",), (4.0 ** op.attrs["iters"] * unit,), unit,
                       also={"max": const(1.0), "l1": extent(ctx, op.output.dims) / rows})

    def predict(self, op, xs, ctx):
        return 1.0 / ctx.size(op.attrs["rows"]), 1.0

    def limit(self, op, model, xs, layer, name):
        # a smooth map of the (bounded) logits over two fixed dims: the executed iteration on the particles
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output), name)

    # ----- the torch frontend --------------------------------------------------------------------------------------
    surface = Surface("tensor_engine.torch_ops.sinkhorn", tensors=("logits",), numeric=("eps",),
                      axes=(("rows", "logits", -2), ("cols", "logits", -1)))

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(graph=_conformance_graph, allowance=SMALL_SIZES, axes=("width",),
                               optimizers=("adam", "muon"),
                               kwargs=(("base", {"vocab": 64, "d": 32, "n": 4, "m": 32}), ("ratios", (1, 2, 4, 8)),
                                       ("batch", 2), ("seq", 4), ("seeds", 8), ("gradient_scale", "init")))


def _conformance_graph() -> Graph:
    """Logits from a learned linear (n x n per position), projected, then used as the weights of a mix of n x n
    learned vectors."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("m", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    b = g.sinkhorn(g.linear(x, (n, n), "W_logits"), n, n, "B", eps=0)
    y = g.mix(b, g.linear(x, (n, n, m), "W_v"), (n, n), "read")
    g.loss(g.linear(g.norm(y, "ln_y", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


SMALL_LOGITS = Stated(
    "small gaussian sinkhorn logits",
    "First-step Sinkhorn (n = 4, iters >= 20, 0 <= eps <= 1e-6, logit RMS sigma <= 0.05): each position's 16 logits "
    "i.i.d. N(0, sigma^2) at their predicted RMS, two uses' logits Z' = c Z + sqrt(1 - c^2) Y with c their predicted "
    "correlation; the output's gradient independent of the logits and, where its law is read, Gaussian of zero mean "
    "given them. Every moment is a certified enclosure (`sinkhorn_moments`: exact sigma^(2k), k <= 5, by cubature, "
    "a refereed majorant and Gaussian-complement remainder) read at its midpoint.")


COPIED_COTANGENT = Stated(
    "sub-damping Sinkhorn column defect",
    "a cotangent constant along the Sinkhorn output's rows (copied streams) reaches the logits only through the column "
    "sums' defect, bounded in exact arithmetic (`sinkhorn_defect`, refereed) and read as a zero first step for an "
    "optimizer of sub-damping degree >= 1 (`step_constants._sub_damping`); the executed rounding residue (~ the "
    "dtype's resolution times the cotangent) is not modelled, as nowhere in the first step")


def _logit_rms(op, x, sc) -> float:
    """sigma of logits the certificate (`sinkhorn_moments`) covers (`SMALL_LOGITS`), else refused."""
    from .. import sinkhorn_moments as moments
    from ..along import fixed_size
    from .base import UnsupportedFirstStepError
    n = sc.ctx.size(op.attrs["rows"])
    if n != moments.STREAMS or fixed_size(op.output.dims, sc.ctx) != moments.CELLS:
        raise UnsupportedFirstStepError(op.kind, op, f"{n} x {n} logits beside {fixed_size(op.output.dims, sc.ctx)} "
                                        "fixed entries: the certified moments are for one 4 x 4 matrix per position "
                                        "(the certificate's cubature and constants)")
    if x.along is None or x.along.mean is None or abs(x.along.mean) > 0.0 or x.along.cov is not None:
        raise UnsupportedFirstStepError(op.kind, op, "logits whose entries are not derived independent of zero mean")
    moments.premises(op.attrs["iters"], float(sc.ctx.numeric(op, "eps")), x.rms)
    return x.rms


def _cotangent(op, g):
    """S: the output gradient's second moments over the 16 entries per unit mean square."""
    from ..sinkhorn_moments import CELLS
    from .base import UnsupportedFirstStepError
    if g.along is None or g.along.mean is None:
        raise UnsupportedFirstStepError(op.kind, op, "an output gradient whose second moments over the entries are "
                                        "not derived")
    return g.along.second(CELLS)


def _row_constant(s) -> bool:
    """Whether the cotangent's second moments over the n x n entries (row-major) depend only on the entries' columns:
    G_ij = c_j (copied source streams), which the logits see only through the column sums."""
    import numpy as np
    from ..sinkhorn_moments import STREAMS
    cols = np.arange(STREAMS * STREAMS) % STREAMS
    s = np.asarray(s, dtype=float)
    return bool(np.all(s == s[np.ix_(cols, cols)]))


def _column_defect(sc, g, z, iters: int, eps: float, sigma: float):
    """The logits' gradient of a row-constant cotangent c: h = sum_j c_j dC_j/dZ, |h|^2 <= n |c|^2 G^2 (G = max_j
    |dC_j/dZ|), so by Hoelder E h^2 <= n sqrt(E |c|^4 E G^4) <= n^2 sqrt(kurt) rms^2 sqrt(E G^4) whatever c's dependence
    on Z (`sinkhorn_defect`); read as 0 with that bound (`Stat.below`), its uses fully coherent (the largest sum)."""
    import numpy as np
    from ..sinkhorn_defect import gradient_moment
    from ..sinkhorn_moments import STREAMS
    from ..step_constants import mapped_signal
    from ..use_kernels import Uses
    sc.state(COPIED_COTANGENT)
    bound = STREAMS * g.kurt ** 0.25 * g.rms * gradient_moment(iters, eps, sigma, 4) ** 0.25
    signal = mapped_signal(sc, g, z, lambda c: np.ones_like(np.asarray(c, dtype=float)), 1.0, None, 3.0)
    coherent = Uses(np.ones_like(signal.uses.within), np.ones_like(signal.uses.across_matrix))
    return replace(signal, rms=0.0, uses=coherent, rho=1.0, rho_across=1.0, along=None, radial=None, projected=True,
                   oblique=False, below=bound)


def _centred_cotangent(op, g) -> None:
    """Refuses reading the logit gradient's law from a cotangent of nonzero mean (E |J^T g| is then not
    sqrt(2/pi) E sqrt((J^T S J)_bb))."""
    from .base import UnsupportedFirstStepError
    if abs(g.along.mean) > 0.0:
        raise UnsupportedFirstStepError(op.kind, op, "a read logit gradient law from an output gradient of nonzero "
                                        "mean")

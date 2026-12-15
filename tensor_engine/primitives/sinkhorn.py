"""Finite DeepSeek Sinkhorn ending in an epsilon-regularised column normalization."""
from __future__ import annotations

import functools
import math
from dataclasses import replace

from ..objectives import CROSS_ENTROPY
from .. import provenance, rulelang, rules
from ..capture import Law
from ..assumptions import Stated
from ..claims import SINKHORN_COLUMN_SENSITIVITY, SINKHORN_EXECUTED
from ..errors import DerivationError
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const, extent
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Do, If, Regime, Require, Var, claim, present
from ..index_maps import position_wise
from .base import Dependence, ForwardSum, MixingBound, Primitive, same_axes

ROWS = Var("rows_size")

BOUNDED_LOGITS = Stated(
    "bounded sinkhorn logits",
    "|Z_ij| <= H with H bounded independently of the scaling axes and 4 exp(8 H) eps <= 1: entries are Theta(1/n) "
    "uniformly in the iteration count (claims.SINKHORN_EXECUTED); the step derivative's constant is 4^iters-type and "
    "reads row sums <= 1 (eps > 0 leaves 1 - eps / (sum x + eps)); the "
    "column-sum defect follows claims.SINKHORN_COLUMN_SENSITIVITY (eps <= 1/2, real arithmetic); a growing logit "
    "range (sharpening) makes these rules under-estimates",
    consequence=("sinkhorn_executed", "sinkhorn_column_sensitivity", "sinkhorn_step_derivative"))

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


def retention_terms(n: int, eps: float, iters: int, h: float) -> tuple[float, float, float] | None:
    """Under every logit within +-h, with n streams: (e, delta, tau), the final column sums' defect (in [1 - e, 1)),
    the row sums' (within delta of 1, claims.SINKHORN_ROW_DEFECT) and the bound on ||P M^T P|| over the centred
    vectors (claims.STREAM_MEAN_RETENTION); None where 4 exp(8 h) eps > 1."""
    m = 1 / (4 * math.exp(8 * h))           # SINKHORN_EXECUTED: the pre-step sums' floor and n times the least entry
    if eps > m:
        return None
    e, g, lam = eps / (m + eps), math.log1p(eps / m), math.tanh(h)
    # the row sums' Hilbert distance to 1 after the initial column step and iters - 1 rounds
    decay = lam ** (2 * (iters - 1))
    d = decay * lam * 4 * h + g * (1 - decay) / (1 - lam)
    delta = max(math.expm1(d), 1 - (1 - e) * math.exp(-d))
    return e, delta, math.sqrt((1 - m) * (1 + delta - m))


@functools.cache
def mean_retention(n: int, eps: float, iters: int, h: float) -> float | None:
    """A lower bound rho on one block's factor on a spread-bounded stream's (`stream.spread_bounded`) mean square,
    E||mean Y||^2 >= rho E||mean X||^2, when every logit is within +-h, with n streams (claims.STREAM_MEAN_RETENTION at
    K = n (n - 1), one K for every mixing of a stream so blocks compose, phi and theta its `closed_form`); None where
    `retention_terms` has none, a defect is zero (eps = 0: no positive theta attains the closed form), the invariant
    fails or n = 1 (the proved closed form needs x > 0; a scalar stream is not claimed)."""
    if n < 2:
        return None
    found = retention_terms(n, eps, iters, h)
    if found is None or 0 in found[:2]:
        return None
    e, delta, tau = found
    x = math.sqrt(n - 1)                    # sqrt(K / n)
    root = 1 - delta - delta * x
    return root * root if root > 0 and tau + e / x <= root else None


class Sinkhorn(Primitive):
    kind = "sinkhorn"
    sums_operands = False
    unit_constant = False
    layout_preserving = True
    assumes = (BOUNDED_LOGITS,)
    normalises = (ROWS, (0,))           # alternating row and column normalisations of exp(logits), rows = cols

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        links = same_axes(op, [0])                       # rows and cols: the last two axes
        links[-2].append(("attr", "rows", 0))
        links[-1].append(("attr", "cols", 0))
        return links

    builders = ("sinkhorn",)

    # backward, each normalisation sums g x over a row or column; from the second-to-last back the cotangent tends to
    # one the diagonal scalings annihilate: those sums tend to zero, cancelling beyond independent terms,
    # by a per-sweep factor no rule derives (not `BOUNDED_PARTIAL_SUMS`)
    sums = "its backward normalisation sums (no gain from structure)"

    def forward_sums(self, op):
        # its rows' and columns' normalisations: every entry in (0, 1], its last step normalising the columns (bounded)
        return (ForwardSum("rows", op.attrs["rows"].size, True, (("attr", "rows", 0),)),
                ForwardSum("columns", op.attrs["cols"].size, True, (("attr", "cols", 0),)))

    def index_map(self, op):
        return position_wise(op)  # projects one position's (rows, cols) logits

    def capture_law(self, op, laws, scales):
        return Law.MEAN

    def capture_inputs(self, op, laws, scales):
        return ()

    def capture_stated(self, op, laws, scales):
        return (BOUNDED_LOGITS,)

    def equivariant_at(self, op, axis):
        """A square matrix is equivariant only to the same permutation on both axes."""
        return op.attrs["rows"] == op.attrs["cols"]

    def copy_flow(self, op, copies, shared):
        """Each normalisation treats identical slices alike, so the leading axes and the rows stay copies. Logits
        constant along the column axis are the matrix 1/n after the first softmax, whatever they are, and each later
        step maps a constant c to c/(n c + eps): one matrix at every index of every axis. Logits constant along the row
        axis are that too at eps = 0 (every column normalises to 1/n); eps > 0 leaves each column its own value."""
        c, = copies
        rank = len(op.output.dims)
        if rank - 1 in c or (rank - 2 in c and op.attrs["eps"] == 0):
            return frozenset(range(rank))
        return frozenset(c)

    @staticmethod
    def sinkhorn(graph: Graph, logits: Tensor, rows: Dim, cols: Dim, name: str, iters: int = 20,
                 eps: float = 1e-6) -> Tensor:
        """The executed projection of ``logits`` over its last two dims ``(rows, cols)`` (of equal sizes)."""
        if logits.dims[-2:] != (rows, cols):
            raise ValueError(f"sinkhorn {name}: {logits.name}'s last two dims must be {(rows, cols)}, not "
                             f"{logits.dims}")
        if rows.size != cols.size:
            raise ValueError(f"sinkhorn {name}: a square projection needs rows and cols of one size")
        if iters < 1:
            raise ValueError(f"sinkhorn {name}: iters must be >= 1")
        if eps < 0:
            raise ValueError(f"sinkhorn {name}: eps must be >= 0")
        return graph._op(Sinkhorn.kind, (logits,), logits.dims, name, rows=rows, cols=cols, iters=iters, eps=eps)

    def own_stated(self, op, assumptions=None):
        own = super().own_stated(op, assumptions)
        if op.attrs["eps"] == 0:
            return own
        decay = Mono() if assumptions is None else assumptions.sinkhorn_defect_decay
        return own + (POSITIVE_EPS_TRANSFER, *_copy_defect(op, decay))

    def numeric_scales(self, op, graph):
        if op.attrs["eps"] == 0:
            return {}
        from . import of
        depths = []
        for consumer in graph.ops:
            for index, input_ in enumerate(consumer.inputs):
                if input_ == op.output:
                    depth = of(consumer).input_composition_depth(consumer, index)
                    if depth is not None:
                        depths.append(depth)
        distinct = set(depths)
        if len(distinct) > 1:
            requirements = ", ".join(sorted(map(str, distinct)))
            raise DerivationError(f"sinkhorn {op.output.name}: conflicting composed-depth requirements {requirements}")
        depth = next(iter(distinct), None)
        if depth is None or not depth.powers:
            return {}
        return {"eps": (self._eps_scale(depth),
                        f"{op.output.name}.eps scales as the inverse of the composed mixing depth so eps * depth "
                        "stays fixed (positive-epsilon Sinkhorn mean retention)")}

    @staticmethod
    def _eps_scale(composition_depth):
        if composition_depth is None:
            return ONE
        return -composition_depth

    # ----- theory --------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "sinkhorn",
        # the iteration-uniform executed entry bound, valid for every eps >= 0
        forward=Do(Regime(0, "input"), present("SINKHORN_EXECUTED", size=ROWS)),
        # each step subtracts the relative change's weighted mean (claims.SINKHORN_STEP_DERIVATIVE): ~ v/n; for eps > 0
        # the constant is 4^iters-type (iters fixed): relative change at most doubles per step, entries Theta(1/n)
        delta=If(Absent(DX), NOTHING,
                 Do(Require(DX, BOUNDED_CHANGE), claim("SINKHORN_STEP_DERIVATIVE", v=DX, size=ROWS))),
        # the adjoint of the change map: the same bound
        backward=(claim("SINKHORN_STEP_DERIVATIVE", v=G, size=ROWS),))
    claims = rule_set.claims() + ("SINKHORN_COLUMN_SENSITIVITY",)     # the copy rule reads its fact

    def fixed_sums(self, op):
        # the final column step makes the sums over the row axis s / (s + eps): exactly one only for eps = 0
        exact = "eps_zero_column_sums_one" in SINKHORN_EXECUTED.facts
        return frozenset({len(op.output.dims) - 2}) if op.attrs["eps"] == 0 and exact else frozenset()  # rows: 2nd last

    def mixing_bound(self, op, source, composition_depth=None):
        if source != op.attrs["rows"].name:
            return None
        iters, eps = op.attrs["iters"], op.attrs["eps"]
        scale = None if eps == 0 else self._eps_scale(composition_depth)
        fixed_size = not op.attrs["rows"].size.powers
        reading = ("the matrix size is constant, so its dimension factors are O(1) and "
                   "SINKHORN_EXECUTED gives eps + change" if fixed_size else
                   "the matrix size scales, so SINKHORN_EXECUTED supplies no eps-tightened change exponent and the "
                   "whole-change bound is used")
        text = ("Under bounded logits and 4 exp(8H) eps <= 1, entries are uniformly Theta(1/n), deviations contract "
                "geometrically, and SINKHORN_EXECUTED's defect-sensitivity bound makes the column-defect variation "
                "eps times an iters-fixed function of the logit change "
                f"(iters={iters}, eps={eps:g}; {reading}; SINKHORN_EXECUTED)")
        rows = op.attrs["rows"]
        retention = None if rows.base_size is None else functools.partial(mean_retention, rows.base_size, eps, iters)
        if scale is None:
            return MixingBound((Stated("finite Sinkhorn mixing", text + "; eps = 0 makes the column sums exactly one, "
                                       "so a change of the mixing annihilates copies (claims.FIXED_SUM_ANNIHILATION)"),),
                               None, retention=retention)
        stated = Stated("finite Sinkhorn mixing with eps", text + f"; the numeric eps has scale {scale}")
        defect = mono_max(rules._present(SINKHORN_EXECUTED, eps=scale, change=ONE) if fixed_size else [ONE])
        return MixingBound((stated, self._leakage(rows, iters, eps, scale)), defect, retention=retention)

    @staticmethod
    def _leakage(rows, iters, eps, scale) -> Stated:
        """The consensus part's per-block retention under the column eps-defect: exact for identical copies (a
        copy-constant stream), a leading-order reading with disagreement. Proved special cases, which do not discharge
        it: for every iters the column sums are at most ``bound``; for iters >= 2 the cap n/(n+eps) holds for every
        logit (SINKHORN_LEAKAGE) and SINKHORN_STACK_SUP gives the write-free collapse (the "only if"); the
        leading-order reading with disagreement is not proved."""
        n = rows.base_size
        bound = "1 - eps/(n(1+n eps)+eps)" if n is None else f"{1 - eps / (n * (1 + n * eps) + eps):.12g}"
        cap = bound if iters == 1 else "n/(n+eps) (SINKHORN_LEAKAGE)"
        bounds = "" if iters == 1 else f"; at most {bound} for every iters"
        size = "" if n is None else f", n={n}"
        text = (f"under bounded sinkhorn logits, per block the consensus of identical copies (a copy-constant stream; "
                f"with disagreement at leading order) keeps between 1 - eps/(m+eps) and "
                f"{cap} (m >= 1/(4 exp(8H)) the pre-final column-sum floor, SINKHORN_EXECUTED; iters={iters}, "
                f"eps={eps:g}{size}{bounds}), ~ 1 - eps near a doubly stochastic mixing (m ~ 1). Over L blocks the "
                "loss is <= eta if 4 exp(8H) L eps <= eta (L eps <= eta at m ~ 1) and only if cap^L >= 1 - eta")
        if scale.powers:
            tail = "; the transfer keeps eps times the composed depth fixed: the loss is a fixed factor, not vanishing"
        else:
            tail = "; eps does not shrink with depth: the loss grows with L (depth limit zero, gpt-6-pro p21 Lemma 2)"
        if iters == 1:
            return Stated("Sinkhorn leakage over depth", text + tail)
        return Stated("Sinkhorn leakage over depth", text + tail,
                      special_cases=("sinkhorn_leakage", "sinkhorn_stack_sup"))

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """The logits' gradient on copies along the rows is the source-centered reading. Exact column sums (eps = 0)
        annihilate the source-constant part; with eps > 0 it is the copy defect times the cotangent
        (`_source_constant`): eps times a K-fixed constant for a fixed iteration count, contracted by the declared
        growth (`Assumptions.sinkhorn_defect_decay`) otherwise (eps C rho^(K-1) in l1: SINKHORN_COLUMN_SENSITIVITY)."""
        grads = rules.backward(op, xs, g, p, factor, a)
        axis = op.attrs["rows"].name
        scale = None if op.attrs["eps"] == 0 else numeric_scales.get((op.output.name, "eps"), ONE)
        decay = a.sinkhorn_defect_decay
        centered = dict.fromkeys(sym.axes[0], grads[0])
        if axis in sym.out_axes:
            part = sym.centered[axis]
            constant = [] if scale is None else self._source_constant(op, grads[0], g, scale, decay)
            terms = ([] if part is None else rules.backward(op, xs, part, p, factor, a)) + constant
            centered[axis] = mono_max(terms) if terms else None
            grads[0] = centered[axis]
        return grads, [centered]

    @staticmethod
    def _source_constant(op, grad, g, scale, decay) -> list:
        """The copy rule's source-constant terms for eps > 0 (``scale``: the eps scale). The proved per-column bound
        absorbs dimension factors only for a fixed-size matrix; otherwise the whole gradient bounds it. A declared
        ``decay`` contracts the defect (and puts the eps scale on the untightened bound)."""
        if op.attrs["rows"].size.powers:
            return [grad + scale - decay] if decay.powers else [grad]
        return [term - decay for term in rules._present(SINKHORN_EXECUTED, eps=scale, change=g)]

    def carried(self, op):
        return ()                           # weights over streams, not the logits' coordinates

    def dependence(self, op):
        return Dependence()     # a fixed doubly stochastic value at init (1 / rows), whatever its logits

    def forward_zero(self, op, z, pz):
        return False                        # positive entries

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        """The executed map's moments over Gaussian logits as certified small-sigma enclosures (`sinkhorn_moments`,
        P474): the output's mean, covariance over its 16 entries, fourth moment and use correlations; the logits'
        gradient from E[J^T S J] (S the cotangent's second moments over the entries), its use correlations, and where
        a trained gradient reads its law, E sqrt((J^T S J)_bb) and E (J^T S J)_bb^2 (a Gaussian cotangent)."""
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

    def noncancelling(self, op):
        return True                         # positive entries: exp of the logits, then positive normalisations

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz(self, op, xs, weight, ctx):
        # in log coordinates the softmax moves an entry by at most 2 max |dz| (its row's spread) and each of the
        # 2 iters - 1 normalisations x / (sum + eps), eps >= 0, at most doubles that: |d log y| <= 4^iters max |dz|.
        # y >= 0 with column sums below 1, so entries are at most 1 and a column's l2 norm at most 1: |dy| <=
        # y |d log y| integrates to an RMS change of at most 4^iters max |dz| / sqrt(rows)
        rows = extent(ctx, (op.attrs["rows"],))
        unit = rows ** -0.5
        return OpBound(("max",), (4.0 ** op.attrs["iters"] * unit,), unit,
                       also={"max": const(1.0), "l1": extent(ctx, op.output.dims) / rows})

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.sinkhorn(xs[0], op.attrs["iters"], ctx.numeric(op, "eps"))

    def predict(self, op, xs, ctx):
        return 1.0 / ctx.size(op.attrs["rows"]), 1.0

    def limit(self, op, model, xs, layer, name):
        # a smooth map of the (bounded) logits over two fixed dims: the executed iteration on the particles
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output), name)

    # ----- the torch frontend --------------------------------------------------------------------------------------
    numeric_args = {"eps": (2, "eps", 1e-6)}

    def traced(self):
        from .. import torch_ops
        return (torch_ops.sinkhorn,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Value
        x = args[0]
        if len(x.axes) < 2 or x.axes[-1].role != "feat" or x.axes[-2].role != "feat":
            raise FrontendError(f"{node.name}: sinkhorn over the last two axes, which must be feature axes")
        iters = builder.literal(node, 1, "iters", 20)[0]
        eps = builder.numeric(node, "eps")
        y = builder.g.sinkhorn(x.tensor, x.axes[-2].dim, x.axes[-1].dim, node.name, iters=int(iters), eps=float(eps))
        return Value(y, list(x.axes))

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
    """sigma of logits P474's certificate covers (`SMALL_LOGITS`), else refused."""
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

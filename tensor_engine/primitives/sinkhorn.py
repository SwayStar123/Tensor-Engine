"""Finite DeepSeek Sinkhorn ending in an epsilon-regularised column normalization."""
from __future__ import annotations

import functools
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np

from ..objectives import CROSS_ENTROPY
from .. import provenance, rulelang, rules
from ..capture import Law
from ..along import INDEPENDENT, Along, fixed_dims, fluctuation
from ..assumptions import Stated
from ..claims import SINKHORN_COLUMN_SENSITIVITY, SINKHORN_EXECUTED
from ..errors import DerivationError
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const, extent
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Do, If, Regime, Require, Var, claim, present
from ..index_maps import position_wise
from .base import Dependence, ForwardSum, MixingBound, Moments, Primitive, same_axes

ROWS = Var("rows_size")

BOUNDED_LOGITS = Stated(
    "bounded sinkhorn logits",
    "|Z_ij| <= H with H bounded independently of the scaling axes and 4 exp(8 H) eps <= 1: entries are Theta(1/n) "
    "uniformly in the iteration count (claims.SINKHORN_EXECUTED); the step derivative's constant is 4^iters-type; the "
    "column-sum defect follows claims.SINKHORN_COLUMN_SENSITIVITY (eps <= 1/2, real arithmetic); a growing logit "
    "range (sharpening) makes these rules under-estimates",
    consequence=("sinkhorn_executed", "sinkhorn_column_sensitivity", "sinkhorn_step_derivative",
                 "hyper_stream_deviation"))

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


SINKHORN_QUADRATURE = Stated(
    "sinkhorn first-step quadrature",
    "the executed Sinkhorn's moments at init, and on the first step its Jacobian's, are expectations over the logits' "
    "law: i.i.d. Gaussian entries of the predicted fluctuation RMS (a mean every entry shares cancels in the row "
    "normalisation), "
    "read by scrambled-Sobol quasi-Monte Carlo (`SAMPLES` draws, seed 0) through `torch_ops.sinkhorn` and its autograd "
    "Jacobian, averaged over the cyclic shifts of rows and columns (an exact symmetry); its error is not bounded: "
    "re-scrambling over 6 seeds at n = 4 (the one size measured) moves the moments by a relative 0 to 8e-4; across two "
    "uses the logits' fluctuations are equicorrelated by their use correlation; the cotangent is read as Gaussian given "
    "its covariance and independent of the logits (gradient independence)")
SAMPLES = 1 << 12
QUADRATURE_COST = 1 << 31       # operations, refused above: SAMPLES n^4 for the output's moments, n^8 the Jacobian's

UNIFORM_SINKHORN = Stated(
    "uniform sinkhorn entries",
    "a Sinkhorn whose logits the quadrature does not read at init (correlated or underived along the matrix, fixed "
    "dims beside it, or a matrix past `QUADRATURE_COST`) is read as the uniform matrix: every entry 1 / n at every "
    "position. At eps = 0 that is the entries' mean, a lower bound on their RMS, reached only by logits without "
    "spread; their moments along the matrix are not derived")


def _size(op, ctx) -> int:
    """The matrices' n. Refused: rows and cols of different sizes at the shape (the builder sees only that they grow
    alike), which neither the quadrature nor the uniform 1 / n reads."""
    rows, cols = (ctx.size(op.attrs[side]) for side in ("rows", "cols"))
    if rows != cols:
        raise DerivationError(f"sinkhorn {op.output.name}: a {rows} x {cols} matrix; its init moments are derived "
                              "for a square projection only")
    return rows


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
        return (ForwardSum("rows", op.attrs["rows"].size, True), ForwardSum("columns", op.attrs["cols"].size, True))

    def index_map(self, op):
        return position_wise(op)  # projects one position's (rows, cols) logits

    def capture_law(self, op, laws, scales):
        return Law.MEAN

    def capture_inputs(self, op, laws, scales):
        return ()

    def capture_stated(self, op, laws, scales):
        return (BOUNDED_LOGITS,)

    def equivariant_at(self, op):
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
        """The executed map's moments over the logits' Gaussian law (`SINKHORN_QUADRATURE`): the output's mean, mean
        square, fourth moment and covariance over its (rows, cols) entries, its use correlation from the logits'; the
        logits' gradient J^T g from the cotangent's covariance over the entries, Gaussian given the logits."""
        from ..step_constants import UNPROJECTED, StepRule, sign_mean
        from ..use_kernels import Uses, mean_offdiagonal
        from .base import UnsupportedFirstStepError
        z = xs[0]
        if reason := self._unread(op, z, sc.ctx, jacobian=True):
            raise UnsupportedFirstStepError(self.kind, op, reason)
        n = _size(op, sc.ctx)
        sc.state(SINKHORN_QUADRATURE)
        mean = z.along.mean
        law = executed_law(*self._logits_law(op, z.rms, mean, sc.ctx))
        uz = sc.uses_of(z)
        vz = [fluctuation(m, mean) for m in (uz.within, uz.across_matrix)]
        within, across = (_by_value(law.output_correlation, v) for v in vz)
        np.fill_diagonal(within, 1.0)
        kept = (1.0 - law.output_correlation(0.0)) ** 2      # two uses that held one index still do, others not
        spread = None if uz.spread_within is None else kept * uz.spread_within

        def backward(g):
            if g.along is None:
                raise UnsupportedFirstStepError(self.kind, op, "its cotangent's correlation over the matrix entries "
                                                "is not derived")
            cotangent, scale = Along(0.0, g.along.cov).second(law.size), 0
            if self.fixed_sums(op):
                # exact column sums: J^T annihilates a cotangent constant along the rows; at uniform logits (the law's
                # are all 0 at sigma 0) J = D / n, D double-centring (softmax and each normalisation at 1 / n centre
                # their axis), so also one constant along the columns
                centred = _centred(cotangent, n, columns=law.sigma <= 0)
                if centred is None:     # exactly annihilated
                    return (replace(g, rms=0.0, abs_mean=0.0, along=INDEPENDENT, score_rows=None, **UNPROJECTED),)
                cotangent, scale = centred
            covariance, root, square = law.backward(cotangent)
            ms = float(np.mean(np.diag(covariance)))
            rms_out = math.ldexp(g.rms * math.sqrt(max(ms, 0.0)), scale // 2)     # the cotangent's 2^scale read back
            if ms <= 0 or rms_out <= 0:
                raise UnsupportedFirstStepError(self.kind, op, "a cotangent its exact column sums do not annihilate "
                                                "whose gradient's mean square rounds to <= 0: its size is not resolved")
            def transmission(c):
                return _by_value(lambda value: law.transmission(cotangent, value), c)
            unit = float(transmission(1.0))
            ug = sc.uses_of(g)
            gw, ga = (u * transmission(v) / unit for u, v in zip((ug.within, ug.across_matrix), vz))
            np.fill_diagonal(gw, np.diag(ug.within))
            return (replace(g, rms=rms_out, abs_mean=math.ldexp(g.rms * sign_mean() * root, scale // 2),
                            kurt=3.0 * square / ms ** 2, uses=Uses(gw, ga), rho=mean_offdiagonal(gw),
                            rho_across=float(ga.mean()), share=g.share * float(transmission(0.0)) / unit,
                            score_rows=None, along=Along(0.0, covariance / ms), **UNPROJECTED),)
        return StepRule(backward, abs_mean=law.mean, kurt=law.fourth / law.ms ** 2,
                        uses=Uses(within, across, spread, kept * uz.spread_across), structured=True,
                        atom=None, row_atom=None)   # positive entries: no atom at 0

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
        """The executed map's moments over the logits' Gaussian law (`SINKHORN_QUADRATURE`) where it reads them
        (`_unread`); else `UNIFORM_SINKHORN`'s 1 / n and rho 1."""
        z = xs[0]
        if self._unread(op, z, ctx, jacobian=False):
            ctx.state(UNIFORM_SINKHORN)
            return 1.0 / _size(op, ctx), 1.0
        ctx.state(SINKHORN_QUADRATURE)
        law = executed_moments(*self._logits_law(op, z[0], z.along.mean, ctx))
        rho = float(_by_value(law.output_correlation, fluctuation(z[1], z.along.mean)))
        return Moments(math.sqrt(law.ms), rho, Along(law.mean / math.sqrt(law.ms),
                                                     law.second / law.ms - law.mean ** 2 / law.ms))

    def _unread(self, op, z, ctx, jacobian: bool) -> str | None:
        """Why the quadrature does not read these logits (a `Moments` or `Stat`), for the output's moments or with
        its ``jacobian``'s; None: it does."""
        if fixed_dims(op.output.dims) != op.output.dims[-2:]:
            return ("fixed-size dims besides its (rows, cols): the matrices' joint moments along them are not "
                    "composed")
        if z.along is None or z.along.cov is not None or z.along.mean is None:
            return ("logits correlated along its (rows, cols), or their correlation or mean not derived: the "
                    "quadrature reads i.i.d. entries of a derived fluctuation")
        n, power = _size(op, ctx), 8 if jacobian else 4
        if SAMPLES * n ** power > QUADRATURE_COST:
            return (f"{n} x {n} matrices: the quadrature's {'Jacobian' if jacobian else 'second'} moments cost SAMPLES "
                    f"n^{power} > {QUADRATURE_COST} operations")
        return None

    def _logits_law(self, op, rms, mean, ctx) -> tuple:
        """(n, iters, eps, sigma) of the quadrature at logits of RMS ``rms`` and mean ratio ``mean``."""
        return (_size(op, ctx), op.attrs["iters"], ctx.numeric(op, "eps"),
                rms * math.sqrt(1.0 - mean ** 2))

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


class ExecutedMoments:
    """The executed Sinkhorn of an n x n matrix of i.i.d. N(0, sigma^2) logits on a fixed scrambled-Sobol sample
    (`SINKHORN_QUADRATURE`): the output's moments (``mean``, ``ms``, ``fourth`` per entry, ``second`` = E[B_a B_b]).
    Expectations are averaged over the cyclic shifts of rows and columns: the map commutes with permutations of either
    and the logits' law is invariant under them, so the expectations are."""

    def __init__(self, n: int, iters: int, eps: float, sigma: float):
        from ..gaussian_quadrature import scrambled_normals
        from ..torch_ops import sinkhorn
        self.size, self.sigma = n * n, sigma
        self._map = lambda z: sinkhorn(z, iters, eps)
        normal = scrambled_normals(2 * self.size, SAMPLES, 0) * sigma
        self._z, self._w = (normal[:, k * self.size:(k + 1) * self.size].reshape(SAMPLES, n, n) for k in (0, 1))
        index = np.arange(self.size).reshape(n, n)
        self._shifts = [np.roll(index, (r, c), (0, 1)).reshape(-1) for r in range(n) for c in range(n)]
        self._out = self._outputs(1.0)
        self.mean, self.ms, self.fourth = (float(np.mean(self._out ** k)) for k in (1, 2, 4))
        self.second = self._symmetric(self._out.T @ self._out / SAMPLES)
        self._correlations = {}

    def _symmetric(self, matrix: np.ndarray) -> np.ndarray:
        """``matrix`` over the entries averaged over the shifts (P M P^T)."""
        return sum(matrix[np.ix_(p, p)] for p in self._shifts) / len(self._shifts)

    def _logits(self, c: float):
        """The logits c Z + sqrt(1 - c^2) W, correlated c entrywise with Z."""
        return c * self._z + math.sqrt(1.0 - c * c) * self._w

    def _outputs(self, c: float) -> np.ndarray:
        return self._map(self._logits(c)).reshape(SAMPLES, self.size).numpy()

    def output_correlation(self, c: float) -> float:
        """E[B_a(Z) B_a(Z')] / E B_a^2, averaged over the entries, at logits correlated c."""
        if c not in self._correlations:
            self._correlations[c] = float(np.mean(self._out * self._outputs(c))) / self.ms
        return self._correlations[c]


class ExecutedLaw(ExecutedMoments):
    """`ExecutedMoments` with the map's Jacobian J_s[a, b] = dB_a / dZ_b per draw (forward-mode autograd of
    `torch_ops.sinkhorn`), for the first step's backward."""

    def __init__(self, n: int, iters: int, eps: float, sigma: float):
        super().__init__(n, iters, eps, sigma)
        self._jacobian = self._jacobian_at(1.0)
        self._kernels = {}

    def _jacobian_at(self, c: float) -> np.ndarray:
        """J_s[a, b] at the logits correlated c with the sample's."""
        import torch
        import torch.autograd.forward_ad as forward
        z = self._logits(c)
        shape = (SAMPLES, self.size, *z.shape[1:])
        tangents = torch.eye(self.size, dtype=z.dtype).reshape(1, *shape[1:]).expand(shape).contiguous()
        with forward.dual_level():
            out = self._map(forward.make_dual(z.unsqueeze(1).expand(shape).contiguous(), tangents))
            tangent = forward.unpack_dual(out).tangent
        return tangent.reshape(SAMPLES, self.size, self.size).transpose(1, 2).numpy()

    def backward(self, cotangent: np.ndarray) -> tuple[np.ndarray, float, float]:
        """For a Gaussian cotangent of covariance ``cotangent`` (per unit mean square) independent of the logits: the
        logits' gradient's covariance E[J^T S J], E sqrt(v_b) and E v_b^2 averaged over the entries b, v_b = (J^T S
        J)_bb its variance given the logits."""
        covariance, root, square = 0.0, 0.0, 0.0
        for p in self._shifts:          # E[J^T S J] = mean over shifts P of P E[J^T (P^T S P) J] P^T
            back = np.argsort(p)
            given = np.einsum("sab,ac,scd->sbd", self._jacobian, cotangent[np.ix_(back, back)], self._jacobian,
                              optimize=True)
            variance = np.clip(np.einsum("sbb->sb", given), 0.0, None)
            covariance = covariance + given.mean(0)[np.ix_(p, p)]
            root, square = root + float(np.sqrt(variance).mean()), square + float((variance ** 2).mean())
        k = len(self._shifts)
        return covariance / k, root / k, square / k

    def transmission(self, cotangent: np.ndarray, c: float) -> float:
        """sum_b E[(J(Z)^T g)_b (J(Z')^T g')_b] for cotangents of cross covariance ``cotangent`` at logits correlated c:
        sum_aa' S_aa' Q_aa'(c), Q(c) = E[J(Z) J(Z')^T] averaged over the shifts."""
        if c not in self._kernels:
            paired = self._jacobian if c == 1.0 else self._jacobian_at(c)
            self._kernels[c] = self._symmetric(np.einsum("sab,scb->ac", self._jacobian, paired, optimize=True)
                                               / SAMPLES)
        return float(np.sum(cotangent * self._kernels[c]))


def _by_value(f, values) -> np.ndarray:
    """``f`` of each entry of ``values``, evaluated once per distinct value (clipped to [-1, 1])."""
    values = np.clip(np.asarray(values, dtype=float), -1.0, 1.0)
    distinct, index = np.unique(values, return_inverse=True)
    return np.array([f(float(v)) for v in distinct])[index].reshape(values.shape)


def _centred(second: np.ndarray, n: int, columns: bool) -> tuple[np.ndarray, int] | None:
    """P S P, P removing each column's mean over the rows (``columns``: also each row's over the columns) of an n x n
    matrix ((rows, cols) flattened, on both sides of S), exactly on the floats' binary values: None where it is exactly
    0, else (P S P 2^-e as floats, e) for the even e putting its largest entry in (1/2, 4): the moments read from it
    are ratios, its scale read back exactly, so a residual far below the cotangent's neither underflows nor rounds."""
    s = np.vectorize(Fraction, otypes=[object])(second).reshape(n, n, n, n)
    for axis in (0, 2, 1, 3) if columns else (0, 2):
        s = s - s.sum(axis=axis, keepdims=True) / n
    peak = max(abs(x) for x in s.flat)
    if not peak:
        return None
    e = peak.numerator.bit_length() - peak.denominator.bit_length()        # 2^(e - 1) < peak < 2^(e + 1)
    e -= e % 2
    unit = Fraction(2) ** -e
    return np.array([float(x * unit) for x in s.flat]).reshape(n * n, n * n), e


@functools.lru_cache(maxsize=8)
def executed_moments(n: int, iters: int, eps: float, sigma: float) -> ExecutedMoments:
    return ExecutedMoments(n, iters, eps, sigma)


@functools.lru_cache(maxsize=8)
def executed_law(n: int, iters: int, eps: float, sigma: float) -> ExecutedLaw:
    return ExecutedLaw(n, iters, eps, sigma)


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

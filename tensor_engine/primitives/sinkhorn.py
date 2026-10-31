"""Finite DeepSeek Sinkhorn ending in an epsilon-regularised column normalization."""
from __future__ import annotations

import math

from .. import provenance, rules
from ..capture import Law
from ..assumptions import Stated
from ..claims import SINKHORN_EXECUTED, SINKHORN_STEP_DERIVATIVE
from ..errors import DerivationError
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const
from .base import MixingBound, Primitive, RegimeRead

BOUNDED_LOGITS = Stated(
    "bounded sinkhorn logits",
    "the logits satisfy |Z_ij| <= H with H bounded independently of the scaling axes, and positive epsilon satisfies "
    "4 exp(8 H) eps <= 1; then every executed entry is Theta(1/n) uniformly in the iteration count "
    "(claims.SINKHORN_EXECUTED). The derivative's constant is the one of claims.SINKHORN_STEP_DERIVATIVE, "
    "proved for pure normalisations; an executed eps > 0 step changes an entry's relative size by at most a factor "
    "of two per normalisation (the log-ratio lemmas of claims.SINKHORN_EXECUTED), so for the fixed iters the "
    "constant is O(1) (4^iters-type), not iteration-uniform; logits whose range grows (a sharpening assignment) "
    "make the entries and the derivative rules under-estimates")

FIXED_SIZE_DEFECT_SENSITIVITY = Stated(
    "fixed-size Sinkhorn defect sensitivity",
    "the Sinkhorn matrix size is constant along every declared scaling axis, so the finite-difference per-column "
    "bound in claims.SINKHORN_EXECUTED absorbs all matrix-size factors and gives eps + change; when it grows, only "
    "the untightened whole-change or whole-gradient bound is used")

POSITIVE_EPS_TRANSFER = Stated(
    "positive sinkhorn epsilon transfer",
    "positive epsilon is transferred by the numeric-scale record as eps * (composed depth) fixed, so the mean "
    "retention exp(-Theta(eps L)) stays Theta(1); without a growing composed depth epsilon is width-constant")


MARGINAL_CONTRACTION = Stated(
    "Sinkhorn marginal contraction",
    "column half (proved: Lean SinkhornColumnSum.sinkhorn_column_sum_sensitivity): for a fixed matrix size and a "
    "bound H there are C >= 0 and 0 <= rho < 1, depending only on the size and H, such that for every 0 < eps with "
    "4 exp(8 H) eps <= 1, all logits Z, Z' with |Z|, |Z'| <= H entrywise and every v >= |Z' - Z| entrywise, every "
    "column sum of K executed iterations (Lean's sinkhorn (K' + 1) with rho^K', K' = K - 1) moves by at most "
    "eps C rho^(K-1) v; C grows and rho -> 1 with the size, and the proved rho is close to 1, so it gives no usable "
    "rate. Row half (stated, not formalised; its own constants C', rho' < 1, eps-independent: "
    "Sinkhorn's marginal convergence): every row sum moves by at most C' rho'^(K-1) v. A cotangent constant along the "
    "sources (targets) reaches the logits only through the column (row) sums, so copy backprop keeps those parts as "
    "upper-bound terms at the exponent of a fixed K; leaving them out of the attained reading "
    "(`Derivation.attained_grad`) rests on the executed contraction (rho ~ 0.06 at the replicas' logit scale, "
    "rho^(K-1) ~ 1e-17 at K = 20: findings 2026-10-23), not on the proved rate")


def _copy_defect(op, decay) -> Stated:
    """What the copy rule assumes about the executed column sums of identical input copies at ``op``."""
    iters, eps = op.attrs["iters"], op.attrs["eps"]
    if decay.powers:
        return Stated("declared Sinkhorn iteration growth",
                      f"the iteration count grows with the scaling axes so that rho^(K-1) <= c prod N_axis^(-gamma_axis), "
                      f"gamma = {{{', '.join(f'{a}: {p}' for a, p in decay.powers)}}} (Assumptions.sinkhorn_defect_decay); "
                      f"the traced K={iters} is the model's count at the traced size and is not checked against it; on copied input streams the copy rule's "
                      f"source-constant term takes the eps scale minus gamma (Sinkhorn marginal contraction)")
    return Stated("fixed Sinkhorn iteration count",
                  f"the column-sum defect eps C rho^(K-1) of identical input copies (K={iters}, eps={eps:g}) is fixed "
                  f"along every scaling axis, so the copy rule's source-constant term has the exponent eps + cotangent "
                  f"of claims.SINKHORN_EXECUTED's fixed-size bound, with coefficient C rho^(K-1) (Lean "
                  f"SinkhornColumnSum.sinkhorn_column_sum_sensitivity, Sinkhorn marginal contraction): an upper "
                  f"bound, not attained at the executed K")


class Sinkhorn(Primitive):
    kind = "sinkhorn"
    layout_preserving = True
    first_step_excluded = (
        "the Sinkhorn projection is an iteration of row and column normalisations: its backward map has no "
        "Gaussian closed form (claims.SINKHORN_STEP_DERIVATIVE is an upper bound composed over the "
        "iterations)")
    assumes = (BOUNDED_LOGITS,)
    built_gradient_order = None             # the bound does not determine the order at symmetric inputs

    claims = ("SINKHORN_STEP_DERIVATIVE", "SINKHORN_EXECUTED")

    builders = ("sinkhorn",)

    def capture_law(self, op, laws, scales):
        return Law.MEAN

    def capture_inputs(self, op, laws, scales):
        return ()

    def capture_stated(self, op, laws, scales):
        return (BOUNDED_LOGITS,)

    def equivariant_at(self, op):
        """A square matrix is equivariant only to the same permutation on both axes."""
        return op.attrs["rows"] == op.attrs["cols"]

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

    def stated(self, op, assumptions=None):
        if op.attrs["eps"] == 0:
            return self.assumes + (MARGINAL_CONTRACTION,)
        decay = Mono() if assumptions is None else assumptions.sinkhorn_defect_decay
        return self.assumes + (MARGINAL_CONTRACTION, FIXED_SIZE_DEFECT_SENSITIVITY, POSITIVE_EPS_TRANSFER,
                               _copy_defect(op, decay))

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
    def declared_regime_reads(self, op):
        return (RegimeRead(0, "input"),)

    def forward(self, op, xs, p, ctx):
        size = op.attrs["rows"].size
        # the iteration-uniform executed entry bound, valid for every eps >= 0
        return rules._present(SINKHORN_EXECUTED, size=size)

    def delta(self, op, xs, dxs, p, ctx):
        dx = dxs[0]
        if dx is None:
            return []
        rules._bounded(ctx, op, dx, "input change")
        # each step subtracts the relative change's weighted mean (claims.SINKHORN_STEP_DERIVATIVE): ~ v/n; for eps > 0
        # the constant is 4^iters-type (iters fixed): relative change at most doubles per step, entries Theta(1/n)
        return SINKHORN_STEP_DERIVATIVE.exponent(v=dx, size=op.attrs["rows"].size)

    def backward(self, op, xs, g, p, factor, a):
        # the adjoint of the change map: the same bound
        return SINKHORN_STEP_DERIVATIVE.exponent(v=g, size=op.attrs["rows"].size)

    def fixed_sums(self, op):
        # the final column step makes the sums over the row axis s / (s + eps): exactly one only for eps = 0
        exact = "eps_zero_column_sums_one" in SINKHORN_EXECUTED.facts
        return frozenset({op.attrs["rows"].name}) if op.attrs["eps"] == 0 and exact else frozenset()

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
        if scale is None:
            return MixingBound(Stated("finite Sinkhorn mixing", text + "; eps = 0 makes the column sums exactly one, so "
                                      "a change of the mixing annihilates copies (claims.FIXED_SUM_ANNIHILATION)"),
                               None, contracting=True)
        return MixingBound(Stated(
            "finite Sinkhorn mixing with eps",
            text + f"; the numeric eps has scale {scale}"),
            mono_max(rules._present(SINKHORN_EXECUTED, eps=scale, change=ONE) if fixed_size else [ONE]),
            contracting=True)

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """The logits' gradient on copied streams is the backward map of the output cotangent's centered part plus the
        source-constant part, which reaches the logits only through the column sums: zero for exact column sums (eps =
        0), else the copy defect eps C rho^(K-1) times the cotangent (`MARGINAL_CONTRACTION`): at a fixed iteration count
        claims.SINKHORN_EXECUTED's fixed-size exponent eps + cotangent, contracted by a declared growth
        (`Assumptions.sinkhorn_defect_decay`). The attained reading (``sym.attained``: a doubly centered part from the
        mixing's reader) leaves the contracting defect out."""
        grads = rules.backward(op, xs, g, p, factor, a)
        axis = op.attrs["rows"].name
        scale = None if op.attrs["eps"] == 0 else numeric_scales.get((op.output.name, "eps"), ONE)
        centered = dict.fromkeys(sym.axes[0], grads[0])
        if axis in sym.out_axes:
            part = sym.centered[axis]
            constant = [] if scale is None or sym.attained else self._source_constant(
                op, grads[0], g, scale, a.sinkhorn_defect_decay)
            terms = ([] if part is None else rules.backward(op, xs, part, p, factor, a)) + constant
            centered[axis] = grads[0] = mono_max(terms) if terms else None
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

    def forward_zero(self, op, z, pz):
        return False                        # positive entries

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def demand(self, op, step, out):
        # every entry of the matrix (the last two dims) moves every entry through the normalisations, unless a row
        # has one entry: its softmax is the constant 1, and so is all that follows
        read = out.any((-2, -1), keepdim=True) & (step.shapes[0][-1] > 1)
        return [read.expand(step.shapes[0]).clone()], None

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz(self, op, xs, weight, ctx):
        # in log coordinates the softmax moves an entry by at most 2 max |dz| (its row's spread) and each of the
        # 2 iters - 1 normalisations x / (sum + eps), eps >= 0, at most doubles that: |d log y| <= 4^iters max |dz|.
        # y >= 0 with column sums below 1, so entries are at most 1 and a column's l2 norm at most 1: |dy| <=
        # y |d log y| integrates to an RMS change of at most 4^iters max |dz| / sqrt(rows)
        rows = ctx.size(op.attrs["rows"])
        unit = 1 / math.sqrt(rows)
        return OpBound(("max",), (const(4.0 ** op.attrs["iters"] * unit),), const(unit),
                       also={"max": const(1.0), "l1": const(ctx.numel(op.output.dims) / rows)})

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.sinkhorn(xs[0], op.attrs["iters"], ctx.numeric(op, "eps"))

    def predict(self, op, xs, ctx):
        return 1.0 / ctx.size(op.attrs["rows"]), 1.0

    def limit(self, op, model, xs, layer, name):
        # a smooth map of the (bounded) logits over two fixed dims: the executed iteration on the particles
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output), name)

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
                                       ("batch", 2), ("seq", 4), ("seeds", 3)))


def _conformance_graph() -> Graph:
    """Logits from a learned linear (n x n per position), projected, then used as the weights of a mix of n x n
    learned vectors."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("m", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    b = g.sinkhorn(g.linear(x, (n, n), "W_logits"), n, n, "B", eps=0)
    y = g.mix(b, g.linear(x, (n, n, m), "W_v"), (n, n), "read")
    g.loss(g.linear(g.norm(y, "ln_y", gain=False), vocab, "head"))
    return g

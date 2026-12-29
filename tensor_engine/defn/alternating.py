"""Finite alternating normalisation on a square block. Encode each shared numerator once;
Core.Alternating checks the schedule and its copy and fixed-sum consequences."""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

from .. import core, rules
from .._scalar import real_literal
from ..assumptions import BOUNDED_LOGITS, STREAM_CONSENSUS, Stated
from ..claims import SINKHORN_EXECUTED
from ..errors import DerivationError
from ..exponents import ONE, mono_max
from ..graph import Dim, Op
from . import term
from .memo import dependent, fact, term_for
from .reads import feature_labels
from .scalar import _list, _number


@dataclass(frozen=True)
class Regularizer:
    op: Op
    key: str
    iters: int

    def __call__(self, ctx):
        return ctx.numeric(self.op, self.key)


def matrix(x, rows, cols):
    """Check the executed axes before registering an output, and again on layout refresh."""
    labels = term.laid_out(x, (*term.features(x.dims)[:-2], rows, cols))
    if (labels[-2:] != (rows, cols) or rows.dim.size != cols.dim.size
            or rows.dim.base_size and cols.dim.base_size and rows.dim.base_size != cols.dim.base_size):
        raise DerivationError("alternating normalisation needs trailing axes of one size")
    return term.Input(labels, 0)


def projection(x, rows, cols, epsilon):
    """The term and the fused kernel share the count, epsilon binding and trailing matrix axes."""
    logits = matrix(x, rows, cols)
    eps = term.Const((), epsilon)

    def normalise(y, over, name):
        return term.co("div", y, term.co("add", term.red("sum", (over,), y, name), eps))

    y = normalise(term.co("add", term.softmax(logits, cols, "rows"), eps), rows, "columns")
    for _ in range(epsilon.iters - 1):
        y = normalise(normalise(y, cols, "rows"), rows, "columns")

    def execute(xs, w, ctx):
        from ..torch_ops import sinkhorn
        x = xs[logits.index]
        if x.shape[-2] != x.shape[-1]:
            raise DerivationError("alternating normalisation needs a square matrix")
        return sinkhorn(x, epsilon.iters, epsilon(ctx))
    return term.Defn(y, execute)


@fact
def _regularizer(out):
    return next((t for t in term.walk(out) if isinstance(t, term.Const) and isinstance(t.value, Regularizer)), None)


@fact
def _wire(out, eps):
    """Postorder, references relative to the user. Encode even an unused max eligibility mask."""
    rows, cols = out.labels[-2:]
    shapes = {out.labels: 0, out.labels[:-1]: 1, (*out.labels[:-2], cols): 2}
    axes = {(cols,): 1, (rows,): 2}
    nodes = [t for t in term.walk(out) if t is not eps]
    index = {t: k for k, t in enumerate(nodes)}

    def encode(t):
        def ref(a):
            return 0 if a is eps else index[t] - index[a]

        match t:
            case term.Input(index=i, one_hot=False):
                return f"in {i}"
            case term.Stop(arg=x):
                return f"stop {ref(x)}"
            case term.Co(fn=fn, args=args, attr=None):
                return f"co {core._name(fn)} {_list(map(ref, args))}"
            case term.Red(how=how, over=over, groups=g, first=first, arg=x):
                return f"red {core._name(how)} {axes.get(over, 0)} {g} {int(first is not None)} {ref(x)}"
        return "_"

    return _list(f"{shapes.get(t.labels, 3)} {encode(t)}" for t in nodes)


@dataclass(frozen=True)
class Projection:
    row: int
    rows: Dim
    key: str
    eps: float
    iters: int
    fixed: bool
    uniform: bool


def read(primitive, op, copies=frozenset()):
    if (d := term_for(primitive, op)) is None or (leaf := _regularizer(d.out)) is None:
        return None
    key = leaf.value.key
    eps = real_literal(op.attrs.get(key) if isinstance(key, str) else None, f"{op.output.name}.{key}")
    return checked(op, d.out, leaf, eps, copies, core.available())


@dependent
def checked(op, out, eps_node, eps, copies, native):
    if not native:
        raise DerivationError(f"{op.output.name}: {core.UNAVAILABLE.name}: cannot verify alternating normalisation")
    binding = eps_node.value
    pair = out.labels[-2:]
    if (binding.op is not op or eps_node.labels or eps_node.like is not None or op.param is not None
            or len(op.inputs) != 1 or any(x.dims != op.output.dims for x in op.inputs) or len(set(pair)) != 2
            or type(binding.iters) is not int or binding.iters < 1
            or any(a.sort != term.FEATURE or a.packed or a.dim is None for a in pair)
            or len({a.dim.size for a in pair}) != 1):
        raise DerivationError(f"{op.output.name}: malformed alternating regularizer")
    rows, cols = pair
    try:
        axes = feature_labels(op.output, out.labels)
        row, col = axes.index(rows), axes.index(cols)
        flags = f"{int(row in copies)} {int(col in copies)}"
        reply = core.ask(f"alternating {binding.iters} {_number(eps)} {flags} {_wire(out, eps_node)}")
    except (ValueError, core.CoreError) as e:
        raise DerivationError(f"{op.output.name}: cannot encode the alternating schedule: {e}") from e
    if reply == "_":
        raise DerivationError(f"{op.output.name}: invalid alternating schedule or negative epsilon")
    fixed, uniform = reply
    if fixed == "1" and "eps_zero_column_sums_one" not in SINKHORN_EXECUTED.facts:
        return None
    return Projection(row, rows.dim, binding.key, eps, binding.iters, fixed == "1", uniform == "1")


def scores(primitive, op):
    if projection := read(primitive, op):
        return projection.rows.size, (0,)


def premises(primitive, op):
    return SINKHORN_EXECUTED.rests if scores(primitive, op) else ()


def eps_scale(depth):
    return ONE if depth is None else -depth


def numeric_scales(op, graph, projection):
    from ..primitives import of
    if projection.fixed:
        return {}
    depths = {depth for consumer in graph.ops for index, x in enumerate(consumer.inputs)
              if x == op.output and (depth := of(consumer).input_composition_depth(consumer, index)) is not None}
    if len(depths) > 1:
        requirements = ", ".join(sorted(map(str, depths)))
        raise DerivationError(f"{op.kind} {op.output.name}: conflicting composed-depth requirements {requirements}")
    scale = eps_scale(next(iter(depths), None))
    if not scale.powers:
        return {}
    key = projection.key
    return {key: (scale, f"{op.output.name}.{key} scales as the inverse of the composed mixing depth so eps * depth "
                  "stays fixed (positive-epsilon Sinkhorn mean retention)")}


def copy_backward(projection, op, xs, grads, g, p, factor, a, numeric_scales, sym):
    """Only the sum over source rows controls a source-constant cotangent."""
    axis = projection.rows.name
    centered = dict.fromkeys(sym.axes[0], grads[0])
    if axis in sym.out_axes:
        part = sym.centered[axis]
        terms = [] if part is None else rules.backward(op, xs, part, p, factor, a)
        if not projection.fixed:
            scale = numeric_scales.get((op.output.name, projection.key), ONE)
            terms = terms + _source_constant(projection.rows, grads[0], g, scale, a.sinkhorn_defect_decay)
        centered[axis] = mono_max(terms) if terms else None
        grads[0] = centered[axis]
    return grads, [centered]


def _source_constant(rows, grad, g, scale, decay) -> list:
    """The copy rule's source-constant terms for eps > 0 (``scale``: the eps scale). The proved per-column bound
    absorbs dimension factors only for a fixed-size matrix; otherwise the whole gradient bounds it. A declared
    ``decay`` contracts the defect (and puts the eps scale on the untightened bound)."""
    if rows.size.powers:
        return [grad + scale - decay] if decay.powers else [grad]
    return [term - decay for term in rules._present(SINKHORN_EXECUTED, eps=scale, change=g)]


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


@dataclass(frozen=True)
class EntryFloor:
    """The executed schedule supplying the uniform gap, under its bounded-logit premises."""
    iters: int
    eps: float
    assumes = (BOUNDED_LOGITS,)
    premise = STREAM_CONSENSUS


def mixing_bound(projection, source, composition_depth):
    from ..primitives.base import MixingBound
    rows = projection.rows
    if source != rows.name:
        return None
    iters, eps = projection.iters, projection.eps
    gap = EntryFloor(iters, eps)
    scale = None if projection.fixed else eps_scale(composition_depth)
    fixed_size = not rows.size.powers
    reading = ("the matrix size is constant, so its dimension factors are O(1) and "
               "SINKHORN_EXECUTED gives eps + change" if fixed_size else
               "the matrix size scales, so SINKHORN_EXECUTED supplies no eps-tightened change exponent and the "
               "whole-change bound is used")
    text = ("Under bounded logits and 4 exp(8H) eps <= 1, entries are uniformly Theta(1/n), deviations contract "
            "geometrically, and SINKHORN_EXECUTED's defect-sensitivity bound makes the column-defect variation "
            "eps times an iters-fixed function of the logit change "
            f"(iters={iters}, eps={float(eps):g}; {reading}; SINKHORN_EXECUTED)")
    retention = None if rows.base_size is None else functools.partial(mean_retention, rows.base_size, eps, iters)
    if scale is None:
        stated = Stated("finite Sinkhorn mixing", text + "; eps = 0 makes the column sums exactly one, "
                        "so a change of the mixing annihilates copies (claims.FIXED_SUM_ANNIHILATION)")
        return MixingBound((stated,), None, retention=retention, gap=gap)
    stated = Stated("finite Sinkhorn mixing with eps", text + f"; the numeric eps has scale {scale}")
    defect = mono_max(rules._present(SINKHORN_EXECUTED, eps=scale, change=ONE) if fixed_size else [ONE])
    return MixingBound((stated, _leakage(rows, iters, eps, scale)), defect, retention=retention, gap=gap)


def _leakage(rows, iters, eps, scale) -> Stated:
    """The consensus part's per-block retention under the column eps-defect: exact for identical copies (a
    copy-constant stream), a leading-order reading with disagreement. Proved special cases, which do not discharge
    it: for every iters the column sums are at most ``bound``; for iters >= 2 the cap 1/(1 + eps/n + eps^2) holds for
    every logit (SINKHORN_LEAKAGE) and SINKHORN_STACK_SUP gives the write-free collapse (the "only if"); the
    leading-order reading with disagreement is not proved."""
    n = rows.base_size
    bound = "1 - eps/(n(1+n eps)+eps)" if n is None else f"{float(1 - eps / (n * (1 + n * eps) + eps)):.12g}"
    cap = bound if iters == 1 else "1/(1 + eps/n + eps^2) (SINKHORN_LEAKAGE)"
    bounds = "" if iters == 1 else f"; at most {bound} for every iters"
    size = "" if n is None else f", n={n}"
    text = (f"under bounded sinkhorn logits, per block the consensus of identical copies (a copy-constant stream; "
            f"with disagreement at leading order) keeps between 1 - eps/(m+eps) and "
            f"{cap} (m >= 1/(4 exp(8H)) the pre-final column-sum floor, SINKHORN_EXECUTED; iters={iters}, "
            f"eps={float(eps):g}{size}{bounds}), ~ 1 - eps near a doubly stochastic mixing (m ~ 1). Over L blocks the "
            "loss is <= eta if 4 exp(8H) L eps <= eta (L eps <= eta at m ~ 1) and only if cap^L >= 1 - eta")
    if scale.powers:
        tail = "; the transfer keeps eps times the composed depth fixed: the loss is a fixed factor, not vanishing"
    else:
        tail = "; eps does not shrink with depth: the loss grows with L (depth limit zero, gpt-6-pro p21 Lemma 2)"
    if iters == 1:
        return Stated("Sinkhorn leakage over depth", text + tail)
    return Stated("Sinkhorn leakage over depth", text + tail,
                  special_cases=("sinkhorn_leakage", "sinkhorn_stack_sup"))

"""softmax: attention weights over the implicit key positions (``keys`` of them), with a ``mask``."""
from __future__ import annotations

import itertools
import string
from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property, lru_cache
from typing import Literal, get_args

import numpy as np

from .. import core, provenance, rulelang, rules, softmax_moments
from ..assumptions import SPREAD_ATTENTION, Coherence, Stated
from ..claims import KEY_POSITION_NULL
from ..errors import DerivationError, LimitRefusal
from ..exponents import ONE, Mono, is_mono, mono_max, mono_min
from ..graph import SUMMED, Dim, Graph, Tensor, exact_count
from ..lipschitz import OpBound, const, key_count
from ..overlap import Carry, Role
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Attr, Do, If, Need, Require, claim
from ..rulelang import semantics
from ..index_maps import IndexMap, Map, at_least
from .base import (first_order, NONNEGATIVE, KEPT, KEYS, MASKED, ZERO, Accumulation, Dependence, KeyRestriction, PairCounts,
                   Primitive, Sums, UnsupportedFirstStepError, backward_sum, contracted_pairs, count_attrs, emptied_rows,
                   finite_keys, forward_accumulation, key_position_count,
                   gradient_formed, passes, visible_counts, visible_keys, same_axes, unmasked)
from .base import ForwardSum
from ..softmax_moments import KEY, class_moments, coefficients, mobius, set_partitions
from .keymask import Visibility, score_axes

Mask = Literal["causal", "none"]      # which keys a query sees (`Graph.softmax`)
MASKS = get_args(Mask)
_SHIFT_FACTS = {"causal": "causal_softmax_shift_invariant", "none": "softmax_shift_invariant"}  # KEY_POSITION_NULL's
VISIBLE = Need(Attr("keys"), "attrs[keys]")              # the keys each query sees
ATTENDING = Need(Attr("queries"), "attrs[queries]")      # the queries that see each key


SCORE_ROWS = Stated(
    "independent score rows",
    "Independent rows of Gaussian scores, each key at its own RMS (per-key score scales) and score zero at zero "
    "keys; keys of one row at most equicorrelated, whose shared part against constant mass (a zero key) is one "
    "Gaussian of its own and otherwise cancels; correlated keys without constant mass that are not equicorrelated "
    "are read at their key-centred share, an approximation. Cotangents "
    "are independent of their factors, with position powers at their mean. Shared-input query energy has uniform "
    "factor a + b m where stated. At random scores the query rule drops the frozen-weight realised Gram term "
    "(a - 1) + c b with row-dependent c >= 0.")
QUERY_SHARED_INPUT = Stated(
    "uniform query realised Gram",
    "uniform attention over independent positions given their Gaussian feature covariance, with independent Gaussian "
    "key and value maps of one input and an independent output cotangent with zero between-sequence covariance. "
    "The query transport reads E tr(J_t R J_u R) = (a + b) tr(J_t J_u) + b tr(J_t) tr(J_u) within a sequence "
    "by Isserlis (findings 2026-11-19)")
# what execution leaves unconfirmed on the rows, stated where the rows have the structure (findings 2026-11-06)
CONSTANT_KEY_UNCONFIRMED = Stated(
    "constant-key rows unconfirmed",
    "a constant (zero) key's score class, measured at T = 4 (findings 2026-11-06): the executed key-slot gradient lies "
    "midway between this rule and a Gaussian-key reading, and the rule's effects on the key projection's gradient RMS "
    "and on the key and value projections' step coherence are not confirmed (the value projection's is nearer the "
    "Gaussian-key reading); the query projection's step coherence does not depend on it")
MASKED_ROWS_UNCONFIRMED = Stated(
    "masked-row effects unconfirmed",
    "a fixed mask's visible-key matrix: where it moves a first-step statistic by less than the score-row law's error, "
    "execution does not confirm the move (measured at T = 4 to 8: the value projection's step coherence under a causal "
    "or sliding-window mask, the query projection's gradient RMS under a window over eight keys; findings 2026-11-06). "
    "A blanket flag: the engine does not know which statistics fall below that error")
QUERY_CORRELATION_UNCONFIRMED = Stated(
    "query cross-row correlation unconfirmed",
    "with every key visible to every query, the query gradient's predicted cross-row correlation where no loss "
    "gradient is shared (i.i.d. targets: 0.7-1.2%, measured at T = 4; findings 2026-11-06) is below the score-row "
    "law's error, and execution does not confirm it over uncorrelated rows; on these rows the query projection's step "
    "coherence reads none of that correlation. A blanket flag on every fully visible row set: the rows do not know "
    "whether a loss gradient is shared")


TWO_VISIBLE_KEYS = Stated(
    "at least two visible keys",
    "Each softmax row declared to read logits sees at least two finite keys at the base shape and beyond.")


class Softmax(Primitive):
    kind = "softmax"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    carries_copies = True                   # normalises over key positions, alike for every slice of its dims
    sums = Sums.DECLARED
    layout_preserving = True
    assumes = (SPREAD_ATTENTION,)
    normalises = (VISIBLE, (0,))

    def keeps_entries(self, op):
        return False

    def key_inputs(self, op):
        return (0,)                         # each query's row of keys normalised: the probabilities keep them

    def index_map(self, op):
        from . import of
        from .base import score_source
        source = score_source(op.inputs[0])
        if source is not None and (support := of(source).index_map(source).mask) is not None and support.singleton:
            return IndexMap((Map(detached=True),), rows=None)
        extent = _declared_key_extent(op)
        keys = exact_count(extent)
        plain = op.attrs["plain_rows"]
        if keys == 1 and op.attrs["nonempty_rows"]:
            return IndexMap((Map(detached=True),), rows=1)    # every row is the same constant 1
        # Along growth rays from the base, a nonshrinking count Dim never falls below its declared base.
        nonshrinking = isinstance(extent, Dim) and (extent.base_size or 0) >= 2 and ONE.le(extent.size)
        many = nonshrinking or (keys >= 2 if keys is not None else extent is not None and at_least(extent, 2))
        causal = _mask(op) == "causal"
        support = None if plain and many else (2, TWO_VISIBLE_KEYS)
        return IndexMap((Map(keys="prefix" if causal else "all", passes=True, lag=int(causal), key_support=support,
                             row_use="" if causal else "normalize"),), None)

    def axis_links(self, op):
        return same_axes(op, [0])

    builders = ("softmax",)

    @staticmethod
    def softmax(graph: Graph, x: Tensor, name: str, mask: Mask = "causal", keys: Mono | None = None,
                queries: Mono | None = None, key_count=None) -> Tensor:
        """Softmax over the implicit key positions (``keys`` of them per query, ``queries`` per key; default: a
        key-restricted input's (`Primitive.visible_keys`), else its unrestricted pairs or the graph's ``seq``).
        ``mask``: "causal" (each query sees
        itself and earlier positions; key k is seen by T - k queries, Theta(T)) or "none" (every query sees every key,
        or every key a restricted input leaves visible). ``key_count``: the finite key-count expression when it is
        not the queries'."""
        if mask not in MASKS:
            raise ValueError(f"unknown softmax mask {mask!r}; one of {MASKS}")
        shown = softmax_pairs(graph, x, mask, keys, queries)
        restriction = None if mask == "causal" else visible_keys(x)
        plain = restriction is None or restriction.hidden != MASKED
        nonempty = plain or restriction.pairs is not None and not restriction.empty
        if key_count is None and plain and (axes := score_axes(graph, x)) is not None and exact_count(axes[1]) == 1:
            key_count = 1
        return graph._op(Softmax.kind, (x,), x.dims, name, keys=shown.keys, queries=shown.queries, mask=mask,
                         plain_rows=plain, nonempty_rows=nonempty, **count_attrs(key_count))

    # ----- theory --------------------------------------------------------------------------------------------------
    def local_along(self, op, dim, index):
        return True       # normalises a query's scores over its keys: the query position is kept

    def overlap_carry(self, op, i):
        return Carry(Role.ROWS) if plain_rows(op.inputs[0]) else None     # its own mask's rows, not masked upstream

    rule_set = rulelang.RuleSet(
        "softmax",
        # T weights summing to 1: uniform at init, within e^{+-2M}/T for a score range <= 2M (spread attention: assumed)
        forward=rulelang.Do(rulelang.Regime(0, "input"), claim("SOFTMAX_UNIFORM_INIT", keys=VISIBLE)),
        # d p_k = p_k (d s_k - <p, d s>): the backward map applied to ds (claims.SOFTMAX_DERIVATIVE)
        delta=If(Absent(DX), NOTHING,
                 Do(Require(DX, BOUNDED_CHANGE), claim("SOFTMAX_DERIVATIVE", v=DX, keys=VISIBLE))),
        # within e^{+-4M} of v/K for a score range <= 2M (spread attention, assumed); sharp attention (range ~ ln K)
        # gives O(v)
        backward=(claim("SOFTMAX_DERIVATIVE", v=G, keys=VISIBLE),))
    claims = rule_set.claims() + ("KEY_POSITION_NULL",)       # its invariance reads the shift facts

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """First-order centering of the smooth softmax Jacobian applied to the cotangent."""

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}]
        for axis in sym.axes[0]:
            part = sym.centered.get(axis)
            terms = [] if part is None else rules.backward(op, xs, part, p, factor, a)
            dev = sym.devs[0].get(axis)
            if dev is not None:
                terms.append(grads[0] + dev - xs[0])
            centered[0][axis] = mono_max(terms) if terms else None
        return grads, centered

    def visible_keys(self, op):
        # its weights are spread over these pairs (an attend sums over them)
        return KeyRestriction(PairCounts(op.attrs["keys"], op.attrs["queries"]), ZERO, empty=emptied_rows(op))

    def sum_rule(self, op, d):
        return softmax_sums(op, d, gradient_formed(op, d, 0))

    def forward_sums(self, op):
        return softmax_forward(semantics.quantity(VISIBLE, op))

    def count_dims(self, op):
        return softmax_counts(op)

    def carried(self, op):
        return ()                           # weights over positions, not the scores' coordinates

    def dependence(self, op):
        return Dependence()     # scores' rows read as independent: covered by its stated assumption

    def logits(self, op):
        return op.inputs[0]

    def invariance(self, op, out, copies):
        # softmax(s + c) = softmax(s) for any c constant along the keys (claims.KEY_POSITION_NULL, per mask; a mask
        # without a proved fact gets none)
        shifts = _SHIFT_FACTS.get(_mask(op)) in KEY_POSITION_NULL.facts
        return [passes(out) | ({KEYS} if shifts else set())]

    def divisor_nonzero(self, op, z, step=None):
        """A row's sum of exponentials: nonzero unless every key it reads is masked (-inf), e.g. a fully padded row
        (an unknown logit is taken finite: -inf is a structural constant)."""
        if step is None:
            return unmasked(op.inputs[0])
        return readable(_mask(op), step.constants[0]).any(2, keepdim=True)

    def forward_zero(self, op, z, pz):
        return False                        # weights summing to 1

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def entry_floor(self, op, floors):
        return NONNEGATIVE                  # exponentials over their sum (a masked entry exactly 0)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def lipschitz(self, op, xs, weight, ctx):
        # per (query, feature) row over its visible keys, dp = p (ds - <p, ds>): ||dp||_1 is ds's mean absolute
        # deviation under p, at most (max - min) / 2 <= max |ds| (a convex domain: the bound integrates); rows sum to 1
        return OpBound(("max",), (const(1.0),), const(1.0), "keys_l1", keys=key_count(op, ctx),
                       also={"max": const(1.0)})

    def constants(self, op, step):
        import torch

        from .dependence import softmax_constants
        out = softmax_constants(readable(_mask(op), step.constants[0]), 2)
        return out.where(torch.as_tensor(self.divisor_nonzero(op, [False], step)), float("nan"))

    def run(self, op, xs, w, ctx):
        return softmax(xs[0], _mask(op))

    def predict(self, op, xs, ctx):
        # the score RMS and the visibility (the key restriction its input's producer noted, else its mask), for the attend
        # that reads these probabilities
        ctx.notes[op.output] = (xs[0][0], row_visibility(op, ctx))
        return float("nan"), 0.0            # probabilities: not a unit-scale tensor

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT        # a first-step claim: not a rule claim of `claims`
        rows = first_step_rows(op, xs, sc, SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
        # the attend reads its weights at these classes
        return StepRule(score_backward(sc, op.inputs[0], rows), classes=xs[0].score_classes)

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        import torch
        x = xs[0]
        fn = model.fn(op)
        if x.mask is not None:          # the scores' key mask: those entries are -inf, their weights exactly 0
            hidden = x.mask.expand(x.shape)
            if _mask(op) == "causal":       # the op's own mask hides the future keys too
                queries, keys = x.shape[1:3]
                future = ~torch.ones(queries, keys, dtype=torch.bool).tril()
                hidden = hidden | future.reshape(1, queries, keys, *[1] * (len(x.shape) - 3))
            if bool(hidden.all(x.axes.index("K")).any()):
                raise LimitRefusal(f"{name}: a fully masked softmax row produces NaNs in execution")
            masked, plain = x.mask, fn
            fn = lambda s: plain(s.masked_fill(masked, float("-inf")))
        return model.smooth(fn, op, x, x.axes, name)


def _mask(op) -> str:
    return op.attrs["mask"]


def first_step_rows(op, xs, sc, row_energy) -> ScoreRows | None:
    """The `ScoreRows` of a softmax-like op's first step at its scores' classes and the visibility it noted (with its
    sink, if any); ``row_energy``: the claim's row energy of fixed weights."""
    score_rms, mask = sc.ctx.notes[op.output]
    visible = first_step_visibility(op, mask, sc.extent(xs[0]), finite_keys(op, sc.ctx), sc.seq_len)
    classes = xs[0].score_classes
    row_rms, constant, scale, common = classified(op, classes, score_rms, visible, mask.sink)
    rows = build_score_rows(visible, row_rms, row_energy, constant, mask.sink, scale, common)
    return None if rows is None else replace(rows, classes=classes)


def score_backward(sc, scores, rows: ScoreRows | None):
    """The weights' gradient -> the gradient formed for ``scores``: its mean square per entry -> the score gradient's
    row-summed mean square (the claim's row energy averaged over the row law, at the values' covariance), carrying
    ``rows``."""
    from ..step_constants import mixed_gaussian

    def backward(gp):
        if rows is None:
            return (replace(mixed_gaussian(sc, scores, gp, 0.0), score_rows=None),)
        valued = replace(rows, values=gp.key_uses)
        return (replace(mixed_gaussian(sc, scores, gp, gp.rms ** 2 * valued.energy), score_rows=valued),)
    return backward


def softmax_counts(op) -> tuple[Dim, ...]:
    """The visible keys in a denominator; an added sink is one fixed term."""
    return (Dim(SUMMED, semantics.quantity(VISIBLE, op)),)


def softmax_forward(keys: Mono, axes: tuple[tuple, ...] | None = None) -> tuple[ForwardSum, ...]:
    """A softmax's normaliser over its ``keys`` entries: convex weights, so bounded (`ForwardSum.bounded`)."""
    return (ForwardSum("denominator", keys, True, axes),)


def softmax_sums(op, d, backward: bool) -> tuple[Accumulation, ...]:
    """A softmax's normaliser, a sum of positive exponentials over its declared entries (aligned), and, when its
    backward runs, sum_k p_k g_k over them (`backward_sum`)."""
    keys = forward_accumulation(op, "denominator", ONE).length
    sums = (forward_accumulation(op, "denominator", rules.aligned_gain(keys, Coherence.ALIGNED)),)
    return sums + ((backward_sum("weighted gradient", keys, d),) if backward else ())


def _declared_key_extent(op):
    """Read the local physical count declaration, without inferring an extent from a growth monomial."""
    from . import of

    extent = key_position_count(op)
    scores = op.inputs[0]
    layout = scores.physical_layout
    if extent is None and layout is not None and len(layout) == len(scores.dims) + 3:
        extent = layout[2]
    producer = scores.producer
    if extent is None and producer is not None and of(producer).contracts_pairs:
        extent = key_position_count(producer)
    return extent


def plain_rows(scores: Tensor) -> bool:
    """Whether a softmax-like op over ``scores`` has its own mask's rows (causal or none: each row a softmax over a
    prefix of the keys), not rows restricted upstream (masked logits: a key mask or a join of them,
    `Primitive.visible_keys`)."""
    restriction = visible_keys(scores)
    return restriction is None or restriction.hidden != MASKED


def softmax_of(t: Tensor):
    """The softmax op producing ``t`` (rows summing to 1, unlike a sink softmax's, a sigmoid's or dropout's), or None.
    Structural: the sink is a predicted note (`Visibility.sink`), not a graph fact."""
    return t.producer if t.producer is not None and t.producer.kind == Softmax.kind else None


def pairs_of(graph: Graph, t: Tensor, keys: Mono | None, queries: Mono | None, hidden: str) -> PairCounts:
    """``keys`` / ``queries`` where given, else the pairs ``t`` is restricted to with the others held at ``hidden``
    (`visible_counts`), else its unrestricted pairs or the graph's ``seq``. An underived restriction refuses even
    given counts, as do zero weights read from masked logits (-inf, not 0, at the hidden pairs)."""
    restriction = visible_keys(t)
    if hidden == ZERO and restriction is not None and restriction.hidden == MASKED:
        raise DerivationError(f"{t.name}: masked logits read as attention weights hold -inf, not 0, at their hidden pairs, "
                         "so the pairs an attend sums over are not derivable")
    shown = visible_counts(t, hidden) or contracted_pairs(t) or PairCounts(graph.counts.seq, graph.counts.seq)
    if queries is None and shown.queries is None:
        raise DerivationError(f"{t.name}: the input query scale is unresolved; give queries")
    return PairCounts(shown.keys if keys is None else keys, shown.queries if queries is None else queries)


def row_visibility(op, ctx) -> Visibility:
    """The keys each row of a softmax-like op sees: its own mask's for `plain_rows`, else the restriction noted where its
    masked logits come from (`noted_visibility`)."""
    if plain_rows(op.inputs[0]):
        return Visibility(_mask(op))
    restricted = noted_visibility(op.inputs[0], ctx)
    if restricted is None:
        raise ValueError(f"{op.output.name}: its keys are restricted upstream, but no key visibility was noted")
    return restricted


def noted_visibility(t: Tensor, ctx) -> Visibility | None:
    """The key visibility noted (`Keymask.predict`, `Concat.predict`) where ``t``'s masked logits come from, through
    ops that keep them (`Primitive.hidden_after`); None for plain rows, where none was noted, or where the restriction
    is underived."""
    from . import of
    while not plain_rows(t) and visible_keys(t).keys is not None:
        note = ctx.notes.get(t)
        if isinstance(note, Visibility):
            return note
        op = t.producer
        held = [x for x in op.inputs if not plain_rows(x)]
        if len(held) != 1 or of(op).hidden_after(op, MASKED) != KEPT:
            return None
        t = held[0]
    return None


def softmax_pairs(graph: Graph, x: Tensor, mask: str, keys: Mono | None, queries: Mono | None) -> PairCounts:
    """The visible pair counts: an implicit causal mask shows at most one key per query index in the longest row."""
    if not plain_rows(x) and mask != "none":
        why = visible_keys(x).why
        raise ValueError(f"softmax of {x.name}: its keys are restricted upstream"
                         + (f" ({why})" if why == core.UNAVAILABLE.name else "; use mask='none'"))
    shown = pairs_of(graph, x, keys, queries, MASKED)
    if mask == "causal" and keys is None:
        # The last query sees min(number of queries, number of keys) keys.
        visible = mono_min([shown.keys, shown.queries])
        if not is_mono(visible):
            raise DerivationError(f"softmax of {x.name}: the causal key count grows differently by direction; give keys")
        return shown._replace(keys=visible)
    return shown


def causal_softmax(scores):
    """Softmax over keys (dim 2), each query attending to itself and earlier positions."""
    import torch
    queries, keys = scores.shape[1:3]
    allowed = torch.ones(queries, keys, dtype=torch.bool, device=scores.device).tril()
    allowed = allowed.view(1, queries, keys, *([1] * (scores.dim() - 3)))
    return torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=2)


def softmax(scores, mask: str = "causal"):
    """Softmax over keys (dim 2), causally masked or unmasked."""
    import torch
    if mask == "causal":
        return causal_softmax(scores)
    if mask == "none":
        return torch.softmax(scores, dim=2)
    raise ValueError(f"unknown softmax mask {mask!r}")


DEGREE = 4              # the highest weight moment `ScoreRows` reads (E[A V A] is quartic in the weights)


@dataclass(frozen=True, slots=True)
class _Band:
    """Rational intervals for object einsums. Point operands stay numbers (including exact mask zeros)."""
    low: Fraction
    high: Fraction

    def __add__(self, other):
        if isinstance(other, _Band):
            return _Band(self.low + other.low, self.high + other.high)
        return _Band(self.low + other, self.high + other) if other else self

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, _Band):
            ends = [x * y for x in (self.low, self.high) for y in (other.low, other.high)]
            return _Band(min(ends), max(ends))
        if not other:
            return 0
        if other == 1:
            return self
        a, b = self.low * other, self.high * other
        return _Band(min(a, b), max(a, b))

    __rmul__ = __mul__


def _ends(x):
    return (x.low, x.high) if isinstance(x, _Band) else (Fraction(x), Fraction(x))


def _rational(x):
    return int(x) if x in (0, 1, -1) else Fraction(x)


def _read_rows(enclose):
    """Check each output after the signed contraction(s), not their intermediate coefficients."""
    from ..constants import checked, midpoint
    from ..gauss_quad import refined

    def read(label, array):
        return np.vectorize(lambda x: midpoint(checked(label, *_ends(x), 0)), otypes=[float])(array)

    return refined("softmax row contraction", enclose, read=read)


@lru_cache(maxsize=8192)
def _pattern_coefficients(classes: tuple, constant: int, common: float, degree: int, sink: float | None, level) -> dict:
    """kappa(sizes, e) = Sum_{pi <= sigma} mu(pi, sigma) m(pi, e) for sigma a partition of each class's Gaussian positions
    into blocks of ``sizes`` (one tuple per class): the weight `RowLaw.expect` gives the sum with sigma's equalities and no
    distinctness."""
    m = class_moments(classes, constant, degree, sink, common)
    result = {}
    for sizes, e in m.keys():
        blocks = [(k, size) for k, class_sizes in enumerate(sizes) for size in class_sizes]
        terms = {}
        for split in itertools.product(*(tuple(set_partitions(tuple(range(size)))) for _, size in blocks)):
            parts = [[] for _ in sizes]
            for (k, _), refined in zip(blocks, split):
                parts[k].extend(len(b) for b in refined)
            key = tuple(tuple(sorted(p, reverse=True)) for p in parts), e
            terms[key] = terms.get(key, 0) + mobius(split)
        low, high = m.bounds(terms, level)
        result[sizes, e] = low if low == high else _Band(low, high)
    return result


def _mean_row_energy(law, row_energy) -> float:
    """Average the claim polynomial over all rows before checking the width."""
    from ..constants import MOMENT_TOLERANCE
    from ..gauss_quad import linear_range, refined
    poly = row_energy(KEY)
    if not poly.terms:
        return 0.0
    rows = [(Fraction(count, len(law.visible)), class_moments(classes, c, law.degree, law.sink, common),
             coefficients(poly, tuple(n for n, _ in classes), c))
            for (classes, c, common), count in Counter(law.rows).items()]
    bounds = {}

    def enclosure(level):
        for _, m, terms in rows:
            if m in bounds:
                lo, hi = bounds[m]
                if hi - lo <= Fraction(MOMENT_TOLERANCE) * hi:
                    continue  # nonnegative summands: only refine rows over their share of the budget
            bounds[m] = m.enclosure(terms, level)
        return linear_range((weight, bounds[m]) for weight, m, _ in rows)

    return refined("mean score energy", enclosure)


def mean_sum_p2(keys: int, score_rms: float) -> float:
    """E Sum p^2 over a row of ``keys`` i.i.d. Gaussian scores."""
    return softmax_moments.row_moments(keys, 0, score_rms, 2).read({((2,), 0): keys})


def _union(pairs):
    """The representative of each letter once ``pairs`` of letters are merged."""
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for a, b in pairs:
        parent[find(b)] = find(a)
    return find


@dataclass(frozen=True, eq=False)
class RowLaw:
    """Independent rows over visible keys in exchangeable classes: Gaussian keys (scores i.i.d. N(0, (score_rms_t scale_k)^2)
    in the class of their ``scale`` k, plus a part N(0, common_t^2) shared by the row's Gaussian keys) and constant keys
    (score exactly 0, so one common weight); a sink logit's weight is dropped. Pattern intervals carry through all Möbius
    sums and contractions. Built by `row_law`."""
    visible: np.ndarray             # (rows, keys) bool
    score_rms: tuple                # per row
    constant: np.ndarray            # (keys,) bool
    degree: int                     # the most weights of one row an expectation reads
    sink: float | None = None
    scale: np.ndarray | None = None     # (keys,) each Gaussian key's score RMS over its row's (None: all 1)
    common: tuple | None = None         # per row: the RMS of the part its Gaussian keys share (None: none)

    @cached_property
    def compositions(self) -> tuple:
        """(Gaussian keys, constant keys, score RMS) per row."""
        gaussian = (self.visible & ~self.constant).sum(axis=1)
        constant = (self.visible & self.constant).sum(axis=1)
        return tuple(zip(map(int, gaussian), map(int, constant), self.score_rms))

    @cached_property
    def _scales(self) -> tuple:
        """The distinct Gaussian key scales."""
        return tuple(np.unique(self.scale[~self.constant])) if self.scale is not None else (1.0,)

    @cached_property
    def _classes(self) -> list:
        """Per Gaussian scale the visible keys at it, then the constant keys: the key masks the patterns sum over."""
        scale = np.ones(self.visible.shape[1]) if self.scale is None else self.scale
        return [self.visible & ~self.constant & (scale == s) for s in self._scales] + [self.visible & self.constant]

    @cached_property
    def rows(self) -> tuple:
        """Per row its ((keys, score RMS) per Gaussian scale, constant keys, shared RMS)."""
        counts = np.array([mask.sum(axis=1) for mask in self._classes]).T
        common = self.common or (0.0,) * len(self.visible)
        return tuple((tuple((int(n), rms * s) for n, s in zip(row[:-1], self._scales)), int(row[-1]), shared)
                     for row, rms, shared in zip(counts, self.score_rms, common))

    @cached_property
    def _masks(self) -> dict:
        return {k: mask.astype(object) for k, mask in enumerate(self._classes) if mask.any()}

    def _coefficients(self, level) -> dict:
        tables = {row: _pattern_coefficients(*row, self.degree, self.sink, level) for row in set(self.rows)}
        return {key: np.array([tables[row][key] for row in self.rows]) for key in tables[self.rows[0]]}

    def _patterns(self, row: str, keys: str, coefficients):
        """Per class assignment of ``keys`` and partition sigma of each Gaussian class's positions: the einsum factors
        (coefficient, class masks) and the letters sigma merges."""
        last = len(self._classes) - 1
        for assignment in itertools.product(list(self._masks), repeat=len(keys)):
            per_class = [list(set_partitions(tuple(i for i, c in enumerate(assignment) if c == k))) for k in range(last)]
            for split in itertools.product(*per_class):
                sizes = tuple(tuple(sorted(map(len, class_blocks), reverse=True)) for class_blocks in split)
                factors = [(coefficients[sizes, assignment.count(last)], row)]
                factors += [(self._masks[k], row + keys[b[0]]) for k, class_blocks in enumerate(split) for b in class_blocks]
                factors += [(self._masks[last], row + keys[i]) for i, c in enumerate(assignment) if c == last]
                yield factors, [(keys[b[0]], keys[i]) for class_blocks in split for b in class_blocks for i in b[1:]]

    def expect(self, groups, operands, out: str) -> np.ndarray:
        """Sum over the letters not in ``out`` of prod ``operands`` (array, einsum letters) times E[prod p]: each group
        (row letter, key letters) is one row's weights at those keys, rows of different groups independent."""
        if any(len(keys) > self.degree for _, keys in groups):
            raise ValueError(f"expectation of {groups} reads more than {self.degree} weights of a row")
        return _read_rows(lambda level: self.contract(groups, operands, out, level))

    def contract(self, groups, operands, out, level):
        """Unrounded contraction for composition in a signed expression at one refinement level."""
        coefficients = self._coefficients(level)
        operands = [(np.frompyfunc(_rational, 1, 1)(a), s) for a, s in operands]
        extent = {letter: a.shape[i] for a, s in operands for i, letter in enumerate(s)}
        extent |= {row: len(self.visible) for row, _ in groups}
        extent |= {key: self.visible.shape[1] for _, keys in groups for key in keys}
        total = np.zeros([extent[letter] for letter in out], dtype=object)        # no pattern at all when no row sees a key
        for patterns in itertools.product(*(self._patterns(row, keys, coefficients) for row, keys in groups)):
            find = _union([pair for _, merges in patterns for pair in merges])
            ops = [(a, "".join(map(find, s))) for a, s in [*operands, *(f for factors, _ in patterns for f in factors)]]
            size = {letter: a.shape[i] for a, s in ops for i, letter in enumerate(s)}
            fresh = iter(sorted(set(string.ascii_letters) - set(size) - set(out)))
            target = ""
            for letter in map(find, out):           # a letter sigma merged into another output: its diagonal
                if letter in target:
                    new = next(fresh)
                    ops.append((np.eye(size[letter], dtype=object), letter + new))
                    letter = new
                target += letter
            total += np.einsum(f"{','.join(s for _, s in ops)}->{target}", *(a for a, _ in ops), optimize=True)
        return total

    def across(self, left: str, right: str, operands, out: str, level) -> np.ndarray:
        """`expect` over pairs of distinct rows t != u (letters t, u): ``left``'s weights in row t, ``right``'s in row u."""
        return self.contract((("t", left), ("u", right)), [*operands, (1.0 - np.eye(len(self.visible)), "tu")], out, level)

    def within(self, left: str, right: str, operands, out: str, level) -> np.ndarray:
        """`across`'s t = u terms: one row's weights at ``left`` and ``right`` (u read as t)."""
        same = str.maketrans("u", "t")
        return self.contract((("t", left + right),), [(a, s.translate(same)) for a, s in operands], out.translate(same), level)

    def pairs(self, left: str, right: str, operands, out: str) -> np.ndarray:
        """`across` and `within`: every row pair."""
        return _read_rows(lambda level: self.across(left, right, operands, out, level)
                          + self.within(left, right, operands, out, level))


def row_law(visible: np.ndarray, score_rms, degree: int, constant: np.ndarray | None = None,
            sink: float | None = None, scale: np.ndarray | None = None, common=None) -> RowLaw:
    """The `RowLaw` of the (rows, keys) ``visible`` keys for expectations of up to ``degree`` weights of one row (the
    moment tables are built to it); ``score_rms`` a scalar or one per row, ``constant`` a bool per key (True: score exactly
    0) or None, ``scale`` each Gaussian key's score RMS over its row's, ``common`` each row's shared score RMS."""
    visible = np.asarray(visible, dtype=bool)
    if visible.ndim != 2:
        raise ValueError(f"visible keys must be (rows, keys), not {visible.shape}")
    rms = np.broadcast_to(np.asarray(score_rms, dtype=float), visible.shape[:1])
    if not (np.isfinite(rms).all() and (rms >= 0).all()):
        raise ValueError(f"score RMS {rms} must be finite and non-negative")
    constant = np.zeros(visible.shape[1], dtype=bool) if constant is None else np.asarray(constant, dtype=bool)
    if constant.shape != visible.shape[1:]:
        raise ValueError(f"constant keys {constant.shape} against {visible.shape[1]} keys")
    common = None if common is None else tuple(map(float, np.broadcast_to(common, visible.shape[:1])))
    scale = None if scale is None else np.asarray(scale, dtype=float)
    return RowLaw(visible, tuple(map(float, rms)), constant, degree, sink, scale, common)


# (A V A')_ij = Sum_ab A_ia V_ab A'_bj, A_ia = p_i delta_ia - p_i p_a: per term its sign, A's and A''s weights, V's letters
_SANDWICH = ((1, "i", "j", "ij"), (-1, "i", "bj", "ib"), (-1, "ia", "j", "aj"), (1, "ia", "bj", "ab"))


@dataclass(frozen=True, eq=False)
class ScoreRows:
    """Second moments of a score gradient dS_t = A_t dP_t (A_t = diag P_t - P_t P_t^T over row t's visible keys) for
    dP_ts = dO_t . v_s: E[dS_t dS_u^T] = Lambda_tu D_tu, D_tt = E[A_t V A_t] and D_tu = E[A_t] V E[A_u] (V the values'
    position covariance), enclosed under the row law (`RowLaw`, `SCORE_ROWS`; findings 2026-10-24)."""
    stated = SCORE_ROWS                 # the law it rests on (`StepContext.state`)
    law: RowLaw
    # E Sum_k dS_k^2 per unit dP variance at Lambda = V = I, from the claim's row polynomial.
    unit_energy: float
    values: np.ndarray | None = None    # V (None: independent values, the identity)
    classes: ScoreClasses | None = None     # the operands' classes the rows were built on (None: none noted)
    uniform: bool = False               # all score RMSs exactly zero, without a sink

    @property
    def value_source(self) -> tuple[Tensor, bool] | None:
        return getattr(self.values, "source", None)

    @property
    def visible(self) -> np.ndarray:
        return self.law.visible

    @property
    def unconfirmed(self) -> tuple[Stated, ...]:
        """The rules on these rows execution does not confirm, by the rows' structure."""
        seen = self.classes is not None and (self.visible & self.classes.constant).any()
        constant = (CONSTANT_KEY_UNCONFIRMED,) if seen else ()
        return constant + ((QUERY_CORRELATION_UNCONFIRMED,) if self.visible.all() else (MASKED_ROWS_UNCONFIRMED,))

    @cached_property
    def energy(self) -> float:
        """At general V contract tr(A V A) directly: the unit-energy ratio cancels."""
        if self.values is None:
            return self.unit_energy
        eye = np.eye(len(self.values))
        return float(_read_rows(lambda level: self._within(self.values, [(eye, "ji")], "t", level).sum()
                                * Fraction(1, len(self.visible))))

    @cached_property
    def _active(self):
        # A singleton without a sink has zero Jacobian. Drop it before widening independent terms.
        live = self.visible.sum(axis=1) > (0 if self.law.sink is not None else 1)
        return np.outer(live, live)

    def _across(self, v, operands, out, level):
        """Sum over rows t != u of E[A_t] V E[A_u] against ``operands``."""
        return sum(sign * self.law.across(a, b, [(v, s), *operands, (self._active, "tu")], out, level)
                   for sign, a, b, s in _SANDWICH)

    def _within(self, v, operands, out, level):
        """Sum over rows t of E[A_t V A_t] against ``operands``."""
        return sum(sign * self.law.within(a, b, [(v, s), *operands], out, level) for sign, a, b, s in _SANDWICH)

    def query(self, weights: np.ndarray) -> np.ndarray:
        """Independent reading weights_tu tr(D_tu K), centring any shared part of the keys."""
        n = self.visible.shape[1]
        v = np.eye(n) if self.values is None else np.diag(np.diag(self.values))
        k = np.eye(n)
        operands = [(weights, "tu")]
        if self.classes is not None and any(self.law.common or ()):
            # shared parts against constant mass are not centred away; a row without constant mass has dS_t summing to
            # zero, so the full K reads it as the centred share does (alike for equicorrelated keys, exactly)
            k = self.classes.keys
        elif self.classes is not None:
            share = np.sqrt(self.classes.centred(self.visible))
            operands.extend([(share, "t"), (share, "u")])
            k = np.diag(np.diag(self.classes.keys))
        operands.append((k, "ji"))
        return _read_rows(lambda level: self._across(v, operands, "tu", level)
                          + self._within(v, operands, "tu", level))

    def uniform_query_traces(self, a: float, b: float) -> np.ndarray:
        """The uniform query row-pair traces including the realised Gram pairing (`QUERY_SHARED_INPUT`)."""
        visible = self.visible.astype(float)
        m = visible.sum(axis=1)
        sizes = np.outer(m, m)
        overlap = visible @ visible.T
        # tr(J_t J_u) in terms of the visible counts and their intersection, exactly zero for singleton rows.
        traces = overlap * (sizes - m[:, None] - m + overlap) / sizes ** 2
        trace = (m - 1) / m                # tr J_t at uniform weights
        return (a + b) * traces + b * np.outer(trace, trace)

    def source(self, weights: np.ndarray) -> np.ndarray:
        """Sum_tu weights_tu D_tu: the key-axis covariance of Sum_t dS_ts q_t for weights Lambda o Q (Q: the queries'
        position covariance); a key no row sees gets exactly zero."""
        v = np.eye(self.visible.shape[1]) if self.values is None else self.values
        operands = [(weights, "tu")]
        return _read_rows(lambda level: self._across(v, operands, "ij", level)
                          + self._within(v, operands, "ij", level))

    def between(self, weights: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Sum_tu weights_tu E[A_t] V E[A_u] on the key axis: two sequences' rows, drawn independently, at the values'
        between-sequence covariance V = ``values``."""
        return _read_rows(lambda level: sum(
            sign * self.law.contract((("t", a), ("u", b)), [(values, s), (weights, "tu"), (self._active, "tu")], "ij", level)
            for sign, a, b, s in _SANDWICH))


def build_score_rows(visible: np.ndarray, score_rms, row_energy, constant: np.ndarray | None = None,
                     sink: float | None = None, scale: np.ndarray | None = None, common=None) -> ScoreRows | None:
    """The `ScoreRows` of `row_law`'s rows (``row_energy``: the claim's row energy of fixed weights); None if no row's
    weights move with its scores (two visible keys, or one beside a sink)."""
    law = row_law(visible, score_rms, DEGREE, constant, sink, scale, common)
    if not (law.visible.sum(axis=1) > (0 if sink is not None else 1)).any():
        return None
    uniform = sink is None and not np.any(score_rms)
    return ScoreRows(law, _mean_row_energy(law, row_energy), uniform=uniform)


@dataclass(frozen=True, eq=False)
class ScoreClasses:
    """The score rows' classes from a contraction's operands' per-position variances and the keys' position covariance
    (`Contract.first_step`): each query row's Gaussian-key score RMS over the predicted one (0: a zero query), the constant
    keys (a zero key: score exactly 0) and the keys' normalised position covariance K (`centred_share`). Carried on the
    scores' and the softmax weights' `Stat.score_classes` for the softmax and the attend."""
    row_scale: np.ndarray           # (queries,)
    constant: np.ndarray            # (keys,) bool
    keys: np.ndarray                # (keys, keys)
    _centred: dict = field(default_factory=dict, init=False, repr=False)

    def centred(self, visible: np.ndarray) -> np.ndarray:
        """`centred_share` of the keys over each row's visible Gaussian keys, once per visibility (`classified` reads it for
        the rows' score RMS, `ScoreRows.query` for the keys)."""
        visible = np.asarray(visible, dtype=bool)
        key = (visible.shape, visible.tobytes())
        if key not in self._centred:
            self._centred[key] = centred_share(visible & ~self.constant, self.keys)
        return self._centred[key]

    @property
    def one_law(self) -> bool:
        """Whether every position is at one law (only the keys' correlations noted)."""
        return not self.constant.any() and np.allclose(self.row_scale, 1.0, rtol=1e-9, atol=0.0)


def centred_share(visible: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Per query row, tr(Pi K_A Pi) / ((n_A - 1) mean diag K_A) over the row's visible positions A (Pi: their centring):
    the energy share not common to all of them (1 - rho for equicorrelated K, exactly; others approximately, findings
    2026-10-31); 1 where that is 0 / 0."""
    v = visible.astype(float)
    n, trace = v.sum(axis=1), v @ np.diag(cov)
    denominator = (n - 1) * trace
    return np.divide(n * trace - np.einsum("ta,ab,tb->t", v, cov, v), denominator, out=np.ones(len(v)),
                     where=denominator > 0)


def _key_scales(share: np.ndarray, constant: np.ndarray) -> np.ndarray:
    """Each Gaussian key's score RMS over the mean one, keys of equal variance (to 1e-9 relative) sharing one value."""
    scale = np.ones(len(share))
    nonzero = share[~constant]
    if not nonzero.size or np.allclose(nonzero, nonzero.mean(), rtol=1e-9, atol=0.0):
        return scale
    groups = []
    for value in np.sort(nonzero):
        if groups and np.isclose(value, groups[-1][0], rtol=1e-9, atol=0.0):
            groups[-1].append(value)
        else:
            groups.append([value])
    for group in groups:
        scale[~constant & np.isclose(share, group[0], rtol=1e-9, atol=0.0)] = np.sqrt(np.mean(group) / nonzero.mean())
    return scale


CORRELATION_RTOL = 1e-9        # correlations under this share of the keys' variance are none


def _require_equicorrelated(op, keys: np.ndarray, active: np.ndarray, row: int) -> float:
    """The row's visible Gaussian keys' one correlation rho >= 0, so their scores are a + w_i, the shared part a
    ~ N(0, rho s^2) and the w_i i.i.d.; rejects any other keys."""
    sub = keys[np.ix_(active, active)]
    off = sub[~np.eye(len(sub), dtype=bool)]
    scale = np.diag(sub).mean()
    if not np.allclose(off, off[0], rtol=0.0, atol=CORRELATION_RTOL * scale):
        raise UnsupportedFirstStepError(
            op.kind, op, f"query row {row} sees nonzero keys that are not equicorrelated (pairwise correlations "
                         f"{off.min() / scale:.3g} to {off.max() / scale:.3g}): their common score part against the "
                         "constant mass (zero keys, a sink) is one Gaussian only for equicorrelated keys")
    if off[0] < -CORRELATION_RTOL * scale:
        raise UnsupportedFirstStepError(
            op.kind, op, f"query row {row} sees anticorrelated nonzero keys (correlation {off[0] / scale:.3g}): their "
                         "common score part has a negative variance")
    return float(off[0] / scale)


def classified(op, classes: ScoreClasses | None, score_rms: float, visible: np.ndarray,
               sink: float | None = None) -> tuple:
    """(each query row's score RMS, the constant keys, each Gaussian key's score RMS over its row's, each row's shared
    score RMS) of rows with the predicted ``score_rms`` under ``classes`` (None: every key Gaussian at ``score_rms``). The
    softmax sees each row's key-centred scores: where a row also has a zero key the shared part does not cancel and is
    its own Gaussian, for equicorrelated keys; beside a sink it is refused."""
    if classes is None:
        return score_rms, None, None, None
    if (len(classes.row_scale), len(classes.constant)) != visible.shape:
        raise ValueError(f"score classes of {len(classes.row_scale)} rows and {len(classes.constant)} keys against "
                         f"visible keys {visible.shape}")
    share = np.diag(classes.keys)
    scale = _key_scales(share, classes.constant)
    gaussian = visible & ~classes.constant
    correlated = np.abs(classes.keys - np.diag(share)) > CORRELATION_RTOL * share.mean()
    coupled = np.einsum("ta,ab,tb->t", gaussian.astype(float), correlated, gaussian.astype(float)) > 0
    coupled &= classes.row_scale > 0
    if coupled.any() and np.any(scale != 1.0):
        raise UnsupportedFirstStepError(
            op.kind, op, f"nonzero keys of unequal per-position variances ({share.round(3).tolist()}) and correlated: "
                         "the classes' scores have no common shared part")
    # beside a sink any correlation of Gaussian keys refuses: overlapping rows read it in the query rule too
    if sink is not None and (correlated & np.outer(~classes.constant, ~classes.constant)).any():
        raise UnsupportedFirstStepError(
            op.kind, op, "keys correlated across positions beside a sink: the row law reads them (the shared part "
                         "against the sink's mass is one Gaussian), but the first-step gradients miss execution "
                         "(head 16, Adam, 3 seeds: W_k 2.06 +- 0.01, b_k 1.68 +- 0.05 against predicted), the cause "
                         "unfound (docs/todo.md, R10: the sink misses)")
    rms = score_rms * classes.row_scale
    shared = coupled & (visible & classes.constant).any(axis=1)
    for row in np.flatnonzero(shared):
        _require_equicorrelated(op, classes.keys, gaussian[row], row)
    centred = classes.centred(visible)
    common = np.where(shared, rms * np.sqrt(1.0 - centred), 0.0)
    return rms * np.sqrt(centred), classes.constant, scale, common


def first_step_visibility(op, mask: Visibility, queries: int, keys: int, seq_len: int) -> np.ndarray:
    """The (queries, keys) visible-key matrix of a single-part fixed mask whose every query row sees a key (the score-row
    law, `SCORE_ROWS`)."""
    # reachable only when the other parts carry zero energy (position concat rejects a joint mask over energetic parts)
    if mask.mode == "joint":
        raise UnsupportedFirstStepError(op.kind, op, "scores joined along keys from several parts need each part's score "
                                                     "law (their keys are not exchangeable)")
    if queries != seq_len:
        raise UnsupportedFirstStepError(
            op.kind, op, f"`Attend.predict` and the forward moments take the query count from the loss length "
                         f"({seq_len}), so {queries} queries have no forward moments")
    visible = mask.mask(queries, keys)
    empty = _empty_rows(visible)
    if empty.size:
        raise UnsupportedFirstStepError(op.kind, op, f"query row {empty[0]} sees no key: the score-row law reads one")
    return visible


def visible_rows(mask: Visibility, queries: int, keys: int) -> np.ndarray:
    """``mask``'s (queries, keys) visible keys; a row seeing none is defined only with a sink (all its weight on it)."""
    visible = mask.mask(queries, keys)
    empty = _empty_rows(visible)
    if empty.size and mask.sink is None:
        raise DerivationError(f"query row {empty[0]} sees no key and no sink: its softmax row is undefined")
    return visible


def _empty_rows(visible: np.ndarray) -> np.ndarray:
    return np.flatnonzero(~visible.any(axis=1))


def readable(mask: str, constants):
    """The scores (batch, queries, keys, *lead) a softmax row reads (not -inf), from the scores' structural
    ``constants``, under the causal mask (key <= query) or none."""
    import torch
    if mask not in MASKS:
        raise ValueError(f"unknown softmax mask {mask!r}")
    finite = constants != float("-inf")
    if mask == "none":
        return finite
    queries, keys = constants.shape[1:3]
    causal = torch.ones(queries, keys, dtype=torch.bool).tril()
    return finite & causal.reshape(1, queries, keys, *[1] * (finite.dim() - 3))

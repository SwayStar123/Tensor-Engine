"""softmax: attention weights over the implicit key positions (``keys`` of them), with a ``mask``."""
from __future__ import annotations

import itertools
import math
import string
from dataclasses import dataclass, field
from functools import cached_property
from typing import Literal, get_args

import numpy as np

from .. import provenance, rulelang, rules
from ..assumptions import SPREAD_ATTENTION, Coherence, Stated
from ..claims import KEY_POSITION_NULL
from ..errors import DerivationError, LimitRefusal
from ..exponents import Mono, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const, key_count
from ..overlap import Carry, Role
from ..position_cov import PositionCov
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Attr, Do, If, Need, Require, claim
from ..rulelang import semantics
from .base import (NONNEGATIVE, KEPT, KEYS, MASKED, ZERO, Accumulation, Dependence, KeyRestriction, PairCounts,
                   Primitive, Sums, UnsupportedFirstStepError, backward_sum, count_attrs, finite_keys, gradient_formed,
                   passes, visible_counts, visible_keys, same_axes)
from ..softmax_moments import row_moments
from .keymask import KeyDraw, Visibility

Mask = Literal["causal", "none"]      # which keys a query sees (`Graph.softmax`)
MASKS = get_args(Mask)
_SHIFT_FACTS = {"causal": "causal_softmax_shift_invariant", "none": "softmax_shift_invariant"}  # KEY_POSITION_NULL's
VISIBLE = Need(Attr("keys"), "attrs[keys]")              # the keys each query sees
ATTENDING = Need(Attr("queries"), "attrs[queries]")      # the queries that see each key


SCORE_ROWS = Stated(
    "independent score rows",
    "first-step softmax rows (`RowLaw`, `ScoreRows`): per query row, i.i.d. Gaussian scores over its visible nonzero "
    "keys at their key-centred RMS (`centred_share`) and score 0 at zero keys, rows independent; score and output "
    "gradients independent of what they multiply; the values' shared part uncentred on the query side, position powers "
    "at their mean (findings 2026-10-24, 2026-10-31); its error has no derived bound; a rule's effect below it is "
    "unverified")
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


class Softmax(Primitive):
    kind = "softmax"
    carries_copies = True                   # normalises over key positions, alike for every slice of its dims
    sums = Sums.DECLARED
    layout_preserving = True
    assumes = (SPREAD_ATTENTION,)
    normalises = (VISIBLE, (0,))

    def axis_links(self, op):
        return same_axes(op, [0])

    builders = ("softmax",)

    @staticmethod
    def softmax(graph: Graph, x: Tensor, name: str, mask: Mask = "causal", keys: Mono | None = None,
                queries: Mono | None = None, key_count=None) -> Tensor:
        """Softmax over the implicit key positions (``keys`` of them per query, ``queries`` per key; default: a
        key-restricted input's (`Primitive.visible_keys`), else the graph's ``seq``). ``mask``: "causal" (each query sees
        itself and earlier positions; key k is seen by T - k queries, Theta(T)) or "none" (every query sees every key,
        or every key a restricted input leaves visible). ``key_count``: the finite key-count expression when it is
        not the queries'."""
        if mask not in MASKS:
            raise ValueError(f"unknown softmax mask {mask!r}; one of {MASKS}")
        shown = softmax_pairs(graph, x, mask, keys, queries)
        return graph._op(Softmax.kind, (x,), x.dims, name, keys=shown.keys, queries=shown.queries, mask=mask,
                         **count_attrs(key_count))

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
        return KeyRestriction(PairCounts(op.attrs["keys"], op.attrs["queries"]), ZERO)

    def sum_rule(self, op, d):
        return softmax_sums(semantics.quantity(VISIBLE, op), d, gradient_formed(op, d, 0))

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
        from .dependence import softmax_constants
        return softmax_constants(readable(_mask(op), step.constants[0]), 2)

    def demand(self, op, step, out):
        from .dependence import softmax_rows
        return [softmax_rows(out, readable(_mask(op), step.constants[0]), 2)], None

    def run(self, op, xs, w, ctx):
        return softmax(xs[0], _mask(op))

    def predict(self, op, xs, ctx):
        # the score RMS and the visibility (the key restriction its input's producer noted, else its mask), for the attend
        # that reads these probabilities
        visibility = row_visibility(op, ctx)
        ctx.notes[op.output] = (visible_scores(xs[0], ctx.notes.get(op.inputs[0]), visibility), visibility)
        return PositionCov.exchangeable(xs[0].positions, math.nan, math.nan)   # probabilities: not a unit-scale tensor

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT        # a first-step claim: not a rule claim of `claims`
        from dataclasses import replace

        from ..step_constants import StepRule, mixed_gaussian
        scores, mask = sc.ctx.notes[op.output]
        score_rms = scores.rms
        visible = first_step_visibility(op, mask, sc.extent(xs[0]), finite_keys(op, sc.ctx), sc.seq_len)
        classes = xs[0].score_classes
        row_rms, constant = classified(op, classes, score_rms, visible)
        rows = build_score_rows(visible, row_rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, constant)
        rows = None if rows is None else replace(rows, classes=classes)

        def backward(gp):
            # the weight gradient's mean square per entry -> the score gradient's row-summed mean square (claim
            # SOFTMAX_BACKWARD_SECOND_MOMENT, averaged over i.i.d. Gaussian scores, at the values' covariance); every row
            # of it sums to zero along the keys (dS = p (dP - <p, dP>): shifting all of a query's scores leaves the softmax
            # unchanged)
            if rows is None:
                return (replace(mixed_gaussian(sc, op.inputs[0], gp, 0.0), score_rows=None),)
            valued = replace(rows, values=gp.key_uses)
            return (replace(mixed_gaussian(sc, op.inputs[0], gp, gp.rms ** 2 * valued.energy), score_rows=valued),)
        return StepRule(backward, classes=classes)          # the attend reads its weights at these classes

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
    return op.attrs.get("mask", "causal")


def softmax_sums(keys: Mono, d, backward: bool) -> tuple[Accumulation, ...]:
    """A softmax's normaliser, a sum of positive exponentials over its ``keys`` entries (aligned), and, when its
    backward runs, sum_k p_k g_k over them (`backward_sum`)."""
    sums = (Accumulation("denominator", keys, rules.aligned_gain(keys, Coherence.ALIGNED)),)
    return sums + ((backward_sum("weighted gradient", keys, d),) if backward else ())


def plain_rows(scores: Tensor) -> bool:
    """Whether a softmax-like op over ``scores`` has its own mask's rows (causal or none: each row a softmax over a
    prefix of the keys), not rows restricted upstream (masked logits: a key mask or a join of them,
    `Primitive.visible_keys`)."""
    restriction = visible_keys(scores)
    return restriction is None or restriction.hidden != MASKED


def visible_scores(scores: PositionCov, table, visibility: Visibility) -> PositionCov:
    """The scores' covariance as the row law reads it: a per-pair variance ``table`` noted on them (`ScoreBias.predict`)
    averaged over each row's visible keys (a top-k draw's uniform over its allowed ones) rather than over every key."""
    if not isinstance(table, np.ndarray):
        return scores
    seen = visibility.draw(*table.shape).allowed
    visible = (table * seen).sum(axis=1) / np.maximum(seen.sum(axis=1), 1)
    return scores.with_power(scores.power - table.mean(axis=1) + visible)


def row_rms(scores: PositionCov):
    """Each query row's score RMS from the scores' position covariance: one number when the rows are exchangeable."""
    if scores.exchangeable_positions:
        return math.sqrt(scores.power[0])
    return tuple(np.sqrt(scores.power))


def softmax_of(t: Tensor):
    """The softmax op producing ``t`` (rows summing to 1, unlike a sink softmax's, a sigmoid's or dropout's), or None.
    Structural: the sink is a predicted note (`Visibility.sink`), not a graph fact."""
    return t.producer if t.producer is not None and t.producer.kind == Softmax.kind else None


def pairs_of(graph: Graph, t: Tensor, keys: Mono | None, queries: Mono | None, hidden: str) -> PairCounts:
    """``keys`` / ``queries`` where given, else the pairs ``t`` is restricted to with the others held at ``hidden``
    (`visible_counts`), else the graph's ``seq``. An underived restriction refuses even given counts, as do zero
    weights read from masked logits (-inf, not 0, at the hidden pairs)."""
    restriction = visible_keys(t)
    if hidden == ZERO and restriction is not None and restriction.hidden == MASKED:
        raise DerivationError(f"{t.name}: masked logits read as attention weights hold -inf, not 0, at their hidden pairs, "
                         "so the pairs an attend sums over are not derivable")
    shown = visible_counts(t, hidden) or PairCounts(graph.seq, graph.seq)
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
    """The pairs a softmax over ``x`` normalises over (`pairs_of` its masked logits; a causal mask keeps them in
    exponent). A restricted input already sets which keys each query sees, so its softmax takes no mask of its own."""
    if not plain_rows(x) and mask != "none":
        raise ValueError(f"softmax of {x.name}: its keys are restricted upstream; use mask='none'")
    return pairs_of(graph, x, keys, queries, MASKED)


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


def _set_partitions(items: tuple):
    """Every set partition of ``items``, as tuples of blocks."""
    if not items:
        yield ()
        return
    for rest in _set_partitions(items[1:]):
        for i, block in enumerate(rest):
            yield rest[:i] + ((items[0],) + block,) + rest[i + 1:]
        yield ((items[0],),) + rest


def _mobius(groups) -> int:
    """mu(pi, sigma) on the partition lattice: prod over ``groups`` (the pi blocks each sigma block holds) of
    (-1)^(k - 1) (k - 1)!, k the group's size."""
    return math.prod((-1) ** (len(g) - 1) * math.factorial(len(g) - 1) for g in groups)


def _drawn(groups: tuple, needed: tuple) -> dict:
    """{(Gaussian keys, constant keys) seen: probability, jointly with ``needed`` specific keys being seen}: per group
    (allowed Gaussian, allowed constant, seen) a uniformly random subset, needed (Gaussian, constant) of its keys
    (hypergeometric), groups independent."""
    out = {(0, 0): 1.0}
    for (gauss, flat, seen), (dg, dc) in zip(groups, needed):
        if seen >= gauss + flat:
            law = {(gauss, flat): float(dg <= gauss and dc <= flat)}
        else:
            total = math.comb(gauss + flat, seen)
            law = {(x, seen - x): math.comb(gauss - dg, x - dg) * math.comb(flat - dc, seen - x - dc) / total
                   for x in range(dg, min(gauss, seen - dc) + 1) if seen - x <= flat}
        out = {(g + x, c + y): p * q for (g, c), p in out.items() for (x, y), q in law.items() if p * q}
    return out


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


class _Polynomial:
    """A polynomial in one row's weights, {((key, power), ...): coefficient}: a claim's formula evaluated on symbolic
    weights (numpy object arrays) expands into monomials whose expectations the row law gives (`RowLaw.mean_of`)."""

    def __init__(self, terms: dict):
        self.terms = terms

    @staticmethod
    def _lift(x) -> "_Polynomial":
        return x if isinstance(x, _Polynomial) else _Polynomial({(): float(x)} if x else {})

    def __add__(self, other):
        out = dict(self.terms)
        for mono, c in self._lift(other).terms.items():
            out[mono] = out.get(mono, 0.0) + c
        return _Polynomial(out)

    __radd__ = __add__

    def __neg__(self):
        return _Polynomial({mono: -c for mono, c in self.terms.items()})

    def __sub__(self, other):
        return self + -self._lift(other)

    def __rsub__(self, other):
        return self._lift(other) - self

    def __mul__(self, other):
        out: dict = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in self._lift(other).terms.items():
                powers = dict(m1)
                for key, n in m2:
                    powers[key] = powers.get(key, 0) + n
                mono = tuple(sorted(powers.items()))
                out[mono] = out.get(mono, 0.0) + c1 * c2
        return _Polynomial(out)

    __rmul__ = __mul__

    def __pow__(self, n: int):
        return math.prod([self] * n, start=_Polynomial({(): 1.0}))


@dataclass(frozen=True, eq=False)
class RowLaw:
    """Independent softmax rows over each query row's visible keys (`keymask.KeyDraw`: fixed, or a uniformly random
    subset per group). A key's kind is its draw group and its score class: Gaussian (scores i.i.d. N(0, score_rms_t^2))
    or constant (score exactly 0, so one common weight); a sink logit's weight is dropped. Every expectation is exact
    under this law: the moments are certified quadratures (`softmax_moments.row_moments`, each within 1e-10 relative or
    1e-30), the draws enter by hypergeometric weights over how many keys of each kind a row sees. Built by `row_law`."""
    draw: KeyDraw
    score_rms: tuple                # per row
    constant: np.ndarray            # (keys,) bool
    degree: int                     # the most weights of one row an expectation reads
    sink: float | None = None
    _kappa: dict = field(default_factory=dict, init=False, repr=False)

    @property
    def visible(self) -> np.ndarray:
        """(rows, keys) bool: the keys a row may see."""
        return self.draw.allowed

    @cached_property
    def kinds(self) -> tuple:
        """(group, constant) of every kind of key some row may see."""
        return tuple((g, c) for g in range(self.draw.count.shape[1]) for c in (False, True)
                     if ((self.draw.group == g) & (self.constant == c)).any())

    @cached_property
    def _masks(self) -> dict:
        return {kind: ((self.draw.group == kind[0]) & (self.constant == kind[1])).astype(float) for kind in self.kinds}

    @cached_property
    def _rows(self) -> tuple:
        """Per row: ((allowed Gaussian, allowed constant, seen) per group, score RMS)."""
        group, seen = self.draw.group, self.draw.count
        return tuple((tuple((int(((group[t] == g) & ~self.constant).sum()), int(((group[t] == g) & self.constant).sum()),
                             int(seen[t, g])) for g in range(seen.shape[1])), self.score_rms[t])
                     for t in range(len(group)))

    def _mean(self, row, sizes: tuple) -> float:
        """E prod over distinct keys of their weights to ``sizes`` (per kind, its blocks' sizes) in a ``row``."""
        groups, rms = row
        needed = [[0, 0] for _ in groups]
        for (g, c), block in zip(self.kinds, sizes):
            needed[g][c] += len(block)
        gaussian = tuple(sorted((n for (_, c), block in zip(self.kinds, sizes) if not c for n in block), reverse=True))
        e = sum(n for (_, c), block in zip(self.kinds, sizes) if c for n in block)
        return sum(p * row_moments(g, c, rms, self.degree, self.sink)[gaussian, e].value
                   for (g, c), p in _drawn(groups, tuple(map(tuple, needed))).items())

    def _coefficient(self, row, sizes: tuple) -> float:
        """kappa(sigma) = Sum_{pi <= sigma} mu(pi, sigma) m(pi) for sigma with blocks of ``sizes`` per kind: the weight
        `expect` gives the sum with sigma's equalities and no distinctness."""
        if (row, sizes) not in self._kappa:
            self._kappa[row, sizes] = self._mobius_sum(row, sizes)
        return self._kappa[row, sizes]

    def _mobius_sum(self, row, sizes: tuple) -> float:
        blocks = [s for block in sizes for s in block]
        total = 0.0
        for split in itertools.product(*(tuple(_set_partitions(tuple(range(s)))) for s in blocks)):
            parts, i = [], 0
            for block in sizes:
                parts.append(tuple(sorted((len(b) for r in split[i:i + len(block)] for b in r), reverse=True)))
                i += len(block)
            total += _mobius(split) * self._mean(row, tuple(parts))
        return total

    def mean_of(self, formula) -> np.ndarray:
        """Per row, E formula(p) for ``formula`` a polynomial in a row's weights symmetric in its keys (evaluated on
        symbolic weights), exactly: each monomial prod_k p_k^n_k is the row's moment at its keys' kinds and powers; rows
        alike (`_rows`) share it."""
        out = np.zeros(len(self.visible))
        kind = {k: i for i, k in enumerate(self.kinds)}
        done: dict = {}
        for t, row in enumerate(self._rows):
            if row in done:
                out[t] = done[row]
                continue
            keys = np.flatnonzero(self.visible[t])
            weights = np.array([_Polynomial({((int(k), 1),): 1.0}) for k in keys], dtype=object)
            for mono, c in _Polynomial._lift(formula(weights)).terms.items():
                sizes = [[] for _ in self.kinds]
                for k, n in mono:
                    sizes[kind[int(self.draw.group[t, k]), bool(self.constant[k])]].append(n)
                out[t] += c * self._mean(row, tuple(tuple(sorted(b, reverse=True)) for b in sizes))
            done[row] = out[t]
        return out

    def _patterns(self, row: str, keys: str):
        """Per kind assignment of ``keys`` and partition sigma of each kind's letters: the einsum factors (coefficient,
        kind masks) and the letters sigma merges."""
        for kinds in itertools.product(range(len(self.kinds)), repeat=len(keys)):
            members = [tuple(i for i, k in enumerate(kinds) if k == kind) for kind in range(len(self.kinds))]
            for split in itertools.product(*(tuple(_set_partitions(m)) for m in members)):
                sizes = tuple(tuple(sorted(map(len, blocks), reverse=True)) for blocks in split)
                coefficient = np.array([self._coefficient(r, sizes) for r in self._rows])
                if not coefficient.any():
                    continue
                factors = [(coefficient, row)]
                factors += [(self._masks[self.kinds[kind]], row + keys[b[0]]) for kind, blocks in enumerate(split)
                            for b in blocks]
                yield factors, [(keys[b[0]], keys[i]) for blocks in split for b in blocks for i in b[1:]]

    def expect(self, groups, operands, out: str) -> np.ndarray:
        """Sum over the letters not in ``out`` of prod ``operands`` (array, einsum letters) times E[prod p]: each group
        (row letter, key letters) is one row's weights at those keys, rows of different groups independent."""
        if any(len(keys) > self.degree for _, keys in groups):
            raise ValueError(f"expectation of {groups} reads more than {self.degree} weights of a row")
        extent = {letter: a.shape[i] for a, s in operands for i, letter in enumerate(s)}
        extent |= {row: len(self.visible) for row, _ in groups}
        extent |= {key: self.visible.shape[1] for _, keys in groups for key in keys}
        total = np.zeros([extent[letter] for letter in out])        # no pattern at all when no row sees a key
        for patterns in itertools.product(*(self._patterns(row, keys) for row, keys in groups)):
            find = _union([pair for _, merges in patterns for pair in merges])
            ops = [(a, "".join(map(find, s))) for a, s in [*operands, *(f for factors, _ in patterns for f in factors)]]
            size = {letter: a.shape[i] for a, s in ops for i, letter in enumerate(s)}
            fresh = iter(sorted(set(string.ascii_letters) - set(size) - set(out)))
            target = ""
            for letter in map(find, out):           # a letter sigma merged into another output: its diagonal
                if letter in target:
                    new = next(fresh)
                    ops.append((np.eye(size[letter]), letter + new))
                    letter = new
                target += letter
            total = total + np.einsum(f"{','.join(s for _, s in ops)}->{target}", *(a for a, _ in ops), optimize=True)
        return total

    def across(self, left: str, right: str, operands, out: str) -> np.ndarray:
        """`expect` over pairs of distinct rows t != u (letters t, u): ``left``'s weights in row t, ``right``'s in row u."""
        return self.expect((("t", left), ("u", right)), [*operands, (1.0 - np.eye(len(self.visible)), "tu")], out)

    def within(self, left: str, right: str, operands, out: str) -> np.ndarray:
        """`across`'s t = u terms: one row's weights at ``left`` and ``right`` (u read as t)."""
        same = str.maketrans("u", "t")
        return self.expect((("t", left + right),), [(a, s.translate(same)) for a, s in operands], out.translate(same))

    def pairs(self, left: str, right: str, operands, out: str) -> np.ndarray:
        """`across` and `within`: every row pair."""
        return self.across(left, right, operands, out) + self.within(left, right, operands, out)


def row_law(visible, score_rms, degree: int, constant: np.ndarray | None = None, sink: float | None = None) -> RowLaw:
    """The `RowLaw` of the (rows, keys) ``visible`` keys (a bool array: seen exactly, or a `keymask.KeyDraw`) for
    expectations of up to ``degree`` weights of one row; ``score_rms`` a scalar or one per row, ``constant`` a bool per
    key (True: score exactly 0) or None."""
    draw = visible if isinstance(visible, KeyDraw) else KeyDraw.fixed(visible)
    if draw.group.ndim != 2:
        raise ValueError(f"visible keys must be (rows, keys), not {draw.group.shape}")
    rms = np.broadcast_to(np.asarray(score_rms, dtype=float), draw.group.shape[:1])
    if not (np.isfinite(rms).all() and (rms >= 0).all()):
        raise ValueError(f"score RMS {rms} must be finite and non-negative")
    constant = np.zeros(draw.group.shape[1], dtype=bool) if constant is None else np.asarray(constant, dtype=bool)
    if constant.shape != draw.group.shape[1:]:
        raise ValueError(f"constant keys {constant.shape} against {draw.group.shape[1]} keys")
    return RowLaw(draw, tuple(map(float, rms)), constant, degree, sink)


# (A V A')_ij = Sum_ab A_ia V_ab A'_bj, A_ia = p_i delta_ia - p_i p_a: per term its sign, A's and A''s weights, V's letters
_SANDWICH = ((1, "i", "j", "ij"), (-1, "i", "bj", "ib"), (-1, "ia", "j", "aj"), (1, "ia", "bj", "ab"))


@dataclass(frozen=True, eq=False)
class ScoreRows:
    """Second moments of a score gradient dS_t = A_t dP_t (A_t = diag P_t - P_t P_t^T over row t's visible keys) for
    dP_ts = dO_t . v_s: E[dS_t dS_u^T] = Lambda_tu D_tu, D_tt = E[A_t V A_t] and D_tu = E[A_t] V E[A_u] (V the values'
    position covariance), exact under the row law (`RowLaw`, `SCORE_ROWS`; findings 2026-10-24)."""
    stated = SCORE_ROWS                 # the law it rests on (`StepContext.state`)
    law: RowLaw
    # E Sum_k dS_k^2 per unit dP variance at Lambda = V = I, row mean: the claim's formula's expectation under the row law,
    # which `energy` rescales by the law's sandwich at V over at I (exactly the same moment at V = I)
    unit_energy: float
    values: np.ndarray | None = None    # V (None: independent values, the identity)
    classes: ScoreClasses | None = None     # the operands' classes the rows were built on (None: none noted)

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
        """`unit_energy` at the values' covariance V: times the row law's E Sum_k dS_k^2 at V over that at I."""
        if self.values is None:
            return self.unit_energy
        eye = np.eye(len(self.values))
        return self.unit_energy * self._within(self.values, [(eye, "ji")], "t").sum() / self._within(
            eye, [(eye, "ji")], "t").sum()

    def _across(self, v, operands, out):
        """Sum over rows t != u of E[A_t] V E[A_u] against ``operands``."""
        return sum(sign * self.law.across(a, b, [(v, s), *operands], out) for sign, a, b, s in _SANDWICH)

    def _within(self, v, operands, out):
        """Sum over rows t of E[A_t V A_t] against ``operands``."""
        return sum(sign * self.law.within(a, b, [(v, s), *operands], out) for sign, a, b, s in _SANDWICH)

    def _traces(self, v, k):
        """tr(D_tu K) for every row pair, D read at values' covariance ``v``."""
        return self._across(v, [(k, "ji")], "tu") + self._within(v, [(k, "ji")], "tu")

    def query(self, weights: np.ndarray) -> np.ndarray:
        """Cov(Sum_s dS_ts k_s, Sum_s dS_us k_s) = weights_tu tr(D_tu K) for query-row correlation ``weights``: keys and
        values independent across positions at their variances, a key's times each row's `centred_share` (dS_t sums to
        zero over a row's keys). Realised key / value correlations are not read (findings 2026-10-24, 2026-10-31)."""
        n = self.visible.shape[1]
        v = np.eye(n) if self.values is None else np.diag(np.diag(self.values))
        if self.classes is None:            # independent unit keys: nothing common to centre away
            return weights * self._traces(v, np.eye(n))
        share = np.sqrt(self.classes.centred(self.visible))
        return weights * np.outer(share, share) * self._traces(v, np.diag(np.diag(self.classes.keys)))

    def source(self, weights: np.ndarray) -> np.ndarray:
        """Sum_tu weights_tu D_tu: the key-axis covariance of Sum_t dS_ts q_t for weights Lambda o Q (Q: the queries'
        position covariance); a key no row sees gets exactly zero."""
        v = np.eye(self.visible.shape[1]) if self.values is None else self.values
        return self._across(v, [(weights, "tu")], "ij") + self._within(v, [(weights, "tu")], "ij")


def build_score_rows(visible: np.ndarray, score_rms, row_energy, constant: np.ndarray | None = None) -> ScoreRows | None:
    """The `ScoreRows` of `row_law`'s rows (``row_energy``: the claim's row energy of fixed weights, a polynomial); None if
    no row has two visible keys."""
    law = row_law(visible, score_rms, DEGREE, constant)
    if not (law.visible.sum(axis=1) > 1).any():
        return None
    return ScoreRows(law, float(law.mean_of(row_energy).mean()))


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
        """`centred_share` of the keys over each row's ``visible`` keys, once per visibility (`classified` reads it for
        the rows' score RMS, `ScoreRows.query` for the keys)."""
        visible = np.asarray(visible, dtype=bool)
        key = (visible.shape, visible.tobytes())
        if key not in self._centred:
            self._centred[key] = centred_share(visible, self.keys)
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


def classified(op, classes: ScoreClasses | None, score_rms: float, visible: np.ndarray) -> tuple:
    """(each query row's score RMS, the constant keys) of rows with the predicted ``score_rms`` under ``classes`` (None:
    every key Gaussian at ``score_rms``)."""
    if classes is None:
        return score_rms, None
    if (len(classes.row_scale), len(classes.constant)) != visible.shape:
        raise ValueError(f"score classes of {len(classes.row_scale)} rows and {len(classes.constant)} keys against "
                         f"visible keys {visible.shape}")
    share = np.diag(classes.keys)
    nonzero = share[~classes.constant]
    if nonzero.size and not np.allclose(nonzero, nonzero.mean(), rtol=1e-9, atol=0.0):
        raise UnsupportedFirstStepError(
            op.kind, op, f"heterogeneous nonzero per-position variances of the keys ({share.round(3).tolist()} of "
                         "their mean): per-key score scales are not exchangeable")
    # against a zero key's score 0, the Gaussian keys' common score part does not cancel: their mean score is a random
    # offset the two-class law has no class for
    gaussian = (visible & ~classes.constant).astype(float)
    coupled = np.einsum("ta,ab,tb->t", gaussian, np.abs(classes.keys - np.diag(share)) > 1e-12, gaussian) > 0
    mixed = np.flatnonzero(coupled & (visible & classes.constant).any(axis=1) & (classes.row_scale > 0))
    if mixed.size:
        raise UnsupportedFirstStepError(
            op.kind, op, f"query row {mixed[0]} sees zero keys and correlated nonzero keys: their common score part "
                         "does not cancel against the zero keys' score 0, so the two-class row law does not hold")
    # the softmax sees each row's key-centred scores: their variance is the centred share of the keys' energy
    return score_rms * classes.row_scale * np.sqrt(classes.centred(visible)), classes.constant


def first_step_visibility(op, mask: Visibility, queries: int, keys: int, seq_len: int) -> np.ndarray:
    """The (queries, keys) visible-key matrix of a single-part fixed mask whose every query row sees a key (the score-row
    law, `SCORE_ROWS`); a sink is rejected by `sink_softmax` before."""
    # reachable only when the other parts carry zero energy (position concat rejects a joint mask over energetic parts)
    if mask.mode == "joint":
        raise UnsupportedFirstStepError(op.kind, op, "scores joined along keys from several parts need each part's score "
                                                     "law (their keys are not exchangeable)")
    if mask.mode == "topk":
        raise UnsupportedFirstStepError(op.kind, op, "a top-k selection's keys need the selector-covariance law")
    if queries != seq_len:
        raise UnsupportedFirstStepError(
            op.kind, op, f"`Attend.predict` and the forward moments take the query count from the loss length "
                         f"({seq_len}), so {queries} queries have no forward moments")
    visible = mask.mask(queries, keys)
    empty = _empty_rows(visible)
    if empty.size:
        raise UnsupportedFirstStepError(op.kind, op, f"query row {empty[0]} sees no key: the score-row law reads one")
    return visible


def visible_rows(mask: Visibility, queries: int, keys: int) -> KeyDraw:
    """``mask``'s (queries, keys) `keymask.KeyDraw`; a row seeing no key is defined only with a sink (all its weight on
    it)."""
    draw = mask.draw(queries, keys)
    empty = np.flatnonzero(draw.seen == 0)
    if empty.size and mask.sink is None:
        raise DerivationError(f"query row {empty[0]} sees no key and no sink: its softmax row is undefined")
    return draw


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

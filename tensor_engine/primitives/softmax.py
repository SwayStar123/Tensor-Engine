"""softmax: attention weights over the implicit key positions (``keys`` of them), with a ``mask``."""
from __future__ import annotations

import itertools
import math
import string
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from typing import Literal, get_args

import numpy as np

from .. import provenance, rulelang, rules
from ..assumptions import SPREAD_ATTENTION, TRACED_CALLS, Coherence, Stated, structural_depth, traced_power_law
from ..checks import Fired
from ..claims import KEY_POSITION_NULL, SOFTMAX_DERIVATIVE, SOFTMAX_ROW_COUNT
from ..errors import DerivationError, LimitRefusal
from ..exponents import ONE, Mono, is_mono, mono_max, mono_min
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const, key_count
from ..overlap import Carry, Role
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Attr, Do, If, Need, Require, Under, claim
from ..rulelang import semantics
from ..index_maps import IndexMap, Map
from .base import (first_order, NONNEGATIVE, KEPT, KEYS, MASKED, ZERO, Accumulation,
                   Dependence, KeyRestriction, PairCounts,
                   Primitive, Sums, UnsupportedFirstStepError, backward_sum, count_attrs, emptied_rows, finite_keys,
                   forward_accumulation,
                   gradient_formed, passes, visible_counts, visible_keys, same_axes, unmasked)
from .base import ForwardSum, pair_scale
from .keymask import Visibility

Mask = Literal["causal", "none"]      # which keys a query sees (`Graph.softmax`)
MASKS = get_args(Mask)
_SHIFT_FACTS = {"causal": "causal_softmax_shift_invariant", "none": "softmax_shift_invariant"}  # KEY_POSITION_NULL's
VISIBLE = Need(Attr("keys"), "attrs[keys]")              # the keys each query sees
ATTENDING = Need(Attr("queries"), "attrs[queries]")      # the queries that see each key


SCORE_ROWS = Stated(
    "independent score rows",
    "Independent rows of i.i.d. Gaussian scores at their key-centred RMS, with score zero at zero keys. Cotangents "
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


ROW_LAW = Stated(
    "row cotangent law",
    "a causal mask's rows (key counts K_q) read at their aggregates (`row_pairs`): the largest row's visible "
    "cotangent mean square is within a constant of the visible pairs'. The score gradient's reading at m = "
    "min(queries, keys) is then an upper bound (claims.SOFTMAX_ROW_COUNT `causal_rows`, its log dropped) and a sink "
    "gradient's parts read per unit row noise (`causal_sink_noise`, `causal_sink_mean`); a cotangent concentrated on "
    "the first rows breaks it (tests/test_claims_attention.py, tests/test_causal_rows.py)",
    consequence=("softmax_row_count", "softmax_derivative"))


def causal_rows(attrs) -> bool:
    """Whether an op of ``attrs`` has a causal mask of its own giving its rows different key counts that grow
    (`ROW_LAW`)."""
    return attrs["mask"] == "causal" and provenance.count_grows(attrs["keys"])


DECLARED_EXTENTS = Stated(
    "declared causal extents",
    "a causal mask's key or query extent the graph's index maps do not carry (`base.pair_scale`) is the declared one: "
    "a trace's power law of the sizes its scores executed at (`frontend`), used along an axis only where every causal "
    "call's executed arguments certify it (`frontend._certified_extents`: extents and mask values read from the "
    "calls run at builds that differ along it) or a declared stack holds it (`stacked_extents`), and stated with the "
    "sizes executed (`scope_stated`); a ray along any other axis refuses (`check_rows`). A graph builder's "
    "declaration is its own law, unchecked",
    consequence=("softmax_row_count",))


FINITE_FILL = Stated(
    "scores below a finite mask fill",
    "a mask hiding keys with a finite fill (the dtype's lowest value, `frontend._hidden`) hides them only while every "
    "attention score stays below the fill's magnitude: a wider accumulation (fp16 SDPA's fp32 math backend) leaves "
    "a hidden key the finite logit score + fill, which beats a visible one once the score exceeds it. -inf and "
    "boolean masks rest on no such bound",
    consequence=("softmax_row_count",))


def stacked_extents(axes: tuple[str, ...]) -> Stated:
    """What a causal count's extents rest on where it moves declared stack ``axes``."""
    return Stated("declared stack extents",
                  f"moving declared {', '.join(axes)}, a causal count's extents are the base build's: every copy "
                  "of a declared stack's block executes at the traced block's shapes, a user-declared structural fact "
                  "(`assumptions.structural_depth`); a found stack's deeper build certifies this instead",
                  consequence=("softmax_row_count",))


def doubled_batch(axis: str, sizes: tuple) -> Stated:
    """What a causal count's extents rest on along ``axis``, from the base model executed at ``sizes`` of it."""
    return Stated(f"doubled {axis} extents",
                  f"along {axis}, a causal count's extents are those every causal call executed at {axis} "
                  f"{', '.join(map(str, sizes))} (the base example and it doubled, one check, not a power law): a "
                  f"dependence of the extents on {axis} elsewhere is not seen", consequence=("softmax_row_count",))


def scope_stated(scopes: tuple) -> tuple[Stated, ...]:
    """What a causal count's certified extents rest on beyond the probes, from the `Graph.extent_scopes` entries its
    derivation moves: ("traced", axis, sizes) the trace's `traced_power_law` over the sizes executed, ("doubled",
    "batch", sizes) `doubled_batch`, ("found", axis, depth) `structural_depth` at the deeper build executed,
    ("declared", axis) `stacked_extents`, ("calls", axis) `TRACED_CALLS`."""
    rendered = {"traced": traced_power_law, "found": structural_depth, "doubled": doubled_batch}
    stated = dict.fromkeys(TRACED_CALLS if kind == "calls" else rendered[kind](axis, *at)
                           for kind, axis, *at in scopes if kind != "declared")
    declared = sorted(axis for kind, axis, *_ in scopes if kind == "declared")
    return (*stated, *((stacked_extents(tuple(declared)),) if declared else ()))


def declared_stated(attrs) -> tuple[Stated, ...]:
    """`DECLARED_EXTENTS` where `executed_pairs` read an op of ``attrs``'s extents as declared, `FINITE_FILL` where a
    finite fill hides its keys, and `scope_stated` over the scopes its derivation moves (`check_rows`)."""
    return ((DECLARED_EXTENTS,) if attrs.get("declared_extents") else ()) + (
        (FINITE_FILL,) if attrs.get("finite_fill") else ()) + scope_stated(attrs.get("extent_scopes", ()))


def row_stated(attrs) -> tuple[Stated, ...]:
    """`ROW_LAW` over `causal_rows`, and `declared_stated`."""
    return ((ROW_LAW,) if causal_rows(attrs) else ()) + declared_stated(attrs)


def row_premises(attrs) -> tuple[Stated, ...]:
    """What a softmax-like op's derivative reading rests on (logged where its rows' count grows, `rulelang.Under`):
    spread attention and `row_stated`."""
    return (SPREAD_ATTENTION,) + row_stated(attrs)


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
        # over the keys of each query; a causal first query sees one key, its row the constant one-hot
        causal = _mask(op) == "causal"
        return IndexMap((Map(keys="prefix" if causal else "all", lag=int(causal)),), None)

    def axis_links(self, op):
        return same_axes(op, [0])

    builders = ("softmax",)

    @staticmethod
    def softmax(graph: Graph, x: Tensor, name: str, mask: Mask = "causal", keys: Mono | None = None,
                queries: Mono | None = None, key_count=None, finite_fill: bool = False) -> Tensor:
        """Softmax over the implicit key positions (``keys`` of them per query, ``queries`` per key; default: a
        key-restricted input's (`Primitive.visible_keys`), else the graph's ``seq``). ``mask``: "causal" (each query sees
        itself and earlier positions; key k is seen by T - k queries, Theta(T)) or "none" (every query sees every key,
        or every key a restricted input leaves visible). ``key_count``: the finite key-count expression when it is
        not the queries'. ``finite_fill``: its keys are hidden by a finite fill (`FINITE_FILL`)."""
        if mask not in MASKS:
            raise ValueError(f"unknown softmax mask {mask!r}; one of {MASKS}")
        return graph._op(Softmax.kind, (x,), x.dims, name, mask=mask, **softmax_pairs(graph, x, mask, keys, queries),
                         **count_attrs(key_count), **({"finite_fill": True} if finite_fill else {}))

    # ----- theory --------------------------------------------------------------------------------------------------
    def own_stated(self, op, assumptions=None):
        return super().own_stated(op, assumptions) + row_stated(op.attrs)

    def unattained_inputs(self, op, claim, graph):
        """`ROW_LAW`'s reading of `causal_rows` is an upper bound."""
        return frozenset({0}) if claim.name == SOFTMAX_DERIVATIVE.name and causal_rows(op.attrs) else frozenset()

    def narrows(self, op, own):
        return causal_narrows(op, own)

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
                 Do(Require(DX, BOUNDED_CHANGE), Under(row_premises, claim("SOFTMAX_DERIVATIVE", v=DX, keys=VISIBLE),
                                                       VISIBLE))),
        # within e^{+-4M} of v/K for a score range <= 2M (spread attention, assumed); sharp attention (range ~ ln K)
        # gives O(v)
        backward=(Under(row_premises, claim("SOFTMAX_DERIVATIVE", v=G, keys=VISIBLE), VISIBLE),))
    claims = rule_set.claims() + ("KEY_POSITION_NULL", "SOFTMAX_ROW_COUNT")   # its invariance, its rows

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
    row_rms, constant = classified(op, classes, score_rms, visible)
    rows = build_score_rows(visible, row_rms, row_energy, constant, mask.sink)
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


def softmax_forward(keys: Mono) -> tuple[ForwardSum, ...]:
    """A softmax's normaliser over its ``keys`` entries: convex weights, so bounded (`ForwardSum.bounded`)."""
    return (ForwardSum("denominator", keys, True),)


def softmax_sums(op, d, backward: bool) -> tuple[Accumulation, ...]:
    """A softmax's normaliser, a sum of positive exponentials over its declared entries (aligned), and, when its
    backward runs, sum_k p_k g_k over them (`backward_sum`)."""
    keys = forward_accumulation(op, "denominator", ONE).length
    sums = (forward_accumulation(op, "denominator", rules.aligned_gain(keys, Coherence.ALIGNED)),)
    return sums + ((backward_sum("weighted gradient", keys, d),) if backward else ())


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


def _causal_min(keys: Mono, queries: Mono) -> Mono:
    """m = min(queries, keys): the executed rows' count scale (claims.SOFTMAX_ROW_COUNT `causal_rows`)."""
    count = mono_min([keys, queries])
    if not is_mono(count):
        raise DerivationError(f"a causal softmax's rows see min({keys}, {queries}) keys, which differs by ray "
                              "(a min of power laws no rule reads): scale queries and keys on one shared axis")
    return count


def _proved_min(fact: str, keys: Mono, queries: Mono) -> Mono:
    """`_causal_min` for a sink aggregate whose ``fact`` claims.SOFTMAX_ROW_COUNT proves."""
    if fact not in SOFTMAX_ROW_COUNT.facts:
        raise DerivationError(f"the causal sink rows' `{fact}` aggregate is unproved (claims.SOFTMAX_ROW_COUNT)")
    return _causal_min(keys, queries)


def causal_narrows(op, own: PairCounts) -> Fired:
    """Whether a causal mask leaves the rows of a contraction of ``own`` counts other than whole (`Primitive.narrows`):
    whole only where its keys do not outgrow its queries, the visible pairs then covering between half and all of the
    contraction's (claims.SOFTMAX_ROW_COUNT `causal_coverage`), so their mean squares and the whole tensors' agree."""
    return op.attrs["mask"] == "causal" and not (
        own.keys.le(own.queries) and "causal_coverage" in SOFTMAX_ROW_COUNT.facts)


def row_count(mask: str, keys: Mono, queries: Mono) -> Mono:
    """The keys a softmax's rules read for its rows (``keys`` the key extent, ``queries`` the query rows), K with K^2 =
    sum_q K_q / sum_q 1/K_q over its rows' visible counts K_q: 1/K^2 is the weights' mean square per visible pair at
    constant scores and bounds the score gradient's under `ROW_LAW`. Unmasked rows see ``keys``. The executed causal
    rows (top-left, as `causal_softmax`'s tril) see K_q = min(q + 1, keys): claims.SOFTMAX_ROW_COUNT's `causal_rows`
    puts K^2 within [m^2 / (2 (2 + log queries)), m^2] for m = min(queries, keys), so K = m up to a log."""
    if mask == "none":
        return keys
    if "causal_rows" not in SOFTMAX_ROW_COUNT.facts:      # the executed map's fact; its Lean proof is checked there
        raise DerivationError("the executed causal rows' aggregate is unproved (claims.SOFTMAX_ROW_COUNT)")
    return _causal_min(keys, queries)


def sink_count(mask: str, keys: Mono, queries: Mono) -> Mono:
    """The count C whose C^-2 a sink row's change from its sink logit (-p_k p_sink db) reads per visible pair: C^4 =
    sum_q K_q / sum_q 1/K_q^3. Unmasked: ``keys``. The executed causal rows: claims.SOFTMAX_ROW_COUNT's
    `causal_sink_rows` puts C^4 within a constant of min(queries m, m^4), m = min(queries, keys)."""
    if mask == "none":
        return keys
    m = _proved_min("causal_sink_rows", keys, queries)
    return _causal_min(queries + m, m * 4) / 4


def sink_noise_count(mask: str, keys: Mono, queries: Mono) -> Mono:
    """The count D whose D^-3 a sink gradient's independent part, p_sink^2 sum_k p_k^2 per row, reads per query: D^3 =
    queries / sum_q 1/K_q^3. Unmasked: ``keys``. The executed causal rows: claims.SOFTMAX_ROW_COUNT's
    `causal_sink_noise` puts D^3 within a constant of min(queries, m^3), m = min(queries, keys)."""
    if mask == "none":
        return keys
    return _causal_min(queries, _proved_min("causal_sink_noise", keys, queries) * 3) / 3


def sink_mean_count(mask: str, keys: Mono, queries: Mono) -> Mono:
    """The count C whose C^-1 a sink gradient's coherent part, p_sink (1 - p_sink) per row, reads per query: C^2 =
    queries / sum_q 1/K_q^2. Unmasked: ``keys``. The executed causal rows: claims.SOFTMAX_ROW_COUNT's
    `causal_sink_mean` puts C^2 within a constant of min(queries, m^2), m = min(queries, keys)."""
    if mask == "none":
        return keys
    return _causal_min(queries, _proved_min("causal_sink_mean", keys, queries) * 2) / 2


def check_rows(graph: Graph, ray: str | None = None) -> None:
    """Refuse a causal softmax whose counts its readers took at build are not the finished ``graph``'s: the graph
    scales (or ``ray``, `Graph.along`'s axis, moves it) along an axis no trace established its extents along
    (`Graph.extent_axes`), the trace's certificate failed (`Graph.extent_failure`: on any ray, a zero rate's included),
    an extent derives to another scale (`base.pair_scale`), or its counts are not its extents' (`row_pairs`). Marks
    each with the probe scopes of the axes it moves along (`scope_stated`)."""
    moving = graph.scaling_axes | ({ray} if ray is not None else set())
    blind = set() if graph.extent_axes is None else moving - graph.extent_axes
    causal = []
    for op in graph.ops:
        if "key_extent" not in op.attrs:
            continue
        if blind:
            reasons = "; ".join(f"{a}: {graph.extent_reasons.get(a, 'not traced')}" for a in sorted(blind))
            raise DerivationError(f"{op.output.name}: its causal rows' counts rest on extents traced along the graph's "
                                  f"axes, and it scales along {sorted(blind)}, along which no trace established them "
                                  f"({reasons})")
        if graph.extent_failure is not None:
            raise DerivationError(f"{op.output.name}: its causal rows' counts rest on a trace whose certificate "
                                  f"failed, on any ray ({graph.extent_failure})")
        causal.append(op)
        declared = op.attrs.get("declared_extents", ())
        for field, held in (("keys", op.attrs["key_extent"]), ("queries", op.attrs["queries"])):
            scale = pair_scale(graph, op.inputs[0], field)
            if (scale is None and field not in declared) or (scale is not None and scale != held):
                raise DerivationError(f"{op.output.name}: its causal rows' {field} extent on the finished graph is "
                                      f"{scale}, not the {held} its readers took at build")
        counts = row_pairs(_mask(op), op.attrs["key_extent"], op.attrs["queries"], "sink_keys" in op.attrs)
        if any(op.attrs[name] != value for name, value in counts.items()):
            raise DerivationError(f"{op.output.name}: its causal rows' counts (`row_pairs`) on this ray (`Graph.along`) "
                                  f"are {counts}, not those its readers took at build")
    scopes = tuple(sorted(frozenset().union(*((graph.extent_scopes or {}).get(a, ()) for a in moving)), key=repr))
    for op in causal:               # after every check: a refusal leaves the graph as it was
        op.attrs["extent_scopes"] = scopes          # `declared_stated`


def row_pairs(mask: str, keys: Mono, queries: Mono, sink: bool) -> dict:
    """A softmax-like op's row counts over ``keys`` x ``queries`` pairs (`row_count`; with a ``sink``, `sink_count`,
    `sink_noise_count` and `sink_mean_count`)."""
    out = {"keys": row_count(mask, keys, queries)}
    return out | ({"sink_keys": sink_count(mask, keys, queries), "sink_noise": sink_noise_count(mask, keys, queries),
                   "sink_mean": sink_mean_count(mask, keys, queries)} if sink else {})


def softmax_pairs(graph: Graph, x: Tensor, mask: str, keys: Mono | None, queries: Mono | None,
                  sink: bool = False) -> dict:
    """The pair attributes of a softmax over ``x`` (with a ``sink``: a sink softmax's): its `row_pairs` over the pairs
    it normalises over (`pairs_of` its masked logits) and, under a causal mask, their key extent to check them on a
    ray (`check_rows`). A restricted input already sets which keys each query sees, so its softmax takes no mask of
    its own."""
    if not plain_rows(x) and mask != "none":
        raise ValueError(f"softmax of {x.name}: its keys are restricted upstream; use mask='none'")
    if mask == "none":
        shown = pairs_of(graph, x, keys, queries, MASKED)
        return {**row_pairs(mask, shown.keys, shown.queries, sink), "queries": shown.queries}
    shown, declared = executed_pairs(graph, x, keys, queries)
    return {**row_pairs(mask, shown.keys, shown.queries, sink), "queries": shown.queries, "key_extent": shown.keys,
            **({"declared_extents": declared} if declared else {})}


def executed_pairs(graph: Graph, x: Tensor, keys: Mono | None, queries: Mono | None
                   ) -> tuple[PairCounts, tuple[str, ...]]:
    """The key and query extents a causal mask over ``x`` executes (`base.pair_scale`), and those read as declared
    (`DECLARED_EXTENTS`, where not derived): its rows' counts are proved for that shape only
    (claims.SOFTMAX_ROW_COUNT `causal_rows`), so an extent neither derived nor declared, or declared otherwise,
    refuses."""
    derived = PairCounts(pair_scale(graph, x, "keys", True), pair_scale(graph, x, "queries", True))
    for field, declared, scale in zip(("keys", "queries"), (keys, queries), derived):
        if scale is None and declared is None:
            raise DerivationError(f"causal softmax of {x.name}: its {field} extent is neither derived nor declared, "
                                  "and its rows' counts are read only from the executed shape")
        if scale is not None and declared is not None and declared != scale:
            raise DerivationError(f"causal softmax of {x.name}: {field} declared {declared}, executed {scale}")
    executed = PairCounts(*(declared if scale is None else scale
                            for declared, scale in zip((keys, queries), derived)))
    return executed, tuple(field for field, scale in zip(("keys", "queries"), derived) if scale is None)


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


SAMPLES = 20000         # fixed-seed draws per row composition
DEGREE = 4              # the highest weight moment `ScoreRows` reads (E[A V A] is quartic in the weights)


def softmax_draws(gaussian: int, score_rms: float, constant: int = 0, sink: float | None = None,
                  samples: int = SAMPLES) -> np.ndarray:
    """Fixed-seed softmax weights of rows of ``gaussian`` i.i.d. N(0, score_rms^2) scores then ``constant`` zero scores,
    a ``sink`` logit's weight dropped; one draw when the law is degenerate (score RMS 0)."""
    s = np.random.default_rng(0).standard_normal((samples if score_rms > 0 else 1, gaussian)) * score_rms
    s = np.concatenate([s, np.zeros((len(s), constant)), np.full((len(s), int(sink is not None)), sink or 0.0)], axis=1)
    p = np.exp(s - s.max(axis=1, keepdims=True, initial=-np.inf))
    return (p / p.sum(axis=1, keepdims=True))[:, :gaussian + constant]


def _set_partitions(items: tuple):
    """Every set partition of ``items``, as tuples of blocks."""
    if not items:
        yield ()
        return
    for rest in _set_partitions(items[1:]):
        for i, block in enumerate(rest):
            yield rest[:i] + ((items[0],) + block,) + rest[i + 1:]
        yield ((items[0],),) + rest


def _integer_partitions(n: int, largest: int | None = None):
    """Every partition of ``n`` into parts, descending."""
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest or n), 0, -1):
        for rest in _integer_partitions(n - first, first):
            yield (first,) + rest


def _mobius(groups) -> int:
    """mu(pi, sigma) on the partition lattice: prod over ``groups`` (the pi blocks each sigma block holds) of
    (-1)^(k - 1) (k - 1)!, k the group's size."""
    return math.prod((-1) ** (len(g) - 1) * math.factorial(len(g) - 1) for g in groups)


@lru_cache(maxsize=None)
def row_moments(gaussian: int, constant: int, score_rms: float, degree: int, sink: float | None = None,
                samples: int = SAMPLES) -> dict:
    """E[q_1^l_1 ... q_s^l_s c^e] up to ``degree``, keyed (l descending, e): q the weights of distinct Gaussian keys,
    c the constant keys' common weight (equal scores); 0 where a row has fewer than s Gaussian keys or no constant key.
    Symmetrised over the Gaussian keys through their power sums."""
    p = softmax_draws(gaussian, score_rms, constant, sink, samples)
    q, c = p[:, :gaussian], (p[:, gaussian] if constant else np.zeros(len(p)))
    power = {k: (q ** k).sum(axis=1) for k in range(1, degree + 1)}
    table = {}
    for total in range(degree + 1):
        for e in range(total + 1):
            for parts in _integer_partitions(total - e):
                if len(parts) > gaussian:
                    table[parts, e] = 0.0
                    continue
                # the sum over distinct keys from the power sums (Moebius inversion on the partition lattice)
                distinct = sum(_mobius(tau) * math.prod(power[sum(parts[b] for b in block)] for block in tau)
                               for tau in _set_partitions(tuple(range(len(parts)))))
                table[parts, e] = float((c ** e * distinct).mean()) / math.perm(gaussian, len(parts))
    return table


def _pattern_coefficients(gaussian: int, constant: int, score_rms: float, degree: int, sink: float | None) -> dict:
    """kappa(sizes, e) = Sum_{pi <= sigma} mu(pi, sigma) m(pi, e) for sigma a partition of Gaussian positions into blocks of
    ``sizes``: the weight `RowLaw.expect` gives the sum with sigma's equalities and no distinctness."""
    m = row_moments(gaussian, constant, score_rms, degree, sink)
    return {(sizes, e): sum(_mobius(split) * m[tuple(sorted((len(b) for r in split for b in r), reverse=True)), e]
                            for split in itertools.product(*(tuple(_set_partitions(tuple(range(s)))) for s in sizes)))
            for sizes, e in m}


@lru_cache(maxsize=None)
def _mean_row_energy(gaussian: int, constant: int, score_rms: float, sink: float | None, row_energy) -> float:
    """``row_energy`` (the claim's E Sum dS^2 of fixed weights) averaged over the row law."""
    return float(row_energy(softmax_draws(gaussian, score_rms, constant, sink)).mean())


def mean_sum_p2(keys: int, score_rms: float, samples: int = SAMPLES) -> float:
    """E Sum p^2 over a row of ``keys`` i.i.d. Gaussian scores."""
    return keys * row_moments(keys, 0, score_rms, 2, None, samples)[(2,), 0]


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
    """Independent softmax rows over each query row's visible keys in two classes, each exchangeable: Gaussian keys (scores
    i.i.d. N(0, score_rms_t^2)) and constant keys (score exactly 0, so one common weight); a sink logit's weight is
    dropped. Every expectation is exact under this law given the moment tables (`row_moments`), which are fixed-seed
    Monte Carlo: their error is seed-dependent and largest for rare-event moments (E c^4 24% off 2M draws at score RMS
    3, 8 + 1 keys; `ScoreRows.source` 0.5-0.8% on `test_score_row_law`'s cases there); `row_law` rounds each score RMS
    to 3 decimals. Built by `row_law`."""
    visible: np.ndarray             # (rows, keys) bool
    score_rms: tuple                # per row
    constant: np.ndarray            # (keys,) bool
    degree: int                     # the most weights of one row an expectation reads
    sink: float | None = None

    @cached_property
    def compositions(self) -> tuple:
        """(Gaussian keys, constant keys, score RMS) per row."""
        gaussian = (self.visible & ~self.constant).sum(axis=1)
        constant = (self.visible & self.constant).sum(axis=1)
        return tuple(zip(map(int, gaussian), map(int, constant), self.score_rms))

    @cached_property
    def _masks(self) -> dict:
        masks = {False: self.visible & ~self.constant, True: self.visible & self.constant}
        return {key: mask.astype(float) for key, mask in masks.items() if mask.any()}

    @cached_property
    def _coefficients(self) -> dict:
        tables = {row: _pattern_coefficients(*row, self.degree, self.sink) for row in set(self.compositions)}
        return {key: np.array([tables[row][key] for row in self.compositions]) for key in tables[self.compositions[0]]}

    def _patterns(self, row: str, keys: str):
        """Per class assignment of ``keys`` and partition sigma of its Gaussian positions: the einsum factors (coefficient,
        class masks) and the letters sigma merges."""
        for constant in itertools.product(list(self._masks), repeat=len(keys)):
            gaussian = tuple(i for i, c in enumerate(constant) if not c)
            for blocks in _set_partitions(gaussian):
                sizes = tuple(sorted(map(len, blocks), reverse=True))
                factors = [(self._coefficients[sizes, sum(constant)], row)]
                factors += [(self._masks[False], row + keys[b[0]]) for b in blocks]
                factors += [(self._masks[True], row + keys[i]) for i, c in enumerate(constant) if c]
                yield factors, [(keys[b[0]], keys[i]) for b in blocks for i in b[1:]]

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


def row_law(visible: np.ndarray, score_rms, degree: int, constant: np.ndarray | None = None,
            sink: float | None = None) -> RowLaw:
    """The `RowLaw` of the (rows, keys) ``visible`` keys for expectations of up to ``degree`` weights of one row (the
    moment tables are built to it); ``score_rms`` a scalar or one per row, ``constant`` a bool per key (True: score exactly
    0) or None."""
    visible = np.asarray(visible, dtype=bool)
    if visible.ndim != 2:
        raise ValueError(f"visible keys must be (rows, keys), not {visible.shape}")
    rms = np.broadcast_to(np.asarray(score_rms, dtype=float), visible.shape[:1])
    if not (np.isfinite(rms).all() and (rms >= 0).all()):
        raise ValueError(f"score RMS {rms} must be finite and non-negative")
    constant = np.zeros(visible.shape[1], dtype=bool) if constant is None else np.asarray(constant, dtype=bool)
    if constant.shape != visible.shape[1:]:
        raise ValueError(f"constant keys {constant.shape} against {visible.shape[1]} keys")
    return RowLaw(visible, tuple(round(float(s), 3) for s in rms), constant, degree, sink)


# (A V A')_ij = Sum_ab A_ia V_ab A'_bj, A_ia = p_i delta_ia - p_i p_a: per term its sign, A's and A''s weights, V's letters
_SANDWICH = ((1, "i", "j", "ij"), (-1, "i", "bj", "ib"), (-1, "ia", "j", "aj"), (1, "ia", "bj", "ab"))


@dataclass(frozen=True, eq=False)
class ScoreRows:
    """Second moments of a score gradient dS_t = A_t dP_t (A_t = diag P_t - P_t P_t^T over row t's visible keys) for
    dP_ts = dO_t . v_s: E[dS_t dS_u^T] = Lambda_tu D_tu, D_tt = E[A_t V A_t] and D_tu = E[A_t] V E[A_u] (V the values'
    position covariance), exact under the row law (`RowLaw`, `SCORE_ROWS`; findings 2026-10-24)."""
    stated = SCORE_ROWS                 # the law it rests on (`StepContext.state`)
    law: RowLaw
    # E Sum_k dS_k^2 per unit dP variance at Lambda = V = I, row mean: the claim's formula on the draws, which `energy`
    # rescales by the row law's ratio at V over at I (the law's own value at I is a second estimate of the same moment)
    unit_energy: float
    values: np.ndarray | None = None    # V (None: independent values, the identity)
    classes: ScoreClasses | None = None     # the operands' classes the rows were built on (None: none noted)
    uniform: bool = False               # all score RMSs exactly zero before rounding, without a sink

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
        """Independent reading of Cov(Sum_s dS_ts k_s, Sum_s dS_us k_s) = weights_tu tr(D_tu K): keys and
        values independent across positions at their variances, a key's times each row's `centred_share` (dS_t sums to
        zero over a row's keys). Realised key / value correlations are not read (findings 2026-10-24, 2026-10-31)."""
        n = self.visible.shape[1]
        v = np.eye(n) if self.values is None else np.diag(np.diag(self.values))
        if self.classes is None:            # independent unit keys: nothing common to centre away
            return weights * self._traces(v, np.eye(n))
        share = np.sqrt(self.classes.centred(self.visible))
        return weights * np.outer(share, share) * self._traces(v, np.diag(np.diag(self.classes.keys)))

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
        return self._across(v, [(weights, "tu")], "ij") + self._within(v, [(weights, "tu")], "ij")

    def between(self, weights: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Sum_tu weights_tu E[A_t] V E[A_u] on the key axis: two sequences' rows, drawn independently, at the values'
        between-sequence covariance V = ``values``."""
        return sum(sign * self.law.expect((("t", a), ("u", b)), [(values, s), (weights, "tu")], "ij")
                   for sign, a, b, s in _SANDWICH)


def build_score_rows(visible: np.ndarray, score_rms, row_energy, constant: np.ndarray | None = None,
                     sink: float | None = None) -> ScoreRows | None:
    """The `ScoreRows` of `row_law`'s rows (``row_energy``: the claim's row energy of fixed weights); None if no row's
    weights move with its scores (two visible keys, or one beside a sink)."""
    law = row_law(visible, score_rms, DEGREE, constant, sink)
    if not (law.visible.sum(axis=1) > (0 if sink is not None else 1)).any():
        return None
    uniform = sink is None and not np.any(score_rms)
    return ScoreRows(law, float(np.mean([_mean_row_energy(*row, sink, row_energy) for row in law.compositions])),
                     uniform=uniform)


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

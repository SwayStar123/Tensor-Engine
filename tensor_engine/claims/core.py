"""The `Claim` record and its rendering to Lean (shared by every area module)."""
from __future__ import annotations

import re
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from typing import Any, Callable, Mapping, NamedTuple

from ..assumptions import Stated
from ..errors import NoUpperReading
from ..exponents import (ONE, ZERO, Affine, Envelope, Mono, exact_key, mono_max, strictly_below, sweeping, unswept,
                         without_axes)

F = Fraction

PROBABILITY = """∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]"""

# placeholders filled in from the claim: {c<term>_<input>} (exponent coefficients), {k_<name>} (constants, real),
# {n_<name>} (integer constants, a natural-number literal)
_PLACEHOLDER = re.compile(r"\{((?:c\d+|k|n)_[A-Za-z0-9_]+)\}")


_USED: ContextVar[list | None] = ContextVar("claims_used", default=None)
_READS: ContextVar[list | None] = ContextVar("claim_reads", default=None)
# (log, inputs, sink): ``sink`` is where an effect's readings go past the holds (`held_regimes`, `effect_regimes`)
_REGIMES: ContextVar[tuple[list, int | None, list] | None] = ContextVar("regimes_read", default=None)
_SHIFT: ContextVar[Callable | None] = ContextVar("claim_shift", default=None)


_GRADIENT_OF: ContextVar[int | None] = ContextVar("gradient_of", default=None)
_ATTRIBUTION: ContextVar[Any] = ContextVar("claim_attribution", default=None)
# (sides, marks or None) of an open `bound_sides`; the rule reading inside (`reading_at`); the regimes a claim is read
# without (`reading_without`)
_SIDES: ContextVar[tuple[list, list | None] | None] = ContextVar("bound_sides", default=None)
_SITE: ContextVar[tuple[str, str] | None] = ContextVar("reading_site", default=None)
_WITHOUT: ContextVar[frozenset[str]] = ContextVar("reading_without", default=frozenset())


@contextmanager
def attributing(recorder):
    """Inside the block every exponent reading returns ``recorder.exponent(claim, inputs, ((term index, output),
    ...))`` (the outputs, possibly tagged), every coefficient read is reported as ``recorder.coef(claim name, term
    index)``, every constant read as ``recorder.value(claim, name)``, and the rules' helper gains run through
    ``recorder.helper`` (`rules.gain_helper`): the attribution of `attainment.Symbolic`."""
    token = _ATTRIBUTION.set(recorder)
    try:
        yield
    finally:
        _ATTRIBUTION.reset(token)


@contextmanager
def unlogged(comparison: bool = False):
    """Inside the block no claim reading is logged in an enclosing `claims_used`, `claim_reads`, `regimes_read` or
    `bound_sides` block (an analysis re-running a rule, `attainment.Symbolic`). ``comparison``: nor shifted, attributed,
    read without a regime or per swept slice: a reading only compared, on every ray (`rulelang.Under.upper`)."""
    cleared = [(var, None) for var in (_USED, _READS, _REGIMES, _SIDES, _SITE)]
    if comparison:
        cleared += [(_SHIFT, None), (_ATTRIBUTION, None), (_WITHOUT, frozenset())]
    tokens = [(var, var.set(value)) for var, value in cleared]
    try:
        with unswept() if comparison else nullcontext():
            yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def attribution():
    """The open `attributing` block's recorder, or None."""
    return _ATTRIBUTION.get()


def helper_call(fn, args, kwargs, gain: bool):
    """A rules helper's call (`rules.gain_helper`), through the open `attributing` block's recorder if any: the
    attribution's dispatch, kept out of the rules' own branches."""
    recorder = _ATTRIBUTION.get()
    return fn(*args, **kwargs) if recorder is None else recorder.helper(fn, args, kwargs, gain)


@contextmanager
def claims_used():
    """The claims whose exponent reading (`Claim.exponent`) is evaluated inside the block, in order: what a rule
    used (`solve._build` reads their `unattained`)."""
    log: list = []
    token = _USED.set(log)
    try:
        yield log
    finally:
        _USED.reset(token)


@contextmanager
def claim_reads():
    """Record the exponent readings evaluated inside the block with their inputs: (claim, ((input, exponent), ...))."""
    log: list = []
    token = _READS.set(log)
    try:
        yield log
    finally:
        _READS.reset(token)


@contextmanager
def shifted(shift: Callable | None):
    """Inside the block every exponent reading's terms are ``shift(claim, inputs, terms)`` (None: unshifted): a probe
    of how a rule's result moves with a claim's value (`crossover.probe`)."""
    token = _SHIFT.set(shift)
    try:
        yield
    finally:
        _SHIFT.reset(token)


def shifting() -> bool:
    """Whether a `shifted` block is open: a recorded rule call must not be replayed or recorded inside it."""
    return _SHIFT.get() is not None


def reads_active() -> bool:
    """Whether a `claim_reads` block is open: a recorded rule call must keep its readings for replay inside it."""
    return _READS.get() is not None


def log_claim_reads(used, inputs) -> None:
    """Log claim reads made elsewhere (a recorded rule call's, `rule_memo`) in the enclosing `claims_used` and
    `claim_reads` blocks."""
    for log, reads in ((_USED.get(), used), (_READS.get(), inputs or ())):
        if log is not None:
            log.extend(reads)


@contextmanager
def regimes_read(inputs: int | None):
    """The (input index, regime) pairs the backward readings of an op with ``inputs`` inputs evaluated
    inside rest on: each read claim's `Claim.regime` and each `read_under`, under the `gradient_of` it is read in.
    ``inputs`` None: forward and change readings, logged with index None."""
    log: list = []
    regimes_token, gradient_token = _REGIMES.set((log, inputs, log)), _GRADIENT_OF.set(None)
    try:
        yield log
    finally:
        _GRADIENT_OF.reset(gradient_token)
        _REGIMES.reset(regimes_token)


def regimes_active() -> bool:
    """Whether a backward `regimes_read` is open: its readings must run, not be replayed (a replay holds no gradient
    index)."""
    state = _REGIMES.get()
    return state is not None and state[1] is not None


def change_regimes_active() -> bool:
    """Whether a forward and change `regimes_read` (``inputs`` None) is open: a replay must log the regimes it holds."""
    state = _REGIMES.get()
    return state is not None and state[1] is None


@contextmanager
def _regimes_into(log: list, sink: list | None = None):
    state = _REGIMES.get()
    token = _REGIMES.set((log, state[1], log if sink is None else sink))
    try:
        yield log
    finally:
        _REGIMES.reset(token)


@contextmanager
def held_regimes():
    """The regimes read inside, held back from the open `regimes_read` (None if none is open): the caller logs them
    (`log_regimes`) only where the reading is used. An effect's readings inside pass it (`effect_regimes`)."""
    state = _REGIMES.get()
    if state is None:
        yield None
        return
    with _regimes_into([], state[2]) as held:
        yield held


@contextmanager
def captured_regimes():
    """The regimes read inside, effects' included, captured (None if no `regimes_read` is open): the caller logs them
    on (`log_regimes`), e.g. a recorded call that a replay logs again."""
    if _REGIMES.get() is None:
        yield None
        return
    with _regimes_into([]) as captured:
        yield captured


@contextmanager
def effect_regimes():
    """The readings inside are an effect's (an emitted term, a requirement): they run whatever the enclosing terms
    become, so their regimes pass every hold (`held_regimes`)."""
    state = _REGIMES.get()
    if state is None:
        yield
        return
    with _regimes_into(state[2]):
        yield


def log_regimes(held) -> None:
    """Log (index, regime) pairs held back (`held_regimes`) in the open `regimes_read`, if any."""
    state = _REGIMES.get()
    if state is not None and held:
        state[0].extend(held)


@contextmanager
def gradient_of(index: int):
    """The readings inside compute the gradient of the op's input ``index``."""
    token = _GRADIENT_OF.set(index)
    try:
        yield
    finally:
        _GRADIENT_OF.reset(token)


def read_under(*regimes: Stated, over: Mono | None = None) -> None:
    """Declare the regimes a reading without a claim of its own rests on (`regimes_read`). ``over``: the count the
    reading sums, whose regimes are statements about a growing sum: nothing is declared for a count that does not grow.
    Fails closed: in the backward of an op with several inputs it must name the gradient it computes (`gradient_of`)."""
    state = _REGIMES.get()
    if state is None or not regimes or not growing(over):
        return
    log, inputs, _ = state
    index = _GRADIENT_OF.get()
    if inputs is None:
        index = None
    elif index is None:
        if inputs > 1:
            raise RuntimeError(f"{', '.join(r.name for r in regimes)} read outside `gradient_of` in the backward of an "
                               f"op with {inputs} inputs: name the gradient it rests on")
        index = 0
    elif index not in range(inputs):
        raise IndexError(f"`gradient_of({index})` in the backward of an op with {inputs} inputs")
    log.extend((index, regime) for regime in regimes)


def growing(count: Mono | None) -> bool:
    """Whether a premise about a sum over ``count`` terms says something: the count grows (None: a premise not about a
    growing sum)."""
    return count is None or count != ONE


# ----- bound direction: which side of a reading rests on its regime ------------------------------------------------
# A reading resting on a regime at a growing count is upper-free where it is at most its regime-free upper bound on
# every ray (`Claim.upper_terms`, `rulelang.Under.upper`): the regime only attains it. Regimes are logged either way.

LOWER_MARK = "?lower"   # the axis prefix `bound_sides(marked=True)` tags an upper-free reading's terms with


class Use(NamedTuple):
    """A reading resting on ``stated`` in op ``op``'s rule ``phase``, for input ``input``'s gradient (None: none)."""
    stated: tuple[Stated, ...]
    op: str
    phase: str
    input: int | None


@contextmanager
def bound_sides(marked: bool = False):
    """(sides, marks): (`Use`, upper-free) of each reading inside resting on a regime; ``marked``: each upper-free
    reading's terms tagged with the axis ``LOWER_MARK<k>``, ``marks[k]`` its `Use` (else marks is None). Recorded rule
    calls are not replayed inside (`rule_memo`). The sides join an enclosing block's on exit."""
    found: tuple[list, list | None] = ([], [] if marked else None)
    outer = _SIDES.get()
    token = _SIDES.set(found)
    try:
        yield found
    finally:
        _SIDES.reset(token)
        if outer is not None:
            outer[0].extend(found[0])


def open_sides() -> list | None:
    """The sides log of the open `bound_sides` block (None: none is open)."""
    found = _SIDES.get()
    return None if found is None else found[0]


def lower_only(sides) -> frozenset[str]:
    """The assumptions every reading in ``sides`` (a `bound_sides` log) rests on upper-free outside a forward rule: only
    their lower side is read there, stated where a consumer needs it (`lower_sides`)."""
    names = {s.name for use, _ in sides for s in use.stated}
    return frozenset(names - {s.name for use, free in sides if not free or use.phase == "forward" for s in use.stated})


def marking_active() -> bool:
    """Whether a marked `bound_sides` block is open (a replay cannot tag the terms it returns)."""
    found = _SIDES.get()
    return found is not None and found[1] is not None


def log_sides(sides) -> None:
    """Log sides recorded elsewhere (a recorded rule call's, `rule_memo`) in the open `bound_sides` block, if any."""
    if (found := _SIDES.get()) is not None and sides:
        found[0].extend(sides)


def direction_active() -> bool:
    """Whether a `bound_sides` block is open."""
    return _SIDES.get() is not None


@contextmanager
def reading_at(op: str, phase: str):
    """The readings inside are op ``op``'s rule ``phase`` (a `Use`'s)."""
    token = _SITE.set((op, phase))
    try:
        yield
    finally:
        _SITE.reset(token)


@contextmanager
def reading_without(names: frozenset[str]):
    """A claim read inside whose regime is named reads only its `upper_terms`, or raises (`Assumptions.without`)."""
    token = _WITHOUT.set(names)
    try:
        yield
    finally:
        _WITHOUT.reset(token)


def read_side(stated: tuple[Stated, ...], terms: list, over: Mono | None, upper_free: bool) -> list:
    """``terms``, a reading resting on ``stated``, its side logged in an open `bound_sides` where ``over`` grows (and,
    upper-free in a marked one, each term tagged with a fresh lower mark)."""
    found = _SIDES.get()
    if found is None or not stated or not growing(over):
        return terms
    if (site := _SITE.get()) is None:
        raise RuntimeError(f"{', '.join(r.name for r in stated)} read outside a rule (`reading_at`)")
    use = Use(stated, *site, _GRADIENT_OF.get() if site[1] == "backward" else None)
    sides, marks = found
    sides.append((use, upper_free))
    if not upper_free or marks is None:
        return terms
    out = []
    for t in terms:
        out.append(t + Mono.of(**{f"{LOWER_MARK}{len(marks)}": 1}))
        marks.append(use)
    return out


def _below_others(out: list, resting: list[int]) -> bool:
    """Whether the terms of ``out`` at ``resting`` are strictly below its others on every ray: its max (the whole read)
    rests on none of them (exactly; not shown for other terms)."""
    if not all(isinstance(t, (Mono, Envelope)) for t in out):
        return False
    with unswept():
        return strictly_below(mono_max([t for k, t in enumerate(out) if k in resting]),
                              mono_max([t for k, t in enumerate(out) if k not in resting]))


def unmarked(term):
    """``term`` without its lower marks."""
    if isinstance(term, Affine):
        return Affine(without_axes(term.const, LOWER_MARK), term.coeffs)
    return without_axes(term, LOWER_MARK)


# a claim about averaged inputs, stated for weights summing to 1 (`primitives.base.Averaging`)
PROBABILITY_WEIGHTS = "probability_weights"
TERMS_KINDS = ("identity", "bound", "alternatives", "lower")     # `Claim.terms_kind`

# the Lake library of `lake build`'s default target, which builds every claim's proof unless the claim names another
DEFAULT_LIBRARY = "TensorEngine"


@dataclass(frozen=True)
class Claim:
    """One exact finite-size identity the engine uses, with its exponent reading.

    ``terms``: the output's scale exponent is the max over terms of sum coef * input exponent (empty for
    claims without an exponent reading, e.g. a deterministic algebraic identity used as a constant).
    ``constants``: named exact constants the rule reads (``value``), filled into the Lean statements as
    ``{k_<name>}`` (a real) or ``{n_<name>}`` (a natural number).
    ``lean_identity``: Lean Prop, the exact identity; ``lean_scaling``: Lean Prop, its exponent reading
    (``{c<i>_<input>}`` placeholders), or None if the claim has none.
    ``unattained``: why the exponent reading, an upper bound, is not attained in the configurations the engine builds
    (empty: attained, as far as a conformance check measured). The solver's desiderata are lower bounds, so a rule that
    reads an unattained claim supports none (`solve._build`) and its attained change leaves the claim's terms out
    (`solve._attained_terms`); its readings the ATTAINS table does not list read upper_only (`attainment.Table`).
    ``regime``: the condition under which the exponent reading describes the executed op; a
    `Stated` assumption shared with the rule, written into the scaling doc comment and logged on every read
    (`regimes_read`). ``regime_terms``: the terms resting on it (None: every term); a read whose terms resting on it
    are strictly below its other terms on every ray rests on nothing (its max is read whole: a part read alone reads the
    claim `restricted` to it). ``upper_terms``: terms that are upper bounds without
    ``regime`` (by convention proved as an unconditional conjunct of ``lean_identity``; not checked mechanically), which
    only attains them (`read_side`, `Assumptions.without`). ``over``: the exponent argument counting the terms of the
    sum the regime's premise is about; a read at a count that does not grow logs nothing (`read_under`). None: the
    premise is not about a growing sum.
    ``facts``: named exact consequences that non-exponent rules consume (``"<fact>" in claim.facts``): fact -> Lean
    Prop template, generated as ``<name>_<fact>`` and proved as a corollary of ``<name>_identity_holds``.
    ``evaluator``: optional executable reading whose exact constants come from ``constants``.
    ``library``: the Lake library whose build checks the claim's proofs; a non-default one (a heavy certificate) holds
    them in ``Proofs/<area><library>.lean``, axiom-checked by ``Axioms/<area><library>.lean``, a root of that library
    that the default build never imports.
    ``counts``: the exponent arguments that are counts, not scales; required (possibly empty) of a claim with several
    terms. ``terms_kind``: required of such a claim (`TERMS_KINDS`): "identity" (the output's ``power``-th power is a
    sum of the terms' nonnegative ``power``-th powers, so a dropped term only lowers the local slope), "bound",
    "alternatives" (a max or min) or "lower". ``identity_under``: the assumption an identity holds under, where the Lean
    statement alone is weaker. ``power``, ``term_constants``: how the terms add (None: constants not derived).
    ``crossover`` reads these.
    """
    name: str
    used_by: str                                     # where the engine uses it
    statement: str                                   # the exact identity, in words
    terms: tuple[tuple[tuple[str, Fraction], ...], ...]
    lean_identity: str
    lean_scaling: str | None = None
    constants: tuple[tuple[str, Fraction], ...] = ()
    unattained: str = ""
    regime: Stated | None = None
    regime_terms: tuple[int, ...] | None = None
    upper_terms: tuple[int, ...] = ()
    over: str | None = None
    activation: str | None = None                    # executed activation instantiated by an activation-specific claim
    facts: Mapping[str, str] = field(default_factory=dict, hash=False)
    evaluator: Callable[..., Any] | None = None
    term_indices: tuple[int, ...] = ()
    library: str = DEFAULT_LIBRARY
    counts: tuple[str, ...] | None = None
    terms_kind: str | None = None
    power: int = 2
    term_constants: tuple[float, ...] | None = None
    identity_under: Stated | None = None
    # (constant, the terms it belongs to): a rule reading the constant reads those terms (`attainment.Symbolic`;
    # undeclared: every term)
    constant_terms: tuple[tuple[str, tuple[int, ...]], ...] = ()

    def __post_init__(self):
        arguments = {name for term in self.terms for name, _ in term}
        if self.over is not None and self.over not in arguments:
            raise ValueError(f"claim {self.name}: over={self.over!r} is not one of its exponent arguments")
        if self.counts is None and len(self.terms) > 1:
            raise ValueError(f"claim {self.name}: a claim with several terms declares its counts (possibly none)")
        if len(self.terms) > 1 and self.terms_kind not in TERMS_KINDS:
            raise ValueError(f"claim {self.name}: a claim with several terms declares its terms_kind, one of "
                             f"{TERMS_KINDS} (not {self.terms_kind!r})")
        if (self.upper_terms or self.regime_terms is not None) and self.regime is None:
            raise ValueError(f"claim {self.name}: upper_terms or regime_terms without a regime")
        if not self.term_indices and not set(self.upper_terms) | set(self.regime_terms or ()) <= set(
                range(len(self.terms))):     # else the whole's
            raise ValueError(f"claim {self.name}: upper_terms {self.upper_terms} or regime_terms {self.regime_terms} "
                             "are not term indices")
        if self.identity_under is not None and self.terms_kind != "identity":
            raise ValueError(f"claim {self.name}: identity_under needs terms_kind 'identity'")
        if set(self.counts or ()) - arguments:
            raise ValueError(f"claim {self.name}: counts {sorted(set(self.counts) - arguments)} are not exponent arguments")
        if {name for name, _ in self.constant_terms} - {name for name, _ in self.constants}:
            raise ValueError(f"claim {self.name}: constant_terms names constants it does not have")
        if self.term_constants is not None and len(self.term_constants) != len(self.terms):
            raise ValueError(f"claim {self.name}: one term constant per term")

    def exponent(self, **inputs: Mono) -> list[Mono]:
        """The output exponent's terms (their max is the exponent) for the given input exponents."""
        log = _USED.get()
        if log is not None:
            log.append(self)
        read_log = _READS.get()
        if read_log is not None:
            read_log.append((self, tuple(inputs.items())))
        # not shared while axes are swept (`exponents.swept`: hashing a key would be a refused read)
        if not sweeping() and all(type(m) is Mono or type(m) is Envelope for m in inputs.values()):
            out = list(_reading(_ById(self), tuple((name, exact_key(m)) for name, m in inputs.items())))
        else:
            out = _evaluate(self, inputs)
        out = self._read_regime(inputs, self.term_indices or tuple(range(len(self.terms))), out)
        if (shift := _SHIFT.get()) is not None:
            out = shift(self, inputs, out)
        if (recorder := _ATTRIBUTION.get()) is not None:
            out = recorder.exponent(self, inputs, tuple(zip(self.term_indices or tuple(range(len(out))), out)))
        return out

    def restricted(self, indices: tuple[int, ...]) -> "Claim":
        """The claim with only the terms at ``indices`` (kept in ``term_indices``)."""
        return _restricted(_ById(self), indices)

    def coef(self, term: int, name: str) -> Fraction:
        self._read_regime(None, (self.term_indices[term] if self.term_indices else term,))
        if (recorder := _ATTRIBUTION.get()) is not None:
            recorder.coef(self.name, self.term_indices[term] if self.term_indices else term)
        return dict(self.terms[term]).get(name, ZERO)

    def _over(self, inputs: Mapping[str, Mono] | None) -> Mono | None:
        return None if self.over is None or inputs is None else inputs[self.over]

    def _read_regime(self, inputs: Mapping[str, Mono] | None, read: tuple[int, ...], out: list | None = None):
        """``out``, the terms ``read`` (by index; None for a `coef` read): log `regime` where one rests on it, gated on
        the read's ``over`` count (a `coef` read has none to gate on), and give an open `bound_sides` its side, those
        terms marked where upper-free. Read without it (`reading_without`): nothing where upper-free, else raises."""
        if self.regime is None:
            return out
        resting = [k for k, i in enumerate(read) if self.regime_terms is None or i in self.regime_terms]
        if not resting or (out is not None and len(resting) < len(read) and _below_others(out, resting)):
            return out
        if self.over is not None and inputs is None and _REGIMES.get() is not None:
            raise ValueError(f"claim {self.name}: a coefficient read gives no {self.over!r} to gate its regime on; "
                             "read `exponent`")
        over, upper_free = self._over(inputs), {read[k] for k in resting} <= set(self.upper_terms)
        if self.regime.name in _WITHOUT.get():
            if growing(over) and not upper_free:
                raise NoUpperReading(f"claim {self.name}: no reading without {self.regime.name!r}")
            return out
        read_under(self.regime, over=over)
        if out is None:                 # a coefficient read: its use unknown, both sides (outside a rule too)
            if (found := _SIDES.get()) is not None and growing(over):
                found[0].append((Use((self.regime,), *(_SITE.get() or ("", "coefficient")), None), False))
            return out
        if not direction_active():
            return out
        out = list(out)
        for k, term in zip(resting, read_side((self.regime,), [out[k] for k in resting], over, upper_free)):
            out[k] = term
        return out

    def value(self, name: str) -> Fraction:
        if (recorder := _ATTRIBUTION.get()) is not None:
            recorder.value(self, name)
        return dict(self.constants)[name]

    def evaluate(self, **inputs: Any) -> Any:
        if self.evaluator is None:
            raise ValueError(f"claim {self.name} has no executable reading")
        return self.evaluator(dict(self.constants), **inputs)

    def theorems(self) -> list[str]:
        """Names of the Lean theorems that must prove this claim."""
        parts = ["identity"] + (["scaling"] if self.lean_scaling is not None else []) + list(self.facts)
        return [f"{self.name}_{part}_holds" for part in parts]

    def _fill(self, template: str) -> str:
        values = {f"c{i}_{name}": lean_real(coef) for i, term in enumerate(self.terms) for name, coef in term}
        values.update({f"k_{name}": lean_real(v) for name, v in self.constants})
        naturals = ((name, Fraction(v)) for name, v in self.constants)
        values.update({f"n_{name}": str(v.numerator) for name, v in naturals if v.denominator == 1 and v >= 0})

        def sub(match):
            key = match.group(1)
            if key not in values:
                raise KeyError(f"claim {self.name}: no value for placeholder {{{key}}}")
            return values[key]
        return _PLACEHOLDER.sub(sub, template)

    def lean(self) -> str:
        from ..claim_readers import readers         # generated from the engine's registries (imports the engine)
        read_by = readers().get(self.name)
        read = f"\n    Read by (generated): {', '.join(read_by)}." if read_by else ""
        out = (f"/-- {self.statement}\n    Used by: {self.used_by}.{read} -/\n"
               f"def {self.name}_identity : Prop :=\n{indent(self._fill(self.lean_identity))}\n")
        if self.lean_scaling is not None:
            upper = f" (terms {list(self.upper_terms)} bound it without; attained under)" if self.upper_terms else ""
            regime = "" if self.regime is None else f"\n    Conditional{upper}: {self.regime.statement}"
            out += (f"\n/-- Exponent reading of `{self.name}_identity` (coefficients generated from the engine)."
                    f"{regime} -/\n"
                    f"def {self.name}_scaling : Prop :=\n{indent(self._fill(self.lean_scaling))}\n")
        for fact, template in self.facts.items():
            out += (f"\n/-- Consequence `{fact}` of `{self.name}_identity`, read by the rules. -/\n"
                    f"def {self.name}_{fact} : Prop :=\n{indent(self._fill(template))}\n")
        return out


def _evaluate(claim: Claim, inputs: Mapping[str, Mono]) -> list[Mono]:
    out = []
    for term in claim.terms:
        m = Mono()
        for name, coef in term:
            if coef:
                m = m + inputs[name] * coef
        out.append(m)
    return out


class _ById:
    """A claim compared by identity (and kept alive by it), for caches that must not conflate equal claims."""
    __slots__ = ("claim",)

    def __init__(self, claim: Claim):
        self.claim = claim

    def __eq__(self, other) -> bool:
        return self.claim is other.claim

    def __hash__(self) -> int:
        return id(self.claim)


# keyed by identity: equal claims differ in `regime.entails` (not compared) and in the printing of their terms
@lru_cache(maxsize=1 << 12)
def _restricted(by_id: _ById, indices: tuple[int, ...]) -> Claim:
    claim = by_id.claim
    terms = tuple(claim.terms[i] for i in indices)
    kept = {name for term in terms for name, _ in term}
    counts = None if claim.counts is None else tuple(name for name in claim.counts if name in kept)
    constants = None if claim.term_constants is None else tuple(claim.term_constants[i] for i in indices)
    return replace(claim, terms=terms, term_indices=indices, counts=counts, term_constants=constants)


# A claim and its inputs by representation (`exact_key`: an `Envelope` compares by value, not by form) determine the
# terms, so they are shared.
@lru_cache(maxsize=1 << 16)
def _reading(by_id: _ById, inputs: tuple[tuple[str, Any], ...]) -> tuple[Mono, ...]:
    # `Envelope` has only ``groups``, so ``key[1]`` (an `exact_key`) rebuilds it exactly
    return tuple(_evaluate(by_id.claim, {name: Envelope(key[1]) if type(key) is tuple else key
                                         for name, key in inputs}))


def claim_exports(namespace: dict[str, object]) -> list[str]:
    """Names bound to claims in an area module."""
    return [name for name, value in namespace.items() if isinstance(value, Claim)]


def lean_real(q: Fraction) -> str:
    q = Fraction(q)
    return f"({q.numerator} : ℝ)" if q.denominator == 1 else f"(({q.numerator} : ℝ) / {q.denominator})"


def indent(text: str) -> str:
    return "\n".join("  " + line if line else line for line in text.strip("\n").splitlines())

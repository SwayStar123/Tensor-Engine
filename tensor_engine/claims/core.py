"""The `Claim` record and its rendering to Lean (shared by every area module)."""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from fractions import Fraction
from functools import lru_cache
from typing import Any, Callable, Mapping

from ..assumptions import DEPTH_COHERENCE, SUM_TERM_MOMENTS, Premise, Stated
from ..exponents import ONE, ZERO, Envelope, Mono, cached_hash, exact_key, sweeping
from . import rests as premises_table
from . import sides
from .kinds import KINDS

F = Fraction

PROBABILITY = """∀ {Ω : Type*} [MeasureSpace Ω] [hd_probability_space : IsProbabilityMeasure (volume : Measure Ω)]"""

# placeholders filled in from the claim: {c<term>_<input>} (exponent coefficients), {k_<name>} (constants, real),
# {n_<name>} (integer constants, a natural-number literal)
_PLACEHOLDER = re.compile(r"\{((?:c\d+|k|n)_[A-Za-z0-9_]+|t\d+)\}")


# (log, sink): ``sink`` is where an effect's readings go past the holds (`held_readings`), as for `_REGIMES`
_USED: ContextVar[tuple[list, list] | None] = ContextVar("claims_used", default=None)
_COMPUTED: ContextVar[set | None] = ContextVar("claims_computed", default=None)
_READS: ContextVar[list | None] = ContextVar("claim_reads", default=None)
# (log, inputs, sink): ``sink`` is where an effect's readings go past the holds (`held_readings`, `effect_regimes`)
_REGIMES: ContextVar[tuple[list, int | None, list] | None] = ContextVar("regimes_read", default=None)
_SHIFT: ContextVar[Callable | None] = ContextVar("claim_shift", default=None)


_GRADIENT_OF: ContextVar[int | None] = ContextVar("gradient_of", default=None)
_REQUIRING: ContextVar[bool] = ContextVar("requiring", default=False)
_ATTRIBUTION: ContextVar[Any] = ContextVar("claim_attribution", default=None)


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
def unlogged():
    """Inside the block no claim reading is logged in an enclosing `claims_used`, `claim_reads` or `regimes_read`
    block (an analysis re-running a rule, `attainment.Symbolic`)."""
    tokens = [var.set(None) for var in (_USED, _READS, _REGIMES)]
    try:
        yield
    finally:
        for var, token in zip((_REGIMES, _READS, _USED), reversed(tokens)):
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
    used (`solve.build` reads their `unattained`)."""
    log: list = []
    token = _USED.set((log, log))
    try:
        yield log
    finally:
        _USED.reset(token)


@contextmanager
def claims_computed():
    """The names of the claims any computing reading (`exponent`, `coef`, `value`, `evaluate`) of is evaluated inside
    the block, nested `unlogged` analyses included, also logged in an enclosing block: the runtime record
    `claim_readers` must cover (`tests/test_claims.py`), and what a derivation's coefficients read (`verification`)."""
    log: set = set()
    token = _COMPUTED.set(log)
    try:
        yield log
    finally:
        _COMPUTED.reset(token)
        log_computed(log)


def _computed(claim) -> None:
    log_computed((claim.name,))


def log_computed(names) -> None:
    """Log computing reads made elsewhere (a recorded computation's, `rule_memo`) in the enclosing `claims_computed`."""
    if (log := _COMPUTED.get()) is not None:
        log.update(names)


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
    state = _USED.get()
    for log, reads in ((state and state[0], used), (_READS.get(), inputs or ())):
        if log is not None:
            log.extend(reads)
    for claim in used:
        _computed(claim)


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
def held_readings():
    """The regimes and claims read inside, held back from the open `regimes_read` and `claims_used` (None where none is
    open): the caller logs them (`log_held`) only where the reading is used. An effect's readings inside pass it
    (`effect_regimes`)."""
    regimes, used = _REGIMES.get(), _USED.get()
    held_used = None if used is None else []
    token = None if used is None else _USED.set((held_used, used[1]))
    try:
        if regimes is None:
            yield None, held_used
        else:
            with _regimes_into([], regimes[2]) as held:
                yield held, held_used
    finally:
        if token is not None:
            _USED.reset(token)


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
    become, so their regimes and claims pass every hold (`held_readings`)."""
    state, used = _REGIMES.get(), _USED.get()
    token = None if used is None else _USED.set((used[1], used[1]))
    try:
        if state is None:
            yield
        else:
            with _regimes_into(state[2]):
                yield
    finally:
        if token is not None:
            _USED.reset(token)


@contextmanager
def requiring():
    """The readings inside are a requirement's: they reach no returned term, so their claims are held out of
    `claims_used` (their regimes are logged) and `requirement_read` holds (`attainment.Unattained` reads none)."""
    token = _REQUIRING.set(True)
    try:
        with held_readings() as (regimes, _):
            yield
        log_regimes(regimes)
    finally:
        _REQUIRING.reset(token)


def requirement_read() -> bool:
    """Whether a `requiring` block is open."""
    return _REQUIRING.get()


def log_regimes(held) -> None:
    """Log (index, regime) pairs (`captured_regimes`) in the open `regimes_read`, if any."""
    state = _REGIMES.get()
    if state is not None and held:
        state[0].extend(held)


def log_held(held) -> None:
    """Log readings held back (`held_readings`) in the open `regimes_read` and `claims_used`, if any."""
    regimes, used = held
    log_regimes(regimes)
    if (state := _USED.get()) is not None and used:
        state[0].extend(used)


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
    reading sums. Its terms' moments (`SUM_TERM_MOMENTS`) bind at every count; the regimes, statements about a growing
    sum, only where it grows. Fails closed: in the backward of an op with several inputs it must name the gradient it
    computes (`gradient_of`)."""
    state = _REGIMES.get()
    if state is None or not regimes:
        return
    regimes = (regimes if growing(over) else ()) + (() if over is None else (SUM_TERM_MOMENTS,))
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


# a claim about averaged inputs, stated for weights summing to 1 (`primitives.base.Averaging`)
PROBABILITY_WEIGHTS = "probability_weights"
TERMS_KINDS = ("identity", "bound", "alternatives", "lower")     # `Claim.terms_kind`


class Bounds(Enum):
    """What a claim's Lean conclusion pins (`Claim.bounds`)."""
    EXACT = "exact"         # an identity, or a two-sided (Theta) bound
    UPPER = "upper"
    LOWER = "lower"


@dataclass(frozen=True)
class LowerCredit:
    """A lower bound a claim's Lean statements prove on named stated premises (`Claim.lower`); ``lean``: its Lean Prop."""
    conditions: tuple[str, ...]
    lean: str


TERMS_BOUNDS = {"bound": Bounds.UPPER, "lower": Bounds.LOWER}     # the `bounds` a one-sided `terms_kind` declares


class History(Enum):
    """The training history of a claim's non-vacuity witness (`Claim.witness`)."""
    ZERO = "zero"                           # no step: every change identically zero
    DRAW_INDEPENDENT = "draw-independent"   # nonzero, fixed in advance (a frozen or constant gradient)
    DRAW_DEPENDENT = "draw-dependent"       # nonzero, a fixed function of the init draw (not backpropagated)
    GRADIENT = "gradient"                   # backpropagated: it depends on the init draw


def degenerate_witness(claim) -> tuple[str, ...]:
    """The condition a zero or draw-independent witness history leaves on the claim's reading, if any."""
    degenerate = claim.witness in (History.ZERO, History.DRAW_INDEPENDENT)
    return (f"a {claim.witness.value} witness history",) if degenerate else ()


# hypotheses of a claim that its use does not discharge (`Claim.conditional_on`): a `Stated`'s name where one exists
GRADIENT_INDEPENDENCE = "gradient independence: the init weights independent of the changes reaching them (GIA)"
DRAW_INDEPENDENT_HISTORY = "a training history independent of the init draw (not a gradient-based one)"
DEPTH_SUM = DEPTH_COHERENCE.name            # HDEPTH and HORTH

# the Lake library of `lake build`'s default target, which builds every claim's proof unless the claim names another
DEFAULT_LIBRARY = "TensorEngine"


@dataclass(frozen=True)
class Enclosure:
    """An irrational term constant Python cannot hold (2/pi), as exact rational bounds lo < c < hi: a reader takes the
    end that keeps its conclusion conservative (`crossover._pair`)."""
    lo: Fraction
    hi: Fraction

    def __post_init__(self):
        if not (isinstance(self.lo, Fraction) and isinstance(self.hi, Fraction) and 0 < self.lo < self.hi):
            raise ValueError(f"an enclosure needs rational 0 < lo < hi, not {self.lo}, {self.hi}")


class BetaHypothesis:
    """A claim's hypothesis on the optimizer betas; `at` binds what it reads of the transform declaring the claim."""

    def at(self, transform) -> BetaHypothesis:
        return self

    def describe(self, betas: tuple[float, float]) -> str:
        """The hypothesis as a refusal of ``betas`` names it."""
        return str(self)


@dataclass(frozen=True)
class BetaRange(BetaHypothesis):
    """The interval of one optimizer beta (``index`` 0: b1, 1: b2) a claim's Lean hypotheses state; ``high`` None:
    unbounded above."""
    index: int
    low: Fraction
    low_open: bool
    high: Fraction | None
    high_open: bool
    symbol: str | None = None       # the Lean variable, where it is not b1 / b2

    def __post_init__(self):
        if self.high is None and self.high_open:
            raise ValueError(f"{self.name}: an unbounded interval has no open upper end")

    @property
    def name(self) -> str:
        return f"b{self.index + 1}"

    def holds(self, betas: tuple[float, float]) -> bool:
        beta = betas[self.index]
        return ((self.low < beta if self.low_open else self.low <= beta)
                and (self.high is None or (beta < self.high if self.high_open else beta <= self.high)))

    def parts(self, lean: bool = False) -> tuple[str, ...]:
        name = self.symbol if lean and self.symbol else self.name
        if self.low == self.high and not (self.low_open or self.high_open):
            return (f"{name} = {self.low}",)
        low = f"{self.low} {'<' if self.low_open else '≤'} {name}"
        return (low,) if self.high is None else (low, f"{name} {'<' if self.high_open else '≤'} {self.high}")

    def lean(self) -> str:
        """The Lean hypotheses of this interval, as the claim states them."""
        return " → ".join(self.parts(lean=True))

    def __str__(self) -> str:
        return " ∧ ".join(self.parts())


@dataclass(frozen=True)
class BetaEither(BetaHypothesis):
    """A hypothesis on both betas holding when any of its ``alternatives`` does (b2 > 0 unless b1 = 0)."""
    alternatives: tuple[BetaRange, ...]

    def holds(self, betas: tuple[float, float]) -> bool:
        return any(a.holds(betas) for a in self.alternatives)

    def lean(self) -> str:
        return "(" + " ∨ ".join(" ∧ ".join(a.parts(lean=True)) for a in self.alternatives) + ")"

    def __str__(self) -> str:
        return " ∨ ".join(f"({a})" for a in self.alternatives)


@dataclass(frozen=True)
class BetaPowerStep(BetaHypothesis):
    """b1 < b2^min(e, 1/2) or b2 = 0, at the step m^ / (v^ + eps)^e of gradient degree 1 - 2e (`power_direction_bound`):
    bounded against the history's largest (e <= 1/2) or smallest (e >= 1/2) gradient uniformly in the step count."""
    power: Fraction | None = None       # e, read from the transform (`at`); None: the claim's own variable

    def at(self, transform) -> BetaPowerStep:
        return replace(self, power=(1 - transform.entry(Mono.of(gradient=1), ONE, ONE).get("gradient")) / 2)

    @property
    def _exponent(self) -> Fraction:
        if self.power is None:
            raise ValueError("BetaPowerStep reads e from the transform declaring its claim: bind it with `at`")
        return min(self.power, Fraction(1, 2))

    def holds(self, betas: tuple[float, float]) -> bool:
        b1, b2, e = Fraction(betas[0]), Fraction(betas[1]), self._exponent     # exact: b1 < b2^(p/q) iff b1^q < b2^p
        return b2 == 0 or (b2 > 0 and (b1 < 0 or b1 ** e.denominator < b2 ** e.numerator))

    def lean(self) -> str:
        return "(b1 < b2 ^ min e (1 / 2) ∨ b2 = 0)"

    def __str__(self) -> str:
        return f"(b1 < b2^({self._exponent})) ∨ (b2 = 0)"


def beta_hypotheses(hypotheses: tuple[BetaHypothesis, ...]) -> str:
    return " → ".join(h.lean() for h in hypotheses)


B1_RANGE = BetaRange(0, Fraction(0), False, Fraction(1), True)
B2_RANGE = BetaRange(1, Fraction(0), False, Fraction(1), True)
# the step is unbounded at b2 = 0 < b1 (dying rows read a1 g / eps): b2 > 0 unless b1 = 0 (P450 T1a Prop 1.4(a), K1)
B2_UNLESS_B1_ZERO = BetaEither((BetaRange(1, Fraction(0), True, None, False), BetaRange(0, Fraction(0), False, Fraction(0), False)))
ADAM_BOUND_BETAS = (B1_RANGE, B2_RANGE, B2_UNLESS_B1_ZERO)
ADAM_BETAS = beta_hypotheses(ADAM_BOUND_BETAS)


@cached_hash         # its generated hash reads every field
@dataclass(frozen=True)
class Claim:
    """One finite-size statement the engine uses, with its exponent reading.

    ``terms``: the output's scale exponent is the max over terms of sum coef * input exponent (empty for
    claims without an exponent reading, e.g. a deterministic algebraic identity used as a constant).
    ``constants``: named exact constants the rule reads (``value``), filled into the Lean statements as
    ``{k_<name>}`` (a real) or ``{n_<name>}`` (a natural number).
    ``lean_identity``: Lean Prop, the exact identity; ``lean_scaling``: Lean Prop, its exponent reading
    (``{c<i>_<input>}`` placeholders), or None if the claim has none.
    ``unattained``: why the exponent reading, an upper bound, is not attained in the configurations the engine builds
    (empty: attained, as far as a conformance check measured). The solver's desiderata are lower bounds, so a rule that
    reads an unattained claim supports none (`solve.build`) and its attained change leaves the claim's terms out
    (`solve._attained_terms`); its readings the ATTAINS table does not list read upper_only (`attainment.Table`). An
    UPPER claim without it is unattained where its ATTAINS entries say so (`attainment.Unattained`).
    ``regime``: the condition under which the exponent reading describes the executed op; a
    `Stated` assumption shared with the rule, written into the scaling doc comment and logged on every read
    (`regimes_read`). ``over``: the exponent argument counting the terms of the sum the regime's premise is about; a
    read at a count that does not grow logs only the terms' moments (`read_under`). None: the premise is not about a growing sum.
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
    statement alone is weaker; it conditions an exact credit only, so a one-sided claim's Lean statement must prove
    its side without it (anything that side needs is ``regime`` or ``conditional_on``). ``power``,
    ``term_constants``: how the terms add (None: constants not derived); a template's ``{t<i>}`` is term i's constant,
    so a Lean statement that fixes them reads them from here.
    ``crossover`` reads these.
    ``credit``: the engine may credit the claim; ``bounds`` is then the side its Lean statement pins, derived from the
    quantity its template marks (`sides`: `kinds.KINDS`, derived and checked by Lean; None: uncredited); a "bound" ``terms_kind``
    is UPPER, a "lower" one LOWER; ``conditional_on``: its hypotheses that no use discharges (they fail or are unproved in real
    training) that no `rests` names; ``witness``: the history of its non-vacuity witness (a witness claim's own;
    None: no training history). `tools.formalization_map.conditions` combines them with the `Stated`s it rests on.
    ``lower``: a lower bound of the claim's own, proved on top of its ``bounds`` under the stated premises it names
    (`LowerCredit`): a lower-bound row that reads the claim is credited when it states them all.
    ``settings``: (variable, premise) of a variable of its statements that a premise of ``rests`` fixes (`Stated.pins`),
    marked in the sides statements (`sides.marked`) for Lean's side check to hold fixed.
    ``betas``: the hypotheses on the optimizer betas its Lean statements state (`BetaHypothesis`: the source of
    that Lean text, `beta_hypotheses`); `calculus.check_betas` refuses a group outside them.
    ``discharges``: names of the `Stated` assumptions the claim declares it proves (`Stated.references`); none of
    its `premises`. ``entails``: (parent, child) names of `Stated` assumptions it proves the first implies the second
    (`Stated.entails`).
    """
    name: str
    used_by: str                                     # where the engine uses it
    statement: str                                   # the exact identity, in words
    terms: tuple[tuple[tuple[str, Fraction], ...], ...]
    lean_identity: str
    lean_scaling: str | None = None
    constants: tuple[tuple[str, Fraction], ...] = ()
    parameterized: bool = False  # attainment is uniform in the formal exponent arguments
    unattained: str = ""
    regime: Stated | None = None
    over: str | None = None
    activation: str | None = None                    # executed activation instantiated by an activation-specific claim
    facts: Mapping[str, str] = field(default_factory=dict, hash=False)
    evaluator: Callable[..., Any] | None = None
    term_indices: tuple[int, ...] = ()
    library: str = DEFAULT_LIBRARY
    counts: tuple[str, ...] | None = None
    terms_kind: str | None = None
    power: int = 2
    term_constants: tuple[Fraction | Enclosure, ...] | None = None      # exact (a float is refused)
    identity_under: Stated | None = None
    rests: tuple[Stated | Premise, ...] = ()
    settings: tuple[tuple[str, Stated], ...] = ()
    # (constant, the terms it belongs to): a rule reading the constant reads those terms (`attainment.Symbolic`;
    # undeclared: every term)
    constant_terms: tuple[tuple[str, tuple[int, ...]], ...] = ()
    credit: bool = False
    conditional_on: tuple[str, ...] = ()
    witness: History | None = None
    discharges: tuple[str, ...] = ()
    entails: tuple[tuple[str, str], ...] = ()
    betas: tuple[BetaHypothesis, ...] = ()
    lower: LowerCredit | None = None

    def __post_init__(self):
        arguments = {name for term in self.terms for name, _ in term}
        if self.over is not None and self.over not in arguments:
            raise ValueError(f"claim {self.name}: over={self.over!r} is not one of its exponent arguments")
        if self.counts is None and len(self.terms) > 1:
            raise ValueError(f"claim {self.name}: a claim with several terms declares its counts (possibly none)")
        if len(self.terms) > 1 and self.terms_kind not in TERMS_KINDS:
            raise ValueError(f"claim {self.name}: a claim with several terms declares its terms_kind, one of "
                             f"{TERMS_KINDS} (not {self.terms_kind!r})")
        if self.identity_under is not None and self.terms_kind != "identity":
            raise ValueError(f"claim {self.name}: identity_under needs terms_kind 'identity'")
        if set(self.counts or ()) - arguments:
            raise ValueError(f"claim {self.name}: counts {sorted(set(self.counts) - arguments)} are not exponent arguments")
        if {name for name, _ in self.constant_terms} - {name for name, _ in self.constants}:
            raise ValueError(f"claim {self.name}: constant_terms names constants it does not have")
        if self.term_constants is not None and len(self.term_constants) != len(self.terms):
            raise ValueError(f"claim {self.name}: one term constant per term")
        if any(not isinstance(c, (int, Fraction, Enclosure)) for c in self.term_constants or ()):
            raise TypeError(f"claim {self.name}: term constants are exact rationals or enclosures, not "
                            f"{self.term_constants}")
        if self.terms_kind in TERMS_BOUNDS and not self.credit:
            raise ValueError(f"claim {self.name}: a {self.terms_kind!r} terms_kind is read as a bound: credit it")
        if self.lower is not None and sides.OPEN not in self.lower.lean:
            raise ValueError(f"claim {self.name}: its lower statement marks no quantity, so Lean derives no lower side")
        if self.terms_kind == "lower" and sides.OPEN not in self.lean_identity:
            raise ValueError(f"claim {self.name}: a 'lower' terms_kind needs a marked statement: an unmarked one is upper")
        if circular := sorted(set(self.discharges) & self.premises):
            raise ValueError(f"claim {self.name}: cannot discharge {circular}, a premise of its own reading")

    @property
    def premises(self) -> frozenset[str]:
        """Names of the assumptions its reading rests on: `rests`, `regime`, `identity_under` and what they provably
        entail."""
        out = {r.name for r in self.rests if isinstance(r, Premise)}
        todo = [s for s in (*self.rests, self.regime, self.identity_under) if isinstance(s, Stated)]
        while todo:
            item = todo.pop()
            if item.name not in out:
                out.add(item.name)
                todo += (child for child, _ in item.entails)
        return frozenset(out)

    @property
    def bounds(self) -> Bounds | None:
        """The side Lean derives from the marked statement (`kinds.KINDS`; an unmarked one is upper); None for a claim
        not credited."""
        if not self.credit:
            return None
        if (side := KINDS.get(f"{self.name}_identity", "upper")) == "none":
            raise ValueError(f"claim {self.name}: credited, but its marked statement pins no side")
        return Bounds(side)

    @property
    def one_sided(self) -> bool:
        return self.bounds in (Bounds.UPPER, Bounds.LOWER)

    def exponent(self, **inputs: Mono) -> list[Mono]:
        """The output exponent's terms (their max is the exponent) for the given input exponents."""
        if (state := _USED.get()) is not None:
            state[0].append(self)
        _computed(self)
        self._read_regime(inputs)
        self._read_rests()
        read_log = _READS.get()
        if read_log is not None:
            read_log.append((self, tuple(inputs.items())))
        # not shared while axes are swept (`exponents.swept`: hashing a key would be a refused read)
        if not sweeping() and all(type(m) in (Mono, Envelope) for m in inputs.values()):
            out = list(_reading(_ById(self), tuple((name, exact_key(m)) for name, m in inputs.items())))
        else:
            out = _evaluate(self, inputs)
        if (shift := _SHIFT.get()) is not None:
            out = shift(self, inputs, out)
        if (recorder := _ATTRIBUTION.get()) is not None:
            out = recorder.exponent(self, inputs, tuple(zip(self.term_indices or tuple(range(len(out))), out)))
        return out

    def restricted(self, indices: tuple[int, ...]) -> "Claim":
        """The claim with only the terms at ``indices`` (kept in ``term_indices``)."""
        return _restricted(_ById(self), indices)

    def coef(self, term: int, name: str) -> Fraction:
        _computed(self)
        self._read_regime(None)
        self._read_rests()
        if (recorder := _ATTRIBUTION.get()) is not None:
            recorder.coef(self.name, self.term_indices[term] if self.term_indices else term)
        return dict(self.terms[term]).get(name, ZERO)

    def _read_regime(self, inputs: Mapping[str, Mono] | None) -> None:
        """Log `regime`, gated on the read's ``over`` count; a `coef` read (``inputs`` None) has no count to gate on."""
        if self.regime is None:
            return
        if self.over is not None and inputs is None and _REGIMES.get() is not None:
            raise ValueError(f"claim {self.name}: a coefficient read gives no {self.over!r} to gate its regime on; "
                             "read `exponent`")
        read_under(self.regime, over=None if self.over is None or inputs is None else inputs[self.over])

    def _read_rests(self) -> None:
        """Log the `rests` entries whose premise a read derives (`rests.DERIVED`); every other premise keeps its hand
        sites. Ungated by ``over`` on purpose: a lower-side fixed-count read needs its premises too."""
        if not premises_table.DERIVED:
            return
        derived = [r for r in self.rests if r.name in premises_table.DERIVED]
        if (premise := next((r for r in derived if isinstance(r, Premise) or r.kinds), None)) is not None:
            raise NotImplementedError(f"claim {self.name}: the premise {premise.name!r} is stated where it is used or "
                                      "per op kind, which no read derives yet")
        read_under(*derived)

    def value(self, name: str) -> Fraction:
        _computed(self)
        self._read_rests()
        if (recorder := _ATTRIBUTION.get()) is not None:
            recorder.value(self, name)
        return dict(self.constants)[name]

    def evaluate(self, **inputs: Any) -> Any:
        if self.evaluator is None:
            raise ValueError(f"claim {self.name} has no executable reading")
        result = self.evaluator(dict(self.constants), **inputs)
        _computed(self)
        self._read_rests()
        return result

    @property
    def scaling_theorem(self) -> str:
        return f"{self.name}_scaling_holds"

    def theorems(self) -> list[str]:
        """Names of the Lean theorems that must prove this claim."""
        parts = (["identity"] + (["scaling"] if self.lean_scaling is not None else []) + list(self.facts)
                 + (["lower"] if self.lower is not None else []))
        return [f"{self.name}_{part}_holds" for part in parts]

    def _fill(self, template: str) -> str:
        values = {f"c{i}_{name}": lean_real(coef) for i, term in enumerate(self.terms) for name, coef in term}
        values.update({f"k_{name}": lean_real(v) for name, v in self.constants})
        values.update({f"t{i}": None if isinstance(c, Enclosure) else lean_real(c)    # an enclosure: no Lean value
                       for i, c in enumerate(self.term_constants or ())})
        naturals = ((name, Fraction(v)) for name, v in self.constants)
        values.update({f"n_{name}": str(v.numerator) for name, v in naturals if v.denominator == 1 and v >= 0})

        def sub(match):
            key = match.group(1)
            if key not in values:
                raise KeyError(f"claim {self.name}: no value for placeholder {{{key}}}")
            if values[key] is None:
                raise ValueError(f"claim {self.name}: {{{key}}} is an enclosed irrational, which Lean is not given")
            return values[key]
        return _PLACEHOLDER.sub(sub, template)

    def lean(self) -> str:
        from ..claim_readers import mentions, readers, unresolved     # generated from the engine's source
        read = "".join(f"\n    {title} (generated): {', '.join(found[self.name])}."
                       for title, found in (("Read by", readers()), ("Read into a store the reader loses, by",
                                                                     unresolved()),
                                            ("Mentioned, not read, by", mentions()))
                       if self.name in found)
        out = (f"/-- {self.statement}\n    Used by: {self.used_by}.{read} -/\n"
               f"def {self.name}_identity : Prop :=\n{indent(sides.plain(self._fill(self.lean_identity)))}\n")
        if self.lean_scaling is not None:
            regime = "" if self.regime is None else f"\n    Conditional: {self.regime.statement}"
            out += (f"\n/-- Exponent reading of `{self.name}_identity` (coefficients generated from the engine)."
                    f"{regime} -/\n"
                    f"def {self.name}_scaling : Prop :=\n{indent(self._fill(self.lean_scaling))}\n")
        for fact, template in self.facts.items():
            out += (f"\n/-- Consequence `{fact}` of `{self.name}_identity`, read by the rules. -/\n"
                    f"def {self.name}_{fact} : Prop :=\n{indent(self._fill(template))}\n")
        if self.lower is not None:
            out += (f"\n/-- A lower bound of `{self.name}_identity`'s change, on the premises "
                    f"{', '.join(self.lower.conditions)}. -/\n"
                    f"def {self.name}_lower : Prop :=\n{indent(sides.plain(self._fill(self.lower.lean)))}\n")
        return out

    def lean_sides(self) -> str:
        """The marked forms (`sides.marked`) of its identity and lower bound that mark a quantity, as Lean defs."""
        forms = (("identity", self.lean_identity), *((("lower", self.lower.lean),) if self.lower else ()))
        pinned = tuple((variable, premise.name) for variable, premise in self.settings)
        return "".join(f"\n/-- `{self.name}_{part}` with the quantity its reading is about marked. -/\n"
                       f"def {self.name}_{part}_sides : Prop :=\n{indent(sides.marked(self._fill(text), pinned))}\n"
                       for part, text in forms if sides.OPEN in text)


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


def lean_q(x: Fraction) -> str:
    x = Fraction(x)
    s = str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    return f"({s})" if x < 0 or x.denominator != 1 else s


def indent(text: str) -> str:
    return "\n".join("  " + line if line else line for line in text.strip("\n").splitlines())

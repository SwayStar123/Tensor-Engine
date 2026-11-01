"""The `Claim` record and its rendering to Lean (shared by every area module)."""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Mapping

from ..assumptions import Stated
from ..exponents import Mono

F = Fraction

PROBABILITY = """∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]"""

# placeholders filled in from the claim: {c<term>_<input>} (exponent coefficients), {k_<name>} (constants)
_PLACEHOLDER = re.compile(r"\{((?:c\d+|k)_[A-Za-z0-9_]+)\}")


_USED: ContextVar[list | None] = ContextVar("claims_used", default=None)
_TERMS_USED: ContextVar[list | None] = ContextVar("claim_terms_used", default=None)
_REGIMES: ContextVar[list | None] = ContextVar("regimes_read", default=None)
_GRADIENT_OF: ContextVar[int | None] = ContextVar("gradient_of", default=None)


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
def claim_terms_used():
    """Record the claim terms read inside the block: (claim, ((term index, evaluated output or None), ...))."""
    log: list = []
    token = _TERMS_USED.set(log)
    try:
        yield log
    finally:
        _TERMS_USED.reset(token)


@contextmanager
def regimes_read():
    """The regimes the readings evaluated inside the block rest on, in order, as (input index, regime): each read
    claim's `Claim.regime` and those a rule declares for a reading of its own (`read_under`); the index is the input
    whose gradient a backward rule was computing (`gradient_of`), None for a reading every input's gradient shares."""
    log: list = []
    token = _REGIMES.set(log)
    try:
        yield log
    finally:
        _REGIMES.reset(token)


@contextmanager
def gradient_of(index: int):
    """The readings inside compute the gradient of the op's input ``index`` (`regimes_read`)."""
    token = _GRADIENT_OF.set(index)
    try:
        yield
    finally:
        _GRADIENT_OF.reset(token)


def read_under(*regimes: Stated) -> None:
    """Declare the regimes a reading without a claim of its own rests on (`regimes_read`)."""
    log = _REGIMES.get()
    if log is not None:
        log.extend((_GRADIENT_OF.get(), regime) for regime in regimes)


PROBABILITY_WEIGHTS = "probability_weights"   # a claim about averaged inputs, stated for weights summing to 1 (`primitives.base.Averaging`)


@dataclass(frozen=True)
class Claim:
    """One exact finite-size identity the engine uses, with its exponent reading.

    ``terms``: the output's scale exponent is the max over terms of sum coef * input exponent (empty for
    claims without an exponent reading, e.g. a deterministic algebraic identity used as a constant).
    ``constants``: named exact constants the rule reads (``value``), filled into the Lean statements as
    ``{k_<name>}``.
    ``lean_identity``: Lean Prop, the exact identity; ``lean_scaling``: Lean Prop, its exponent reading
    (``{c<i>_<input>}`` placeholders), or None if the claim has none.
    ``unattained``: why the exponent reading, an upper bound, is not attained in the configurations the engine builds
    (empty: attained, as far as a conformance check measured). The solver's desiderata are lower bounds, so a rule that
    reads an unattained claim supports none (`solve._build`).
    ``regime``: the condition under which the exponent reading describes the executed op; a
    `Stated` assumption shared with the rule, written into the scaling doc comment and logged on every read
    (`regimes_read`).
    ``facts``: named exact consequences that non-exponent rules consume (``"<fact>" in claim.facts``): fact -> Lean
    Prop template, generated as ``<name>_<fact>`` and proved as a corollary of ``<name>_identity_holds``.
    ``evaluator``: optional executable reading whose exact constants come from ``constants``.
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
    activation: str | None = None                    # executed activation instantiated by an activation-specific claim
    facts: Mapping[str, str] = field(default_factory=dict, hash=False)
    evaluator: Callable[..., Any] | None = None
    term_indices: tuple[int, ...] = ()

    def exponent(self, **inputs: Mono) -> list[Mono]:
        """The output exponent's terms (their max is the exponent) for the given input exponents."""
        log = _USED.get()
        if log is not None:
            log.append(self)
        self._read_regime()
        out = []
        for term in self.terms:
            m = Mono()
            for name, coef in term:
                if coef:
                    m = m + inputs[name] * coef
            out.append(m)
        term_log = _TERMS_USED.get()
        if term_log is not None:
            indices = self.term_indices or tuple(range(len(out)))
            term_log.append((self.name, tuple(zip(indices, out))))
        return out

    def coef(self, term: int, name: str) -> Fraction:
        self._read_regime()
        term_log = _TERMS_USED.get()
        if term_log is not None:
            index = self.term_indices[term] if self.term_indices else term
            term_log.append((self.name, ((index, None),)))    # a read with no evaluated output
        return dict(self.terms[term]).get(name, Fraction(0))

    def _read_regime(self) -> None:
        if self.regime is not None:
            read_under(self.regime)

    def value(self, name: str) -> Fraction:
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
            regime = "" if self.regime is None else f"\n    Conditional: {self.regime.statement}"
            out += (f"\n/-- Exponent reading of `{self.name}_identity` (coefficients generated from the engine)."
                    f"{regime} -/\n"
                    f"def {self.name}_scaling : Prop :=\n{indent(self._fill(self.lean_scaling))}\n")
        for fact, template in self.facts.items():
            out += (f"\n/-- Consequence `{fact}` of `{self.name}_identity`, read by the rules. -/\n"
                    f"def {self.name}_{fact} : Prop :=\n{indent(self._fill(template))}\n")
        return out


def claim_exports(namespace: dict[str, object]) -> list[str]:
    """Names bound to claims in an area module."""
    return [name for name, value in namespace.items() if isinstance(value, Claim)]


def lean_real(q: Fraction) -> str:
    q = Fraction(q)
    return f"({q.numerator} : ℝ)" if q.denominator == 1 else f"(({q.numerator} : ℝ) / {q.denominator})"


def indent(text: str) -> str:
    return "\n".join("  " + line if line else line for line in text.strip("\n").splitlines())

"""The `Claim` record and its rendering to Lean (shared by every area module)."""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction

from ..assumptions import Stated
from ..exponents import Mono

F = Fraction

PROBABILITY = """∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]"""

# placeholders filled in from the claim: {c<term>_<input>} (exponent coefficients), {k_<name>} (constants)
_PLACEHOLDER = re.compile(r"\{((?:c\d+|k)_[A-Za-z0-9_]+)\}")


_USED: ContextVar[list | None] = ContextVar("claims_used", default=None)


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


@dataclass(frozen=True)
class Claim:
    """One exact finite-size identity the engine uses, with its exponent reading.

    ``terms``: the output's scale exponent is the max over terms of sum coef * input exponent (empty for
    claims without an exponent reading, e.g. a deterministic algebraic identity used as a constant).
    ``constants``: named exact constants the rule reads (``value``), filled into the Lean statements as
    ``{k_<name>}``.
    ``lean_identity``: Lean Prop, the exact identity; ``lean_scaling``: Lean Prop, its exponent reading
    (``{c<i>_<input>}`` placeholders), or None if the claim has none.
    ``term_witnesses`` records reproducible lower-bound configurations by term. A rule may instead read a term as an
    upper bound with ``upper_bound`` when its input is known to lie in a null configuration.
    ``regime``: the condition under which the exponent reading describes the executed op; a
    `Stated` assumption shared with the rule and written into the scaling doc comment.
    """
    name: str
    used_by: str                                     # where the engine uses it
    statement: str                                   # the exact identity, in words
    terms: tuple[tuple[tuple[str, Fraction], ...], ...]
    lean_identity: str
    lean_scaling: str | None = None
    constants: tuple[tuple[str, Fraction], ...] = ()
    term_witnesses: tuple[tuple[int, str], ...] = ()
    witness_required: tuple[int, ...] = ()
    regime: Stated | None = None

    def __post_init__(self) -> None:
        indices = [index for index, _ in self.term_witnesses]
        if len(indices) != len(set(indices)):
            raise ValueError(f"claim {self.name}: duplicate term witness index")
        if any(index < 0 or index >= len(self.terms) for index in indices):
            raise ValueError(f"claim {self.name}: term witness index out of range")
        if any(not description.strip() for _, description in self.term_witnesses):
            raise ValueError(f"claim {self.name}: term witness needs a description")
        if len(self.witness_required) != len(set(self.witness_required)) or any(
                index < 0 or index >= len(self.terms) for index in self.witness_required):
            raise ValueError(f"claim {self.name}: invalid required witness indices {self.witness_required}")

    def _record(self, indices: tuple[int, ...]) -> None:
        witnesses = dict(self.term_witnesses)
        missing = [index for index in indices if index in self.witness_required and index not in witnesses]
        reason = "" if not missing else f"claim {self.name} has no audited witness for terms {missing}"
        log = _USED.get()
        if log is not None:
            log.append((self, indices, reason))

    def exponent(self, **inputs: Mono) -> list[Mono]:
        """The output exponent's terms (their max is the exponent) for the given input exponents."""
        indices = tuple(range(len(self.terms)))
        self._record(indices)
        return self._exponent(indices, inputs)

    def exponent_terms(self, indices: tuple[int, ...], **inputs: Mono) -> list[Mono]:
        """Read selected terms and record exactly which lower bounds the caller relies on."""
        if len(indices) != len(set(indices)):
            raise ValueError(f"claim {self.name}: duplicate term selection {indices}")
        if not indices or any(i < 0 or i >= len(self.terms) for i in indices):
            raise ValueError(f"claim {self.name}: invalid term selection {indices}")
        self._record(indices)
        return self._exponent(indices, inputs)

    def upper_bound(self, indices: tuple[int, ...], reason: str, **inputs: Mono) -> list[Mono]:
        """Read selected terms without claiming their lower bound in this input configuration."""
        if not reason:
            raise ValueError(f"claim {self.name}: an upper-bound reading needs a reason")
        if not indices or any(i < 0 or i >= len(self.terms) for i in indices):
            raise ValueError(f"claim {self.name}: invalid term selection {indices}")
        log = _USED.get()
        if log is not None:
            log.append((self, indices, reason))
        return self._exponent(indices, inputs)

    def _exponent(self, indices, inputs) -> list[Mono]:
        out = []
        for i in indices:
            term = self.terms[i]
            m = Mono()
            for name, coef in term:
                # a unit coefficient adds the input as is and a zero one drops it, so inputs that only
                # support addition (an `Envelope`, a min / max of monomials) pass through such terms
                if coef == 0:
                    continue
                m = m + (inputs[name] if coef == 1 else inputs[name] * coef)
            out.append(m)
        return out

    def coef(self, term: int, name: str) -> Fraction:
        return dict(self.terms[term]).get(name, Fraction(0))

    def value(self, name: str) -> Fraction:
        return dict(self.constants)[name]

    def theorems(self) -> list[str]:
        """Names of the Lean theorems that must prove this claim."""
        parts = ["identity"] + (["scaling"] if self.lean_scaling is not None else [])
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
        return out


def lean_real(q: Fraction) -> str:
    q = Fraction(q)
    return f"({q.numerator} : ℝ)" if q.denominator == 1 else f"(({q.numerator} : ℝ) / {q.denominator})"


def indent(text: str) -> str:
    return "\n".join("  " + line if line else line for line in text.strip("\n").splitlines())

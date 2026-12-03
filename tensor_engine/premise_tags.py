"""Premise tags: in a shadow build (`tagged_solve`), each forward or change reading of a quantity a premise sizes is
shifted by a pair of formal axes per key (the op, the reading's inputs and part), so every LP row carries its exact shift
coefficient; one reading's value may reach several terms (an update's action on x and its grown part's on dx), which
`tagged_solve` lets fail apart, a tag per row. Outside a `tagging` block every call here is the identity."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

from .exponents import Affine, Mono, Scale, renamed

# a phase whose readings stay untagged: in a build they feed only zero patterns and claim typing
# (`solve.unattained_paths`), elsewhere the gradients, which no released form reads (`parameterization._solve_form`
# refuses one that does): sound only so
STRUCTURAL = "backward"


@dataclass(frozen=True)
class Failure:
    """What a reading's quantity does where one of ``premises`` fails while ``given`` holds, acting on its use's tested
    input (`on_tested_input`): it stays within [``low``, ``high``] (None: unbounded, so the tag has no contract)."""
    premises: tuple[str, ...]
    low: Scale | None = None
    high: Scale | None = None
    given: tuple[str, ...] = ()


@dataclass(frozen=True)
class Reading:
    """A tagged quantity: its failure, its nominal terms (their max is the quantity) and the op it is read at."""
    failure: Failure
    terms: tuple[Scale, ...]
    op: str


@dataclass
class Tagging:
    """A shadow build's tags. ``axes``: by quantity key its tag (first pass: None, keys only collected); ``claims``: the
    names of the claims whose every reading must be a tagged one (`observe`)."""
    claims: frozenset[str]
    axes: dict | None = None
    readings: dict = field(default_factory=dict)     # tag -> `Reading`
    keys: list = field(default_factory=list)         # the quantities' keys the first pass read, in order
    observed: int = 0       # readings of ``claims``
    passed: int = 0         # readings through `read`
    stray: list[str] = field(default_factory=list)  # readings at no rule call, or of a key the first pass missed


_TAGGING: ContextVar[Tagging | None] = ContextVar("premise_tagging", default=None)
_USE: ContextVar[tuple[str, str] | None] = ContextVar("premise_use", default=None)


@contextmanager
def tagging(claims: frozenset[str], axes: dict | None = None) -> Iterator[Tagging]:
    found = Tagging(claims, axes)
    token = _TAGGING.set(found)
    try:
        yield found
    finally:
        _TAGGING.reset(token)


def active() -> bool:
    """Whether a `tagging` block is open: its readings must run to be tagged and counted (`rule_memo._live`)."""
    return _TAGGING.get() is not None


def phase(name: str) -> Callable:
    """A rule entry point (its first argument the op) whose readings are made at that op in phase ``name``."""
    def decorate(fn):
        @wraps(fn)
        def run(op, *args, **kwargs):
            if _TAGGING.get() is None:
                return fn(op, *args, **kwargs)
            token = _USE.set((op.output.name, name))
            try:
                return fn(op, *args, **kwargs)
            finally:
                _USE.reset(token)
        return run
    return decorate


def observe(claim) -> None:
    """A computing reading of ``claim`` (`Claim.exponent`)."""
    found = _TAGGING.get()
    if found is not None and claim.name in found.claims:
        found.observed += 1


def axis_pair(tag: str) -> tuple[str, str]:
    return f"{tag}+", f"{tag}-"


TESTED = " on its tested input"     # a tag's variant where its quantity acts on the use's tested input (`on_tested_input`)


def on_tested_input(terms: list) -> list:
    """``terms``, a reading marked as acting on its use's tested input (`rulelang.OnTestedInput`), with the tags of the
    running use's own readings moved to their `TESTED` variant, the only use a reading's contract covers (the tested
    use's noncancellation bounds it; nothing bounds the same gain acting on a change, or anything else, from below)."""
    found, use = _TAGGING.get(), _USE.get()
    if found is None or found.axes is None or use is None:
        return terms
    names = {axis: variant for key, tag in found.axes.items() if (key[0], key[-1]) == use
             for axis, variant in zip(axis_pair(tag), axis_pair(tag + TESTED))}

    def moved(term):
        if isinstance(term, Affine):
            return Affine(renamed(term.const, names), term.coeffs)
        return renamed(term, names)
    return list(map(moved, terms))


def read(key: tuple, terms: list, failure: Failure) -> list:
    """``terms`` (a reading of the quantity ``key`` names at the running op) shifted by its tag's formal axes."""
    found = _TAGGING.get()
    if found is None:
        return terms
    found.passed += 1
    use = _USE.get()
    if use is None:
        found.stray.append(f"{key[0]} read at no rule call")
        return terms
    if use[1] == STRUCTURAL:
        return terms
    full = (use[0], *key, use[1])
    if found.axes is None:
        if full not in found.keys:
            found.keys.append(full)
        return terms
    tag = found.axes.get(full)
    if tag is None:
        found.stray.append(f"{key[0]} at {use[0]}: a reading the key pass did not make")
        return terms
    found.readings[tag] = Reading(failure, tuple(terms), use[0])
    up, down = axis_pair(tag)
    shift = Mono.of(**{up: 1, down: -1})
    return [term + shift for term in terms]

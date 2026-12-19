"""Occurrences in the executed term and ordered pullback. A box is not a use count.

Before integration the transport is injected. Only a count/Gram witness at the
actual use can turn a box into an Accumulation. None never denotes zero.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from .. import core
from ..assumptions import TRAINED_GAIN_READING, Stated
from ..errors import DerivationError
from ..exponents import Mono
from ..graph import Op
from ..primitives import of
from ..primitives.base import Accumulation, UndeclaredSums
from . import reads, term
from .memo import term_for

Ask = Callable[[str], str]


@dataclass(frozen=True)
class Site:
    node: int
    edge: int | None               # None forward; otherwise send ordinal, not an input index
    target: int | None
    kernel: str
    over: tuple[term.Label, ...]


@dataclass(frozen=True)
class Gram:
    """D/claim interface: uniform within each free slice and use, zeros excluded.
    Every active member has R coherent peers including itself, otherwise orthogonal.
    The witness covers this direction's actual summands, not the aggregate gradient.
    """
    active: Mono
    repeats: Mono
    premises: tuple[Stated, ...]


@dataclass(frozen=True)
class Lead:
    """One source and ray. A vanishing coefficient does NOT license exact zero."""
    power: Fraction
    coefficient: Fraction

    def wire(self):
        return f"{core._fraction(self.power)} {core._fraction(self.coefficient)}"


def _program(op, task):
    definition = term_for(of(op), op)
    if definition is None:
        return None
    wire, labels = reads.valued(op, definition, f"gain.sites {task}")
    return wire, labels, definition


_KERNELS = {"p": "product", "s": "sum", "m": "mean", "x": "scatter", "d": "partial",
            "w": "winners", "b": "broadcast"}


def _decode(reply, labels, size):
    try:
        rows = reply.split()
        result = []
        for n, row in zip(range(size), rows, strict=True):
            for i, record in enumerate(row.split("/")):
                if i == 0 and record == "-":
                    continue
                tag, axes = record.split(":")
                ids = tuple(map(int, axes.split(","))) if axes else ()
                target = int(tag[1:]) if i else None
                if (not i and tag not in ("p", "m", "s") or i and (not 0 <= target < n or tag[0] not in "pdxbw")
                        or any(j < 0 for j in ids)):
                    raise core.CoreError("invalid gain.sites edge")
                result.append(Site(n, i - 1 if i else None, target, _KERNELS[tag[0]], tuple(labels[j] for j in ids)))
        return tuple(result)
    except (ValueError, KeyError, IndexError) as error:
        raise core.CoreError("invalid gain.sites trace") from error


def sites(op: Op, ask: Ask) -> tuple[Site, ...]:
    """Full boxes, even singleton sends, in instruction/edge order; before pruning unused gradients."""
    if not core.available():
        raise UndeclaredSums(f"{op.output.name}: {core.UNAVAILABLE.name}")
    program = _program(op, "sites")
    if program is None or (reply := ask(program[0])) == "?":
        raise UndeclaredSums(f"{op.output.name}: unsupported accumulation program")
    size = len(term.walk(program[2].out))
    return _decode(reply, program[1], size)


def _gain(law: Gram, ask: Ask):
    axes = sorted(law.active.axes | law.repeats.axes)
    pairs = [f"{core._fraction(law.active.get(a))} {core._fraction(law.repeats.get(a))}" for a in axes]
    reply = ask(" ".join(["gain.sites gain", str(len(axes)), *pairs]))
    if reply == "?":
        raise UndeclaredSums("unsupported accumulation law")
    try:
        powers = map(Fraction, reply.split(",") if reply else ())
        return Mono.from_dict(dict(zip(axes, powers, strict=True)))
    except (ValueError, ZeroDivisionError) as error:
        raise core.CoreError("invalid gain.sites power") from error


def sum_rule(op: Op, d, ask: Ask, witness: Callable[[Op, object, Site], Gram | None]) -> tuple[Accumulation, ...]:
    """Conditional precision reading. Require evidence for every nontrivial box, including inner adjoints."""
    found = []
    for site in sites(op, ask):
        if not site.over:
            continue
        law = witness(op, d, site)
        what = f"{site.kernel} {site.node}" + ("" if site.edge is None else f" send {site.edge}")
        if law is None or not law.premises:
            raise UndeclaredSums(f"{op.output.name} {what}: missing per-use count and coherence evidence")
        stated = tuple(dict.fromkeys((*law.premises, TRAINED_GAIN_READING)))
        found.append(Accumulation(what, law.active, _gain(law, ask), stated, forward=site.edge is None))
    return tuple(found)


def own(op: Op, inputs: tuple[Lead, ...], factor: Lead, ask: Ask) -> Lead | None:
    """A simultaneous source perturbation. For a finite difference supply all powers zero."""
    if not core.available() or (program := _program(op, "own")) is None:
        return None
    reply = ask(" ".join([program[0], str(len(inputs)), *(x.wire() for x in inputs), factor.wire()]))
    if reply == "?":
        return None
    try:
        p, q, a, b = map(int, reply.split())
        return Lead(Fraction(p, q), Fraction(a, b))
    except (ValueError, ZeroDivisionError) as error:
        raise core.CoreError("invalid gain.sites lead") from error


def require_own(op: Op, inputs: tuple[Lead, ...], factor: Lead, ask: Ask) -> Lead:
    answer = own(op, inputs, factor, ask)
    if answer is None:
        reason = "unsupported own path" if core.available() else core.UNAVAILABLE.name
        raise DerivationError(f"{op.output.name}: {reason}")
    return answer


@dataclass(frozen=True)
class CopyResponse:
    """Coefficient = executed factor times the held input's signed sum over these labels.
    Requires a held operand and an identical additive response in every member.
    """
    held: int
    over: tuple[term.Label, ...]


def copy_response(op: Op, port: int, ask: Ask) -> CopyResponse | None:
    if not core.available() or (program := _program(op, "mix")) is None:
        return None
    reply = ask(f"{program[0]} {port}")
    if reply == "?":
        return None
    try:
        index, over = reply.split(":")
        return CopyResponse(int(index), tuple(program[1][int(j)] for j in over.split(",") if j))
    except (ValueError, IndexError) as error:
        raise core.CoreError("invalid gain.sites copy response") from error


@dataclass(frozen=True)
class Members:
    """D's finite exposure witness: each parameter row's active selected terms,
    each annotated with its coherence class size (including itself).
    """
    trained: bool
    rows: tuple[tuple[int, ...], ...]


def selected_count(op: Op, ask: Ask, evidence: Callable[[Op], Members | None]) -> int:
    """One use's uniform independent selected count, not a certificate of a growth law."""
    if not core.available():
        raise UndeclaredSums(f"{op.output.name}: {core.UNAVAILABLE.name}")
    members = evidence(op)
    if members is None:
        raise UndeclaredSums(f"{op.output.name}: missing per-row exposure evidence")
    rows = [" ".join([str(len(xs)), *map(str, xs)]) for xs in members.rows]
    reply = ask(" ".join(["gain.sites exposure", str(int(members.trained)), str(len(rows)), *rows]))
    if reply == "?":
        raise UndeclaredSums(f"{op.output.name}: no uniform independent trained exposure")
    try:
        return int(reply)
    except ValueError as error:
        raise core.CoreError("invalid gain.sites count") from error


@dataclass(frozen=True)
class Loop:
    """One additive step. Declared memory, depth and effective horizon are
    separate observations, not a proof of a decay law or of a carry map.
    """
    state: int
    step: int
    output: int | None
    carry: int
    write: int
    depth: Mono | None
    memory: Mono | None
    effective: Mono | None
    body: tuple[Site, ...]


def loop(op: Op, ask: Ask) -> Loop | None:
    if not core.available() or (program := _program(op, "loop")) is None:
        return None
    wire, labels, definition = program
    reply = ask(wire)
    if reply == "?":
        return None
    try:
        header, rows = reply.split("|")
        s, n, y, a, b = header.split()
        out = definition.out
        return Loop(int(s), int(n), None if y == "-" else int(y), int(a), int(b),
                    getattr(out, "count", None), getattr(out, "memory", None), definition.coherence,
                    _decode(rows, labels, len(term.walk(out))))
    except ValueError as error:
        raise core.CoreError("invalid gain.sites loop") from error

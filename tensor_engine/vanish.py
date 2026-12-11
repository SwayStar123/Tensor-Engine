"""Certified zero sets on [-8, 8] of a straight-line `Program`'s slot, by the verified core's checker
(`Core/Vanish.lean`, soundness `vanish_none`, `vanish_simple`): `NONE` (no zero there), `SIMPLE` (its only zero a
simple one at 0) or `UNDECIDED`. Python only chooses the cells: it refines those the core left undecided."""
from __future__ import annotations

from functools import lru_cache

from . import core
from .activations import ACTIVATIONS
from .gauss_quad import Program

NONE, SIMPLE, UNDECIDED = "none", "simple", "undecided"
LEVEL = 4               # first cells 2^-(LEVEL - 1) wide, the one straddling 0 [-1, 1]·2^-LEVEL
MAX_LEVEL = 16          # finest cells 2^-MAX_LEVEL wide
MAX_OPEN = 256          # work cap: more undecided cells than this are not refined (a zero interval keeps them)


def _reply(instructions: tuple[str, ...], slot: int, level: int, points: list[int]) -> tuple[str, list[int]]:
    """The core's verdict over the cells [n_i, n_(i+1)]·2^-level and the left ends of those it left undecided."""
    text = " ".join(["vanish", str(len(instructions)), *instructions, str(slot), str(level), str(len(points)),
                     *map(str, points)])
    status, _, answer = core.request(text).partition(" ")
    if status != "ok":
        raise core.CoreError(f"vanish: {answer}")
    verdict, *opened = answer.split()
    return verdict, [int(a) for a in opened]


@core.verified(lambda instructions, slot: UNDECIDED)
@lru_cache(maxsize=256)
def zero_set(instructions: tuple[str, ...], slot: int) -> str:
    """The certified verdict on slot ``slot``'s zeros on [-8, 8]: undecided cells are halved (the one straddling 0
    shrunk to its middle half, so 0 is never a cell end; also where every cell passed but the point evaluation at 0
    did not) until decided, `MAX_LEVEL` or `MAX_OPEN`."""
    level, points = LEVEL, list(range(-(8 << LEVEL) - 1, (8 << LEVEL) + 2, 2))
    while True:
        verdict, opened = _reply(instructions, slot, level, points)
        if verdict != UNDECIDED or level == MAX_LEVEL or len(opened) > MAX_OPEN:
            return verdict
        opened = opened or [a for a, b in zip(points, points[1:]) if a < 0 < b]
        right = dict(zip(points, points[1:]))
        split = set()
        for a in opened:
            b = right[a]
            split |= {a, b} if a < 0 < b else {a + b}
        points, level = sorted({2 * n for n in points} | split), level + 1


def act_zero_set(fn: str) -> str:
    """`zero_set` of registry activation ``fn``'s program (`Activation.program`); `UNDECIDED` without one."""
    program = ACTIVATIONS[fn].program
    if program is None:
        return UNDECIDED
    b = Program()
    out = program(b, b.var())
    return zero_set(tuple(b.instructions), out)

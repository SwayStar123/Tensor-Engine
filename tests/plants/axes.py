"""Plants of AX's shadow (`tensor_engine.axes`): the core reply guard and the typed program's check against execution.
Its binding rows' `Unbound` refusals decide no extent: a node AX does not bind is opaque and counted unproved."""
from __future__ import annotations

from unittest import mock

from tensor_engine import axes, core
from tests.plants import Plant
from tests.test_axes import _shadowed

_NO_ROW = "an op AX does not bind: `AxisProg.record` makes it opaque, counted unproved, so it claims no extent"
NOT_CHECKS = {f"tensor_engine.axes:{name}": _NO_ROW for name in (
    "AxisProg.bind", "AxisProg.conv", "AxisProg.entrywise", "AxisProg.getitem", "AxisProg.module",
    "AxisProg.placeholder", "AxisProg.pool", "AxisProg.rank", "AxisProg.scalar", "_arange", "_matmul", "_pad",
    "_reduce", "_repeat", "_repeat_interleave", "_squeeze")} | {
    "tensor_engine.axes:_lowered": "the shipped extent as tokens, `?` where it has none: compare counts it unproved",
    "tensor_engine.axes:_lowered.<locals>.low": "`_lowered`'s recursion; its refusal becomes `?`",
}


def _typed(planted: bool) -> tuple:
    """What `AxisProg.check` returned on `Heads`' trace, its transpose row wrong if ``planted``."""
    returned, real = [], axes.AxisProg.check

    def spy(prog):
        returned.append(real(prog))
        return returned[-1]
    with mock.patch.object(axes.AxisProg, "check", spy):
        _shadowed(planted)
    return returned[-1]


def _unchecked(typed: tuple) -> bool:
    """Whether a typed node's extent differs from execution at a build."""
    return any(not checked for slots in typed[0].values() if isinstance(slots, list) for *_, checked in slots)


PLANTS = {
    "tensor_engine.axes:ask": Plant(lambda: axes.ask("axes.eqv"), lambda: axes.ask("axes.eqv 1 1 0 0 c 1 c 1"),
                                    raises=core.CoreError, core=True),
    "tensor_engine.axes:AxisProg.check": Plant(lambda: _typed(True), lambda: _typed(False), fired=_unchecked,
                                               silent=lambda typed: not _unchecked(typed), core=True),
}

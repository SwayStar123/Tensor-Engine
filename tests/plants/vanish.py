"""Planted faults of the certified zero sets' refusal (`tensor_engine.vanish`)."""
from __future__ import annotations

from tensor_engine import vanish
from tests.plants import Plant


def _reply(slot: int):
    """The core's reply on tanh(var), ``slot`` the argument tanh reads (past the program: malformed, refused)."""
    edge = (8 << vanish.LEVEL) + 1
    return vanish._reply(("x", f"tanh {slot}"), 1, vanish.LEVEL, [-edge, -1, 1, edge])


PLANTS = {
    "tensor_engine.vanish:_reply": Plant(lambda: _reply(5), lambda: _reply(0), raises=vanish.core.CoreError,
                                         core=True),
}

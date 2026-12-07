"""Plants of the verified core's draw decisions (`tensor_engine.draws`): each run in the core on a lineage that must
not be certified (a source shared along the axis, a read along it, a common source, the op's own draw) and on its clean
counterpart; the request guard on stand-in replies."""
from __future__ import annotations

from unittest import mock

from tensor_engine import core, draws, lineage
from tensor_engine.exponents import Mono
from tensor_engine.graph import Dim, Op, Param, Tensor
from tensor_engine.provenance import InitProvenance
from tests.plants import Plant

WIDE = Dim("d", Mono.of(width=1), 8)
OWN = lineage.source("W", (WIDE,))
BROADCAST = lineage.copied(lineage.source("b", ()), (None,))
T, U = Tensor("t", (WIDE,)), Tensor("u", (WIDE,))


def _out(**reads) -> InitProvenance:
    return InitProvenance(lineage=reads)


def _fresh(read: dict) -> bool:
    return draws.fresh(Op("add", (T,), U, param=Param("W", (WIDE,))), _out(t=read))


def _asked(reply: str) -> bool:
    """`_ask` on a stand-in reply, kept out of its cache before and after."""
    draws._ask.cache_clear()
    try:
        with mock.patch.object(core, "request", return_value=reply):
            return draws._ask("draws.fresh 0 0 0")
    finally:
        draws._ask.cache_clear()


PLANTS = {
    "tensor_engine.draws:distinct": Plant(lambda: draws.distinct(T, [0], _out(t=BROADCAST)),
                                          lambda: draws.distinct(T, [0], _out(t=OWN))),
    "tensor_engine.draws:copies": Plant(lambda: draws.copies(T, [0], _out(t=OWN)),
                                        lambda: draws.copies(T, [0], _out(t=BROADCAST))),
    "tensor_engine.draws:disjoint": Plant(lambda: draws.disjoint(T, U, _out(t=OWN, u=OWN)),
                                          lambda: draws.disjoint(T, U, _out(t=OWN, u=BROADCAST))),
    "tensor_engine.draws:fresh": Plant(lambda: _fresh(OWN), lambda: _fresh(BROADCAST)),
    "tensor_engine.draws:_ask": Plant(lambda: _asked("error a malformed piece"), lambda: _asked("ok true"),
                                      raises=core.CoreError),
}

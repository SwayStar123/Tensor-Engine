"""Planted faults for the routed members' crossovers (`crossover.composed`, `primitives.route.coherence_offset`)."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from unittest import mock

from tensor_engine import validate
from tensor_engine.claims.routing import ROUTED_EFFECTIVE_POSITIONS
from tensor_engine.claims.updates import SIGN_UPDATE_COHERENCE
from tensor_engine.crossover import BaseCount, composed
from tensor_engine.exponents import Mono
from tensor_engine.graph import DerivationError
from tensor_engine.primitives.route import MOE_BASE, coherence_offset, moe_block

from . import Plant, guards

_EXPERTS = Mono.of(experts=1)
_WIDTH = Mono.of(width=1)
_COUNTS = (BaseCount("fan_in", "fan-in", _WIDTH, 32), BaseCount("positions", "uses", Mono(), 64, bound=True),
           BaseCount("top", "selected", Mono(), 2), BaseCount("members", "members", _EXPERTS, 8))


def _composed(inner):
    return ("W", "delta", SIGN_UPDATE_COHERENCE, {"fan_in": _WIDTH}, "positions", inner,
            {"positions": Mono(), "top": Mono(), "members": _EXPERTS}, _COUNTS)


def _offset(ff: int):
    """The routed MoE block's offset along experts at d_model 32: members of fan-ins 32 and ``ff``."""
    return coherence_offset(moe_block("sqrt_softplus"), {"base": {**MOE_BASE, "ff": ff}, "batch": 2, "seq": 16},
                            "experts")


def _uncounted():
    """The offset where the measurement records no use count, so no member's positions are known."""
    real = validate.at_measurement

    def bare(*args, **kwargs):
        graph = real(*args, **kwargs)
        graph.base_uses.clear()
        return graph
    with mock.patch.object(validate, "at_measurement", bare):
        return _offset(32)


PLANTS = {
    # a composed argument is a count: neither a power-2 value nor a non-identity term is one
    "tensor_engine.crossover:composed": guards(composed, _composed(ROUTED_EFFECTIVE_POSITIONS), (
        _composed(replace(ROUTED_EFFECTIVE_POSITIONS, power=Fraction(2))),
        _composed(replace(ROUTED_EFFECTIVE_POSITIONS, terms_kind="alternatives")))),
    "tensor_engine.primitives.route:coherence_offset": (
        Plant(lambda: _offset(128), lambda: _offset(32), raises=DerivationError),     # the members' fan-ins differ
        Plant(_uncounted, lambda: _offset(32), raises=DerivationError)),
}

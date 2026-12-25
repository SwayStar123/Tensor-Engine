"""Planted faults of the bound types' guards (`bound_types`, `desiderata`), the attainment reader's upper-only reading
and slot parse, the typing of upper-only rows, and the consumer-sum witness."""
from __future__ import annotations

import sys
from functools import cache

from tensor_engine import ADAM, Assumptions, derive_for
from tensor_engine.assumptions import NONCANCELLING_CHANGE_TERMS
from tensor_engine.bound_types import Divisors, Lowered, lower
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.attainment import InitStructure, Unattained, _in_slot
from tensor_engine.claims.positivity import Typed, type_upper_only
from tensor_engine.desiderata import Desideratum
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Affine, Mono
from tensor_engine.model_zoo.models import hourglass, mlp, prenorm_mlp_stack, two_heads
from tensor_engine.onset import zero_at_init
from tests.plants import Plant, guards

WIDTH = Affine(Mono.of(width=1))
WITNESS = lower([WIDTH], "x read")
UPPER_ONLY = ONE + Mono.of(**{"?upper0": 1})       # `bound_types.UPPER_MARK`-tagged: an upper-only term


def _stored(value):
    Divisors()["x"] = value


def _desideratum(**fields):
    return Desideratum(**{"family": "non_lazy", "alternatives": (-WIDTH,), "why": "x read", "witness": WITNESS,
                          "form": lambda term: (-term,), **fields})


@cache
def _mlp_upper():
    """The MLP's first linear use and the reader of its claims' upper-only terms."""
    g = mlp()
    structure = InitStructure(g, *zero_at_init(g, set()), Assumptions())
    return g.ops[0], Unattained(g, lambda: structure)


def _upper(claim: str, direction: str):
    op, reader = _mlp_upper()
    return reader.upper(CLAIMS[claim], op, direction)


def _typed(claim: str):
    """`type_upper_only` of one `Typed` row of ``claim``."""
    row = Typed(NONCANCELLING_CHANGE_TERMS, "product terms of a change can cancel (ties)")
    return type_upper_only({("linear", "delta", claim, 0, "x0"): row}, CLAIMS)


def _witnessed(build, scale: str):
    """What the last `witness` call of the derivation's consumer-sum statement returned (a nested check, reached only
    through its caller)."""
    seen, previous = [], sys.getprofile()

    def profile(frame, event, value):
        if event == "return" and frame.f_code.co_qualname == "_state_consumer_sums.<locals>.witness":
            seen.append(value)
    sys.setprofile(profile)
    try:
        derive_for(build(), ADAM, Assumptions(gradient_scale=scale))
    finally:
        sys.setprofile(previous)
    return seen[-1]


def _witness(how: str, fault: tuple, clean: tuple) -> Plant:
    """Its fire is the witness ``how`` (the sum is shown attained); its clean case finds none."""
    return Plant(lambda: _witnessed(*fault), lambda: _witnessed(*clean), fired=lambda found: found == how,
                 silent=lambda found: found is None)


PLANTS = {
    "tensor_engine.bound_types:Divisors.__setitem__": guards(
        _stored, (lower([ONE], "divisor x"),), ((Affine(ONE),), (lower([ONE, Mono.of(width=1)], "divisor x"),)),
        DerivationError),
    "tensor_engine.bound_types:Lowered.__post_init__": guards(
        Lowered, ((ONE,), "x read", WITNESS.token), ((((ONE,), "x read", None),)), DerivationError),
    "tensor_engine.bound_types:lower": guards(lower, ([UPPER_ONLY], "x read", False), (([UPPER_ONLY], "x read", True),),
                                              DerivationError),
    "tensor_engine.claims.attainment:Unattained.upper": guards(
        _upper, ("selected_rms", "forward"), (("selected_rms", "nowhere"),), DerivationError),
    "tensor_engine.claims.attainment:_in_slot": Plant(lambda: _in_slot("in0: dx0"), lambda: _in_slot("x0")),
    # a typed row of an EXACT claim is typed; one of an upper bound is refused
    "tensor_engine.claims.positivity:type_upper_only": guards(_typed, ("equicorrelated_sum",), (("add_bound",),)),
    "tensor_engine.desiderata:Desideratum.__post_init__": (
        Plant(lambda: _desideratum(witness=None), _desideratum, raises=DerivationError),
        Plant(lambda: _desideratum(alternatives=(WIDTH,)), _desideratum, raises=DerivationError)),
    "tensor_engine.solve:_state_consumer_sums.<locals>.witness": (
        # at init, two contributions through no fresh weight, neither above the other: no witness
        _witness("dominance", (hourglass, "init"), (prenorm_mlp_stack, "init")),
        _witness("fresh", (two_heads, "init"), (prenorm_mlp_stack, "init")),
        # past init only dominance witnesses, and the training-scale sum has none
        _witness("dominance", (hourglass, "init"), (hourglass, "training"))),
}

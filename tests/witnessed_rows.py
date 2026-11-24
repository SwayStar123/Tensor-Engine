"""The solver fixtures' desideratum rows: hand-made LP alternatives read as witnessed (`bound_types.lower`)."""
from tensor_engine.bound_types import lower
from tensor_engine.desiderata import Desideratum


def witnessed(family, alternatives, why, frozen=False):
    return Desideratum(family, tuple(alternatives), why, frozen, witness=lower(alternatives, why, required=True))

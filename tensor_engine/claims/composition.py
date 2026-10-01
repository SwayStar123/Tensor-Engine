"""L3: composition of per-op claims through a network under stated independence hypotheses.

Lean: statements generated into `formal/TensorEngine/Generated/Composition.lean`; proofs in
`formal/TensorEngine/Proofs/Composition.lean`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY  # noqa: F401  (for the claims to come)

AREA = "Composition"

CLAIMS: tuple[Claim, ...] = ()

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]

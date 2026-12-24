"""Soundness guards and the verdicts of checks (`tests/test_plants.py`).

A guard holds something the engine produced (a coefficient, a declared fact, a certificate, a traced graph or extent)
to independent evidence: execution, another build, an exact recomputation. Its silence lets a wrong one through, so it
has planted faults and clean cases. A refusal declines an input outside the engine's scope; it needs only a test that
drives it."""
from enum import Enum

Fired = bool    # True: the check fired
Passed = bool   # True: the test passed; False is its fire
Record = object     # several verdicts in one value; its plant reads which is the fire


class Guarded(Enum):
    """What a guard's silence would let through wrong."""
    COEFFICIENT = "a derived coefficient, or a declared fact, certificate or traced graph it rests on"
    EXTENT = "a traced extent: a size the model reads, baked in as a constant"


def guard(guarded: Guarded):
    """Marks a soundness guard of ``guarded``; the def itself is returned."""
    def marked(fn):
        return fn
    return marked

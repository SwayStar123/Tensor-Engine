"""Planted faults of the TP null test's threshold."""
from __future__ import annotations

from tensor_engine.tp import nulltest
from tests.plants import refusals

CASES = {
    "tensor_engine.tp.nulltest:threshold": refusals(nulltest.threshold, [(1, 3.0)]),
}

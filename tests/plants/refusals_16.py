"""Planted faults of the TP null test's threshold."""
from __future__ import annotations

from tensor_engine.tp import nulltest
from tests.plants import guards

PLANTS = {
    "tensor_engine.tp.nulltest:threshold": guards(nulltest.threshold, (10, 0.05), [(1, 3.0)]),
}

"""Attainment charge audit: every claim an attained `positivity.ATTAINS` entry names where it decides during a
derivation (`claims.attainment.gated`) is in the derivation's `claims_read`, which `verification.verified` charges. Its
planted fault is the engine with the decision's logging reverted (`tests/plants/attainment_charge.py`)."""
from __future__ import annotations

from unittest import mock

from tensor_engine import derive_for
from tensor_engine.checks import Fired
from tensor_engine.claims import attainment
from tensor_engine.graph import Graph


def decided(graph: Graph, optimizer) -> tuple[frozenset[str], frozenset[str]]:
    """(the claims the attained entries named where they decided in ``graph``'s derivation, its `claims_read`)."""
    found, real = set(), attainment.gated

    def spy(key, value, holds):
        result = real(key, value, holds)
        if (claim := attainment.named(result)) is not None:
            found.add(claim)
        return result
    with mock.patch.object(attainment, "gated", spy):
        d = derive_for(graph, optimizer)
    return frozenset(found), d.claims_read


def attainment_uncharged(graph: Graph, optimizer) -> Fired:
    """Whether a claim an attained entry decided on is missing from the derivation's `claims_read`."""
    found, read = decided(graph, optimizer)
    return bool(found - read)

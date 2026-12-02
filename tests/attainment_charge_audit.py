"""Attainment charge audit: an attained `positivity.ATTAINS` entry decides on the claim it names
(`claims.attainment.gated`), so that claim must be in the derivation's `claims_read`, which `verification.verified`
charges. Its planted faults are the engine with the decisions' logging reverted or polluted
(`tests/plants/attainment_charge.py`)."""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple
from unittest import mock

from tensor_engine import derive_for
from tensor_engine.checks import Fired
from tensor_engine.claims import attainment
from tensor_engine.graph import Graph
from tensor_engine.onset import zero_at_init


class Charge(NamedTuple):
    decided: frozenset[str]     # the claims the attained entries named where they decided (a spy on `gated`)
    read: frozenset[str]        # the derivation's `claims_read`
    bare: frozenset[str]        # its `claims_read` with the decisions unlogged: what the rules computed from
    tabled: frozenset[str]      # the table's expectation (`tabled`)


def tabled(graph: Graph, read: frozenset[str]) -> frozenset[str]:
    """The claims the attained entries name, other than their source, at an op of ``graph`` (its kind, role prefix
    and operands) whose source the derivation read, still attained after that op's structural gate. A superset of the
    decisions: which readings a derivation took is not recoverable without watching `gated`."""
    zero = {name for name, p in graph.params.items() if p.zero_init}
    structure = attainment.InitStructure(graph, *zero_at_init(graph, zero))
    out = set()
    with mock.patch.object(attainment, "log_computed", lambda names: None):
        for op in graph.ops:
            prefix = attainment.role_prefix(op)
            for key, value in dict.items(attainment.attains_table()):
                if (key[0] == op.kind and key[4].startswith(prefix)
                        and attainment._names_operands(op, key[4][len(prefix):])
                        and (key[2] == "passthrough" or key[2] in read)):
                    claim = attainment.named(attainment.gated(key, value, lambda: structure.met(op)))
                    if claim not in (None, key[2]):
                        out.add(claim)
    return frozenset(out)


def charge(graph_of: Callable[[], Graph], optimizer) -> Charge:
    """`Charge` of the derivation of ``graph_of()`` (a fresh graph per derivation)."""
    found, real = set(), attainment.gated

    def spy(key, value, holds):
        result = real(key, value, holds)
        if (claim := attainment.named(result)) is not None:
            found.add(claim)
        return result
    with mock.patch.object(attainment, "gated", spy):
        read = derive_for(graph_of(), optimizer).claims_read
    with mock.patch.object(attainment, "log_computed", lambda names: None):
        bare = derive_for(graph_of(), optimizer).claims_read
    return Charge(frozenset(found), read, bare, tabled(graph_of(), read))


def attainment_uncharged(graph_of: Callable[[], Graph], optimizer) -> Fired:
    """Whether a claim a decision rested on is missing from `claims_read`, or the decisions added a claim to it that
    no applicable attained entry names (`tabled`)."""
    found = charge(graph_of, optimizer)
    return bool(found.decided - found.read or (found.read - found.bare) - found.tabled)

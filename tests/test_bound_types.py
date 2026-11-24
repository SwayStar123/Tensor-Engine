"""Attainment as a type system (`bound_types`): every claim a primitive rule reads declares its bound type
(`Claim.bounds`), and no term an upper-only ATTAINS row types is read witnessed."""
from __future__ import annotations

import pytest

from tensor_engine import rules
from tensor_engine.bound_types import UPPER_MARK, tagging
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.attainment import (InitStructure, Key, Symbolic, Unattained, attains_table, gated,
                                             settled)
from tensor_engine.claims.core import shifted
from tensor_engine.exponents import carries_axis
from tensor_engine.onset import zero_at_init
from tests.test_claims_positivity import (GRAPHS, _calls, _default_assumptions, _param_variants, distinct_ops,
                                          returned)  # noqa: F401  (`returned`: every key the rules return)


def test_every_claim_a_rule_reads_declares_its_bounds(returned):
    """The claims behind every term the rules return, over the positivity graphs and configurations, declare what
    their Lean conclusion pins: a term's type starts from its claim's."""
    read = {key[2] for key in returned} - {"passthrough"}
    assert not sorted(name for name in read if CLAIMS[name].bounds is None)


def _upper_terms(op, graph, a, table):
    """(call, role) of every term a rule call returns at op on symbolic inputs that rests on a factor every alternative
    of which is upper_only at op (`attainment.gated`), and whether the typed run tagged it."""
    structure = InitStructure(graph, *zero_at_init(graph, set()))
    unattained = Unattained(graph, lambda: structure)
    found = []
    for params in _param_variants(op):
        for direction, channel, sign, present in _calls(op):
            p = params
            if p is not None and direction == "delta" and channel not in ("shared", "deviation"):
                p = rules.ParamScales(p.sigma, None, p.grown)
            noisy = channel in rules.NOISE_CHANNELS
            call_a = rules.noise_assumptions(a, rules.Channel(channel)) if noisy else a
            with shifted(tagging(unattained, op, direction, 1, [])):
                terms = Symbolic().run(op, direction, channel, call_a, p, present, sign) or []
            for f in terms:
                factors = [tuple(Key(op.kind, direction, source, index, f.role) for source, index in factor)
                           for factor in f.factors]
                read = {key: gated(key, table[key], lambda: structure.met(op))
                        for factor in factors for key in factor if key in table}
                if any(settled(factor, read) for factor in factors):
                    found.append(((direction, channel, sign, present), f.role, carries_axis(f.term, UPPER_MARK)))
    return found


@pytest.mark.xfail(strict=True, reason="tags reach only `Claim.exponent` reads of UPPER claims (`Unattained.upper`): "
                   "not an EXACT claim's upper_only rows (typing them moves transformer, moe and hourglass exponents, "
                   "held for the rows' Stated mapping), a helper's `coef` / `value` reads, nor passthrough rows")
def test_no_upper_only_term_is_read_witnessed():
    """Every term an upper_only row types (at its op, gated on the op's structure) carries an upper-only tag, over every
    op signature of the positivity graphs at their default assumptions: the typed run never reads it as a lower
    bound."""
    table, defaults = attains_table(), {}
    ops = distinct_ops(((op, graph) for graph in (make() for make in GRAPHS) for op in graph.ops), defaults)
    untagged = sorted({(op.kind, call[0], role) for op, graph in ops
                       for call, role, tagged in _upper_terms(op, graph, _default_assumptions(graph, defaults), table)
                       if not tagged})
    assert not untagged

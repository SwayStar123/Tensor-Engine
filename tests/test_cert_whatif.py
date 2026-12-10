"""`tools/cert_whatif.py`'s family-set search: the smallest set holding a target count of blocker stacks, exact or
greedy (and marked so), then pruned by a joint count."""
from __future__ import annotations

from unittest import mock

from tools import cert_whatif

A, B, C, D = (frozenset({f}) for f in "abcd")
STACKS = [A, A | B, A | B, C, C | D, A | C | D]


def test_the_smallest_set_holding_a_target_count_of_stacks():
    assert cert_whatif.smallest(STACKS, 1) == (A, True)
    assert cert_whatif.smallest(STACKS, 3) == (A | B, True)
    assert cert_whatif.smallest(STACKS, 4) == (A | B | C, True)
    assert cert_whatif.smallest(STACKS, 6) == (A | B | C | D, True)
    assert cert_whatif.smallest(STACKS, 7) == (None, True)


def test_past_the_search_bound_the_set_is_greedy_and_marked():
    with mock.patch.object(cert_whatif, "SEARCH", 0):
        chosen, exact = cert_whatif.smallest(STACKS, 4)
    assert not exact and sum(s <= chosen for s in STACKS) >= 4
    assert cert_whatif.greedy(STACKS, 7) is None


def test_pruning_drops_each_family_the_joint_count_does_not_need():
    joint = {frozenset("abc"): 5, frozenset("ab"): 4, frozenset("ac"): 5, frozenset("bc"): 1, frozenset("a"): 2,
             frozenset("c"): 1}.get
    assert cert_whatif.prune(frozenset("abc"), 4, joint) == frozenset("ac")
    assert cert_whatif.prune(frozenset("abc"), 6, lambda s: 0) == frozenset("abc")

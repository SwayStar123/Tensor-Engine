"""`encoding.canonical`: the digest the cache's gate compares a hit with a fresh derive by."""
from tensor_engine.encoding import canonical
from tensor_engine.provenance import Parity


def test_equal_immutables_digest_alike_shared_or_not():
    shared = (1, (2, 3))
    assert canonical([shared, shared]) == canonical([(1, (2, 3)), (1, (2, 3))])


def test_a_mutable_alias_is_part_of_the_value():
    held = [5]
    assert canonical([held, held]) != canonical([held, [5]])
    assert canonical([(held,), (held,)]) == canonical([(held,)] * 2)


def test_contents_count():
    assert canonical({"x": 1}) != canonical({"x": 2})


def test_a_parity_reduces_to_its_entries_sorted_whatever_the_registry_order():
    Parity.of({"canonical_test_b": -1})     # registered first: bit order b, a
    both = Parity.of({"canonical_test_a": 0, "canonical_test_b": -1})
    assert list(both) == ["canonical_test_b", "canonical_test_a"]
    assert list(both.__reduce__()[1][0]) == ["canonical_test_a", "canonical_test_b"]

"""The known-miss list (`tests/known_misses.py`) is the one place a conformance miss is tolerated, and every entry in it
is read by the test that measures it."""
import re
from pathlib import Path

from tests.coverage_replica import MODELS
from tests.known_misses import MISSES, RELEASE_MODELS, listed, replica_group


TESTS = Path(__file__).parent
GATE = TESTS.parent / "experiments/release/replica_gate.py"     # reads each release replica's group


def test_every_group_is_read_by_a_test():
    """An entry no test reads would be tolerated without being measured."""
    readers = [path for path in TESTS.glob("*.py") if path.name != "known_misses.py"]
    sources = [path.read_text(encoding="utf-8") for path in (*readers, GATE)]
    read = {m for text in sources for m in re.findall(r'listed\("([^"]+)"\)', text)}
    if any("listed(replica_group(model))" in text for text in sources):    # each release replica's, by its gate
        read |= {replica_group(model) for model in MODELS}
    assert {m.group for m in MISSES} <= read


def test_every_entry_says_what_it_measured_why_and_who_owns_it():
    for m in MISSES:
        assert m.measured and m.cause and m.todo, m
        assert m.model in ("", *RELEASE_MODELS), m


def test_keys_are_unique_within_a_group():
    keys = [(m.group, repr(m.key)) for m in MISSES]
    assert len(keys) == len(set(keys))


def test_listed_gives_every_pinned_value():
    assert all(listed(m.group)[m.key] == m.value for m in MISSES)

"""Standing under-statement gate across ops and architecture seeds."""
import pytest

from experiments.fuzz import understate
from tests.fuzz_understate_helpers import KNOWN_OPS, hunted_records, standing

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_a_longer_hunt_confirms_exactly_the_known_under_statements"})

pytestmark = pytest.mark.usefixtures("one_thread")

KNOWN_ARCH = {}         # the six smallest `arch` recipes confirm nothing


def test_a_longer_hunt_confirms_exactly_the_known_under_statements(tmp_path):
    """Ops seeds 0:60 and six small `arch` seeds, adam, width, no shrinking: the confirmed set equals the recorded
    one, so a new under-statement fails and a fix must shrink `KNOWN_OPS`."""
    ops = hunted_records(tmp_path / "ops", range(60), "ops", workers=2)
    assert standing(understate.confirmed(*ops), KNOWN_OPS) == (set(), set())
    arch = hunted_records(tmp_path / "arch", (11, 13, 29, 30, 31, 37), "arch", workers=2)
    assert all(r["status"] == "measured" and r["runs"] and all("counts" in x for x in r["runs"]) for r in arch[0])
    assert standing(understate.confirmed(*arch), KNOWN_ARCH) == (set(), set())

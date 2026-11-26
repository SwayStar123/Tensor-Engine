"""Detection of planted controls for bias, norm and data means."""
import pytest

from tests.fuzz_understate_helpers import PLANT_SEEDS, check_planted_control

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_a_planted_control_is_detected_where_it_changes_the_derivation"})

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.parametrize("name", sorted(PLANT_SEEDS.keys() - {"copy_axis_clt"}))
def test_a_planted_control_is_detected_where_it_changes_the_derivation(name, tmp_path):
    check_planted_control(name, tmp_path)

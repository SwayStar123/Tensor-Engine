import pytest

pytestmark = pytest.mark.usefixtures("one_thread")

from tests.test_walk import sampled_map_matches_scalar_grid_reference
from tests.test_walk import sampled_walk_is_bitwise_stable_when_its_cache_grows


def test_sampled_walk_is_bitwise_stable_when_its_cache_grows_wide():
    sampled_walk_is_bitwise_stable_when_its_cache_grows((16, 24))


def test_sampled_map_matches_scalar_grid_reference_wide():
    sampled_map_matches_scalar_grid_reference((16, 24))

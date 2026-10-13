import pytest

pytestmark = pytest.mark.usefixtures("one_thread")

from tests.test_walk import sampled_map_matches_scalar_grid_reference
from tests.test_walk import sampled_walk_is_bitwise_stable_when_its_cache_grows


def test_sampled_walk_is_bitwise_stable_when_its_cache_grows_tall():
    sampled_walk_is_bitwise_stable_when_its_cache_grows((24, 16))


def test_sampled_map_matches_scalar_grid_reference_tall():
    sampled_map_matches_scalar_grid_reference((24, 16))

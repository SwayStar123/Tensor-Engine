import pytest

from tests.test_walk import sampled_map_matches_scalar_grid_reference
from tests.test_walk import sampled_walk_is_bitwise_stable_when_its_cache_grows

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.usefixtures("fresh_samples")             # a cold null-map cache: its draws executed
def test_sampled_walk_is_bitwise_stable_when_its_cache_grows_square():
    sampled_walk_is_bitwise_stable_when_its_cache_grows((20, 20))


@pytest.mark.usefixtures("fresh_samples")             # a test of the draws themselves
def test_sampled_map_matches_scalar_grid_reference_square():
    sampled_map_matches_scalar_grid_reference((20, 20))

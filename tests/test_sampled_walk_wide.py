import pytest

pytestmark = pytest.mark.usefixtures("one_thread")

from tests.test_walk import sampled_walk_is_bitwise_stable_when_its_cache_grows


def test_sampled_walk_is_bitwise_stable_when_its_cache_grows_wide():
    sampled_walk_is_bitwise_stable_when_its_cache_grows((16, 24))

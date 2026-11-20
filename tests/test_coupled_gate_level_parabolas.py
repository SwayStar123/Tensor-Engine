"""`test_coupled_gate.py`'s level check at few seeds and the registered looks on parabolas: one curve per file, so
the shards split the two."""
import pytest

from tests.test_coupled_gate import assert_level_at_few_seeds_and_the_registered_looks


@pytest.mark.slow    # the registered looks through the collector at the null, ≈ 65-80 min on one cloud core
def test_gate_pipeline_holds_its_level_at_few_seeds_and_at_the_registered_looks_on_parabolas():
    assert_level_at_few_seeds_and_the_registered_looks((0.0, 0.0, 0.0, 0.0))

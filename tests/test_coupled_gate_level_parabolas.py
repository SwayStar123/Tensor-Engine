import pytest

from tests.test_coupled_gate import PARABOLA_TERMS, TAU, assert_level_at_few_seeds_and_the_registered_looks


@pytest.mark.slow
def test_gate_pipeline_holds_its_level_at_few_seeds_and_at_the_registered_looks_on_parabolas():
    assert_level_at_few_seeds_and_the_registered_looks(PARABOLA_TERMS, TAU)

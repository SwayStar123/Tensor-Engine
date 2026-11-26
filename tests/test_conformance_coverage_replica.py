"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`), release tier: one test per
parameter (its coverage reads take ~25 min), each on the run's one width conformance at 8 seeds (`replica_conformance`).
With the first test they assert exactly the listed failed cells (the seven mHC alpha lrs and the decoder router's) and
no other."""
import pytest

from tensor_engine.coverage import coverage
from tensor_engine.verification import Outcome
from tests.coverage_replica import DIGEST, conformance, derived, digest
from tests.known_misses import listed

pytestmark = pytest.mark.release
PARAMETERS = 83         # the replica's parameters: one test each
LISTED = set(listed("deepseek_v41 replica width coverage"))


def test_the_tests_cover_every_parameter_and_every_listed_cell():
    names = list(derived()[2])
    assert [names[index] for index in range(PARAMETERS)] == names
    assert {name for name, _ in LISTED} <= set(names)


@pytest.mark.parametrize("index", range(PARAMETERS))
def test_a_parameter_fails_along_width_only_its_listed_cells(index, replica_conformance, record_property):
    result = conformance()     # first: a worker waiting on the run's measurement holds no derivation
    record_property(DIGEST, digest())
    _, derivation, rules = derived()
    name = list(rules)[index]
    cells = coverage(derivation, {name: rules[name]}, result, ("width",))
    assert {(name, coefficient) for coefficient, by_axis in cells[name].items()
            if by_axis["width"].status is Outcome.FAILED} == {cell for cell in LISTED if cell[0] == name}

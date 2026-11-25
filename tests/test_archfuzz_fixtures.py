"""The fuzzer's confirmed buckets (`experiments/archfuzz/fixtures.py`), each pinned as passing with its fix."""
import pytest

from experiments.archfuzz import fixtures, shrink, synth


def _fixture(name: str) -> fixtures.Fixture:
    return next(f for f in fixtures.FIXTURES if f.name == name)


@pytest.mark.parametrize("name", ["Linear as a kernel-1 Conv1d, graph check cannot run",
                                  "Linear as a kernel-1 Conv1d, graph check output differs"])
def test_a_linear_written_as_a_kernel_1_conv1d_traces_and_gets_the_linears_rules(name):
    """Over transposed tokens, after a token or a patch stem: the Conv1d writing traces (its graph check runs and
    matches the module) and its rules under Adam equal the Linear's."""
    fixture = _fixture(name)
    found = shrink.outcomes(synth.from_json(fixture.spec), "adam", fixture.rewrite)
    assert [o["kind"] for o in found] == ["ok", "pass"], found


def test_a_concat_projected_back_written_as_a_sum_of_projections_gets_equal_rules():
    """Along depth the sum writing enforces the non-lazy desideratum; the pool reading the stream counts its grown
    change (the stem's and blocks' updates), as `Derivation.lazy` does, so the stem keeps init 1 and lr 1 as in the
    concat writing."""
    fixture = _fixture("concat-then-linear as a sum, solver certificate")
    found = shrink.outcomes(synth.from_json(fixture.spec), "adam", fixture.rewrite)
    assert [o["kind"] for o in found] == ["ok", "pass"], found

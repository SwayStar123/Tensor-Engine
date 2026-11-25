"""The architecture fuzzer's confirmed buckets (`experiments.archfuzz.fixtures`) fixed in the engine: each fixture's
minimal module now gets the outcome its fix derives."""
import pytest

from experiments.archfuzz import fixtures, metamorphic


OPTIMIZERS = ("adam", "sgd", "muon")


def _fixture(name: str) -> fixtures.Fixture:
    return next(f for f in fixtures.FIXTURES if f.name == name)


def _rewrite_outcomes(fixture: fixtures.Fixture, optimizers: tuple[str, ...]) -> dict:
    """The fixture's rewrite compared in-process (`metamorphic.records` without its supervised child)."""
    sent = []
    metamorphic.records(sent.append, fixture.spec, optimizers, fixture.rewrite)
    [record] = [value for key, value in sent if key != metamorphic.run.STAGE]
    return record


@pytest.mark.parametrize("name", ["Linear as a kernel-1 Conv1d, graph check cannot run",
                                  "Linear as a kernel-1 Conv1d, graph check output differs"])
def test_a_kernel1_conv1d_over_transposed_tokens_traces_and_keeps_the_linears_rules(name):
    """A Linear written as a kernel-1 Conv1d over (B, F, T) tokens traces (the layout #425 reads) and its rules
    under each optimizer equal the Linear's."""
    record = _rewrite_outcomes(_fixture(name), OPTIMIZERS)
    assert record["model"] == {"kind": "ok"}, record
    assert {name: o["kind"] for name, o in record["optimizers"].items()} == dict.fromkeys(OPTIMIZERS, "pass"), record

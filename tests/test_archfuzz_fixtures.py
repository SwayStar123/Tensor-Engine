"""The architecture fuzzer's confirmed buckets (`experiments.archfuzz.fixtures`) fixed in the engine: each fixture's
minimal module now gets the outcome its fix derives."""
import pytest

from experiments.archfuzz import fixtures, metamorphic, shrink, synth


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


@pytest.mark.parametrize("final_norm", [None, fixtures._norm("layer", True)], ids=["no final norm", "final LayerNorm"])
def test_a_kernel1_conv1d_branch_of_a_depth_stack_keeps_the_linears_rules(final_norm):
    """The residual branch's Linear written as a kernel-1 Conv1d between transposes (fuzzer seeds 45, 176, 229): every
    parameter's Adam coefficients along width and depth equal the Linear writing's (the stream's transposed view is
    held non-lazy by its whole inherited change, not its init-map part alone)."""
    spec = fixtures._module("tokens", fixtures._layer(fixtures._piece("linear")), axes=("width", "depth"), width=16,
                            final_norm=final_norm)
    record = _rewrite_outcomes(fixtures.Fixture("", "", spec, "adam", "linear->conv1d", "", ""), ("adam",))
    assert record["model"] == {"kind": "ok"}, record
    assert record["optimizers"] == {"adam": {"kind": "pass", "findings": []}}, record


def test_concat_then_linear_written_as_a_sum_derives_the_concats_rules():
    """The concat-and-project merge written as two added projections (the fixture's solver-certificate refusal): it
    derives, and every coefficient under each optimizer equals the concat writing's (a parameterless op's change through
    grown maps counts toward its non-laziness)."""
    record = _rewrite_outcomes(_fixture("concat-then-linear as a sum, solver certificate"), OPTIMIZERS)
    assert record["model"] == {"kind": "ok"}, record
    assert {name: o["kind"] for name, o in record["optimizers"].items()} == dict.fromkeys(OPTIMIZERS, "pass"), record


@pytest.mark.xfail(strict=True, reason="no crossover is derived between a change rule's own-update and propagated "
                                       "terms at fixed counts (lead 3a058f61, todo 'Architecture fuzzer')")
def test_the_relu_mlp_with_a_fixed_hidden_width_passes_the_referee():
    """The ReLU MLP fixture under Adam along width (referee seeds 0..). Its forward rows pass since the first pass reads
    zero-init parameters at zero (`onset.init_reading`); the first-step changes of up and down still measure about
    -0.4 against their (asymptotically right) 0: each is the larger of an own-update and a propagated term whose
    constants, set by fixed counts, cross near 10-60x the base width, and no crossover between rule alternatives is
    derived."""
    fixture = _fixture("ReLU MLP on an un-normed residual, forward along width")
    [outcome] = shrink.outcomes(synth.from_json(fixture.spec), fixture.optimizer, None, first_seed=0)
    assert outcome["kind"] == "pass", outcome

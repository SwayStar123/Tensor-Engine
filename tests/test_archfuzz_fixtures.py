"""The architecture fuzzer's confirmed buckets (`experiments.archfuzz.fixtures`) fixed in the engine: each fixture's
minimal module now gets the outcome its fix derives."""
import pytest

from experiments.archfuzz import fixtures, gate, metamorphic, run, synth
from tensor_engine import derive_for, parameterize
from tensor_engine.errors import OpenBranchConstants
from tests.cached import cache
from tests.diagnosed import DiagnosedMiss, expect_departure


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


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="a non-lazy row's own change terms still witness while reading an input's unattained change, "
                          "which the conv1d writing's and the linear's rows differ on (docs/todo.md: A row's own change "
                          "terms)")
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


RELU_FIXTURE = "ReLU MLP on an un-normed residual, forward along width"
# the rows the ReLU fixture's diagnosis covers: the first-step changes of its MLP's two linears
RELU_DIAGNOSED = tuple(("width", "delta", f"blocks.0.layers.0.branch.0.{name}.weight") for name in ("up", "down"))
# #448: its up projection's init_std min(hidden^(1/2) n^-1, n^(-1/2)) crosses near n = hidden along width at a fixed
# hidden width, so the factor `init_` moves it by rests on branch constants the theory leaves open (`exponents.joint`)
RELU_OPEN = "the referee's init_ refuses the up projection's init_std envelope along width (OpenBranchConstants)"


@cache
def _relu_findings() -> dict:
    """The ReLU MLP fixture refereed under its optimizer along width (seeds 0..): each suspect's `gate.Finding` by key."""
    fixture = _fixture(RELU_FIXTURE)
    _, (case, traced) = run.model(synth.from_json(fixture.spec))
    optimizer = gate.OPTIMIZERS[fixture.optimizer]
    derivation = derive_for(traced.graph, optimizer)
    verdict = gate.referee(case, traced, derivation, parameterize(derivation, optimizer), optimizer, first_seed=0)
    return {f.key: f for f in verdict.findings}


@pytest.mark.xfail(strict=True, raises=OpenBranchConstants, reason=RELU_OPEN)
def test_the_relu_mlp_with_a_fixed_hidden_width_passes_the_referee_but_its_diagnosed_rows():
    """Its forward rows pass since the first pass reads zero-init parameters at zero (`onset.init_reading`); no row
    but the diagnosed first-step changes misses."""
    assert {key: str(f) for key, f in _relu_findings().items()
            if key not in RELU_DIAGNOSED and f.verdict in ("miss", "drifting")} == {}


@pytest.mark.xfail(strict=True, raises=(DiagnosedMiss, OpenBranchConstants),
                   reason="owner: lead of PR 489 (todo O23): no crossover is derived between a change rule's "
                          f"own-update and propagated terms at fixed counts; and {RELU_OPEN}")
@pytest.mark.parametrize("key", RELU_DIAGNOSED, ids=lambda key: key[2])
def test_the_relu_mlps_first_step_change_passes_the_referee(key):
    """The first-step changes of up and down measure about -0.4 against their (asymptotically right) 0, confirmed
    below it at twice the sizes: each is the larger of an own-update and a propagated term whose constants, set by
    fixed counts, cross near 10-60x the base width. Only that miss is expected; any other verdict that is not a pass
    fails."""
    _o23(_relu_findings().get(key))


def _o23(f: gate.Finding | None) -> None:
    """A diagnosed row passing (no finding, pass or finite-size), or its diagnosed miss: below 0 at both looks."""
    if f is None or f.verdict in ("pass", "finite_size"):
        return
    assert f.verdict == "miss", str(f)
    expect_departure(True, (f.error, f.scaled_error), -1, str(f))


@pytest.mark.parametrize("verdict,error,scaled,expected", [
    ("miss", -0.41, -0.36, DiagnosedMiss), ("miss", 0.41, 0.36, AssertionError),
    ("miss", -0.41, float("nan"), AssertionError), ("underpowered", -0.41, None, AssertionError),
    ("drifting", -0.41, -0.1, AssertionError), ("pass", 0.0, None, None)])
def test_the_o23_xfail_expects_only_its_diagnosed_departure(verdict, error, scaled, expected):
    f = gate.Finding(RELU_DIAGNOSED[0], verdict, 0.0, error, 0.04, scaled, None if scaled is None else 0.03)
    if expected is None:
        _o23(f)
    else:
        with pytest.raises(expected):
            _o23(f)

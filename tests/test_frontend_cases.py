"""Blind wave 6's frontend crashes (`tests/frontend_cases.py`): each construct traces to the rules of an equivalent form
the frontend already traced, or is refused with its reason."""
import pytest

from tensor_engine import ADAM, derive_for, solve, trace
from tensor_engine.claims import solver_certificates
from tensor_engine.errors import FrontendError
from tensor_engine.parts import below_maximum, sliced
from tests.cached import cache
from tests.frontend_cases import (AXES, T5, T5_LAYOUTS, Mamba, NeoX, mamba_example, neox_example, t5_example)


def derived(build, example, layouts):
    return derive_for(trace(build, example, None, layouts, axes=AXES).graph, ADAM)


@cache
def mamba(conv="unfold", drive="expanded"):
    return derived(lambda width, depth: Mamba(width, depth, conv, drive), mamba_example, {"tokens": "BT"})


@cache
def neox(qkv):
    return derived(lambda width, depth: NeoX(width, depth, qkv), neox_example, {"idx": "BT"})


def test_a_stack_level_score_bias_is_not_taken_for_the_residual_stream():
    """The bias the stack adds to every block's scores is outside the block but not the stream (the block does not
    compute the scores from it): the rules are those of the same bias passed as SDPA's mask."""
    manual = derived(lambda width, depth: T5(width, depth, causal=False, manual=True), t5_example, T5_LAYOUTS)
    sdpa = derived(lambda width, depth: T5(width, depth, causal=False), t5_example, T5_LAYOUTS)
    assert manual.scales == sdpa.scales


def test_the_case_with_its_causal_mask_on_the_scores_is_refused_by_its_reason():
    with pytest.raises(FrontendError, match="unsupported op masked_fill"):
        trace(lambda width, depth: T5(width, depth, manual=True), t5_example, None, T5_LAYOUTS, axes=AXES)


def test_a_product_of_two_broadcasting_operands_is_the_product_of_their_expansions():
    assert mamba(drive="broadcast").scales == mamba().scales


def test_a_depthwise_conv1d_on_transposed_tokens_is_the_unfolded_convolution():
    names = {"conv1d.weight": "conv_weight", "conv1d.bias": "conv_bias"}
    conv = {next((name.replace(k, v) for k, v in names.items() if name.endswith(k)), name): s
            for name, s in mamba(conv="conv1d").scales.items()}
    assert conv == mamba().scales


def test_neox_interleaved_fused_qkv_is_the_blocked_one_and_binds_every_slice():
    """The per-head interleaved layout derives the blocked layout's rules; in both every slice of the one fused rule
    is at its maximum (the value slice trades with `dense` by an exact exchange, `tests/test_fused_slices.py`)."""
    interleaved, blocked = neox("interleaved"), neox("blocked")
    assert interleaved.scales == blocked.scales
    for d in (interleaved, blocked):
        (part,) = sliced(d.graph)
        assert part.param == "layers.0.attention.query_key_value.weight" and part.reason is None
        assert not below_maximum(d, sliced(d.graph))


@pytest.mark.parametrize("case", [lambda: mamba(), lambda: neox("separate")], ids=["mamba", "neox"])
def test_the_uniqueness_report_captures_only_the_final_solve(case):
    """The parts check's solves on a sliced copy of the graph (a chunked in_proj, rope's q / k slices) run after the
    final solve and are not captured as its calls (`Derivation.undetermined` raised on the variables they lacked):
    every captured call solves the final variables."""
    d = case()
    calls = solver_certificates.capture(lambda: solve.derive(d.graph, d.assumptions, *d.derived_with))
    assert len({tuple(call.variables) for call in calls}) == 1

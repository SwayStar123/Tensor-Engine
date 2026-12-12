"""Constructs on parameters and contractions the frontend once refused (`tests/frontend_cases_params.py`) trace to the
rules of the form their authors conceded to, or are refused with their reason."""
import re

import pytest
import torch

from tensor_engine import ADAM, derive_for, trace
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import TOKEN_MIXING
from tests.cached import cache
from tests.frontend_cases_params import (AXES, STATE, Contraction, FusedProjection, HeadSkip, NormReshape, Pair,
                                         Quadratic, States, TokenMixing, tokens_example)
from tests.test_frontend_cases import rendered


def traced(cls, **options):
    return trace(lambda width: cls(width, **options), tokens_example, None, {"u": "BTF"}, axes=AXES)


@cache
def derived(cls, option=None, value=None):
    """The derivation of ``cls`` built with ``option=value`` (none: its default)."""
    return derive_for(traced(cls, **({} if option is None else {option: value})).graph, ADAM)


@pytest.mark.parametrize("spelling", ["split", "torch.split", "chunk", "tensor_split", "empty_start", "empty_middle",
                                      "empty_end", "empty_split_size"])
def test_a_weight_split_along_its_inputs_is_the_linear_on_the_concatenation(spelling):
    """Each piece of ``pair.weight.split(...)`` is the indexing view of its columns: the blockwise sum derives the rules
    of the Linear on [h, relu(h)], with an unread empty piece anywhere among them."""
    assert rendered(derived(Pair, "spelling", spelling)) == rendered(derived(Pair))


@pytest.mark.parametrize("spelling, reason", [
    ("empty_read", re.escape("piece 0 of a parameter's tensor_split is empty along dim 1; an empty parameter view has "
                             "no rule")),
    ("uneven", "parameter view of 'pair.weight' has scaling-axis-dependent selector")])
def test_a_weight_piece_without_a_power_law_extent_is_refused(spelling, reason):
    """An empty piece (once read as all of the weight), and uneven chunks (22, 22, 20 columns of 64; 43, 43, 42 of 128)."""
    with pytest.raises(FrontendError, match=reason):
        traced(Pair, spelling=spelling)


def test_a_per_head_parameter_repeated_over_its_channels_is_its_broadcast_over_the_heads():
    assert rendered(derived(HeadSkip, "spelling", "repeat_interleave")) == rendered(derived(HeadSkip))


def test_a_repeated_parameter_read_other_than_by_arithmetic_is_refused():
    with pytest.raises(FrontendError, match="repeat_interleave of a parameter .* is lowered only as an operand of "
                                            "elementwise arithmetic with a tensor, not read by diag"):
        derived(HeadSkip, "spelling", "linear")


def test_a_three_operand_einsum_is_its_chain_of_pairwise_einsums():
    assert rendered(derived(Contraction)) == rendered(derived(Contraction, "pairwise", True))


def test_a_step_of_a_chain_the_pairwise_lowering_cannot_take_is_refused_by_its_step():
    with pytest.raises(FrontendError, match=r"einsum \(step 3 of 'bln,bsn,blp,bsp->bp'\): einsum 'bsp,bsp->bp' is "
                                            "lowered to one matmul"):
        derived(Quadratic)


def test_an_einsum_over_the_positions_with_a_parameter_is_refused_as_token_mixing():
    """The parameter's labels come first: lowered with the operands swapped, it meets the token-mixing refusal."""
    with pytest.raises(FrontendError, match=re.escape(TOKEN_MIXING.format("matmul: F.linear over a position axis"))):
        derived(TokenMixing)


def test_a_stack_of_many_states_is_their_pairwise_concatenation():
    """A concat of any number of parts reads each part's terms as its first's (concat's inputs are exchangeable)."""
    assert rendered(derived(States)) == rendered(derived(States, "stacked", False))


def test_torch_exports_rms_norm_is_the_functional():
    """FX cannot trace the starred reshape, so the trace is torch.export's, which records nn.RMSNorm as torch.rms_norm."""
    with pytest.raises(torch.fx.proxy.TraceError):
        torch.fx.symbolic_trace(NormReshape(32))
    assert rendered(derived(NormReshape)) == rendered(derived(NormReshape, "starred", False))


def test_a_fused_projection_split_into_blocks_of_different_growth_is_refused_naming_its_blocks():
    with pytest.raises(FrontendError, match=r"in_proj: \(68, 132, 260\) is not a power law along width .*read split "
                                            r"into blocks \[\(32, 64, 128\), \(32, 64, 128\), \(4, 4, 4\)\], each a "
                                            r"power law\. Use separate tensors for blocks of different growth, "
                                            "for example separate projections"):
        derived(FusedProjection)


def test_a_fused_projection_whose_block_is_no_power_law_is_refused_naming_the_block():
    with pytest.raises(FrontendError, match=r"block 1 is no power law either"):
        traced(FusedProjection, offset=STATE)


def test_a_fused_projection_read_unsplit_is_refused_as_a_size():
    with pytest.raises(FrontendError, match=r"in_proj: \(68, 132, 260\) is not a power law along width \(e.g. a "
                                            r"logarithm of a size\)$"):
        derived(FusedProjection, "split", False)

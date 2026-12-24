"""Depth stacks as wave 7's models wrote them (`tests/frontend_cases_stacks.py`) derive the rules of the form the
engine already traced, or are refused by what they lack."""
import pytest
import torch

from tensor_engine import ADAM, derive_for, trace
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import _symbolic_trace, _check_stack_connections, repeated_blocks, stack_stream
from tests.cached import cache
from tests.frontend_cases_stacks import (AXES, ConstantBlock, FlatList, MaskBlock, Memory, Residual, ScanBlock, Skips,
                                         Stage, Tokens, images, tokens)
from tests.test_frontend_cases import rendered

IMAGE, TOKEN = {"x": "BCHW"}, {"x": "BTF"}


def derived(build, example, layouts, axes=AXES):
    return derive_for(trace(build, example, None, layouts, axes=axes).graph, ADAM)


@cache
def residual(skip="plain", enter=None, checked=False):
    return derived(lambda width, depth: Residual(width, depth, skip, enter() if enter else None, checked),
                   images, IMAGE)


def renamed(prefixes):
    """A parameter name with its prefix in ``prefixes`` replaced."""
    return lambda name: next((new + name[len(old):] for old, new in prefixes.items() if name.startswith(old)), name)


def token_stack(block):
    return derived(lambda width, depth: Tokens(width, depth, block), tokens, TOKEN)


# ----- a stage with a distinct first block ---------------------------------------------------------------------------

def test_a_stage_after_its_transition_block_is_the_stack_of_its_repeated_blocks():
    """`_make_layer`'s container (transition, then identical blocks), the axis counting the repeated blocks: the
    transition is found as a module outside the stack, and the rules are those of the transition moved in front."""
    inside = trace(lambda width, depth: Stage(width, depth + 1), images, None, IMAGE, axes=AXES)
    assert inside.stack_outside == {"stage": frozenset({"0"})}
    assert inside.stack_members == {"stage": ("1", "2")}
    rename = renamed({"stage.0.": "transition.", "stage.1.": "stage.0."})
    in_front = derived(lambda width, depth: Stage(width, depth + 1, inside=False), images, IMAGE)
    assert rendered(derive_for(inside.graph, ADAM), rename) == rendered(in_front)


def test_a_base_build_holding_only_the_first_block_is_refused_with_how_the_axis_counts():
    """With the axis counting all of a stage's blocks, the base build has no copy of the block a deeper build repeats;
    counted from a base of two blocks, its base value is not the one repeated block."""
    with pytest.raises(FrontendError, match=r"stack 'stage': added blocks do not execute the same operations as the "
                                            r"base block \('1' pairs with none of \['0'\]\): the base build lacks "
                                            r"one repeated block \(after a distinct first block, count only the "
                                            r"repeated ones\)"):
        trace(Stage, images, None, IMAGE, axes=AXES)
    with pytest.raises(FrontendError, match=r"depth axis 'depth': trace one block per stack \(base value 1, not 2\): "
                                            "the axis counts each stack's repeated blocks"):
        trace(Stage, images, None, IMAGE, axes={**AXES, "depth": (2, 3)})


# ----- flat lists ----------------------------------------------------------------------------------------------------

def test_a_run_at_the_end_of_a_list_is_the_stack_of_its_own_container():
    """One list holding the stem and then the repeated blocks keeps every name as it grows: the rules of the blocks in
    their own container."""
    rename = renamed({"input_blocks.0.": "conv_in.", "input_blocks.1.": "blocks.0."})
    flat = derived(lambda width, depth: FlatList(width, depth, levels=1), images, IMAGE)
    assert rendered(flat, rename) == rendered(residual())


def test_a_list_renumbered_by_a_deeper_build_is_refused_naming_the_renumbered_child():
    with pytest.raises(FrontendError, match=r"a build lacks parameters of the base build: \['input_blocks.2.bias', "
                                            r".*module 'input_blocks' grew and its child '2' is not the base build's "
                                            r"\(it has no 'bias'\): put each repeated run in its own container "
                                            "module"):
        trace(FlatList, images, None, IMAGE, axes=AXES)


# ----- a skip per block ----------------------------------------------------------------------------------------------

def test_a_block_reading_its_own_outside_tensor_is_refused_as_what_no_depth_rule_covers():
    with pytest.raises(FrontendError, match=r"stack 'decoder': repeated block connections are not sequential: block "
                                            r"'1' reads cat_1 \(computed outside the blocks from an earlier block's "
                                            r"output\) where block '0' reads cat: a tensor per block from outside "
                                            r"the stack \(a U-Net skip\) has no depth rule"):
        trace(Skips, images, None, IMAGE, axes=AXES)


def test_an_interior_block_output_read_outside_the_stack_is_refused():
    with pytest.raises(FrontendError, match="stack 'encoder': repeated block connections are not sequential: add of "
                                            "block '0' is read by add_2 outside the next block: only the last block's "
                                            "output leaves a stack"):
        trace(lambda width, depth: Skips(width, depth, decoder=False), images, None, IMAGE, axes=AXES)


# ----- blocks sharing one tensor read from outside the stack ----------------------------------------------------------

def test_blocks_reading_one_shared_outside_tensor_add_to_the_stream_what_they_read_from_it():
    """The residual adds to the stack's stream; each block's map reads the shared tensor, not the stream."""
    graph = trace(Memory, tokens, None, TOKEN, axes=AXES).graph
    (residual,) = [op for op in graph.ops if op.kind == "residual"]
    (read,) = [op for op in graph.ops if op.param is not None and op.param.name == "blocks.0.read.weight"]
    assert residual.inputs[0].name == stack_stream("blocks")
    assert read.inputs[0].name != stack_stream("blocks") and read.inputs[0] is not residual.inputs[0]


@pytest.mark.parametrize("entry", ["same", "clone"])
def test_a_stream_entering_as_the_shared_tensor_itself_is_refused(entry):
    with pytest.raises(FrontendError, match=r"stack 'blocks': block '0' reads \['inp'\] as both the stream entering "
                                            "the stack and a tensor every block reads"):
        trace(lambda width, depth: Memory(width, depth, entry), tokens, None, TOKEN, axes=AXES)


# ----- a residual read through a module returning its input ----------------------------------------------------------

@pytest.mark.parametrize("skip", ["identity", "dropout", "sequential", "clone"])
def test_a_stream_read_through_a_module_returning_its_input_is_the_stream(skip):
    """`self.skip(x) + h` with nn.Identity, a dropout that drops nothing or an empty nn.Sequential, and `x.clone() +
    h`: the residual of `x + h`, with no op of its own."""
    def ops(d):
        return [(op.kind, [t.name for t in op.inputs] if op.output.name == stack_stream("blocks") else None)
                for op in d.graph.ops]

    assert rendered(residual(skip)) == rendered(residual())
    assert ops(residual(skip)) == ops(residual())


@pytest.mark.parametrize("enter", [torch.nn.Identity, lambda: torch.nn.Dropout(0.0)])
def test_a_stream_entering_its_stack_through_a_module_returning_its_input_is_the_stream(enter):
    """The blocks read the stream through the module's node: their adds stay the stack's residuals."""
    kinds = [op.kind for op in residual().graph.ops]
    assert "residual" in kinds and [op.kind for op in residual(enter=enter).graph.ops] == kinds
    assert rendered(residual(enter=enter)) == rendered(residual())


# ----- blocks compared on the builds' concrete traces ----------------------------------------------------------------

def test_blocks_asserting_with_a_message_formatted_from_their_input_are_found_repeated():
    """torchvision's encoder block: the message holds the trace's name for each block's shape read."""
    assert rendered(residual(checked=True)) == rendered(residual())


def test_a_block_looping_over_its_inputs_length_is_refused_and_over_a_constant_traces():
    """Dynamo unrolls ``range(h.shape[1])`` under the guard T == SEQ: at another length the graph is not the model."""
    token_stack(lambda width: ScanBlock(width, runtime=False))
    with pytest.raises(FrontendError, match=r"shape guard \"L\['x'\]\.size\(\)\[1\] == \d+\", false at another "
                                            r"position extent, where the graph does not compute the model"):
        token_stack(lambda width: ScanBlock(width, runtime=True))


@pytest.mark.parametrize("mask", ["global", "call"])
def test_a_constant_tensor_in_a_block_is_the_buffer_of_its_values(mask):
    """A module-level tensor, and one each call makes (fx lifts each under a number of its own): the buffer's rules."""
    constant = token_stack(lambda width: ConstantBlock(width, mask))
    assert rendered(constant) == rendered(token_stack(lambda width: ConstantBlock(width, "buffer")))


def test_blocks_building_a_mask_from_their_inputs_length_are_found_repeated():
    """The trace itself is then refused for the mask, a table computed from a runtime extent."""
    base, deeper = (Tokens(8, depth, MaskBlock) for depth in (1, 2))

    def concrete(model):
        return _symbolic_trace(model, (torch.randn(2, 4, 3),))

    found = repeated_blocks(base, deeper, concrete)
    assert found == {"blocks": frozenset()}
    assert _check_stack_connections(base, deeper, found, concrete) == {"blocks": ("0", "1")}
    with pytest.raises(FrontendError, match="matmul's fixed left operand is computed from the input's values or "
                                            "runtime position extents"):
        trace(lambda width, depth: Tokens(width, depth, MaskBlock), tokens, None, TOKEN, axes=AXES)

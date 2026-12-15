"""Broadcasts over inserted size-1 axes (`tests/frontend_cases_broadcast.py`) trace, with the graph check, to the rules
of the explicit form the frontend already traced; the forms it still refuses are refused by their reason."""
import pytest

from tensor_engine import ADAM, derive_for, frontend, trace
from tensor_engine.errors import FrontendError
from tensor_engine.objectives import MSE
from tensor_engine.primitives import reshape
from tests.cached import cache
from tests.frontend_cases_broadcast import (ActivatedCopies, HeadWrite, Modulate, Outer, Pairwise, ReducedAgainstHeads,
                                            SelectWrite, SSD, TokenAttention, image_example, modulate_example,
                                            pairwise_example, tokens_example)
from tests.test_frontend_cases import rendered

WIDTHS = (32, 64)
TOKENS = {"u": "BTF"}
CASES = {
    "outer": (Outer, tokens_example, TOKENS, None),
    "head_write": (HeadWrite, tokens_example, TOKENS, None),
    "select_write": (SelectWrite, tokens_example, TOKENS, None),
    "ssd": (SSD, tokens_example, TOKENS, MSE),         # a width-wide regression output: its objective declared
    "modulate": (Modulate, modulate_example, {"x": "BCHW", "c": "BF"}, MSE),
    "pairwise": (Pairwise, pairwise_example, {"nodes": "BTF", "edges": "BTSF", "adj": "BTS"}, None),
    "attention": (TokenAttention, image_example, {"x": "BCHW"}, None),
}


def _derive(case, form):
    module, example, layouts, objective = CASES[case]
    return derive_for(trace(lambda width: module(width, form), example, WIDTHS, layouts, objective=objective).graph,
                      ADAM)


derived = cache(_derive)


@pytest.mark.parametrize("form, explicit", [
    ("mul", "mul_expand"), ("mul_reversed", "mul_expand"), ("mul_none", "mul_expand"),
    ("add", "add_expand"), ("add_reversed", "add_expand"),
    ("three", "three_expand"), ("three_reversed", "three_expand")])
def test_an_outer_product_or_sum_of_broadcast_operands_is_that_of_their_expansions(form, explicit):
    assert rendered(derived("outer", form)) == rendered(derived("outer", explicit))


def _unskipped_single_axes(monkeypatch):
    """Plants #676's earlier reshape links: `reshape.row_major_kept` matching single-entry axes too, so one ends its
    kept run."""
    kept = reshape.row_major_kept

    def unskipped(before, after):
        with monkeypatch.context() as m:
            m.setattr(reshape, "_single", lambda axis: False)
            return kept(before, after)
    monkeypatch.setattr(reshape, "row_major_kept", unskipped)


def _first_operands_axes(monkeypatch):
    """Plants #676's earlier broadcast result: an implicit broadcast's axes its first operand's, not the operand's torch
    does not broadcast (`_Builder.broadcast_result`)."""
    monkeypatch.setattr(frontend._Builder, "broadcast_result", lambda self, n, a, b: list(a.axes))


@pytest.mark.parametrize("plant, case, form, explicit, moved", [
    (_unskipped_single_axes, "outer", "three", "three_expand", {"B.weight"}),
    (_unskipped_single_axes, "outer", "three_reversed", "three_expand", {"B.weight"}),
    (_first_operands_axes, "modulate", "tokens_first_reversed", "batch_first",
     {"attn.in_proj_weight", "attn.in_proj_bias"})],
    ids=["single-axes-three", "single-axes-three-reversed", "result-axes-modulate"])
def test_a_planted_broadcast_link_fault_makes_a_form_derive_other_rules(plant, case, form, explicit, moved,
                                                                        monkeypatch):
    """Planted faults of the equivalences above: a broadcast's size-1 axis losing its lineage (a reshape link ended at
    it; the result on the first operand's axes) changes how the copies it makes are read: the parameters ``moved``,
    and only they, get another eps than the expansion's."""
    plant(monkeypatch)
    (implicit, factors), (expanded, expanded_factors) = (rendered(_derive(case, f)) for f in (form, explicit))
    assert factors == expanded_factors
    assert {name: [c for c in rule if rule[c] != expanded[name][c]] for name, rule in implicit.items()
            if rule != expanded[name]} == dict.fromkeys(moved, ["eps"])


@pytest.mark.parametrize("form", ["broadcast", "reversed"])
def test_an_operand_broadcast_over_two_inserted_axes_is_its_expansion_over_heads(form):
    assert rendered(derived("head_write", form)) == rendered(derived("head_write", "expand"))


@pytest.mark.parametrize("form", ["select", "reversed"])
def test_a_broadcast_after_a_position_select_is_the_select_of_the_broadcast(form):
    assert rendered(derived("select_write", form)) == rendered(derived("select_write", "precomputed"))


@pytest.mark.parametrize("form", ["broadcast", "stepwise", "per_head"])
def test_mamba2s_ssd_write_in_its_faithful_forms_is_the_conceded_one(form):
    assert rendered(derived("ssd", form)) == rendered(derived("ssd", "conceded"))


@pytest.mark.parametrize("form", ["tokens_first", "tokens_first_reversed", "tokens_first_unsqueezed"])
def test_a_per_sample_modulate_of_tokens_first_activations_is_the_batch_first_one(form):
    assert rendered(derived("modulate", form)) == rendered(derived("modulate", "batch_first"))


@pytest.mark.parametrize("form", ["repeat", "extent", "reversed"])
def test_node_features_copied_onto_the_pair_grid_concatenate_as_their_expansion(form):
    assert rendered(derived("pairwise", form)) == rendered(derived("pairwise", "expand"))


def test_the_concatenated_message_linear_has_the_rule_of_each_of_its_column_blocks():
    """The blockwise concession is the same function with the message weight split into its three column blocks (the
    receiver's carrying the bias): each block's rule is the whole weight's, and every other parameter's is unchanged."""
    (whole, factors), (blocks, block_factors) = rendered(derived("pairwise", "expand")), rendered(
        derived("pairwise", "blocks"))
    assert factors == block_factors
    assert all(blocks[f"{block}.weight"] == whole["message.weight"] for block in ("receiver", "sender", "pair"))
    assert blocks["receiver.bias"] == whole["message.bias"]
    shared = set(whole) - {"message.weight", "message.bias"}
    assert {name: blocks[name] for name in shared} == {name: whole[name] for name in shared}


@pytest.mark.parametrize("heads", [2, None])
def test_single_head_attention_is_attention_without_a_head_axis_and_with_fixed_heads(heads):
    assert rendered(derived("attention", 1)) == rendered(derived("attention", heads))


def test_copies_read_through_another_op_before_the_concatenation_are_refused_by_their_roles():
    with pytest.raises(FrontendError, match=r"cat: concatenating features of tensors whose axes differ in role"):
        trace(ActivatedCopies, pairwise_example, WIDTHS, CASES["pairwise"][2])


def test_a_reduced_position_broadcast_against_features_is_refused_as_not_inserted():
    with pytest.raises(FrontendError, match=r"mul: broadcast of size-1 pos axis 1 against a feat axis of the other "
                                            r"operand is not modelled: only an inserted axis"):
        trace(ReducedAgainstHeads, tokens_example, WIDTHS, TOKENS)

"""Broadcasts over inserted size-1 axes (`tests/frontend_cases_broadcast.py`) trace, with the graph check, to the rules
of the explicit form the frontend already traced; the forms it still refuses are refused by their reason."""
from dataclasses import replace

import pytest

from tensor_engine import ADAM, derive_for, frontend, trace
from tensor_engine.errors import FrontendError
from tensor_engine.objectives import MSE
from tensor_engine.primitives import reshape
from tests.cached import cache
from tests.frontend_cases_broadcast import (ActivatedCopies, HeadWrite, Modulate, Outer, Pairwise, ReducedAgainstHeads,
                                            SelectWrite, SSD, TokenAttention, TokenModulate, image_example,
                                            modulate_example, pairwise_example, token_modulate_example,
                                            tokens_example)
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


def _first_operands_axes(monkeypatch, *, lose_extent=False):
    """Plant the first operand's singleton instead of the broadcast result, with or without its literal extent."""
    def first(self, n, a, b):
        return [replace(axis, runtime_position=None) if lose_extent and axis.inserted else axis for axis in a.axes]
    monkeypatch.setattr(frontend._Builder, "broadcast_result", first)


@pytest.mark.parametrize("form", ["three", "three_reversed"])
def test_a_planted_broadcast_link_fault_makes_a_form_derive_other_rules(form, monkeypatch):
    """Planted fault of the equivalences above: a broadcast's size-1 axis losing its lineage (a reshape link ended at
    it) changes how the copies it makes are read: B's weight, and only it, gets another eps than the expansion's."""
    _unskipped_single_axes(monkeypatch)
    (implicit, factors), (expanded, expanded_factors) = (rendered(_derive("outer", f)) for f in (form, "three_expand"))
    assert factors == expanded_factors
    assert {name: [c for c in rule if rule[c] != expanded[name][c]] for name, rule in implicit.items()
            if rule != expanded[name]} == {"B.weight": ["eps"]}


def _token_modulate(form):
    return rendered(derive_for(trace(lambda width, tokens: TokenModulate(width, form, tokens), token_modulate_example,
                                     None, {"x": "BTF", "c": "BF"}, axes={"width": WIDTHS, "tokens": (8, 16)},
                                     objective=MSE).graph, ADAM))


def test_a_modulate_of_growing_tokens_first_activations_is_the_batch_first_one():
    assert _token_modulate("tokens_first_reversed") == _token_modulate("batch_first")


def test_a_planted_result_axes_fault_loses_the_growing_token_count(monkeypatch):
    """`_first_operands_axes` on the modulate above: its positions lose their count's lineage, so a later recorded
    layout contradicts its op's rule (at fixed positions the fault reaches no rule: copies are read from the layouts)."""
    _first_operands_axes(monkeypatch, lose_extent=True)
    with pytest.raises(ValueError, match=r"position count D is not its recorded layout's 1 \(an engine bug\)"):
        _token_modulate("tokens_first_reversed")


def test_a_planted_singleton_result_axis_cannot_reshape_the_token_grid(monkeypatch):
    """Keeping the singleton literal instead of the token count tries to reshape B*T*F into B*1*F."""
    _first_operands_axes(monkeypatch)
    reason = "mul_1_operand1_layout: input has 512 elements, but traced reshape requires 64"
    with pytest.raises(FrontendError, match=reason):
        _token_modulate("tokens_first_reversed")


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
